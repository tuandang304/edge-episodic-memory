"""B1: ReMEmbR-Edge (Anwar et al., ICRA 2025, 2409.13682) Matched-Backbone Re-Implementation.

Runs an iterative k<=3 JSON tool-calling loop over the exact same SQLite+FTS5+FAISS
episodic store and Qwen2-VL-2B-Instruct INT4 backbone, exposing three tools:
  - {"tool": "text_search", "query": "<keywords>"}
  - {"tool": "time_window_search", "t_start": <float>, "t_end": <float>, "query": "<keywords>"}
  - {"tool": "answer", "choice": "<A-F>", "event_ids": [<int>, ...]}

Strictly logs JSON / schema tool-call parse failure rates per Cross-Harness Safeguard #12
so 2B INT4 agentic instability is measured directly rather than hidden.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import threading
import time
from typing import Any

from mrag_vlm.clock import parse_temporal_window
from mrag_vlm.data.benchmarks import QAItem
from mrag_vlm.eval.metrics import EvalRecord
from mrag_vlm.memory.store import EpisodicMemoryStore
from mrag_vlm.qa.pipeline import format_mcq_prompt, select_emitted_span
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _parse_tool_call(raw: str) -> dict[str, Any] | None:
    m = _JSON_OBJ_RE.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            return obj
    except (json.JSONDecodeError, ValueError):
        return None
    return None


def _format_tool_step_prompt(
    question: str,
    options: list[str],
    working_events: list[dict[str, Any]],
    causal_t_q: float,
    step_idx: int,
    max_steps: int,
) -> str:
    if working_events:
        mem_lines = [
            f"- [E{ev['event_id']}] ({ev['t_start']:.1f}s-{ev['t_end']:.1f}s) "
            f"Objects: {ev['objects_text']}. {ev['description']}"
            for ev in working_events[:8]
        ]
        mem_block = "\n".join(mem_lines)
    else:
        mem_block = "(No records retrieved yet.)"
    opt_lines = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(options))
    return (
        f"You are ReMEmbR, a robotic episodic memory agent at stream time {causal_t_q:.1f}s "
        f"(step {step_idx}/{max_steps}).\n"
        f"Question: {question}\n"
        f"Options:\n{opt_lines}\n"
        f"Retrieved Memory So Far:\n{mem_block}\n\n"
        "Choose ONE JSON tool call and reply ONLY with valid JSON:\n"
        '1) {"tool":"text_search","query":"<search phrase>"}\n'
        '2) {"tool":"time_window_search","t_start":0,"t_end":60,"query":"<search phrase>"}\n'
        '3) {"tool":"answer","choice":"A","event_ids":[1]}\n'
        "JSON:"
    )


def evaluate_remembr_edge_qa(
    qas: list[QAItem],
    store: EpisodicMemoryStore,
    vlm_pool: VLMBackbonePool,
    cfg: dict[str, Any],
    progress_cb: Any = None,
) -> tuple[list[EvalRecord], dict[str, Any]]:
    mem_cfg = cfg["memory"]
    top_k = int(mem_cfg.get("top_k", 5))
    max_k_sweep = max([int(x) for x in mem_cfg.get("eval_k_sweep", [1, 3, 5, 12, 20])] + [top_k])
    max_steps = int(cfg.get("remembr", {}).get("max_steps", 3))

    stats_lock = threading.Lock()
    tool_calls_total = 0
    tool_parse_failures = 0
    early_answer_stops = 0
    steps_used_sum = 0

    def _run_item(q: QAItem) -> EvalRecord:
        nonlocal tool_calls_total, tool_parse_failures, early_answer_stops, steps_used_sum
        t0 = time.perf_counter()
        parsed_w0, parsed_tq = parse_temporal_window(q.question, q.query_time_s)
        eff_w0 = q.window_start_s if q.window_start_s is not None else parsed_w0

        seen_ids: set[int] = set()
        working_events: list[dict[str, Any]] = []
        local_calls = 0
        local_fails = 0
        local_steps = 0
        early_choice: int | None = None
        early_cited: list[int] = []
        letters = [chr(ord("A") + i) for i in range(len(q.options))]

        for step_i in range(1, max_steps + 1):
            local_steps += 1
            local_calls += 1
            step_prompt = _format_tool_step_prompt(
                q.question, q.options, working_events, parsed_tq, step_i, max_steps
            )
            raw_out, _ = vlm_pool.generate_text(step_prompt, max_new_tokens=56)
            parsed = _parse_tool_call(raw_out)

            if parsed is None:
                local_fails += 1
                # Fallback search on step 1 if JSON schema failed so Recall@K is still measured
                if not working_events:
                    hits = store.retrieve(
                        stream_id=q.stream_id,
                        query=q.question,
                        causal_t_q=parsed_tq,
                        window_start_s=eff_w0,
                        top_k=max_k_sweep,
                        mode="hybrid_rrf",
                    )
                    for h in hits:
                        if h["event_id"] not in seen_ids:
                            seen_ids.add(int(h["event_id"]))
                            working_events.append(h)
                continue

            tool_name = str(parsed.get("tool", "")).strip().lower()
            if tool_name == "answer":
                ch = str(parsed.get("choice", "")).strip().upper()[:1]
                if ch in letters:
                    early_choice = letters.index(ch)
                    raw_ids = parsed.get("event_ids", [])
                    if isinstance(raw_ids, list):
                        early_cited = [int(x) for x in raw_ids if isinstance(x, (int, float))]
                    with stats_lock:
                        early_answer_stops += 1
                    break
                local_fails += 1
                continue

            if tool_name == "time_window_search":
                q_str = str(parsed.get("query") or q.question)
                try:
                    ts = float(parsed.get("t_start", eff_w0 if eff_w0 is not None else 0.0))
                    te = float(parsed.get("t_end", parsed_tq))
                except (TypeError, ValueError):
                    local_fails += 1
                    ts = eff_w0 if eff_w0 is not None else 0.0
                    te = parsed_tq
                # Enforce strict causal cutoff <= parsed_tq
                te = min(te, parsed_tq)
                ts = max(0.0, min(ts, te))
                hits = store.retrieve(
                    stream_id=q.stream_id,
                    query=q_str,
                    causal_t_q=te,
                    window_start_s=ts,
                    top_k=max(top_k, 8),
                    mode="hybrid_rrf",
                )
            elif tool_name == "text_search":
                q_str = str(parsed.get("query") or q.question)
                hits = store.retrieve(
                    stream_id=q.stream_id,
                    query=q_str,
                    causal_t_q=parsed_tq,
                    window_start_s=eff_w0,
                    top_k=max(top_k, 8),
                    mode="hybrid_rrf",
                )
            else:
                local_fails += 1
                hits = []

            for h in hits:
                eid = int(h["event_id"])
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    working_events.append(h)

        # Ensure full sweep pool up to max_k_sweep for Recall@K measurement if agent retrieved < max_k_sweep
        if len(working_events) < max_k_sweep:
            extra = store.retrieve(
                stream_id=q.stream_id,
                query=q.question,
                causal_t_q=parsed_tq,
                window_start_s=eff_w0,
                top_k=max_k_sweep,
                mode="hybrid_rrf",
            )
            for h in extra:
                eid = int(h["event_id"])
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    working_events.append(h)

        prompt_evs = working_events[:top_k]
        final_prompt = format_mcq_prompt(q.question, q.options, prompt_evs, parsed_tq, include_visual_note=False)
        pred = vlm_pool.answer_mcq(final_prompt, len(q.options), images=None)
        total_lat = time.perf_counter() - t0

        chosen_idx = early_choice if early_choice is not None else pred.chosen_index
        cited_ids = early_cited if (early_choice is not None and early_cited) else pred.cited_event_ids
        abstained = (chosen_idx == q.abstention_index)
        emitted_span = select_emitted_span(cited_ids, prompt_evs, abstained=abstained)
        ret_spans = [(float(ev["t_start"]), float(ev["t_end"])) for ev in working_events[:max_k_sweep]]
        conf = float(max(pred.option_probs[:-1])) if len(pred.option_probs) > 1 else 0.5

        with stats_lock:
            tool_calls_total += local_calls
            tool_parse_failures += local_fails
            steps_used_sum += local_steps

        return EvalRecord(
            item_id=q.item_id,
            suite=q.suite,
            stream_id=q.stream_id,
            question_type=q.question_type,
            is_known=q.is_known,
            negative_subtype=q.negative_subtype,
            gold_index=q.gold_index,
            pred_index=chosen_idx,
            abstention_index=q.abstention_index,
            confidence=conf,
            pred_span=emitted_span,
            gold_span=q.gold_span,
            retrieved_spans=ret_spans,
            latency_s=total_lat,
            used_visual=False,
        )

    results: list[EvalRecord] = [None] * len(qas)  # type: ignore[list-item]
    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=vlm_pool.num_workers) as pool:
        fut_to_idx = {pool.submit(_run_item, q): idx for idx, q in enumerate(qas)}
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
            done_count += 1
            if progress_cb is not None:
                progress_cb(done_count, len(qas))

    diag = {
        "max_steps": max_steps,
        "tool_calls_total": tool_calls_total,
        "tool_parse_failures": tool_parse_failures,
        "tool_parse_fail_rate": round(tool_parse_failures / max(tool_calls_total, 1), 4),
        "early_answer_stops": early_answer_stops,
        "avg_steps_per_query": round(steps_used_sum / max(len(qas), 1), 3),
    }
    return results, diag
