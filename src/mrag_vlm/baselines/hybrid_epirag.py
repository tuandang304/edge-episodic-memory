"""B4: Hybrid-EpiRAG (+1 Custom Composite Baseline, Playbook Stage 1 Rule 4).

Combines the strongest non-proposed techniques on the exact same Qwen2-VL-2B INT4 backbone:
  1. Hybrid RRF retrieval (SQLite FTS5 BM25 + FAISS SQ8).
  2. Rolling 60s window episode summaries alongside fine top-K micro-events.
  3. Query-only top-1 full-frame visual fallback on visual-attribute queries.
  4. Uncalibrated prompt + simple fixed-margin abstention heuristic (without episode-disjoint
     split-conformal calibration, symbolic gap coverage, or evidence-disagreement ROI crops).
"""

from __future__ import annotations

import concurrent.futures
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mrag_vlm.clock import parse_temporal_window
from mrag_vlm.data.benchmarks import QAItem
from mrag_vlm.eval.metrics import EvalRecord
from mrag_vlm.memory.store import EpisodicMemoryStore, TextEmbedder
from mrag_vlm.qa.pipeline import select_emitted_span
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


_VISUAL_Q_RE = re.compile(
    r"\b(?:color|colour|pattern|striped|plaid|solid|shirt|pants|jacket|hat|dress|shoes|wearing|wear|"
    r"brand|logo|label|text|sign|shape|size|left|right|behind|between|next to|beside|holding|carrying|"
    r"how many|count|number of|appearance|look like|what kind|material|red|blue|black|white|green|yellow)\b",
    re.IGNORECASE,
)


def _build_window_summaries(store: EpisodicMemoryStore, embedder: TextEmbedder, window_sec: float = 60.0) -> dict[str, list[dict[str, Any]]]:
    cur = store.conn.execute(
        """
        SELECT event_id, stream_id, t_start, t_end, timestamp, objects_text, description
        FROM events ORDER BY stream_id ASC, timestamp ASC;
        """
    )
    by_s: dict[str, list[dict[str, Any]]] = {}
    for r in cur.fetchall():
        d = dict(r)
        by_s.setdefault(str(d["stream_id"]), []).append(d)

    raw_items: list[tuple[str, float, float, str]] = []
    for s_id, rows in by_s.items():
        cur_b: list[dict[str, Any]] = []
        t0_b = 0.0
        for row in rows:
            if not cur_b:
                t0_b = float(row["t_start"])
                cur_b.append(row)
            elif (float(row["timestamp"]) - t0_b) <= window_sec and len(cur_b) < 6:
                cur_b.append(row)
            else:
                raw_items.append(_summarize_bucket(s_id, cur_b))
                cur_b = [row]
                t0_b = float(row["t_start"])
        if cur_b:
            raw_items.append(_summarize_bucket(s_id, cur_b))

    out: dict[str, list[dict[str, Any]]] = {}
    if not raw_items:
        return out
    vecs = embedder.encode([x[3] for x in raw_items])
    for (s_id, t0, t1, summ), vec in zip(raw_items, vecs):
        out.setdefault(s_id, []).append({"t_start": t0, "t_end": t1, "summary": summ, "vec": vec})
    return out


def _summarize_bucket(stream_id: str, bucket: list[dict[str, Any]]) -> tuple[str, float, float, str]:
    t0 = min(float(r["t_start"]) for r in bucket)
    t1 = max(float(r["t_end"]) for r in bucket)
    objs = list(dict.fromkeys(tok.strip() for r in bucket for tok in str(r["objects_text"]).split(",") if tok.strip() and tok.strip() != "none"))
    summ = f"[{t0:.1f}s-{t1:.1f}s] Objects: {', '.join(objs[:8]) or 'none'}. {str(bucket[0]['description'])[:130]}"
    return (stream_id, t0, t1, summ)


def evaluate_hybrid_epirag_qa(
    qas: list[QAItem],
    store: EpisodicMemoryStore,
    embedder: TextEmbedder,
    vlm_pool: VLMBackbonePool,
    cfg: dict[str, Any],
    progress_cb: Any = None,
) -> tuple[list[EvalRecord], dict[str, Any]]:
    mem_cfg = cfg["memory"]
    h_cfg = cfg.get("hybrid_epirag", {}) or {}
    top_k = int(mem_cfg.get("top_k", 5))
    max_k_sweep = max([int(x) for x in mem_cfg.get("eval_k_sweep", [1, 3, 5, 12, 20])] + [top_k])
    margin_abstain_th = float(h_cfg.get("uncalibrated_margin_threshold", 0.12))
    summaries = _build_window_summaries(store, embedder=embedder, window_sec=float(h_cfg.get("window_sec", 60.0)))

    def _run_item(q: QAItem) -> EvalRecord:
        t0 = time.perf_counter()
        parsed_w0, parsed_tq = parse_temporal_window(q.question, q.query_time_s)
        eff_w0 = q.window_start_s if q.window_start_s is not None else parsed_w0

        all_ret = store.retrieve(
            stream_id=q.stream_id,
            query=q.question,
            causal_t_q=parsed_tq,
            window_start_s=eff_w0,
            top_k=max_k_sweep,
            mode="hybrid_rrf",
        )
        prompt_evs = all_ret[:top_k]

        # Retrieve top-2 rolling window summaries
        cands = [
            s for s in summaries.get(q.stream_id, [])
            if s["t_start"] <= parsed_tq and (eff_w0 is None or s["t_end"] >= eff_w0)
        ]
        win_lines: list[str] = []
        if cands:
            qv = embedder.encode([q.question])[0]
            ranked_w = sorted(cands, key=lambda x: -float(np.dot(x["vec"], qv)))[:2]
            win_lines = [f"- {w['summary']}" for w in ranked_w]

        # Query-only top-1 full-frame visual fallback
        imgs: list[Image.Image] = []
        if prompt_evs and _VISUAL_Q_RE.search(q.question):
            kp = str(prompt_evs[0].get("keyframe_path", ""))
            if kp and Path(kp).is_file():
                imgs.append(Image.open(kp).convert("RGB"))

        win_block = "\n".join(win_lines) if win_lines else "(No window summaries in timeframe.)"
        if prompt_evs:
            ev_block = "\n".join(
                f"- [E{ev['event_id']}] ({ev['t_start']:.1f}s-{ev['t_end']:.1f}s, conf={ev['confidence_score']:.2f}) "
                f"Objects: {ev['objects_text']}. Description: {ev['description']}"
                for ev in prompt_evs
            )
        else:
            ev_block = "(No matching events recorded in the queried timeframe.)"

        opt_lines = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(q.options))
        abstain_letter = chr(ord("A") + len(q.options) - 1)
        vis_note = "\nThe top retrieved full keyframe is attached above." if imgs else ""
        prompt = (
            f"You are an offline grounded episodic video QA assistant evaluating events up to {parsed_tq:.1f}s.{vis_note}\n"
            f"Rolling Window Summaries:\n{win_block}\n\n"
            f"Hybrid RRF Retrieved Events:\n{ev_block}\n\n"
            f"Question: {q.question}\n"
            f"Options:\n{opt_lines}\n\n"
            f"Rules: Base your answer ONLY on observed records within the queried timeframe. "
            f"If unobserved or unsupported, select {abstain_letter}. "
            f"Reply ONLY with option letter and event ID, e.g. 'B | E12' or '{abstain_letter} | NONE'."
        )

        pred = vlm_pool.answer_mcq(prompt, len(q.options), images=imgs if imgs else None)
        total_lat = time.perf_counter() - t0

        chosen_idx = pred.chosen_index
        # Uncalibrated heuristic margin deferral (no conformal calibration or symbolic coverage)
        if not prompt_evs:
            chosen_idx = q.abstention_index
        elif chosen_idx != q.abstention_index and pred.top_margin < margin_abstain_th and pred.abstain_prob > 0.20:
            chosen_idx = q.abstention_index

        abstained = (chosen_idx == q.abstention_index)
        emitted_span = select_emitted_span(pred.cited_event_ids, prompt_evs, abstained=abstained)
        ret_spans = [(float(ev["t_start"]), float(ev["t_end"])) for ev in all_ret]
        conf = float(max(pred.option_probs[:-1])) if len(pred.option_probs) > 1 else 0.5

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
            used_visual=bool(imgs),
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
        "window_summaries_total": sum(len(v) for v in summaries.values()),
        "uncalibrated_margin_threshold": margin_abstain_th,
        "visual_routed_queries": sum(1 for r in results if r.used_visual),
    }
    return results, diag
