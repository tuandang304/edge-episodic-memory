"""B3: CFD-Edge (2604.06675) Matched-Backbone Re-Implementation.

Implements Coarse-to-Fine Dual-Track episodic memory:
  - Track 1 (Story Skeleton): deterministic 60s rolling narrative window summaries per stream.
  - Track 2 (Micro-Event Log): SQLite + FTS5 + FAISS SQ8 fine event records.
  - Query-Only Visual-Need Router: decides strictly from question wording (before inspecting
    retrieval scores or evidence agreement) whether to reload full keyframes (top-2) into
    Qwen2-VL-2B-Instruct INT4, contrasting with EpiVerify's evidence-conditioned ROI crop gate.
"""

from __future__ import annotations

import concurrent.futures
import re
import time
from dataclasses import dataclass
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


_VISUAL_NEED_RE = re.compile(
    r"\b(?:color|colour|pattern|striped|plaid|solid|shirt|pants|jacket|hat|dress|shoes|wearing|wear|"
    r"brand|logo|label|text|sign|shape|size|left|right|behind|between|next to|beside|holding|carrying|"
    r"how many|count|number of|appearance|look like|what kind|material|red|blue|black|white|green|yellow)\b",
    re.IGNORECASE,
)


def query_only_needs_visual(question: str) -> bool:
    """CFD-style query-only Visual-Need Router (blind to retrieval evidence/agreement)."""
    return bool(_VISUAL_NEED_RE.search(question))


@dataclass
class SkeletonNode:
    stream_id: str
    t_start: float
    t_end: float
    summary: str
    event_ids: list[int]
    embedding: np.ndarray


class StorySkeletonIndex:
    """Builds coarse 60s rolling episode summaries from the ingested SQLite event table."""

    def __init__(self, store: EpisodicMemoryStore, embedder: TextEmbedder, window_sec: float = 60.0) -> None:
        self.embedder = embedder
        self.window_sec = window_sec
        self.by_stream: dict[str, list[SkeletonNode]] = {}
        self._build_from_store(store)

    def _build_from_store(self, store: EpisodicMemoryStore) -> None:
        cur = store.conn.execute(
            """
            SELECT event_id, stream_id, t_start, t_end, timestamp, objects_text, description
            FROM events
            ORDER BY stream_id ASC, timestamp ASC;
            """
        )
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in cur.fetchall():
            d = dict(r)
            grouped.setdefault(str(d["stream_id"]), []).append(d)

        raw_nodes: list[tuple[str, float, float, str, list[int]]] = []
        for s_id, rows in grouped.items():
            cur_bucket: list[dict[str, Any]] = []
            b_start = 0.0
            for row in rows:
                if not cur_bucket:
                    b_start = float(row["t_start"])
                    cur_bucket.append(row)
                elif (float(row["timestamp"]) - b_start) <= self.window_sec and len(cur_bucket) < 6:
                    cur_bucket.append(row)
                else:
                    raw_nodes.append(self._make_raw_node(s_id, cur_bucket))
                    cur_bucket = [row]
                    b_start = float(row["t_start"])
            if cur_bucket:
                raw_nodes.append(self._make_raw_node(s_id, cur_bucket))

        if not raw_nodes:
            return
        vecs = self.embedder.encode([x[3] for x in raw_nodes])
        for (s_id, t0, t1, summ, eids), vec in zip(raw_nodes, vecs):
            self.by_stream.setdefault(s_id, []).append(
                SkeletonNode(
                    stream_id=s_id,
                    t_start=t0,
                    t_end=t1,
                    summary=summ,
                    event_ids=eids,
                    embedding=vec.astype(np.float32),
                )
            )

    @staticmethod
    def _make_raw_node(stream_id: str, bucket: list[dict[str, Any]]) -> tuple[str, float, float, str, list[int]]:
        t0 = min(float(r["t_start"]) for r in bucket)
        t1 = max(float(r["t_end"]) for r in bucket)
        objs = []
        seen_o: set[str] = set()
        for r in bucket:
            for tok in str(r["objects_text"]).split(","):
                tok = tok.strip()
                if tok and tok != "none" and tok not in seen_o:
                    seen_o.add(tok)
                    objs.append(tok)
        first_d = str(bucket[0]["description"])[:120]
        last_d = str(bucket[-1]["description"])[:120] if len(bucket) > 1 else ""
        summ = (
            f"[{t0:.1f}s-{t1:.1f}s | {len(bucket)} events] "
            f"Objects: {', '.join(objs[:8]) or 'none'}. "
            f"Start: {first_d}" + (f" -> End: {last_d}" if last_d else "")
        )
        return (stream_id, t0, t1, summ, [int(r["event_id"]) for r in bucket])

    def retrieve(
        self,
        stream_id: str,
        query: str,
        causal_t_q: float,
        window_start_s: float | None = None,
        top_k: int = 2,
    ) -> list[SkeletonNode]:
        nodes = [
            n for n in self.by_stream.get(stream_id, [])
            if n.t_start <= causal_t_q and (window_start_s is None or n.t_end >= window_start_s)
        ]
        if not nodes:
            return []
        q_vec = self.embedder.encode([query])[0]
        scored = [(float(np.dot(n.embedding, q_vec)), n) for n in nodes]
        scored.sort(key=lambda x: -x[0])
        return [n for _, n in scored[:top_k]]


def _format_cfd_prompt(
    question: str,
    options: list[str],
    skeleton_nodes: list[SkeletonNode],
    fine_events: list[dict[str, Any]],
    causal_t_q: float,
    include_visual_note: bool,
) -> str:
    skel_block = (
        "\n".join(f"- {n.summary}" for n in skeleton_nodes)
        if skeleton_nodes else "(No coarse story windows in queried timeframe.)"
    )
    if fine_events:
        ev_block = "\n".join(
            f"- [E{ev['event_id']}] ({ev['t_start']:.1f}s-{ev['t_end']:.1f}s, conf={ev['confidence_score']:.2f}) "
            f"Objects: {ev['objects_text']}. Description: {ev['description']}"
            for ev in fine_events
        )
    else:
        ev_block = "(No matching fine events recorded in the queried timeframe.)"

    opt_lines = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(options))
    abstain_letter = chr(ord("A") + len(options) - 1)
    vis_hint = (
        "\nFull keyframe visual evidence from the top retrieved event(s) is attached above; inspect carefully."
        if include_visual_note else ""
    )
    return (
        f"You are an offline episodic video QA assistant evaluating events up to {causal_t_q:.1f}s.{vis_hint}\n"
        f"Coarse Story Skeleton:\n{skel_block}\n\n"
        f"Fine Episodic Records:\n{ev_block}\n\n"
        f"Question: {question}\n"
        f"Options:\n{opt_lines}\n\n"
        f"Rules: Base your answer ONLY on the observed records within the queried timeframe. "
        f"If the queried entity, action, or timeframe was not observed or is insufficient to determine the answer, "
        f"select {abstain_letter}. Reply with ONLY the option letter followed by the supporting event ID, "
        f"e.g. 'B | E12' or '{abstain_letter} | NONE'."
    )


def evaluate_cfd_edge_qa(
    qas: list[QAItem],
    store: EpisodicMemoryStore,
    embedder: TextEmbedder,
    vlm_pool: VLMBackbonePool,
    cfg: dict[str, Any],
    progress_cb: Any = None,
) -> tuple[list[EvalRecord], dict[str, Any]]:
    mem_cfg = cfg["memory"]
    cfd_cfg = cfg.get("cfd", {}) or {}
    top_k = int(mem_cfg.get("top_k", 5))
    max_k_sweep = max([int(x) for x in mem_cfg.get("eval_k_sweep", [1, 3, 5, 12, 20])] + [top_k])
    max_vis_frames = int(cfd_cfg.get("max_full_frames", 2))
    skeleton = StorySkeletonIndex(store, embedder=embedder, window_sec=float(cfd_cfg.get("skeleton_window_sec", 60.0)))

    def _run_item(q: QAItem) -> EvalRecord:
        t0 = time.perf_counter()
        parsed_w0, parsed_tq = parse_temporal_window(q.question, q.query_time_s)
        eff_w0 = q.window_start_s if q.window_start_s is not None else parsed_w0

        skel_hits = skeleton.retrieve(q.stream_id, q.question, causal_t_q=parsed_tq, window_start_s=eff_w0, top_k=2)
        all_ret = store.retrieve(
            stream_id=q.stream_id,
            query=q.question,
            causal_t_q=parsed_tq,
            window_start_s=eff_w0,
            top_k=max_k_sweep,
            mode="hybrid_rrf",
        )
        prompt_evs = all_ret[:top_k]

        # Query-only visual-need routing (loads FULL keyframes without evidence-disagreement gating or ROI cropping)
        need_vis = query_only_needs_visual(q.question) and bool(prompt_evs)
        imgs: list[Image.Image] = []
        if need_vis:
            for ev in prompt_evs[:max_vis_frames]:
                kp = str(ev.get("keyframe_path", ""))
                if kp and Path(kp).is_file():
                    imgs.append(Image.open(kp).convert("RGB"))

        prompt = _format_cfd_prompt(
            q.question, q.options, skel_hits, prompt_evs, parsed_tq, include_visual_note=bool(imgs)
        )
        pred = vlm_pool.answer_mcq(prompt, len(q.options), images=imgs if imgs else None)
        total_lat = time.perf_counter() - t0

        abstained = (pred.chosen_index == q.abstention_index)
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
            pred_index=pred.chosen_index,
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
        "skeleton_nodes_total": sum(len(v) for v in skeleton.by_stream.values()),
        "max_full_frames": max_vis_frames,
        "visual_routed_queries": sum(1 for r in results if r.used_visual),
    }
    return results, diag
