"""B2: Imprint-Edge (2604.02218) Matched-Backbone Re-Implementation.

Implements online importance-weighted prototype consolidation:
  w(f) = log(1 + nu) * exp(-lambda * Delta_T) / (1 + log(1 + N_t))
with cosine merging (tau_merge = 0.84) and a capped prototype bank (N_max = 64/stream)
that evicts lowest-importance prototypes (reclaiming redundant keyframe storage) and
serves causal temporally filtered prototype retrieval to Qwen2-VL-2B-Instruct INT4.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mrag_vlm.clock import parse_temporal_window
from mrag_vlm.data.benchmarks import QAItem
from mrag_vlm.eval.metrics import EvalRecord
from mrag_vlm.memory.store import TextEmbedder
from mrag_vlm.perception.event_extractor import EventRecord
from mrag_vlm.qa.pipeline import format_mcq_prompt, select_emitted_span
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


@dataclass
class ImprintPrototype:
    proto_id: int
    stream_id: str
    suite: str
    t_start: float
    t_end: float
    timestamp: float
    nu: int
    objects_text: str
    description: str
    confidence_score: float
    keyframe_path: str
    centroid: np.ndarray


class ImprintPrototypeStore:
    def __init__(
        self,
        store_dir: Path,
        embedder: TextEmbedder,
        max_prototypes_per_stream: int = 64,
        merge_cos_threshold: float = 0.84,
        decay_lambda: float = 0.0005,
    ) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.max_prototypes = max_prototypes_per_stream
        self.merge_cos = merge_cos_threshold
        self.decay_lambda = decay_lambda

        self.by_stream: dict[str, list[ImprintPrototype]] = {}
        self.next_pid = 1
        self.total_ingested = 0
        self.total_merged = 0
        self.total_evicted = 0

    def _importance(self, p: ImprintPrototype, t_now: float, n_t: int) -> float:
        dt = max(0.0, t_now - p.timestamp)
        return (math.log1p(p.nu) * math.exp(-self.decay_lambda * dt)) / (1.0 + math.log1p(n_t))

    def ingest_events(self, records: list[EventRecord]) -> None:
        if not records:
            return
        docs = []
        obj_texts = []
        for r in records:
            labels = [f"{o['label']} {o['zone']}" for o in r.detected_objects]
            obj_txt = ", ".join(labels) if labels else "none"
            obj_texts.append(obj_txt)
            docs.append(f"[{r.timestamp:.1f}s] Objects: {obj_txt}. {r.natural_language_description}")
        vecs = self.embedder.encode(docs)

        for r, obj_txt, vec in zip(records, obj_texts, vecs):
            self.total_ingested += 1
            bank = self.by_stream.setdefault(r.stream_id, [])

            best_idx = -1
            best_sim = -1.0
            if bank:
                mat = np.stack([p.centroid for p in bank], axis=0)
                sims = mat @ vec
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])

            if best_idx >= 0 and best_sim >= self.merge_cos:
                p = bank[best_idx]
                new_c = (p.centroid * float(p.nu)) + vec
                norm = float(np.linalg.norm(new_c))
                p.centroid = (new_c / max(norm, 1e-6)).astype(np.float32)
                p.nu += 1
                p.t_start = min(p.t_start, r.t_start)
                p.t_end = max(p.t_end, r.t_end)
                p.timestamp = max(p.timestamp, r.timestamp)
                if r.confidence_score >= p.confidence_score:
                    p.description = r.natural_language_description
                    p.objects_text = obj_txt
                    p.confidence_score = r.confidence_score
                    p.keyframe_path = r.keyframe_path
                self.total_merged += 1
            else:
                bank.append(
                    ImprintPrototype(
                        proto_id=self.next_pid,
                        stream_id=r.stream_id,
                        suite=r.suite,
                        t_start=r.t_start,
                        t_end=r.t_end,
                        timestamp=r.timestamp,
                        nu=1,
                        objects_text=obj_txt,
                        description=r.natural_language_description,
                        confidence_score=r.confidence_score,
                        keyframe_path=r.keyframe_path,
                        centroid=vec.astype(np.float32),
                    )
                )
                self.next_pid += 1

            if len(bank) > self.max_prototypes:
                n_t = len(bank)
                worst_i = min(range(n_t), key=lambda i: self._importance(bank[i], r.timestamp, n_t))
                bank.pop(worst_i)
                self.total_evicted += 1

    def save(self) -> None:
        meta_rows = []
        vecs = []
        for s_id, bank in sorted(self.by_stream.items()):
            for p in bank:
                meta_rows.append(
                    {
                        "proto_id": p.proto_id,
                        "stream_id": s_id,
                        "t_start": p.t_start,
                        "t_end": p.t_end,
                        "timestamp": p.timestamp,
                        "nu": p.nu,
                        "objects_text": p.objects_text,
                        "description": p.description,
                        "confidence_score": p.confidence_score,
                        "keyframe_path": p.keyframe_path,
                    }
                )
                vecs.append(p.centroid)
        (self.store_dir / "prototypes.json").write_text(
            json.dumps(meta_rows, separators=(",", ":")), encoding="utf-8"
        )
        if vecs:
            np.save(str(self.store_dir / "centroids.npy"), np.stack(vecs, axis=0).astype(np.float16))

    def compute_storage_bytes(self) -> dict[str, int]:
        meta_b = (self.store_dir / "prototypes.json").stat().st_size if (self.store_dir / "prototypes.json").is_file() else 0
        vec_b = (self.store_dir / "centroids.npy").stat().st_size if (self.store_dir / "centroids.npy").is_file() else 0
        retained_kfs = {
            p.keyframe_path
            for bank in self.by_stream.values()
            for p in bank
            if p.keyframe_path and os.path.isfile(p.keyframe_path)
        }
        img_b = sum(os.path.getsize(kp) for kp in retained_kfs)
        return {
            "sqlite_bytes": meta_b,
            "faiss_bytes": vec_b,
            "keyframes_bytes": img_b,
            "total_bytes": meta_b + vec_b + img_b,
        }

    def retrieve(
        self,
        stream_id: str,
        query: str,
        causal_t_q: float,
        window_start_s: float | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        bank = self.by_stream.get(stream_id, [])
        cands = [
            p for p in bank
            if p.t_start <= causal_t_q
            and (window_start_s is None or p.t_end >= window_start_s)
        ]
        if not cands:
            return []
        q_vec = self.embedder.encode([query])[0]
        n_t = len(cands)
        scored: list[tuple[float, ImprintPrototype]] = []
        for p in cands:
            cos_s = float(np.dot(p.centroid, q_vec))
            imp = self._importance(p, causal_t_q, n_t)
            scored.append((cos_s + 0.05 * imp, p))
        scored.sort(key=lambda x: -x[0])

        out: list[dict[str, Any]] = []
        for rank_i, (sc, p) in enumerate(scored[:top_k], 1):
            out.append(
                {
                    "event_id": p.proto_id,
                    "stream_id": p.stream_id,
                    "t_start": p.t_start,
                    "t_end": min(p.t_end, causal_t_q),
                    "timestamp": min(p.timestamp, causal_t_q),
                    "objects_text": p.objects_text,
                    "description": f"[Consolidated x{p.nu}] {p.description}",
                    "confidence_score": p.confidence_score,
                    "keyframe_path": p.keyframe_path,
                    "retrieval_score": round(sc, 6),
                    "rank": rank_i,
                }
            )
        return out

    def diagnostics(self) -> dict[str, Any]:
        retained = sum(len(b) for b in self.by_stream.values())
        return {
            "max_prototypes_per_stream": self.max_prototypes,
            "merge_cos_threshold": self.merge_cos,
            "decay_lambda": self.decay_lambda,
            "total_events_seen": self.total_ingested,
            "total_merged": self.total_merged,
            "total_evicted": self.total_evicted,
            "retained_prototypes": retained,
            "compression_ratio": round(self.total_ingested / max(retained, 1), 3),
        }


def evaluate_imprint_edge_qa(
    qas: list[QAItem],
    imprint_store: ImprintPrototypeStore,
    vlm_pool: VLMBackbonePool,
    cfg: dict[str, Any],
    progress_cb: Any = None,
) -> list[EvalRecord]:
    mem_cfg = cfg["memory"]
    top_k = int(mem_cfg.get("top_k", 5))
    max_k_sweep = max([int(x) for x in mem_cfg.get("eval_k_sweep", [1, 3, 5, 12, 20])] + [top_k])

    def _run_item(q: QAItem) -> EvalRecord:
        t0 = time.perf_counter()
        parsed_w0, parsed_tq = parse_temporal_window(q.question, q.query_time_s)
        eff_w0 = q.window_start_s if q.window_start_s is not None else parsed_w0

        all_ret = imprint_store.retrieve(
            stream_id=q.stream_id,
            query=q.question,
            causal_t_q=parsed_tq,
            window_start_s=eff_w0,
            top_k=max_k_sweep,
        )
        prompt_evs = all_ret[:top_k]
        prompt = format_mcq_prompt(q.question, q.options, prompt_evs, parsed_tq, include_visual_note=False)
        pred = vlm_pool.answer_mcq(prompt, len(q.options), images=None)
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
    return results
