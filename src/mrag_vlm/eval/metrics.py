"""Unified Reasoning & On-Device System Efficiency Metrics (Report §5.4).

Implements fixed units & counting rules (Playbook Stage 2 Rule 2):
- Known Accuracy (KA, %), Abstention Recall (AR, %), False Abstention Rate (FAR, %)
- Harmonic Mean H = 2*KA*AR/(KA+AR) (primary headline metric; 0 if KA=0 or AR=0)
- Grounded QnA (GQ@0.5, %: correct substantive answer AND temporal IoU >= 0.5)
- Temporal mIoU & R@1@IoU>=0.5
- Retrieval Recall@K across K in {1, 3, 5, 12, 20} and MRR
- Selective Risk-Coverage AURC
- P50 / P95 wall-clock query-to-answer latency (s) & Useful Correct Answers / min
  (explicit denominator: sum of wall-clock latency across ALL queries, Known + Negative,
   so excessive abstention cannot game throughput!)
- 1,000-replicate episode-clustered bootstrap 95% CIs
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def temporal_iou(pred_span: tuple[float, float] | None, gold_span: tuple[float, float] | None) -> float:
    if pred_span is None or gold_span is None:
        return 0.0
    p0, p1 = min(pred_span), max(pred_span)
    g0, g1 = min(gold_span), max(gold_span)
    inter = max(0.0, min(p1, g1) - max(p0, g0))
    union = max(1e-6, (p1 - p0) + (g1 - g0) - inter)
    return float(inter / union)


@dataclass
class EvalRecord:
    item_id: str
    suite: str
    stream_id: str
    question_type: str
    is_known: bool
    negative_subtype: str
    gold_index: int
    pred_index: int
    abstention_index: int
    confidence: float           # 1 - nonconformity or max substantive prob
    pred_span: tuple[float, float] | None
    gold_span: tuple[float, float] | None
    retrieved_spans: list[tuple[float, float]]
    latency_s: float
    used_visual: bool


def compute_metrics_bundle(
    records: list[EvalRecord],
    k_values: list[int] | None = None,
    bootstrap_iters: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if k_values is None:
        k_values = [1, 3, 5, 12, 20]
    if not records:
        return {}

    known_recs = [r for r in records if r.is_known]
    neg_recs = [r for r in records if not r.is_known]

    ka = (
        sum(1 for r in known_recs if r.pred_index == r.gold_index) / len(known_recs)
        if known_recs else 0.0
    )
    far = (
        sum(1 for r in known_recs if r.pred_index == r.abstention_index) / len(known_recs)
        if known_recs else 0.0
    )
    ar = (
        sum(1 for r in neg_recs if r.pred_index == r.abstention_index) / len(neg_recs)
        if neg_recs else 0.0
    )
    h_mean = (2.0 * ka * ar / (ka + ar)) if (ka + ar) > 0.0 else 0.0

    # Grounded QnA (GQ@0.5) & mIoU over Known items that carry gold temporal intervals
    span_recs = [r for r in known_recs if r.gold_span is not None]
    ious = [temporal_iou(r.pred_span, r.gold_span) for r in span_recs]
    miou = float(np.mean(ious)) if ious else 0.0
    r1_iou05 = float(np.mean([1.0 if u >= 0.5 else 0.0 for u in ious])) if ious else 0.0
    gq_05 = (
        sum(1 for r, u in zip(span_recs, ious) if r.pred_index == r.gold_index and u >= 0.5) / len(span_recs)
        if span_recs else 0.0
    )

    # Retrieval Recall@K (an event matches gold_span if overlap > 0 or IoU >= 0.15) & MRR
    recall_at_k: dict[int, float] = {}
    rr_list: list[float] = []
    for k in k_values:
        hits = 0
        for r in span_recs:
            assert r.gold_span is not None
            g0, g1 = r.gold_span
            matched = False
            for s0, s1 in r.retrieved_spans[:k]:
                overlap = max(0.0, min(s1, g1) - max(s0, g0))
                if overlap > 0.0:
                    matched = True
                    break
            if matched:
                hits += 1
        recall_at_k[k] = (hits / len(span_recs)) if span_recs else 0.0

    for r in span_recs:
        assert r.gold_span is not None
        g0, g1 = r.gold_span
        rr = 0.0
        for rank_i, (s0, s1) in enumerate(r.retrieved_spans, 1):
            if max(0.0, min(s1, g1) - max(s0, g0)) > 0.0:
                rr = 1.0 / rank_i
                break
        rr_list.append(rr)
    mrr = float(np.mean(rr_list)) if rr_list else 0.0

    # Selective Risk-Coverage AURC (sorted by confidence descending)
    sorted_by_conf = sorted(records, key=lambda x: -x.confidence)
    risks = []
    errs = 0
    for idx, r in enumerate(sorted_by_conf, 1):
        is_correct = (r.pred_index == r.gold_index)
        if not is_correct:
            errs += 1
        risks.append(errs / idx)
    aurc = float(np.mean(risks)) if risks else 1.0

    # Empirical error on non-abstained predictions (for conformal alpha check)
    answered_recs = [r for r in records if r.pred_index != r.abstention_index]
    selective_error = (
        sum(1 for r in answered_recs if r.pred_index != r.gold_index) / len(answered_recs)
        if answered_recs else 0.0
    )

    # Per-negative-subtype abstention recall & violation
    per_subtype_ar: dict[str, float] = {}
    for st in sorted({r.negative_subtype for r in neg_recs}):
        sub_items = [r for r in neg_recs if r.negative_subtype == st]
        per_subtype_ar[st] = round(
            sum(1 for r in sub_items if r.pred_index == r.abstention_index) / max(len(sub_items), 1),
            4,
        )
    worst_subtype_ar = min(per_subtype_ar.values()) if per_subtype_ar else ar

    # Latency & Useful Correct Answers / minute (explicit denominator: total wall-clock across all queries)
    lats = sorted(r.latency_s for r in records)
    p50_lat = lats[len(lats) // 2]
    p95_lat = lats[min(int(0.95 * len(lats)), len(lats) - 1)]
    total_wall_min = max(sum(lats) / 60.0, 1e-6)
    total_correct = sum(1 for r in records if r.pred_index == r.gold_index)
    useful_correct_per_min = total_correct / total_wall_min
    vis_fallback_rate = sum(1 for r in records if r.used_visual) / len(records)

    # 1,000-replicate episode-clustered bootstrap 95% CI on H and KA
    ci_h, ci_ka = _episode_bootstrap_ci(records, bootstrap_iters=bootstrap_iters, seed=seed)

    return {
        "n_total": len(records),
        "n_known": len(known_recs),
        "n_negative": len(neg_recs),
        "harmonic_h": round(h_mean, 6),
        "harmonic_h_ci95": [round(ci_h[0], 6), round(ci_h[1], 6)],
        "known_acc": round(ka, 6),
        "known_acc_ci95": [round(ci_ka[0], 6), round(ci_ka[1], 6)],
        "abstention_recall": round(ar, 6),
        "worst_subtype_ar": round(worst_subtype_ar, 6),
        "per_subtype_ar": per_subtype_ar,
        "false_abstention_rate": round(far, 6),
        "grounded_qa_05": round(gq_05, 6),
        "temporal_miou": round(miou, 6),
        "r1_iou_05": round(r1_iou05, 6),
        "mrr": round(mrr, 6),
        "recall_at_k": {str(k): round(v, 6) for k, v in recall_at_k.items()},
        "recall_at_5": round(recall_at_k.get(5, 0.0), 6),
        "aurc": round(aurc, 6),
        "selective_error": round(selective_error, 6),
        "p50_latency_s": round(p50_lat, 4),
        "p95_latency_s": round(p95_lat, 4),
        "useful_correct_per_min": round(useful_correct_per_min, 3),
        "visual_fallback_rate": round(vis_fallback_rate, 6),
    }


def _episode_bootstrap_ci(
    records: list[EvalRecord],
    bootstrap_iters: int = 1000,
    seed: int = 42,
) -> tuple[tuple[float, float], tuple[float, float]]:
    by_ep: dict[str, list[EvalRecord]] = {}
    for r in records:
        by_ep.setdefault(r.stream_id, []).append(r)
    ep_keys = sorted(by_ep.keys())
    if len(ep_keys) < 2 or bootstrap_iters <= 0:
        return ((0.0, 0.0), (0.0, 0.0))

    # Precompute per-episode counts for fast vectorized bootstrap!
    n_ep = len(ep_keys)
    k_corr = np.zeros(n_ep, dtype=np.float64)
    k_tot = np.zeros(n_ep, dtype=np.float64)
    n_abst = np.zeros(n_ep, dtype=np.float64)
    n_tot = np.zeros(n_ep, dtype=np.float64)
    for i, ek in enumerate(ep_keys):
        for r in by_ep[ek]:
            if r.is_known:
                k_tot[i] += 1.0
                if r.pred_index == r.gold_index:
                    k_corr[i] += 1.0
            else:
                n_tot[i] += 1.0
                if r.pred_index == r.abstention_index:
                    n_abst[i] += 1.0

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_ep, size=(bootstrap_iters, n_ep))
    kc_sum = k_corr[idx_mat].sum(axis=1)
    kt_sum = np.maximum(k_tot[idx_mat].sum(axis=1), 1.0)
    na_sum = n_abst[idx_mat].sum(axis=1)
    nt_sum = np.maximum(n_tot[idx_mat].sum(axis=1), 1.0)

    ka_arr = kc_sum / kt_sum
    ar_arr = na_sum / nt_sum
    denom = ka_arr + ar_arr
    h_arr = np.where(denom > 0.0, 2.0 * ka_arr * ar_arr / np.maximum(denom, 1e-9), 0.0)

    h_lo, h_hi = float(np.percentile(h_arr, 2.5)), float(np.percentile(h_arr, 97.5))
    ka_lo, ka_hi = float(np.percentile(ka_arr, 2.5)), float(np.percentile(ka_arr, 97.5))
    return ((h_lo, h_hi), (ka_lo, ka_hi))
