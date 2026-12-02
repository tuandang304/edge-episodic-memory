"""Cluster 3: EpiVerify — SQL-vs-MMR Intent Router & Structured Evidence-Disagreement ROI Gate.

Implements:
1. Cheap zero-LLM query-intent router (`sql_temporal` | `visual_detail` | `episodic_general`)
   paired with Maximal Marginal Relevance (MMR) temporal-semantic diversification.
2. Structured evidence-disagreement gate:
       g = w1 * (1 - margin) + w2 * conflict + w3 * (1 - conf_up) + w4 * gran_mismatch
   strictly gated by C2 observation coverage and top-1 dense relevance so visual prefill
   never fires on unobserved gaps or off-topic streams, keeping visual fallback <= 45%.
3. Targeted padded ROI crop verification on the SAME resident 2B INT4 VLM using compact
   on-disk ROI thumbnails persisted by C1: DeltaLedger (zero additional storage cost).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


_TOK_RE = re.compile(r"[a-zA-Z]{3,}")
_STOP = {
    "the", "and", "for", "with", "what", "where", "when", "which", "who", "how", "why",
    "was", "were", "did", "does", "are", "from", "into", "onto", "that", "this", "there",
    "their", "about", "after", "before", "between", "smart", "home", "camera", "video",
    "query", "person", "people", "something", "nothing", "cannot", "determine", "observed",
}

_SQL_TEMPORAL_RE = re.compile(
    r"\b(how many|count|number of|times|how long|duration|minutes|seconds|first|last|"
    r"before|after|order|sequence|enter|leave|left|arrive|arrived|moved|appear|disappear|"
    r"frequent|often|usually|habit|repeatedly)\b",
    re.IGNORECASE,
)

_VISUAL_DETAIL_RE = re.compile(
    r"\b(color|colour|wearing|wear|shirt|jacket|coat|pants|dress|hat|shoes|hair|glasses|"
    r"holding|carrying|bag|backpack|box|package|car|vehicle|brand|pattern|stripe|material|"
    r"size|shape|look|appearance|expression|hand|object|item|tool|food|drink|doing|action|"
    r"intent|recommend|evidence|detail|describe|type of|kind of)\b",
    re.IGNORECASE,
)


def _content_tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOK_RE.findall(text) if t.lower() not in _STOP}


def classify_query_intent(question: str, options: list[str]) -> str:
    """Zero-LLM query intent router (`sql_temporal` | `visual_detail` | `episodic_general`)."""
    if _SQL_TEMPORAL_RE.search(question):
        return "sql_temporal"
    combined = question + " " + " ".join(options[:-1])
    if _VISUAL_DETAIL_RE.search(combined):
        return "visual_detail"
    return "episodic_general"


def mmr_diversify_events(
    candidates: list[dict[str, Any]],
    top_k: int,
    lambda_mmr: float = 0.74,
    min_time_sep_s: float = 6.0,
) -> list[dict[str, Any]]:
    """Selects `top_k` relevant yet temporally/lexically diverse events via MMR."""
    if len(candidates) <= top_k:
        return list(candidates)

    rel_scores = [max(0.0, float(c.get("retrieval_score", 0.0))) for c in candidates]
    r_max = max(rel_scores) if rel_scores else 1.0
    if r_max > 1e-9:
        norm_rel = [s / r_max for s in rel_scores]
    else:
        norm_rel = [1.0 - (idx / max(len(candidates), 1)) for idx in range(len(candidates))]
    tok_sets = [_content_tokens(f"{c.get('objects_text', '')} {c.get('description', '')}") for c in candidates]

    selected_idxs: list[int] = [0]
    remaining = set(range(1, len(candidates)))

    while len(selected_idxs) < top_k and remaining:
        best_i = -1
        best_score = -1e9
        for i in remaining:
            max_sim = 0.0
            ti = float(candidates[i]["timestamp"])
            for j in selected_idxs:
                tj = float(candidates[j]["timestamp"])
                # Lexical Jaccard + temporal proximity penalty
                u = len(tok_sets[i] | tok_sets[j])
                jacc = (len(tok_sets[i] & tok_sets[j]) / u) if u > 0 else 0.0
                t_sim = 1.0 if abs(ti - tj) < min_time_sep_s else max(0.0, 1.0 - abs(ti - tj) / 30.0)
                sim = 0.65 * jacc + 0.35 * t_sim
                if sim > max_sim:
                    max_sim = sim
            mmr = lambda_mmr * norm_rel[i] - (1.0 - lambda_mmr) * max_sim
            if mmr > best_score:
                best_score = mmr
                best_i = i
        if best_i < 0:
            break
        selected_idxs.append(best_i)
        remaining.remove(best_i)

    return [candidates[i] for i in selected_idxs]


def compute_predicate_alignment(
    question: str,
    chosen_option: str,
    retrieved_events: list[dict[str, Any]],
) -> float:
    """Computes symbolic lexical + entity alignment `c_pred in [0, 1]` between query/answer and memory."""
    if not retrieved_events:
        return 0.0
    ev_toks: set[str] = set()
    for ev in retrieved_events[:5]:
        ev_toks.update(_content_tokens(f"{ev.get('objects_text', '')} {ev.get('description', '')}"))
    if not ev_toks:
        return 0.0
    q_toks = _content_tokens(question)
    opt_toks = _content_tokens(chosen_option)
    q_ov = (len(q_toks & ev_toks) / max(len(q_toks), 1)) if q_toks else 0.5
    o_ov = (len(opt_toks & ev_toks) / max(len(opt_toks), 1)) if opt_toks else 0.5
    return round(float(0.55 * q_ov + 0.45 * o_ov), 4)


@dataclass
class EpiVerifyDecision:
    intent: str
    trigger_visual: bool
    gate_score: float
    d_margin: float
    d_conflict: float
    d_upstream: float
    d_granularity: float
    top1_dense_sim: float
    predicate_align: float
    num_crops: int
    reason: str


def compute_disagreement_gate(
    question: str,
    options: list[str],
    intent: str,
    retrieved_events: list[dict[str, Any]],
    text_pred: Any,
    abstention_index: int,
    cov_info: Any | None,
    ev_cfg: dict[str, Any],
) -> EpiVerifyDecision:
    """Evaluates structured evidence-disagreement gate g to decide whether to invoke ROI verification."""
    w1 = float(ev_cfg.get("w_margin", 0.35))
    w2 = float(ev_cfg.get("w_conflict", 0.15))
    w3 = float(ev_cfg.get("w_upstream", 0.15))
    w4 = float(ev_cfg.get("w_granularity", 0.35))
    tau_verify = float(ev_cfg.get("tau_verify", 0.44))
    rel_floor = float(ev_cfg.get("relevance_floor", 0.52))
    hi_conf_skip = float(ev_cfg.get("hi_conf_skip", 0.56))
    hi_margin_skip = float(ev_cfg.get("hi_margin_skip", 0.22))
    abstain_skip_p = float(ev_cfg.get("abstain_skip_prob", 0.99))
    abstain_skip_ov = float(ev_cfg.get("abstain_skip_overlap", 0.10))
    max_crops = max(1, int(ev_cfg.get("max_roi_crops", 1)))
    conflict_dual_th = float(ev_cfg.get("dual_roi_conflict_thresh", 0.45))

    if not retrieved_events:
        return EpiVerifyDecision(intent, False, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, "no_events")

    top1_sim = float(retrieved_events[0].get("dense_score", 0.0))
    chosen_opt_txt = options[text_pred.chosen_index] if 0 <= text_pred.chosen_index < len(options) else ""
    pred_align = compute_predicate_alignment(question, chosen_opt_txt, retrieved_events)

    # 1. Hard coverage guard: never trigger visual hallucination on unobserved gaps
    if cov_info is not None:
        if cov_info.zero_coverage:
            return EpiVerifyDecision(intent, False, 0.0, 0.0, 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "zero_coverage")
        if cov_info.partial_gap and top1_sim < max(rel_floor + 0.10, 0.64):
            return EpiVerifyDecision(intent, False, 0.0, 0.0, 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "partial_gap_low_rel")

    # 2. Hard topical relevance guard: prevent visual hallucination on unseen_entity queries
    if top1_sim < rel_floor:
        return EpiVerifyDecision(intent, False, 0.0, 0.0, 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "below_rel_floor")

    # 3. High-confidence substantive text answer skip (already accurate; saves latency!)
    text_abstained = (text_pred.chosen_index == abstention_index)
    sub_probs = text_pred.option_probs[:abstention_index] if abstention_index > 0 else text_pred.option_probs
    max_sub_p = float(max(sub_probs)) if sub_probs else 0.0
    if (not text_abstained) and max_sub_p >= hi_conf_skip and float(text_pred.top_margin) >= hi_margin_skip:
        return EpiVerifyDecision(
            intent, False, 0.0, 1.0 - float(text_pred.top_margin), 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "high_conf_text"
        )

    # 4. Optional high-certainty abstention preservation when query-to-memory lexical overlap is near zero
    if text_abstained and float(text_pred.abstain_prob) >= abstain_skip_p and pred_align < abstain_skip_ov:
        return EpiVerifyDecision(
            intent, False, 0.0, 1.0 - float(text_pred.top_margin), 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "high_conf_abstain"
        )

    # 5. Compute 4 structured disagreement terms
    d_margin = max(0.0, min(1.0, 1.0 - float(text_pred.top_margin)))

    top_slice = retrieved_events[:3]
    confs = [float(ev.get("confidence_score", 0.5)) for ev in top_slice]
    d_up = max(0.0, min(1.0, 1.0 - float(np.mean(confs))))

    # Inter-event conflict: spread of object sets + score dispersion among top retrieved events
    if len(top_slice) >= 2:
        obj_sets = [
            {str(o.get("label", "")).lower() for o in ev.get("detected_objects", [])}
            for ev in top_slice
        ]
        pair_disagree = []
        for a in range(len(obj_sets)):
            for b in range(a + 1, len(obj_sets)):
                u = len(obj_sets[a] | obj_sets[b])
                pair_disagree.append(1.0 - (len(obj_sets[a] & obj_sets[b]) / u) if u > 0 else 0.3)
        d_conflict = max(0.0, min(1.0, 0.7 * float(np.mean(pair_disagree)) + 0.3 * float(np.std(confs) * 3.0)))
    else:
        d_conflict = 0.25

    # Granularity mismatch: fine-grained visual question whose option terms aren't explicitly covered by text,
    # OR false-abstention risk (text abstained despite strong camera coverage & relevance!)
    all_opt_toks = _content_tokens(" ".join(options[:abstention_index]))
    ev_toks = _content_tokens(" ".join(f"{e.get('objects_text','')} {e.get('description','')}" for e in top_slice))
    opt_cov = (len(all_opt_toks & ev_toks) / max(len(all_opt_toks), 1)) if all_opt_toks else 0.5

    if intent == "visual_detail" and opt_cov < 0.35:
        d_gran = 1.0
    elif text_abstained and (cov_info is None or cov_info.coverage_ratio >= 0.75) and top1_sim >= rel_floor + 0.04:
        d_gran = 0.85
    elif intent == "visual_detail":
        d_gran = 0.55
    else:
        d_gran = 0.20

    gate_score = round(w1 * d_margin + w2 * d_conflict + w3 * d_up + w4 * d_gran, 4)
    trigger = gate_score >= tau_verify
    n_crops = 0
    if trigger:
        n_crops = 2 if (max_crops >= 2 and d_conflict >= conflict_dual_th and len(retrieved_events) >= 2) else 1

    return EpiVerifyDecision(
        intent=intent,
        trigger_visual=trigger,
        gate_score=gate_score,
        d_margin=round(d_margin, 4),
        d_conflict=round(d_conflict, 4),
        d_upstream=round(d_up, 4),
        d_granularity=round(d_gran, 4),
        top1_dense_sim=round(top1_sim, 4),
        predicate_align=pred_align,
        num_crops=n_crops,
        reason="disagreement_triggered" if trigger else "below_tau_verify",
    )


def compute_predecode_disagreement_gate(
    question: str,
    options: list[str],
    intent: str,
    retrieved_events: list[dict[str, Any]],
    abstention_index: int,
    cov_info: Any | None,
    ev_cfg: dict[str, Any],
) -> EpiVerifyDecision:
    """Single-pass pre-decode structured evidence-disagreement gate (zero double-decode latency!).

    Computes g = w1 * d_ret_margin + w2 * d_conflict + w3 * d_up + w4 * d_gran purely from
    retrieval scores, inter-event entity/confidence disagreement, upstream perception confidence,
    and query/option granularity mismatch, strictly guarded by C2 observation coverage and
    top-1 dense relevance.
    """
    w1 = float(ev_cfg.get("w_margin", 0.25))
    w2 = float(ev_cfg.get("w_conflict", 0.20))
    w3 = float(ev_cfg.get("w_upstream", 0.15))
    w4 = float(ev_cfg.get("w_granularity", 0.40))
    tau_verify = float(ev_cfg.get("tau_verify", 0.56))
    rel_floor = float(ev_cfg.get("relevance_floor", 0.55))
    max_crops = max(1, int(ev_cfg.get("max_roi_crops", 1)))
    conflict_dual_th = float(ev_cfg.get("dual_roi_conflict_thresh", 0.35))

    if not retrieved_events:
        return EpiVerifyDecision(intent, False, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, "no_events")

    top1_sim = float(retrieved_events[0].get("dense_score", 0.0))
    top2_sim = float(retrieved_events[1].get("dense_score", 0.0)) if len(retrieved_events) >= 2 else 0.0
    pred_align = compute_predicate_alignment(question, " ".join(options[:abstention_index]), retrieved_events)

    # 1. Hard coverage guard: never trigger visual hallucination on unobserved camera gaps
    if cov_info is not None:
        if cov_info.zero_coverage:
            return EpiVerifyDecision(intent, False, 0.0, 0.0, 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "zero_coverage")
        if cov_info.partial_gap and top1_sim < max(rel_floor + 0.12, 0.68):
            return EpiVerifyDecision(intent, False, 0.0, 0.0, 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "partial_gap_low_rel")

    # 2. Hard topical relevance guard: prevent visual hallucination on unseen_entity queries
    if top1_sim < rel_floor:
        return EpiVerifyDecision(intent, False, 0.0, 0.0, 0.0, 0.0, 0.0, top1_sim, pred_align, 0, "below_rel_floor")

    # 3. Pre-decode retrieval margin ambiguity (top-1 vs top-2 dense cosine gap)
    if len(retrieved_events) >= 2:
        sim_gap = max(0.0, top1_sim - top2_sim)
        d_margin = max(0.0, min(1.0, 1.0 - sim_gap / 0.10))
    else:
        d_margin = 0.65

    # 4. Upstream perception confidence deficit & inter-event entity conflict
    top_slice = retrieved_events[:3]
    confs = [float(ev.get("confidence_score", 0.5)) for ev in top_slice]
    d_up = max(0.0, min(1.0, 1.0 - float(np.mean(confs))))

    if len(top_slice) >= 2:
        obj_sets = [
            {str(o.get("label", "")).lower() for o in ev.get("detected_objects", [])}
            for ev in top_slice
        ]
        pair_disagree = []
        for a in range(len(obj_sets)):
            for b in range(a + 1, len(obj_sets)):
                u = len(obj_sets[a] | obj_sets[b])
                pair_disagree.append(1.0 - (len(obj_sets[a] & obj_sets[b]) / u) if u > 0 else 0.35)
        d_conflict = max(0.0, min(1.0, 0.7 * float(np.mean(pair_disagree)) + 0.3 * float(np.std(confs) * 3.0)))
    else:
        d_conflict = 0.35

    # 5. Granularity mismatch: fine-grained visual question whose option nouns are missing from captions
    all_opt_toks = _content_tokens(" ".join(options[:abstention_index]))
    ev_toks = _content_tokens(" ".join(f"{e.get('objects_text','')} {e.get('description','')}" for e in top_slice))
    opt_cov = (len(all_opt_toks & ev_toks) / max(len(all_opt_toks), 1)) if all_opt_toks else 0.5

    if intent == "visual_detail" and opt_cov < 0.25:
        d_gran = 1.0
    elif intent == "visual_detail" and opt_cov < 0.45:
        d_gran = 0.72
    elif intent == "episodic_general" and opt_cov < 0.18:
        d_gran = 0.55
    elif intent == "sql_temporal":
        d_gran = 0.15 if opt_cov < 0.20 else 0.0
    else:
        d_gran = 0.20

    gate_score = round(w1 * d_margin + w2 * d_conflict + w3 * d_up + w4 * d_gran, 4)
    trigger = gate_score >= tau_verify
    n_crops = 0
    if trigger:
        n_crops = 2 if (max_crops >= 2 and (d_conflict >= conflict_dual_th or len(retrieved_events) >= 2)) else 1

    return EpiVerifyDecision(
        intent=intent,
        trigger_visual=trigger,
        gate_score=gate_score,
        d_margin=round(d_margin, 4),
        d_conflict=round(d_conflict, 4),
        d_upstream=round(d_up, 4),
        d_granularity=round(d_gran, 4),
        top1_dense_sim=round(top1_sim, 4),
        predicate_align=pred_align,
        num_crops=n_crops,
        reason="predecode_disagreement_triggered" if trigger else "below_tau_verify",
    )


def fit_predecode_tau_on_cal(
    cal_qas: list[Any],
    store: Any,
    cfg: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Fits the pre-decode disagreement threshold `tau_verify` strictly on episode-disjoint `cal_v1`
    (zero VLM decode calls!) to meet the target visual budget `target_vis_budget` (e.g. 0.42 <= 0.45).
    """
    from mrag_vlm.clock import parse_temporal_window
    from mrag_vlm.memory.gap_semantics import assess_window_coverage

    mem_cfg = cfg["memory"]
    ev_cfg = cfg.get("epiverify", {}) or {}
    gap_cfg = cfg.get("gap_semantics", {}) or {}
    use_c2 = bool(cfg.get("clusters", {}).get("c2_gap_semantics", False))
    top_k = int(mem_cfg.get("top_k", 5))
    ret_mode = str(mem_cfg.get("retrieval_mode", "hybrid_rrf"))
    use_mmr = bool(ev_cfg.get("use_sql_mmr_router", True))
    mmr_lambda = float(ev_cfg.get("mmr_lambda", 0.74))
    target_budget = float(ev_cfg.get("target_vis_budget", 0.42))
    gap_partial_cov_th = float(gap_cfg.get("partial_gap_cov_thresh", 0.72))
    gap_partial_min_s = float(gap_cfg.get("partial_gap_min_s", 12.0))

    if not cal_qas:
        tau = float(ev_cfg.get("tau_verify", 0.50))
        return tau, {"cal_n": 0, "tau_verify": tau, "cal_pred_vis_rate": 0.0}

    probe_cfg = dict(ev_cfg)
    probe_cfg["tau_verify"] = -1.0  # score all eligible items without thresholding
    scores_all: list[float] = []
    eligible_count = 0

    for q in cal_qas:
        parsed_w0, parsed_tq = parse_temporal_window(q.question, q.query_time_s)
        eff_w0 = q.window_start_s if q.window_start_s is not None else parsed_w0
        all_ret = store.retrieve(
            stream_id=q.stream_id,
            query=q.question,
            causal_t_q=parsed_tq,
            window_start_s=eff_w0,
            top_k=max(top_k * 3, 15),
            mode=ret_mode,
        )
        prompt_evs = mmr_diversify_events(all_ret, top_k=top_k, lambda_mmr=mmr_lambda) if (use_mmr and len(all_ret) > top_k) else all_ret[:top_k]
        cov_info = None
        if use_c2:
            cov_info = assess_window_coverage(
                store=store,
                stream_id=q.stream_id,
                window_start_s=eff_w0,
                causal_t_q=parsed_tq,
                n_retrieved_events=len(prompt_evs),
                partial_gap_cov_thresh=gap_partial_cov_th,
                partial_gap_min_s=gap_partial_min_s,
            )
        intent = classify_query_intent(q.question, q.options)
        dec = compute_predecode_disagreement_gate(
            question=q.question,
            options=q.options,
            intent=intent,
            retrieved_events=prompt_evs,
            abstention_index=q.abstention_index,
            cov_info=cov_info,
            ev_cfg=probe_cfg,
        )
        if dec.reason == "predecode_disagreement_triggered":
            eligible_count += 1
            scores_all.append(float(dec.gate_score))
        else:
            scores_all.append(-1.0)

    # Set tau_verify to the exact (1 - target_budget) quantile over ALL cal queries
    arr = np.array(scores_all, dtype=np.float64)
    q_val = float(np.quantile(arr, max(0.0, min(1.0, 1.0 - target_budget))))
    # If fewer than target_budget are eligible, clamp to min eligible positive score
    if q_val < 0.0:
        pos = arr[arr >= 0.0]
        q_val = float(np.min(pos)) if len(pos) > 0 else 0.35
    tau_fitted = round(max(0.05, q_val), 4)
    cal_vis_rate = float(np.mean(arr >= tau_fitted))
    return tau_fitted, {
        "cal_n": len(cal_qas),
        "cal_eligible_rate": round(eligible_count / max(len(cal_qas), 1), 4),
        "target_vis_budget": target_budget,
        "fitted_tau_verify": tau_fitted,
        "cal_vis_rate_at_tau": round(cal_vis_rate, 4),
    }


def format_episode_header(
    store: Any,
    stream_id: str,
    retrieved_events: list[dict[str, Any]],
    causal_t_q: float,
    window_start_s: float | None = None,
    max_episodes: int = 2,
) -> str:
    """Formats a compact 2-line coarse narrative header directly from C1's SQL `episode_segments`."""
    if not retrieved_events:
        return ""
    eids = [int(ev["event_id"]) for ev in retrieved_events[:5]]
    placeholders = ",".join("?" for _ in eids)
    rows = store.execute_fetchall(
        f"""
        SELECT DISTINCT ep.ep_id, ep.t_start, ep.t_end, ep.entities_text, ep.summary_text
        FROM event_episode_map m
        JOIN episode_segments ep ON m.ep_id = ep.ep_id
        WHERE m.event_id IN ({placeholders}) AND ep.stream_id = ? AND ep.t_start <= ?
        ORDER BY ep.t_start ASC
        LIMIT ?;
        """,
        (*eids, stream_id, causal_t_q, max_episodes),
    )
    if not rows:
        return ""
    w0 = float(window_start_s) if window_start_s is not None else 0.0
    lines = ["Coalesced Episode Context:"]
    for r in rows:
        a = max(w0, float(r["t_start"]))
        b = min(causal_t_q, float(r["t_end"]))
        lines.append(f"- [{a:.0f}s-{b:.0f}s] Entities: {r['entities_text']}. Summary: {str(r['summary_text'])[:130]}")
    return "\n".join(lines)


def load_roi_verification_images(
    retrieved_events: list[dict[str, Any]],
    num_crops: int = 1,
    roi_mode: str = "roi_crop",
    pad_px: int = 20,
    max_side: int = 336,
) -> list[Image.Image]:
    """Loads up to `num_crops` compact padded ROI images from disk (zero full-frame bloat)."""
    imgs: list[Image.Image] = []
    seen_paths: set[str] = set()
    for ev in retrieved_events:
        if len(imgs) >= num_crops:
            break
        kp = str(ev.get("keyframe_path", ""))
        if not kp or kp in seen_paths or not Path(kp).is_file():
            continue
        seen_paths.add(kp)
        with Image.open(kp) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            # If on-disk file is still a full frame (e.g., anchor_plus_roi or ablation) and roi_mode == 'roi_crop', crop to bbox
            if roi_mode == "roi_crop" and max(w, h) > max_side + 20:
                objs = [
                    o for o in ev.get("detected_objects", [])
                    if isinstance(o.get("bbox_xyxy"), list) and len(o["bbox_xyxy"]) == 4
                ]
                if objs:
                    objs.sort(key=lambda o: (-float(o.get("conf", 0.0)), -float(o.get("area_frac", 0.0))))
                    chosen = objs[:2]
                    x1 = max(0, min(int(o["bbox_xyxy"][0]) for o in chosen) - pad_px)
                    y1 = max(0, min(int(o["bbox_xyxy"][1]) for o in chosen) - pad_px)
                    x2 = min(w, max(int(o["bbox_xyxy"][2]) for o in chosen) + pad_px)
                    y2 = min(h, max(int(o["bbox_xyxy"][3]) for o in chosen) + pad_px)
                    if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                        rgb = rgb.crop((x1, y1, x2, y2))
            cw, ch = rgb.size
            if max(cw, ch) > max_side:
                sc = float(max_side) / float(max(cw, ch))
                rgb = rgb.resize((max(24, int(round(cw * sc))), max(24, int(round(ch * sc)))), Image.LANCZOS)
            imgs.append(rgb)
    return imgs
