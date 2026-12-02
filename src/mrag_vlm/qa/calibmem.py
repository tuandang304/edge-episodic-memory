"""Cluster 4: CalibMem — Horizon-Calibrated Logit + BGE Semantic Concept Split-Conformal Deferral.

Calibrated strictly end-to-end on the composed C1+C2+C3 INT4 pipeline over episode-disjoint
`cal_v1` (zero peeking at `val_v1` or `test_v1`, zero extra LLM decode, <3 ms overhead).

Acceptability score:
    S(x) = m_cov(x) * (w^T psi(x))  in [0, 1]
where:
- `m_cov(x) = c_cov * (1 - gamma_gap * I[partial_gap])` encodes C2 symbolic camera coverage
  multiplicatively (`zero_coverage` -> deterministic abstention S = 0).
- `c_m_ans_cal`: causal horizon- & modality-calibrated VLM answerability log-odds
      m_tilde = (max(z_A..z_D) - z_E) - (a0 + a1 * I[visual] + a2 * log(1 + causal_horizon_s))
  with baseline drift (a0, a1, a2) fitted strictly on Known `cal_v1` queries inside each OOF fold,
  eliminating cross-horizon Option-E prompt bias from 30s clips to multi-day wearable streams
  without using any dataset/suite labels.
- `c_sem`: <2 ms batched BGE weakest-link semantic premise grounding (`0.65 * min + 0.35 * mean`)
  matching top corpus-IDF question concepts against retrieved events & C1 `DeltaLedger` entities,
  preserving paraphrased Known queries while sharply flagging unseen entities & counterfactuals.
- `w >= 0, sum(w) = 1` fitted via convex non-negative projected GD on covered `cal_v1` items,
  paired with episode-grouped 5-fold OOF scoring and exact finite-sample split-conformal quantile
  `k = ceil((n + 1) * (1 - alpha))`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrag_vlm.qa.epiverify import _content_tokens


_FEAT_NAMES = (
    "c_m_ans",
    "c_margin",
    "c_sem",
    "c_dense",
    "c_opt_align",
)

_PRIOR_5 = np.array([0.42, 0.14, 0.24, 0.10, 0.10], dtype=np.float64)
_PRIOR_3 = np.array([0.50, 0.18, 0.32, 0.00, 0.00], dtype=np.float64)


@dataclass
class CalibRawItem:
    item_id: str
    stream_id: str
    suite: str
    is_known: bool
    negative_subtype: str
    gold_index: int
    abstention_index: int
    raw_pred_index: int
    sub_index: int                    # argmax over substantive options A..D
    sub_logits: list[float]           # raw INT4 logits for options A..D
    abstain_logit: float | None       # raw INT4 logit for option E
    raw_abstain_prob: float
    used_visual: bool
    zero_coverage: bool
    is_partial_gap: bool
    c_cov: float
    causal_horizon_s: float           # causal stream span up to t_q (suite-agnostic!)
    top1_dense_sim: float
    opt_dense_sim: float
    opt_margin_sim: float
    q_sem_min: float
    q_sem_mean: float
    cited_event_ids: list[int]
    prompt_evs: list[dict[str, Any]]
    parsed_tq: float
    eff_w0: float | None


def build_corpus_token_idf(store: Any) -> tuple[dict[str, float], float]:
    """Computes unsupervised corpus IDF over ingested SQLite `events` (zero label leakage, <15 ms)."""
    rows = store.execute_fetchall("SELECT objects_text, description FROM events;")
    n_docs = max(len(rows), 1)
    df: dict[str, int] = {}
    for r in rows:
        toks = _content_tokens(f"{r.get('objects_text', '')} {r.get('description', '')}")
        for t in toks:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}
    default_idf = math.log(n_docs + 1.0) + 1.0
    return idf, default_idf


def compute_option_memory_alignment(
    embedder: Any,
    question: str,
    options: list[str],
    abstention_index: int,
    sub_index: int,
    retrieved_events: list[dict[str, Any]],
    observed_entities: set[str] | None = None,
    corpus_idf: dict[str, float] | None = None,
    default_idf: float = 4.0,
) -> tuple[float, float, float, float]:
    """Single batched <3 ms BGE pass computing option-memory alignment AND semantic premise grounding.

    Returns `(opt_dense_sim, opt_margin_sim, q_sem_min, q_sem_mean)`.
    """
    sub_opts = options[:abstention_index] if abstention_index > 0 else options
    if not retrieved_events or not sub_opts:
        return (0.0, 0.0, 0.0, 0.0)

    # 1. Select up to 6 highest-IDF question content tokens so rare unseen/counterfactual nouns are prioritized
    idf_map = corpus_idf or {}
    q_toks = sorted(_content_tokens(question), key=lambda t: (-idf_map.get(t, default_idf), t))[:6]

    # 2. Compact memory documents & entity units
    mem_docs = [
        f"Objects: {ev.get('objects_text', '')}. {ev.get('description', '')}"
        for ev in retrieved_events[:3]
    ]
    ent_units = sorted(observed_entities)[:6] if observed_entities else []
    concept_targets = mem_docs + [f"observed {e}" for e in ent_units]

    # Encode OPTIONS ALONE (without prepending question!) so absent-answer counterfactual distractors
    # are not drowned out by the matching question premise (<3 ms total, zero LLM decode!)
    opt_queries = [opt.strip() or "none" for opt in sub_opts]
    batch_texts = concept_targets + opt_queries + q_toks
    all_vecs = embedder.encode(batch_texts)

    n_ct = len(concept_targets)
    n_opt = len(opt_queries)

    ct_vecs = all_vecs[:n_ct]
    o_vecs = all_vecs[n_ct : n_ct + n_opt]
    q_vecs = all_vecs[n_ct + n_opt :]

    # Option-only dense support & margin against memory + DeltaLedger observed entities
    sim_mat = o_vecs @ ct_vecs.T
    opt_max_sims = np.max(sim_mat, axis=1)
    chosen_idx = min(max(sub_index, 0), len(opt_max_sims) - 1)
    chosen_sim = float(opt_max_sims[chosen_idx])
    other_sims = [float(opt_max_sims[j]) for j in range(len(opt_max_sims)) if j != chosen_idx]
    runner_up = max(other_sims) if other_sims else chosen_sim
    opt_margin = chosen_sim - runner_up

    # 25th-percentile & mean semantic concept grounding against memory + DeltaLedger entities
    if len(q_vecs) > 0 and len(ct_vecs) > 0:
        c_sim = q_vecs @ ct_vecs.T  # [n_qtoks, n_ct]
        best_per_tok = np.max(c_sim, axis=1)
        q_sem_min = float(np.percentile(best_per_tok, 25))
        q_sem_mean = float(np.mean(best_per_tok))
    else:
        q_sem_min = chosen_sim
        q_sem_mean = chosen_sim

    return (
        round(chosen_sim, 4),
        round(opt_margin, 4),
        round(q_sem_min, 4),
        round(q_sem_mean, 4),
    )


def _delta_logit(sub_logits: list[float]) -> float:
    if len(sub_logits) < 2:
        return 0.0
    s = sorted(sub_logits, reverse=True)
    return float(max(0.0, s[0] - s[1]))


def _m_ans(item: CalibRawItem) -> float | None:
    if item.abstain_logit is None or not item.sub_logits:
        return None
    return float(max(item.sub_logits) - item.abstain_logit)


def _sigmoid(x: float) -> float:
    x_c = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


def _fit_temperature_nll(cal_items: list[CalibRawItem]) -> float:
    """Fits scalar temperature T > 0 by exact 1D NLL grid search on cal_v1 Known substantive logits."""
    known_with_logits = [
        it for it in cal_items
        if it.is_known and len(it.sub_logits) >= 2 and 0 <= it.gold_index < len(it.sub_logits)
    ]
    if not known_with_logits:
        return 1.0
    best_t = 1.0
    best_nll = 1e18
    for t_cand in np.linspace(0.35, 4.5, 84):
        nll = 0.0
        for it in known_with_logits:
            arr = np.array(it.sub_logits, dtype=np.float64)
            scaled = (arr - np.max(arr)) / float(t_cand)
            probs = np.exp(scaled)
            probs /= np.sum(probs)
            nll -= math.log(max(float(probs[it.gold_index]), 1e-9))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    return round(best_t, 4)


def _fit_mans_drift_model(items: list[CalibRawItem]) -> tuple[np.ndarray, float, float, float]:
    """Fits regime drift baseline `m_hat = a0 + a1*vis + a2*I[causal_horizon_s > 3600s]`
    strictly on Known calibration items (zero artificial linear penalty across short 24s-600s clips!)
    plus visual-branch substantive margin center/scale for 4-option visual verification parity.
    """
    vis_deltas = [_delta_logit(it.sub_logits) for it in items if it.is_known and it.used_visual and len(it.sub_logits) >= 2]
    med_dv = float(np.median(vis_deltas)) if vis_deltas else 1.5
    std_dv = float(max(np.std(vis_deltas), 0.75)) if len(vis_deltas) >= 4 else 1.25

    known = [it for it in items if it.is_known and _m_ans(it) is not None]
    if len(known) < 6:
        all_m = [m for it in items if (m := _m_ans(it)) is not None]
        med = float(np.median(all_m)) if all_m else 0.0
        sd = float(max(np.std(all_m), 1.0)) if len(all_m) >= 4 else 2.0
        return np.array([med, 0.0, 0.0], dtype=np.float64), sd, med_dv, std_dv

    Z = np.array(
        [[1.0, 1.0 if it.used_visual else 0.0, 1.0 if it.causal_horizon_s > 3600.0 else 0.0] for it in known],
        dtype=np.float64,
    )
    m_vals = np.array([float(_m_ans(it)) for it in known], dtype=np.float64)
    reg = np.diag([0.0, 0.05, 0.05])
    theta = np.linalg.solve(Z.T @ Z + reg, Z.T @ m_vals)
    resid = m_vals - Z @ theta
    scale = float(max(np.std(resid), 0.75))
    return theta, scale, med_dv, std_dv


def _finite_sample_conformal_quantile(neg_scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal quantile q_hat over calibration negative acceptability scores."""
    n = len(neg_scores)
    if n == 0:
        return 0.0
    s_sorted = np.sort(neg_scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = max(1, min(k, n))
    return float(s_sorted[k - 1])


def _fit_nonneg_weights(
    X: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    prior_w: np.ndarray,
    reg_lambda: float,
    zero_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly convex non-negative monotone weights (`w >= 0, sum(w) = 1`) on natively [0, 1] features."""
    if len(X) < 4:
        w = prior_w.copy()
        if zero_mask is not None:
            w[zero_mask] = 0.0
        return w / max(float(np.sum(w)), 1e-8)

    sw = sample_w / max(float(np.sum(sample_w)), 1e-9)
    x_bar = sw @ X
    y_bar = float(sw @ y)
    Xc = X - x_bar[None, :]
    yc = y - y_bar

    H = (Xc * sw[:, None]).T @ Xc + reg_lambda * np.eye(X.shape[1], dtype=np.float64)
    g0 = (Xc * sw[:, None]).T @ yc + reg_lambda * prior_w
    L = max(float(np.linalg.norm(H, ord="fro")), 1e-3)
    lr = 1.0 / L

    w = prior_w.copy()
    if zero_mask is not None:
        w[zero_mask] = 0.0
    for _ in range(300):
        grad = H @ w - g0
        w = np.maximum(0.0, w - lr * grad)
        if zero_mask is not None:
            w[zero_mask] = 0.0

    w_sum = float(np.sum(w))
    if w_sum <= 1e-8:
        w = prior_w.copy()
        if zero_mask is not None:
            w[zero_mask] = 0.0
        w /= max(float(np.sum(w)), 1e-8)
    else:
        w /= w_sum
    return w


class CalibMemCalibrator:
    """Horizon-calibrated logit + BGE semantic concept split-conformal deferral on `cal_v1`."""

    def __init__(self, cm_cfg: dict[str, Any]) -> None:
        self.cfg = cm_cfg
        self.alpha: float = float(cm_cfg.get("alpha", 0.42))
        self.alpha_visual: float = float(cm_cfg.get("alpha_visual", self.alpha))
        self.alpha_text: float = float(cm_cfg.get("alpha_text", self.alpha))
        self.conformal_scope: str = str(cm_cfg.get("conformal_scope", "all_neg"))
        self.per_branch: bool = bool(cm_cfg.get("per_branch_quantile", False))
        self.cv_select_alpha: bool = bool(cm_cfg.get("cv_select_alpha", False))
        self.branch_cv_alpha: bool = bool(cm_cfg.get("branch_cv_alpha", False))
        self.compact_3_signal: bool = bool(cm_cfg.get("compact_3_signal", False))
        self.unified_substantive: bool = bool(cm_cfg.get("unified_substantive", True))
        self.uncalibrated_margin_only: bool = bool(cm_cfg.get("uncalibrated_margin_only", False))
        self.reg_lambda: float = float(cm_cfg.get("reg_lambda", 0.15))
        self.gamma_gap: float = float(cm_cfg.get("gamma_gap", 0.45))

        self.temperature: float = 1.0
        self.drift_theta: np.ndarray = np.zeros(3, dtype=np.float64)
        self.drift_scale: float = 2.0
        self.med_delta_vis: float = 1.5
        self.std_delta_vis: float = 1.25
        self.w: np.ndarray = (_PRIOR_3 if self.compact_3_signal else _PRIOR_5).copy()

        self.q_global: float = 0.5
        self.q_visual: float = 0.5
        self.q_text: float = 0.5
        self.diagnostics: dict[str, Any] = {}

    def _cov_multiplier(self, item: CalibRawItem) -> float:
        if item.zero_coverage:
            return 0.0
        cov = float(np.clip(item.c_cov, 0.0, 1.0))
        if item.is_partial_gap:
            return cov * (1.0 - self.gamma_gap)
        return cov

    def _featurize(
        self,
        item: CalibRawItem,
        temperature: float,
        drift_theta: np.ndarray,
        drift_scale: float,
        med_dv: float,
        std_dv: float,
    ) -> np.ndarray:
        dl = _delta_logit(item.sub_logits)
        c_margin = math.tanh(dl / max(2.0 * temperature, 1e-3))
        ma = _m_ans(item)
        if ma is not None:
            z = np.array(
                [1.0, 1.0 if item.used_visual else 0.0, 1.0 if item.causal_horizon_s > 3600.0 else 0.0],
                dtype=np.float64,
            )
            m_hat = float(z @ drift_theta)
            c_m_ans = _sigmoid((ma - m_hat) / max(drift_scale, 0.75))
        else:
            # 4-option visual verification parity: same sigmoid-standardized [0, 1] scale centered at 0.50!
            c_m_ans = _sigmoid((dl - med_dv) / max(std_dv, 0.75))
        raw_sem = 0.50 * float(item.q_sem_min) + 0.50 * float(item.q_sem_mean)
        c_sem = float(np.clip((raw_sem - 0.50) / 0.35, 0.0, 1.0))
        c_dense = float(np.clip((item.top1_dense_sim - 0.35) / 0.50, 0.0, 1.0))
        c_opt_dense = float(np.clip((item.opt_dense_sim - 0.35) / 0.50, 0.0, 1.0))
        c_opt_align = 0.5 * c_opt_dense + 0.5 * _sigmoid(8.0 * float(item.opt_margin_sim))
        return np.array([float(c_m_ans), float(c_margin), c_sem, c_dense, float(c_opt_align)], dtype=np.float64)

    def _fit_weights(
        self,
        items: list[CalibRawItem],
        X: np.ndarray,
        y: np.ndarray,
        sw: np.ndarray,
    ) -> np.ndarray:
        cov_m = np.array([not it.is_partial_gap for it in items], dtype=bool)
        if int(np.sum(cov_m)) < 8:
            cov_m = np.ones(len(items), dtype=bool)
        prior = _PRIOR_3 if self.compact_3_signal else _PRIOR_5
        z_mask = np.array([False, False, False, True, True], dtype=bool) if self.compact_3_signal else None
        return _fit_nonneg_weights(X[cov_m], y[cov_m], sw[cov_m], prior, self.reg_lambda, zero_mask=z_mask)

    def _eval_oof_metrics(
        self,
        cal_items: list[CalibRawItem],
        active: list[CalibRawItem],
        cal_scores: np.ndarray,
        q_vis: float,
        q_txt: float,
    ) -> tuple[float, float, float, float]:
        k_tot = max(sum(1 for it in cal_items if it.is_known), 1)
        n_tot = max(sum(1 for it in cal_items if not it.is_known), 1)
        k_corr = 0
        n_abst = 0
        sub_tot: dict[str, int] = {}
        sub_abst: dict[str, int] = {}

        for it in cal_items:
            if not it.is_known:
                st = it.negative_subtype or "unknown"
                sub_tot[st] = sub_tot.get(st, 0) + 1
                if it.zero_coverage:
                    n_abst += 1
                    sub_abst[st] = sub_abst.get(st, 0) + 1

        for it, sc in zip(active, cal_scores):
            q_t = q_vis if it.used_visual else q_txt
            deferred = (sc <= q_t)
            if it.is_known:
                if not deferred:
                    pred = it.sub_index if self.unified_substantive else it.raw_pred_index
                    if pred == it.gold_index:
                        k_corr += 1
            else:
                st = it.negative_subtype or "unknown"
                if deferred or ((not self.unified_substantive) and it.raw_pred_index == it.abstention_index):
                    n_abst += 1
                    sub_abst[st] = sub_abst.get(st, 0) + 1

        ka = k_corr / k_tot
        ar = n_abst / n_tot
        h = (2.0 * ka * ar / (ka + ar)) if (ka + ar) > 0 else 0.0
        worst_sub = min((sub_abst.get(st, 0) / cnt for st, cnt in sub_tot.items() if cnt > 0), default=ar)
        return (ka, ar, h, worst_sub)

    def _compute_thresholds(
        self,
        cal_items: list[CalibRawItem],
        active: list[CalibRawItem],
        cal_scores: np.ndarray,
        alpha: float,
        alpha_vis: float | None = None,
        alpha_txt: float | None = None,
    ) -> tuple[float, float, float]:
        is_neg = np.array([not it.is_known for it in active], dtype=bool)
        is_vis = np.array([it.used_visual for it in active], dtype=bool)
        n_zero_neg = sum(1 for it in cal_items if (not it.is_known) and it.zero_coverage)

        if self.conformal_scope == "all_neg" and n_zero_neg > 0:
            neg_all = np.concatenate([np.zeros(n_zero_neg, dtype=np.float64), cal_scores[is_neg]])
        else:
            neg_all = cal_scores[is_neg]

        q_glob = _finite_sample_conformal_quantile(neg_all, alpha)

        if self.per_branch or (alpha_vis is not None and alpha_txt is not None):
            # Ordered global-pool split-conformal quantiles: both branches draw from the full n_neg pool
            # with alpha_vis >= alpha_txt (reflecting C3's pre-verified visual prior), guaranteeing
            # q_vis <= q_txt and eliminating small-sample visual-negative quantile inversion!
            av = alpha if alpha_vis is None else alpha_vis
            at = alpha if alpha_txt is None else alpha_txt
            q_vis = _finite_sample_conformal_quantile(neg_all, max(av, at))
            q_txt = _finite_sample_conformal_quantile(neg_all, min(av, at))
        else:
            q_vis = q_glob
            q_txt = q_glob
        return (q_glob, q_vis, q_txt)

    def fit(self, cal_items: list[CalibRawItem]) -> dict[str, Any]:
        active = [it for it in cal_items if not it.zero_coverage]
        if len(active) < 8:
            self.diagnostics = {"cal_n_total": len(cal_items), "cal_n_active": len(active), "status": "insufficient_cal"}
            return self.diagnostics

        self.temperature = _fit_temperature_nll(active)

        if self.uncalibrated_margin_only:
            self.q_global = float(self.cfg.get("raw_margin_threshold", 0.58))
            self.q_visual = self.q_global
            self.q_text = self.q_global
            self.diagnostics = {"mode": "uncalibrated_margin_only", "raw_margin_threshold": self.q_global}
            return self.diagnostics

        cov_mults = np.array([self._cov_multiplier(it) for it in active], dtype=np.float64)
        y = np.array(
            [1.0 if (it.is_known and it.sub_index == it.gold_index) else (0.55 if it.is_known else 0.0) for it in active],
            dtype=np.float64,
        )
        sw = np.array(
            [1.6 if (it.is_known and it.sub_index == it.gold_index) else (0.8 if it.is_known else 2.2) for it in active],
            dtype=np.float64,
        )

        # Episode-block-stratified 5-fold OOF strictly inside cal_v1:
        # Splits multi-day streams by their disjoint 1-hour episode blocks and stratifies by horizon
        # so EVERY OOF fold sees both short clips and multi-day horizons (zero Fold-0 extrapolation!).
        ep_keys: list[str] = []
        ep_horizons: dict[str, list[float]] = {}
        for it in active:
            ek = f"{it.stream_id}__h{int(it.parsed_tq // 3600)}" if it.causal_horizon_s > 1800.0 else it.stream_id
            ep_keys.append(ek)
            ep_horizons.setdefault(ek, []).append(it.causal_horizon_s)
        sorted_eps = sorted(ep_horizons.keys(), key=lambda k: (float(np.median(ep_horizons[k])), k))
        n_folds = min(5, max(2, len(sorted_eps)))
        ep_to_fold = {ek: (i % n_folds) for i, ek in enumerate(sorted_eps)}
        folds = np.array([ep_to_fold[ek] for ek in ep_keys], dtype=np.int32)
        oof_scores = np.zeros(len(active), dtype=np.float64)

        for f in range(n_folds):
            va_idx = [i for i in range(len(active)) if folds[i] == f]
            tr_idx = [i for i in range(len(active)) if folds[i] != f]
            if len(tr_idx) < 6 or not va_idx:
                continue
            tr_items = [active[i] for i in tr_idx]
            th_f, sc_f, mdv_f, sdv_f = _fit_mans_drift_model(tr_items)
            X_tr = np.stack([self._featurize(active[i], self.temperature, th_f, sc_f, mdv_f, sdv_f) for i in tr_idx], axis=0)
            w_f = self._fit_weights(tr_items, X_tr, y[tr_idx], sw[tr_idx])
            for i in va_idx:
                x_i = self._featurize(active[i], self.temperature, th_f, sc_f, mdv_f, sdv_f)
                oof_scores[i] = float(cov_mults[i] * float(x_i @ w_f))

        # Fit final drift baseline and weights on all active cal_v1 items
        self.drift_theta, self.drift_scale, self.med_delta_vis, self.std_delta_vis = _fit_mans_drift_model(active)
        X_all = np.stack(
            [self._featurize(it, self.temperature, self.drift_theta, self.drift_scale, self.med_delta_vis, self.std_delta_vis) for it in active],
            axis=0,
        )
        self.w = self._fit_weights(active, X_all, y, sw)
        full_scores = cov_mults * (X_all @ self.w)

        cal_scores = oof_scores
        cand_alphas = [0.24, 0.30, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56]
        alpha_curve: dict[str, dict[str, float]] = {}
        for a_c in cand_alphas:
            qg_c, qv_c, qt_c = self._compute_thresholds(cal_items, active, cal_scores, a_c)
            ka_c, ar_c, h_c, wsub_c = self._eval_oof_metrics(cal_items, active, cal_scores, qv_c, qt_c)
            alpha_curve[f"{a_c:.2f}"] = {
                "q": round(qg_c, 4),
                "ka": round(ka_c, 4),
                "ar": round(ar_c, 4),
                "h": round(h_c, 4),
                "wsub": round(wsub_c, 4),
            }

        if self.branch_cv_alpha:
            best_obj = -1.0
            chosen_av, chosen_at = 0.52, 0.38
            min_cal_ar = float(self.cfg.get("min_cal_ar", 0.62))
            fb_best, fb_pair = -1.0, (0.52, 0.38)
            for av in [0.46, 0.50, 0.54, 0.58]:
                for at in [0.32, 0.36, 0.40, 0.44]:
                    if av < at:
                        continue
                    _, qv_c, qt_c = self._compute_thresholds(cal_items, active, cal_scores, 0.5 * (av + at), av, at)
                    _, ar_c, h_c, wsub_c = self._eval_oof_metrics(cal_items, active, cal_scores, qv_c, qt_c)
                    obj = h_c + 0.08 * wsub_c
                    if obj > fb_best:
                        fb_best, fb_pair = obj, (av, at)
                    if ar_c >= min_cal_ar and obj > best_obj:
                        best_obj, chosen_av, chosen_at = obj, av, at
            if best_obj < 0.0:
                chosen_av, chosen_at = fb_pair
            self.alpha_visual, self.alpha_text = chosen_av, chosen_at
            self.alpha = round(0.5 * (chosen_av + chosen_at), 4)
            self.q_global, self.q_visual, self.q_text = self._compute_thresholds(
                cal_items, active, cal_scores, self.alpha, self.alpha_visual, self.alpha_text
            )
        elif self.cv_select_alpha:
            best_obj = -1.0
            chosen_alpha = self.alpha
            min_cal_ar = float(self.cfg.get("min_cal_ar", 0.60))
            fb_best_obj = -1.0
            fb_alpha = self.alpha
            for a_c in cand_alphas:
                row = alpha_curve[f"{a_c:.2f}"]
                obj = row["h"] + 0.08 * row["wsub"]
                if obj > fb_best_obj:
                    fb_best_obj = obj
                    fb_alpha = a_c
                if row["ar"] >= min_cal_ar and obj > best_obj:
                    best_obj = obj
                    chosen_alpha = a_c
            self.alpha = chosen_alpha if best_obj >= 0.0 else fb_alpha
            self.alpha_visual = self.alpha
            self.alpha_text = self.alpha
            self.q_global, self.q_visual, self.q_text = self._compute_thresholds(
                cal_items, active, cal_scores, self.alpha
            )
        else:
            self.q_global, self.q_visual, self.q_text = self._compute_thresholds(
                cal_items, active, cal_scores, self.alpha, self.alpha_visual, self.alpha_text
            )

        cal_ka, cal_ar, cal_h, cal_wsub = self._eval_oof_metrics(
            cal_items, active, cal_scores, self.q_visual, self.q_text
        )

        # Compute calibration AUC audit (OOF vs full-fit) to verify zero OOF distortion
        k_oof = [float(s) for it, s in zip(active, oof_scores) if it.is_known]
        n_oof = [0.0] * sum(1 for it in cal_items if (not it.is_known) and it.zero_coverage) + [
            float(s) for it, s in zip(active, oof_scores) if not it.is_known
        ]
        oof_auc = (
            sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in k_oof for b in n_oof)
            / max(len(k_oof) * len(n_oof), 1)
        )
        k_ful = [float(s) for it, s in zip(active, full_scores) if it.is_known]
        n_ful = [0.0] * sum(1 for it in cal_items if (not it.is_known) and it.zero_coverage) + [
            float(s) for it, s in zip(active, full_scores) if not it.is_known
        ]
        full_auc = (
            sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in k_ful for b in n_ful)
            / max(len(k_ful) * len(n_ful), 1)
        )

        raw_sub_ka = sum(1 for it in active if it.is_known and it.sub_index == it.gold_index) / max(
            sum(1 for it in cal_items if it.is_known), 1
        )
        is_neg = np.array([not it.is_known for it in active], dtype=bool)
        self.diagnostics = {
            "cal_n_total": len(cal_items),
            "cal_n_active": len(active),
            "cal_n_neg_active": int(np.sum(is_neg)),
            "cal_n_neg_zero_cov": sum(1 for it in cal_items if (not it.is_known) and it.zero_coverage),
            "cal_raw_sub_ka": round(raw_sub_ka, 4),
            "cal_oof_auc": round(oof_auc, 4),
            "cal_full_auc": round(full_auc, 4),
            "cal_oof_known_med": round(float(np.median(k_oof)) if k_oof else 0.0, 4),
            "cal_oof_neg_med": round(float(np.median(n_oof)) if n_oof else 0.0, 4),
            "fitted_temperature": self.temperature,
            "drift_theta": [round(float(v), 4) for v in self.drift_theta.tolist()],
            "drift_scale": round(self.drift_scale, 4),
            "conformal_scope": self.conformal_scope,
            "compact_3_signal": self.compact_3_signal,
            "alpha": self.alpha,
            "alpha_visual": self.alpha_visual,
            "alpha_text": self.alpha_text,
            "per_branch": self.per_branch or self.branch_cv_alpha,
            "unified_substantive": self.unified_substantive,
            "q_global": round(self.q_global, 4),
            "q_visual": round(self.q_visual, 4),
            "q_text": round(self.q_text, 4),
            "cal_oof_ka": round(cal_ka, 4),
            "cal_oof_ar": round(cal_ar, 4),
            "cal_oof_h": round(cal_h, 4),
            "cal_oof_worst_sub_ar": round(cal_wsub, 4),
            "cal_oof_curve": alpha_curve,
            "weights": {name: round(float(val), 4) for name, val in zip(_FEAT_NAMES, self.w)},
        }
        return self.diagnostics

    def score_and_decide(self, item: CalibRawItem) -> tuple[int, float, bool]:
        """Returns `(final_pred_index, calibrated_confidence, deferred_to_abstain)` with zero extra LLM calls."""
        if item.zero_coverage:
            return (item.abstention_index, 0.0, True)

        if self.uncalibrated_margin_only:
            raw_m = _sigmoid(_delta_logit(item.sub_logits))
            if raw_m <= self.q_global:
                return (item.abstention_index, round(raw_m, 4), True)
            pred_idx = item.sub_index if self.unified_substantive else item.raw_pred_index
            return (pred_idx, round(raw_m, 4), pred_idx == item.abstention_index)

        x = self._featurize(item, self.temperature, self.drift_theta, self.drift_scale, self.med_delta_vis, self.std_delta_vis)
        score = float(self._cov_multiplier(item) * float(x @ self.w))
        q_thr = self.q_visual if item.used_visual else self.q_text
        conf_norm = round(_sigmoid((score - q_thr) * 8.0), 4)

        if score <= q_thr:
            return (item.abstention_index, conf_norm, True)

        if self.unified_substantive:
            return (item.sub_index, conf_norm, False)
        return (item.raw_pred_index, conf_norm, item.raw_pred_index == item.abstention_index)
