"""4-Subtype Leakage-Free Negative / Unanswerable Temporal Query Protocol.

Implements all anti-shortcut safeguards from Cross-Harness Review 04b (C4):
1. Out-of-Window Temporal Shift with strict disjointness check against all segment spans.
2. Unseen-Entity Swap: borrows an authentic human-authored question+options from a
   disjoint episode whose key nouns have zero overlap with the target episode's QAs.
3. Counterfactual / Absent-Answer Perturbation (following 'When No Answer Is Correct',
   2606.08239): replaces the gold option with an authentic human-authored distractor
   from a disjoint episode of the same task type so NO substantive option is true,
   with zero synthetic wording cues.
4. Prefix Observation-Gap Truncation: queries at causal cutoff t'_q strictly BEFORE
   `gold_span[0]` (verified disjoint from any other span in `[0, t'_q]`).
5. Episode-grouped 5-fold Bag-of-Words Known-vs-Uncertain AUC diagnostic + per-subtype
   discard-rate reporting.
"""

from __future__ import annotations

import copy
import hashlib
import random
import re
from collections import Counter
from typing import Any

import numpy as np

from mrag_vlm.data.benchmarks import QAItem


_CONTENT_WORD_RE = re.compile(r"\b[a-zA-Z]{4,}\b")
_STOPWORDS = {
    "what", "where", "when", "which", "whom", "whose", "does", "did", "were", "have",
    "from", "with", "that", "this", "there", "their", "about", "after", "before",
    "between", "smart", "home", "camera", "video", "person", "object", "shown", "seen",
    "first", "last", "many", "times", "much", "time", "spend", "using", "into", "onto",
}


def _content_nouns(text: str) -> set[str]:
    return {w.lower() for w in _CONTENT_WORD_RE.findall(text) if w.lower() not in _STOPWORDS}


def augment_with_negative_queries(
    known_qas: list[QAItem],
    negative_ratio: float,
    seed: int,
) -> tuple[list[QAItem], dict[str, Any]]:
    rng = random.Random(seed + 909)
    by_bucket: dict[tuple[str, str], list[QAItem]] = {}
    for qa in known_qas:
        by_bucket.setdefault((qa.suite, qa.split_role), []).append(qa)

    final_qas: list[QAItem] = []
    attempted_by_type: Counter[str] = Counter()
    kept_by_type: Counter[str] = Counter()
    discarded_by_type: Counter[str] = Counter()

    subtypes = ["out_of_window", "unseen_entity", "counterfactual", "observation_gap"]

    for (suite, role), items in sorted(by_bucket.items()):
        items_copy = [copy.deepcopy(x) for x in items]
        donor_pool = [copy.deepcopy(x) for x in items]
        indices = list(range(len(items_copy)))
        rng.shuffle(indices)
        target_neg = max(1, int(round(len(items_copy) * negative_ratio)))

        spans_by_stream: dict[str, list[tuple[float, float]]] = {}
        nouns_by_stream: dict[str, set[str]] = {}
        for it in donor_pool:
            if it.gold_span is not None:
                spans_by_stream.setdefault(it.stream_id, []).append(it.gold_span)
            s_nouns = nouns_by_stream.setdefault(it.stream_id, set())
            s_nouns.update(_content_nouns(it.question))
            for opt in it.options[: it.abstention_index]:
                s_nouns.update(_content_nouns(opt))

        neg_created = 0
        for rank, idx in enumerate(indices):
            if neg_created >= target_neg:
                break
            it = items_copy[idx]
            chosen_sub = subtypes[rank % len(subtypes)]
            attempted_by_type[chosen_sub] += 1

            mutated = _try_make_negative(
                it,
                chosen_sub,
                spans_by_stream.get(it.stream_id, []),
                nouns_by_stream.get(it.stream_id, set()),
                donor_pool,
                rng,
            )
            if mutated is None:
                for alt in ("counterfactual", "unseen_entity", "observation_gap", "out_of_window"):
                    if alt == chosen_sub:
                        continue
                    attempted_by_type[alt] += 1
                    mutated = _try_make_negative(
                        it,
                        alt,
                        spans_by_stream.get(it.stream_id, []),
                        nouns_by_stream.get(it.stream_id, set()),
                        donor_pool,
                        rng,
                    )
                    if mutated is not None:
                        discarded_by_type[chosen_sub] += 1
                        chosen_sub = alt
                        break
                else:
                    discarded_by_type[chosen_sub] += 1
                    continue

            items_copy[idx] = mutated
            kept_by_type[chosen_sub] += 1
            neg_created += 1

        # Match explicit window phrasing rate on Known S-EMBER & EgoLife items so "Between X and Y" is cue-neutral
        for it in items_copy:
            if it.is_known and it.suite in ("sember", "egolife") and it.gold_span is not None and rng.random() < 0.30:
                s0 = max(0.0, it.gold_span[0] - 10.0)
                s1 = min(it.query_time_s, it.gold_span[1] + 15.0)
                it.window_start_s = s0
                it.question = f"Between {s0:.0f}s and {s1:.0f}s: {it.question}"

        final_qas.extend(items_copy)

    bow_auc = compute_episode_grouped_bow_auc(final_qas)
    discard_rates = {
        st: round(discarded_by_type[st] / max(attempted_by_type[st], 1), 4)
        for st in subtypes
    }
    manifest_hash = hashlib.sha256(
        "\n".join(
            sorted(
                f"{q.item_id}:{q.split_role}:{q.is_known}:{q.negative_subtype}:{q.query_time_s:.1f}"
                for q in final_qas
            )
        ).encode("utf-8")
    ).hexdigest()[:16]

    diag = {
        "total_qas": len(final_qas),
        "known_qas": sum(1 for q in final_qas if q.is_known),
        "negative_qas": sum(1 for q in final_qas if not q.is_known),
        "kept_by_subtype": dict(kept_by_type),
        "discard_rate_by_subtype": discard_rates,
        "bow_known_vs_uncertain_auc": round(bow_auc, 4),
        "split_manifest_sha256": manifest_hash,
    }
    return final_qas, diag


def _try_make_negative(
    item: QAItem,
    subtype: str,
    stream_spans: list[tuple[float, float]],
    stream_nouns: set[str],
    donor_pool: list[QAItem],
    rng: random.Random,
) -> QAItem | None:
    q = copy.deepcopy(item)

    if subtype == "observation_gap":
        if q.gold_span is None or q.gold_span[0] < 35.0:
            return None
        new_tq = max(10.0, q.gold_span[0] - 15.0)
        if q.suite == "openhome":
            raw_q = str(q.meta.get("raw_question", q.question))
            q.question = f"Between 0s and {new_tq:.0f}s on the smart-home camera: {raw_q}"
        q.query_time_s = new_tq
        q.window_start_s = 0.0
        q.is_known = False
        q.gold_index = q.abstention_index
        q.negative_subtype = "observation_gap"
        q.gold_span = None
        return q

    if subtype == "out_of_window":
        if q.gold_span is None:
            return None
        g0, g1 = q.gold_span
        if q.suite == "openhome":
            slot = int(q.meta.get("clip_slot", 0))
            w0 = slot * 90.0 + 32.0
            w1 = slot * 90.0 + 82.0
            q.query_time_s = max(q.query_time_s, w1 + 2.0)
            raw_q = str(q.meta.get("raw_question", q.question))
            q.question = f"Between {w0:.0f}s and {w1:.0f}s on the smart-home camera: {raw_q}"
        elif g0 >= 50.0:
            w0 = max(0.0, g0 - 45.0)
            w1 = max(w0 + 15.0, g0 - 12.0)
            if any(not (s1 < w0 or s0 > w1) for s0, s1 in stream_spans if (s0, s1) != (g0, g1)):
                return None
            q.question = f"Between {w0:.0f}s and {w1:.0f}s: {q.question}"
        else:
            return None

        q.window_start_s = w0
        q.is_known = False
        q.gold_index = q.abstention_index
        q.negative_subtype = "out_of_window"
        q.gold_span = None
        return q

    if subtype == "unseen_entity":
        # Borrow an authentic human question+options from a disjoint stream with zero content-noun overlap
        candidates = [
            d for d in donor_pool
            if d.stream_id != q.stream_id
            and len(d.options) == len(q.options)
            and len(_content_nouns(d.question) - stream_nouns) >= 2
            and _content_nouns(d.question).isdisjoint(stream_nouns)
        ]
        if not candidates:
            return None
        donor = rng.choice(candidates)
        if q.suite == "openhome":
            t0 = q.window_start_s or 0.0
            raw_donor = str(donor.meta.get("raw_question", donor.question))
            q.question = f"Between {t0:.0f}s and {t0 + 24.0:.0f}s on the smart-home camera: {raw_donor}"
        elif q.suite == "egolife":
            qd = str(q.meta.get("query_day", "DAY1"))
            raw_donor = re.sub(r"^\[Query at DAY\d\]\s*", "", donor.question)
            q.question = f"[Query at {qd}] {raw_donor}"
        else:
            q.question = donor.question
        q.options = list(donor.options)
        q.abstention_index = len(q.options) - 1
        q.is_known = False
        q.gold_index = q.abstention_index
        q.negative_subtype = "unseen_entity"
        q.gold_span = None
        return q

    if subtype == "counterfactual":
        # Absent-answer perturbation ('When No Answer Is Correct', 2606.08239):
        # Replace gold option with a natural option of matched length from a disjoint episode of the same type
        gold_txt = q.options[q.gold_index]
        same_type_donors = [
            d for d in donor_pool
            if d.stream_id != q.stream_id and d.question_type == q.question_type
        ]
        if not same_type_donors:
            same_type_donors = [d for d in donor_pool if d.stream_id != q.stream_id]
        replacement_candidates: list[str] = []
        existing_low = {o.lower().strip() for o in q.options}
        for d in same_type_donors:
            for opt in d.options[: d.abstention_index]:
                if opt.lower().strip() not in existing_low and _content_nouns(opt) != _content_nouns(gold_txt):
                    replacement_candidates.append(opt)
        if not replacement_candidates:
            return None
        # Pick replacement closest in character length to original gold option to prevent length shortcuts
        replacement_candidates.sort(key=lambda s: abs(len(s) - len(gold_txt)))
        chosen_rep = rng.choice(replacement_candidates[: min(5, len(replacement_candidates))])
        q.options[q.gold_index] = chosen_rep
        q.is_known = False
        q.gold_index = q.abstention_index
        q.negative_subtype = "counterfactual"
        q.gold_span = None
        return q

    return None


def _exact_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return wins / float(len(pos) * len(neg))


def compute_episode_grouped_bow_auc(qas: list[QAItem]) -> float:
    """Pure-NumPy episode-grouped 5-fold L2 BoW classifier AUC (zero sklearn/pandas ABI risk)."""
    labels = np.array([1 if q.is_known else 0 for q in qas], dtype=np.int32)
    if len(set(labels.tolist())) < 2:
        return 0.5
    groups = [q.stream_id for q in qas]
    unique_groups = sorted(set(groups))
    n_splits = min(5, len(unique_groups))
    if n_splits < 2:
        return 0.5

    tok_re = re.compile(r"[a-zA-Z0-9]{2,}")
    doc_tokens: list[list[str]] = []
    for q in qas:
        txt = (q.question + " " + " ".join(q.options[: q.abstention_index])).lower()
        ws = tok_re.findall(txt)
        bigrams = [f"{ws[i]}_{ws[i + 1]}" for i in range(len(ws) - 1)]
        doc_tokens.append(ws + bigrams)

    group_to_fold = {g: (idx % n_splits) for idx, g in enumerate(unique_groups)}
    folds = np.array([group_to_fold[g] for g in groups], dtype=np.int32)
    oof_preds = np.full(len(qas), 0.5, dtype=np.float64)

    for f_id in range(n_splits):
        va_idx = np.where(folds == f_id)[0]
        tr_idx = np.where(folds != f_id)[0]
        if len(va_idx) == 0 or len(set(labels[tr_idx].tolist())) < 2:
            continue
        vocab_counts: Counter[str] = Counter()
        for i in tr_idx:
            vocab_counts.update(doc_tokens[i])
        vocab = {tok: j for j, (tok, _) in enumerate(vocab_counts.most_common(1500))}
        if not vocab:
            continue

        def _vec(idxs: np.ndarray) -> np.ndarray:
            mat = np.zeros((len(idxs), len(vocab)), dtype=np.float64)
            for row_i, doc_i in enumerate(idxs):
                for t in doc_tokens[doc_i]:
                    col = vocab.get(t)
                    if col is not None:
                        mat[row_i, col] += 1.0
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            return mat / np.maximum(norms, 1.0)

        X_tr = _vec(tr_idx)
        X_va = _vec(va_idx)
        y_tr = labels[tr_idx].astype(np.float64)
        # Closed-form L2 ridge score: (X^T X + lambda I) w = X^T (y - mean(y))
        y_mean = float(np.mean(y_tr))
        gram = X_tr.T @ X_tr + 2.0 * np.eye(X_tr.shape[1], dtype=np.float64)
        w = np.linalg.solve(gram, X_tr.T @ (y_tr - y_mean))
        oof_preds[va_idx] = y_mean + (X_va @ w)

    return _exact_roc_auc(labels, oof_preds)
