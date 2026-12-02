"""Verified public benchmark loaders (OpenHome, S-EMBER, EgoLife-Jake).

Enforces Playbook Compute Rule 7 (verifies exact published counts before running),
Stage 2 Rule 1 & Stage 5 Rule 1 (SPLIT_LOCK_SEED=42 keeps test_v1 strictly isolated
from non-test episodes across all multi-seed runs), zero-shot non-face-ID EgoLife
filtering, and strict causal prefix timestamps.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import io
import json
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ABSTENTION_OPTION = "Cannot be determined / Not observed in the queried timeframe."

# Fixed lock seed ensuring test_v1 never overlaps with cal/val across any experiment seed (42, 1337, 2026)
SPLIT_LOCK_SEED = 42

PUBLISHED_COUNTS = {
    "openhome_qa": 2254,
    "openhome_videos": 1118,
    "sember_mcq_qa": 9429,
    "egolife_jake_qa": 500,
}

# Personalized household roommate names in EgoLife requiring face-enrollment gallery (EgoIT)
_EGOLIFE_FACE_NAMES_RE = re.compile(r"\b(?:shure|tasha|alice|katrina|lucia|jake)\b", re.IGNORECASE)


@dataclass
class VideoSegment:
    suite: str
    stream_id: str          # Logical continuous stream / episode ID
    segment_id: str         # Individual downloadable MP4 ID (unique per underlying video file)
    video_url: str
    stream_offset_s: float  # Start offset in logical stream timeline (e.g. multi-day seconds)
    est_duration_s: float


@dataclass
class QAItem:
    item_id: str
    suite: str
    split_role: str         # "cal" | "val" | "test"
    stream_id: str
    question_type: str
    question: str
    options: list[str]      # Substantive options + final ABSTENTION_OPTION
    gold_index: int         # Index into options
    abstention_index: int   # Index of ABSTENTION_OPTION (always len(options) - 1)
    is_known: bool          # True = answerable, False = negative/unanswerable
    negative_subtype: str   # "none" | "out_of_window" | "unseen_entity" | "counterfactual" | "observation_gap"
    query_time_s: float     # Strict causal cutoff t_q
    window_start_s: float | None
    gold_span: tuple[float, float] | None
    meta: dict[str, Any] = field(default_factory=dict)


def fetch_bytes_with_retry(url: str, timeout: float = 30.0, retries: int = 4) -> bytes:
    if not url.endswith((".mp4", ".bin", ".zip", ".gz", ".tar")):
        return _fetch_manifest_memo(url)
    return _fetch_bytes_raw(url, timeout=timeout, retries=retries)


@functools.lru_cache(maxsize=32)
def _fetch_manifest_memo(url: str) -> bytes:
    return _fetch_bytes_raw(url, timeout=30.0, retries=4)


def _fetch_bytes_raw(url: str, timeout: float = 30.0, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mrag-vlm-research/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = exc
            time.sleep(1.5 * (2 ** attempt))
    assert last_err is not None
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}") from last_err


def download_file_if_missing(url: str, dest: Path, timeout: float = 60.0) -> Path:
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = fetch_bytes_with_retry(url, timeout=timeout, retries=4)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def _hhmmssff_to_sec(code: str) -> float:
    code = code.strip()
    hh = int(code[0:2])
    mm = int(code[2:4])
    ss = int(code[4:6])
    ff = int(code[6:8]) if len(code) >= 8 else 0
    return hh * 3600.0 + mm * 60.0 + ss + (ff / 100.0)


def load_openhome_suite(cfg: dict[str, Any], split_name: str, seed: int) -> tuple[list[VideoSegment], list[QAItem]]:
    raw = fetch_bytes_with_retry(
        "https://huggingface.co/datasets/wyzelabs/OpenHome/resolve/main/openhome.csv"
    ).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    unique_urls = sorted({r["video_url"] for r in rows})
    assert len(rows) == PUBLISHED_COUNTS["openhome_qa"], (
        f"OpenHome QA count mismatch: got {len(rows)}, expected {PUBLISHED_COUNTS['openhome_qa']}"
    )
    assert len(unique_urls) == PUBLISHED_COUNTS["openhome_videos"], (
        f"OpenHome video count mismatch: got {len(unique_urls)}, expected {PUBLISHED_COUNTS['openhome_videos']}"
    )

    by_url: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_url.setdefault(r["video_url"], []).append(r)

    n_cal = int(cfg["cal_videos"])
    n_val = int(cfg["val_videos"])
    n_test = int(cfg["test_videos"])
    assert n_cal + n_val + n_test <= len(unique_urls), "Requested OpenHome splits exceed dataset videos"

    # 1. Permanently lock non_test_pool vs test_urls with SPLIT_LOCK_SEED
    lock_rng = random.Random(SPLIT_LOCK_SEED + 101)
    locked_urls = list(unique_urls)
    lock_rng.shuffle(locked_urls)
    non_test_pool = list(locked_urls[: n_cal + n_val])
    test_urls = list(locked_urls[n_cal + n_val : n_cal + n_val + n_test])

    # 2. Partition non_test_pool into cal_urls vs val_urls using the run's seed
    if seed != SPLIT_LOCK_SEED:
        seed_rng = random.Random(seed + 1010)
        seed_rng.shuffle(non_test_pool)
    cal_urls = non_test_pool[:n_cal]
    val_urls = non_test_pool[n_cal : n_cal + n_val]

    # Strict episode-level disjointness check across all 3 roles (Playbook Stage 2 Rule 1)
    assert set(cal_urls).isdisjoint(val_urls) and set(val_urls).isdisjoint(test_urls) and set(cal_urls).isdisjoint(test_urls)

    active_eval_urls = val_urls if split_name == "val_v1" else test_urls
    eval_role = "val" if split_name == "val_v1" else "test"

    segments: list[VideoSegment] = []
    qas: list[QAItem] = []

    # Group clips into controlled 4-clip stitched smart-home streams (labelled synthetic stream harness per Playbook §3 Rule 5)
    # with 60s idle gaps so out-of-window and multi-clip temporal queries are genuinely tested alongside per-clip QA.
    for role, url_list in (("cal", cal_urls), (eval_role, active_eval_urls)):
        for idx, url in enumerate(url_list):
            group_idx = idx // 4
            slot_in_group = idx % 4
            stream_id = f"openhome_{role}_stream_{group_idx:03d}"
            offset_s = slot_in_group * 90.0  # 30s active slot + 60s idle gap
            vid_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:12]
            seg_id = f"oh_{vid_hash}"
            segments.append(
                VideoSegment(
                    suite="openhome",
                    stream_id=stream_id,
                    segment_id=seg_id,
                    video_url=url,
                    stream_offset_s=offset_s,
                    est_duration_s=24.0,
                )
            )
            for r in by_url[url]:
                opts = [r["option_A"], r["option_B"], r["option_C"], r["option_D"], ABSTENTION_OPTION]
                gt_idx = ord(r["ground_truth"].strip().upper()[0]) - ord("A")
                t_start = offset_s
                t_end = offset_s + 24.0
                q_text = f"Between {t_start:.0f}s and {t_end:.0f}s on the smart-home camera: {r['question']}"
                qas.append(
                    QAItem(
                        item_id=f"oh_{r['question_id']}",
                        suite="openhome",
                        split_role=role,
                        stream_id=stream_id,
                        question_type=f"{r['category']}:{r['type']}",
                        question=q_text,
                        options=opts,
                        gold_index=gt_idx,
                        abstention_index=4,
                        is_known=True,
                        negative_subtype="none",
                        query_time_s=offset_s + 30.0,
                        window_start_s=t_start,
                        gold_span=(t_start, t_end),
                        meta={"raw_question": r["question"], "clip_slot": slot_in_group},
                    )
                )
    return segments, qas


def load_sember_suite(cfg: dict[str, Any], split_name: str, seed: int) -> tuple[list[VideoSegment], list[QAItem]]:
    tree_raw = fetch_bytes_with_retry(
        "https://huggingface.co/api/datasets/paper-review-only/S-EMBER/tree/main/videos?limit=1000"
    ).decode("utf-8")
    avail_vids = {
        entry["path"].split("/")[-1][:-4]
        for entry in json.loads(tree_raw)
        if entry.get("path", "").endswith(".mp4")
    }

    mcq_lines = fetch_bytes_with_retry(
        "https://huggingface.co/datasets/paper-review-only/S-EMBER/resolve/main/sember_mcq.jsonl"
    ).decode("utf-8").strip().splitlines()
    assert len(mcq_lines) == PUBLISHED_COUNTS["sember_mcq_qa"], (
        f"S-EMBER MCQ count mismatch: got {len(mcq_lines)}, expected {PUBLISHED_COUNTS['sember_mcq_qa']}"
    )

    by_vid: dict[str, list[dict[str, Any]]] = {}
    for line in mcq_lines:
        row = json.loads(line)
        vid = row["video_id"]
        if vid in avail_vids:
            by_vid.setdefault(vid, []).append(row)

    eligible_vids = sorted([v for v, qs in by_vid.items() if len(qs) >= 3])
    n_cal = int(cfg["cal_videos"])
    n_val = int(cfg["val_videos"])
    n_test = int(cfg["test_videos"])
    assert n_cal + n_val + n_test <= len(eligible_vids), "Requested S-EMBER splits exceed eligible videos"

    # 1. Permanently lock non_test_pool vs test_vids with SPLIT_LOCK_SEED
    lock_rng = random.Random(SPLIT_LOCK_SEED + 202)
    locked_vids = list(eligible_vids)
    lock_rng.shuffle(locked_vids)
    non_test_pool = list(locked_vids[: n_cal + n_val])
    test_vids = list(locked_vids[n_cal + n_val : n_cal + n_val + n_test])

    # 2. Partition non_test_pool into cal_vids vs val_vids using the run's seed
    if seed != SPLIT_LOCK_SEED:
        seed_rng = random.Random(seed + 2020)
        seed_rng.shuffle(non_test_pool)
    cal_vids = non_test_pool[:n_cal]
    val_vids = non_test_pool[n_cal : n_cal + n_val]
    assert set(cal_vids).isdisjoint(val_vids) and set(val_vids).isdisjoint(test_vids) and set(cal_vids).isdisjoint(test_vids)

    active_eval_vids = val_vids if split_name == "val_v1" else test_vids
    eval_role = "val" if split_name == "val_v1" else "test"

    segments: list[VideoSegment] = []
    qas: list[QAItem] = []

    for role, vlist in (("cal", cal_vids), (eval_role, active_eval_vids)):
        for vid in vlist:
            rows = sorted(by_vid[vid], key=lambda x: float(x.get("question_time") or 300.0))
            raw_dur = rows[0].get("duration")
            if raw_dur is None and "_end_" in vid:
                try:
                    raw_dur = float(vid.split("_end_")[-1])
                except ValueError:
                    raw_dur = 600.0
            dur = float(raw_dur if raw_dur is not None else 600.0)
            url = f"https://huggingface.co/datasets/paper-review-only/S-EMBER/resolve/main/videos/{vid}.mp4"
            stream_id = f"sember_{vid}"
            segments.append(
                VideoSegment(
                    suite="sember",
                    stream_id=stream_id,
                    segment_id=f"se_{vid}",
                    video_url=url,
                    stream_offset_s=0.0,
                    est_duration_s=dur,
                )
            )
            for r in rows:
                clean_opts = []
                for opt in r["options"]:
                    txt = opt[3:].strip() if len(opt) > 3 and opt[1:3] == ". " else opt.strip()
                    clean_opts.append(txt)
                clean_opts.append(ABSTENTION_OPTION)
                ans_start = float(r.get("answer_start_time") if r.get("answer_start_time") is not None else 0.0)
                ans_end_raw = r.get("answer_end_time")
                ans_end = max(ans_start + 1.0, float(ans_end_raw if ans_end_raw is not None else (ans_start + 5.0)))
                q_time_raw = r.get("question_time")
                t_q = max(ans_end, float(q_time_raw if q_time_raw is not None else dur))
                qas.append(
                    QAItem(
                        item_id=f"se_{r['question_id'][:16]}",
                        suite="sember",
                        split_role=role,
                        stream_id=stream_id,
                        question_type=str(r["question_category"]),
                        question=str(r["question"]),
                        options=clean_opts,
                        gold_index=int(r["correct_index"]),
                        abstention_index=len(clean_opts) - 1,
                        is_known=True,
                        negative_subtype="none",
                        query_time_s=t_q,
                        window_start_s=None,
                        gold_span=(ans_start, ans_end),
                        meta={"video_id": vid},
                    )
                )
    return segments, qas


def load_egolife_suite(cfg: dict[str, Any], split_name: str, seed: int) -> tuple[list[VideoSegment], list[QAItem]]:
    participant = str(cfg.get("participant", "A1_JAKE"))
    qa_raw = fetch_bytes_with_retry(
        f"https://huggingface.co/datasets/lmms-lab/EgoLife/resolve/main/EgoLifeQA/EgoLifeQA_{participant}.json"
    ).decode("utf-8")
    all_qas = json.loads(qa_raw)
    assert len(all_qas) == PUBLISHED_COUNTS["egolife_jake_qa"], (
        f"EgoLife QA count mismatch: got {len(all_qas)}, expected {PUBLISHED_COUNTS['egolife_jake_qa']}"
    )

    day_chunks: dict[str, list[tuple[float, str]]] = {}
    for d_idx in range(1, 8):
        day_key = f"DAY{d_idx}"
        tree_raw = fetch_bytes_with_retry(
            f"https://huggingface.co/api/datasets/lmms-lab/EgoLife/tree/main/{participant}/{day_key}?limit=1000"
        ).decode("utf-8")
        entries = json.loads(tree_raw)
        parsed: list[tuple[float, str]] = []
        for e in entries:
            fname = e.get("path", "").split("/")[-1]
            if fname.endswith(".mp4"):
                code = fname[:-4].split("_")[-1]
                abs_s = (d_idx - 1) * 86400.0 + _hhmmssff_to_sec(code)
                parsed.append((abs_s, e["path"]))
        parsed.sort(key=lambda x: x[0])
        day_chunks[day_key] = parsed

    def _target_times_abs_s(tt: Any) -> list[tuple[str, float]]:
        if isinstance(tt, list):
            out: list[tuple[str, float]] = []
            for elem in tt:
                out.extend(_target_times_abs_s(elem))
            return out
        if not isinstance(tt, dict) or "date" not in tt:
            return []
        td = str(tt["date"]).strip().upper()
        d_digits = "".join(ch for ch in td if ch.isdigit())
        if not d_digits:
            return []
        d_idx = int(d_digits)
        td = f"DAY{d_idx}"
        if "time" in tt and tt["time"]:
            return [(td, (d_idx - 1) * 86400.0 + _hhmmssff_to_sec(str(tt["time"])))]
        t_list = tt.get("time_list") or []
        return [(td, (d_idx - 1) * 86400.0 + _hhmmssff_to_sec(str(tc))) for tc in t_list if tc]

    def _requires_enrolled_face_id(q: dict[str, Any]) -> bool:
        joined = " ".join([
            str(q.get("question", "")),
            str(q.get("choice_a", "")),
            str(q.get("choice_b", "")),
            str(q.get("choice_c", "")),
            str(q.get("choice_d", "")),
        ])
        return bool(_EGOLIFE_FACE_NAMES_RE.search(joined))

    # Filter visual-answerable zero-shot episodic questions (need_audio == False, no enrolled roommate face-ID)
    vis_qas = [
        q for q in all_qas
        if not bool(q.get("need_audio", False))
        and _target_times_abs_s(q["target_time"])
        and not _requires_enrolled_face_id(q)
    ]

    # Partition by non-overlapping 1-hour temporal target blocks across the 7 days for episode-level disjointness
    blocks: dict[int, list[dict[str, Any]]] = {}
    for q in vis_qas:
        first_ts = _target_times_abs_s(q["target_time"])[0][1]
        hour_block = int(first_ts // 3600)
        blocks.setdefault(hour_block, []).append(q)

    block_keys = sorted(blocks.keys())
    lock_rng = random.Random(SPLIT_LOCK_SEED + 303)
    lock_rng.shuffle(block_keys)

    n_cal = int(cfg["cal_queries"])
    n_val = int(cfg["val_queries"])
    n_test = int(cfg["test_queries"])
    non_test_target = n_cal + n_val

    # 1. Permanently lock non_test_blocks vs test_blocks with SPLIT_LOCK_SEED
    non_test_blocks: list[int] = []
    test_blocks: list[int] = []
    nt_count = 0
    for bk in block_keys:
        if nt_count < non_test_target:
            non_test_blocks.append(bk)
            nt_count += len(blocks[bk])
        else:
            test_blocks.append(bk)
    assert set(non_test_blocks).isdisjoint(test_blocks)

    # 2. Partition non_test_blocks into cal vs val using the run's seed
    ordered_nt_blocks = list(non_test_blocks)
    if seed != SPLIT_LOCK_SEED:
        seed_rng = random.Random(seed + 3030)
        seed_rng.shuffle(ordered_nt_blocks)

    cal_qs: list[dict[str, Any]] = []
    val_qs: list[dict[str, Any]] = []
    for bk in ordered_nt_blocks:
        if len(cal_qs) < n_cal:
            cal_qs.extend(blocks[bk])
        else:
            val_qs.extend(blocks[bk])
    # Keep all items in non_test_blocks intact so (cal_qs U val_qs) is 100% seed-invariant while preserving block disjointness!

    test_qs: list[dict[str, Any]] = []
    for bk in test_blocks:
        test_qs.extend(blocks[bk])
    test_qs = test_qs[:n_test]

    active_eval_qs = val_qs if split_name == "val_v1" else test_qs
    eval_role = "val" if split_name == "val_v1" else "test"
    ctx_k = int(cfg.get("context_chunks_per_query", 2))

    segments_by_path: dict[tuple[str, str], VideoSegment] = {}
    qas: list[QAItem] = []

    def _find_nearest_chunks(day_key: str, target_abs_s: float, max_abs_s: float, k: int) -> list[tuple[float, str]]:
        cand = [c for c in day_chunks.get(day_key, []) if c[0] <= max_abs_s + 5.0]
        if not cand:
            return []
        best_i = min(range(len(cand)), key=lambda i: abs(cand[i][0] - target_abs_s))
        lo = max(0, best_i - (k // 2))
        hi = min(len(cand), lo + k)
        return cand[lo:hi]

    for role, qlist in (("cal", cal_qs), (eval_role, active_eval_qs)):
        stream_id = f"egolife_{participant}_{role}_7day"
        for q in qlist:
            qd_raw = str(q["query_time"]["date"]).strip().upper()
            q_day_i = int("".join(ch for ch in qd_raw if ch.isdigit()))
            qd = f"DAY{q_day_i}"
            t_q = (q_day_i - 1) * 86400.0 + _hhmmssff_to_sec(str(q["query_time"]["time"]))
            t_targets = _target_times_abs_s(q["target_time"])
            max_t_target = max(ts for _, ts in t_targets)
            if t_q < max_t_target:
                t_q = max_t_target + 35.0

            per_t_k = max(1, ctx_k // max(len(t_targets), 1))
            chosen: list[tuple[float, str]] = []
            for td_i, ts_i in t_targets[:3]:
                chosen.extend(_find_nearest_chunks(td_i, ts_i, t_q, per_t_k))
            if not chosen:
                continue
            td = t_targets[0][0]
            t_target = t_targets[-1][1]
            q_near = _find_nearest_chunks(qd, t_q - 30.0, t_q, 1)
            for abs_s, rel_path in chosen + q_near:
                key = (stream_id, rel_path)
                if key not in segments_by_path:
                    seg_id = "el_" + rel_path.split("/")[-1][:-4]
                    url = f"https://huggingface.co/datasets/lmms-lab/EgoLife/resolve/main/{rel_path}"
                    segments_by_path[key] = VideoSegment(
                        suite="egolife",
                        stream_id=stream_id,
                        segment_id=seg_id,
                        video_url=url,
                        stream_offset_s=abs_s,
                        est_duration_s=30.0,
                    )

            opts = [q["choice_a"], q["choice_b"], q["choice_c"], q["choice_d"], ABSTENTION_OPTION]
            gt_idx = ord(str(q["answer"]).strip().upper()[0]) - ord("A")
            nearest_start = min(chosen, key=lambda c: abs(c[0] - t_target))[0]
            qas.append(
                QAItem(
                    item_id=f"el_{q['ID']}",
                    suite="egolife",
                    split_role=role,
                    stream_id=stream_id,
                    question_type=str(q["type"]),
                    question=f"[Query at {qd}] {q['question']}",
                    options=opts,
                    gold_index=gt_idx,
                    abstention_index=4,
                    is_known=True,
                    negative_subtype="none",
                    query_time_s=t_q,
                    window_start_s=None,
                    gold_span=(nearest_start, nearest_start + 30.0),
                    meta={"target_day": td, "query_day": qd, "keywords": q.get("keywords", "")},
                )
            )

    segments = sorted(segments_by_path.values(), key=lambda s: (s.stream_id, s.stream_offset_s))
    return segments, qas
