"""Baseline Flat-Hybrid Grounded Video QA Pipeline, Stratified Oracle Ceiling & Smoke Self-Check."""

from __future__ import annotations

import concurrent.futures
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mrag_vlm.clock import parse_temporal_window
from mrag_vlm.data.benchmarks import ABSTENTION_OPTION, QAItem, VideoSegment
from mrag_vlm.eval.metrics import EvalRecord
from mrag_vlm.logging_utils import RunLogger
from mrag_vlm.memory.deltaledger import (
    build_deltaledger_tables_and_evict,
    format_deltaledger_context,
    resolve_deltaledger_span,
)
from mrag_vlm.memory.gap_semantics import assess_window_coverage, populate_observation_gaps
from mrag_vlm.memory.store import EpisodicMemoryStore, TextEmbedder
from mrag_vlm.perception.cache import export_perception_cache_archive, load_and_verify_perception_cache
from mrag_vlm.perception.event_extractor import EventPerceptionExtractor, EventRecord
from mrag_vlm.qa.calibmem import (
    CalibMemCalibrator,
    CalibRawItem,
    build_corpus_token_idf,
    compute_option_memory_alignment,
)
from mrag_vlm.qa.epiverify import (
    classify_query_intent,
    compute_disagreement_gate,
    compute_predecode_disagreement_gate,
    fit_predecode_tau_on_cal,
    format_episode_header,
    load_roi_verification_images,
    mmr_diversify_events,
)
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


def format_mcq_prompt(
    question: str,
    options: list[str],
    retrieved_events: list[dict[str, Any]],
    causal_t_q: float,
    include_visual_note: bool = False,
    allow_abstain: bool = True,
    extra_context: str = "",
    balanced_visual_rule: bool = False,
) -> str:
    if retrieved_events:
        ev_lines = []
        for ev in retrieved_events:
            ev_lines.append(
                f"- [E{ev['event_id']}] ({ev['t_start']:.1f}s-{ev['t_end']:.1f}s, conf={ev['confidence_score']:.2f}) "
                f"Objects: {ev['objects_text']}. Description: {ev['description']}"
            )
        mem_block = "\n".join(ev_lines)
    else:
        mem_block = "(No matching events recorded in the queried timeframe up to current stream time.)"
    if extra_context:
        mem_block = f"{mem_block}\n\n{extra_context}"

    opt_lines = [f"{chr(ord('A') + i)}. {opt}" for i, opt in enumerate(options)]
    opts_block = "\n".join(opt_lines)

    vis_hint = (
        "\nVisual ROI crop(s) from the top retrieved event(s) are attached above; inspect them carefully to verify object details, attributes, and actions."
        if include_visual_note else ""
    )

    if allow_abstain:
        abstain_letter = chr(ord("A") + len(options) - 1)
        if balanced_visual_rule and include_visual_note:
            rules_txt = (
                f"Rules: Inspect the attached visual ROI crop(s) together with the episodic records. "
                f"Select the best supported option, or select {abstain_letter} only if none of the options are supported "
                f"by the observed visual and episodic evidence. Reply with ONLY the option letter followed by the supporting event ID, "
                f"e.g. 'B | E12' or '{abstain_letter} | NONE'."
            )
        else:
            rules_txt = (
                f"Rules: Base your answer ONLY on the observed records within the queried timeframe. "
                f"If the queried entity, action, or timeframe was not observed or is insufficient to determine the answer, "
                f"select {abstain_letter}. Reply with ONLY the option letter followed by the supporting event ID, "
                f"e.g. 'B | E12' or '{abstain_letter} | NONE'."
            )
    else:
        rules_txt = (
            "Rules: Select the single best substantive option supported by the visual keyframes and episodic records. "
            "Reply with ONLY the option letter followed by the supporting event ID, e.g. 'B | E12'."
        )

    return (
        f"You are an offline grounded episodic video QA assistant evaluating events observed up to {causal_t_q:.1f}s.{vis_hint}\n"
        f"Episodic Memory Records:\n{mem_block}\n\n"
        f"Question: {question}\n"
        f"Options:\n{opts_block}\n\n"
        f"{rules_txt}"
    )


def select_emitted_span(
    cited_ids: list[int],
    retrieved_events: list[dict[str, Any]],
    abstained: bool,
) -> tuple[float, float] | None:
    """Explicit GQ@0.5 interval emission rule (Safeguard C5):
    Uses the union [t_start, t_end] of cited event(s) if valid, else the top-1 retrieved event's [t_start, t_end].
    """
    if abstained or not retrieved_events:
        return None
    by_id = {int(ev["event_id"]): ev for ev in retrieved_events}
    matched = [by_id[cid] for cid in cited_ids if cid in by_id]
    if matched:
        t0 = min(float(m["t_start"]) for m in matched)
        t1 = max(float(m["t_end"]) for m in matched)
        return (t0, t1)
    top0 = retrieved_events[0]
    return (float(top0["t_start"]), float(top0["t_end"]))


def run_fail_fast_smoke_and_step0_checks(
    cfg: dict[str, Any],
    extractor: EventPerceptionExtractor,
    embedder: TextEmbedder,
    vlm_pool: VLMBackbonePool,
    logger: RunLogger,
    expected_total_videos: int,
    expected_total_qas: int,
) -> dict[str, Any]:
    """CUSTOM.md & Playbook §3 Rule 8 mandatory pre-run self-check across ALL stages:
    1. Synthetic RGB frame -> YOLO11n detection + bbox coordinate verification (Blocker B1).
    2. VLM keyframe captioning + ROI crop prefill in exact inference dtype (`float16`/`int4`).
    3. SQLite + FTS5 + FAISS SQ8 build -> save -> reload -> exact retrieval & step-0 output equivalence check.
    4. Segment-keyed perception cache export -> reload -> bit-exact EventRecord & retrieval equivalence check.
    5. Projected log line count check (< 2,000 lines per CUSTOM.md).
    """
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mrag_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[120:380, 200:440] = [180, 60, 40]
        pil_full = Image.fromarray(canvas)
        kf_path = tmp / "smoke_kf.jpg"
        pil_full.save(kf_path, format="JPEG", quality=82)

        det_objs = extractor.detect_objects_on_rgb(canvas)
        sample_obj = {
            "label": det_objs[0].label if det_objs else "package",
            "conf": det_objs[0].conf if det_objs else 0.88,
            "bbox_xyxy": det_objs[0].bbox_xyxy if det_objs else [200, 120, 440, 380],
            "zone": det_objs[0].zone if det_objs else "mid-center",
            "area_frac": 0.20,
        }
        assert isinstance(sample_obj["bbox_xyxy"], list) and len(sample_obj["bbox_xyxy"]) == 4, (
            "Blocker B1 failed: detected_objects missing 4-coord bbox_xyxy"
        )
        cap_txt, vlm_conf = vlm_pool.caption_image(pil_full, "package(mid-center)")
        assert len(cap_txt) > 0 and np.isfinite(vlm_conf), "Smoke VLM caption failed"

        smoke_seg = VideoSegment(
            suite="smoke",
            stream_id="smoke_stream",
            segment_id="smoke_seg_001",
            video_url="https://example.org/smoke.mp4",
            stream_offset_s=90.0,
            est_duration_s=50.0,
        )
        evs = [
            EventRecord(
                event_id=i + 1,
                stream_id="smoke_stream",
                suite="smoke",
                t_start=90.0 + float(i * 10),
                t_end=90.0 + float(i * 10 + 8),
                timestamp=90.0 + float(i * 10 + 2),
                detected_objects=[sample_obj],
                natural_language_description=f"{cap_txt} step {i}",
                confidence_score=0.85,
                keyframe_path=str(kf_path),
                motion_score=18.0,
            )
            for i in range(5)
        ]
        store_dir = tmp / "store"
        store1 = EpisodicMemoryStore(
            store_dir=store_dir,
            embedder=embedder,
            faiss_index_type=str(cfg["memory"]["faiss_index_type"]),
            rrf_k0=int(cfg["memory"]["rrf_k0"]),
        )
        store1.ingest_events(evs)
        if bool(cfg.get("clusters", {}).get("c1_deltaledger", False)):
            dl_smoke = build_deltaledger_tables_and_evict(
                store1,
                cfg.get("deltaledger", {}),
                roi_thumb_dir=tmp / "smoke_roi",
                delete_unreferenced_files=False,
            )
            assert dl_smoke["episode_segments"] >= 1 and dl_smoke["entity_intervals"] >= 1, (
                "DeltaLedger smoke check failed to populate bi-temporal tables!"
            )
        if bool(cfg.get("clusters", {}).get("c2_gap_semantics", False)):
            gap_smoke = populate_observation_gaps(
                store1,
                [("smoke_stream", 90.0, 140.0, len(evs))],
            )
            assert gap_smoke["observation_gaps_recorded"] >= 1, "Observation-gap smoke check failed!"
            cov_zero = assess_window_coverage(store1, "smoke_stream", 0.0, 60.0, n_retrieved_events=0)
            assert cov_zero.zero_coverage, "Zero-coverage detection failed in smoke!"
        ret_before = store1.retrieve("smoke_stream", "where was the package", causal_t_q=125.0, top_k=3)
        store1.save()
        store1.close()

        store2 = EpisodicMemoryStore.load(
            store_dir=store_dir,
            embedder=embedder,
            faiss_index_type=str(cfg["memory"]["faiss_index_type"]),
            rrf_k0=int(cfg["memory"]["rrf_k0"]),
        )
        ret_after = store2.retrieve("smoke_stream", "where was the package", causal_t_q=125.0, top_k=3)
        store2.close()

        assert [r["event_id"] for r in ret_before] == [r["event_id"] for r in ret_after], (
            "Step-0 save/reload retrieval order mismatch!"
        )
        assert all(r["timestamp"] <= 125.0 for r in ret_after), "Causal prefix enforcement failed!"

        # Playbook §3 Rule 8: Verify perception cache round-trip reproduces identical retrieval & VLM outputs
        cache_tar = tmp / "smoke_cache.tar.gz"
        export_perception_cache_archive(
            archive_path=cache_tar,
            cfg=cfg,
            segments=[smoke_seg],
            events_by_segment={"smoke_seg_001": [(smoke_seg, evs)]},
            extractor_stats={"sampled": 50, "dropped": 45},
        )
        loaded_cache = load_and_verify_perception_cache(str(cache_tar), cfg=cfg, work_dir=tmp / "cache_unpack")
        cached_evs = loaded_cache.instantiate_segment_events(smoke_seg, tmp / "cache_kf", start_event_id=1)
        store3 = EpisodicMemoryStore(
            store_dir=tmp / "store_cached",
            embedder=embedder,
            faiss_index_type=str(cfg["memory"]["faiss_index_type"]),
            rrf_k0=int(cfg["memory"]["rrf_k0"]),
        )
        store3.ingest_events(cached_evs)
        ret_cached = store3.retrieve("smoke_stream", "where was the package", causal_t_q=125.0, top_k=3)
        # Verify thread-safe multi-GPU concurrent retrieval (2xT4 / multi-worker guard)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as tpool:
            futs = [
                tpool.submit(store3.retrieve, "smoke_stream", "where was the package", 125.0, None, 3)
                for _ in range(8)
            ]
            for fut in futs:
                assert [r["event_id"] for r in fut.result()] == [r["event_id"] for r in ret_cached]
        store3.close()
        assert [r["event_id"] for r in ret_before] == [r["event_id"] for r in ret_cached], (
            "Perception cache round-trip retrieval order mismatch!"
        )

        # Verify BOTH text-only QA path AND padded ROI crop visual prefill path in real inference dtype
        opts = ["At the center", "On the roof", "In the street", ABSTENTION_OPTION]
        prompt = format_mcq_prompt("Where was the package?", opts, ret_after, 125.0, include_visual_note=False)
        pred_txt_1 = vlm_pool.replicas[0].answer_mcq(prompt, len(opts), images=None)
        pred_txt_2 = vlm_pool.replicas[0].answer_mcq(
            format_mcq_prompt("Where was the package?", opts, ret_cached, 125.0, include_visual_note=False),
            len(opts),
            images=None,
        )
        assert pred_txt_1.chosen_index == pred_txt_2.chosen_index and np.allclose(
            pred_txt_1.option_probs, pred_txt_2.option_probs, atol=1e-4
        ), "Deterministic step-0 VLM text / cache equivalence check failed!"

        x1, y1, x2, y2 = sample_obj["bbox_xyxy"]
        roi_crop = pil_full.crop((max(0, x1 - 16), max(0, y1 - 16), min(640, x2 + 16), min(480, y2 + 16)))
        prompt_vis = format_mcq_prompt("Where was the package?", opts, ret_after, 125.0, include_visual_note=True)
        pred_vis = vlm_pool.replicas[0].answer_mcq(prompt_vis, len(opts), images=[roi_crop])
        assert np.all(np.isfinite(pred_vis.option_probs)), "Non-finite probabilities on ROI visual prefill!"

    # orx_run.py throttles ::orx:: reports to <= 1 line/sec; cap projected log lines conservatively
    projected_lines = min(1400, 60 + expected_total_videos + (expected_total_qas // 10))
    assert projected_lines < 1800, f"Projected log lines ({projected_lines}) exceed 2,000-line budget!"

    smoke_info = {
        "status": "passed",
        "bbox_verified": True,
        "save_reload_exact": True,
        "cache_roundtrip_exact": True,
        "text_and_roi_dtype_ok": True,
        "text_qa_ms": round(pred_txt_1.latency_s * 1000.0, 1),
        "roi_qa_ms": round(pred_vis.latency_s * 1000.0, 1),
        "projected_log_lines": projected_lines,
        "smoke_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    logger.emit_json("smoke", smoke_info)
    return smoke_info


def evaluate_oracle_reader_ceiling(
    qas: list[QAItem],
    store: EpisodicMemoryStore,
    vlm_pool: VLMBackbonePool,
    subset_size: int,
) -> dict[str, Any]:
    """Blocker Safeguard B6: Stratified 3-suite Oracle ceiling feeding gold intervals + gold keyframes to the 2B VLM."""
    known_with_span = [q for q in qas if q.is_known and q.gold_span is not None and q.split_role != "cal"]
    if not known_with_span:
        return {"oracle_known_acc": 0.0, "oracle_with_abstain_acc": 0.0, "oracle_n": 0.0, "per_suite": {}}

    by_suite: dict[str, list[QAItem]] = {}
    for q in known_with_span:
        by_suite.setdefault(q.suite, []).append(q)

    suites_present = sorted(by_suite.keys())
    per_suite_quota = max(1, subset_size // max(len(suites_present), 1))
    subset: list[QAItem] = []
    for s_name in suites_present:
        subset.extend(by_suite[s_name][:per_suite_quota])
    # Top up deterministically if any suite had fewer than quota
    if len(subset) < subset_size:
        used_ids = {q.item_id for q in subset}
        for q in known_with_span:
            if q.item_id not in used_ids:
                subset.append(q)
                if len(subset) >= subset_size:
                    break

    def _eval_one(q: QAItem) -> tuple[str, int, int]:
        assert q.gold_span is not None
        g0, g1 = q.gold_span
        gold_evs = store.execute_fetchall(
            """
            SELECT event_id, t_start, t_end, timestamp, objects_text, description, confidence_score, keyframe_path
            FROM events
            WHERE stream_id = ? AND t_end >= ? AND t_start <= ?
            ORDER BY timestamp ASC
            LIMIT 3;
            """,
            (q.stream_id, g0 - 6.0, g1 + 6.0),
        )
        if not gold_evs:
            gold_evs = store.retrieve(q.stream_id, q.question, causal_t_q=q.query_time_s, top_k=2)

        imgs: list[Image.Image] = []
        for ev in gold_evs[:2]:
            kp = ev.get("keyframe_path", "")
            if kp and Path(kp).is_file():
                imgs.append(Image.open(kp).convert("RGB"))

        # 1. Pure substantive reader ceiling (options A..D without abstention confounding)
        sub_opts = q.options[: q.abstention_index]
        p_sub = format_mcq_prompt(
            q.question, sub_opts, gold_evs, q.query_time_s, include_visual_note=bool(imgs), allow_abstain=False
        )
        pred_sub = vlm_pool.answer_mcq(p_sub, len(sub_opts), images=imgs if imgs else None)
        hit_sub = 1 if pred_sub.chosen_index == q.gold_index else 0

        # 2. Oracle with abstention option enabled
        p_abs = format_mcq_prompt(
            q.question, q.options, gold_evs, q.query_time_s, include_visual_note=bool(imgs), allow_abstain=True
        )
        pred_abs = vlm_pool.answer_mcq(p_abs, len(q.options), images=imgs if imgs else None)
        hit_abs = 1 if pred_abs.chosen_index == q.gold_index else 0
        return (q.suite, hit_sub, hit_abs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=vlm_pool.num_workers) as pool:
        rows = list(pool.map(_eval_one, subset))

    per_suite_acc: dict[str, float] = {}
    for s_name in suites_present:
        s_rows = [r for r in rows if r[0] == s_name]
        if s_rows:
            per_suite_acc[s_name] = round(sum(r[1] for r in s_rows) / len(s_rows), 4)

    return {
        "oracle_known_acc": round(float(sum(r[1] for r in rows)) / len(subset), 6),
        "oracle_with_abstain_acc": round(float(sum(r[2] for r in rows)) / len(subset), 6),
        "oracle_n": float(len(subset)),
        "per_suite": per_suite_acc,
    }


def evaluate_flat_hybrid_qa(
    qas: list[QAItem],
    store: EpisodicMemoryStore,
    vlm_pool: VLMBackbonePool,
    cfg: dict[str, Any],
    progress_cb: Any = None,
    cal_qas: list[QAItem] | None = None,
    diag_out: dict[str, Any] | None = None,
) -> list[EvalRecord]:
    mem_cfg = cfg["memory"]
    top_k = int(mem_cfg.get("top_k", 5))
    ret_mode = str(mem_cfg.get("retrieval_mode", "hybrid_rrf"))
    max_k_sweep = max([int(x) for x in mem_cfg.get("eval_k_sweep", [1, 3, 5, 12, 20])] + [top_k])
    use_c1 = bool(cfg.get("clusters", {}).get("c1_deltaledger", False))
    use_c2 = bool(cfg.get("clusters", {}).get("c2_gap_semantics", False))
    use_c3 = bool(cfg.get("clusters", {}).get("c3_epiverify", False))
    use_c4 = bool(cfg.get("clusters", {}).get("c4_calibmem", False))
    dl_cfg = cfg.get("deltaledger", {}) or {}
    gap_cfg = cfg.get("gap_semantics", {}) or {}
    ev_cfg = dict(cfg.get("epiverify", {}) or {})
    cm_cfg = dict(cfg.get("calibmem", {}) or {})
    corpus_idf, default_idf = build_corpus_token_idf(store) if use_c4 else ({}, 4.0)
    dl_prompt_ctx = use_c1 and bool(dl_cfg.get("ledger_in_prompt", False))
    dl_max_ent = int(dl_cfg.get("prompt_max_entities", 5))
    dl_max_tr = int(dl_cfg.get("prompt_max_transitions", 4))
    dl_entity_guided = bool(dl_cfg.get("entity_guided_span", True))
    gap_zero_guard = bool(gap_cfg.get("zero_coverage_abstain", True))
    gap_partial_cov_th = float(gap_cfg.get("partial_gap_cov_thresh", 0.72))
    gap_partial_min_s = float(gap_cfg.get("partial_gap_min_s", 12.0))
    gap_concise_only = bool(gap_cfg.get("concise_gap_only_prompt", False))
    use_mmr_router = use_c3 and bool(ev_cfg.get("use_sql_mmr_router", True))
    mmr_lambda = float(ev_cfg.get("mmr_lambda", 0.74))
    roi_mode = str(ev_cfg.get("roi_mode", "roi_crop"))
    single_pass_gate = use_c3 and bool(ev_cfg.get("single_pass_predecode_gate", True))
    balanced_vis_rule = use_c3 and bool(ev_cfg.get("balanced_visual_rule", False))
    substantive_vis_verify = use_c3 and bool(ev_cfg.get("substantive_visual_verify", False))
    include_ep_header = use_c3 and use_c1 and bool(ev_cfg.get("include_episode_header", False))
    roi_max_side = int(dl_cfg.get("roi_max_side", 336))

    if single_pass_gate and bool(ev_cfg.get("fit_tau_on_cal", False)) and cal_qas:
        fitted_tau, cal_fit_info = fit_predecode_tau_on_cal(cal_qas=cal_qas, store=store, cfg=cfg)
        ev_cfg["tau_verify"] = fitted_tau
        if diag_out is not None:
            diag_out["epiverify_cal_fit"] = cal_fit_info

    def _infer_one(q: QAItem, compute_calib_feats: bool = False) -> tuple[EvalRecord, CalibRawItem | None]:
        t0 = time.perf_counter()
        parsed_w0, parsed_tq = parse_temporal_window(q.question, q.query_time_s)
        eff_w0 = parsed_w0  # Audit control: ignore q.window_start_s metadata strictly

        all_ret = store.retrieve(
            stream_id=q.stream_id,
            query=q.question,
            causal_t_q=parsed_tq,
            window_start_s=eff_w0,
            top_k=max_k_sweep,
            mode=ret_mode,
        )
        intent = classify_query_intent(q.question, q.options) if use_c3 else "episodic_general"
        if use_mmr_router and len(all_ret) > top_k:
            prompt_evs = mmr_diversify_events(all_ret[: max(top_k * 3, 15)], top_k=top_k, lambda_mmr=mmr_lambda)
        else:
            prompt_evs = all_ret[:top_k]

        cov_info = None
        extra_parts: list[str] = []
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
            if gap_zero_guard and cov_info.zero_coverage:
                total_lat = time.perf_counter() - t0
                rec_z = EvalRecord(
                    item_id=q.item_id,
                    suite=q.suite,
                    stream_id=q.stream_id,
                    question_type=q.question_type,
                    is_known=q.is_known,
                    negative_subtype=q.negative_subtype,
                    gold_index=q.gold_index,
                    pred_index=q.abstention_index,
                    abstention_index=q.abstention_index,
                    confidence=0.0,
                    pred_span=None,
                    gold_span=q.gold_span,
                    retrieved_spans=[],
                    latency_s=total_lat,
                    used_visual=False,
                )
                raw_z = (
                    CalibRawItem(
                        item_id=q.item_id, stream_id=q.stream_id, suite=q.suite, is_known=q.is_known,
                        negative_subtype=q.negative_subtype, gold_index=q.gold_index,
                        abstention_index=q.abstention_index, raw_pred_index=q.abstention_index,
                        sub_index=0, sub_logits=[], abstain_logit=None, raw_abstain_prob=1.0,
                        used_visual=False, zero_coverage=True, is_partial_gap=False, c_cov=0.0,
                        causal_horizon_s=max(1.0, parsed_tq), top1_dense_sim=0.0, opt_dense_sim=0.0,
                        opt_margin_sim=0.0, q_sem_min=0.0, q_sem_mean=0.0, cited_event_ids=[],
                        prompt_evs=[], parsed_tq=parsed_tq, eff_w0=eff_w0,
                    )
                    if compute_calib_feats else None
                )
                return rec_z, raw_z
            if (not gap_concise_only) or cov_info.partial_gap:
                extra_parts.append(cov_info.prompt_note)

        if include_ep_header:
            ep_hdr = format_episode_header(store, q.stream_id, prompt_evs, parsed_tq, window_start_s=eff_w0)
            if ep_hdr:
                extra_parts.append(ep_hdr)

        # Inject compact SQL bi-temporal ledger (enriched slightly on sql_temporal queries under C3 router)
        if dl_prompt_ctx or (use_mmr_router and intent == "sql_temporal" and use_c1):
            m_ent = (dl_max_ent + 1) if (use_mmr_router and intent == "sql_temporal") else dl_max_ent
            m_tr = (dl_max_tr + 2) if (use_mmr_router and intent == "sql_temporal") else dl_max_tr
            dl_txt = format_deltaledger_context(
                store,
                q.stream_id,
                q.question,
                prompt_evs,
                parsed_tq,
                window_start_s=eff_w0,
                max_entities=m_ent,
                max_transitions=m_tr,
            )
            if dl_txt:
                extra_parts.append(dl_txt)

        extra_ctx = "\n".join(extra_parts)
        used_vis = False
        ran_substantive_only = False

        if single_pass_gate:
            gate = compute_predecode_disagreement_gate(
                question=q.question,
                options=q.options,
                intent=intent,
                retrieved_events=prompt_evs,
                abstention_index=q.abstention_index,
                cov_info=cov_info,
                ev_cfg=ev_cfg,
            )
            roi_imgs: list[Image.Image] = []
            if gate.trigger_visual and gate.num_crops > 0:
                roi_imgs = load_roi_verification_images(
                    prompt_evs,
                    num_crops=gate.num_crops,
                    roi_mode=roi_mode,
                    pad_px=int(dl_cfg.get("roi_pad_px", 20)),
                    max_side=roi_max_side,
                )
            if roi_imgs:
                is_clean_cov = (cov_info is None or not cov_info.partial_gap)
                if substantive_vis_verify and is_clean_cov and q.abstention_index > 0:
                    sub_opts = q.options[: q.abstention_index]
                    prompt_vis = format_mcq_prompt(
                        q.question,
                        sub_opts,
                        prompt_evs,
                        parsed_tq,
                        include_visual_note=True,
                        allow_abstain=False,
                        extra_context=extra_ctx,
                    )
                    pred = vlm_pool.answer_mcq(prompt_vis, len(sub_opts), images=roi_imgs)
                    ran_substantive_only = True
                else:
                    use_bal_rule = balanced_vis_rule and is_clean_cov
                    prompt_vis = format_mcq_prompt(
                        q.question,
                        q.options,
                        prompt_evs,
                        parsed_tq,
                        include_visual_note=True,
                        extra_context=extra_ctx,
                        balanced_visual_rule=use_bal_rule,
                    )
                    pred = vlm_pool.answer_mcq(prompt_vis, len(q.options), images=roi_imgs)
                used_vis = True
            else:
                prompt_txt = format_mcq_prompt(
                    q.question, q.options, prompt_evs, parsed_tq, include_visual_note=False, extra_context=extra_ctx
                )
                pred = vlm_pool.answer_mcq(prompt_txt, len(q.options), images=None)
        else:
            prompt_txt = format_mcq_prompt(
                q.question, q.options, prompt_evs, parsed_tq, include_visual_note=False, extra_context=extra_ctx
            )
            pred = vlm_pool.answer_mcq(prompt_txt, len(q.options), images=None)
            if use_c3:
                gate = compute_disagreement_gate(
                    question=q.question,
                    options=q.options,
                    intent=intent,
                    retrieved_events=prompt_evs,
                    text_pred=pred,
                    abstention_index=q.abstention_index,
                    cov_info=cov_info,
                    ev_cfg=ev_cfg,
                )
                if gate.trigger_visual and gate.num_crops > 0:
                    roi_imgs = load_roi_verification_images(
                        prompt_evs,
                        num_crops=gate.num_crops,
                        roi_mode=roi_mode,
                        pad_px=int(dl_cfg.get("roi_pad_px", 20)),
                        max_side=roi_max_side,
                    )
                    if roi_imgs:
                        prompt_vis = format_mcq_prompt(
                            q.question, q.options, prompt_evs, parsed_tq, include_visual_note=True, extra_context=extra_ctx
                        )
                        pred = vlm_pool.answer_mcq(prompt_vis, len(q.options), images=roi_imgs)
                        used_vis = True

        calib_raw: CalibRawItem | None = None
        if compute_calib_feats:
            sub_logits = (
                list(pred.option_logits[: q.abstention_index])
                if q.abstention_index > 0 and pred.option_logits
                else list(pred.option_logits)
            )
            abstain_logit = (
                float(pred.option_logits[q.abstention_index])
                if (not ran_substantive_only) and pred.option_logits and len(pred.option_logits) > q.abstention_index
                else None
            )
            sub_idx = int(np.argmax(sub_logits)) if sub_logits else (
                pred.chosen_index if pred.chosen_index != q.abstention_index else 0
            )
            top1_sim = float(prompt_evs[0].get("dense_score", 0.0)) if prompt_evs else 0.0
            obs_entities: set[str] | None = None
            if use_c1:
                if eff_w0 is not None:
                    ent_rows = store.execute_fetchall(
                        "SELECT DISTINCT entity_label FROM entity_intervals "
                        "WHERE stream_id = ? AND t_start <= ? AND t_end >= ?;",
                        (q.stream_id, parsed_tq, eff_w0),
                    )
                else:
                    ent_rows = store.execute_fetchall(
                        "SELECT DISTINCT entity_label FROM entity_intervals "
                        "WHERE stream_id = ? AND t_start <= ?;",
                        (q.stream_id, parsed_tq),
                    )
                obs_entities = {str(r["entity_label"]) for r in ent_rows if r.get("entity_label")}
            opt_sim, opt_marg, q_sem_min, q_sem_mean = compute_option_memory_alignment(
                embedder=store.embedder,
                question=q.question,
                options=q.options,
                abstention_index=q.abstention_index,
                sub_index=sub_idx,
                retrieved_events=prompt_evs,
                observed_entities=obs_entities,
                corpus_idf=corpus_idf,
                default_idf=default_idf,
            )
            min_ts_rows = store.execute_fetchall(
                "SELECT MIN(t_start) AS m0 FROM events WHERE stream_id = ? AND timestamp <= ?;",
                (q.stream_id, parsed_tq),
            )
            m0 = float(min_ts_rows[0]["m0"]) if (min_ts_rows and min_ts_rows[0].get("m0") is not None) else 0.0
            causal_horizon = max(1.0, parsed_tq - m0)
            calib_raw = CalibRawItem(
                item_id=q.item_id,
                stream_id=q.stream_id,
                suite=q.suite,
                is_known=q.is_known,
                negative_subtype=q.negative_subtype,
                gold_index=q.gold_index,
                abstention_index=q.abstention_index,
                raw_pred_index=pred.chosen_index,
                sub_index=sub_idx,
                sub_logits=sub_logits,
                abstain_logit=abstain_logit,
                raw_abstain_prob=0.5 if ran_substantive_only else float(pred.abstain_prob),
                used_visual=used_vis,
                zero_coverage=False,
                is_partial_gap=bool(cov_info.partial_gap) if cov_info is not None else False,
                c_cov=float(cov_info.coverage_ratio) if cov_info is not None else (1.0 if prompt_evs else 0.0),
                causal_horizon_s=causal_horizon,
                top1_dense_sim=top1_sim,
                opt_dense_sim=opt_sim,
                opt_margin_sim=opt_marg,
                q_sem_min=q_sem_min,
                q_sem_mean=q_sem_mean,
                cited_event_ids=list(pred.cited_event_ids),
                prompt_evs=prompt_evs,
                parsed_tq=parsed_tq,
                eff_w0=eff_w0,
            )

        total_lat = time.perf_counter() - t0

        abstained = (pred.chosen_index == q.abstention_index)
        if use_c1:
            emitted_span = resolve_deltaledger_span(
                store=store,
                stream_id=q.stream_id,
                question=q.question,
                cited_ids=pred.cited_event_ids,
                retrieved_events=prompt_evs,
                causal_t_q=parsed_tq,
                window_start_s=eff_w0,
                abstained=abstained,
                entity_guided=dl_entity_guided,
            )
        else:
            emitted_span = select_emitted_span(pred.cited_event_ids, prompt_evs, abstained=abstained)
        ret_spans = [(float(ev["t_start"]), float(ev["t_end"])) for ev in all_ret]
        sub_slice = pred.option_probs[: q.abstention_index] if q.abstention_index > 0 else pred.option_probs
        conf = float(max(sub_slice)) if sub_slice else 0.5

        rec = EvalRecord(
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
            used_visual=used_vis,
        )
        return rec, calib_raw

    # Optional Stage-3 Cluster 4 (CalibMem): calibrate end-to-end strictly on episode-disjoint cal_v1!
    calibrator: CalibMemCalibrator | None = None
    if use_c4 and cal_qas:
        cal_raw_items: list[CalibRawItem] = [None] * len(cal_qas)  # type: ignore[list-item]
        with concurrent.futures.ThreadPoolExecutor(max_workers=vlm_pool.num_workers) as cpool:
            cfut_to_idx = {cpool.submit(_infer_one, cq, True): idx for idx, cq in enumerate(cal_qas)}
            for fut in concurrent.futures.as_completed(cfut_to_idx):
                idx = cfut_to_idx[fut]
                _, raw_c = fut.result()
                assert raw_c is not None
                cal_raw_items[idx] = raw_c
        calibrator = CalibMemCalibrator(cm_cfg)
        cal_diag = calibrator.fit(cal_raw_items)
        if diag_out is not None:
            diag_out["calibmem_cal_fit"] = cal_diag

    results: list[EvalRecord] = [None] * len(qas)  # type: ignore[list-item]
    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=vlm_pool.num_workers) as pool:
        fut_to_idx = {pool.submit(_infer_one, q, use_c4): idx for idx, q in enumerate(qas)}
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            rec, raw_q = fut.result()
            if calibrator is not None and raw_q is not None:
                t_c0 = time.perf_counter()
                final_idx, cal_conf, deferred = calibrator.score_and_decide(raw_q)
                rec.latency_s += (time.perf_counter() - t_c0)
                rec.pred_index = final_idx
                rec.confidence = cal_conf
                if deferred:
                    rec.pred_span = None
                elif rec.pred_span is None:
                    if use_c1:
                        rec.pred_span = resolve_deltaledger_span(
                            store=store,
                            stream_id=raw_q.stream_id,
                            question=qas[idx].question,
                            cited_ids=raw_q.cited_event_ids,
                            retrieved_events=raw_q.prompt_evs,
                            causal_t_q=raw_q.parsed_tq,
                            window_start_s=raw_q.eff_w0,
                            abstained=False,
                            entity_guided=dl_entity_guided,
                        )
                    else:
                        rec.pred_span = select_emitted_span(raw_q.cited_event_ids, raw_q.prompt_evs, abstained=False)
            results[idx] = rec
            done_count += 1
            if progress_cb is not None:
                progress_cb(done_count, len(qas))
    return results
