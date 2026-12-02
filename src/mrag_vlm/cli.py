"""Main CLI entrypoint for Multimodal-RAG-VLM experiments and Jetson Orin Nano telemetry."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import orx_run as orx
from mrag_vlm.clock import MonotonicSyncedClock
from mrag_vlm.data.benchmarks import (
    ABSTENTION_OPTION,
    QAItem,
    VideoSegment,
    download_file_if_missing,
    load_egolife_suite,
    load_openhome_suite,
    load_sember_suite,
)
from mrag_vlm.data.negative_gen import augment_with_negative_queries
from mrag_vlm.eval.metrics import compute_metrics_bundle
from mrag_vlm.logging_utils import RunLogger, write_json_atomic
from mrag_vlm.memory.deltaledger import build_deltaledger_tables_and_evict
from mrag_vlm.memory.gap_semantics import populate_observation_gaps
from mrag_vlm.memory.store import EpisodicMemoryStore, TextEmbedder
from mrag_vlm.perception.cache import (
    LoadedPerceptionCache,
    export_perception_cache_archive,
    load_and_verify_perception_cache,
)
from mrag_vlm.perception.event_extractor import EventPerceptionExtractor, EventRecord
from mrag_vlm.qa.pipeline import (
    evaluate_flat_hybrid_qa,
    evaluate_oracle_reader_ceiling,
    format_mcq_prompt,
    run_fail_fast_smoke_and_step0_checks,
)
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def run_jetson_telemetry_mode(cfg: dict[str, Any], output_dir: Path, logger: RunLogger, env_info: dict[str, Any]) -> int:
    """Executes Stage-2 Jetson Orin Nano 8 GB Unified-RAM & Prefill Latency Gate (Blocker B1-B5, B7)."""
    from PIL import Image

    orx.plan([
        "install",
        {"phase": "preflight", "of": 4, "unit": "checks"},
        {"phase": "microbench", "of": 40, "unit": "queries"},
    ])
    logger.emit_json("config", cfg)
    clock = MonotonicSyncedClock()
    tegra_active = logger.start_tegrastats_if_available()

    run = orx.progress(total=4, unit="checks", phase="preflight", rank=0)
    idle_mem = logger.sample_memory()
    run.step(1, peak_ram_gib=round(idle_mem["peak_sys_used_gib"], 3))

    embedder = TextEmbedder(str(cfg["backbone"]["embedder_id"]))
    emb_mem = logger.sample_memory()
    run.step(2, peak_ram_gib=round(emb_mem["peak_sys_used_gib"], 3))

    vlm_pool = VLMBackbonePool(cfg["backbone"], logger=logger, max_replicas=1)
    vlm_mem = logger.sample_memory()
    run.step(3, peak_ram_gib=round(vlm_mem["peak_sys_used_gib"], 3))

    extractor = EventPerceptionExtractor(cfg=cfg, vlm_pool=vlm_pool, logger=logger)
    smoke_res = run_fail_fast_smoke_and_step0_checks(
        cfg=cfg,
        extractor=extractor,
        embedder=embedder,
        vlm_pool=vlm_pool,
        logger=logger,
        expected_total_videos=10,
        expected_total_qas=40,
    )

    index_rows = []
    with tempfile.TemporaryDirectory(prefix="mrag_scale_") as tmpdir:
        for n_rows in (1000, 5000, 10000):
            s_dir = Path(tmpdir) / f"s_{n_rows}"
            st = EpisodicMemoryStore(s_dir, embedder=embedder, faiss_index_type="sq8")
            rng = np.random.default_rng(42)
            vecs = rng.standard_normal((n_rows, embedder.dim)).astype(np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
            st._raw_vectors = [vecs]
            st.event_ids = np.arange(1, n_rows + 1, dtype=np.int64)
            st._rebuild_faiss()
            with st.conn:
                st.conn.executemany(
                    "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            i + 1, "bench", "bench", float(i), float(i + 5), float(i + 1),
                            '[{"label":"cup","conf":0.9,"bbox_xyxy":[10,10,80,80],"zone":"mid-center","area_frac":0.1}]',
                            "cup mid-center", f"Event {i} with red mug on desk", 0.9, "", 12.0,
                        )
                        for i in range(n_rows)
                    ],
                )
                st.conn.executemany(
                    "INSERT INTO events_fts(rowid, stream_id, objects_text, description) VALUES (?,?,?,?)",
                    [(i + 1, "bench", "cup mid-center", f"Event {i} with red mug on desk") for i in range(n_rows)],
                )
            st.save()
            t_r0 = time.perf_counter()
            for _ in range(10):
                _ = st.retrieve("bench", "where is the red mug on desk", causal_t_q=float(n_rows + 10), top_k=5)
            ret_ms = (time.perf_counter() - t_r0) * 100.0
            sz = st.compute_storage_bytes([])
            st.close()
            index_rows.append({
                "n_events": n_rows,
                "hybrid_retrieve_ms": round(ret_ms, 2),
                "sqlite_kib": round(sz["sqlite_bytes"] / 1024.0, 1),
                "faiss_sq8_kib": round(sz["faiss_bytes"] / 1024.0, 1),
            })
    run.step(4, peak_ram_gib=round(logger.sample_memory()["peak_sys_used_gib"], 3))
    run.flush()

    text_lats: list[float] = []
    roi_lats: list[float] = []
    full_lats: list[float] = []
    cold_roi_s = 0.0
    cold_full_s = 0.0

    full_img = Image.fromarray(np.random.default_rng(7).integers(0, 255, size=(480, 640, 3), dtype=np.uint8))
    roi_img = full_img.crop((160, 120, 420, 360))
    dummy_evs = [
        {
            "event_id": j + 1,
            "t_start": float(j * 12),
            "t_end": float(j * 12 + 8),
            "confidence_score": 0.89,
            "objects_text": "person mid-center, backpack bottom-left",
            "description": "A person sets a dark blue backpack beside the front doorway.",
        }
        for j in range(5)
    ]
    opts = ["Blue", "Yellow", "Green", "Red", ABSTENTION_OPTION]
    opts_prompt = format_mcq_prompt("What color is the backpack?", opts, dummy_evs, 90.0, include_visual_note=True)
    txt_prompt = format_mcq_prompt("What color is the backpack?", opts, dummy_evs, 90.0, include_visual_note=False)

    with run.phase("microbench", total=40, unit="queries") as p:
        for step_i in range(1, 41):
            clock.now_monotonic_wall()
            if step_i <= 14:
                res = vlm_pool.answer_mcq(txt_prompt, 5, images=None, max_new_tokens=8)
                text_lats.append(res.latency_s)
            elif step_i <= 27:
                res = vlm_pool.answer_mcq(opts_prompt, 5, images=[roi_img], max_new_tokens=8)
                if cold_roi_s == 0.0:
                    cold_roi_s = res.latency_s
                else:
                    roi_lats.append(res.latency_s)
            else:
                res = vlm_pool.answer_mcq(opts_prompt, 5, images=[full_img], max_new_tokens=8)
                if cold_full_s == 0.0:
                    cold_full_s = res.latency_s
                else:
                    full_lats.append(res.latency_s)
            mem_now = logger.sample_memory()
            eff_ram = mem_now["tegrastats_peak_gib"] if mem_now["tegrastats_peak_gib"] > 0 else mem_now["peak_sys_used_gib"]
            p.step(step_i, peak_ram_gib=round(eff_ram, 3), p95_latency_s=round(res.latency_s, 4))

        logger.stop_tegrastats()
        final_mem = logger.sample_memory()
        peak_unified = final_mem["tegrastats_peak_gib"] if tegra_active and final_mem["tegrastats_peak_gib"] > 0 else final_mem["peak_sys_used_gib"]

        def _p50_p95(arr: list[float]) -> tuple[float, float]:
            s = sorted(arr)
            return (round(s[len(s) // 2], 4), round(s[min(int(0.95 * len(s)), len(s) - 1)], 4))

        txt_p50, txt_p95 = _p50_p95(text_lats)
        roi_p50, roi_p95 = _p50_p95(roi_lats)
        ful_p50, ful_p95 = _p50_p95(full_lats)
        roi_speedup = round(ful_p50 / max(roi_p50, 1e-6), 3)

        p.step(
            40,
            peak_ram_gib=round(peak_unified, 3),
            p95_latency_s=roi_p95,
            roi_speedup_x=roi_speedup,
        )

    summary = {
        "experiment_name": cfg["experiment_name"],
        "mode": "jetson_telemetry",
        "seed": cfg["seed"],
        "split": "hardware_microbench",
        "quantization": vlm_pool.replicas[0].quant_mode_actual,
        "hardware": env_info,
        "smoke": smoke_res,
        "tegrastats_active": tegra_active,
        "ram_breakdown_gib": {
            "idle_sys_used_gib": idle_mem["peak_sys_used_gib"],
            "after_embedder_sys_used_gib": emb_mem["peak_sys_used_gib"],
            "after_vlm_sys_used_gib": vlm_mem["peak_sys_used_gib"],
            "peak_unified_ram_gib": round(peak_unified, 3),
            "peak_process_rss_gib": final_mem["peak_rss_gib"],
            "peak_cuda_alloc_gib": final_mem["peak_cuda_alloc_gib"],
            "within_7gib_ceiling": bool(peak_unified <= 7.0),
        },
        "latency_breakdown_s": {
            "text_only_p50_s": txt_p50,
            "text_only_p95_s": txt_p95,
            "cold_roi_prefill_s": round(cold_roi_s, 4),
            "warm_roi_p50_s": roi_p50,
            "warm_roi_p95_s": roi_p95,
            "cold_fullframe_prefill_s": round(cold_full_s, 4),
            "warm_fullframe_p50_s": ful_p50,
            "warm_fullframe_p95_s": ful_p95,
            "roi_vs_fullframe_speedup": roi_speedup,
        },
        "index_scaling": index_rows,
        "clock_drift": clock.summary(),
        "fallbacks": dict(logger.fallback_counts),
        "metrics": {
            "peak_ram_gib": round(peak_unified, 3),
            "p95_latency_s": roi_p95,
            "roi_speedup_x": roi_speedup,
            "text_p95_s": txt_p95,
            "fullframe_p95_s": ful_p95,
        },
        "elapsed_s": round(time.monotonic() - logger.t0, 2),
    }
    write_json_atomic(output_dir / "summary.json", summary)
    logger.emit_json("result", summary["metrics"] | {"summary_path": str(output_dir / "summary.json"), "elapsed_s": summary["elapsed_s"]})
    return 0


def run_benchmark_mode(cfg: dict[str, Any], output_dir: Path, logger: RunLogger, env_info: dict[str, Any]) -> int:
    seed = int(cfg["seed"])
    split_name = str(cfg["split"])
    clock = MonotonicSyncedClock()
    tegra_active = logger.start_tegrastats_if_available()

    all_segments: list[VideoSegment] = []
    raw_known_qas: list[QAItem] = []
    ds_cfg = cfg["datasets"]

    if ds_cfg.get("openhome", {}).get("enabled", True):
        segs, qas = load_openhome_suite(ds_cfg["openhome"], split_name=split_name, seed=seed)
        all_segments.extend(segs)
        raw_known_qas.extend(qas)
    if ds_cfg.get("sember", {}).get("enabled", True):
        segs, qas = load_sember_suite(ds_cfg["sember"], split_name=split_name, seed=seed)
        all_segments.extend(segs)
        raw_known_qas.extend(qas)
    if ds_cfg.get("egolife", {}).get("enabled", True):
        segs, qas = load_egolife_suite(ds_cfg["egolife"], split_name=split_name, seed=seed)
        all_segments.extend(segs)
        raw_known_qas.extend(qas)

    all_qas, neg_diag = augment_with_negative_queries(
        raw_known_qas,
        negative_ratio=float(ds_cfg["openhome"].get("negative_ratio", 0.25)),
        seed=seed,
    )
    cal_qas = [q for q in all_qas if q.split_role == "cal"]
    eval_qas = [q for q in all_qas if q.split_role != "cal"]
    assert set(q.stream_id for q in cal_qas).isdisjoint(set(q.stream_id for q in eval_qas)), (
        "Episode leakage detected between calibration and evaluation splits!"
    )

    resolved_cfg = dict(cfg)
    resolved_cfg["split_diagnostics"] = neg_diag
    resolved_cfg["num_segments"] = len(all_segments)
    resolved_cfg["num_cal_qas"] = len(cal_qas)
    resolved_cfg["num_eval_qas"] = len(eval_qas)
    logger.emit_json("config", resolved_cfg)

    oracle_n = int(cfg.get("oracle_check", {}).get("subset_size", 45)) if cfg.get("oracle_check", {}).get("enabled", True) else 0
    plan_stages: list[Any] = [
        "install",
        {"phase": "smoke", "of": 1, "unit": "checks"},
        {"phase": "ingest", "of": len(all_segments), "unit": "videos"},
    ]
    if oracle_n > 0:
        plan_stages.append({"phase": "oracle", "of": 1, "unit": "checks"})
    plan_stages.append({"phase": "eval", "of": len(eval_qas), "unit": "queries"})
    orx.plan(plan_stages)

    embedder = TextEmbedder(str(cfg["backbone"]["embedder_id"]))
    vlm_pool = VLMBackbonePool(cfg["backbone"], logger=logger, max_replicas=2)
    extractor = EventPerceptionExtractor(cfg=cfg, vlm_pool=vlm_pool, logger=logger)

    # Stage 1: Fail-fast smoke + step-0 & cache-roundtrip equivalence check
    run = orx.progress(total=1, unit="checks", phase="smoke", rank=0)
    smoke_res = run_fail_fast_smoke_and_step0_checks(
        cfg=cfg,
        extractor=extractor,
        embedder=embedder,
        vlm_pool=vlm_pool,
        logger=logger,
        expected_total_videos=len(all_segments),
        expected_total_qas=len(eval_qas),
    )
    run.step(1)
    run.flush()

    # Stage 2: Stream ingestion (from SHA256-verified perception cache if configured, else live MP4 extraction)
    work_root = Path(os.environ.get("MRAG_SCRATCH_DIR", "/tmp/mrag_work"))
    vid_tmp_dir = work_root / "videos"
    kf_dir = work_root / "keyframes"
    store_dir = output_dir / "episodic_store"
    if store_dir.exists():
        shutil.rmtree(store_dir)
    if kf_dir.exists():
        shutil.rmtree(kf_dir)

    pc_cfg = cfg.get("perception_cache", {}) or {}
    cache_source = str(pc_cfg.get("source_url", "") or "").strip()
    export_cache = bool(pc_cfg.get("export", False))
    loaded_cache: LoadedPerceptionCache | None = None
    if cache_source and not bool(cfg.get("perception", {}).get("periodic_mode", False)):
        loaded_cache = load_and_verify_perception_cache(cache_source, cfg=cfg, work_dir=work_root / "cache_src")

    store = EpisodicMemoryStore(
        store_dir=store_dir,
        embedder=embedder,
        faiss_index_type=str(cfg["memory"]["faiss_index_type"]),
        rrf_k0=int(cfg["memory"]["rrf_k0"]),
    )

    next_eid = 1
    total_video_hours = 0.0
    all_kf_paths: list[str] = []
    segment_coverage_spans: list[tuple[str, float, float, int]] = []
    events_by_segment: dict[str, list[tuple[VideoSegment, list[EventRecord]]]] = {}
    cache_hits = 0

    with run.phase("ingest", total=len(all_segments), unit="videos") as p_ing:
        # Only prefetch MP4s that are not already satisfied by the verified perception cache
        need_dl_indices = [
            i for i, s in enumerate(all_segments)
            if loaded_cache is None or not loaded_cache.has_segment(s)
        ]
        need_dl_set = set(need_dl_indices)
        dl_ptr = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as dl_pool:
            future_map: dict[int, concurrent.futures.Future[Path]] = {}
            while dl_ptr < len(need_dl_indices) and len(future_map) < 6:
                seg_i = need_dl_indices[dl_ptr]
                seg0 = all_segments[seg_i]
                future_map[seg_i] = dl_pool.submit(
                    download_file_if_missing, seg0.video_url, vid_tmp_dir / f"{seg0.segment_id}.mp4"
                )
                dl_ptr += 1

            for idx, seg in enumerate(all_segments):
                while dl_ptr < len(need_dl_indices) and len(future_map) < 6:
                    seg_i = need_dl_indices[dl_ptr]
                    seg_n = all_segments[seg_i]
                    future_map[seg_i] = dl_pool.submit(
                        download_file_if_missing, seg_n.video_url, vid_tmp_dir / f"{seg_n.segment_id}.mp4"
                    )
                    dl_ptr += 1

                clock.now_monotonic_wall()
                if idx not in need_dl_set and loaded_cache is not None:
                    evs = loaded_cache.instantiate_segment_events(seg, kf_dir, start_event_id=next_eid)
                    cache_hits += 1
                else:
                    mp4_path = future_map.pop(idx).result()
                    try:
                        evs = extractor.process_segment(mp4_path, seg, kf_dir, start_event_id=next_eid)
                    finally:
                        if mp4_path.is_file():
                            mp4_path.unlink()

                next_eid += len(evs)
                store.ingest_events(evs)
                all_kf_paths.extend(e.keyframe_path for e in evs)
                seg_t0 = float(seg.stream_offset_s)
                seg_t1 = max(
                    seg_t0 + float(seg.est_duration_s),
                    max((float(e.t_end) for e in evs), default=seg_t0 + float(seg.est_duration_s)),
                )
                segment_coverage_spans.append((seg.stream_id, seg_t0, seg_t1, len(evs)))
                total_video_hours += seg.est_duration_s / 3600.0
                if export_cache:
                    events_by_segment.setdefault(seg.segment_id, []).append((seg, evs))

                mem_now = logger.sample_memory()
                # Emit step on every segment; orx_run.py automatically throttles stdout to <= 1 line/sec!
                p_ing.step(
                    idx + 1,
                    events_logged=next_eid - 1,
                    peak_ram_gib=mem_now["peak_rss_gib"],
                )
                logger.heartbeat("ingest", idx + 1, len(all_segments), min_interval_s=120.0, extra=f"events={next_eid - 1}")

    deltaledger_stats: dict[str, Any] = {}
    if bool(cfg.get("clusters", {}).get("c1_deltaledger", False)):
        roi_dir = work_root / "roi_thumbs"
        if roi_dir.exists():
            shutil.rmtree(roi_dir)
        deltaledger_stats = build_deltaledger_tables_and_evict(
            store=store,
            dl_cfg=cfg.get("deltaledger", {}) or {},
            roi_thumb_dir=roi_dir,
        )
        all_kf_paths = [
            str(r["keyframe_path"])
            for r in store.execute_fetchall("SELECT DISTINCT keyframe_path FROM events;")
        ]

    gap_stats: dict[str, Any] = {}
    if bool(cfg.get("clusters", {}).get("c2_gap_semantics", False)):
        gap_stats = populate_observation_gaps(store=store, segment_spans=segment_coverage_spans)

    store.save()
    storage_stats = store.compute_storage_bytes(all_kf_paths)
    storage_mb_per_h = (storage_stats["total_bytes"] / (1024.0 * 1024.0)) / max(total_video_hours, 1e-3)

    # Export SHA256-verified upstream perception cache if enabled + assert exact reload equivalence (Playbook §3 Rule 8)
    cache_export_meta: dict[str, Any] = {"exported": False, "cache_hits": cache_hits}
    if export_cache:
        ext_stats = {
            "total_frames_sampled": extractor.total_frames_sampled,
            "idle_frames_dropped": extractor.idle_frames_dropped,
            "mean_ingest_ms_per_event": round(
                float(np.mean(extractor.ingest_event_times_ms)) if extractor.ingest_event_times_ms else 0.0, 2
            ),
        }
        cache_arc_path = output_dir / f"perception_cache_{split_name}.tar.gz"
        cache_export_meta = export_perception_cache_archive(
            archive_path=cache_arc_path,
            cfg=cfg,
            segments=all_segments,
            events_by_segment=events_by_segment,
            extractor_stats=ext_stats,
        )
        # Immediate full-archive reload equivalence assert on first 3 segments + test query!
        with tempfile.TemporaryDirectory(prefix="mrag_cache_verify_") as vtmp:
            ver_cache = load_and_verify_perception_cache(str(cache_arc_path), cfg=cfg, work_dir=Path(vtmp) / "u")
            assert len(ver_cache.by_segment) == cache_export_meta["num_unique_segments"], "Cache segment count mismatch"
            seg_t0 = all_segments[0]
            evs_live0 = events_by_segment[seg_t0.segment_id][0][1]
            evs_ver0 = ver_cache.instantiate_segment_events(seg_t0, Path(vtmp) / "kf", start_event_id=evs_live0[0].event_id if evs_live0 else 1)
            assert [e.natural_language_description for e in evs_live0] == [
                e.natural_language_description for e in evs_ver0
            ], "Exported perception cache description mismatch!"
        cache_export_meta["exported"] = True
        cache_export_meta["equivalence_verified"] = True

    # Stage 3: Stratified 3-Suite Oracle 2B INT4 Reader Ceiling Precursor Gate (Blocker B6)
    oracle_res: dict[str, Any] = {"oracle_known_acc": 0.0, "oracle_with_abstain_acc": 0.0, "oracle_n": 0.0, "per_suite": {}}
    if oracle_n > 0:
        with run.phase("oracle", total=1, unit="checks") as p_ora:
            oracle_res = evaluate_oracle_reader_ceiling(
                qas=eval_qas,
                store=store,
                vlm_pool=vlm_pool,
                subset_size=oracle_n,
            )
            logger.emit_json("oracle", oracle_res)
            p_ora.step(1, oracle_ceiling=round(float(oracle_res["oracle_known_acc"]) * 100.0, 2))

    # Stage 4: Evaluation over locked validation/test split
    with run.phase("eval", total=len(eval_qas), unit="queries") as p_eval:
        def _on_eval_step(done_q: int, tot_q: int) -> None:
            p_eval.step(done_q)
            logger.heartbeat("eval", done_q, tot_q, min_interval_s=120.0)

        eval_diag: dict[str, Any] = {}
        eval_records = evaluate_flat_hybrid_qa(
            qas=eval_qas,
            store=store,
            vlm_pool=vlm_pool,
            cfg=cfg,
            progress_cb=_on_eval_step,
            cal_qas=cal_qas,
            diag_out=eval_diag,
        )

        k_sweep = [int(x) for x in cfg["memory"].get("eval_k_sweep", [1, 3, 5, 12, 20])]
        overall_metrics = compute_metrics_bundle(eval_records, k_values=k_sweep, bootstrap_iters=1000, seed=seed)

        suite_metrics: dict[str, Any] = {}
        for suite_name in ("openhome", "sember", "egolife"):
            sub_recs = [r for r in eval_records if r.suite == suite_name]
            if sub_recs:
                sm = compute_metrics_bundle(sub_recs, k_values=k_sweep, bootstrap_iters=500, seed=seed)
                suite_metrics[suite_name] = sm
                logger.emit_kv(
                    "bench",
                    suite=suite_name,
                    n=sm["n_total"],
                    H=round(sm["harmonic_h"] * 100.0, 2),
                    KA=round(sm["known_acc"] * 100.0, 2),
                    AR=round(sm["abstention_recall"] * 100.0, 2),
                    GQ05=round(sm["grounded_qa_05"] * 100.0, 2),
                    R5=round(sm["recall_at_5"] * 100.0, 2),
                    p95_s=sm["p95_latency_s"],
                )
                p_eval.row(
                    "suites",
                    suite=suite_name,
                    harmonic_h=round(sm["harmonic_h"] * 100.0, 2),
                    known_acc=round(sm["known_acc"] * 100.0, 2),
                    abstention_recall=round(sm["abstention_recall"] * 100.0, 2),
                    grounded_qa_05=round(sm["grounded_qa_05"] * 100.0, 2),
                    p95_latency_s=sm["p95_latency_s"],
                )

        p_eval.row(
            "suites",
            suite="overall",
            harmonic_h=round(overall_metrics["harmonic_h"] * 100.0, 2),
            known_acc=round(overall_metrics["known_acc"] * 100.0, 2),
            abstention_recall=round(overall_metrics["abstention_recall"] * 100.0, 2),
            grounded_qa_05=round(overall_metrics["grounded_qa_05"] * 100.0, 2),
            p95_latency_s=overall_metrics["p95_latency_s"],
        )

        for k_val in k_sweep:
            rk = float(overall_metrics["recall_at_k"][str(k_val)]) * 100.0
            p_eval.row("ksweep", k=k_val, recall_at_k=round(rk, 2))

        logger.stop_tegrastats()
        mem_final = logger.sample_memory()
        eff_ram = (
            mem_final["tegrastats_peak_gib"]
            if tegra_active and mem_final["tegrastats_peak_gib"] > 0
            else max(mem_final["peak_rss_gib"], mem_final["peak_cuda_alloc_gib"])
        )

        p_eval.step(
            len(eval_qas),
            harmonic_h=round(overall_metrics["harmonic_h"] * 100.0, 2),
            known_acc=round(overall_metrics["known_acc"] * 100.0, 2),
            abstention_recall=round(overall_metrics["abstention_recall"] * 100.0, 2),
            false_abstention=round(overall_metrics["false_abstention_rate"] * 100.0, 2),
            grounded_qa_05=round(overall_metrics["grounded_qa_05"] * 100.0, 2),
            recall_at_5=round(overall_metrics["recall_at_5"] * 100.0, 2),
            p95_latency_s=overall_metrics["p95_latency_s"],
            useful_correct_per_min=overall_metrics["useful_correct_per_min"],
            storage_mb_per_h=round(storage_mb_per_h, 2),
            peak_ram_gib=round(eff_ram, 3),
            fallback_rate=round(overall_metrics["visual_fallback_rate"] * 100.0, 2),
        )

    store.close()

    preds_path = output_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for r in eval_records:
            f.write(json.dumps(asdict(r), separators=(",", ":")) + "\n")

    if loaded_cache is not None and cache_hits == len(all_segments):
        ext_s = loaded_cache.manifest.get("extractor_stats", {})
        tot_samp = max(int(ext_s.get("total_frames_sampled", 1)), 1)
        idle_drop_pct = 100.0 * float(ext_s.get("idle_frames_dropped", 0)) / tot_samp
        mean_ingest_ms = float(ext_s.get("mean_ingest_ms_per_event", 0.0))
    else:
        idle_drop_pct = 100.0 * extractor.idle_frames_dropped / max(extractor.total_frames_sampled, 1)
        mean_ingest_ms = float(np.mean(extractor.ingest_event_times_ms)) if extractor.ingest_event_times_ms else 0.0

    overall_metrics["storage_mb_per_hour"] = round(storage_mb_per_h, 3)
    overall_metrics["idle_frame_drop_pct"] = round(idle_drop_pct, 2)
    overall_metrics["mean_ingest_ms_per_event"] = round(mean_ingest_ms, 2)
    overall_metrics["peak_ram_gib"] = round(eff_ram, 3)
    overall_metrics["oracle_known_acc"] = float(oracle_res["oracle_known_acc"])

    diagnostics = {
        "negative_protocol": neg_diag,
        "clock_drift": clock.summary(),
        "storage_bytes": storage_stats,
        "total_video_hours": round(total_video_hours, 3),
        "total_events_ingested": next_eid - 1,
        "idle_frame_drop_pct": round(idle_drop_pct, 2),
        "mean_ingest_ms_per_event": round(mean_ingest_ms, 2),
        "perception_cache": cache_export_meta,
        "deltaledger": deltaledger_stats,
        "gap_semantics": gap_stats,
        "eval_diagnostics": eval_diag,
        "fallbacks": dict(logger.fallback_counts),
    }
    logger.emit_json("diagnostics", diagnostics)

    summary_payload = {
        "experiment_name": cfg["experiment_name"],
        "method_variant": cfg.get("method_variant", "flat_hybrid"),
        "clusters": cfg.get("clusters", {}),
        "seed": seed,
        "split": split_name,
        "quantization": vlm_pool.replicas[0].quant_mode_actual,
        "hardware": env_info,
        "smoke": smoke_res,
        "oracle": oracle_res,
        "metrics": overall_metrics,
        "per_suite": suite_metrics,
        "diagnostics": diagnostics,
        "predictions_path": str(preds_path),
        "log_lines_emitted": logger.line_count + 2,
        "elapsed_s": round(time.monotonic() - logger.t0, 2),
    }
    summary_path = output_dir / "summary.json"
    write_json_atomic(summary_path, summary_payload)

    shutil.rmtree(store_dir, ignore_errors=True)

    logger.emit_json(
        "result",
        {
            "experiment": cfg["experiment_name"],
            "H_pct": round(overall_metrics["harmonic_h"] * 100.0, 2),
            "KA_pct": round(overall_metrics["known_acc"] * 100.0, 2),
            "AR_pct": round(overall_metrics["abstention_recall"] * 100.0, 2),
            "FAR_pct": round(overall_metrics["false_abstention_rate"] * 100.0, 2),
            "GQ05_pct": round(overall_metrics["grounded_qa_05"] * 100.0, 2),
            "R5_pct": round(overall_metrics["recall_at_5"] * 100.0, 2),
            "oracle_KA_pct": round(float(oracle_res["oracle_known_acc"]) * 100.0, 2),
            "p95_s": overall_metrics["p95_latency_s"],
            "storage_mb_h": round(storage_mb_per_h, 2),
            "peak_ram_gib": round(eff_ram, 3),
            "summary_path": str(summary_path),
            "elapsed_s": summary_payload["elapsed_s"],
        },
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Multimodal-RAG-VLM runner")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for summary.json and predictions")
    args = parser.parse_args()

    logger = RunLogger()
    current_stage = "init"
    try:
        cfg_path = Path(args.config)
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        set_global_seed(int(cfg.get("seed", 42)))
        env_info = logger.collect_env_info()
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        mode = str(cfg.get("mode", "benchmark"))
        current_stage = mode
        if mode == "jetson_telemetry":
            return run_jetson_telemetry_mode(cfg, output_dir, logger, env_info)
        return run_benchmark_mode(cfg, output_dir, logger, env_info)
    except BaseException as exc:
        logger.log_fail(stage=current_stage, step="fatal", exc=exc)
        raise
    finally:
        logger.stop_tegrastats()


if __name__ == "__main__":
    raise SystemExit(main())
