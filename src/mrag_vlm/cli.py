"""Main CLI entry point for Multimodal-RAG-VLM experiments and Jetson telemetry."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image

import orx_run as orx
from mrag_vlm.clock import MonotonicSyncedClock
from mrag_vlm.data.benchmarks import (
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
from mrag_vlm.memory.store import EpisodicMemoryStore, TextEmbedder
from mrag_vlm.perception.event_extractor import EventPerceptionExtractor
from mrag_vlm.qa.pipeline import (
    evaluate_flat_hybrid_qa,
    evaluate_oracle_reader_ceiling,
    run_fail_fast_smoke_and_step0_checks,
)
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_jetson_telemetry_mode(cfg: dict[str, Any], output_dir: Path, logger: RunLogger, env_info: dict[str, Any]) -> int:
    """Blocker Safeguard B2-B3: Direct on-device unified RAM & cold/warm ROI vs full-frame prefill benchmark."""
    orx.plan(
        [
            "install",
            {"phase": "preflight", "of": 3, "unit": "checks"},
            {"phase": "index_bench", "of": 4, "unit": "scales"},
            {"phase": "vlm_prefill", "of": 40, "unit": "trials"},
        ]
    )
    clock = MonotonicSyncedClock()
    tegra_active = logger.start_tegrastats_if_available()

    run = orx.progress(total=3, unit="checks", phase="preflight", rank=0)
    idle_mem = logger.sample_memory()
    run.step(1, peak_ram_gib=max(idle_mem["peak_sys_used_gib"], idle_mem["peak_rss_gib"]))

    # Lazy-import transformers after NumPy ABI is verified; avoid pulling pandas/sklearn if unused
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    embedder = TextEmbedder(str(cfg["backbone"]["embedder_id"]))
    emb_mem = logger.sample_memory()
    run.step(2, peak_ram_gib=max(emb_mem["peak_sys_used_gib"], emb_mem["peak_rss_gib"]))

    vlm_pool = VLMBackbonePool(cfg["backbone"], logger=logger, max_replicas=1)
    vlm_mem = logger.sample_memory()
    run.step(3, peak_ram_gib=max(vlm_mem["peak_sys_used_gib"], vlm_mem["peak_rss_gib"]))
    run.flush()

    # Benchmark SQLite WAL + FAISS SQ8 vs Flat memory & search latency across scales
    scales = [1000, 10000, 50000, 100000]
    index_rows = []
    rng = np.random.default_rng(int(cfg["seed"]))
    with run.phase("index_bench", total=len(scales), unit="scales") as p:
        for i, n_ev in enumerate(scales, 1):
            import faiss

            vecs = rng.standard_normal((n_ev, embedder.dim), dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
            idx_sq8 = faiss.IndexScalarQuantizer(embedder.dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
            t_b0 = time.perf_counter()
            idx_sq8.train(vecs[: min(n_ev, 10000)])
            idx_sq8.add(vecs)
            build_ms = (time.perf_counter() - t_b0) * 1000.0
            q_v = vecs[:1]
            t_s0 = time.perf_counter()
            for _ in range(20):
                idx_sq8.search(q_v, 12)
            search_ms = (time.perf_counter() - t_s0) * 1000.0 / 20.0
            sq8_mb = round((n_ev * embedder.dim) / (1024.0 * 1024.0), 2)
            index_rows.append({"events": n_ev, "sq8_mb": sq8_mb, "build_ms": round(build_ms, 2), "search_ms": round(search_ms, 3)})
            p.row("index_scales", events=n_ev, sq8_mb=sq8_mb, search_ms=round(search_ms, 3))
            p.step(i)

    # Benchmark cold vs warm text-only, padded ROI crop (160x160), and full 640x480 keyframe prefill+decode
    full_img = Image.fromarray(rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8))
    roi_img = Image.fromarray(rng.integers(0, 255, size=(168, 168, 3), dtype=np.uint8))
    opts_prompt = "Episodic log: [E1] (12.0s) Person placed keys on table.\nQuestion: Where are the keys?\nOptions:\nA. Table\nB. Sofa\nC. Counter\nD. Cannot be determined\nReply with letter."

    text_lats, roi_lats, full_lats = [], [], []
    cold_roi_s = 0.0
    cold_full_s = 0.0
    with run.phase("vlm_prefill", total=40, unit="trials") as p:
        for step_i in range(1, 41):
            clock.now_monotonic_wall()
            if step_i <= 12:
                res = vlm_pool.answer_mcq(opts_prompt, 4, images=None, max_new_tokens=8)
                text_lats.append(res.latency_s)
            elif step_i <= 26:
                res = vlm_pool.answer_mcq(opts_prompt, 4, images=[roi_img], max_new_tokens=8)
                if cold_roi_s == 0.0:
                    cold_roi_s = res.latency_s
                else:
                    roi_lats.append(res.latency_s)
            else:
                res = vlm_pool.answer_mcq(opts_prompt, 4, images=[full_img], max_new_tokens=8)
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

    # Load and verify deterministic benchmark manifests & negative queries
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

    # Instantiate single-resident VLM pool, embedder, and YOLO11n event extractor
    embedder = TextEmbedder(str(cfg["backbone"]["embedder_id"]))
    vlm_pool = VLMBackbonePool(cfg["backbone"], logger=logger, max_replicas=2)
    extractor = EventPerceptionExtractor(cfg=cfg, vlm_pool=vlm_pool, logger=logger)

    # Stage 1: Fail-fast smoke + step-0 equivalence + log-line projection check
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

    # Stage 2: Stream download + event-triggered extraction + SQLite/FAISS ingestion
    work_root = Path(os.environ.get("MRAG_SCRATCH_DIR", "/tmp/mrag_work"))
    vid_tmp_dir = work_root / "videos"
    kf_dir = work_root / "keyframes"
    store_dir = output_dir / "episodic_store"
    if store_dir.exists():
        shutil.rmtree(store_dir)
    if kf_dir.exists():
        shutil.rmtree(kf_dir)

    store = EpisodicMemoryStore(
        store_dir=store_dir,
        embedder=embedder,
        faiss_index_type=str(cfg["memory"]["faiss_index_type"]),
        rrf_k0=int(cfg["memory"]["rrf_k0"]),
    )

    next_eid = 1
    total_video_hours = 0.0
    all_kf_paths: list[str] = []

    # Prefetch up to 4 videos ahead in background IO threads while GPUs run YOLO + VLM!
    with run.phase("ingest", total=len(all_segments), unit="videos") as p_ing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as dl_pool:
            future_map: dict[int, concurrent.futures.Future[Path]] = {}
            for pre_i in range(min(6, len(all_segments))):
                seg0 = all_segments[pre_i]
                future_map[pre_i] = dl_pool.submit(
                    download_file_if_missing, seg0.video_url, vid_tmp_dir / f"{seg0.segment_id}.mp4"
                )

            for idx, seg in enumerate(all_segments):
                nxt_i = idx + 6
                if nxt_i < len(all_segments):
                    seg_n = all_segments[nxt_i]
                    future_map[nxt_i] = dl_pool.submit(
                        download_file_if_missing, seg_n.video_url, vid_tmp_dir / f"{seg_n.segment_id}.mp4"
                    )

                clock.now_monotonic_wall()
                mp4_path = future_map.pop(idx).result()
                try:
                    evs = extractor.process_segment(mp4_path, seg, kf_dir, start_event_id=next_eid)
                    next_eid += len(evs)
                    store.ingest_events(evs)
                    all_kf_paths.extend(e.keyframe_path for e in evs)
                    total_video_hours += seg.est_duration_s / 3600.0
                finally:
                    # Delete raw MP4 immediately after keyframe extraction to keep scratch disk < 2.5 GB
                    if mp4_path.is_file():
                        mp4_path.unlink()

                if (idx + 1) % 8 == 0 or (idx + 1) == len(all_segments):
                    mem_now = logger.sample_memory()
                    p_ing.step(
                        idx + 1,
                        events_logged=next_eid - 1,
                        peak_ram_gib=mem_now["peak_rss_gib"],
                    )
                logger.heartbeat("ingest", idx + 1, len(all_segments), min_interval_s=120.0, extra=f"events={next_eid - 1}")

    # Persist store before evaluation (CUSTOM.md: save intermediate state before eval)
    store.save()
    storage_stats = store.compute_storage_bytes(all_kf_paths)
    storage_mb_per_h = (storage_stats["total_bytes"] / (1024.0 * 1024.0)) / max(total_video_hours, 1e-3)

    # Stage 3: Oracle 3B Reader Ceiling Precursor Gate (Blocker B6)
    oracle_res = {"oracle_known_acc": 0.0, "oracle_n": 0.0}
    if oracle_n > 0:
        with run.phase("oracle", total=1, unit="checks") as p_ora:
            oracle_res = evaluate_oracle_reader_ceiling(
                qas=eval_qas,
                store=store,
                vlm_pool=vlm_pool,
                subset_size=oracle_n,
            )
            logger.emit_json("oracle", oracle_res)
            p_ora.step(1, oracle_ceiling=round(oracle_res["oracle_known_acc"] * 100.0, 2))

    # Stage 4: Evaluation over locked validation/test split
    with run.phase("eval", total=len(eval_qas), unit="queries") as p_eval:
        def _on_eval_step(done_q: int, tot_q: int) -> None:
            if done_q % 15 == 0 or done_q == tot_q:
                p_eval.step(done_q)
            logger.heartbeat("eval", done_q, tot_q, min_interval_s=120.0)

        eval_records = evaluate_flat_hybrid_qa(
            qas=eval_qas,
            store=store,
            vlm_pool=vlm_pool,
            cfg=cfg,
            progress_cb=_on_eval_step,
        )

        k_sweep = [int(x) for x in cfg["memory"].get("eval_k_sweep", [1, 3, 5, 12, 20])]
        overall_metrics = compute_metrics_bundle(eval_records, k_values=k_sweep, bootstrap_iters=1000, seed=seed)

        # Per-suite breakdown rows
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

    # Save raw predictions for rescoring (Playbook §3 Rule 3)
    preds_path = output_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for r in eval_records:
            f.write(json.dumps(asdict(r), separators=(",", ":")) + "\n")

    idle_drop_pct = (100.0 * extractor.idle_frames_dropped / max(extractor.total_frames_sampled, 1))
    mean_ingest_ms = float(np.mean(extractor.ingest_event_times_ms)) if extractor.ingest_event_times_ms else 0.0

    overall_metrics["storage_mb_per_hour"] = round(storage_mb_per_h, 3)
    overall_metrics["idle_frame_drop_pct"] = round(idle_drop_pct, 2)
    overall_metrics["mean_ingest_ms_per_event"] = round(mean_ingest_ms, 2)
    overall_metrics["peak_ram_gib"] = round(eff_ram, 3)
    overall_metrics["oracle_known_acc"] = oracle_res["oracle_known_acc"]

    diagnostics = {
        "negative_protocol": neg_diag,
        "clock_drift": clock.summary(),
        "storage_bytes": storage_stats,
        "total_video_hours": round(total_video_hours, 3),
        "total_events_ingested": next_eid - 1,
        "idle_frame_drop_pct": round(idle_drop_pct, 2),
        "mean_ingest_ms_per_event": round(mean_ingest_ms, 2),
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

    # Remove heavy temporary keyframe directory inside output_dir if needed so Kaggle output stays light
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
            "oracle_KA_pct": round(oracle_res["oracle_known_acc"] * 100.0, 2),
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
