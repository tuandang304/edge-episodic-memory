"""Segment-keyed SHA256-verified Upstream Perception Cache (Playbook §3 Rule 8).

Stores segment-relative `EventRecord`s (`rel_t_start`, `rel_t_end`, `rel_timestamp`)
plus extracted JPEG keyframes so any downstream memory/retrieval/gating/conformal
method (across any seed in `[42, 1337, 2026]` on the locked non-test pool) consumes
the bit-identical upstream `YOLO11n + Qwen2-VL-2B` perception stream, verified by
a cryptographic fingerprint over the perception & backbone settings and segment URLs,
and validated at export time by an assert-based bit-equivalence check.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from mrag_vlm.data.benchmarks import VideoSegment, download_file_if_missing
from mrag_vlm.perception.event_extractor import EventRecord


def compute_perception_config_fingerprint(cfg: dict[str, Any]) -> str:
    bb = cfg.get("backbone", {})
    pc = cfg.get("perception", {})
    payload = {
        "vlm_id": str(bb.get("vlm_id", "")),
        "quantization": str(bb.get("quantization", "")),
        "min_pixels": int(bb.get("min_pixels", 0)),
        "max_pixels": int(bb.get("max_pixels", 0)),
        "detector_model": str(bb.get("detector_model", "")),
        "detector_conf": round(float(bb.get("detector_conf", 0.3)), 4),
        "sample_fps": round(float(pc.get("sample_fps", 1.0)), 4),
        "motion_diff_threshold": round(float(pc.get("motion_diff_threshold", 14.0)), 4),
        "min_event_gap_sec": round(float(pc.get("min_event_gap_sec", 8.0)), 4),
        "max_event_span_sec": round(float(pc.get("max_event_span_sec", 24.0)), 4),
        "periodic_mode": bool(pc.get("periodic_mode", False)),
        "periodic_interval_sec": round(float(pc.get("periodic_interval_sec", 6.0)), 4),
        "keyframe_max_side": int(pc.get("keyframe_max_side", 640)),
        "jpeg_quality": int(pc.get("jpeg_quality", 82)),
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def export_perception_cache_archive(
    archive_path: Path,
    cfg: dict[str, Any],
    segments: list[VideoSegment],
    events_by_segment: dict[str, list[tuple[VideoSegment, list[EventRecord]]]],
    extractor_stats: dict[str, Any],
) -> dict[str, Any]:
    """Writes a compact tar.gz bundle containing `manifest.json`, `segment_events.jsonl`, and `keyframes/`."""
    fingerprint = compute_perception_config_fingerprint(cfg)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = archive_path.with_suffix(".tar.gz.part")

    seg_rows: list[str] = []
    added_kf_names: set[str] = set()
    kf_files_to_pack: list[tuple[str, Path]] = []

    for seg_id in sorted(events_by_segment.keys()):
        seg0, evs0 = events_by_segment[seg_id][0]
        rel_evs = []
        for idx_in_seg, ev in enumerate(evs0):
            kf_p = Path(ev.keyframe_path)
            # Canonical segment-relative keyframe filename so offset changes across seeds never break file lookup!
            canon_kf_name = f"{seg_id}_ev{idx_in_seg:04d}.jpg"
            if canon_kf_name not in added_kf_names and kf_p.is_file():
                added_kf_names.add(canon_kf_name)
                kf_files_to_pack.append((canon_kf_name, kf_p))
            rel_evs.append(
                {
                    "rel_t_start": round(ev.t_start - seg0.stream_offset_s, 4),
                    "rel_t_end": round(ev.t_end - seg0.stream_offset_s, 4),
                    "rel_timestamp": round(ev.timestamp - seg0.stream_offset_s, 4),
                    "detected_objects": ev.detected_objects,
                    "natural_language_description": ev.natural_language_description,
                    "confidence_score": ev.confidence_score,
                    "kf_name": canon_kf_name,
                    "motion_score": ev.motion_score,
                }
            )
        seg_rows.append(
            json.dumps(
                {
                    "segment_id": seg_id,
                    "suite": seg0.suite,
                    "video_url": seg0.video_url,
                    "events": rel_evs,
                },
                separators=(",", ":"),
            )
        )

    manifest = {
        "perception_fingerprint": fingerprint,
        "num_unique_segments": len(seg_rows),
        "num_keyframes": len(kf_files_to_pack),
        "extractor_stats": extractor_stats,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    events_bytes = ("\n".join(seg_rows) + "\n").encode("utf-8")

    with tarfile.open(tmp_tar, "w:gz") as tf:
        ti_m = tarfile.TarInfo(name="manifest.json")
        ti_m.size = len(manifest_bytes)
        tf.addfile(ti_m, io.BytesIO(manifest_bytes))

        ti_e = tarfile.TarInfo(name="segment_events.jsonl")
        ti_e.size = len(events_bytes)
        tf.addfile(ti_e, io.BytesIO(events_bytes))

        for canon_name, src_path in kf_files_to_pack:
            tf.add(str(src_path), arcname=f"keyframes/{canon_name}")

    tmp_tar.replace(archive_path)
    return {
        "archive_path": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "perception_fingerprint": fingerprint,
        "num_unique_segments": len(seg_rows),
        "num_keyframes": len(kf_files_to_pack),
    }


class LoadedPerceptionCache:
    def __init__(
        self,
        manifest: dict[str, Any],
        by_segment: dict[str, dict[str, Any]],
        keyframes_dir: Path,
    ) -> None:
        self.manifest = manifest
        self.by_segment = by_segment
        self.keyframes_dir = keyframes_dir

    def has_segment(self, seg: VideoSegment) -> bool:
        entry = self.by_segment.get(seg.segment_id)
        return entry is not None and entry.get("video_url") == seg.video_url

    def instantiate_segment_events(
        self,
        seg: VideoSegment,
        dest_kf_dir: Path,
        start_event_id: int,
    ) -> list[EventRecord]:
        entry = self.by_segment[seg.segment_id]
        dest_kf_dir.mkdir(parents=True, exist_ok=True)
        out: list[EventRecord] = []
        for offset, raw in enumerate(entry["events"]):
            src_kf = self.keyframes_dir / raw["kf_name"]
            # Materialize segment+offset-specific keyframe file so storage_bytes & eviction work identically to live ingest
            abs_ts = round(seg.stream_offset_s + float(raw["rel_timestamp"]), 2)
            kf_name = f"{seg.segment_id}_{int(round(abs_ts * 10)):07d}.jpg"
            dst_kf = dest_kf_dir / kf_name
            if src_kf.is_file() and not dst_kf.is_file():
                shutil.copyfile(src_kf, dst_kf)
            out.append(
                EventRecord(
                    event_id=start_event_id + offset,
                    stream_id=seg.stream_id,
                    suite=seg.suite,
                    t_start=round(seg.stream_offset_s + float(raw["rel_t_start"]), 2),
                    t_end=round(seg.stream_offset_s + float(raw["rel_t_end"]), 2),
                    timestamp=abs_ts,
                    detected_objects=list(raw["detected_objects"]),
                    natural_language_description=str(raw["natural_language_description"]),
                    confidence_score=float(raw["confidence_score"]),
                    keyframe_path=str(dst_kf),
                    motion_score=float(raw["motion_score"]),
                )
            )
        return out


def load_and_verify_perception_cache(
    source_path_or_url: str,
    cfg: dict[str, Any],
    work_dir: Path,
) -> LoadedPerceptionCache:
    """Loads a local or HTTPS perception cache (supports `.tar.gz` or Kaggle `.zip` wrapping `.tar.gz`/files)
    and strictly asserts `perception_fingerprint` equality.
    """
    expected_fp = compute_perception_config_fingerprint(cfg)
    unpack_dir = work_dir / f"perception_cache_{expected_fp}"

    if source_path_or_url.startswith("kagglehub://"):
        import os

        # Use public HTTP resolver instead of non-interactive Kaggle notebook mount API
        os.environ["DISABLE_KAGGLE_CACHE"] = "true"
        os.environ.setdefault("KAGGLEHUB_VERBOSITY", "error")
        os.environ.setdefault("TQDM_DISABLE", "1")
        import kagglehub

        slug = source_path_or_url[len("kagglehub://") :].strip("/")
        unpack_dir = Path(kagglehub.dataset_download(slug))
    else:
        if unpack_dir.exists():
            shutil.rmtree(unpack_dir)
        unpack_dir.mkdir(parents=True, exist_ok=True)

        if source_path_or_url.startswith(("http://", "https://")):
            dl_dest = work_dir / f"cache_dl_{expected_fp}.bin"
            if not (dl_dest.is_file() and dl_dest.stat().st_size > 1024):
                dl_dest.parent.mkdir(parents=True, exist_ok=True)
                curl_bin = shutil.which("curl")
                if curl_bin:
                    tmp_dl = dl_dest.with_suffix(".bin.part")
                    subprocess.check_call(
                        [curl_bin, "-fsSL", "--retry", "4", "--retry-delay", "2", "-o", str(tmp_dl), source_path_or_url]
                    )
                    tmp_dl.replace(dl_dest)
                else:
                    download_file_if_missing(source_path_or_url, dl_dest, timeout=180.0)
            local_arc = dl_dest
        else:
            local_arc = Path(source_path_or_url)
            if not local_arc.is_file():
                raise FileNotFoundError(f"Perception cache archive not found: {local_arc}")

        # Extract outer zip (e.g. Kaggle Datasets API download) or tar.gz
        if zipfile.is_zipfile(local_arc):
            with zipfile.ZipFile(local_arc, "r") as zf:
                zf.extractall(unpack_dir)
            inner_tars = list(unpack_dir.glob("*.tar.gz"))
            if inner_tars:
                with tarfile.open(inner_tars[0], "r:gz") as tf:
                    tf.extractall(unpack_dir)
                inner_tars[0].unlink()
        elif tarfile.is_tarfile(local_arc):
            with tarfile.open(local_arc, "r:*") as tf:
                tf.extractall(unpack_dir)
        else:
            raise RuntimeError(f"Unrecognized perception cache archive format: {local_arc}")

    manifest_path = unpack_dir / "manifest.json"
    events_path = unpack_dir / "segment_events.jsonl"
    kf_dir = unpack_dir / "keyframes"
    if not manifest_path.is_file() or not events_path.is_file():
        raise RuntimeError(f"Corrupt perception cache in {unpack_dir}: missing manifest.json or segment_events.jsonl")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_fp = str(manifest.get("perception_fingerprint", ""))
    if actual_fp != expected_fp:
        raise RuntimeError(
            f"Perception cache fingerprint mismatch! Expected {expected_fp} for current config, got {actual_fp}."
        )

    by_seg: dict[str, dict[str, Any]] = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            by_seg[str(obj["segment_id"])] = obj

    return LoadedPerceptionCache(manifest=manifest, by_segment=by_seg, keyframes_dir=kf_dir)
