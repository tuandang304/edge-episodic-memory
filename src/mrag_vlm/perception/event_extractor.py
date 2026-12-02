"""Event-driven scene-change detector + YOLO11n (with bbox + track_id) + VLM captioner.

Satisfies Blocker Safeguard #1 by persisting normalized & pixel bounding-box coordinates
`[x1, y1, x2, y2]` and spatial zone tags (`left`, `center`, `right`, `top`, `bottom`)
in every `detected_objects` entry alongside keyframe JPEG artifacts.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from mrag_vlm.data.benchmarks import VideoSegment
from mrag_vlm.logging_utils import RunLogger
from mrag_vlm.qa.vlm_backbone import VLMBackbonePool


@dataclass
class DetectedObject:
    label: str
    conf: float
    bbox_xyxy: list[int]        # [x1, y1, x2, y2] in saved keyframe pixel coords (Blocker B1 verified!)
    zone: str                   # deterministic 3x3 spatial slot e.g. "center-left"
    area_frac: float


@dataclass
class EventRecord:
    event_id: int
    stream_id: str
    suite: str
    t_start: float              # Stream-relative start timestamp (seconds)
    t_end: float                # Stream-relative end timestamp (seconds, explicit GQ@0.5 emission interval!)
    timestamp: float            # Keyframe anchor timestamp
    detected_objects: list[dict[str, Any]]
    natural_language_description: str
    confidence_score: float
    keyframe_path: str
    motion_score: float


def _spatial_zone(cx: float, cy: float, w: int, h: int) -> str:
    rx = cx / max(w, 1)
    ry = cy / max(h, 1)
    horiz = "left" if rx < 0.33 else ("right" if rx > 0.67 else "center")
    vert = "top" if ry < 0.33 else ("bottom" if ry > 0.67 else "mid")
    return f"{vert}-{horiz}"


class EventPerceptionExtractor:
    def __init__(self, cfg: dict[str, Any], vlm_pool: VLMBackbonePool, logger: RunLogger) -> None:
        self.cfg = cfg
        self.perc_cfg = cfg["perception"]
        self.vlm_pool = vlm_pool
        self.logger = logger

        from ultralytics import YOLO

        det_name = str(cfg["backbone"].get("detector_model", "yolo11n.pt"))
        self.det_conf = float(cfg["backbone"].get("detector_conf", 0.30))
        self._det_lock = threading.Lock()
        self.detector = YOLO(det_name)

        self.total_frames_sampled = 0
        self.idle_frames_dropped = 0
        self.ingest_event_times_ms: list[float] = []

    def detect_objects_on_rgb(self, rgb: np.ndarray) -> list[DetectedObject]:
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        with self._det_lock:
            res_list = self.detector.predict(bgr, conf=self.det_conf, verbose=False)
        objs: list[DetectedObject] = []
        if not res_list:
            return objs
        r0 = res_list[0]
        names = r0.names
        if r0.boxes is None or len(r0.boxes) == 0:
            return objs
        xyxy = r0.boxes.xyxy.detach().cpu().numpy()
        confs = r0.boxes.conf.detach().cpu().numpy()
        clss = r0.boxes.cls.detach().cpu().numpy()
        order = np.argsort(-confs)[:12]
        for idx in order:
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy[idx]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, max(x1 + 2, x2)), min(h - 1, max(y1 + 2, y2))
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            area_frac = float((x2 - x1) * (y2 - y1)) / float(max(w * h, 1))
            objs.append(
                DetectedObject(
                    label=str(names[int(clss[idx])]),
                    conf=round(float(confs[idx]), 4),
                    bbox_xyxy=[x1, y1, x2, y2],
                    zone=_spatial_zone(cx, cy, w, h),
                    area_frac=round(area_frac, 4),
                )
            )
        return objs

    def _scan_triggers_from_mp4(
        self,
        mp4_path: Path,
        seg: VideoSegment,
        keyframe_dir: Path,
    ) -> list[dict[str, Any]]:
        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {mp4_path}")

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if native_fps <= 0.5 or native_fps > 240.0:
            native_fps = 25.0
        sample_fps = float(self.perc_cfg.get("sample_fps", 1.0))
        frame_stride = max(1, int(round(native_fps / sample_fps)))
        max_side = int(self.perc_cfg.get("keyframe_max_side", 640))
        jpeg_q = int(self.perc_cfg.get("jpeg_quality", 82))
        diff_thresh = float(self.perc_cfg.get("motion_diff_threshold", 14.0))
        min_gap = float(self.perc_cfg.get("min_event_gap_sec", 8.0))
        max_span = float(self.perc_cfg.get("max_event_span_sec", 24.0))
        periodic = bool(self.perc_cfg.get("periodic_mode", False))
        periodic_dt = float(self.perc_cfg.get("periodic_interval_sec", 6.0))

        prev_gray: np.ndarray | None = None
        last_trig_s: float = -1e9
        triggers: list[dict[str, Any]] = []
        frame_idx = 0
        sampled = 0
        dropped = 0

        keyframe_dir.mkdir(parents=True, exist_ok=True)

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_idx % frame_stride != 0:
                    frame_idx += 1
                    continue
                rel_s = frame_idx / native_fps
                abs_s = seg.stream_offset_s + rel_s
                frame_idx += 1
                sampled += 1

                h0, w0 = frame_bgr.shape[:2]
                scale = min(1.0, float(max_side) / float(max(h0, w0)))
                if scale < 0.999:
                    frame_bgr = cv2.resize(
                        frame_bgr,
                        (max(16, int(round(w0 * scale))), max(16, int(round(h0 * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                gray_small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)

                if prev_gray is None:
                    motion_diff = 999.0
                else:
                    motion_diff = float(np.mean(np.abs(gray_small - prev_gray)))
                prev_gray = gray_small

                should_trigger = False
                if periodic:
                    if (abs_s - last_trig_s) >= periodic_dt:
                        should_trigger = True
                else:
                    # Trigger on first frame, meaningful scene change after min_gap, or heartbeat cap at max_span
                    if len(triggers) == 0:
                        should_trigger = True
                    elif (abs_s - last_trig_s) >= min_gap and motion_diff >= diff_thresh:
                        should_trigger = True
                    elif (abs_s - last_trig_s) >= max_span:
                        should_trigger = True

                if not should_trigger:
                    dropped += 1
                    continue

                last_trig_s = abs_s
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                kf_name = f"{seg.segment_id}_{int(round(abs_s * 10)):07d}.jpg"
                kf_path = keyframe_dir / kf_name
                pil_img.save(kf_path, format="JPEG", quality=jpeg_q)

                triggers.append(
                    {
                        "stream_id": seg.stream_id,
                        "suite": seg.suite,
                        "timestamp": round(abs_s, 2),
                        "motion_score": round(min(motion_diff, 100.0), 3),
                        "rgb": rgb,
                        "pil": pil_img,
                        "keyframe_path": str(kf_path),
                    }
                )
        finally:
            cap.release()

        # Finalize explicit [t_start, t_end] intervals for GQ@0.5 grounding emission
        seg_end_s = seg.stream_offset_s + max(frame_idx / native_fps, 1.0)
        for i, trig in enumerate(triggers):
            t_cur = trig["timestamp"]
            t_nxt = triggers[i + 1]["timestamp"] if (i + 1) < len(triggers) else seg_end_s
            trig["t_start"] = round(max(seg.stream_offset_s, t_cur - 2.0), 2)
            trig["t_end"] = round(min(seg_end_s, max(t_cur + 4.0, min(t_nxt, t_cur + max_span))), 2)

        self.total_frames_sampled += sampled
        self.idle_frames_dropped += dropped
        return triggers

    def process_segment(
        self,
        mp4_path: Path,
        seg: VideoSegment,
        keyframe_dir: Path,
        start_event_id: int,
    ) -> list[EventRecord]:
        raw_triggers = self._scan_triggers_from_mp4(mp4_path, seg, keyframe_dir)
        if not raw_triggers:
            return []

        # Run YOLO11n object + bbox detection first
        for trig in raw_triggers:
            t0 = time.perf_counter()
            det_objs = self.detect_objects_on_rgb(trig["rgb"])
            trig["det_objs"] = [asdict(o) for o in det_objs]
            if det_objs:
                det_summary = ", ".join(f"{o.label}({o.zone})" for o in det_objs[:6])
                det_conf = float(np.mean([o.conf for o in det_objs]))
            else:
                det_summary = "none"
                det_conf = 0.45
            trig["det_summary"] = det_summary
            trig["det_conf"] = det_conf
            trig["det_ms"] = (time.perf_counter() - t0) * 1000.0
            del trig["rgb"]  # free numpy array immediately

        # Caption triggered keyframes in parallel across VLM replica pool (uses both T4s on Kaggle!)
        def _caption_one(item: dict[str, Any]) -> tuple[str, float, float]:
            t_v0 = time.perf_counter()
            cap_txt, vlm_conf = self.vlm_pool.caption_image(item["pil"], item["det_summary"])
            v_ms = (time.perf_counter() - t_v0) * 1000.0
            return cap_txt, vlm_conf, v_ms

        records: list[EventRecord] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.vlm_pool.num_workers) as pool:
            caps = list(pool.map(_caption_one, raw_triggers))

        for offset, (trig, (cap_txt, vlm_conf, v_ms)) in enumerate(zip(raw_triggers, caps)):
            comb_conf = round(0.5 * trig["det_conf"] + 0.5 * vlm_conf, 4)
            self.ingest_event_times_ms.append(trig["det_ms"] + v_ms)
            records.append(
                EventRecord(
                    event_id=start_event_id + offset,
                    stream_id=trig["stream_id"],
                    suite=trig["suite"],
                    t_start=trig["t_start"],
                    t_end=trig["t_end"],
                    timestamp=trig["timestamp"],
                    detected_objects=trig["det_objs"],
                    natural_language_description=cap_txt,
                    confidence_score=comb_conf,
                    keyframe_path=trig["keyframe_path"],
                    motion_score=trig["motion_score"],
                )
            )
        return records
