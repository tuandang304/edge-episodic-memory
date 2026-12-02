"""Cluster 1: DeltaLedger — Bi-Temporal SQLite Memory, Hysteretic State Transitions & Tiered ROI Eviction.

Implements:
1. `entity_intervals`: bi-temporal presence intervals per `(stream_id, entity_label)` retaining exact
   `occurrence_count` and `occurrence_ts` across coalesced episodes (preventing multiplicity loss).
2. `state_transitions`: hysteretic state machine (`tau_on > tau_off`, minimum dwell `m`) logging discrete
   `appeared`, `disappeared`, and `moved` transitions rather than noisy raw boundary counts.
3. `episode_segments`: contiguous activity/scene interval coalescing (temporal gap + semantic/entity overlap)
   so grounded span emission (`GQ@0.5`) outputs continuous episode spans instead of 10s micro-fragments.
4. Tiered visual eviction: SQLite + FTS5 + FAISS SQ8 are NEVER evicted; redundant full-frame keyframes are
   down-tiered into padded bounding-box ROI JPEG thumbnails (`bbox_xyxy + pad_px`), cutting storage MB/h
   by ~3-5x while preserving crisp target-object pixels for downstream `EpiVerify`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


_TOK_RE = re.compile(r"[a-zA-Z0-9]+")


def init_deltaledger_schema(conn: Any) -> None:
    """Adds bi-temporal DeltaLedger tables to an existing EpisodicMemoryStore SQLite DB."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS entity_intervals (
            interval_id INTEGER PRIMARY KEY AUTOINCREMENT,
            stream_id TEXT NOT NULL,
            entity_label TEXT NOT NULL,
            t_start REAL NOT NULL,
            t_end REAL NOT NULL,
            first_seen_ts REAL NOT NULL,
            last_seen_ts REAL NOT NULL,
            occurrence_count INTEGER NOT NULL,
            occurrence_ts_json TEXT NOT NULL,
            zones_json TEXT NOT NULL,
            event_ids_json TEXT NOT NULL,
            representative_event_id INTEGER NOT NULL,
            mean_conf REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_ent_int_stream ON entity_intervals(stream_id, entity_label, t_start, t_end);

        CREATE TABLE IF NOT EXISTS state_transitions (
            trans_id INTEGER PRIMARY KEY AUTOINCREMENT,
            stream_id TEXT NOT NULL,
            entity_label TEXT NOT NULL,
            transition_type TEXT NOT NULL,
            prev_state TEXT NOT NULL,
            next_state TEXT NOT NULL,
            t_transition REAL NOT NULL,
            dwell_count INTEGER NOT NULL,
            conf REAL NOT NULL,
            evidence_event_id INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_trans_stream ON state_transitions(stream_id, t_transition);

        CREATE TABLE IF NOT EXISTS episode_segments (
            ep_id INTEGER PRIMARY KEY AUTOINCREMENT,
            stream_id TEXT NOT NULL,
            t_start REAL NOT NULL,
            t_end REAL NOT NULL,
            event_ids_json TEXT NOT NULL,
            entities_text TEXT NOT NULL,
            anchor_event_id INTEGER NOT NULL,
            summary_text TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_ep_seg_stream ON episode_segments(stream_id, t_start, t_end);

        CREATE TABLE IF NOT EXISTS event_episode_map (
            event_id INTEGER PRIMARY KEY,
            ep_id INTEGER NOT NULL,
            visual_tier TEXT NOT NULL DEFAULT 'full',
            roi_thumb_path TEXT NOT NULL DEFAULT ''
        );
        """
    )
    conn.commit()


def _extract_roi_crop_thumbnail(
    src_path: Path,
    dst_path: Path,
    detected_objects: list[dict[str, Any]],
    pad_px: int = 20,
    jpeg_quality: int = 72,
    fallback_max_side: int = 256,
    max_roi_side: int = 320,
    context_pad_frac: float = 0.0,
) -> Path | None:
    """Creates a compact padded ROI thumbnail preserving salient detected objects for EpiVerify."""
    if not src_path.is_file():
        return None
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        valid_boxes = [
            o for o in detected_objects
            if isinstance(o.get("bbox_xyxy"), list) and len(o["bbox_xyxy"]) == 4
        ]
        if valid_boxes:
            # Union of top-2 highest-confidence salient object bboxes (plus optional context pad fraction)
            valid_boxes.sort(key=lambda o: (-float(o.get("conf", 0.0)), -float(o.get("area_frac", 0.0))))
            chosen = valid_boxes[:2]
            raw_x1 = min(int(o["bbox_xyxy"][0]) for o in chosen)
            raw_y1 = min(int(o["bbox_xyxy"][1]) for o in chosen)
            raw_x2 = max(int(o["bbox_xyxy"][2]) for o in chosen)
            raw_y2 = max(int(o["bbox_xyxy"][3]) for o in chosen)
            px_w = max(pad_px, int(round(w * context_pad_frac)))
            px_h = max(pad_px, int(round(h * context_pad_frac)))
            x1 = max(0, raw_x1 - px_w)
            y1 = max(0, raw_y1 - px_h)
            x2 = min(w, raw_x2 + px_w)
            y2 = min(h, raw_y2 + px_h)
            if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                crop = rgb.crop((x1, y1, x2, y2))
            else:
                crop = rgb
            cw, ch = crop.size
            scale = min(1.0, float(max_roi_side) / float(max(cw, ch, 1)))
            if scale < 0.999:
                crop = crop.resize((max(24, int(round(cw * scale))), max(24, int(round(ch * scale)))), Image.LANCZOS)
        else:
            scale = min(1.0, float(fallback_max_side) / float(max(w, h, 1)))
            crop = rgb.resize((max(24, int(round(w * scale))), max(24, int(round(h * scale)))), Image.LANCZOS) if scale < 0.999 else rgb
        crop.save(dst_path, format="JPEG", quality=jpeg_quality, optimize=True)
    return dst_path


def build_deltaledger_tables_and_evict(
    store: Any,
    dl_cfg: dict[str, Any],
    roi_thumb_dir: Path,
    delete_unreferenced_files: bool = True,
) -> dict[str, Any]:
    """Populates bi-temporal entity_intervals, hysteretic state_transitions, episode_segments,
    and executes tiered full-frame -> padded ROI thumbnail eviction.
    """
    init_deltaledger_schema(store.conn)

    tau_on = float(dl_cfg.get("tau_on", 0.50))
    tau_off = float(dl_cfg.get("tau_off", 0.28))
    dwell_min = max(1, int(dl_cfg.get("dwell_min", 1)))
    hysteresis_enabled = bool(dl_cfg.get("hysteresis_enabled", True))
    ep_merge_gap_s = float(dl_cfg.get("ep_merge_gap_s", 28.0))
    ep_sim_thresh = float(dl_cfg.get("ep_sim_thresh", 0.58))
    max_ep_span_s = float(dl_cfg.get("max_ep_span_s", 110.0))
    eviction_mode = str(dl_cfg.get("eviction_mode", "anchor_plus_roi"))  # anchor_plus_roi | all_roi | none
    roi_pad_px = int(dl_cfg.get("roi_pad_px", 20))
    roi_jpeg_q = int(dl_cfg.get("roi_jpeg_quality", 72))
    roi_max_side = int(dl_cfg.get("roi_max_side", 320))
    roi_ctx_pad_frac = float(dl_cfg.get("roi_context_pad_frac", 0.0))

    # Build event_id -> dense vector map for semantic episode coalescing
    vec_map: dict[int, np.ndarray] = {}
    if store._raw_vectors and len(store.event_ids) > 0:
        all_vecs = np.concatenate(store._raw_vectors, axis=0)
        for eid, v in zip(store.event_ids.tolist(), all_vecs):
            vec_map[int(eid)] = v

    cur = store.conn.execute(
        """
        SELECT event_id, stream_id, suite, t_start, t_end, timestamp,
               objects_json, objects_text, description, confidence_score, keyframe_path, motion_score
        FROM events
        ORDER BY stream_id ASC, timestamp ASC, event_id ASC;
        """
    )
    by_stream: dict[str, list[dict[str, Any]]] = {}
    for row in cur.fetchall():
        d = dict(row)
        d["detected_objects"] = json.loads(d["objects_json"])
        by_stream.setdefault(str(d["stream_id"]), []).append(d)

    total_intervals = 0
    total_transitions = 0
    total_episodes = 0
    evicted_to_roi = 0
    kept_full = 0

    store.conn.execute("DELETE FROM entity_intervals;")
    store.conn.execute("DELETE FROM state_transitions;")
    store.conn.execute("DELETE FROM episode_segments;")
    store.conn.execute("DELETE FROM event_episode_map;")

    for stream_id, evs in by_stream.items():
        if not evs:
            continue

        # ------------------------------------------------------------------
        # 1. Hysteretic state transitions + bi-temporal entity_intervals
        # ------------------------------------------------------------------
        all_labels: set[str] = set()
        ev_label_best: list[dict[str, dict[str, Any]]] = []
        for ev in evs:
            best_for_ev: dict[str, dict[str, Any]] = {}
            for obj in ev["detected_objects"]:
                lbl = str(obj.get("label", "")).strip().lower()
                if not lbl:
                    continue
                conf = float(obj.get("conf", 0.0))
                if lbl not in best_for_ev or conf > float(best_for_ev[lbl]["conf"]):
                    best_for_ev[lbl] = obj
                all_labels.add(lbl)
            ev_label_best.append(best_for_ev)

        ent_rows_to_insert: list[tuple[Any, ...]] = []
        trans_rows_to_insert: list[tuple[Any, ...]] = []

        for lbl in sorted(all_labels):
            present = False
            on_streak = 0
            off_streak = 0
            cur_zone = ""
            pending_start_ev: dict[str, Any] | None = None
            active_int: dict[str, Any] | None = None

            def _flush_interval() -> None:
                nonlocal active_int, total_intervals
                if active_int is None:
                    return
                ent_rows_to_insert.append(
                    (
                        stream_id,
                        lbl,
                        round(float(active_int["t_start"]), 2),
                        round(float(active_int["t_end"]), 2),
                        round(float(active_int["first_seen_ts"]), 2),
                        round(float(active_int["last_seen_ts"]), 2),
                        int(len(active_int["occ_ts"])),
                        json.dumps([round(x, 2) for x in active_int["occ_ts"]], separators=(",", ":")),
                        json.dumps(list(dict.fromkeys(active_int["zones"])), separators=(",", ":")),
                        json.dumps(active_int["event_ids"], separators=(",", ":")),
                        int(active_int["rep_eid"]),
                        round(float(np.mean(active_int["confs"])), 4),
                    )
                )
                total_intervals += 1
                active_int = None

            for ev, best_map in zip(evs, ev_label_best):
                det = best_map.get(lbl)
                conf = float(det["conf"]) if det is not None else 0.0
                zone = str(det.get("zone", "mid-center")) if det is not None else ""

                if not hysteresis_enabled:
                    # Raw boundary tracking (no hysteresis / dwell — used for IC-1 ablation)
                    is_det = det is not None and conf >= tau_off
                    if is_det and not present:
                        present = True
                        cur_zone = zone
                        trans_rows_to_insert.append(
                            (stream_id, lbl, "appeared", "absent", zone, float(ev["timestamp"]), 1, conf, int(ev["event_id"]))
                        )
                        total_transitions += 1
                        active_int = {
                            "t_start": float(ev["t_start"]),
                            "t_end": float(ev["t_end"]),
                            "first_seen_ts": float(ev["timestamp"]),
                            "last_seen_ts": float(ev["timestamp"]),
                            "occ_ts": [float(ev["timestamp"])],
                            "zones": [zone],
                            "event_ids": [int(ev["event_id"])],
                            "rep_eid": int(ev["event_id"]),
                            "rep_conf": conf,
                            "confs": [conf],
                        }
                    elif is_det and present:
                        assert active_int is not None
                        if (float(ev["t_start"]) - float(active_int["t_end"])) > ep_merge_gap_s:
                            _flush_interval()
                            active_int = {
                                "t_start": float(ev["t_start"]),
                                "t_end": float(ev["t_end"]),
                                "first_seen_ts": float(ev["timestamp"]),
                                "last_seen_ts": float(ev["timestamp"]),
                                "occ_ts": [float(ev["timestamp"])],
                                "zones": [zone],
                                "event_ids": [int(ev["event_id"])],
                                "rep_eid": int(ev["event_id"]),
                                "rep_conf": conf,
                                "confs": [conf],
                            }
                        else:
                            active_int["t_end"] = max(float(active_int["t_end"]), float(ev["t_end"]))
                            active_int["last_seen_ts"] = float(ev["timestamp"])
                            active_int["occ_ts"].append(float(ev["timestamp"]))
                            active_int["zones"].append(zone)
                            active_int["event_ids"].append(int(ev["event_id"]))
                            active_int["confs"].append(conf)
                            if conf > float(active_int["rep_conf"]):
                                active_int["rep_conf"] = conf
                                active_int["rep_eid"] = int(ev["event_id"])
                    elif (not is_det) and present:
                        present = False
                        trans_rows_to_insert.append(
                            (stream_id, lbl, "disappeared", cur_zone, "absent", float(ev["timestamp"]), 1, 0.0, int(ev["event_id"]))
                        )
                        total_transitions += 1
                        _flush_interval()
                    continue

                # Hysteretic state machine: tau_on > tau_off + dwell_min + gap split
                if not present:
                    if conf >= tau_on:
                        on_streak += 1
                        if pending_start_ev is None:
                            pending_start_ev = ev
                        if on_streak >= dwell_min:
                            present = True
                            off_streak = 0
                            cur_zone = zone
                            start_ev = pending_start_ev
                            trans_rows_to_insert.append(
                                (
                                    stream_id,
                                    lbl,
                                    "appeared",
                                    "absent",
                                    zone,
                                    float(start_ev["timestamp"]),
                                    on_streak,
                                    conf,
                                    int(ev["event_id"]),
                                )
                            )
                            total_transitions += 1
                            active_int = {
                                "t_start": float(start_ev["t_start"]),
                                "t_end": float(ev["t_end"]),
                                "first_seen_ts": float(start_ev["timestamp"]),
                                "last_seen_ts": float(ev["timestamp"]),
                                "occ_ts": [float(ev["timestamp"])],
                                "zones": [zone],
                                "event_ids": [int(ev["event_id"])],
                                "rep_eid": int(ev["event_id"]),
                                "rep_conf": conf,
                                "confs": [conf],
                            }
                            pending_start_ev = None
                    else:
                        on_streak = 0
                        pending_start_ev = None
                else:
                    assert active_int is not None
                    time_gap = float(ev["t_start"]) - float(active_int["t_end"])
                    if time_gap > ep_merge_gap_s:
                        # Clean temporal boundary split
                        trans_rows_to_insert.append(
                            (
                                stream_id,
                                lbl,
                                "disappeared",
                                cur_zone,
                                "absent",
                                float(active_int["t_end"]),
                                dwell_min,
                                0.0,
                                int(active_int["event_ids"][-1]),
                            )
                        )
                        total_transitions += 1
                        _flush_interval()
                        present = False
                        off_streak = 0
                        on_streak = 0
                        if conf >= tau_on:
                            on_streak = 1
                            if on_streak >= dwell_min:
                                present = True
                                cur_zone = zone
                                trans_rows_to_insert.append(
                                    (stream_id, lbl, "appeared", "absent", zone, float(ev["timestamp"]), 1, conf, int(ev["event_id"]))
                                )
                                total_transitions += 1
                                active_int = {
                                    "t_start": float(ev["t_start"]),
                                    "t_end": float(ev["t_end"]),
                                    "first_seen_ts": float(ev["timestamp"]),
                                    "last_seen_ts": float(ev["timestamp"]),
                                    "occ_ts": [float(ev["timestamp"])],
                                    "zones": [zone],
                                    "event_ids": [int(ev["event_id"])],
                                    "rep_eid": int(ev["event_id"]),
                                    "rep_conf": conf,
                                    "confs": [conf],
                                }
                            else:
                                pending_start_ev = ev
                    elif conf >= tau_off:
                        off_streak = 0
                        active_int["t_end"] = max(float(active_int["t_end"]), float(ev["t_end"]))
                        active_int["last_seen_ts"] = float(ev["timestamp"])
                        active_int["occ_ts"].append(float(ev["timestamp"]))
                        active_int["zones"].append(zone)
                        active_int["event_ids"].append(int(ev["event_id"]))
                        active_int["confs"].append(conf)
                        if conf > float(active_int["rep_conf"]):
                            active_int["rep_conf"] = conf
                            active_int["rep_eid"] = int(ev["event_id"])
                        if conf >= tau_on and zone and cur_zone and zone != cur_zone:
                            trans_rows_to_insert.append(
                                (stream_id, lbl, "moved", cur_zone, zone, float(ev["timestamp"]), 1, conf, int(ev["event_id"]))
                            )
                            total_transitions += 1
                            cur_zone = zone
                    else:
                        off_streak += 1
                        if off_streak >= dwell_min:
                            trans_rows_to_insert.append(
                                (
                                    stream_id,
                                    lbl,
                                    "disappeared",
                                    cur_zone,
                                    "absent",
                                    float(ev["timestamp"]),
                                    off_streak,
                                    conf,
                                    int(ev["event_id"]),
                                )
                            )
                            total_transitions += 1
                            _flush_interval()
                            present = False
                            off_streak = 0
                            on_streak = 0

            _flush_interval()

        if ent_rows_to_insert:
            store.conn.executemany(
                """
                INSERT INTO entity_intervals(
                    stream_id, entity_label, t_start, t_end, first_seen_ts, last_seen_ts,
                    occurrence_count, occurrence_ts_json, zones_json, event_ids_json,
                    representative_event_id, mean_conf
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                ent_rows_to_insert,
            )
        if trans_rows_to_insert:
            store.conn.executemany(
                """
                INSERT INTO state_transitions(
                    stream_id, entity_label, transition_type, prev_state, next_state,
                    t_transition, dwell_count, conf, evidence_event_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                trans_rows_to_insert,
            )

        # ------------------------------------------------------------------
        # 2. Contiguous episode_segments coalescing (fixes GQ@0.5 micro-spans!)
        # ------------------------------------------------------------------
        episodes: list[list[dict[str, Any]]] = []
        for ev in evs:
            if not episodes:
                episodes.append([ev])
                continue
            cur_ep = episodes[-1]
            prev_ev = cur_ep[-1]
            gap = float(ev["t_start"]) - float(prev_ev["t_end"])
            cand_span = max(float(ev["t_end"]), float(prev_ev["t_end"])) - float(cur_ep[0]["t_start"])
            if gap > ep_merge_gap_s or cand_span > max_ep_span_s:
                episodes.append([ev])
                continue

            # Check entity Jaccard OR dense semantic cosine similarity OR same short scene clip (<35s)
            lbls_prev = {str(o.get("label", "")).lower() for o in prev_ev["detected_objects"]}
            lbls_cur = {str(o.get("label", "")).lower() for o in ev["detected_objects"]}
            jacc = (len(lbls_prev & lbls_cur) / len(lbls_prev | lbls_cur)) if (lbls_prev or lbls_cur) else 0.0

            v_prev = vec_map.get(int(prev_ev["event_id"]))
            v_cur = vec_map.get(int(ev["event_id"]))
            cos_sim = float(np.dot(v_prev, v_cur)) if (v_prev is not None and v_cur is not None) else 0.0

            same_clip_short = (gap <= 6.0 and cand_span <= 36.0)
            if same_clip_short or jacc >= 0.25 or cos_sim >= ep_sim_thresh:
                cur_ep.append(ev)
            else:
                episodes.append([ev])

        # Persist episode_segments + apply tiered keyframe -> ROI thumbnail eviction
        for ep_evs in episodes:
            t0 = min(float(e["t_start"]) for e in ep_evs)
            t1 = max(float(e["t_end"]) for e in ep_evs)
            eids = [int(e["event_id"]) for e in ep_evs]
            anchor = max(ep_evs, key=lambda e: (len(e["detected_objects"]), float(e["confidence_score"])))
            anchor_eid = int(anchor["event_id"])
            ent_set = sorted({str(o.get("label", "")).lower() for e in ep_evs for o in e["detected_objects"] if o.get("label")})
            ent_txt = ", ".join(ent_set) if ent_set else "scene"
            sum_txt = str(anchor["description"])

            cur_ep_ins = store.conn.execute(
                """
                INSERT INTO episode_segments(
                    stream_id, t_start, t_end, event_ids_json, entities_text, anchor_event_id, summary_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (stream_id, round(t0, 2), round(t1, 2), json.dumps(eids, separators=(",", ":")), ent_txt, anchor_eid, sum_txt),
            )
            ep_id = int(cur_ep_ins.lastrowid)
            total_episodes += 1

            for e in ep_evs:
                eid = int(e["event_id"])
                kf_p = Path(str(e["keyframe_path"]))
                keep_as_full = (eviction_mode == "none") or (eviction_mode == "anchor_plus_roi" and eid == anchor_eid)
                if keep_as_full:
                    kept_full += 1
                    store.conn.execute(
                        "INSERT OR REPLACE INTO event_episode_map(event_id, ep_id, visual_tier, roi_thumb_path) VALUES (?, ?, 'full', ?);",
                        (eid, ep_id, str(kf_p)),
                    )
                else:
                    roi_dst = roi_thumb_dir / f"roi_ev{eid:06d}.jpg"
                    created = _extract_roi_crop_thumbnail(
                        src_path=kf_p,
                        dst_path=roi_dst,
                        detected_objects=e["detected_objects"],
                        pad_px=roi_pad_px,
                        jpeg_quality=roi_jpeg_q,
                        max_roi_side=roi_max_side,
                        context_pad_frac=roi_ctx_pad_frac,
                    )
                    if created is not None and created.is_file():
                        evicted_to_roi += 1
                        # Remove bloated redundant full keyframe ONLY if no other event row still references it
                        store.conn.execute(
                            "UPDATE events SET keyframe_path = ? WHERE event_id = ?;",
                            (str(created), eid),
                        )
                        store.conn.execute(
                            "INSERT OR REPLACE INTO event_episode_map(event_id, ep_id, visual_tier, roi_thumb_path) VALUES (?, ?, 'roi_thumb', ?);",
                            (eid, ep_id, str(created)),
                        )
                    else:
                        kept_full += 1
                        store.conn.execute(
                            "INSERT OR REPLACE INTO event_episode_map(event_id, ep_id, visual_tier, roi_thumb_path) VALUES (?, ?, 'full', ?);",
                            (eid, ep_id, str(kf_p)),
                        )

    store.conn.commit()

    # Garbage-collect any full keyframe files on disk no longer referenced by any SQL event row
    active_paths = {
        str(r["keyframe_path"])
        for r in store.conn.execute("SELECT DISTINCT keyframe_path FROM events;").fetchall()
    }
    if eviction_mode != "none" and delete_unreferenced_files:
        for stream_evs in by_stream.values():
            for e in stream_evs:
                orig_p = str(e["keyframe_path"])
                if orig_p and orig_p not in active_paths and os.path.isfile(orig_p):
                    try:
                        os.remove(orig_p)
                    except OSError:
                        pass

    return {
        "entity_intervals": total_intervals,
        "state_transitions": total_transitions,
        "episode_segments": total_episodes,
        "visual_kept_full": kept_full,
        "visual_evicted_to_roi": evicted_to_roi,
        "eviction_mode": eviction_mode,
        "hysteresis_enabled": hysteresis_enabled,
    }


def resolve_deltaledger_span(
    store: Any,
    stream_id: str,
    question: str,
    cited_ids: list[int],
    retrieved_events: list[dict[str, Any]],
    causal_t_q: float,
    window_start_s: float | None,
    abstained: bool,
    entity_guided: bool = True,
) -> tuple[float, float] | None:
    """Resolves the coalesced bi-temporal interval `[t_start, t_end]` for GQ@0.5 emission."""
    if abstained or not retrieved_events:
        return None
    by_id = {int(ev["event_id"]): ev for ev in retrieved_events}
    matched = [by_id[cid] for cid in cited_ids if cid in by_id]
    anchor_evs = matched if matched else [retrieved_events[0]]
    anchor_eids = [int(e["event_id"]) for e in anchor_evs]

    # Look up owning coalesced episode_segments (strictly causal clamp <= causal_t_q)
    placeholders = ",".join("?" for _ in anchor_eids)
    ep_rows = store.execute_fetchall(
        f"""
        SELECT ep.ep_id, ep.t_start, ep.t_end, ep.entities_text
        FROM event_episode_map m
        JOIN episode_segments ep ON m.ep_id = ep.ep_id
        WHERE m.event_id IN ({placeholders});
        """,
        tuple(anchor_eids),
    )

    if ep_rows:
        t0 = min(float(r["t_start"]) for r in ep_rows)
        t1 = max(float(r["t_end"]) for r in ep_rows)
    else:
        t0 = min(float(e["t_start"]) for e in anchor_evs)
        t1 = max(float(e["t_end"]) for e in anchor_evs)

    # Optionally refine with a query-mentioned entity's bi-temporal interval overlapping the anchor episode
    if entity_guided:
        q_toks = {t.lower() for t in _TOK_RE.findall(question) if len(t) >= 3}
        if q_toks:
            ent_rows = store.execute_fetchall(
                """
                SELECT entity_label, t_start, t_end, occurrence_count
                FROM entity_intervals
                WHERE stream_id = ? AND t_start <= ? AND t_end >= ?;
                """,
                (stream_id, t1 + 4.0, max(0.0, t0 - 4.0)),
            )
            matching_ents = [r for r in ent_rows if str(r["entity_label"]).lower() in q_toks]
            if matching_ents:
                et0 = min(float(r["t_start"]) for r in matching_ents)
                et1 = max(float(r["t_end"]) for r in matching_ents)
                # Blend toward entity interval when it stays focused (avoiding multi-minute over-expansion)
                if (et1 - et0) <= max(90.0, (t1 - t0) * 1.8):
                    t0 = min(t0, et0)
                    t1 = max(t1, et1)

    t1 = min(t1, float(causal_t_q))
    if window_start_s is not None:
        t0 = max(t0, float(window_start_s))
    if t1 < t0:
        t0 = min(float(e["t_start"]) for e in anchor_evs)
        t1 = min(float(causal_t_q), max(float(e["t_end"]) for e in anchor_evs))
    return (round(t0, 2), round(t1, 2))


def format_deltaledger_context(
    store: Any,
    stream_id: str,
    question: str,
    retrieved_events: list[dict[str, Any]],
    causal_t_q: float,
    window_start_s: float | None = None,
    max_entities: int = 5,
    max_transitions: int = 4,
) -> str:
    """Formats a compact, strictly causal bi-temporal ledger summary for prompt injection."""
    w0 = float(window_start_s) if window_start_s is not None else 0.0
    ent_rows = store.execute_fetchall(
        """
        SELECT entity_label, t_start, t_end, occurrence_count, occurrence_ts_json, zones_json
        FROM entity_intervals
        WHERE stream_id = ? AND t_start <= ? AND t_end >= ?
        ORDER BY occurrence_count DESC, t_start ASC;
        """,
        (stream_id, causal_t_q, w0),
    )
    if not ent_rows:
        return ""

    q_toks = {t.lower() for t in _TOK_RE.findall(question) if len(t) >= 3}
    ret_ents = {
        str(o.get("label", "")).lower()
        for ev in retrieved_events
        for o in ev.get("detected_objects", [])
    }

    # Aggregate causal occurrences per entity label
    agg: dict[str, dict[str, Any]] = {}
    for r in ent_rows:
        lbl = str(r["entity_label"]).lower()
        occ_ts = [ts for ts in json.loads(r["occurrence_ts_json"]) if w0 <= float(ts) <= causal_t_q]
        if not occ_ts:
            continue
        zones = json.loads(r["zones_json"])
        entry = agg.setdefault(lbl, {"episodes": 0, "occ": 0, "spans": [], "zones": []})
        entry["episodes"] += 1
        entry["occ"] += len(occ_ts)
        entry["spans"].append((max(w0, float(r["t_start"])), min(causal_t_q, float(r["t_end"]))))
        entry["zones"].extend(zones)

    if not agg:
        return ""

    # Prioritize entities named in question, then entities present in retrieved events, then highest count
    ranked = sorted(
        agg.items(),
        key=lambda kv: (
            -(2 if kv[0] in q_toks else (1 if kv[0] in ret_ents else 0)),
            -kv[1]["episodes"],
            -kv[1]["occ"],
            kv[0],
        ),
    )[:max_entities]

    lines = ["Bi-Temporal Entity Ledger (strictly causal within queried timeframe):"]
    for lbl, info in ranked:
        sp_txt = ", ".join(f"{a:.0f}s-{b:.0f}s" for a, b in info["spans"][:3])
        z_txt = "/".join(list(dict.fromkeys(info["zones"]))[:2])
        lines.append(
            f"- {lbl}: {info['episodes']} episode(s) ({info['occ']} detections) at [{sp_txt}] zones={z_txt}"
        )

    trans_rows = store.execute_fetchall(
        """
        SELECT entity_label, transition_type, prev_state, next_state, t_transition
        FROM state_transitions
        WHERE stream_id = ? AND t_transition >= ? AND t_transition <= ?
        ORDER BY t_transition ASC
        LIMIT 24;
        """,
        (stream_id, w0, causal_t_q),
    )
    if trans_rows:
        kept_lbls = {lbl for lbl, _ in ranked}
        filt_tr = [t for t in trans_rows if str(t["entity_label"]).lower() in kept_lbls][:max_transitions]
        if filt_tr:
            tr_strs = [
                f"{t['entity_label']} {t['transition_type']}({t['prev_state']}->{t['next_state']})@{float(t['t_transition']):.0f}s"
                for t in filt_tr
            ]
            lines.append("State Transitions: " + "; ".join(tr_strs))

    return "\n".join(lines)
