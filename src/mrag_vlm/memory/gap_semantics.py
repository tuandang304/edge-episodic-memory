"""Cluster 2: Explicit Observation-Gap Semantics (`observed_coverage` & `observation_gaps` tables).

Separates two fundamentally distinct epistemic states on intermittent edge cameras:
1. "observed absent": camera recorded continuous coverage across the queried timeframe and
   did not detect the queried entity/action.
2. "not observed in window (unobserved gap)": camera was offline, paused, or had not started
   recording during all or part of the queried timeframe.

Populated purely from ingested stream segment coverage spans (strictly causal at query time).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def init_gap_semantics_schema(conn: Any) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS observed_coverage (
            cov_id INTEGER PRIMARY KEY AUTOINCREMENT,
            stream_id TEXT NOT NULL,
            cov_start REAL NOT NULL,
            cov_end REAL NOT NULL,
            n_events INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_obs_cov_stream ON observed_coverage(stream_id, cov_start, cov_end);

        CREATE TABLE IF NOT EXISTS observation_gaps (
            gap_id INTEGER PRIMARY KEY AUTOINCREMENT,
            stream_id TEXT NOT NULL,
            gap_start REAL NOT NULL,
            gap_end REAL NOT NULL,
            duration_s REAL NOT NULL,
            reason TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_obs_gaps_stream ON observation_gaps(stream_id, gap_start, gap_end);
        """
    )
    conn.commit()


def _merge_intervals(spans: list[tuple[float, float, int]], tol_s: float = 2.0) -> list[tuple[float, float, int]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: (x[0], x[1]))
    merged: list[tuple[float, float, int]] = [ordered[0]]
    for s0, s1, cnt in ordered[1:]:
        p0, p1, pcnt = merged[-1]
        if s0 <= p1 + tol_s:
            merged[-1] = (p0, max(p1, s1), pcnt + cnt)
        else:
            merged.append((s0, s1, cnt))
    return merged


def populate_observation_gaps(
    store: Any,
    segment_spans: list[tuple[str, float, float, int]],
    min_gap_record_s: float = 4.0,
) -> dict[str, Any]:
    """Populates `observed_coverage` and complementary `observation_gaps` from ingested segment spans.

    `segment_spans` is a list of `(stream_id, seg_start_s, seg_end_s, n_events)`.
    """
    init_gap_semantics_schema(store.conn)
    store.conn.execute("DELETE FROM observed_coverage;")
    store.conn.execute("DELETE FROM observation_gaps;")

    by_stream: dict[str, list[tuple[float, float, int]]] = {}
    for sid, s0, s1, cnt in segment_spans:
        by_stream.setdefault(str(sid), []).append((float(s0), max(float(s0) + 1.0, float(s1)), int(cnt)))

    cov_rows: list[tuple[Any, ...]] = []
    gap_rows: list[tuple[Any, ...]] = []

    for sid, raw_spans in sorted(by_stream.items()):
        merged = _merge_intervals(raw_spans, tol_s=2.0)
        for c0, c1, cnt in merged:
            cov_rows.append((sid, round(c0, 2), round(c1, 2), cnt))

        # Pre-recording gap [0, first_cov_start]
        if merged and merged[0][0] >= min_gap_record_s:
            g0, g1 = 0.0, merged[0][0]
            gap_rows.append((sid, round(g0, 2), round(g1, 2), round(g1 - g0, 2), "pre_recording"))

        # Inter-recording gaps between consecutive observed spans
        for i in range(len(merged) - 1):
            g0 = merged[i][1]
            g1 = merged[i + 1][0]
            if (g1 - g0) >= min_gap_record_s:
                gap_rows.append((sid, round(g0, 2), round(g1, 2), round(g1 - g0, 2), "camera_unobserved_interval"))

    if cov_rows:
        store.conn.executemany(
            "INSERT INTO observed_coverage(stream_id, cov_start, cov_end, n_events) VALUES (?, ?, ?, ?);",
            cov_rows,
        )
    if gap_rows:
        store.conn.executemany(
            "INSERT INTO observation_gaps(stream_id, gap_start, gap_end, duration_s, reason) VALUES (?, ?, ?, ?, ?);",
            gap_rows,
        )
    store.conn.commit()
    return {
        "streams_indexed": len(by_stream),
        "observed_coverage_intervals": len(cov_rows),
        "observation_gaps_recorded": len(gap_rows),
    }


@dataclass
class CoverageAssessment:
    window_bounded: bool
    window_start_s: float
    window_end_s: float
    observed_s: float
    gap_s: float
    coverage_ratio: float
    zero_coverage: bool
    partial_gap: bool
    overlapping_gaps: list[tuple[float, float, str]]
    prompt_note: str


def assess_window_coverage(
    store: Any,
    stream_id: str,
    window_start_s: float | None,
    causal_t_q: float,
    n_retrieved_events: int,
    zero_cov_min_s: float = 1.0,
    partial_gap_cov_thresh: float = 0.72,
    partial_gap_min_s: float = 12.0,
) -> CoverageAssessment:
    """Computes strictly causal camera coverage & observation-gap status over `[w0, causal_t_q]`."""
    bounded = window_start_s is not None
    w0 = float(window_start_s) if window_start_s is not None else 0.0
    tq = float(causal_t_q)
    win_dur = max(1.0, tq - w0)

    cov_rows = store.execute_fetchall(
        """
        SELECT cov_start, cov_end, n_events
        FROM observed_coverage
        WHERE stream_id = ? AND cov_start <= ? AND cov_end >= ?
        ORDER BY cov_start ASC;
        """,
        (stream_id, tq, w0),
    )

    observed_s = 0.0
    clipped_covs: list[tuple[float, float]] = []
    for r in cov_rows:
        a = max(w0, float(r["cov_start"]))
        b = min(tq, float(r["cov_end"]))
        if b > a:
            observed_s += (b - a)
            clipped_covs.append((a, b))

    # Derive exact unobserved gaps inside [w0, tq] strictly causally
    gaps: list[tuple[float, float, str]] = []
    cursor = w0
    for a, b in clipped_covs:
        if (a - cursor) >= 4.0:
            reason = "pre_recording" if cursor <= 0.1 else "camera_unobserved_interval"
            gaps.append((round(cursor, 1), round(a, 1), reason))
        cursor = max(cursor, b)
    if (tq - cursor) >= 4.0:
        reason = "no_recording_in_window" if not clipped_covs else "post_last_observation_gap"
        gaps.append((round(cursor, 1), round(tq, 1), reason))

    gap_s = max(0.0, win_dur - observed_s)
    cov_ratio = min(1.0, observed_s / win_dur) if bounded else (1.0 if observed_s >= zero_cov_min_s else 0.0)

    # Zero-coverage occurs when the camera recorded literally nothing in [w0, tq] OR zero events exist in a bounded window
    zero_cov = (observed_s < zero_cov_min_s) or (n_retrieved_events == 0)
    partial_gap = (not zero_cov) and bounded and (cov_ratio < partial_gap_cov_thresh) and (gap_s >= partial_gap_min_s)

    if zero_cov:
        prompt_note = (
            f"Observation-Gap Status: UNOBSERVED WINDOW (0.0s recorded in [{w0:.0f}s, {tq:.0f}s]). "
            f"The queried timeframe was not observed by the camera; do NOT guess."
        )
    elif partial_gap:
        gap_txt = ", ".join(f"[{g0:.0f}s-{g1:.0f}s:{rsn}]" for g0, g1, rsn in gaps[:3])
        obs_txt = ", ".join(f"[{a:.0f}s-{b:.0f}s]" for a, b in clipped_covs[:3])
        prompt_note = (
            f"Observation-Gap Status: PARTIAL OBSERVATION GAP — Camera recorded only {observed_s:.0f}s/{win_dur:.0f}s "
            f"({cov_ratio*100:.0f}% coverage; observed={obs_txt}; UNOBSERVED GAPS={gap_txt}). "
            f"Separate 'observed absent' from 'not observed in window': if the queried subject/action is NOT explicitly "
            f"confirmed inside an observed interval, it may have occurred during an unobserved gap and you MUST abstain."
        )
    elif bounded:
        prompt_note = (
            f"Observation-Gap Status: Continuous camera coverage ({cov_ratio*100:.0f}% observed in [{w0:.0f}s, {tq:.0f}s]; no gap)."
        )
    else:
        obs_txt = ", ".join(f"[{a:.0f}s-{b:.0f}s]" for a, b in clipped_covs[-3:])
        prompt_note = (
            f"Observation-Gap Status: Observed camera spans up to {tq:.0f}s: {obs_txt} (any timeframe outside these spans was unobserved)."
        )

    return CoverageAssessment(
        window_bounded=bounded,
        window_start_s=round(w0, 2),
        window_end_s=round(tq, 2),
        observed_s=round(observed_s, 2),
        gap_s=round(gap_s, 2),
        coverage_ratio=round(cov_ratio, 4),
        zero_coverage=zero_cov,
        partial_gap=partial_gap,
        overlapping_gaps=gaps,
        prompt_note=prompt_note,
    )
