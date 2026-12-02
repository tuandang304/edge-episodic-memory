"""Monotonic device clock & offline RTC drift monitor (Blocker Safeguard B7)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field


@dataclass
class MonotonicSyncedClock:
    """Anchors relative timestamps to time.monotonic() while logging wall-clock RTC skew.

    On 100% offline edge devices without NTP, wall-clock adjustments or battery-less
    RTC resets can jump `time.time()` backward or forward mid-stream, silently
    corrupting bi-temporal interval tables. All ledger intervals use monotonic stream
    time; wall-clock jumps relative to monotonic elapsed time are explicitly logged.
    """

    anchor_wall_s: float = field(default_factory=time.time)
    anchor_mono_s: float = field(default_factory=time.monotonic)
    drift_samples_ms: list[float] = field(default_factory=list)

    def now_monotonic_wall(self) -> float:
        elapsed_mono = time.monotonic() - self.anchor_mono_s
        expected_wall = self.anchor_wall_s + elapsed_mono
        actual_wall = time.time()
        drift_ms = (actual_wall - expected_wall) * 1000.0
        self.drift_samples_ms.append(drift_ms)
        return expected_wall

    def summary(self) -> dict[str, float]:
        if not self.drift_samples_ms:
            self.now_monotonic_wall()
        vals = sorted(abs(x) for x in self.drift_samples_ms)
        n = len(vals)
        p95 = vals[min(int(0.95 * n), n - 1)]
        return {
            "samples": float(n),
            "max_abs_drift_ms": round(max(vals), 4),
            "p95_abs_drift_ms": round(p95, 4),
        }


_QUERY_HEADER_RE = re.compile(r"\[Query at [^\]]+\]\s*", re.IGNORECASE)
_BETWEEN_RE = re.compile(
    r"between\s+(\d+(?:\.\d+)?)\s*s\s+and\s+(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)
_AFTER_SEC_RE = re.compile(r"after\s+(\d+(?:\.\d+)?)\s*s(?:ec|econds)?", re.IGNORECASE)
_BEFORE_SEC_RE = re.compile(r"(?:before|up to|at)\s+(\d+(?:\.\d+)?)\s*s(?:ec|econds)?", re.IGNORECASE)
_DAY_RE = re.compile(r"\b(?:on|during|in)\s+day\s*([1-7])\b", re.IGNORECASE)


def parse_temporal_window(question: str, causal_t_q: float) -> tuple[float | None, float]:
    """Deterministic zero-LLM relative/explicit time-window parser.

    Strips any leading `[Query at DAYk]` metadata tag before parsing so multi-day
    queries search the full causal prefix `[0, causal_t_q]` unless the human question
    explicitly names a time window or day. Always caps upper bound at `causal_t_q`.
    """
    clean_q = _QUERY_HEADER_RE.sub("", question)

    m_bet = _BETWEEN_RE.search(clean_q)
    if m_bet:
        t_a = float(m_bet.group(1))
        t_b = min(float(m_bet.group(2)), causal_t_q)
        return (t_a, max(t_a, t_b))

    t_low: float | None = None
    t_high: float = causal_t_q

    m_aft = _AFTER_SEC_RE.search(clean_q)
    if m_aft:
        t_low = float(m_aft.group(1))

    m_bef = _BEFORE_SEC_RE.search(clean_q)
    if m_bef:
        t_high = min(float(m_bef.group(1)), causal_t_q)

    m_day = _DAY_RE.search(clean_q)
    if m_day and t_low is None:
        day_idx = int(m_day.group(1)) - 1
        d_start = day_idx * 86400.0
        d_end = (day_idx + 1) * 86400.0
        if d_start <= causal_t_q:
            t_low = d_start
            t_high = min(d_end, causal_t_q)

    return (t_low, t_high)
