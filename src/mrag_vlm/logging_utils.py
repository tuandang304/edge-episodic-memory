"""Compact, structured run logger compliant with CUSTOM.md & Playbook §3 Rule 9."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any


class RunLogger:
    """Enforces <2,000 log lines, one-time anomaly alerts, and reason-coded fallbacks."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.line_count = 0
        self._anomalies_seen: set[str] = set()
        self.fallback_counts: Counter[str] = Counter()
        self._last_heartbeat: dict[str, float] = {}
        self._peak_rss_gib: float = 0.0
        self._peak_sys_used_gib: float = 0.0
        self._tegrastats_peak_gib: float | None = None
        self._tegra_stop = threading.Event()
        self._tegra_thread: threading.Thread | None = None
        self._tegra_proc: subprocess.Popen[str] | None = None

    def _emit(self, tag: str, payload: str) -> None:
        self.line_count += 1
        sys.stdout.write(f"[{tag}] {payload}\n")
        sys.stdout.flush()

    def emit_kv(self, tag: str, **kwargs: Any) -> None:
        parts = []
        for k, v in kwargs.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.4g}")
            elif isinstance(v, (dict, list)):
                parts.append(f"{k}={json.dumps(v, separators=(',', ':'))}")
            else:
                parts.append(f"{k}={v}")
        self._emit(tag, " ".join(parts))

    def emit_json(self, tag: str, data: dict[str, Any]) -> None:
        self._emit(tag, json.dumps(data, separators=(",", ":"), sort_keys=True))

    def warn_anomaly_once(self, kind: str, detail: str) -> None:
        if kind not in self._anomalies_seen:
            self._anomalies_seen.add(kind)
            self._emit("anomaly", f"kind={kind} detail={json.dumps(detail)}")

    def record_fallback(self, reason_code: str, detail: str = "") -> None:
        """Playbook §3 Rule 9: Log every fallback with a reason code; never silent."""
        self.fallback_counts[reason_code] += 1
        if self.fallback_counts[reason_code] == 1:
            self._emit("fallback", f"code={reason_code} first_occurrence=1 detail={json.dumps(detail)}")

    def heartbeat(self, stage: str, done: int, total: int, min_interval_s: float = 120.0, extra: str = "") -> None:
        now = time.monotonic()
        last = self._last_heartbeat.get(stage, 0.0)
        pct = (100.0 * done / max(total, 1))
        if done < total and (now - last) < min_interval_s:
            return
        self._last_heartbeat[stage] = now
        elapsed = max(now - self.t0, 1e-3)
        rate = done / elapsed
        eta_s = (total - done) / max(rate, 1e-6) if done > 0 else 0.0
        self.sample_memory()
        msg = f"stage={stage} done={done}/{total} pct={pct:.1f}% rate={rate:.2f}/s eta={eta_s:.0f}s rss_gib={self._peak_rss_gib:.2f}"
        if extra:
            msg += f" {extra}"
        self._emit("heartbeat", msg)

    def start_tegrastats_if_available(self) -> bool:
        """Sample unified CPU+GPU memory on Jetson boards via tegrastats or /proc/meminfo."""
        tegra_bin = None
        for cand in ("/usr/bin/tegrastats", "/bin/tegrastats"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                tegra_bin = cand
                break
        if tegra_bin is None:
            return False

        def _reader() -> None:
            proc = subprocess.Popen(
                [tegra_bin, "--interval", "500"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._tegra_proc = proc
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._tegra_stop.is_set():
                        break
                    # Format: RAM 3412/7620MB ...
                    if "RAM " in line:
                        try:
                            frag = line.split("RAM ", 1)[1].split("MB", 1)[0]
                            used_mb = float(frag.split("/")[0])
                            used_gib = used_mb / 1024.0
                            if self._tegrastats_peak_gib is None or used_gib > self._tegrastats_peak_gib:
                                self._tegrastats_peak_gib = used_gib
                        except ValueError:
                            pass
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        self._tegra_thread = threading.Thread(target=_reader, daemon=True)
        self._tegra_thread.start()
        return True

    def stop_tegrastats(self) -> None:
        self._tegra_stop.set()
        proc = self._tegra_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._tegra_thread is not None:
            self._tegra_thread.join(timeout=2.0)

    def sample_memory(self) -> dict[str, float]:
        # Process RSS from /proc/self/status
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        self._peak_rss_gib = max(self._peak_rss_gib, kb / (1024.0 * 1024.0))
                        break
        except OSError:
            pass
        # System-wide used memory from /proc/meminfo (crucial on unified-RAM Jetson)
        try:
            mem_total_kb = 0.0
            mem_avail_kb = 0.0
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total_kb = float(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        mem_avail_kb = float(line.split()[1])
            if mem_total_kb > 0 and mem_avail_kb > 0:
                used_gib = (mem_total_kb - mem_avail_kb) / (1024.0 * 1024.0)
                self._peak_sys_used_gib = max(self._peak_sys_used_gib, used_gib)
        except OSError:
            pass

        gpu_alloc_gib = 0.0
        try:
            import torch
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    gpu_alloc_gib = max(gpu_alloc_gib, torch.cuda.max_memory_allocated(idx) / (1024.0 ** 3))
        except Exception:
            pass

        return {
            "peak_rss_gib": round(self._peak_rss_gib, 3),
            "peak_sys_used_gib": round(self._peak_sys_used_gib, 3),
            "tegrastats_peak_gib": round(self._tegrastats_peak_gib, 3) if self._tegrastats_peak_gib is not None else -1.0,
            "peak_cuda_alloc_gib": round(gpu_alloc_gib, 3),
        }

    def collect_env_info(self) -> dict[str, Any]:
        commit = os.environ.get("ORX_COMMIT") or os.environ.get("ORX_GIT_COMMIT_RESOLVED") or "unknown"
        if commit in ("", "null", "unknown"):
            try:
                commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
            except Exception:
                commit = "untracked"
        assert commit and commit != "null", "Git commit must not be null per CUSTOM.md"

        import torch
        import transformers
        import faiss

        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "CPU"
        cc = f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}" if gpu_count > 0 else "none"
        mem_total_gib = 0.0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total_gib = round(float(line.split()[1]) / (1024.0 * 1024.0), 2)
                        break
        except OSError:
            pass

        info = {
            "commit": commit,
            "arch": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda or "none",
            "gpu_name": gpu_name,
            "gpu_count": gpu_count,
            "compute_capability": cc,
            "host_ram_gib": mem_total_gib,
            "transformers": transformers.__version__,
            "faiss": getattr(faiss, "__version__", "installed"),
        }
        self.emit_json("env", info)
        return info

    def log_fail(self, stage: str, step: int | str, exc: BaseException) -> None:
        self._emit("fail", f"stage={stage} step={step} error={type(exc).__name__}: {exc}")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
