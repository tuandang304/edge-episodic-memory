#!/usr/bin/env python3
"""Playbook Stage 5 Rule 2: Automated results table generator.

Reads summary.json outputs from specified run directories, never skips missing
files (fails hard with non-zero exit), and marks unexecuted cells explicitly as
PENDING rather than fabricating placeholders.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REQUIRED_METRICS = [
    "harmonic_h",
    "known_acc",
    "abstention_recall",
    "false_abstention_rate",
    "grounded_qa_05",
    "recall_at_5",
    "p95_latency_s",
    "storage_mb_per_hour",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate verified Markdown results table from summary.json files.")
    parser.add_argument("summaries", nargs="+", help="Paths to summary.json files (must all exist).")
    parser.add_argument("--out", type=str, default="", help="Optional output markdown file.")
    args = parser.parse_args()

    records = []
    for raw_path in args.summaries:
        p = Path(raw_path)
        if not p.is_file():
            sys.stderr.write(f"ERROR: Missing required summary file: {p}\n")
            return 2
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for key in ("experiment_name", "hardware", "seed", "split", "metrics"):
            if key not in data:
                sys.stderr.write(f"ERROR: Malformed summary.json ({p}) missing key '{key}'\n")
                return 3
        records.append(data)

    headers = [
        "Experiment",
        "Hardware / Quant",
        "Split (Seeds)",
        "H (%)",
        "KA (%)",
        "AR (%)",
        "FAR (%)",
        "GQ@0.5 (%)",
        "R@5 (%)",
        "P95 (s)",
        "Storage (MB/h)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for rec in records:
        m = rec["metrics"]
        hw = f"{rec['hardware'].get('gpu_name', 'CPU')} ({rec.get('quantization', 'unknown')})"
        split_seed = f"{rec['split']} (s={rec['seed']})"

        def fmt(k: str, scale: float = 1.0, digits: int = 2) -> str:
            val = m.get(k)
            if val is None:
                return "PENDING"
            return f"{float(val) * scale:.{digits}f}"

        row = [
            str(rec["experiment_name"]),
            hw,
            split_seed,
            fmt("harmonic_h", 100.0, 2),
            fmt("known_acc", 100.0, 2),
            fmt("abstention_recall", 100.0, 2),
            fmt("false_abstention_rate", 100.0, 2),
            fmt("grounded_qa_05", 100.0, 2),
            fmt("recall_at_5", 100.0, 2),
            fmt("p95_latency_s", 1.0, 3),
            fmt("storage_mb_per_hour", 1.0, 2),
        ]
        lines.append("| " + " | ".join(row) + " |")

    md = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
