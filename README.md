# Multimodal-RAG-VLM: Edge Episodic Memory & Grounded Video QA

Experimental codebase for **Lightweight Temporal Memory & Multimodal Retrieval on Edge Devices (Jetson Orin Nano 8 GB)**.

## Fixed Run Contract

Every experiment node executes the exact same entry point:

```bash
bash scripts/run.sh
```

Configuration is resolved from `configs/experiment.yaml`.

## Benchmark Suites (Public, Zero-Token, SHA256-Locked)

1. **OpenHome** (`wyzelabs/OpenHome`): Static smart-home camera clips (day/night/IR, counting, state change, spatial/temporal reasoning).
2. **S-EMBER** (`paper-review-only/S-EMBER`): Causal event-triggered wearable video streams with manual `[t_start, t_end]` grounding (`GQ@0.5`).
3. **EgoLifeQA-Jake** (`lmms-lab/EgoLife`): 7-day continuous multi-day egocentric life stream (`DAY1`–`DAY7`) for long-horizon recall and `MB/h` storage growth.

## Automated Table Generation (Playbook Stage 5 Rule 2)

```bash
python3 scripts/generate_tables.py outputs/*/summary.json --out results_table.md
```
