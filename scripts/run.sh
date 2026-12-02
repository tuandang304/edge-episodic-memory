#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export GITHUB_ACTIONS=1
export YOLO_VERBOSE=False

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"
export ORX_GIT_COMMIT_RESOLVED="${ORX_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
export MRAG_OUTPUT_DIR="${ORX_OUTPUT_DIR:-${REPO_ROOT}/outputs}"
mkdir -p "$MRAG_OUTPUT_DIR"

printf '::orx:: {"phase":"install","step":0,"of":2,"unit":"steps"}\n'

# Locate best host Python interpreter with CUDA PyTorch
PY_SYS=""
for cand in python3 "/opt/conda/bin/python" "/usr/local/bin/python3" "$HOME/.venv/bin/python" "$HOME/venv/bin/python" "$HOME/miniforge3/bin/python" "$HOME/miniconda3/bin/python" "/usr/bin/python3"; do
    if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
        if "$cand" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
            PY_SYS="$cand"
            break
        fi
        if [ -z "$PY_SYS" ]; then
            PY_SYS="$cand"
        fi
    fi
done

# Detect host NumPy major version so pip never upgrades NumPy across binary ABI boundaries
NP_CONSTRAINT="$("$PY_SYS" -c 'import numpy; v=int(numpy.__version__.split(".")[0]); print("numpy<2.0" if v < 2 else "numpy>=2.0")' 2>/dev/null || echo "")"

# Use host Python directly if pip writes cleanly (Colab / Kaggle containers); fall back to --system-site-packages venv on PEP-668 hosts (e.g. Ubuntu 24.04 Jetson)
PY_BIN="$PY_SYS"
if ! "$PY_SYS" -c "import sys, os; p=[x for x in sys.path if 'site-packages' in x or 'dist-packages' in x]; assert p and os.access(p[0], os.W_OK)" >/dev/null 2>&1; then
    VENV_DIR="${TMPDIR:-/tmp}/mrag_sys_venv_v3"
    if [ ! -x "${VENV_DIR}/bin/python" ]; then
        "$PY_SYS" -m venv --system-site-packages "$VENV_DIR" 2>/dev/null || true
    fi
    if [ -x "${VENV_DIR}/bin/python" ] && "${VENV_DIR}/bin/python" -m pip --version >/dev/null 2>&1; then
        PY_BIN="${VENV_DIR}/bin/python"
    fi
fi

"$PY_BIN" - "$NP_CONSTRAINT" "${MRAG_CONFIG:-configs/experiment.yaml}" << 'PYEOF'
import importlib, pathlib, platform, subprocess, sys

np_constraint = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
cfg_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("configs/experiment.yaml")
cfg_raw_text = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""
is_jetson_telemetry = 'mode: "jetson_telemetry"' in cfg_raw_text or "mode: 'jetson_telemetry'" in cfg_raw_text

required = [
    ("yaml", "pyyaml>=6.0"),
    ("PIL", "pillow>=10.0"),
    ("cv2", "opencv-python-headless>=4.8,<4.11"),
    ("faiss", "faiss-cpu>=1.7.4"),
    ("huggingface_hub", "huggingface-hub>=0.24.0"),
    ("accelerate", "accelerate>=0.33.0"),
]

missing = []
for mod, pkg in required:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pkg)

try:
    from scipy.optimize import linear_sum_assignment  # noqa: F401
except Exception:
    missing.append("scipy>=1.14.0")

try:
    import transformers
    parts = [int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit()]
    if tuple(parts) < (4, 46):
        missing.append("transformers>=4.46.0,<4.52.0")
except Exception:
    missing.append("transformers>=4.46.0,<4.52.0")

if not is_jetson_telemetry:
    try:
        importlib.import_module("ultralytics")
    except Exception:
        missing.append("ultralytics>=8.3.0")

# Install bitsandbytes on x86_64 CUDA hosts (Colab L4 / Kaggle T4) for fast hardware NF4
if platform.machine() == "x86_64":
    try:
        import torch
        if torch.cuda.is_available():
            try:
                import bitsandbytes  # noqa: F401
            except Exception:
                missing.append("bitsandbytes>=0.45.0")
    except Exception:
        pass

pip_extra = []
help_out = subprocess.run([sys.executable, "-m", "pip", "install", "--help"], capture_output=True, text=True).stdout
if "--break-system-packages" in help_out and sys.prefix == getattr(sys, "base_prefix", sys.prefix):
    pip_extra.append("--break-system-packages")

if missing:
    constraints = [np_constraint] if np_constraint else []
    cmd = [
        sys.executable, "-m", "pip", "install", "-q", "--no-input",
        "--no-warn-conflicts", "--upgrade-strategy", "only-if-needed",
    ] + pip_extra + constraints + missing
    subprocess.check_call(cmd)

if np_constraint == "numpy<2.0":
    import numpy
    if int(numpy.__version__.split(".")[0]) >= 2:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input", "--no-warn-conflicts"]
            + pip_extra + ["numpy<2.0"]
        )
PYEOF

printf '::orx:: {"phase":"install","step":2,"of":2,"unit":"steps"}\n'

# Offline guard: without DNS to huggingface.co, use only the local HF cache and fail in seconds
# (instead of hours of download retries) when a required model was never cached on this host.
if ! "$PY_BIN" -c "import socket; socket.getaddrinfo('huggingface.co', 443)" >/dev/null 2>&1; then
    export HF_HUB_OFFLINE=1
    echo "[warn] huggingface.co unreachable; HF_HUB_OFFLINE=1, loading models from the local HF cache only"
    "$PY_BIN" - "${MRAG_CONFIG:-configs/experiment.yaml}" << 'PYEOF'
import sys, yaml
from huggingface_hub import try_to_load_from_cache
bb = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["backbone"]
missing = [r for r in (bb["vlm_id"], bb["embedder_id"]) if not isinstance(try_to_load_from_cache(r, "config.json"), str)]
if missing:
    print(f"[fail] stage=preflight error=OfflineModelMissing: no network and not in HF cache: {', '.join(missing)}. "
          "Give the host internet once, or copy the HF cache (~/.cache/huggingface/hub) for these repos.", flush=True)
    sys.exit(2)
PYEOF
fi

exec "$PY_BIN" -m mrag_vlm.cli --config "${MRAG_CONFIG:-configs/experiment.yaml}" --output-dir "$MRAG_OUTPUT_DIR"
