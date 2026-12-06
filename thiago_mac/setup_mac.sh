#!/bin/bash
# One-time setup on an Apple Silicon Mac: venv + pinned libraries + model download (~1 GB).
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -m)" == "arm64" ]] || echo "WARNING: torch 2.7.1 has no Intel-Mac wheels; this needs Apple Silicon."
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements_mac.txt
.venv/bin/python -c "import torch,transformers,trl,peft; print('torch',torch.__version__,'| transformers',transformers.__version__,'| trl',trl.__version__,'| peft',peft.__version__,'| MPS available:',torch.backends.mps.is_available())"
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'); print('model cached')"
.venv/bin/python reward.py
