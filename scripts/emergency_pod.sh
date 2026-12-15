#!/bin/bash
# Run in a fresh Decision Factory GPU workspace with the two prepared views staged as data_co_*.
set -euo pipefail
export UV_PROJECT_ENVIRONMENT=/workspace/venv PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
unset WANDB_API_KEY
uv sync --frozen
if nvidia-smi | grep 'CUDA Version: 12.8'; then
    uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
fi
revision=ea980cb0a6c2ae4b936e82123acc929f1cec04c1
# Offline from_pretrained resolves the named backbone via the local main ref.
uv run --no-sync python - "$revision" <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import sys
snapshot = Path(snapshot_download("Qwen/Qwen3-1.7B-Base", revision=sys.argv[1]))
assert snapshot.name == sys.argv[1]
refs = snapshot.parents[1] / "refs"
refs.mkdir(exist_ok=True)
(refs / "main").write_text(snapshot.name)
PY
export HF_HUB_OFFLINE=1
uv run --no-sync python -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())'
score() {
    uv run --no-sync python scripts/emergency_eval.py --run "runs/$1" --data "data_co_$2" --out "predictions/$1/$3" "${@:4}"
}
score base pairs pairs
score base history history
score base history incoming --incoming-only
for view in pairs history; do
    flags=$(uv run --no-sync python scripts/typically_job.py --train-flags "$view" 200 "$view" small)
    echo "$flags"
    uv run --no-sync python pcdm/train.py $flags
done
for model in pairs history; do
    score "$model" pairs pairs
    score "$model" history history
done
