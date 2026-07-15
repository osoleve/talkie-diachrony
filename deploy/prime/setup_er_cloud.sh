#!/usr/bin/env bash
set -euo pipefail

# Bootstrap a Prime Intellect CUDA pod for the E-R complementary-mixture fits.
# The source tree and the two prompt manifests must already have been rsynced
# to ROOT. Model checkpoints are downloaded directly from their public
# HuggingFace repositories into a pod-local cache.

ROOT="${1:-$HOME/mechinterp-play}"
VENV="$ROOT/diachrony/.venv-cloud"
HF_HOME="${HF_HOME:-$ROOT/.hf-cache}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

export HF_HOME
export PATH="$HOME/.local/bin:$PATH"

if [[ ! -x "$UV_BIN" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo ">> hardware"
nvidia-smi
df -h "$ROOT"

echo ">> creating cloud venv"
"$UV_BIN" venv --clear --python 3.12 "$VENV"

echo ">> torch 2.12.1 cu128"
"$UV_BIN" pip install --python "$VENV" \
  --index "$TORCH_INDEX" "torch==2.12.1"

echo ">> local editables"
"$UV_BIN" pip install --python "$VENV" \
  -e "$ROOT/vendor/jacobian-lens" \
  -e "$ROOT/vendor/talkie"
"$UV_BIN" pip install --python "$VENV" --no-deps -e "$ROOT"

echo ">> runtime dependencies"
"$UV_BIN" pip install --python "$VENV" \
  "transformers>=5.5" "huggingface-hub>=1.4" "tiktoken>=0.6" \
  "numpy>=2" safetensors fastapi "uvicorn[standard]"

echo ">> import and CUDA check"
"$VENV/bin/python" - <<'PY'
import torch
import jlens
import talkie
import talkie_lens_ui.runtime as runtime

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu count", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
assert torch.cuda.is_available()
assert torch.__version__.startswith("2.12.1+")
print("jlens", jlens.__file__)
print("talkie", talkie.__file__)
print("runtime", runtime.__file__)
PY

echo ">> prefetching Talkie checkpoints"
"$VENV/bin/python" - <<'PY'
from talkie.download import download_model

for model in ("talkie-1930-13b-base", "talkie-web-13b-base"):
    path = download_model(model)
    print(model, path)
PY

echo ">> freezing and validating the E-R split"
"$VENV/bin/python" "$ROOT/diachrony/er_mixture_lens_fit.py" prepare

echo ">> cloud bootstrap complete"

