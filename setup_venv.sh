#!/usr/bin/env bash
# Build a dedicated, reproducible venv for the diachrony experiments with uv.
#
# Why imperative and not `uv sync`: the vendored `talkie` pins torch to the
# pytorch cu128 index in its own pyproject, and `happy-model-happy-life` pins
# `jlens`/`talkie` as git deps. A declarative sync fights over the torch index
# (cu128 vs the cu130 this GB10/aarch64 box actually needs) and re-fetches the
# git copies instead of the vendored editables. Driving `uv pip` directly lets
# us pick the cu130 index and install `happy-model-happy-life --no-deps` so its
# git pins never enter resolution; we supply the vendored editables ourselves.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MP="$(cd "$HERE/.." && pwd)"                       # mechinterp-play root
VENV="$HERE/.venv"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"

# Check the research layout before replacing an environment or downloading torch.
for dep in "$MP/vendor/jacobian-lens" "$MP/vendor/talkie" "$MP"; do
  if [[ ! -f "$dep/pyproject.toml" && ! -f "$dep/setup.py" ]]; then
    echo "Missing research package at $dep. See docs/experiments.md." >&2
    echo "For the saved results, use requirements-notebook.txt instead." >&2
    exit 1
  fi
done

echo ">> creating venv at $VENV (python 3.13)"
uv venv --clear --python 3.13 "$VENV"

# torch first, from the CUDA 13.0 aarch64 (sbsa) index, so nothing else can
# drag in a mismatched build.
echo ">> torch (cu130)"
# Pinned to the exact build the experiments + lens fits were run on (matches
# the original borrowed venv), so numerics can't drift under a torch bump.
uv pip install --python "$VENV" --index "$TORCH_INDEX" "torch==2.12.1"

# Vendored editables. jlens + talkie carry ordinary PyPI deps (transformers,
# tiktoken, numpy, huggingface-hub) which resolve normally.
echo ">> vendored editables: jlens, talkie"
uv pip install --python "$VENV" \
  -e "$MP/vendor/jacobian-lens" \
  -e "$MP/vendor/talkie"

# happy-model-happy-life provides talkie_lens_ui + happy_life. Install --no-deps
# to skip its git-pinned jlens/talkie (already supplied above as editables).
echo ">> happy-model-happy-life (talkie_lens_ui, happy_life) --no-deps"
uv pip install --python "$VENV" --no-deps -e "$MP"

# Runtime deps happy-model would have pulled, plus notebook tooling.
echo ">> remaining runtime + notebook deps"
uv pip install --python "$VENV" \
  "transformers>=5.5" "huggingface-hub>=1.4" "tiktoken>=0.6" \
  "numpy>=2" safetensors fastapi "uvicorn[standard]" \
  "matplotlib>=3.10" nbformat nbclient ipykernel

echo ">> smoke test"
"$VENV/bin/python" - <<'PY'
import torch, jlens, talkie, tiktoken, transformers
import talkie_lens_ui.runtime as r  # pulls happy_life.backend too
import matplotlib, nbformat, nbclient
print("torch      ", torch.__version__, "| cuda avail:", torch.cuda.is_available())
print("jlens      ", getattr(jlens, "__file__", "?"))
print("talkie     ", getattr(talkie, "__file__", "?"))
print("runtime    ", r.__file__)
assert torch.cuda.is_available(), "CUDA not available"
assert torch.__version__ == "2.12.1+cu130", f"expected 2.12.1+cu130, got {torch.__version__}"
print("OK")
PY
echo ">> done. activate with: source $VENV/bin/activate"
