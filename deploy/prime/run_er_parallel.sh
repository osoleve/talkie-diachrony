#!/usr/bin/env bash
set -euo pipefail

# Run the four E-R fits concurrently on a 4-GPU pod. Each process owns one GPU
# and writes a resumable checkpoint plus its own log. A rerun is safe: jlens
# resumes incomplete checkpoints and the Python runner skips completed lenses.

ROOT="${1:-$HOME/mechinterp-play}"
PYTHON="$ROOT/diachrony/.venv-cloud/bin/python"
SCRIPT="$ROOT/diachrony/er_mixture_lens_fit.py"
OUT="$ROOT/diachrony/artifacts/er_mixture_lenses_20260715"

if [[ ! -x "$PYTHON" ]]; then
  echo "missing cloud venv: $PYTHON" >&2
  exit 1
fi

GPU_COUNT="$(nvidia-smi -L | wc -l)"
if (( GPU_COUNT < 4 )); then
  echo "E-R parallel runner requires 4 GPUs; found $GPU_COUNT" >&2
  exit 1
fi

mkdir -p "$OUT/logs"
"$PYTHON" "$SCRIPT" prepare

models=(vintage vintage web web)
mixtures=(mix_a mix_b mix_a mix_b)
pids=()

for gpu in 0 1 2 3; do
  model="${models[$gpu]}"
  mixture="${mixtures[$gpu]}"
  log="$OUT/logs/${model}_${mixture}.log"
  echo "launching gpu=$gpu model=$model mixture=$mixture log=$log"
  CUDA_VISIBLE_DEVICES="$gpu" \
    OMP_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=false \
    "$PYTHON" "$SCRIPT" run --model "$model" --mixture "$mixture" \
    >"$log" 2>&1 &
  pids+=("$!")
done

status=0
for index in 0 1 2 3; do
  if wait "${pids[$index]}"; then
    echo "complete model=${models[$index]} mixture=${mixtures[$index]}"
  else
    echo "failed model=${models[$index]} mixture=${mixtures[$index]}" >&2
    status=1
  fi
done

if (( status != 0 )); then
  echo "one or more E-R fits failed; inspect $OUT/logs" >&2
  exit "$status"
fi

echo "all four E-R fits complete"

