#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/TinyLlama-1.1B-Chat-v1.0 [n_samples]" >&2
  exit 2
fi

MODEL_PATH="$1"
N_SAMPLES="${2:-8}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT/llm-qwt"
TOKENIZERS_PARALLELISM=false \
python mycode/llm.py \
  --model_name=TinyLlama-1.1B-Chat-v1.0 \
  --model_path="$MODEL_PATH" \
  --task=wikitext \
  --eval_clamp_qwt \
  --wgt_nbit=4 \
  --act_nbit=8 \
  --n_samples="$N_SAMPLES"
