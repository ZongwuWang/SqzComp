#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG_DIR="${SQZACT_AE_FIG_DIR:-$ROOT/ae/figures}"
RESULT_DIR="${SQZACT_AE_RESULT_DIR:-$ROOT/ae/results}"
LOG_DIR="${SQZACT_AE_LOG_DIR:-$ROOT/ae/logs}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/visualize_all_${RUN_ID}.log"
VIS_PYTHON_STR="${SQZACT_VIS_PYTHON:-python3}"
DRY_RUN=0
WITH_RAW_TENSOR_FIGURES=0

usage() {
  cat <<'EOF'
Usage: ./ae/visualize_all.sh [options]

One-click visualization driver for the SqzAct CASES artifact. The default path
regenerates figures from packaged logs, CSVs, and static plotting data without
requiring PyTorch, then collects outputs under ae/figures.

Options:
  --with-raw-tensor-figures  Also rerun raw saved_tensor-based data extraction.
                             This requires the uncompressed saved_tensor tree.
  --dry-run                  Print commands without executing them.
  -h, --help                 Show this help.

Environment:
  SQZACT_VIS_PYTHON="conda run -n qwen python"  Python command for plotting.
  SQZACT_AE_FIG_DIR=/path/to/output/figures      Optional figure output dir.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-raw-tensor-figures)
      WITH_RAW_TENSOR_FIGURES=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

mkdir -p "$FIG_DIR" "$RESULT_DIR" "$LOG_DIR"
read -r -a VIS_PYTHON <<< "$VIS_PYTHON_STR"

quote_cmd() {
  printf '%q ' "$@"
}

log() {
  local msg="$1"
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$msg" | tee -a "$LOG_FILE"
}

run_in() {
  local dir="$1"
  shift
  log "cd $dir && $(quote_cmd "$@")"
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  (cd "$dir" && "$@") 2>&1 | tee -a "$LOG_FILE"
  local status=${PIPESTATUS[0]}
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
}

if [[ "$WITH_RAW_TENSOR_FIGURES" == "1" ]]; then
  if [[ ! -d "$ROOT/llm-qwt/paperFigure/manwidthRatio/saved_tensor" ]]; then
    echo "Raw tensor figure extraction requested, but saved_tensor/ is missing." >&2
    echo "Rerun LLM jobs with --save_tensor or copy the saved_tensor archive first." >&2
    exit 2
  fi
  run_in "$ROOT/llm-qwt/paperFigure/manwidthRatio" "${VIS_PYTHON[@]}" data_process.py
  run_in "$ROOT/llm-qwt/paperFigure/motivation" "${VIS_PYTHON[@]}" data_process.py
  run_in "$ROOT/llm-qwt/paperFigure/obervation" "${VIS_PYTHON[@]}" data_process.py
fi

log "Regenerating AE summary and visualizations"
run_in "$ROOT" "${VIS_PYTHON[@]}" ae/ae_visualize.py --output-dir "$FIG_DIR" --summary-path "$RESULT_DIR/summary.md"

log "Visualization completed; outputs are under $FIG_DIR"
