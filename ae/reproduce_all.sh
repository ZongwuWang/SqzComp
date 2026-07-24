#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${SQZACT_AE_LOG_DIR:-$ROOT/ae/logs}"
RESULT_DIR="${SQZACT_AE_RESULT_DIR:-$ROOT/ae/results}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/reproduce_all_${RUN_ID}.log"

PHASES="${SQZACT_PHASES:-all}"
MODELS="${SQZACT_MODELS:-TinyLlama-1.1B-Chat-v1.0,llama-2-7b-hf,Meta-Llama-3-8B,Qwen2.5-0.5B,Qwen2.5-1.5B,Qwen2.5-7B}"
TASKS="${SQZACT_TASKS:-wikitext,c4}"
ZERO_SHOT_MODELS="${SQZACT_ZERO_SHOT_MODELS:-llama-2-7b-hf,Meta-Llama-3-8B,Qwen2.5-0.5B,Qwen2.5-7B}"
ZERO_SHOT_TASKS="${SQZACT_ZERO_SHOT_TASKS:-arc_easy,arc_challenge,hellaswag,piqa,winogrande,boolq}"
ZERO_SHOT_CALIBRATION_TASK="${SQZACT_ZERO_SHOT_CALIBRATION_TASK:-wikitext}"
BASELINE_MODES="${SQZACT_BASELINE_MODES:-int,giant,olive}"

LLM_PYTHON_STR="${SQZACT_LLM_PYTHON:-python}"
BASELINE_PYTHON_STR="${SQZACT_BASELINE_PYTHON:-python}"
SIM_PYTHON_STR="${SQZACT_SIM_PYTHON:-python3}"

WGT_NBIT="${SQZACT_WGT_NBIT:-4}"
ACT_NBIT="${SQZACT_ACT_NBIT:-8}"
CLAMP_BLOCK_SIZE="${SQZACT_CLAMP_BLOCK_SIZE:-64}"
FINETUNE_EPOCHS="${SQZACT_FINETUNE_EPOCHS:-3}"
ZERO_SHOT_BATCH_SIZE="${SQZACT_ZERO_SHOT_BATCH_SIZE:-8}"
BASELINE_BATCH_SIZE="${SQZACT_BASELINE_BATCH_SIZE:-1}"
BASELINE_MAX_ITER="${SQZACT_BASELINE_MAX_ITER:-600}"
N_SAMPLES="${SQZACT_N_SAMPLES:-}"
DRY_RUN=0
ESTIMATE_ONLY=0
PRINT_ESTIMATE=1

usage() {
  cat <<'EOF'
Usage: ./ae/reproduce_all.sh [options]

One-click driver for SqzAct CASES artifact reproduction. By default it runs
all phases: smoke, simulator, SqzAct PPL quantization/evaluation, SqzAct
fine-tuning, zero-shot evaluation, MANT/OliVe/W4A8 baselines, and summary.

Options:
  --phase LIST       Comma-separated phases. Default: all
                    Valid phases: all,smoke,simulator,sqzact,finetune,zeroshot,baselines,summary
  --models LIST      Comma-separated PPL/baseline model names.
  --tasks LIST       Comma-separated PPL/baseline tasks, usually wikitext,c4.
  --zero-shot-models LIST  Comma-separated zero-shot model names.
  --zero-shot-tasks LIST   Comma-separated LM-Eval tasks.
  --zero-shot-calibration-task TASK
                    SqzAct layer profile for zero-shot compensation. Default: wikitext
  --baseline-modes LIST    Comma-separated baseline modes. Default: int,giant,olive
  --finetune-epochs N      Compensation fine-tuning epochs. Default: 3
  --n-samples N      Limit LLM PPL samples for a short reviewer run.
  --estimate-only    Print hardware/runtime estimate and exit.
  --no-estimate      Do not print the hardware/runtime estimate banner.
  --dry-run          Print commands without executing them.
  -h, --help         Show this help.

Important environment variables:
  SQZACT_MODEL_ROOT=/path/to/hf/models
  SQZACT_MODEL_PATH_<MODEL_KEY>=/exact/model/path
  SQZACT_C4_VALIDATION=/path/to/c4-validation.00000-of-00008.json.gz
  SQZACT_C4_TRAIN=/path/to/c4-train.00000-of-01024.json.gz
  SQZACT_LLM_PYTHON="conda run -n qwen python"
  SQZACT_BASELINE_PYTHON="conda run -n sqzact-baselines python"
  SQZACT_SIM_PYTHON="python3"
  SQZACT_FINETUNE_MAX_MEMORY="0:80GiB 1:80GiB"

MODEL_KEY is the model name uppercased with non-alphanumeric characters
replaced by underscores, e.g. Qwen2.5-0.5B -> QWEN2_5_0_5B.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      PHASES="$2"
      shift 2
      ;;
    --models)
      MODELS="$2"
      shift 2
      ;;
    --tasks)
      TASKS="$2"
      shift 2
      ;;
    --zero-shot-models)
      ZERO_SHOT_MODELS="$2"
      shift 2
      ;;
    --zero-shot-tasks)
      ZERO_SHOT_TASKS="$2"
      shift 2
      ;;
    --zero-shot-calibration-task)
      ZERO_SHOT_CALIBRATION_TASK="$2"
      shift 2
      ;;
    --baseline-modes)
      BASELINE_MODES="$2"
      shift 2
      ;;
    --finetune-epochs)
      FINETUNE_EPOCHS="$2"
      shift 2
      ;;
    --n-samples)
      N_SAMPLES="$2"
      shift 2
      ;;
    --estimate-only)
      ESTIMATE_ONLY=1
      shift
      ;;
    --no-estimate)
      PRINT_ESTIMATE=0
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

mkdir -p "$LOG_DIR" "$RESULT_DIR"
IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
IFS=',' read -r -a TASK_LIST <<< "$TASKS"
IFS=',' read -r -a ZERO_SHOT_MODEL_LIST <<< "$ZERO_SHOT_MODELS"
IFS=',' read -r -a ZERO_SHOT_TASK_LIST <<< "$ZERO_SHOT_TASKS"
IFS=',' read -r -a BASELINE_MODE_LIST <<< "$BASELINE_MODES"
read -r -a LLM_PYTHON <<< "$LLM_PYTHON_STR"
read -r -a BASELINE_PYTHON <<< "$BASELINE_PYTHON_STR"
read -r -a SIM_PYTHON <<< "$SIM_PYTHON_STR"

phase_enabled() {
  local phase="$1"
  [[ ",$PHASES," == *",all,"* || ",$PHASES," == *",$phase,"* ]]
}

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

print_resource_estimate() {
  local args=(python3 "$ROOT/ae/ae_resource_estimate.py"
    --phase "$PHASES"
    --models "$MODELS"
    --tasks "$TASKS"
    --zero-shot-models "$ZERO_SHOT_MODELS"
    --zero-shot-tasks "$ZERO_SHOT_TASKS"
    --baseline-modes "$BASELINE_MODES"
    --finetune-epochs "$FINETUNE_EPOCHS")
  if [[ -n "${N_SAMPLES:-}" ]]; then
    args+=(--n-samples "$N_SAMPLES")
  fi
  "${args[@]}" | tee -a "$LOG_FILE"
}

model_key() {
  printf '%s' "$1" | tr '[:lower:]' '[:upper:]' | sed 's/[^A-Z0-9]/_/g'
}

model_path_for() {
  local model="$1"
  local key="SQZACT_MODEL_PATH_$(model_key "$model")"
  local exact="${!key:-}"
  if [[ -n "$exact" ]]; then
    printf '%s\n' "$exact"
    return
  fi
  if [[ -z "${SQZACT_MODEL_ROOT:-}" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      printf '/path/to/huggingface/checkpoints/%s\n' "$model"
      return
    fi
    printf '%s\n' ""
    return
  fi
  printf '%s/%s\n' "${SQZACT_MODEL_ROOT%/}" "$model"
}

needs_models() {
  phase_enabled sqzact || phase_enabled finetune || phase_enabled zeroshot || phase_enabled baselines
}

needs_task_grid() {
  phase_enabled sqzact || phase_enabled finetune || phase_enabled baselines
}

task_list_contains() {
  local needle="$1"
  local item
  for item in "${TASK_LIST[@]}"; do
    [[ "$item" == "$needle" ]] && return 0
  done
  return 1
}

append_common_llm_args() {
  local -n arr_ref="$1"
  if [[ -n "${N_SAMPLES:-}" ]]; then
    arr_ref+=(--n_samples="$N_SAMPLES")
  fi
  if [[ -n "${SQZACT_C4_VALIDATION:-}" ]]; then
    arr_ref+=(--c4_validation_path="$SQZACT_C4_VALIDATION")
  fi
  if [[ -n "${SQZACT_C4_TRAIN:-}" ]]; then
    arr_ref+=(--c4_train_path="$SQZACT_C4_TRAIN")
  fi
}

append_common_baseline_args() {
  local -n arr_ref="$1"
  if [[ -n "${SQZACT_C4_VALIDATION:-}" ]]; then
    arr_ref+=(--c4_validation_path="$SQZACT_C4_VALIDATION")
  fi
  if [[ -n "${SQZACT_C4_TRAIN:-}" ]]; then
    arr_ref+=(--c4_train_path="$SQZACT_C4_TRAIN")
  fi
}

validate_inputs() {
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi

  if needs_models; then
    local model path
    local models_to_check=()
    if needs_task_grid; then
      models_to_check+=("${MODEL_LIST[@]}")
    fi
    if phase_enabled zeroshot; then
      models_to_check+=("${ZERO_SHOT_MODEL_LIST[@]}")
    fi
    for model in "${models_to_check[@]}"; do
      [[ -z "$model" ]] && continue
      path="$(model_path_for "$model")"
      if [[ -z "$path" ]]; then
        echo "Set SQZACT_MODEL_ROOT or SQZACT_MODEL_PATH_$(model_key "$model") before running model phase for $model." >&2
        exit 2
      fi
      if [[ "${SQZACT_SKIP_MODEL_CHECK:-0}" != "1" && ! -d "$path" ]]; then
        echo "Model path not found for $model: $path" >&2
        echo "Set SQZACT_SKIP_MODEL_CHECK=1 to bypass this preflight check." >&2
        exit 2
      fi
    done
  fi

  if task_list_contains c4 && needs_task_grid; then
    if [[ -z "${SQZACT_C4_VALIDATION:-}" ]]; then
      echo "C4 is in SQZACT_TASKS, but SQZACT_C4_VALIDATION is not set." >&2
      exit 2
    fi
    if [[ "${SQZACT_SKIP_DATA_CHECK:-0}" != "1" && ! -f "$SQZACT_C4_VALIDATION" ]]; then
      echo "C4 validation file not found: $SQZACT_C4_VALIDATION" >&2
      exit 2
    fi
  fi
}

run_smoke() {
  run_in "$ROOT" "${SIM_PYTHON[@]}" ae/ae_summarize.py --check
}

run_simulator() {
  run_in "$ROOT/simulator" "${SIM_PYTHON[@]}" test.py
  run_in "$ROOT/simulator" "${SIM_PYTHON[@]}" run.py
}

run_sqzact_grid() {
  local model task path
  for model in "${MODEL_LIST[@]}"; do
    path="$(model_path_for "$model")"
    for task in "${TASK_LIST[@]}"; do
      local args=("${LLM_PYTHON[@]}" mycode/llm.py
        --model_name="$model"
        --model_path="$path"
        --task="$task"
        --eval_base
        --eval_quant
        --eval_clamp
        --eval_clamp_qwt
        --wgt_nbit="$WGT_NBIT"
        --act_nbit="$ACT_NBIT"
        --clamp_block_size="$CLAMP_BLOCK_SIZE")
      append_common_llm_args args
      run_in "$ROOT/llm-qwt" env TOKENIZERS_PARALLELISM=false "${args[@]}"
    done
  done
}

run_finetune_grid() {
  local model task path
  for model in "${MODEL_LIST[@]}"; do
    path="$(model_path_for "$model")"
    for task in "${TASK_LIST[@]}"; do
      local args=("${LLM_PYTHON[@]}" mycode/llm.py
        --model_name="$model"
        --model_path="$path"
        --task="$task"
        --train_clamp_qwt
        --num_epochs="$FINETUNE_EPOCHS"
        --wgt_nbit="$WGT_NBIT"
        --act_nbit="$ACT_NBIT"
        --clamp_block_size="$CLAMP_BLOCK_SIZE")
      append_common_llm_args args
      run_in "$ROOT/llm-qwt" env TOKENIZERS_PARALLELISM=false "${args[@]}"
    done
  done
}

run_zero_shot_grid() {
  local model path
  for model in "${ZERO_SHOT_MODEL_LIST[@]}"; do
    path="$(model_path_for "$model")"
    local args=("${LLM_PYTHON[@]}" mycode/lm_eval_llm.py
      --model_name="$model"
      --model_path="$path"
      --task="$ZERO_SHOT_TASKS"
      --calibration_task="$ZERO_SHOT_CALIBRATION_TASK"
      --eval_base
      --eval_quant
      --eval_clamp
      --eval_clamp_qwt
      --save_tensor
      --batch_size="$ZERO_SHOT_BATCH_SIZE"
      --wgt_nbit="$WGT_NBIT"
      --act_nbit="$ACT_NBIT"
      --clamp_block_size="$CLAMP_BLOCK_SIZE")
    append_common_llm_args args
    run_in "$ROOT/llm-qwt" env TOKENIZERS_PARALLELISM=false "${args[@]}"
  done
}

run_baseline_grid() {
  local model task mode path q_group
  for model in "${MODEL_LIST[@]}"; do
    path="$(model_path_for "$model")"
    for task in "${TASK_LIST[@]}"; do
      for mode in "${BASELINE_MODE_LIST[@]}"; do
        q_group=128
        if [[ "$mode" == "olive" ]]; then
          q_group=-1
        fi
        local args=("${BASELINE_PYTHON[@]}" -m mant.entry
          --model_name="$model"
          --model_path="$path"
          --tasks="$task"
          --num_fewshot=0
          --q_backend=fake
          --q_group_size="$q_group"
          --quant_bit_width=w4a8k16v16
          --ant_mode=int
          --quant_mode="$mode"
          --batch_size="$BASELINE_BATCH_SIZE"
          --max_iter="$BASELINE_MAX_ITER")
        append_common_baseline_args args
        run_in "$ROOT/mant_algo" env TOKENIZERS_PARALLELISM=false "${args[@]}"
      done
    done
  done
}

write_summary() {
  run_in "$ROOT" "${SIM_PYTHON[@]}" ae/ae_summarize.py
  if [[ "$DRY_RUN" != "1" ]]; then
    "${SIM_PYTHON[@]}" "$ROOT/ae/ae_summarize.py" > "$RESULT_DIR/summary.md"
    log "Wrote $RESULT_DIR/summary.md"
  fi
}

if [[ "$PRINT_ESTIMATE" == "1" ]]; then
  print_resource_estimate
fi
if [[ "$ESTIMATE_ONLY" == "1" ]]; then
  exit 0
fi

validate_inputs
log "SqzAct AE reproduction started; phases=$PHASES"

phase_enabled smoke && run_smoke
phase_enabled simulator && run_simulator
phase_enabled sqzact && run_sqzact_grid
phase_enabled finetune && run_finetune_grid
phase_enabled zeroshot && run_zero_shot_grid
phase_enabled baselines && run_baseline_grid
phase_enabled summary && write_summary

log "SqzAct AE reproduction completed"
