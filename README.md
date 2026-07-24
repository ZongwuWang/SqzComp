# SqzAct Artifact Evaluation

This artifact accompanies the CASES 2026 paper:

> SqzAct: Taming Activation Outliers for Efficient 4-bit LLM Inference via
> Block-Level Squeezing

The artifact contains the code, logs, and simulator outputs used to evaluate
SqzAct. It is organized for the CASES Artifact Evaluation process and targets
the following badges:

- Artifacts Evaluated - Reusable
- Results Validated - Reproduced

> **For the detail step-by-step AE walkthrough, please reference to: [`SqzActArtifactEvaluationGuide.pdf`](./SqzActArtifactEvaluationGuide.pdf).**

## Artifact Contents

- `cases26-paper195.pdf`: accepted paper draft.
- `llm-qwt/`: SqzAct LLM quantization, compensation, perplexity, zero-shot,
  and figure-generation code.
- `mant_algo/`: MANT/OliVe/SPARK/baseline pseudo-quantization comparison code.
- `simulator/`: DNNWeaver/BitFusion-derived cycle and energy simulator used for
  Fig. 9, Fig. 10, and hardware-related experiments.
- `ae/`: CASES AE helper scripts for smoke testing and result summarization.
- `RUNTIME.md`: expected hardware resources, disk footprint, and wall-clock
  estimates for each reproduction level.
- `llm-qwt/log*`, `mant_algo/log*`, `simulator/results/`: preserved logs and
  precomputed outputs used to cross-check the paper tables and figures.

## Quick Smoke Test

This check uses only the Python standard library and does not require a GPU,
large model downloads, or simulator dependencies.

```bash
./ae/smoke.sh
```

Expected behavior: the script prints a compact summary of the log-derived
Table III values and simulator-derived normalized cycle/energy numbers, ending
with `Smoke check: PASS`.

## Reproducing Results



All experiment phases are wrapped by one reviewer-facing driver:

```bash
export SQZACT_MODEL_ROOT=/home/wangzongwu/Documents/QwT-LLM-main/SqzComp/models
SQZACT_C4_VALIDATION=/home/shared/datasets/c4/en/c4-validation.00000-of-00008.json.gz
SQZACT_C4_TRAIN=/home/shared/datasets/c4/en/c4-train.00000-of-01024.json.gz
export SQZACT_LLM_PYTHON="conda run -n qwen python"
export SQZACT_BASELINE_PYTHON="conda run -n sqzact-baselines python"
./ae/reproduce_all.sh
```

Before launching GPU jobs, reviewers can get a phase-specific resource
estimate without model checkpoints:

```bash
./ae/reproduce_all.sh --estimate-only
```

`ae/reproduce_all.sh` runs the package smoke check, simulator, SqzAct
quantization/evaluation, SqzAct compensation fine-tuning, zero-shot
evaluation, MANT/OliVe/W4A8 baselines, and final summary generation. A short
reviewer run can limit samples and phases:

```bash
CUDA_VISIBLE_DEVICES=0 ./ae/reproduce_all.sh --phase smoke,simulator,sqzact,summary --n-samples 8
```

The final visualization pipeline is also one command:

```bash
CUDA_VISIBLE_DEVICES=0 ./ae/visualize_all.sh
```

Generated summaries and figures are collected in `ae/results/` and
`ae/figures/`. Run `./ae/reproduce_all.sh --help` and
`./ae/visualize_all.sh --help` for the full list of configurable models,
tasks, Python environments, and optional raw-tensor figure regeneration.

Reviewers should read `RUNTIME.md` before launching `finetune`, `zeroshot`, or
`baselines`; these phases are GPU-expensive and can take hours per model.

## Path Configuration

The LLM entry points now accept portable path arguments while retaining the
original author-machine defaults:

- `--model_path=/path/to/model`: exact Hugging Face model checkpoint directory.
- `--model_root=/path/to/model/root`: root joined with `--model_name`.
- `--c4_validation_path=/path/to/c4-validation.00000-of-00008.json.gz`.
- `--c4_train_path=/path/to/c4-train.00000-of-01024.json.gz`.

Equivalent environment variables are also supported:

- `SQZACT_MODEL_ROOT`
- `SQZACT_MODEL_PATH_<MODEL_KEY>` for a per-model override, where
  `<MODEL_KEY>` is uppercased with punctuation replaced by underscores
  (for example, `Qwen2.5-0.5B` becomes `QWEN2_5_0_5B`).
- `SQZACT_C4_VALIDATION`
- `SQZACT_C4_TRAIN`
- `SQZACT_LLM_PYTHON`, `SQZACT_BASELINE_PYTHON`, `SQZACT_SIM_PYTHON`, and
  `SQZACT_VIS_PYTHON` for selecting conda/venv-specific Python commands.
- `SQZACT_ZERO_SHOT_CALIBRATION_TASK` for selecting the SqzAct compensation
  profile used by zero-shot LM-Eval tasks; default is `wikitext`.
- `SQZACT_FINETUNE_MAX_MEMORY`, for example `0:80GiB 1:80GiB`, for the
  Accelerate device-map memory budget used by compensation fine-tuning.

## Notes for Reviewers

- The smoke test validates the submitted artifact structure and parses the
  provided logs/results; it is intended as the first AE command.
- Full LLM runs are expensive and depend on model license/access. The provided
  logs are included so reviewers can verify the result-processing pipeline even
  before launching long GPU jobs.
- The simulator writes/appends `simulator/results/my_res.csv`; keep a copy if
  comparing fresh runs with the submitted precomputed results.
