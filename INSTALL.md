# Installation and Reproduction Guide

## 1. Smoke Test Only

No dependencies beyond Python 3 are required.

```bash
./ae/smoke.sh
```

Expected final line:

```text
Smoke check: PASS
```

## 2. Environment Setup Tutorial

The artifact uses three Python environments because the simulator, SqzAct LLM
code, and baseline code have different dependency constraints.

### 2.1 CPU Utilities for Smoke, Summary, and Visualization

This environment is enough for `./ae/smoke.sh`, `python3 ae/ae_summarize.py`,
and the default `./ae/visualize_all.sh`.

```bash
python3 -m venv .venv-ae
. .venv-ae/bin/activate
pip install --upgrade pip
pip install matplotlib numpy
./ae/smoke.sh
./ae/visualize_all.sh
deactivate
```

Expected outputs:

- `./ae/smoke.sh` ends with `Smoke check: PASS`.
- `./ae/visualize_all.sh` writes figures under `ae/figures/` and summary text
  under `ae/results/summary.md`.

### 2.2 Simulator Environment

```bash
cd simulator
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python test.py
python run.py
cd ..
python3 ae/ae_summarize.py --hardware-only
```

`python test.py` should print the leakage and dynamic power entries for the
MANT row in `simulator/results/systolic_array_synth.csv`.

`python run.py` generates or appends normalized cycle and energy results in
`simulator/results/my_res.csv`.

### 2.3 SqzAct LLM Environment

Use this environment for SqzAct quantization, PPL evaluation, zero-shot
evaluation, and compensation-module fine-tuning.

```bash
cd llm-qwt
conda env create -f environment.yml
conda activate qwen
pip install -r requirements.txt
python - <<'PY'
import torch
import transformers
import datasets
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
PY
cd ..
```

Expected check: `cuda True` on GPU machines. If it prints `cuda False`, the
smoke and visualization paths still work, but LLM reproduction will not run.

### 2.4 Baseline Environment

Use a separate environment from `llm-qwt` because the baseline code requires
`transformers==4.40.0`.

```bash
cd mant_algo
conda create -n sqzact-baselines python=3.10 -y
conda activate sqzact-baselines
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python - <<'PY'
import torch
import transformers
import mant
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
PY
cd ..
```

### 2.5 Models and Datasets

Place Hugging Face checkpoints in a common directory:

```text
/path/to/huggingface/checkpoints/
  TinyLlama-1.1B-Chat-v1.0/
  llama-2-7b-hf/
  Meta-Llama-3-8B/
  Qwen2.5-0.5B/
  Qwen2.5-1.5B/
  Qwen2.5-7B/
```

Then export paths:

```bash
export SQZACT_MODEL_ROOT=/path/to/huggingface/checkpoints
export SQZACT_C4_VALIDATION=/path/to/c4-validation.00000-of-00008.json.gz
export SQZACT_C4_TRAIN=/path/to/c4-train.00000-of-01024.json.gz
```

If checkpoints are not under one common root, set per-model overrides. The key
is the model name uppercased with punctuation replaced by underscores:

```bash
export SQZACT_MODEL_PATH_QWEN2_5_0_5B=/path/to/Qwen2.5-0.5B
export SQZACT_MODEL_PATH_LLAMA_2_7B_HF=/path/to/llama-2-7b-hf
```

Before spending GPU time, audit the commands:

```bash
./ae/reproduce_all.sh --estimate-only
./ae/reproduce_all.sh --dry-run
```

## 3. One-Command Full AE Reproduction

Create the simulator, SqzAct LLM, and baseline environments described above,
then run all experiment phases through the top-level AE driver:

```bash
export SQZACT_MODEL_ROOT=/path/to/huggingface/checkpoints
export SQZACT_C4_VALIDATION=/path/to/c4-validation.00000-of-00008.json.gz
export SQZACT_C4_TRAIN=/path/to/c4-train.00000-of-01024.json.gz
export SQZACT_LLM_PYTHON="conda run -n qwen python"
export SQZACT_BASELINE_PYTHON="conda run -n sqzact-baselines python"
export SQZACT_SIM_PYTHON="python3"
export SQZACT_FINETUNE_MAX_MEMORY="0:80GiB 1:80GiB"
./ae/reproduce_all.sh
```

This single script runs:

- Package smoke check and log sanity parsing.
- Hardware simulator regeneration.
- SqzAct quantization and PPL evaluation for WikiText-2 and C4.
- SqzAct compensation-module fine-tuning.
- Zero-shot evaluation through LM-Evaluation-Harness.
- W4A8, MANT, and OliVe baseline quantization/evaluation.
- Final result summary under `ae/results/summary.md`.

For a short reviewer run:

```bash
./ae/reproduce_all.sh --phase smoke,simulator,sqzact,summary --n-samples 8
```

For a dry-run command audit:

```bash
./ae/reproduce_all.sh --estimate-only
./ae/reproduce_all.sh --dry-run
```

The final visualization pipeline is also one command:

```bash
./ae/visualize_all.sh
```

The visualization script regenerates the packaged result figures and collects
them under `ae/figures/`. Raw `saved_tensor/`-based figure extraction is
available with `./ae/visualize_all.sh --with-raw-tensor-figures` when the
optional tensor archive is present.

For hardware requirements and runtime estimates, see `RUNTIME.md`.

## 4. Manual Simulator Run

```bash
cd simulator
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python test.py
python run.py
cd ..
python3 ae/ae_summarize.py --hardware-only
```

`python test.py` should print the leakage and dynamic power entries for the
MANT row in `simulator/results/systolic_array_synth.csv`.

`python run.py` generates or appends normalized cycle and energy results in
`simulator/results/my_res.csv`.

## 5. Manual SqzAct LLM Runs

Use a separate environment from `mant_algo` because the two code paths use
different Transformers versions.

```bash
cd llm-qwt
conda env create -f environment.yml
conda activate qwen
pip install -r requirements.txt
```

Minimal WikiText SqzAct run:

```bash
TOKENIZERS_PARALLELISM=false \
python mycode/llm.py \
  --model_name=TinyLlama-1.1B-Chat-v1.0 \
  --model_path=/path/to/TinyLlama-1.1B-Chat-v1.0 \
  --task=wikitext \
  --eval_clamp_qwt \
  --wgt_nbit=4 \
  --act_nbit=8 \
  --n_samples=8
```

Full Table III SqzAct PPL grid:

```bash
for model in TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B; do
  for task in wikitext c4; do
    TOKENIZERS_PARALLELISM=false \
    python mycode/llm.py \
      --model_name="$model" \
      --model_path="/path/to/models/$model" \
      --task="$task" \
      --eval_clamp \
      --eval_clamp_qwt \
      --wgt_nbit=4 \
      --act_nbit=8 \
      --c4_validation_path=/path/to/c4-validation.00000-of-00008.json.gz \
      --c4_train_path=/path/to/c4-train.00000-of-01024.json.gz
  done
done
```

Zero-shot evaluation uses `mycode/lm_eval_llm.py`:

```bash
TOKENIZERS_PARALLELISM=false \
python mycode/lm_eval_llm.py \
  --model_name=llama-2-7b-hf \
  --model_path=/path/to/llama-2-7b-hf \
  --task=arc_easy,arc_challenge,hellaswag,piqa,winogrande,boolq \
  --eval_clamp_qwt \
  --save_tensor \
  --batch_size=8
```

Fine-tuning of the SqzAct compensation module is included in
`ae/reproduce_all.sh`. The equivalent single-model command is:

```bash
TOKENIZERS_PARALLELISM=false \
python mycode/llm.py \
  --model_name=TinyLlama-1.1B-Chat-v1.0 \
  --model_path=/path/to/TinyLlama-1.1B-Chat-v1.0 \
  --task=wikitext \
  --train_clamp_qwt \
  --num_epochs=3 \
  --wgt_nbit=4 \
  --act_nbit=8
```

## 6. Manual Baseline Runs

```bash
cd mant_algo
conda create -n sqzact-baselines python=3.10 -y
conda activate sqzact-baselines
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Example MANT/W4A8 baseline run:

```bash
CUDA_VISIBLE_DEVICES=0 \
python -m mant.entry \
  --model_name=llama-2-7b-hf \
  --model_path=/path/to/llama-2-7b-hf \
  --tasks=wikitext \
  --num_fewshot=0 \
  --q_backend=fake \
  --q_group_size=128 \
  --quant_bit_width=w4a8k16v16 \
  --ant_mode=int \
  --quant_mode=giant
```

For W4A8, use `--quant_mode=int`; for MANT, use `--quant_mode=giant`; for
OliVe, use the `mant_algo/log-olive` scripts or `--quant_mode=olive` with the
matching options in `mant_algo/README.md`.

## 7. Result Summaries and Figures

After any subset of runs, summarize the current logs:

```bash
python3 ae/ae_summarize.py
```

To save the summary:

```bash
python3 ae/ae_summarize.py > ae/summary.md
```

To regenerate and collect all packaged visualizations:

```bash
./ae/visualize_all.sh
```
