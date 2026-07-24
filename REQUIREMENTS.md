# Artifact Requirements

## Hardware

| Reproduction target | Hardware requirement |
| --- | --- |
| Smoke test and log summary | Linux/macOS shell, Python 3.8+, no GPU |
| Packaged visualization | CPU only, Python with `matplotlib` and `numpy` |
| Hardware simulator | CPU only, 8 GB RAM recommended |
| Short LLM check on 0.5B/1.1B models | 1 NVIDIA GPU with 24 GB VRAM |
| Full SqzAct PPL grid | 1 high-memory NVIDIA GPU; 48-80 GB recommended for 7B/8B models |
| Zero-shot evaluation | 1 high-memory NVIDIA GPU; 48-80 GB recommended for 7B/8B models |
| Compensation fine-tuning | 2 x 80 GB GPUs recommended for 7B/8B models; smaller models can use less |

CUDA 12.1-compatible PyTorch was used for the submitted logs. Reviewers who
only want to validate the artifact package and regenerated plots do not need a
GPU.

Disk guidance:

- Reserve 150 GB or more for the default six-model reproduction workspace,
  including local Hugging Face checkpoints, dataset caches, logs, and generated
  figures.
- Optional raw `saved_tensor/` figure extraction can require hundreds of GB and
  is not needed for the default `./ae/visualize_all.sh` path.

## Software

Common:

- Python 3.10 is recommended for full reproduction.
- Git, bash, and standard build tools.
- Default plotting dependencies for `ae/visualize_all.sh`: `matplotlib` and
  `numpy`. Optional raw `saved_tensor/` figure extraction additionally needs
  `torch` and `safetensors`.

SqzAct LLM environment (`llm-qwt/`):

- PyTorch 2.5.0 with CUDA 12.1.
- `transformers==4.53.1`
- `datasets==3.6.0`
- `accelerate==1.8.1`
- `lm-eval==0.4.4` for zero-shot tasks.
- See `llm-qwt/environment.yml` and `llm-qwt/requirements.txt`.

MANT/OliVe/SPARK baseline environment (`mant_algo/`):

- PyTorch 2.5.0.
- `transformers==4.40.0`
- `datasets==3.6.0`
- `accelerate==1.10.0`
- `sentencepiece`, `tokenizers`, `numpy`, and `tqdm`.
- The baseline environment intentionally uses an older Transformers version
  than `llm-qwt/`; use a separate environment.

Simulator environment (`simulator/`):

- `pandas`
- `numpy`
- `scipy`
- `graphviz`

## Runtime Estimates

See `RUNTIME.md` for the detailed wall-clock and GPU-memory estimates. The key
practical points are:

- `./ae/smoke.sh` and `./ae/visualize_all.sh` complete in under a minute on CPU.
- Simulator-only reproduction typically takes a few minutes on CPU.
- Short LLM checks with `--n-samples 8` are intended to complete in minutes.
- Full fine-tuning is expensive: expect tens of minutes for small models and up
  to several hours per 7B/8B model-task pair.
- A full serial `./ae/reproduce_all.sh` run, including fine-tuning, zero-shot,
  and baselines, should be scheduled as a long GPU job rather than an
  interactive check.
- `./ae/reproduce_all.sh --estimate-only` prints the selected phase/model
  hardware and wall-clock estimate before any model path checks or GPU work.

## External Data and Model Access

- WikiText-2 is downloaded through the Hugging Face `datasets` package.
- C4 can be read from local gzipped JSON files via `--c4_validation_path` and
  `--c4_train_path`; alternatively, baseline utilities can download C4 through
  Hugging Face if network access and license terms permit.
- LLaMA, Qwen, Mistral, and other model checkpoints must be obtained under
  their respective licenses and placed on local storage.

## Non-Commodity Constraints

No special embedded board, ASIC, FPGA, or proprietary EDA license is required
to run the submitted artifact. The hardware measurements use the included
cycle/energy simulator and provided synthesis summary CSVs.
