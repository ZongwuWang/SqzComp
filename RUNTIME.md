# Hardware and Runtime Estimate

These estimates are intended to help CASES artifact reviewers choose a
reasonable reproduction level before launching expensive LLM jobs. Runtime is
hardware-dependent; the ranges below are based on the submitted logs and a
CUDA 12.1 / PyTorch 2.5.0 setup on high-memory NVIDIA GPUs.

## Reproduction Levels

For a command-specific estimate, run:

```bash
./ae/reproduce_all.sh --estimate-only
```

| Level | Command | Hardware | Expected wall-clock |
| --- | --- | --- | --- |
| Package smoke | `./ae/smoke.sh` | CPU only, Python 3 | < 1 minute |
| Packaged visualization | `./ae/visualize_all.sh` | CPU only, `matplotlib`, `numpy` | < 1 minute |
| Simulator | `./ae/reproduce_all.sh --phase simulator,summary` | CPU, 8 GB RAM | A few minutes |
| Short LLM check | `./ae/reproduce_all.sh --phase sqzact,summary --models TinyLlama-1.1B-Chat-v1.0 --tasks wikitext --n-samples 8` | 1 GPU, 24 GB VRAM | 5-30 minutes |
| Full SqzAct PPL without fine-tuning | `./ae/reproduce_all.sh --phase sqzact,summary` | 1 high-memory GPU; 48-80 GB recommended for 7B/8B models | Several GPU-hours |
| Fine-tuning | `./ae/reproduce_all.sh --phase finetune,summary` | 2 x 80 GB recommended for 7B/8B; smaller models can run on less | 20 minutes to 5 hours per model/task |
| Zero-shot | `./ae/reproduce_all.sh --phase zeroshot,summary` | 1 high-memory GPU; 48-80 GB recommended for 7B/8B | 1-8 hours per 7B/8B model |
| Baselines | `./ae/reproduce_all.sh --phase baselines,summary` | 1 high-memory GPU | Minutes for W4A8/MANT, up to ~2 hours per OliVe model/task |
| Full serial run | `./ae/reproduce_all.sh` | 2 x 80 GB recommended if running all phases including fine-tuning | Roughly 1-3 days if run serially; less if models/phases are parallelized manually |

## Observed Timing Anchors from Submitted Logs

The artifact includes historical run logs under `llm-qwt/log*` and
`mant_algo/log*`. These are useful as order-of-magnitude timing anchors:

| Log family | Median observed time | Long observed runs | Interpretation |
| --- | ---: | ---: | --- |
| SqzAct PPL / fine-tuning logs in `llm-qwt/log/` | ~22 minutes | up to ~4.5 hours | C4 and fine-tuning runs dominate; short WikiText-only runs are much faster |
| Zero-shot logs in `llm-qwt/log_zero_shot/` | ~8 minutes per logged task entry | up to ~5.1 hours | HellaSwag and compensation fitting are slowest |
| W4A8/MANT baseline logs in `mant_algo/log/` | ~4 minutes | up to ~47 minutes | Usually short compared with SqzAct fine-tuning |
| OliVe baseline logs in `mant_algo/log-olive/` | ~40 minutes | up to ~2.1 hours | OliVe is the slow baseline phase |

These values should not be treated as exact benchmarks because they depend on
GPU model, storage speed, batch size, dataset cache state, and whether models
are run serially or in parallel.

## Model-Size Guidance

| Model group | Practical GPU recommendation | Notes |
| --- | --- | --- |
| Qwen2.5-0.5B, TinyLlama-1.1B, Qwen2.5-1.5B | 1 x 24 GB for short checks; 1 x 40/48 GB is safer for full PPL and fine-tuning | Best reviewer targets for fast end-to-end validation |
| LLaMA2-7B, Qwen2.5-7B, LLaMA3-8B | 1 x 48/80 GB for PPL/zero-shot; 2 x 80 GB recommended for fine-tuning | Fine-tuning and zero-shot dominate wall-clock |
| 13B+ sensitivity runs | 2 x 80 GB or larger | Not required for the default six-model AE grid |

The fine-tuning path defaults to a two-GPU high-memory configuration through
`SQZACT_FINETUNE_MAX_MEMORY="0:80GiB 1:80GiB"`. Reviewers can override this
for smaller models, for example `SQZACT_FINETUNE_MAX_MEMORY="0:40GiB"`, but
2 x 80 GB remains the recommended configuration for full 7B/8B fine-tuning. If
only one GPU is available, run `sqzact`, `zeroshot`, or smaller-model
`finetune` phases first.

## Disk and Data

- Local Hugging Face checkpoints for the default six-model grid require roughly
  50-100 GB, depending on checkpoint format and tokenizer files.
- Hugging Face dataset caches and C4 shards require additional space. Reserve
  at least 150 GB for a comfortable full reproduction workspace.
- Optional `--with-raw-tensor-figures` workflows require saved activation
  tensors and can consume hundreds of GB. The default `./ae/visualize_all.sh`
  does not require these tensors.

## Where the Time Goes

- `sqzact`: model loading, quantized evaluation, and compensation fitting.
- `finetune`: compensation-module fine-tuning. This is the longest mandatory
  algorithmic phase if the reviewer requests full reproduced results.
- `zeroshot`: LM-Evaluation-Harness tasks; HellaSwag is typically the slowest.
- `baselines`: W4A8 and MANT are usually short; OliVe can be much slower.

Use `./ae/reproduce_all.sh --estimate-only` to inspect hardware/runtime
requirements and `./ae/reproduce_all.sh --dry-run` to audit exact commands
before allocating GPU time.
