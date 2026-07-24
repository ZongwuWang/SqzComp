#!/usr/bin/env python3
"""Print reviewer-facing hardware and runtime estimates for SqzAct AE runs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass


ALL_PHASES = ["smoke", "simulator", "sqzact", "finetune", "zeroshot", "baselines", "summary"]
LARGE_MODEL_MARKERS = ("7B", "8B", "13B", "14B", "30B")


@dataclass(frozen=True)
class PhaseEstimate:
    phase: str
    hardware: str
    wall_clock: str
    notes: str


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def expand_phases(value: str) -> list[str]:
    phases = split_csv(value)
    if not phases or "all" in phases:
        return ALL_PHASES[:]
    unknown = sorted(set(phases) - set(ALL_PHASES))
    if unknown:
        raise SystemExit(f"Unknown phase(s): {', '.join(unknown)}")
    return phases


def contains_large_model(models: list[str]) -> bool:
    return any(marker in model.upper() for model in models for marker in LARGE_MODEL_MARKERS)


def model_group(models: list[str]) -> str:
    if contains_large_model(models):
        return "large"
    return "small"


def estimate_sqzact(models: list[str], tasks: list[str], n_samples: int | None) -> PhaseEstimate:
    jobs = len(models) * len(tasks)
    short = n_samples is not None and n_samples <= 16
    if model_group(models) == "large":
        hardware = "1 NVIDIA GPU, 48-80 GB VRAM recommended"
        wall_clock = "20-90 minutes/job for short checks; 1-4 hours/job for full PPL"
    else:
        hardware = "1 NVIDIA GPU, 24 GB VRAM for short checks; 40/48 GB safer for full PPL"
        wall_clock = "5-30 minutes/job for short checks; 20-90 minutes/job for full PPL"
    if short:
        wall_clock = wall_clock.split(";")[0]
    return PhaseEstimate(
        "sqzact",
        hardware,
        wall_clock,
        f"{jobs} model-task job(s): quantization plus PPL evaluation on {', '.join(tasks)}.",
    )


def estimate_finetune(models: list[str], tasks: list[str], epochs: int) -> PhaseEstimate:
    jobs = len(models) * len(tasks)
    if model_group(models) == "large":
        hardware = "2 x 80 GB GPUs recommended for 7B/8B fine-tuning"
        wall_clock = "1-5 hours/job, depending on model, task, storage, and cache state"
    else:
        hardware = "1 x 24-48 GB GPU for small models; 2 x 80 GB remains the tested full-run configuration"
        wall_clock = "20 minutes-2 hours/job"
    return PhaseEstimate(
        "finetune",
        hardware,
        wall_clock,
        f"{jobs} model-task job(s), {epochs} epoch(s); this is the longest algorithmic phase.",
    )


def estimate_zeroshot(models: list[str], tasks: list[str]) -> PhaseEstimate:
    if model_group(models) == "large":
        hardware = "1 NVIDIA GPU, 48-80 GB VRAM recommended"
        wall_clock = "1-8 hours/model for the selected LM-Eval task list"
    else:
        hardware = "1 NVIDIA GPU, 24-48 GB VRAM"
        wall_clock = "20 minutes-2 hours/model for the selected LM-Eval task list"
    return PhaseEstimate(
        "zeroshot",
        hardware,
        wall_clock,
        f"{len(models)} model(s), {len(tasks)} task(s): {', '.join(tasks)}.",
    )


def estimate_baselines(models: list[str], tasks: list[str], modes: list[str]) -> PhaseEstimate:
    jobs = len(models) * len(tasks) * len(modes)
    if model_group(models) == "large":
        hardware = "1 high-memory NVIDIA GPU, 48-80 GB VRAM recommended"
        wall_clock = "W4A8/MANT are usually minutes to <1 hour/job; OliVe can take up to ~2 hours/job"
    else:
        hardware = "1 NVIDIA GPU, 24-48 GB VRAM"
        wall_clock = "minutes to ~1 hour/job; OliVe is the slow mode"
    return PhaseEstimate(
        "baselines",
        hardware,
        wall_clock,
        f"{jobs} baseline job(s) across modes: {', '.join(modes)}.",
    )


def build_estimates(args: argparse.Namespace) -> list[PhaseEstimate]:
    phases = expand_phases(args.phase)
    models = split_csv(args.models)
    tasks = split_csv(args.tasks)
    zero_models = split_csv(args.zero_shot_models)
    zero_tasks = split_csv(args.zero_shot_tasks)
    baseline_modes = split_csv(args.baseline_modes)

    estimates: list[PhaseEstimate] = []
    for phase in phases:
        if phase == "smoke":
            estimates.append(PhaseEstimate("smoke", "CPU only, Python 3", "<1 minute", "Validates package structure and parses submitted logs."))
        elif phase == "simulator":
            estimates.append(PhaseEstimate("simulator", "CPU only, 8 GB RAM recommended", "a few minutes", "Regenerates simulator cycle/energy CSV outputs."))
        elif phase == "sqzact":
            estimates.append(estimate_sqzact(models, tasks, args.n_samples))
        elif phase == "finetune":
            estimates.append(estimate_finetune(models, tasks, args.finetune_epochs))
        elif phase == "zeroshot":
            estimates.append(estimate_zeroshot(zero_models, zero_tasks))
        elif phase == "baselines":
            estimates.append(estimate_baselines(models, tasks, baseline_modes))
        elif phase == "summary":
            estimates.append(PhaseEstimate("summary", "CPU only, Python 3", "<1 minute", "Parses logs and simulator outputs into ae/results/summary.md."))
    return estimates


def print_estimates(estimates: list[PhaseEstimate]) -> None:
    print("SqzAct AE hardware/runtime estimate")
    print("Phase | Hardware | Expected wall-clock | Notes")
    print("--- | --- | --- | ---")
    for item in estimates:
        print(f"{item.phase} | {item.hardware} | {item.wall_clock} | {item.notes}")
    print()
    print("Full serial runs that include finetune, zeroshot, and OliVe baselines should be scheduled as long GPU jobs.")
    print("These are planning estimates, not performance guarantees; see RUNTIME.md for the detailed rationale.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", default="all")
    parser.add_argument("--models", default="TinyLlama-1.1B-Chat-v1.0,llama-2-7b-hf,Meta-Llama-3-8B,Qwen2.5-0.5B,Qwen2.5-1.5B,Qwen2.5-7B")
    parser.add_argument("--tasks", default="wikitext,c4")
    parser.add_argument("--zero-shot-models", default="llama-2-7b-hf,Meta-Llama-3-8B,Qwen2.5-0.5B,Qwen2.5-7B")
    parser.add_argument("--zero-shot-tasks", default="arc_easy,arc_challenge,hellaswag,piqa,winogrande,boolq")
    parser.add_argument("--baseline-modes", default="int,giant,olive")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    print_estimates(build_estimates(parser.parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
