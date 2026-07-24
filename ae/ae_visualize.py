#!/usr/bin/env python3
"""Generate SqzAct AE summary figures without requiring PyTorch."""

from __future__ import annotations

import argparse
import contextlib
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ae_summarize  # noqa: E402

COLORS = [
    (70 / 255, 120 / 255, 142 / 255),
    (120 / 255, 183 / 255, 201 / 255),
    (187 / 255, 151 / 255, 39 / 255),
    (50 / 255, 184 / 255, 151 / 255),
    (199 / 255, 109 / 255, 162 / 255),
]


def normalize_method(method: str) -> str:
    if method in {"Squeeze", "SqueezeAct"}:
        return "SqzAct"
    return method


def ordered_keys(keys: list[str]) -> list[str]:
    seen = set()
    out = []
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="") as f:
        return list(csv.reader(f))


def expand_latest_simulator() -> tuple[list[str], list[str], dict[tuple[str, str], float], list[dict[tuple[str, str], float]]]:
    rows = read_csv(ROOT / "simulator" / "results" / "my_res.csv")
    latest_time_idx = None
    latest_energy_idx = None
    for idx in range(2, len(rows)):
        if rows[idx] and rows[idx][0].strip() == "Time":
            latest_time_idx = idx
        if rows[idx] and rows[idx][0].strip() == "Static" and idx + 3 < len(rows):
            labels = [rows[idx + off][0].strip() for off in range(4)]
            if labels == ["Static", "Dram", "Buffer", "Core"]:
                latest_energy_idx = idx

    if latest_time_idx is None or latest_energy_idx is None:
        raise RuntimeError("Could not find simulator Time/energy blocks in simulator/results/my_res.csv")

    header = rows[latest_time_idx - 2]
    methods_row = rows[latest_time_idx - 1]
    raw_cycle = ae_summarize.expand_values(header, methods_row, rows[latest_time_idx])
    cycle = {(model, normalize_method(method)): value for (model, method), value in raw_cycle.items()}
    models = ordered_keys([model for model, _method in cycle])
    methods = ordered_keys([normalize_method(method) for _model, method in raw_cycle])

    energy_components = []
    for off in range(4):
        raw_component = ae_summarize.expand_values(rows[latest_energy_idx - 2], rows[latest_energy_idx - 1], rows[latest_energy_idx + off])
        energy_components.append({(model, normalize_method(method)): value for (model, method), value in raw_component.items()})

    return models, methods, cycle, energy_components


def write_summary(summary_path: Path) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f, contextlib.redirect_stdout(f):
        ae_summarize.run(check=False, hardware_only=False)


def plot_performance(output_dir: Path) -> None:
    models, methods, cycle, energy_components = expand_latest_simulator()
    preferred_methods = [m for m in ["MANT", "OliVe", "SPARK", "SqzAct"] if m in methods]
    if not preferred_methods:
        preferred_methods = methods

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), dpi=200, constrained_layout=True)
    x = np.arange(len(models))
    width = 0.18

    for idx, method in enumerate(preferred_methods):
        vals = [cycle.get((model, method), np.nan) for model in models]
        axes[0].bar(
            x + (idx - (len(preferred_methods) - 1) / 2) * width,
            vals,
            width,
            label=method,
            color=COLORS[idx % len(COLORS)],
            edgecolor="black",
            linewidth=0.4,
        )
    axes[0].set_ylabel("Norm. Cycle")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=25, ha="right")
    axes[0].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    axes[0].legend(ncol=len(preferred_methods), loc="upper center", bbox_to_anchor=(0.5, 1.18))

    group_x = []
    group_labels = []
    for model_idx, model in enumerate(models):
        base = model_idx * (len(preferred_methods) + 1)
        for method_idx, method in enumerate(preferred_methods):
            group_x.append(base + method_idx)
            group_labels.append(method)
    group_x = np.array(group_x)
    bottoms = np.zeros(len(group_x))
    component_labels = ["Static", "Dram", "Buffer", "Core"]
    for comp_idx, component in enumerate(energy_components):
        vals = []
        for model in models:
            for method in preferred_methods:
                vals.append(component.get((model, method), 0.0))
        vals_np = np.array(vals)
        axes[1].bar(
            group_x,
            vals_np,
            bottom=bottoms,
            width=0.75,
            label=component_labels[comp_idx],
            color=COLORS[comp_idx % len(COLORS)],
            edgecolor="black",
            linewidth=0.3,
        )
        bottoms += vals_np
    axes[1].set_ylabel("Norm. Energy")
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xticks(group_x)
    axes[1].set_xticklabels(group_labels, rotation=90, fontsize=8)
    axes[1].grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    for model_idx, model in enumerate(models):
        center = model_idx * (len(preferred_methods) + 1) + (len(preferred_methods) - 1) / 2
        axes[1].text(center, -0.27, model, ha="center", va="top", rotation=25, transform=axes[1].get_xaxis_transform())

    fig.savefig(output_dir / "fig09_fig10_speedup_energy.pdf")
    plt.close(fig)


def plot_mse(output_dir: Path) -> None:
    w4a8_mse = np.array([
        [0.00633, 0.00355, 0.00956, 0.04170, 0.08214, 0.03137, 0.03125, 0.06620, 0.04944, 0.25129],
        [0.28481, 0.07083, 0.25910, 0.60854, 0.38643, 0.74272, 0.90071, 0.35392, 0.59873, 0.67430],
        [0.29603, 0.02461, 0.04861, 0.03437, 0.11316, 0.17400, 0.22700, 0.24992, 0.08383, 0.14047],
    ])
    clamp_mse = np.array([
        [0.02046, 0.01895, 0.03306, 0.05858, 0.13995, 0.04417, 0.04323, 0.08769, 0.14919, 0.40278],
        [0.50920, 0.19383, 0.59399, 0.78560, 0.71271, 0.98046, 1.24329, 0.69184, 0.78632, 1.18271],
        [1.02602, 0.12105, 0.23298, 0.13787, 0.31179, 0.48415, 0.53927, 0.61943, 0.30814, 0.50237],
    ])
    qwt_mse = np.array([
        [0.01307, 0.01598, 0.01695, 0.01816, 0.02003, 0.02199, 0.04214, 0.07353, 0.13625, 0.25384],
        [0.10024, 0.11540, 0.11509, 0.12607, 0.13607, 0.14980, 0.15550, 0.18162, 0.27910, 0.48540],
        [0.03932, 0.04805, 0.05805, 0.06247, 0.07247, 0.08247, 0.09983, 0.12466, 0.22359, 0.34875],
    ])
    x = np.arange(w4a8_mse.shape[1])
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200, constrained_layout=True)
    ax.plot(x, np.ones_like(x), color="#d43f3b", marker="o", label="Baseline (INT8)")
    for idx, label in [(0, "0.5B"), (2, "7B")]:
        ax.plot(x, clamp_mse[idx] / w4a8_mse[idx], color=COLORS[idx], marker="^", label=f"Sqz-{label}")
        ax.plot(x, qwt_mse[idx] / w4a8_mse[idx], color=COLORS[idx], marker="s", label=f"SqzAct-{label}")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in range(4, 23, 2)])
    ax.set_ylabel("Normalized MSE")
    ax.set_xlabel("Block in Qwen2.5")
    ax.set_ylim(0, 6)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(fontsize=7)
    fig.savefig(output_dir / "fig04_mse.pdf")
    plt.close(fig)


def plot_ratio_accuracy(output_dir: Path) -> None:
    loss_tensor = np.array([
        5.6788 - 5.4735, 5.6947 - 5.4735, 5.6944 - 5.4735,
        7.3952 - 6.8504, 7.4024 - 6.8504, 7.4724 - 6.8504,
        7.222 - 6.9749, 7.2125 - 6.9749, 7.2384 - 6.9749,
        10.9771 - 10.4449, 10.9851 - 10.4449, 11.0303 - 10.4449,
    ])
    ratio_tensor = np.array([0.2649, 0.3515, 0.4667, 0.1295, 0.222, 0.3577, 0.2696, 0.3519, 0.4603, 0.1220, 0.2062, 0.3320])
    x = np.concatenate([np.arange(3), np.arange(3) + 3.3, np.arange(3) + 7.1, np.arange(3) + 10.4])
    fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=200, constrained_layout=True)
    ax.bar(x, ratio_tensor, width=0.4, color=COLORS[0], edgecolor="black", linewidth=0.4, label="INT8")
    ax.bar(x, 1 - ratio_tensor, bottom=ratio_tensor, width=0.4, color=COLORS[1], edgecolor="black", linewidth=0.4, label="INT4")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel("Percentage")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in [32, 64, 128] * 4])
    ax2 = ax.twinx()
    for idx in range(4):
        sl = slice(idx * 3, idx * 3 + 3)
        ax2.plot(x[sl], loss_tensor[sl], color=COLORS[2], marker="^", label="Acc. Drop" if idx == 0 else None)
    ax2.set_ylabel("Acc. Drop")
    ax2.set_ylim(0.15, 0.65)
    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(handles + h2, labels + l2, loc="upper left", fontsize=7)
    fig.savefig(output_dir / "fig11_ratio_accuracy.pdf")
    plt.close(fig)


def plot_motivation_ratio(output_dir: Path) -> None:
    ratio_tensor = np.array([[0.025646, 0.503636, 0.470718], [0.072891, 0.633725, 0.293383], [0.181959, 0.596077, 0.221964]]).T
    labels = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B"]
    fig, ax = plt.subplots(figsize=(4.5, 2.4), dpi=200, constrained_layout=True)
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for idx, name in enumerate(["INT4", "INT6", "INT8"]):
        ax.barh(y, ratio_tensor[idx], left=left, height=0.45, color=COLORS[(idx + 1) % len(COLORS)], edgecolor="black", linewidth=0.4, label=name)
        left += ratio_tensor[idx]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Percentage")
    ax.legend(loc="lower right", fontsize=7)
    fig.savefig(output_dir / "motivation_ratio.pdf")
    plt.close(fig)


def plot_family_ratio(output_dir: Path, family: str) -> None:
    if family == "qwen":
        acc_drop = np.array([2239 - 13, 200, 4142 - 9, 1000, 16155 - 7, 400])
        ratio_binary = np.array([1, 0.001333, 1, 0.001263, 1, 0.000862])
        ratio_blocks = np.array([[0.025646, 0.503636, 0.470718], [0.072891, 0.633725, 0.293383], [0.181959, 0.596077, 0.221964]]).T
        labels = ["0.5B", "1.5B", "7B"]
        outfile = "qwen_ratio.pdf"
    else:
        acc_drop = np.array([57 - 8, 8.57 - 7.97, 725 - 6, 5.94 - 5.68, 1574 - 5, 5.32 - 5.09])
        ratio_binary = np.array([1, 0.000819, 1, 0.000508, 1, 0.000606])
        ratio_blocks = np.array([[0.038601, 0.485999, 0.475400], [0.085229, 0.559518, 0.355253], [0.120067, 0.591930, 0.288003]]).T
        labels = ["1.1B", "7B", "13B"]
        outfile = "llama_ratio.pdf"

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.6), dpi=200, constrained_layout=True)
    x = np.arange(6)
    axes[0].bar(x, 1 - ratio_binary, width=0.45, color=COLORS[0], edgecolor="black", linewidth=0.4, label="INT8")
    axes[0].bar(x, ratio_binary, bottom=1 - ratio_binary, width=0.45, color=COLORS[1], edgecolor="black", linewidth=0.4, label="INT4")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[0].set_ylim(0, 1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["W4A4", "W4A8"] * 3, rotation=45, ha="right", fontsize=8)
    ax2 = axes[0].twinx()
    for idx in range(3):
        sl = slice(idx * 2, idx * 2 + 2)
        ax2.plot(x[sl], acc_drop[sl], color=COLORS[2], marker="^", label="Acc. Drop" if idx == 0 else None)
    ax2.set_ylabel("Acc. Drop", fontsize=8)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="center right", fontsize=6)

    y = np.arange(3)
    bottom = np.zeros(3)
    for idx, name in enumerate(["INT4", "INT6", "INT8"]):
        axes[1].bar(y, ratio_blocks[idx], bottom=bottom, width=0.45, color=COLORS[(idx + 1) % len(COLORS)], edgecolor="black", linewidth=0.4, label=name)
        bottom += ratio_blocks[idx]
    axes[1].set_ylim(0, 1)
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].set_xticks(y)
    axes[1].set_xticklabels(labels)
    axes[1].legend(fontsize=6)
    fig.savefig(output_dir / outfile)
    if family == "qwen":
        fig.savefig(output_dir / "motivation_int4_vs_int8.pdf")
    plt.close(fig)


def parse_ratio_rows(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip().startswith("int4:"):
            continue
        matches = re.findall(r"\(\s*([\d.]+)%\)", line)
        if len(matches) >= 3:
            rows.append([float(x) for x in matches[:3]])
    if len(rows) < 12:
        raise RuntimeError(f"Expected at least 12 ratio rows in {path}, found {len(rows)}")
    return np.array(rows[-12:])


def plot_manwidth(output_dir: Path) -> None:
    tensor = parse_ratio_rows(ROOT / "llm-qwt" / "paperFigure" / "manwidthRatio" / "intRatio_qwt_wikitext.txt")
    models = ["Llama-1.1B", "Llama2-7B", "Llama3-8B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B"]
    original = tensor[::2].T
    sqzact = tensor[1::2].T
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=200, constrained_layout=True)
    width = 0.32
    for side, data, offset, hatch in [("Original", original, -0.18, "//"), ("SqzAct", sqzact, 0.18, "")]:
        bottom = np.zeros(len(models))
        for idx, label in enumerate(["INT4", "INT5-6", "INT7-8"]):
            ax.bar(x + offset, data[idx], width=width, bottom=bottom, color=COLORS[idx], edgecolor="black", linewidth=0.4, hatch=hatch, label=f"{label} {side}" if side == "Original" else None)
            bottom += data[idx]
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percentage")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.savefig(output_dir / "man_width_ratio_qwt_wikitext.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ae" / "figures")
    parser.add_argument("--summary-path", type=Path, default=ROOT / "ae" / "results" / "summary.md")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(args.summary_path)
    plot_performance(args.output_dir)
    plot_mse(args.output_dir)
    plot_ratio_accuracy(args.output_dir)
    plot_motivation_ratio(args.output_dir)
    plot_family_ratio(args.output_dir, "qwen")
    plot_family_ratio(args.output_dir, "llama")
    plot_manwidth(args.output_dir)
    (args.output_dir / "summary.md").write_text(args.summary_path.read_text())

    print(f"Wrote AE summary to {args.summary_path}")
    print(f"Wrote AE figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
