#!/usr/bin/env python3
"""Summarize SqzAct CASES AE logs and simulator outputs."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    ("TinyLlama-1.1B-Chat-v1.0", "LLaMa-1.1B"),
    ("llama-2-7b-hf", "LLaMa2-7B"),
    ("Meta-Llama-3-8B", "LLaMa3-8B"),
    ("Qwen2.5-0.5B", "Qwen2.5-0.5B"),
    ("Qwen2.5-1.5B", "Qwen2.5-1.5B"),
    ("Qwen2.5-7B", "Qwen2.5-7B"),
]

DATASETS = [("wikitext", "WikiText-2"), ("c4", "C4")]

REQUIRED_FILES = [
    "cases26-paper195.pdf",
    "Call for Artifacts - CASES - Embedded Systems Week.mhtml",
    "README",
    "README.md",
    "INSTALL.md",
    "INSTALL",
    "REQUIREMENTS.md",
    "REQUIREMENTS",
    "RUNTIME.md",
    "STATUS.md",
    "STATUS",
    "LICENSE",
    "llm-qwt/mycode/llm.py",
    "llm-qwt/mycode/lm_eval_llm.py",
    "mant_algo/mant/entry.py",
    "simulator/run.py",
    "simulator/results/my_res.csv",
    "simulator/results/systolic_array_synth.csv",
    "ae/reproduce_all.sh",
    "ae/visualize_all.sh",
    "ae/ae_resource_estimate.py",
    "ae/ae_visualize.py",
]


def read_text(path: Path) -> str:
    return path.read_text(errors="replace")


def first_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, flags=re.MULTILINE)
    return float(m.group(1)) if m else None


def last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    return float(matches[-1]) if matches else None


def min_float(pattern: str, text: str) -> float | None:
    matches = [float(x) for x in re.findall(pattern, text, flags=re.MULTILINE)]
    return min(matches) if matches else None


def fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    if abs(value) >= 1e4:
        return f"{value:.2e}"
    return f"{value:.2f}"


def parse_per_channel(model: str, dataset: str) -> dict[str, float]:
    path = ROOT / "llm-qwt" / "log_per_channel" / model / "ppl.txt"
    if not path.exists():
        return {}
    text = read_text(path)
    if dataset == "wikitext":
        block = text.split("============== C4", 1)[0]
    else:
        parts = text.split("============== C4", 1)
        block = parts[1] if len(parts) == 2 else ""
    return {
        "FP16": first_float(r"base PPL:\s*([0-9.eE+-]+)", block),
        "W4A8-old": first_float(r"quant PPL:\s*([0-9.eE+-]+)", block),
        "Sqz-old": first_float(r"clamp PPL:\s*([0-9.eE+-]+)", block),
        "SqzAct-old": first_float(r"clp qwt PPL:\s*([0-9.eE+-]+)", block),
    }


def parse_final_sqzact(model: str, dataset: str) -> dict[str, float]:
    path = ROOT / "llm-qwt" / "log" / model / f"ppl_{dataset}.txt"
    if not path.exists():
        return {}
    text = read_text(path)
    qwt64 = last_float(r"clp qwt PPL CBS=64:\s*([0-9.eE+-]+)", text)
    return {
        "FP16": last_float(r"base PPL:\s*([0-9.eE+-]+)", text),
        "Sqz": first_float(r"clamp PPL(?: CBS=\d+)?:\s*([0-9.eE+-]+)", text),
        "SqzAct": qwt64 if qwt64 is not None else last_float(r"clp qwt PPL(?: CBS=\d+)?:\s*([0-9.eE+-]+)", text),
        "SqzAct-FT": min_float(rf"trd {re.escape(dataset)} PPL:\s*([0-9.eE+-]+)", text),
    }


def parse_mant_baselines(model: str, dataset: str) -> dict[str, float]:
    path = ROOT / "mant_algo" / "log" / model / "ppl.txt"
    if not path.exists():
        return {}
    entries: list[tuple[float, str, str, str, str]] = []
    for line in read_text(path).splitlines():
        m = re.search(
            r">>>\s*([0-9.eE+-]+)\s*<<<\s*(\w+)\s+(\w+)\s+(w[-0-9a-z]+)\s*([-0-9]*)",
            line,
        )
        if m:
            entries.append((float(m.group(1)), m.group(2), m.group(3), m.group(4), m.group(5)))

    def choose(mode: str) -> float | None:
        matches = [
            value
            for value, ds, md, bitwidth, group in entries
            if ds == dataset and md == mode and bitwidth == "w4a8k16v16" and group == "128"
        ]
        if not matches:
            matches = [
                value
                for value, ds, md, bitwidth, _group in entries
                if ds == dataset and md == mode and bitwidth == "w4a8k16v16"
            ]
        return matches[-1] if matches else None

    return {"W4A8": choose("int"), "MANT": choose("giant"), "OliVe": choose("olive")}


def parse_olive(model: str, dataset: str) -> dict[str, float]:
    path = ROOT / "mant_algo" / "log-olive" / model / "ppl.txt"
    if not path.exists():
        return {}
    values = []
    for line in read_text(path).splitlines():
        m = re.search(
            r">>>\s*([0-9.eE+-]+)\s*<<<\s*(\w+)\s+olive\s+w4a8k16v16\s+-1",
            line,
        )
        if m and m.group(2) == dataset:
            values.append(float(m.group(1)))
    return {"OliVe": values[-1] if values else None}


def table_iii_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, dataset_label in DATASETS:
        for model, model_label in MODELS:
            vals: dict[str, float | None] = {}
            vals.update(parse_per_channel(model, dataset))
            vals.update({k: v for k, v in parse_mant_baselines(model, dataset).items() if v is not None})
            vals.update({k: v for k, v in parse_olive(model, dataset).items() if v is not None})
            vals.update({k: v for k, v in parse_final_sqzact(model, dataset).items() if v is not None})
            rows.append(
                [
                    dataset_label,
                    model_label,
                    fmt(vals.get("FP16")),
                    fmt(vals.get("W4A8")),
                    fmt(vals.get("OliVe")),
                    fmt(vals.get("MANT")),
                    fmt(vals.get("Sqz")),
                    fmt(vals.get("SqzAct")),
                    fmt(vals.get("SqzAct-FT")),
                ]
            )
    return rows


def expand_values(header: list[str], methods: list[str], values: list[str]) -> dict[tuple[str, str], float]:
    result: dict[tuple[str, str], float] = {}
    current_model = ""
    for idx in range(1, max(len(header), len(methods), len(values))):
        if idx < len(header) and header[idx].strip():
            current_model = header[idx].strip()
        method = methods[idx].strip() if idx < len(methods) else ""
        value_raw = values[idx].strip() if idx < len(values) else ""
        if not current_model or not method or not value_raw:
            continue
        try:
            result[(current_model, method)] = float(value_raw)
        except ValueError:
            continue
    return result


def parse_simulator() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    path = ROOT / "simulator" / "results" / "my_res.csv"
    rows = list(csv.reader(path.open(newline="")))
    time_blocks = []
    energy_blocks = []

    for idx in range(2, len(rows)):
        if rows[idx] and rows[idx][0].strip() == "Time":
            time_blocks.append(expand_values(rows[idx - 2], rows[idx - 1], rows[idx]))
        if rows[idx] and rows[idx][0].strip() == "Static" and idx + 3 < len(rows):
            labels = [rows[idx + off][0].strip() for off in range(4)]
            if labels == ["Static", "Dram", "Buffer", "Core"]:
                components = [expand_values(rows[idx - 2], rows[idx - 1], rows[idx + off]) for off in range(4)]
                energy_blocks.append(components)

    final_time = time_blocks[-1] if time_blocks else {}
    final_energy = energy_blocks[-1] if energy_blocks else []

    cycle = {
        method: value
        for (model, method), value in final_time.items()
        if model == "Geomean"
    }
    energy: dict[str, float] = {}
    if final_energy:
        methods = {method for component in final_energy for model, method in component if model == "Geomean"}
        for method in methods:
            energy[method] = sum(component.get(("Geomean", method), 0.0) for component in final_energy)

    if "Squeeze" in cycle and "SqzAct" not in cycle:
        cycle["SqzAct"] = cycle.pop("Squeeze")
    if "Squeeze" in energy and "SqzAct" not in energy:
        energy["SqzAct"] = energy.pop("Squeeze")

    sqz_key = "SqzAct"
    claims = {}
    if sqz_key in cycle and cycle[sqz_key] > 0:
        claims["SqzAct speedup vs MANT"] = 1.0 / cycle[sqz_key]
    if sqz_key in energy:
        claims["SqzAct energy reduction vs MANT"] = 1.0 - energy[sqz_key]
    return cycle, energy, claims


def parse_synth_rows() -> list[list[str]]:
    path = ROOT / "simulator" / "results" / "systolic_array_synth.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    out = []
    for row in rows:
        out.append(
            [
                row.get("hw", ""),
                row.get("Leakage Power (nW)", "").strip(),
                row.get("Dynamic Power (nW)", "").strip(),
                row.get("Total Power (nW)", "").strip(),
            ]
        )
    return out


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    print(" | ".join(h.ljust(widths[idx]) for idx, h in enumerate(headers)))
    print("-|-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))))


def check_required() -> list[str]:
    return [rel for rel in REQUIRED_FILES if not (ROOT / rel).exists()]


def run(check: bool, hardware_only: bool) -> int:
    missing = check_required()
    if missing:
        print("Missing required files:")
        for rel in missing:
            print(f"  - {rel}")
        return 1

    if not hardware_only:
        print("Table III log-derived PPL summary")
        print_table(
            ["Dataset", "Model", "FP16", "W4A8", "OliVe", "MANT", "Sqz", "SqzAct", "SqzAct-FT"],
            table_iii_rows(),
        )
        print()

    cycle, energy, claims = parse_simulator()
    print("Simulator geomean normalized cycle")
    print_table(["Method", "Norm. cycle"], [[k, f"{v:.4f}"] for k, v in sorted(cycle.items())])
    print()
    print("Simulator geomean normalized energy")
    print_table(["Method", "Norm. energy"], [[k, f"{v:.4f}"] for k, v in sorted(energy.items())])
    print()
    if claims:
        print("Derived geomean checks")
        for key, value in claims.items():
            if "reduction" in key:
                print(f"- {key}: {value * 100:.1f}%")
            else:
                print(f"- {key}: {value:.2f}x")
        print()

    print("Synthesis power sanity rows")
    print_table(["HW", "Leakage nW", "Dynamic nW", "Total nW"], parse_synth_rows())
    print()

    if check:
        parsed_rows = table_iii_rows()
        non_na = sum(cell != "NA" for row in parsed_rows for cell in row[2:])
        if non_na < 60:
            print(f"Smoke check: FAIL, parsed only {non_na} metric cells")
            return 1
        if not cycle or not energy:
            print("Smoke check: FAIL, simulator summaries were empty")
            return 1
        print("Smoke check: PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if required files or parsed metrics are missing")
    parser.add_argument("--hardware-only", action="store_true", help="only summarize simulator outputs")
    args = parser.parse_args()
    return run(args.check, args.hardware_only)


if __name__ == "__main__":
    sys.exit(main())
