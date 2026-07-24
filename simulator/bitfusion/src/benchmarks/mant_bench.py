"""MANT LLM benchmark profiles used by simulator/run.py.

The base simulator mode ignores the optional per-layer int8_ratio field, so the
shared LLM profiles are sufficient for the MANT hardware sweep.
"""

from bitfusion.src.benchmarks.base_bench import *  # noqa: F401,F403

