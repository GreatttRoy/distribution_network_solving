"""Dynamic workflow input source for stable sensitivity results."""

from pathlib import Path

from functions.utils.paths import stable_sensitivity_output_dir
from input.dynamic.run_params import DEFAULT_HC_KW


def stable_sensitivity_csv_path() -> Path:
    return stable_sensitivity_output_dir() / "sensitivity_results.csv"


def default_hc_kw() -> float:
    return float(DEFAULT_HC_KW)
