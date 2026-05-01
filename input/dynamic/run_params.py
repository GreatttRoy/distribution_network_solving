"""Dynamic run/sensitivity paths and defaults."""

from pathlib import Path

SCOP_ROOT = Path(__file__).resolve().parents[2]

RUN_OUTPUT_DIR = SCOP_ROOT / "output" / "dynamic" / "run"
SENSITIVITY_OUTPUT_DIR = SCOP_ROOT / "output" / "dynamic" / "sensitivity"

RESULTS_CSV_NAME = "sensitivity_dynamic_results.csv"
RESULTS_NPZ_NAME = "results_grid.npz"
FAILED_CASE_DIR_NAME = "failed_cases"
DEFAULT_HC_KW = 1143.0
