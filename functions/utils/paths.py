"""Path helpers for SCOP_HC restructured layout."""

from __future__ import annotations

from pathlib import Path


SCOP_ROOT = Path(__file__).resolve().parents[2]


def stable_run_output_dir() -> Path:
    return SCOP_ROOT / "output" / "stable" / "run"


def dynamic_run_output_dir() -> Path:
    return SCOP_ROOT / "output" / "dynamic" / "run"


def stable_sensitivity_output_dir() -> Path:
    return SCOP_ROOT / "output" / "stable" / "sensitivity"


def dynamic_sensitivity_output_dir() -> Path:
    return SCOP_ROOT / "output" / "dynamic" / "sensitivity"
