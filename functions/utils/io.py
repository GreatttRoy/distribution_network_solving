"""Compact result persistence for SCOP_HC sensitivity sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SUMMARY_FILENAME = "summary.csv"
GRID_FILENAME = "results_grid.npz"


def ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_summary(records: Iterable[dict], output_dir: str | Path, filename: str = SUMMARY_FILENAME) -> Path:
    output_path = ensure_output_dir(output_dir) / filename
    df = pd.DataFrame(list(records))
    df.to_csv(output_path, index=False)
    return output_path


def save_grid(output_dir: str | Path, filename: str = GRID_FILENAME, **arrays) -> Path:
    output_path = ensure_output_dir(output_dir) / filename
    np.savez_compressed(output_path, **arrays)
    return output_path
