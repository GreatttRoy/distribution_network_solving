"""Multi-scenario generation for SCOP_HC."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_CSV = PROJECT_ROOT / "input" / "scenarios.csv"
SCENARIO_ID_PATTERN = re.compile(r"_场景(\d+)$")
DEFAULT_TIMESTEPS = 96
DEFAULT_SCENARIOS_PER_SOURCE = 5
CSV_SKIP_ROWS = 1
DC0_BASE_NAME = "智良站10kV备用线528"
DC1_BASE_NAME = "云航站10kVF11线"
WIND_BASE_NAME = "海湾石风电场"
PV_BASE_NAME = "九岗光伏电站"
WIND_SCALE = 0.01
PV_SCALE = 0.01


@dataclass(frozen=True)
class ScenarioData:
    name: str
    tsim: int
    dc0_lambda: np.ndarray
    dc1_lambda: np.ndarray
    wind_18: np.ndarray
    pv_25: np.ndarray

    def to_case_overrides(self) -> dict:
        return {
            "name": self.name,
            "tsim": self.tsim,
            "dc0_lambda": self.dc0_lambda,
            "dc1_lambda": self.dc1_lambda,
            "wind_18": self.wind_18,
            "pv_25": self.pv_25,
        }


def _scenario_column(base_name: str, scenario_id: int) -> str:
    return f"{base_name}_场景{scenario_id}"


def _extract_scenario_id(column_name: str) -> str:
    match = SCENARIO_ID_PATTERN.search(column_name)
    if match is None:
        raise ValueError(f"列名不符合 *_场景N 规范: {column_name}")
    return match.group(1)


def _scenario_tag(dc0_col: str, dc1_col: str, wind_col: str, pv_col: str) -> str:
    return "场景" + "".join(
        (
            _extract_scenario_id(dc0_col),
            _extract_scenario_id(dc1_col),
            _extract_scenario_id(wind_col),
            _extract_scenario_id(pv_col),
        )
    )


def load_scenario_dataframe(csv_path: Path = SCENARIO_CSV, skip_rows: int = CSV_SKIP_ROWS) -> pd.DataFrame:
    df_full = pd.read_csv(csv_path)
    if skip_rows <= 0:
        return df_full
    return df_full.iloc[skip_rows:].reset_index(drop=True)


def _get_series(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        raise KeyError(f"CSV中不存在列: {column}")
    return df[column].astype(float).to_numpy()


def _validate_length(values: np.ndarray, tsim: int, column_name: str) -> None:
    if len(values) != tsim:
        raise ValueError(f"列 {column_name} 长度={len(values)}，与 Tsim={tsim} 不一致")


def _build_hc_scenario(
    df: pd.DataFrame,
    tsim: int,
    dc0_col: str,
    dc1_col: str,
    wind_col: str,
    pv_col: str,
) -> ScenarioData:
    dc0 = _get_series(df, dc0_col)
    dc1 = _get_series(df, dc1_col)
    wind = np.abs(_get_series(df, wind_col)) * WIND_SCALE
    pv = np.abs(_get_series(df, pv_col)) * PV_SCALE

    _validate_length(dc0, tsim, dc0_col)
    _validate_length(dc1, tsim, dc1_col)
    _validate_length(wind, tsim, wind_col)
    _validate_length(pv, tsim, pv_col)

    return ScenarioData(
        name=_scenario_tag(dc0_col, dc1_col, wind_col, pv_col),
        tsim=tsim,
        dc0_lambda=dc0,
        dc1_lambda=dc1,
        wind_18=wind,
        pv_25=pv,
    )


def build_hc_scenarios(
    scenarios_per_source: int = DEFAULT_SCENARIOS_PER_SOURCE,
    *,
    csv_path: Path = SCENARIO_CSV,
    tsim: int = DEFAULT_TIMESTEPS,
) -> List[ScenarioData]:
    df = load_scenario_dataframe(csv_path, CSV_SKIP_ROWS)
    scenario_ids = range(1, scenarios_per_source + 1)
    scenarios: List[ScenarioData] = []

    for dc0_sid, dc1_sid, wind_sid, pv_sid in product(scenario_ids, repeat=4):
        dc0_col = _scenario_column(DC0_BASE_NAME, dc0_sid)
        dc1_col = _scenario_column(DC1_BASE_NAME, dc1_sid)
        wind_col = _scenario_column(WIND_BASE_NAME, wind_sid)
        pv_col = _scenario_column(PV_BASE_NAME, pv_sid)
        scenarios.append(
            _build_hc_scenario(
                df=df,
                tsim=tsim,
                dc0_col=dc0_col,
                dc1_col=dc1_col,
                wind_col=wind_col,
                pv_col=pv_col,
            )
        )

    return scenarios
