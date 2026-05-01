"""Dynamic multi-scenario workflow for SCOP_HC (parallel version)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from functions.core.optimization_dynamic import build_and_solve, load_network_data, save_results
from functions.core.scenario_generator import build_hc_scenarios
from functions.utils.io import save_summary
from functions.utils.parallel import run_process_pool, TaskOutcome

OUTPUT_ROOT = Path(__file__).resolve().parent / "output" / "dynamic" / "multi_scenario"
SUMMARY_NAME = "summary.csv"
STABLE_MULTI_HC_MAP = Path(__file__).resolve().parent / "output" / "stable" / "multi_scenario" / "hc_map.npz"
STABLE_MULTI_SUMMARY = Path(__file__).resolve().parent / "output" / "stable" / "multi_scenario" / SUMMARY_NAME


def _load_hc_map() -> dict[str, float]:
    """Load scenario_name -> hc_kW mapping, preferring NPZ over CSV."""
    hc_map = {}

    # 优先读取 NPZ
    if STABLE_MULTI_HC_MAP.exists():
        try:
            with np.load(STABLE_MULTI_HC_MAP, allow_pickle=True) as bundle:
                for key in bundle.files:
                    hc_map[key] = float(bundle[key])
            return hc_map
        except Exception:
            pass

    # 回退到 CSV
    if STABLE_MULTI_SUMMARY.exists():
        try:
            df = pd.read_csv(STABLE_MULTI_SUMMARY)
            if "scenario_name" in df.columns and "hc_kW" in df.columns:
                for _, row in df.iterrows():
                    if row.get("success", True) and not pd.isna(row["hc_kW"]):
                        hc_map[str(row["scenario_name"])] = float(row["hc_kW"])
        except Exception:
            pass

    return hc_map


def _solve_one_dynamic(task: tuple[int, str, dict, float | None]) -> dict:
    """Worker function for dynamic multi-scenario."""
    idx, scenario_name, case_overrides, hc_value = task
    output_dir = OUTPUT_ROOT / f"scenario_{scenario_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        # 设置全局 hc 约束（如果提供了 hc_value）
        if hc_value is not None and not np.isnan(hc_value):
            from functions.core import optimization_dynamic as _dynamic_mod
            _dynamic_mod.hcgloble = hc_value
            _dynamic_mod.hcgloble_override = hc_value

        ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs = load_network_data(scenario=case_overrides)
        model, results = build_and_solve(
            "SOCP",
            ppc_0,
            T,
            N,
            E,
            num_gen,
            DC_data,
            dc_bus_0,
            DC_at_bus,
            K,
            D,
            arcs,
            scenario=case_overrides,
            output_flag=0,
            quiet=True,
            save_failure_artifacts=False,
        )
        elapsed = time.time() - t0

        if results is None:
            return {
                "scenario_name": scenario_name,
                "status": int(model.Status) if model is not None else -1,
                "success": False,
                "avg_cap_kW": np.nan,
                "total_cap_kW": np.nan,
                "solve_time": elapsed,
                "hc_kW": hc_value,
                "output_dir": str(output_dir),
            }

        save_results(results, "SOCP", output_dir=str(output_dir), debug_csv=False)
        total_capacity = float(sum(results["pdc_e"][k, t].X for k in results["K"] for t in range(results["T"])))
        avg_capacity = total_capacity / T if T > 0 else np.nan

        return {
            "scenario_name": scenario_name,
            "status": int(model.Status),
            "success": True,
            "avg_cap_kW": avg_capacity,
            "total_cap_kW": total_capacity,
            "solve_time": elapsed,
            "hc_kW": hc_value,
            "output_dir": str(output_dir),
        }
    except Exception as exc:
        elapsed = time.time() - t0
        return {
            "scenario_name": scenario_name,
            "status": -1,
            "success": False,
            "avg_cap_kW": np.nan,
            "total_cap_kW": np.nan,
            "solve_time": elapsed,
            "hc_kW": hc_value,
            "output_dir": str(output_dir),
            "error": str(exc),
        }


def run_multi_scenario(
    scenarios_per_source: int = 5,
    limit: int | None = None,
    max_workers_cap: int | None = None,
    smoke_test: bool = False,
) -> Path:
    """
    并行运行动态多场景分析。

    Args:
        scenarios_per_source: 每类源的场景数
        limit: 限制总场景数（用于测试）
        max_workers_cap: 最大并行进程数
        smoke_test: 是否运行 smoke 测试（自动限制场景数）

    Returns:
        summary_path
    """
    scenarios = build_hc_scenarios(scenarios_per_source=scenarios_per_source)

    if smoke_test:
        limit = min(limit or 2, 2)

    if limit is not None:
        scenarios = scenarios[:limit]

    hc_map = _load_hc_map()
    tasks = [
        (i, s.name, s.to_case_overrides(), hc_map.get(s.name))
        for i, s in enumerate(scenarios)
    ]

    cpu_workers = os.cpu_count() or 1
    worker_cap = max_workers_cap if max_workers_cap is not None else cpu_workers
    max_workers = max(1, min(cpu_workers, worker_cap, len(tasks)))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []

    def _on_outcome(outcome: TaskOutcome):
        scenario_name = tasks[outcome.index][1]
        hc_value = tasks[outcome.index][3]
        if outcome.error is not None:
            record = {
                "scenario_name": scenario_name,
                "status": -1,
                "success": False,
                "avg_cap_kW": np.nan,
                "total_cap_kW": np.nan,
                "solve_time": np.nan,
                "hc_kW": hc_value,
                "output_dir": str(OUTPUT_ROOT / f"scenario_{scenario_name}"),
                "error": str(outcome.error),
            }
            tqdm.write(f"[ERR] {scenario_name} | {outcome.error}")
        else:
            record = outcome.result
            if record["success"]:
                tqdm.write(
                    f"[OK] {scenario_name} | avg={record['avg_cap_kW']:.2f} kW/period | "
                    f"total={record['total_cap_kW']:.2f} kW | t={record['solve_time']:.1f}s"
                )
            else:
                tqdm.write(
                    f"[FAIL] {scenario_name} | status={record['status']} | t={record['solve_time']:.1f}s"
                )
        records.append(record)

    run_process_pool(
        tasks=tasks,
        worker=_solve_one_dynamic,
        max_workers=max_workers,
        progress_desc="动态多场景求解进度",
        unit="场景",
        on_outcome=_on_outcome,
    )

    summary_path = save_summary(records, OUTPUT_ROOT, filename=SUMMARY_NAME)

    success_count = sum(1 for r in records if r.get("success"))
    print(f"\n[DONE] 动态多场景完成: {success_count}/{len(records)} 成功")
    print(f"      汇总表: {summary_path}")

    return summary_path


if __name__ == "__main__":
    run_multi_scenario()
