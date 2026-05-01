"""
敏感性分析：带宽 B 和延迟 D 对动态模型平均承载力的影响
"""

import copy
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from input.dynamic.run_params import FAILED_CASE_DIR_NAME, RESULTS_CSV_NAME, RESULTS_NPZ_NAME, SENSITIVITY_OUTPUT_DIR
from input.dynamic.sensitivity_grid import BASELINE_BMAX, BASELINE_TAU_MAX, BMAX_VALUES, SMOKE_B_COUNT, SMOKE_D_COUNT, TAU_MAX_VALUES
from functions.utils.parallel import run_process_pool
from functions.utils.io import save_grid, save_summary
from functions.core.optimization_dynamic import build_and_solve, load_network_data, set_hcgloble

matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']

Bmax_values = BMAX_VALUES
tau_max_values = TAU_MAX_VALUES

OUTPUT_DIR = str(SENSITIVITY_OUTPUT_DIR)
RESULTS_CSV = os.path.join(OUTPUT_DIR, RESULTS_CSV_NAME)
RESULTS_NPZ = os.path.join(OUTPUT_DIR, RESULTS_NPZ_NAME)
FAILED_CASE_DIR = os.path.join(OUTPUT_DIR, FAILED_CASE_DIR_NAME)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FAILED_CASE_DIR, exist_ok=True)


def solve_one(task: tuple[float, int]) -> dict:
    bmax_val, tau_max_val = task
    set_hcgloble(bmax_val, tau_max_val, quiet=True)
    ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs = load_network_data()

    DC_data_patched = copy.deepcopy(DC_data)
    for arc in arcs:
        DC_data_patched["Bmax"][arc] = bmax_val
    DC_data_patched["tau_max"] = np.array([tau_max_val] * len(K), dtype=int)
    D_new = int(np.max(DC_data_patched["tau_max"]))

    t0 = time.time()
    model, results = build_and_solve(
        "SOCP",
        ppc_0,
        T,
        N,
        E,
        num_gen,
        DC_data_patched,
        dc_bus_0,
        DC_at_bus,
        K,
        D_new,
        arcs,
        output_flag=0,
        quiet=True,
        save_failure_artifacts=False,
        failure_dir=FAILED_CASE_DIR,
    )
    elapsed = time.time() - t0

    if results is None:
        return {
            "bmax": bmax_val,
            "tau_max": tau_max_val,
            "avg_cap_kW": np.nan,
            "total_cap": np.nan,
            "solve_time": elapsed,
            "status": int(model.Status) if model else -1,
            "success": False,
            "socp_gap_max": np.nan,
            "socp_tight": False,
            "fail_log_path": None,
        }

    pdc_e = results["pdc_e"]
    total_capacity = float(sum(pdc_e[k, t].X for k in results["K"] for t in range(results["T"])))
    gap_metrics = results.get("socp_gap_metrics", {})
    return {
        "bmax": bmax_val,
        "tau_max": tau_max_val,
        "avg_cap_kW": total_capacity / results["T"],
        "total_cap": total_capacity,
        "solve_time": elapsed,
        "status": int(model.Status),
        "success": True,
        "socp_gap_max": float(gap_metrics.get("socp_gap_max", np.nan)),
        "socp_tight": bool(gap_metrics.get("socp_tight", False)),
        "fail_log_path": None,
    }


def _build_grid(df: pd.DataFrame, value_col: str, d_values, b_values) -> np.ndarray:
    pivot = df.pivot_table(values=value_col, index="tau_max", columns="bmax")
    return pivot.reindex(index=d_values, columns=b_values).to_numpy(dtype=float)


def run_sweep(
    max_workers_cap: int | None = None,
    smoke_test: bool = False,
    smoke_b_count: int = SMOKE_B_COUNT,
    smoke_d_count: int = SMOKE_D_COUNT,
):
    b_values = Bmax_values[:smoke_b_count] if smoke_test else Bmax_values
    d_values = tau_max_values[:smoke_d_count] if smoke_test else tau_max_values
    tasks = [(bmax, tau) for tau in d_values for bmax in b_values]

    cpu_workers = os.cpu_count() or 1
    worker_cap = max_workers_cap if max_workers_cap is not None else cpu_workers
    max_workers = max(1, min(cpu_workers, worker_cap, len(tasks)))
    records = []

    def _on_outcome(outcome):
        bmax_val, tau_max_val = tasks[outcome.index]
        if outcome.error is not None:
            record = {
                "bmax": bmax_val,
                "tau_max": tau_max_val,
                "avg_cap_kW": np.nan,
                "total_cap": np.nan,
                "solve_time": np.nan,
                "status": "ERROR",
                "success": False,
                "socp_gap_max": np.nan,
                "socp_tight": False,
                "fail_log_path": None,
            }
            tqdm.write(f"[ERR] B={bmax_val}, D={tau_max_val} | {outcome.error}")
        else:
            record = outcome.result
            if record["success"]:
                tight_state = "tight" if record["socp_tight"] else "loose"
                tqdm.write(
                    f"[OK] B={bmax_val}, D={tau_max_val} | "
                    f"total_cap={record['total_cap']:.2f}, avg_cap={record['avg_cap_kW']:.2f} | "
                    f"gap={record['socp_gap_max']:.2e} {tight_state} | t={record['solve_time']:.1f}s"
                )
            else:
                tqdm.write(
                    f"[FAIL] B={bmax_val}, D={tau_max_val} | "
                    f"status={record['status']} | t={record['solve_time']:.1f}s"
                )
        records.append(record)

    run_process_pool(
        tasks=tasks,
        worker=solve_one,
        max_workers=max_workers,
        progress_desc="Dynamic 灵敏度求解进度",
        unit="组合",
        on_outcome=_on_outcome,
    )

    df = pd.DataFrame(records).sort_values(["tau_max", "bmax"]).reset_index(drop=True)
    save_summary(df.to_dict("records"), OUTPUT_DIR, filename=os.path.basename(RESULTS_CSV))
    save_grid(
        OUTPUT_DIR,
        filename=os.path.basename(RESULTS_NPZ),
        bmax_values=np.array(b_values, dtype=float),
        tau_max_values=np.array(d_values, dtype=int),
        avg_cap_grid=_build_grid(df, "avg_cap_kW", d_values, b_values),
        total_cap_grid=_build_grid(df, "total_cap", d_values, b_values),
        solve_time_grid=_build_grid(df, "solve_time", d_values, b_values),
        socp_gap_max_grid=_build_grid(df, "socp_gap_max", d_values, b_values),
        socp_tight_grid=_build_grid(df, "socp_tight", d_values, b_values).astype(float),
    )
    tqdm.write(f"\n[DONE] 全部 {len(tasks)} 组求解完成，结果保存在 {RESULTS_CSV}")


def plot_results():
    df = pd.read_csv(RESULTS_CSV)
    print(f"[VIZ] 读取 {len(df)} 条记录")

    fig, ax = plt.subplots(figsize=(10, 6))
    for tau_val in sorted(df["tau_max"].unique()):
        sub = df[df["tau_max"] == tau_val].sort_values("bmax")
        ax.plot(sub["bmax"], sub["avg_cap_kW"], marker="o", ms=6, lw=2, label=f"D = {tau_val}")
    ax.set_xlabel("Bmax (job/period)", fontsize=12)
    ax.set_ylabel("avg_cap (kW/period)", fontsize=12)
    ax.set_title("平均每时段承载功率随迁移带宽 Bmax 的变化", fontsize=14)
    ax.legend(fontsize=10, title="最大延迟 D")
    ax.grid(alpha=0.3)
    path = f"{OUTPUT_DIR}/avg_cap_vs_Bmax.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for bmax_val in sorted(df["bmax"].unique()):
        sub = df[df["bmax"] == bmax_val].sort_values("tau_max")
        ax.plot(sub["tau_max"], sub["avg_cap_kW"], marker="s", ms=6, lw=2, label=f"B = {int(bmax_val)}")
    ax.set_xlabel("tau_max (D)", fontsize=12)
    ax.set_ylabel("avg_cap (kW/period)", fontsize=12)
    ax.set_title("平均每时段承载功率随最大延迟 D 的变化", fontsize=14)
    ax.legend(fontsize=9, title="带宽 Bmax", ncol=2)
    ax.set_xticks(sorted(df["tau_max"].unique()))
    ax.grid(alpha=0.3)
    path = f"{OUTPUT_DIR}/avg_cap_vs_D.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    pivot = df.pivot_table(values="avg_cap_kW", index="tau_max", columns="bmax")
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="avg_cap (kW/period)")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([int(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([int(i) for i in pivot.index])
    ax.set_xlabel("Bmax (job/period)", fontsize=12)
    ax.set_ylabel("tau_max (D)", fontsize=12)
    ax.set_title("平均每时段承载功率敏感性热力图", fontsize=14)
    mean_val = pivot.values[~np.isnan(pivot.values)].mean()
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8, color="black" if val > mean_val else "white")
    fig.tight_layout()
    path = f"{OUTPUT_DIR}/avg_cap_heatmap.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    pivot_t = df.pivot_table(values="solve_time", index="tau_max", columns="bmax")
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot_t.values, aspect="auto", origin="lower", cmap="Blues")
    plt.colorbar(im, ax=ax, label="求解时间 (s)")
    ax.set_xticks(range(len(pivot_t.columns)))
    ax.set_xticklabels([int(c) for c in pivot_t.columns])
    ax.set_yticks(range(len(pivot_t.index)))
    ax.set_yticklabels([int(i) for i in pivot_t.index])
    ax.set_xlabel("Bmax (job/period)", fontsize=12)
    ax.set_ylabel("tau_max (D)", fontsize=12)
    ax.set_title("求解时间 (秒) 热力图", fontsize=14)
    for i in range(len(pivot_t.index)):
        for j in range(len(pivot_t.columns)):
            val = pivot_t.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    path = f"{OUTPUT_DIR}/solve_time_heatmap.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    if "total_cap" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        for tau_val in sorted(df["tau_max"].unique()):
            sub = df[df["tau_max"] == tau_val].sort_values("bmax")
            ax.plot(sub["bmax"], sub["total_cap"], marker="o", ms=6, lw=2, label=f"D = {tau_val}")
        ax.set_xlabel("Bmax (job/period)", fontsize=12)
        ax.set_ylabel("全天总承载量 Total Capacity", fontsize=12)
        ax.set_title("全天总承载量随迁移带宽 Bmax 的变化", fontsize=14)
        ax.legend(fontsize=10, title="最大延迟 D")
        ax.grid(alpha=0.3)
        path = f"{OUTPUT_DIR}/total_cap_vs_Bmax.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        for bmax_val in sorted(df["bmax"].unique()):
            sub = df[df["bmax"] == bmax_val].sort_values("tau_max")
            ax.plot(sub["tau_max"], sub["total_cap"], marker="s", ms=6, lw=2, label=f"B = {int(bmax_val)}")
        ax.set_xlabel("tau_max (D)", fontsize=12)
        ax.set_ylabel("全天总承载量 Total Capacity", fontsize=12)
        ax.set_title("全天总承载量随最大延迟 D 的变化", fontsize=14)
        ax.legend(fontsize=9, title="带宽 Bmax", ncol=2)
        ax.set_xticks(sorted(df["tau_max"].unique()))
        ax.grid(alpha=0.3)
        path = f"{OUTPUT_DIR}/total_cap_vs_D.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        pivot_cap = df.pivot_table(values="total_cap", index="tau_max", columns="bmax")
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(pivot_cap.values, aspect="auto", origin="lower", cmap="YlGnBu")
        plt.colorbar(im, ax=ax, label="全天总承载量")
        ax.set_xticks(range(len(pivot_cap.columns)))
        ax.set_xticklabels([int(c) for c in pivot_cap.columns])
        ax.set_yticks(range(len(pivot_cap.index)))
        ax.set_yticklabels([int(i) for i in pivot_cap.index])
        ax.set_xlabel("Bmax (job/period)", fontsize=12)
        ax.set_ylabel("tau_max (D)", fontsize=12)
        ax.set_title("全天总承载量敏感性热力图", fontsize=14)
        mean_val = pivot_cap.values[~np.isnan(pivot_cap.values)].mean()
        for i in range(len(pivot_cap.index)):
            for j in range(len(pivot_cap.columns)):
                val = pivot_cap.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8, color="black" if val > mean_val else "white")
        fig.tight_layout()
        path = f"{OUTPUT_DIR}/total_cap_heatmap.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def print_summary():
    df = pd.read_csv(RESULTS_CSV)
    print("\n" + "=" * 70)
    print("敏感性分析汇总（平均每时段承载功率）")
    print("=" * 70)

    baseline = df[(df["bmax"] == BASELINE_BMAX) & (df["tau_max"] == BASELINE_TAU_MAX)]
    avg_base = baseline["avg_cap_kW"].values[0] if not baseline.empty else None
    if avg_base is not None:
        print(f"\n  基线（Bmax={BASELINE_BMAX}, D={BASELINE_TAU_MAX}）: avg_cap = {avg_base:.2f} kW/period")
    else:
        print(f"\n  基线（Bmax={BASELINE_BMAX}, D={BASELINE_TAU_MAX}）: 未找到")

    valid = df[df["success"] & df["avg_cap_kW"].notna()]
    infeasible = df[~df["success"] | df["avg_cap_kW"].isna()]
    print(f"\n  可行解: {len(valid)}/{len(df)} 组")
    print(f"  不可行/异常: {len(infeasible)} 组")
    print(f"  松弛紧的组合数: {int(valid['socp_tight'].sum())}")

    if valid.empty:
        print("=" * 70)
        return

    best = valid.loc[valid["avg_cap_kW"].idxmax()]
    worst = valid.loc[valid["avg_cap_kW"].idxmin()]
    print(f"\n  最大 avg_cap: {best['avg_cap_kW']:.2f} kW/period (Bmax={int(best['bmax'])}, D={int(best['tau_max'])})")
    print(f"  最小 avg_cap: {worst['avg_cap_kW']:.2f} kW/period (Bmax={int(worst['bmax'])}, D={int(worst['tau_max'])})")

    if avg_base is not None:
        print("\n  相对基线的变化范围:")
        print(f"    最大提升: +{(best['avg_cap_kW'] - avg_base) / avg_base * 100:.2f}%")
        print(f"    最大下降: {(worst['avg_cap_kW'] - avg_base) / avg_base * 100:.2f}%")

    print(f"\n  总求解时间: {valid['solve_time'].sum():.0f}s ({valid['solve_time'].sum() / 60:.1f} min)")
    print(f"  平均每次: {valid['solve_time'].mean():.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    run_sweep()
    plot_results()
    print_summary()
