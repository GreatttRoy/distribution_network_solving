import argparse
from typing import Any, Dict, Optional

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from input.shared.case33_8 import case33

DEFAULT_DYNAMIC_HC_KW = 1143.0


def load_network_data(scenario: Optional[Dict[str, Any]] = None, max_periods: Optional[int] = None):
    ppc_0 = case33(0, scenario=scenario)
    total_periods = int(ppc_0["T"])
    T = total_periods if max_periods is None else min(int(max_periods), total_periods)
    if T <= 0:
        raise ValueError("max_periods must be positive")

    bus_arr = ppc_0["bus"]
    brn_arr = ppc_0["branch"]
    gen_arr = ppc_0["gen"]

    N = [int(r[0] - 1) for r in bus_arr]
    E = [(int(r[0] - 1), int(r[1] - 1), r[2], r[3]) for r in brn_arr]
    num_gen = gen_arr.shape[0]

    raw_dc = ppc_0.get("DC")
    DC_data = None
    dc_bus_0 = []
    K = []
    D = 0
    arcs = []
    DC_at_bus = {j: [] for j in N}

    if raw_dc is not None and raw_dc.get("bus") is not None:
        DC_data = dict(raw_dc)
        dc_bus_0 = [int(b - 1) for b in DC_data["bus"]]
        K = list(range(len(dc_bus_0)))
        D = int(np.max(DC_data["tau_max"]))
        arcs = list(DC_data.get("arcs", []))
        for k in K:
            DC_at_bus[dc_bus_0[k]].append(k)

    return ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs


def compute_socp_gap_metrics(T, E, P, Q, l, v, threshold: float = 1e-6):
    slack_vals = []
    for t in range(T):
        for (i, j, r_ij, x_ij) in E:
            Pv = P[t, i, j, r_ij, x_ij].X
            Qv = Q[t, i, j, r_ij, x_ij].X
            lv = l[t, i, j, r_ij, x_ij].X
            vv = v[t, i].X
            slack_vals.append(lv * vv - Pv ** 2 - Qv ** 2)

    slack_arr = np.array(slack_vals, dtype=float)
    if slack_arr.size == 0:
        return {
            "socp_gap_arr": slack_arr,
            "socp_gap_max": 0.0,
            "socp_gap_mean": 0.0,
            "socp_tight": True,
            "socp_gap_threshold": threshold,
        }

    gap_max = float(np.max(slack_arr))
    return {
        "socp_gap_arr": slack_arr,
        "socp_gap_max": gap_max,
        "socp_gap_mean": float(np.mean(slack_arr)),
        "socp_tight": bool(gap_max < threshold),
        "socp_gap_threshold": threshold,
    }


def build_and_solve_socp(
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
    mode: str = "stable",
    hc_threshold: Optional[float] = None,
    output_flag: int = 1,
    quiet: bool = False,
    socp_gap_threshold: float = 1e-6,
    scenario: Optional[Dict[str, Any]] = None,
):
    mode = mode.lower()
    if mode not in {"stable", "dynamic"}:
        raise ValueError("mode must be 'stable' or 'dynamic'")

    if mode == "dynamic" and hc_threshold is None:
        hc_threshold = DEFAULT_DYNAMIC_HC_KW

    Vmin, Vmax = 0.9, 1.1
    model = gp.Model(f"SOCP_ACOPF_{mode}")

    P = model.addVars(range(T), E, lb=-4.4, ub=4.4, name="P")
    Q = model.addVars(range(T), E, lb=-4.4, ub=4.4, name="Q")
    l = model.addVars(range(T), E, lb=0.0, ub=0.5, name="l")
    v = model.addVars(range(T), N, lb=Vmin ** 2, ub=Vmax ** 2, name="v")
    p = model.addVars(range(T), N, lb=-GRB.INFINITY, ub=GRB.INFINITY, name="p")
    q = model.addVars(range(T), N, lb=-GRB.INFINITY, ub=GRB.INFINITY, name="q")
    P_g = model.addVars(range(T), range(num_gen), lb=0.0, ub=GRB.INFINITY, name="Pg")
    Q_g = model.addVars(range(T), range(num_gen), lb=-GRB.INFINITY, ub=GRB.INFINITY, name="Qg")

    lam_scale = model.addVar(lb=0.0, ub=GRB.INFINITY, name="lam_scale")
    hc = None
    hct = None
    if mode == "stable":
        hc = model.addVar(lb=0.0, ub=GRB.INFINITY, name="hc")
    else:
        hct = model.addVars(range(T), lb=0.0, ub=GRB.INFINITY, name="hct")

    lam_var = model.addVars(K, range(T), lb=0.0, ub=GRB.INFINITY, name="lam")
    p_proc = model.addVars(K, range(T), lb=0.0, ub=GRB.INFINITY, name="p_proc")
    pdc_e = model.addVars(K, range(T), lb=0.0, ub=GRB.INFINITY, name="pdc_e")

    qdc = rdc = p_age = y_mig = None
    if DC_data is not None and K:
        qrp_keys = [(k, t, d) for k in K for t in range(T) for d in range(D + 1)]
        qdc = model.addVars(qrp_keys, lb=0.0, ub=GRB.INFINITY, name="qdc")
        rdc = model.addVars(qrp_keys, lb=0.0, ub=GRB.INFINITY, name="rdc")
        p_age = model.addVars(qrp_keys, lb=0.0, ub=GRB.INFINITY, name="p_age")

        ym_keys = [(k, m, t, d) for (k, m) in arcs for t in range(T) for d in range(D + 1)]
        y_mig = model.addVars(ym_keys, lb=0.0, ub=GRB.INFINITY, name="y_mig")

    gen_arr = ppc_0["gen"]
    gens_at_bus = {j: [] for j in N}
    for g in range(num_gen):
        gens_at_bus[int(gen_arr[g, 0] - 1)].append(g)

    for t in range(T):
        ppc_t = case33(t, scenario=scenario)
        baseMVA = ppc_t["baseMVA"]

        P_d = [-ppc_t["bus"][j, 2] / baseMVA for j in range(len(N))]
        Q_d = [-ppc_t["bus"][j, 3] / baseMVA for j in range(len(N))]

        model.addConstr(v[t, 0] == 1.0, name=f"v_ref_t{t}")

        for j in N:
            for g in gens_at_bus[j]:
                P_g[t, g].LB = ppc_t["gen"][g, 9] / baseMVA
                P_g[t, g].UB = ppc_t["gen"][g, 8] / baseMVA
                Q_g[t, g].LB = ppc_t["gen"][g, 4] / baseMVA
                Q_g[t, g].UB = ppc_t["gen"][g, 3] / baseMVA

        if DC_data is not None and K:
            mu_m = np.array(DC_data["mu_max"], dtype=float)
            alpha = np.array(DC_data["alpha"], dtype=float)
            beta = np.array(DC_data["beta"], dtype=float)
            Bmax = DC_data.get("Bmax", {})
            s = float(DC_data.get("s", 1.0))
            tau = np.array(DC_data["tau_max"], dtype=int)
            lam_shape_matrix = np.array(DC_data["lambda_local"], dtype=float)

            for (k, m) in arcs:
                model.addConstr(
                    s * gp.quicksum(y_mig[k, m, t, d] for d in range(D + 1)) <= float(Bmax.get((k, m), 0.0)),
                    name=f"bw_k{k}m{m}_t{t}",
                )

            for k in K:
                Dk = int(tau[k])
                inflow0 = gp.quicksum(y_mig[m, k, t, 0] for (m, kk) in arcs if kk == k) if arcs else 0
                model.addConstr(qdc[k, t, 0] == lam_var[k, t] + inflow0, name=f"q0_k{k}_t{t}")

                for d in range(1, D + 1):
                    inflow_d = gp.quicksum(y_mig[m, k, t, d] for (m, kk) in arcs if kk == k) if arcs else 0
                    if d <= Dk:
                        if t == 0:
                            model.addConstr(qdc[k, 0, d] == 0.0, name=f"qinit_k{k}_d{d}")
                            if arcs:
                                model.addConstr(inflow_d == 0, name=f"no_old_mig_k{k}_d{d}_t0")
                        else:
                            model.addConstr(
                                qdc[k, t, d] == rdc[k, t - 1, d - 1] + inflow_d,
                                name=f"q_k{k}_t{t}_d{d}",
                            )
                    else:
                        model.addConstr(qdc[k, t, d] == 0.0, name=f"forb_q_k{k}_t{t}_d{d}")

                for d in range(D + 1):
                    outflow_d = gp.quicksum(y_mig[k, m, t, d] for (kk, m) in arcs if kk == k) if arcs else 0
                    if d > Dk:
                        model.addConstr(rdc[k, t, d] == 0.0, name=f"forb_r_k{k}_t{t}_d{d}")
                        model.addConstr(p_age[k, t, d] == 0.0, name=f"forb_p_k{k}_t{t}_d{d}")
                    else:
                        model.addConstr(
                            rdc[k, t, d] == qdc[k, t, d] - p_age[k, t, d] - outflow_d,
                            name=f"cons_k{k}_t{t}_d{d}",
                        )

                model.addConstr(rdc[k, t, Dk] == 0.0, name=f"ddl_k{k}_t{t}")
                model.addConstr(
                    gp.quicksum(p_age[k, t, d] for d in range(Dk + 1)) <= float(mu_m[k]),
                    name=f"cap_k{k}_t{t}",
                )
                model.addConstr(
                    p_proc[k, t] == gp.quicksum(p_age[k, t, d] for d in range(Dk + 1)),
                    name=f"pproc_k{k}_t{t}",
                )
                model.addConstr(
                    pdc_e[k, t] == float(alpha[k, t]) * p_proc[k, t] + float(beta[k, t]),
                    name=f"Pmap_k{k}_t{t}",
                )
                model.addConstr(
                    lam_var[k, t] == lam_shape_matrix[k, t] * lam_scale,
                    name=f"lam_shape_k{k}_t{t}",
                )

        for j in N:
            dc_P_pu = 0
            if DC_data is not None and K and DC_at_bus[j]:
                dc_P_pu = gp.quicksum(pdc_e[k, t] for k in DC_at_bus[j]) / (1000.0 * baseMVA)

            model.addConstr(
                p[t, j] == gp.quicksum(P_g[t, g] for g in gens_at_bus[j]) + P_d[j] - dc_P_pu,
                name=f"NetP_t{t}_j{j}",
            )
            model.addConstr(
                q[t, j] == gp.quicksum(Q_g[t, g] for g in gens_at_bus[j]) + Q_d[j],
                name=f"NetQ_t{t}_j{j}",
            )

        for j in N:
            out_e = [(i, k, r, x) for (i, k, r, x) in E if i == j]
            in_e = [(i, k, r, x) for (i, k, r, x) in E if k == j]

            model.addConstr(
                p[t, j] == gp.quicksum(P[t, i, k, r, x] for (i, k, r, x) in out_e)
                - gp.quicksum(P[t, i, k, r, x] - r * l[t, i, k, r, x] for (i, k, r, x) in in_e),
                name=f"BFMP_t{t}_j{j}",
            )
            model.addConstr(
                q[t, j] == gp.quicksum(Q[t, i, k, r, x] for (i, k, r, x) in out_e)
                - gp.quicksum(Q[t, i, k, r, x] - x * l[t, i, k, r, x] for (i, k, r, x) in in_e),
                name=f"BFMQ_t{t}_j{j}",
            )

        for (i, j, r_ij, x_ij) in E:
            model.addConstr(
                v[t, j] == v[t, i] - 2 * (r_ij * P[t, i, j, r_ij, x_ij] + x_ij * Q[t, i, j, r_ij, x_ij])
                + (r_ij ** 2 + x_ij ** 2) * l[t, i, j, r_ij, x_ij],
                name=f"Vdrop_t{t}_{i}_{j}",
            )
            model.addQConstr(
                (2 * P[t, i, j, r_ij, x_ij]) ** 2 + (2 * Q[t, i, j, r_ij, x_ij]) ** 2
                + (l[t, i, j, r_ij, x_ij] - v[t, i]) ** 2
                <= (l[t, i, j, r_ij, x_ij] + v[t, i]) ** 2,
                name=f"SOCP_t{t}_{i}_{j}",
            )

        if DC_data is not None and K:
            total_idc_power = gp.quicksum(pdc_e[k, t] for k in K)
            if mode == "stable":
                model.addConstr(total_idc_power >= hc, name=f"hc_lb_t{t}")
            else:
                model.addConstr(hct[t] == total_idc_power, name=f"hct_def_t{t}")
                model.addConstr(total_idc_power >= float(hc_threshold), name=f"idc_total_t{t}")

    loss_obj = gp.quicksum(l[t, i, j, r_ij, x_ij] for t in range(T) for (i, j, r_ij, x_ij) in E)
    if mode == "stable":
        model.setObjective(hc - 100.0 * loss_obj, GRB.MAXIMIZE)
    else:
        w_cap = 1.0 / (ppc_0["baseMVA"] * 1000.0)
        cap_reward = gp.quicksum(pdc_e[k, t] for k in K for t in range(T)) if K else 0
        model.setObjective(loss_obj - w_cap * cap_reward, GRB.MINIMIZE)

    effective_output_flag = 0 if quiet else output_flag
    model.setParam("OutputFlag", effective_output_flag)
    model.setParam("MIPGap", 1e-8)
    model.setParam("OptimalityTol", 1e-8)
    model.setParam("FeasibilityTol", 1e-8)
    model.setParam("NonConvex", 2)

    if not quiet:
        print(f"\n{'=' * 70}\n求解 SOCP-AC-OPF ({mode}) ...\n{'=' * 70}")
    model.optimize()
    if not quiet:
        print(f"[STATUS] Status={model.Status}  SolCount={model.SolCount}")

    if model.SolCount == 0:
        if not quiet:
            print("未找到可行解。")
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            model.setParam("DualReductions", 0)
            model.optimize()
        return model, None

    gap_metrics = compute_socp_gap_metrics(T, E, P, Q, l, v, threshold=socp_gap_threshold)

    results = {
        "mode": mode,
        "model": model,
        "T": T,
        "N": N,
        "E": E,
        "ppc_0": ppc_0,
        "num_gen": num_gen,
        "P": P,
        "Q": Q,
        "l": l,
        "v": v,
        "p": p,
        "q": q,
        "P_g": P_g,
        "Q_g": Q_g,
        "lam_var": lam_var,
        "p_proc": p_proc,
        "pdc_e": pdc_e,
        "qdc": qdc,
        "rdc": rdc,
        "p_age": p_age,
        "y_mig": y_mig,
        "DC_data": DC_data,
        "K": K,
        "D": D,
        "arcs": arcs,
        "dc_bus_0": dc_bus_0,
        "DC_at_bus": DC_at_bus,
        "hc": hc,
        "hct": hct,
        "hc_threshold": hc_threshold,
        "socp_gap_metrics": gap_metrics,
    }
    return model, results


def summarize_results(results):
    if results is None:
        print("无结果可汇总。")
        return

    model = results["model"]
    mode = results["mode"]
    T = results["T"]
    K = results["K"]
    gap = results["socp_gap_metrics"]

    print("\n" + "=" * 80)
    print(f"SOCP demo 结果摘要 ({mode})")
    print("=" * 80)
    print(f"状态: {model.Status}")
    print(f"目标值: {model.ObjVal:.10f}")
    print(f"时段数 T: {T}")
    print(f"IDC 数量 K: {len(K)}")

    if mode == "stable" and results["hc"] is not None:
        print(f"hc: {results['hc'].X:.4f} kW")

    if mode == "dynamic" and results["hct"] is not None:
        hct_values = np.array([results["hct"][t].X for t in range(T)], dtype=float)
        print(f"hc_threshold: {float(results['hc_threshold']):.4f} kW")
        print(f"hct min/mean/max: {hct_values.min():.4f} / {hct_values.mean():.4f} / {hct_values.max():.4f} kW")

    if K:
        total_idc_power = np.array(
            [sum(results["pdc_e"][k, t].X for k in K) for t in range(T)],
            dtype=float,
        )
        print(
            "IDC 总功率 min/mean/max: "
            f"{total_idc_power.min():.4f} / {total_idc_power.mean():.4f} / {total_idc_power.max():.4f} kW"
        )

    print(f"SOCP slack max: {gap['socp_gap_max']:.4e}")
    print(f"SOCP slack mean: {gap['socp_gap_mean']:.4e}")
    print(f"SOCP tight: {gap['socp_tight']}")


def main():
    parser = argparse.ArgumentParser(description="Small-scale SOCP relaxation demo with real SCOP_HC data")
    parser.add_argument("--mode", choices=["stable", "dynamic"], default="stable")
    parser.add_argument("--hc-threshold", type=float, default=None)
    parser.add_argument("--max-periods", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    data = load_network_data(max_periods=args.max_periods)
    _, results = build_and_solve_socp(*data, mode=args.mode, hc_threshold=args.hc_threshold, quiet=args.quiet)
    summarize_results(results)


if __name__ == "__main__":
    main()
