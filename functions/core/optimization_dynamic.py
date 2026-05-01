"""
SOCP-AC-OPF vs AC-OPF 模型对比脚本 —— 配网承载力评估版
==========================================================
结构：输入 → 模型构建与求解 → 结果保存 → 结果摘要 → 可视化

两个模型唯一的差异在约束 (6)：
  SOCP: (2P)²+(2Q)²+(l-v)² ≤ (l+v)²   （凸松弛）
  AC  : P²+Q² = l·v                      （等式，非凸）

目标函数（对应 MathModel.md 式1，承载力评估版）：
  min Σ_{t,(i,j)} l_{t,i,j}
      + ρ·Σ_{t,u,d} r^(d)_{t,u}
      + ε·Σ_{t,u,d} d·p^(d)_{t,u}
      - w·Σ_{t,u} P^{IDC}_{t,u}          ← 新增：最大化算力中心承载力
  其中 ρ=1e-3 为积压量罚项系数，ε=5e-4 为延迟加权系数
       w = 1/(baseMVA·1000) 为归一化权重（kW → p.u. 量纲统一）

  λ_{t,u}（任务到达量）由参数改为决策变量，无显式上限，
  由电网约束（电压、线路容量）隐式确定最大可接纳任务量。

承载力指标（每时段）：
  C_t = Σ_u P^{IDC}_{t,u}  (kW)  ——  代表 t 时段配网对算力中心的最大承载功率

终止条件采用周期性闭环约束（MathModel.md 式19/20）：
  q^(d)_{T-1,u} = q^(d)_{0,u}  for d=0,...,D
"""

# 这份代码是基于之前的 RecoveryModel2.py 版本修改而来，主要改动包括：
# 删除末尾约束(19)(20)中对 p_age 的周期性约束（不再强制处理量也周期性），仅保留 q^(d) 的周期性闭环。

# ========================= 依赖导入 =========================
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB

from input.shared.case33_8 import case33
from input.dynamic.hc_source import default_hc_kw, stable_sensitivity_csv_path
from input.dynamic.run_params import RUN_OUTPUT_DIR

# matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS'] # 苹果电脑最好用这个字体
matplotlib.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = str(RUN_OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===========================================================
# SECTION 1: 输入数据解析
# ===========================================================

hcgloble = default_hc_kw()  # 全局承载力下界（kW），约束每时段全网 IDC 总功率 >= hcgloble kW
hcgloble_override = None  # 若设置此变量，将覆盖 hcgloble 的值（用于动态加载）

def set_hcgloble(bmax: float = None, tau_max: int = None, quiet: bool = False, sensitivity_file=None) -> float:
    """
    根据敏感性分析结果动态设置全局承载力 hcgloble。

    Parameters
    ----------
    bmax : float, optional
        带宽参数，若为 None 则不使用该参数进行查询
    tau_max : int, optional
        延迟参数，若为 None 则不使用该参数进行查询

    Returns
    -------
    float
        设置的 hc_kW 值
    """
    global hcgloble, hcgloble_override

    hc_value = load_sensitivity_hc(bmax, tau_max, quiet=quiet, sensitivity_file=sensitivity_file)
    hcgloble = hc_value
    hcgloble_override = hc_value
    return hc_value

def load_sensitivity_hc(bmax: float = None, tau_max: int = None, quiet: bool = False, sensitivity_file=None) -> float:
    """
    从敏感性分析结果文件中查询对应的 hc_kW 值。

    Parameters
    ----------
    bmax : float, optional
        带宽参数，若为 None 则不使用该参数进行查询
    tau_max : int, optional
        延迟参数，若为 None 则不使用该参数进行查询

    Returns
    -------
    float
        查询到的 hc_kW 值，若未找到则返回默认值 1143
    """
    sensitivity_file = sensitivity_file or stable_sensitivity_csv_path()

    if not sensitivity_file.exists():
        if not quiet:
            print(f"[WARNING] 敏感性分析文件不存在: {sensitivity_file}")
        return default_hc_kw()

    try:
        df = pd.read_csv(sensitivity_file)

        # 构建查询条件
        query = df
        if bmax is not None:
            query = query[query["bmax"] == bmax]
        if tau_max is not None:
            query = query[query["tau_max"] == tau_max]

        if query.empty:
            if not quiet:
                print(f"[WARNING] 未找到匹配的敏感性分析结果 (bmax={bmax}, tau_max={tau_max})")
            return default_hc_kw()

        hc_value = query["hc_kW"].values[0]
        if not quiet:
            print(f"[INFO] 从敏感性分析结果加载 hc_kW: {hc_value:.2f} (bmax={bmax}, tau_max={tau_max})")
        return hc_value
    except Exception as e:
        if not quiet:
            print(f"[ERROR] 读取敏感性分析文件失败: {e}")
        return default_hc_kw()

def load_network_data(scenario=None):
    """
    从 case33 读取网络基础数据（不含时变部分）。
    返回：
      ppc_0   : 基础时段数据字典
      T       : 调度时段数
      N       : 节点 0-indexed 列表
      E       : 支路列表 [(from, to, r, x), ...]
      num_gen : 发电机数量
      DC_data : 算力中心参数字典（无则为 None）
      dc_bus_0: DC 所在节点 0-indexed 列表
      DC_at_bus: {bus_idx: [dc_id, ...]} 映射
      K       : DC 编号列表
      D       : 最大缓存级数（=max(tau_max)）
      arcs    : DC 迁移弧 [(k,m), ...]
    """
    ppc_0 = case33(0, scenario=scenario)
    T       = int(ppc_0["T"])
    bus_arr = ppc_0["bus"]
    brn_arr = ppc_0["branch"]
    gen_arr = ppc_0["gen"]

    N       = [int(r[0] - 1) for r in bus_arr]
    E       = [(int(r[0]-1), int(r[1]-1), r[2], r[3]) for r in brn_arr]
    num_gen = gen_arr.shape[0]

    # ---- DC 参数 ----
    raw_dc = ppc_0.get("DC", None)
    DC_data  = None
    dc_bus_0 = []
    K        = []
    D        = 0
    arcs     = []
    DC_at_bus = {j: [] for j in N}

    if raw_dc is not None and "bus" in raw_dc and raw_dc["bus"] is not None:
        DC_data  = raw_dc
        dc_bus_0 = [int(b - 1) for b in DC_data["bus"]]
        K        = list(range(len(dc_bus_0)))
        D        = int(np.max(DC_data["tau_max"]))
        arcs     = DC_data.get("arcs", [])
        for k in K:
            DC_at_bus[dc_bus_0[k]].append(k)

    return ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs


# ===========================================================
# SECTION 2: 模型构建与求解
# ===========================================================

def _compute_socp_gap_metrics(T, E, P, Q, l, v, threshold=1e-6):
    """计算 SOCP 松弛间隙统计。"""
    slack_vals = []
    for t in range(T):
        for (i, j, r_ij, x_ij) in E:
            Pv = P[t, i, j, r_ij, x_ij].X
            Qv = Q[t, i, j, r_ij, x_ij].X
            lv = l[t, i, j, r_ij, x_ij].X
            vv = v[t, i].X
            slack_vals.append(lv * vv - Pv**2 - Qv**2)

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


def build_and_solve(model_type: str,
                    ppc_0, T, N, E, num_gen,
                    DC_data, dc_bus_0, DC_at_bus, K, D, arcs,
                    output_flag: int = 1,
                    quiet: bool = False,
                    save_failure_artifacts: bool = True,
                    failure_dir: str | None = None,
                    socp_gap_threshold: float = 1e-6,
                    scenario=None):
    """
    构建并求解 SOCP 或 AC 最优潮流模型（含 IDC 子模型）。

    Parameters
    ----------
    model_type : "SOCP" 或 "AC"

    Returns
    -------
    model   : gp.Model  求解后的 Gurobi 模型
    results : dict      含所有决策变量及元数据的字典（无解时返回 None）
    """
    Vmin, Vmax = 0.9, 1.1
    baseMVA_0   = ppc_0["baseMVA"]

    model = gp.Model(f"{model_type}_ACOPF")

    # ---- 电网决策变量 ----
    P   = model.addVars(range(T), E, lb=-4.4, ub=4.4,        name="P")
    Q   = model.addVars(range(T), E, lb=-4.4, ub=4.4,        name="Q")
    l   = model.addVars(range(T), E, lb=0,    ub=0.5,        name="l")
    v   = model.addVars(range(T), N, lb=Vmin**2, ub=Vmax**2, name="v")
    p   = model.addVars(range(T), N, lb=-GRB.INFINITY, ub=GRB.INFINITY, name="p")
    q   = model.addVars(range(T), N, lb=-GRB.INFINITY, ub=GRB.INFINITY, name="q")
    P_g = model.addVars(range(T), range(num_gen), lb=0, ub=GRB.INFINITY, name="Pg")
    Q_g = model.addVars(range(T), range(num_gen), lb=-GRB.INFINITY, ub=GRB.INFINITY, name="Qg")

    # hc：配网最小承载力（单值标量），目标：最大化 hc
    # hc = model.addVar(lb=0, ub=GRB.INFINITY, name="hc")
    # 新增：任务分布的全局缩放因子
    lam_scale = model.addVar(lb=0, ub=GRB.INFINITY, name="lam_scale")
    # hct[t]：每时刻承载力（kW），定义为该时段全网 IDC 功率之和
    hct = model.addVars(range(T), lb=0, ub=GRB.INFINITY, name="hct")
    # w_cap：承载力最大化权重（使 kW 量纲与 p.u. 损耗项同阶）
    w_cap = 1.0 / (ppc_0["baseMVA"] * 1000.0)

    # ---- IDC 决策变量（仅当 DC_data 存在时有意义）----
    # lam_var[k,t]: DC k 在 t 时段的任务到达量 (job/period) -- 对应 λ_{t,u}，现为决策变量
    #               无显式上限，由电网约束（电压、线路容量）隐式确定最大可接纳任务量
    # p_proc[k,t] : DC k 在 t 时段的总处理量 (job/period)  -- 对应 MathModel Σ_d p^(d)_{t,u}
    # pdc_e[k,t]  : DC k 在 t 时段的用电功率 (kW)          -- 对应 P^IDC_{t,id}（即承载力指标）
    # qdc[k,t,d]  : DC k 时段 t 第 d 级队列到达量          -- 对应 q^(d)_{t,u}
    # rdc[k,t,d]  : DC k 时段 t 第 d 级队列剩余量          -- 对应 r^(d)_{t,u}
    # p_age[k,t,d]: DC k 时段 t 对第 d 级任务的本地处理量   -- 对应 p^(d)_{t,u}
    # y_mig[k,m,t,d]: 从 DC k 向 DC m 的第 d 级任务迁移量  -- 对应 y^(d)_{t,k→m}
    lam_var = model.addVars(K, range(T), lb=0, ub=GRB.INFINITY, name="lam")
    p_proc  = model.addVars(K, range(T), lb=0, ub=GRB.INFINITY, name="p_proc")
    pdc_e   = model.addVars(K, range(T), lb=0, ub=GRB.INFINITY, name="pdc_e")

    qdc = rdc = p_age = y_mig = None
    if DC_data is not None and K:
        QRP_keys = [(k, t, d) for k in K for t in range(T) for d in range(D+1)]
        qdc   = model.addVars(QRP_keys, lb=0, ub=GRB.INFINITY, name="qdc")
        rdc   = model.addVars(QRP_keys, lb=0, ub=GRB.INFINITY, name="rdc")
        p_age = model.addVars(QRP_keys, lb=0, ub=GRB.INFINITY, name="p_age")

        YM_keys = [(k, m, t, d) for (k, m) in arcs for t in range(T) for d in range(D+1)]
        y_mig   = model.addVars(YM_keys, lb=0, ub=GRB.INFINITY, name="y_mig")

    # ---- 发电机挂载映射 ----
    gen_arr       = ppc_0["gen"]
    gens_at_bus   = {j: [] for j in N}
    for g in range(num_gen):
        gens_at_bus[int(gen_arr[g, 0] - 1)].append(g)

    # ==============================================================
    # 逐时段添加约束
    # ==============================================================
    for t in range(T):
        ppc_t = case33(t, scenario=scenario)
        baseMVA = ppc_t["baseMVA"]

        # 固定负荷注入（p.u.，负号表示消耗）
        P_d = [-ppc_t["bus"][j, 2] / baseMVA for j in range(len(N))]
        Q_d = [-ppc_t["bus"][j, 3] / baseMVA for j in range(len(N))]

        # ---- 约束(2)：参考节点电压固定 ----
        model.addConstr(v[t, 0] == 1.0, name=f"v_ref_t{t}")

        # ---- 约束(7)：发电机出力范围 ----
        for j in N:
            for g in gens_at_bus[j]:
                P_g[t, g].LB = ppc_t["gen"][g, 9]  / baseMVA   # Pmin
                P_g[t, g].UB = ppc_t["gen"][g, 8]  / baseMVA   # Pmax
                Q_g[t, g].LB = ppc_t["gen"][g, 4]  / baseMVA   # Qmin
                Q_g[t, g].UB = ppc_t["gen"][g, 3]  / baseMVA   # Qmax

        # ---- IDC 子模型约束 ----
        if DC_data is not None and K:
            mu_m  = np.array(DC_data["mu_max"],        dtype=float)   # (K,)
            alpha = np.array(DC_data["alpha"],          dtype=float)   # (K,T)
            beta  = np.array(DC_data["beta"],           dtype=float)   # (K,T)
            Bmax  = DC_data.get("Bmax", {})
            s     = float(DC_data.get("s", 1.0))
            tau   = np.array(DC_data["tau_max"],        dtype=int)     # (K,)

            # 约束(18)：带宽约束
            for (k, m) in arcs:
                model.addConstr(
                    s * gp.quicksum(y_mig[k, m, t, d] for d in range(D+1))
                    <= float(Bmax.get((k, m), 0.0)),
                    name=f"bw_k{k}m{m}_t{t}"
                )

            for k in K:
                Dk = int(tau[k])

                # 约束(12)：q^(0)_{t,u} = λ_{t,u} + Σ y^(0)_{t,v→u}
                # λ_{t,u} = lam_var[k,t] 为决策变量，由电网约束隐式限制上限
                inflow0 = gp.quicksum(y_mig[m, k, t, 0] for (m, kk) in arcs if kk == k) if arcs else 0
                model.addConstr(
                    qdc[k, t, 0] == lam_var[k, t] + inflow0,
                    name=f"q0_k{k}_t{t}"
                )

                for d in range(1, D+1):
                    inflow_d = gp.quicksum(y_mig[m, k, t, d] for (m, kk) in arcs if kk == k) if arcs else 0

                    if d <= Dk:
                        if t == 0:
                            # 约束(14)：q^(d)_{0,u}=0 （d≥1）
                            model.addConstr(qdc[k, 0, d] == 0.0, name=f"qinit_k{k}_d{d}")
                            # t=0 时不允许来自前一时段的迁移（无历史）
                            if arcs:
                                model.addConstr(inflow_d == 0, name=f"no_old_mig_k{k}_d{d}_t0")
                        else:
                            # 约束(13)：q^(d)_{t,u} = r^(d-1)_{t-1,u} + Σ y^(d)_{t,v→u}
                            model.addConstr(
                                qdc[k, t, d] == rdc[k, t-1, d-1] + inflow_d,
                                name=f"q_k{k}_t{t}_d{d}"
                            )
                    else: # d == Dk
                        # 禁止超过各 DC 最大等待级的虚拟槽位（保证稀疏性）
                        model.addConstr(qdc[k, t, d] == 0.0, name=f"forb_q_k{k}_t{t}_d{d}")

                # 约束(15)：r^(d)_{t,u} = q^(d) - p^(d) - Σ y^(d)_{t,u→v}
                for d in range(D+1):
                    outflow_d = gp.quicksum(y_mig[k, m, t, d] for (kk, m) in arcs if kk == k) if arcs else 0
                    if d > Dk:
                        model.addConstr(rdc[k, t, d]   == 0.0, name=f"forb_r_k{k}_t{t}_d{d}")
                        model.addConstr(p_age[k, t, d] == 0.0, name=f"forb_p_k{k}_t{t}_d{d}")
                    else:
                        model.addConstr(
                            rdc[k, t, d] == qdc[k, t, d] - p_age[k, t, d] - outflow_d,
                            name=f"cons_k{k}_t{t}_d{d}"
                        )

                # 约束(17)：r^(D)_{t,u}=0（最大等级任务当期必须清空）
                model.addConstr(rdc[k, t, Dk] == 0.0, name=f"ddl_k{k}_t{t}")

                # 约束(23)：μ_{max} 处理能力约束
                model.addConstr(
                    gp.quicksum(p_age[k, t, d] for d in range(Dk+1)) <= float(mu_m[k]),
                    name=f"cap_k{k}_t{t}"
                )

                # 辅助约束：p_proc = Σ_d p_age（聚合处理量）
                model.addConstr(
                    p_proc[k, t] == gp.quicksum(p_age[k, t, d] for d in range(Dk+1)),
                    name=f"pproc_k{k}_t{t}"
                )

                # 约束(8)：P^IDC_{t,id} = α·p_proc + β
                model.addConstr(
                    pdc_e[k, t] == float(alpha[k, t]) * p_proc[k, t] + float(beta[k, t]),
                    name=f"Pmap_k{k}_t{t}"
                )
        # ---- IDC 子模型约束 ----
        if DC_data is not None and K:
            lam_shape_matrix = np.array(DC_data["lambda_local"], dtype=float)
            
            for k in K:
                # 1. 任务到达量由 lam_scale 统一缩放，保证时空比例不变
                model.addConstr(
                    lam_var[k, t] == (lam_shape_matrix[k, t]) * lam_scale,
                    name=f"lam_shape_k{k}_t{t}"
                )
                
        # ---- 约束(3a/3b)：节点净注入功率平衡 ----
        for j in N:
            dc_P_pu = 0
            if DC_data is not None and K and DC_at_bus[j]:
                # IDC 用电功率：kW → p.u. (kW / 1000 / baseMVA_MW)
                dc_P_pu = gp.quicksum(pdc_e[k, t] for k in DC_at_bus[j]) / (1000.0 * baseMVA)

            model.addConstr(
                p[t, j] == gp.quicksum(P_g[t, g] for g in gens_at_bus[j]) + P_d[j] - dc_P_pu,
                name=f"NetP_t{t}_j{j}"
            )
            model.addConstr(
                q[t, j] == gp.quicksum(Q_g[t, g] for g in gens_at_bus[j]) + Q_d[j],
                name=f"NetQ_t{t}_j{j}"
            )

        # ---- 约束(4a/4b)：支路潮流平衡（BFM）----
        for j in N:
            out_e = [(i, k, r, x) for (i, k, r, x) in E if i == j]
            in_e  = [(i, k, r, x) for (i, k, r, x) in E if k == j]

            model.addConstr(
                p[t, j] ==
                gp.quicksum(P[t, i, k, r, x] for (i, k, r, x) in out_e)
                - gp.quicksum(P[t, i, k, r, x] - r * l[t, i, k, r, x] for (i, k, r, x) in in_e),
                name=f"BFMP_t{t}_j{j}"
            )
            model.addConstr(
                q[t, j] ==
                gp.quicksum(Q[t, i, k, r, x] for (i, k, r, x) in out_e)
                - gp.quicksum(Q[t, i, k, r, x] - x * l[t, i, k, r, x] for (i, k, r, x) in in_e),
                name=f"BFMQ_t{t}_j{j}"
            )

        # ---- 约束(5)：电压递推（DistFlow）----
        for (i, j, r_ij, x_ij) in E:
            model.addConstr(
                v[t, j] == v[t, i]
                    - 2*(r_ij*P[t, i, j, r_ij, x_ij] + x_ij*Q[t, i, j, r_ij, x_ij])
                    + (r_ij**2 + x_ij**2) * l[t, i, j, r_ij, x_ij],
                name=f"Vdrop_t{t}_{i}_{j}"
            )

        # ---- 约束(6)：SOCP 松弛 或 AC 等式 ----
        for (i, j, r_ij, x_ij) in E:
            if model_type == "SOCP":
                # (2P)²+(2Q)²+(l-v)² ≤ (l+v)²
                model.addQConstr(
                    (2*P[t,i,j,r_ij,x_ij])**2 + (2*Q[t,i,j,r_ij,x_ij])**2
                    + (l[t,i,j,r_ij,x_ij] - v[t,i])**2
                    <= (l[t,i,j,r_ij,x_ij] + v[t,i])**2,
                    name=f"SOCP_t{t}_{i}_{j}"
                )
            else:
                # P²+Q² = l·v
                model.addQConstr(
                    P[t,i,j,r_ij,x_ij]**2 + Q[t,i,j,r_ij,x_ij]**2
                    == l[t,i,j,r_ij,x_ij] * v[t,i],
                    name=f"AC_t{t}_{i}_{j}"
                )

        # # ---- 承载力下界约束：每时段全网 IDC 总功率 >= hc ----
        # if DC_data is not None and K:
        #     model.addConstr(
        #         gp.quicksum(pdc_e[k, t] for k in K) >= hc,
        #         name=f"hc_lb_t{t}"
        #     )

    # ---- 承载力定义约束：hct[t] = Σ_k P^{IDC}_{t,k}（kW）----
        if DC_data is not None and K:
           model.addConstr(
               hct[t] == gp.quicksum(pdc_e[k, t] for k in K),
               name=f"hct_def_t{t}"
           )
           # ---- 承载力等式约束：全网 IDC 总功率固定为 hcgloble kW ----
           # 使用 hcgloble_override（若已设置）或默认的 hcgloble
           hc_threshold = hcgloble_override if hcgloble_override is not None else hcgloble
           model.addConstr(
               gp.quicksum(pdc_e[k, t] for k in K) >= hc_threshold,
               name=f"idc_total_t{t}"
           )
    # ---- 设置目标并求解：最大化承载力 hc ----
    # ---- 目标函数第一项：网络损耗 Σ_{t,(i,j)} l_{t,i,j} ----
    obj = gp.quicksum(l[t, i, j, r_ij, x_ij]
                      for t in range(T) 
                      for (i, j, r_ij, x_ij) in E)
    if DC_data is not None and K:
        tau = np.array(DC_data["tau_max"], dtype=int)
        for t in range(T):
            for k in K:
                # -w·P^{IDC}_{t,u}：最大化算力中心承载功率（MathModel.md 式1 新增第四项）
                # w = 1/(baseMVA·1000) 使 kW 量纲与 p.u. 损耗项同阶
                obj += -w_cap * pdc_e[k, t]
    artifact_dir = failure_dir or OUTPUT_DIR
    if save_failure_artifacts:
        os.makedirs(artifact_dir, exist_ok=True)
        model.write(os.path.join(artifact_dir, f"{model_type}_ACOPF.lp"))
    effective_output_flag = 0 if quiet else output_flag
    model.setParam("OutputFlag",    effective_output_flag)
    model.setParam("MIPGap",        1e-8)
    model.setParam("OptimalityTol", 1e-8)
    model.setParam("FeasibilityTol",1e-8)
    model.setParam("NonConvex",     2)

    if not quiet:
        print(f"\n{'='*70}\n求解 {model_type}-AC-OPF ...\n{'='*70}")
    model.optimize()
    if not quiet:
        print(f"[STATUS] Status={model.Status}  SolCount={model.SolCount}")

    if model.SolCount == 0:
        if not quiet:
            print("  未找到可行解。")
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            model.setParam("DualReductions", 0)
            model.optimize()
            if model.Status == GRB.INFEASIBLE and save_failure_artifacts:
                model.computeIIS()
                model.write(os.path.join(artifact_dir, f"{model_type}_infeasible.ilp"))
        return model, None

    gap_metrics = _compute_socp_gap_metrics(T, E, P, Q, l, v, threshold=socp_gap_threshold) if model_type == "SOCP" else {
        "socp_gap_arr": np.array([], dtype=float),
        "socp_gap_max": 0.0,
        "socp_gap_mean": 0.0,
        "socp_tight": True,
        "socp_gap_threshold": socp_gap_threshold,
    }

    results = dict(
        model=model, T=T, N=N, E=E, ppc_0=ppc_0, num_gen=num_gen,
        P=P, Q=Q, l=l, v=v, p=p, q=q, P_g=P_g, Q_g=Q_g,
        lam_var=lam_var, p_proc=p_proc, pdc_e=pdc_e,
        qdc=qdc, rdc=rdc, p_age=p_age, y_mig=y_mig,
        DC_data=DC_data, K=K, D=D, arcs=arcs, dc_bus_0=dc_bus_0, DC_at_bus=DC_at_bus,
        hct=hct,
        socp_gap_metrics=gap_metrics,
    )
    return model, results


# ===========================================================
# SECTION 3: 结果保存（默认 NPZ，可选调试 CSV）
# ===========================================================

RESULTS_NPZ_SUFFIX = "_results.npz"


def _results_npz_path(output_dir: str, model_type: str) -> Path:
    return Path(output_dir) / f"{model_type}{RESULTS_NPZ_SUFFIX}"


def _extract_value(value):
    return float(value.X) if hasattr(value, "X") else float(value)


def _serialize_var_dict(var_dict):
    if var_dict is None:
        return None
    return {k: _extract_value(v) for k, v in var_dict.items()}


def _to_object_array(obj):
    return np.array(obj, dtype=object)


def _save_results_npz(results, model_type: str, output_dir: str):
    output_path = _results_npz_path(output_dir, model_type)

    T, N, E = results["T"], results["N"], results["E"]
    ppc_0 = results["ppc_0"]
    num_gen = results["num_gen"]
    DC_data = results["DC_data"]
    K = results["K"]
    D = results["D"]
    arcs = results["arcs"]
    dc_bus_0 = results["dc_bus_0"]
    DC_at_bus = results["DC_at_bus"]

    model = results.get("model")
    model_status = int(getattr(model, "Status", GRB.OPTIMAL))
    model_obj_val = float(getattr(model, "ObjVal", 0.0))

    hc_value = results.get("hc")
    if hc_value is None and K:
        totals = [sum(_extract_value(results["pdc_e"][k, t]) for k in K) for t in range(T)]
        hc_value = min(totals) if totals else np.nan

    serialized = {
        "version": np.array([1], dtype=np.int32),
        "meta": _to_object_array(
            {
                "T": int(T),
                "N": list(N),
                "E": list(E),
                "num_gen": int(num_gen),
                "K": list(K),
                "D": int(D),
                "arcs": list(arcs),
                "dc_bus_0": list(dc_bus_0),
                "DC_at_bus": dict(DC_at_bus),
                "model_status": model_status,
                "model_obj_val": model_obj_val,
            }
        ),
        "ppc_0": _to_object_array(ppc_0),
        "DC_data": _to_object_array(DC_data),
        "P": _to_object_array(_serialize_var_dict(results["P"])),
        "Q": _to_object_array(_serialize_var_dict(results["Q"])),
        "l": _to_object_array(_serialize_var_dict(results["l"])),
        "v": _to_object_array(_serialize_var_dict(results["v"])),
        "p": _to_object_array(_serialize_var_dict(results["p"])),
        "q": _to_object_array(_serialize_var_dict(results["q"])),
        "P_g": _to_object_array(_serialize_var_dict(results["P_g"])),
        "Q_g": _to_object_array(_serialize_var_dict(results["Q_g"])),
        "lam_var": _to_object_array(_serialize_var_dict(results.get("lam_var"))),
        "p_proc": _to_object_array(_serialize_var_dict(results.get("p_proc"))),
        "pdc_e": _to_object_array(_serialize_var_dict(results.get("pdc_e"))),
        "qdc": _to_object_array(_serialize_var_dict(results.get("qdc"))),
        "rdc": _to_object_array(_serialize_var_dict(results.get("rdc"))),
        "p_age": _to_object_array(_serialize_var_dict(results.get("p_age"))),
        "y_mig": _to_object_array(_serialize_var_dict(results.get("y_mig"))),
        "hc": np.array([_extract_value(hc_value)], dtype=float) if hc_value is not None else np.array([np.nan], dtype=float),
        "socp_gap_metrics": _to_object_array(results.get("socp_gap_metrics", {})),
    }

    np.savez_compressed(output_path, **serialized)
    return output_path


def _save_results_csv_debug(results, model_type: str, output_dir: str | None = None):
    """将每个时段的决策变量结果保存为 CSV 文件。"""
    if results is None:
        print(f"[SKIP] {model_type}: 无可行解，跳过保存。")
        return

    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    # ---- 清理旧的 CSV 文件（避免与上次运行的数据混合）----
    import glob as _glob
    for pattern in [f"{model_type}_branch_t*.csv", f"{model_type}_bus_t*.csv",
                    f"{model_type}_gen_t*.csv", f"{model_type}_dc_t*.csv",
                    f"{model_type}_capacity.csv"]:
        for f in _glob.glob(os.path.join(output_dir, pattern)):
            os.remove(f)
    print(f"[CLEAN] 已清理 {output_dir} 中的旧 {model_type} CSV 文件")

    T, N, E      = results["T"], results["N"], results["E"]
    ppc_0        = results["ppc_0"]
    baseMVA      = ppc_0["baseMVA"]
    P, Q, l, v  = results["P"], results["Q"], results["l"], results["v"]
    p, q         = results["p"], results["q"]
    P_g, Q_g     = results["P_g"], results["Q_g"]
    num_gen      = results["num_gen"]
    DC_data      = results["DC_data"]
    K            = results["K"]
    D            = results["D"]
    lam_var      = results["lam_var"]
    p_proc       = results["p_proc"]
    pdc_e        = results["pdc_e"]
    qdc, rdc     = results["qdc"], results["rdc"]
    p_age        = results["p_age"]
    y_mig        = results["y_mig"]
    arcs         = results["arcs"]

    for t in range(T):
        # -- 支路结果 --
        rows = []
        for (i, j, r_ij, x_ij) in E:
            rows.append({
                "from_bus": i+1, "to_bus": j+1,
                "P_MW":   P[t,i,j,r_ij,x_ij].X * baseMVA,
                "Q_MVar": Q[t,i,j,r_ij,x_ij].X * baseMVA,
                "l_pu":   l[t,i,j,r_ij,x_ij].X,
                "I_magnitude_pu": np.sqrt(max(l[t,i,j,r_ij,x_ij].X, 0)),
                "r_ij": r_ij, "x_ij": x_ij,
            })
        pd.DataFrame(rows).to_csv(f"{output_dir}/{model_type}_branch_t{t}.csv", index=False)

        # -- 节点结果 --
        rows = []
        for j in N:
            rows.append({
                "bus": j+1,
                "v_pu_squared":    v[t,j].X,
                "V_magnitude_pu":  np.sqrt(max(v[t,j].X, 0)),
                "p_inject_pu":     p[t,j].X,
                "q_inject_pu":     q[t,j].X,
                "P_inject_MW":     p[t,j].X * baseMVA,
                "Q_inject_MVar":   q[t,j].X * baseMVA,
            })
        pd.DataFrame(rows).to_csv(f"{output_dir}/{model_type}_bus_t{t}.csv", index=False)

        # -- 发电机结果 --
        rows = [{"gen_id": g,
                 "Pg_pu": P_g[t,g].X, "Qg_pu": Q_g[t,g].X,
                 "Pg_MW": P_g[t,g].X*baseMVA, "Qg_MVar": Q_g[t,g].X*baseMVA}
                for g in range(num_gen)]
        pd.DataFrame(rows).to_csv(f"{output_dir}/{model_type}_gen_t{t}.csv", index=False)

        # -- IDC 结果（含队列详情）--
        if DC_data is not None and K:
            tau = np.array(DC_data["tau_max"], dtype=int)
            dc_rows = []
            for k in K:
                Dk = int(tau[k])
                row = {
                    "t": t, "dc_id": k,
                    "bus": int(DC_data["bus"][k]),
                    "lam_job":    lam_var[k, t].X,   # λ_{t,u}：最优任务到达量（决策变量）
                    "p_proc_job": p_proc[k, t].X,
                    "pdc_kW":     pdc_e[k, t].X,
                    "pdc_MW":     pdc_e[k, t].X / 1000.0,
                }
                # 各级队列 q/r/p_age
                for d in range(Dk+1):
                    row[f"q_d{d}"]     = qdc[k,t,d].X
                    row[f"r_d{d}"]     = rdc[k,t,d].X
                    row[f"p_age_d{d}"] = p_age[k,t,d].X
                # 迁移量
                for (km, mm) in arcs:
                    if km == k:
                        for d in range(Dk+1):
                            row[f"y_mig_{km}to{mm}_d{d}"] = y_mig[km,mm,t,d].X
                dc_rows.append(row)
            # 汇总行
            dc_rows.append({
                "t": t, "dc_id": -1, "bus": -1,
                "p_proc_job": sum(p_proc[k,t].X for k in K),
                "pdc_kW":     sum(pdc_e[k,t].X  for k in K),
                "pdc_MW":     sum(pdc_e[k,t].X  for k in K) / 1000.0,
            })
            pd.DataFrame(dc_rows).to_csv(f"{output_dir}/{model_type}_dc_t{t}.csv", index=False)

    # -- 承载力汇总 CSV：每时段 Σ_k P^{IDC}_{t,k}（kW）--
    # C_t 代表 t 时段配网对算力中心的最大承载功率
    if DC_data is not None and K:
        cap_rows = [
            {
                "t": t,
                "capacity_kW": sum(pdc_e[k, t].X for k in K),
                "capacity_MW": sum(pdc_e[k, t].X for k in K) / 1000.0,
                **{f"pdc_k{k}_kW": pdc_e[k, t].X for k in K},
                **{f"lam_k{k}_job": lam_var[k, t].X for k in K},
            }
            for t in range(T)
        ]
        pd.DataFrame(cap_rows).to_csv(f"{output_dir}/{model_type}_capacity.csv", index=False)

    print(f"[SAVED] {model_type} 结果已保存至 {output_dir}/")


# ===========================================================
# SECTION 3b: 从 CSV 读取结果
# ===========================================================

class _Val:
    """模拟 Gurobi 变量的 .X 属性，使读取结果可与 visualize_all / print_summary 兼容。"""
    __slots__ = ("X",)
    def __init__(self, x):
        self.X = x


class _FakeModel:
    """模拟 Gurobi Model 的 Status / ObjVal，使 print_summary 可正常调用。"""
    def __init__(self, obj_val, status: int | None = None):
        self.Status = int(status) if status is not None else GRB.OPTIMAL
        self.ObjVal = obj_val
        self.SolCount = 1


def _load_results_csv_legacy(output_dir: str, model_type: str):
    """
    从 save_results 生成的 CSV 文件中读取结果，返回与 build_and_solve 输出
    格式兼容的 results 字典（可直接传入 print_summary / visualize_all）。

    Parameters
    ----------
    output_dir  : 保存 CSV 的目录路径，如 "output5"
    model_type  : "SOCP" 或 "AC"

    Returns
    -------
    results : dict  与 build_and_solve 返回的 results 结构相同（变量值通过 .X 访问），
              若文件不存在则返回 None。
    """
    import glob as _glob
    import re

    # ---- 自动检测时段数 T ----
    branch_files = sorted(
        _glob.glob(os.path.join(output_dir, f"{model_type}_branch_t*.csv")),
        key=lambda f: int(re.search(r"_t(\d+)\.csv$", f).group(1))
    )
    if not branch_files:
        print(f"[WARN] 在 {output_dir} 中未找到 {model_type}_branch_t*.csv，返回 None。")
        return None

    T = len(branch_files)

    # ---- 读取基础网络数据以获取 ppc_0 / E / N 等元信息 ----
    ppc_0 = case33(0)
    baseMVA = ppc_0["baseMVA"]
    bus_arr = ppc_0["bus"]
    brn_arr = ppc_0["branch"]
    gen_arr = ppc_0["gen"]

    N       = [int(r[0] - 1) for r in bus_arr]
    E       = [(int(r[0]-1), int(r[1]-1), r[2], r[3]) for r in brn_arr]
    num_gen = gen_arr.shape[0]

    # 建立 (from_bus_0idx, to_bus_0idx) → (r_ij, x_ij) 的映射
    # 避免 CSV 浮点精度丢失导致 dict key 不匹配
    edge_rx = {}
    for (i, j, r, x) in E:
        edge_rx[(i, j)] = (r, x)

    # DC 元数据
    raw_dc   = ppc_0.get("DC", None)
    DC_data  = None
    dc_bus_0 = []
    K        = []
    D        = 0
    arcs     = []
    DC_at_bus = {j: [] for j in N}

    if raw_dc is not None and "bus" in raw_dc and raw_dc["bus"] is not None:
        DC_data  = raw_dc
        dc_bus_0 = [int(b - 1) for b in DC_data["bus"]]
        K        = list(range(len(dc_bus_0)))
        D        = int(np.max(DC_data["tau_max"]))
        arcs     = DC_data.get("arcs", [])
        for k in K:
            DC_at_bus[dc_bus_0[k]].append(k)

    # ---- 构造与 build_and_solve 兼容的变量容器 ----
    P_var   = {}   # key: (t, i, j, r, x)
    Q_var   = {}
    l_var   = {}
    v_var   = {}   # key: (t, j)
    p_var   = {}
    q_var   = {}
    P_g_var = {}   # key: (t, g)
    Q_g_var = {}

    lam_var_d = {}  # key: (k, t)
    p_proc_d  = {}
    pdc_e_d   = {}
    qdc_d     = {}  # key: (k, t, d)
    rdc_d     = {}
    p_age_d   = {}
    y_mig_d   = {}  # key: (k, m, t, d)

    for t in range(T):
        # -- 支路 --
        df_br = pd.read_csv(os.path.join(output_dir, f"{model_type}_branch_t{t}.csv"))
        for _, row in df_br.iterrows():
            i_idx = int(row["from_bus"]) - 1
            j_idx = int(row["to_bus"]) - 1
            # 用 case33 原始浮点值做 key，避免 CSV 精度丢失
            r_ij, x_ij = edge_rx[(i_idx, j_idx)]
            P_var[t, i_idx, j_idx, r_ij, x_ij] = _Val(row["P_MW"] / baseMVA)
            Q_var[t, i_idx, j_idx, r_ij, x_ij] = _Val(row["Q_MVar"] / baseMVA)
            l_var[t, i_idx, j_idx, r_ij, x_ij] = _Val(row["l_pu"])

        # -- 节点 --
        df_bus = pd.read_csv(os.path.join(output_dir, f"{model_type}_bus_t{t}.csv"))
        for _, row in df_bus.iterrows():
            j = int(row["bus"]) - 1
            v_var[t, j] = _Val(row["v_pu_squared"])
            p_var[t, j] = _Val(row["p_inject_pu"])
            q_var[t, j] = _Val(row["q_inject_pu"])

        # -- 发电机 --
        df_gen = pd.read_csv(os.path.join(output_dir, f"{model_type}_gen_t{t}.csv"))
        for _, row in df_gen.iterrows():
            g = int(row["gen_id"])
            P_g_var[t, g] = _Val(row["Pg_pu"])
            Q_g_var[t, g] = _Val(row["Qg_pu"])

        # -- IDC --
        dc_path = os.path.join(output_dir, f"{model_type}_dc_t{t}.csv")
        if os.path.exists(dc_path) and DC_data is not None and K:
            df_dc = pd.read_csv(dc_path)
            tau = np.array(DC_data["tau_max"], dtype=int)
            for _, row in df_dc.iterrows():
                k = int(row["dc_id"])
                if k < 0:       # 汇总行，跳过
                    continue
                lam_var_d[k, t] = _Val(row["lam_job"])
                p_proc_d[k, t]  = _Val(row["p_proc_job"])
                pdc_e_d[k, t]   = _Val(row["pdc_kW"])

                Dk = int(tau[k])
                for d in range(Dk + 1):
                    qdc_d[k, t, d]   = _Val(row.get(f"q_d{d}", 0.0))
                    rdc_d[k, t, d]   = _Val(row.get(f"r_d{d}", 0.0))
                    p_age_d[k, t, d] = _Val(row.get(f"p_age_d{d}", 0.0))

                # 迁移量
                for (km, mm) in arcs:
                    if km == k:
                        for d in range(Dk + 1):
                            col = f"y_mig_{km}to{mm}_d{d}"
                            val = row.get(col, 0.0)
                            y_mig_d[km, mm, t, d] = _Val(float(val) if pd.notna(val) else 0.0)

    # ---- 从 capacity CSV 读取承载力 ----
    hct_d = {}      # 时序承载力: key=t -> _Val(capacity_kW)
    hc_val = 0.0    # 点承载力: 全时段最小值
    cap_path = os.path.join(output_dir, f"{model_type}_capacity.csv")
    if os.path.exists(cap_path):
        df_cap = pd.read_csv(cap_path)
        if "capacity_kW" in df_cap.columns:
            for _, row in df_cap.iterrows():
                hct_d[int(row["t"])] = _Val(row["capacity_kW"])
            hc_val = df_cap["capacity_kW"].min()
    # 如果 capacity CSV 不存在，从 pdc_e 汇总
    if not hct_d and K:
        for t in range(T):
            total = sum(pdc_e_d[k, t].X for k in K)
            hct_d[t] = _Val(total)
        hc_val = min(hct_d[t].X for t in range(T))

    fake_model = _FakeModel(obj_val=hc_val)

    # ---- 组装 results 字典（同时包含 hc 和 hct，兼容两种模型）----
    results = dict(
        model=fake_model,
        T=T, N=N, E=E, ppc_0=ppc_0, num_gen=num_gen,
        P=P_var, Q=Q_var, l=l_var, v=v_var, p=p_var, q=q_var,
        P_g=P_g_var, Q_g=Q_g_var,
        lam_var=lam_var_d, p_proc=p_proc_d, pdc_e=pdc_e_d,
        qdc=qdc_d if qdc_d else None,
        rdc=rdc_d if rdc_d else None,
        p_age=p_age_d if p_age_d else None,
        y_mig=y_mig_d if y_mig_d else None,
        DC_data=DC_data, K=K, D=D, arcs=arcs,
        dc_bus_0=dc_bus_0, DC_at_bus=DC_at_bus,
        hc=_Val(hc_val),     # 点承载力模型（标量）
        hct=hct_d,            # 时序承载力模型（按时段）
    )

    print(f"[LOADED] {model_type} 结果已从 {output_dir}/ 读取（T={T}）。")
    return results


def _read_npz_object(bundle, key: str, default=None):
    if key not in bundle.files:
        return default
    arr = bundle[key]
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        try:
            return arr.item()
        except ValueError:
            if arr.size == 1:
                return arr.reshape(-1)[0]
            return arr.tolist()
    return arr


def _wrap_var_dict(data):
    if data is None:
        return None
    return {k: _Val(v) for k, v in data.items()}


def _load_results_npz(output_dir: str, model_type: str):
    npz_path = _results_npz_path(output_dir, model_type)
    if not npz_path.exists():
        return None

    with np.load(npz_path, allow_pickle=True) as bundle:
        meta = _read_npz_object(bundle, "meta", {}) or {}
        ppc_0 = _read_npz_object(bundle, "ppc_0", {}) or {}
        DC_data = _read_npz_object(bundle, "DC_data", None)

        T = int(meta.get("T", 0))
        N = list(meta.get("N", []))
        E = [tuple(edge) for edge in meta.get("E", [])]
        num_gen = int(meta.get("num_gen", 0))
        K = list(meta.get("K", []))
        D = int(meta.get("D", 0))
        arcs = [tuple(arc) for arc in meta.get("arcs", [])]
        dc_bus_0 = list(meta.get("dc_bus_0", []))
        DC_at_bus = dict(meta.get("DC_at_bus", {j: [] for j in N}))

        P_var = _wrap_var_dict(_read_npz_object(bundle, "P", {}))
        Q_var = _wrap_var_dict(_read_npz_object(bundle, "Q", {}))
        l_var = _wrap_var_dict(_read_npz_object(bundle, "l", {}))
        v_var = _wrap_var_dict(_read_npz_object(bundle, "v", {}))
        p_var = _wrap_var_dict(_read_npz_object(bundle, "p", {}))
        q_var = _wrap_var_dict(_read_npz_object(bundle, "q", {}))
        P_g_var = _wrap_var_dict(_read_npz_object(bundle, "P_g", {}))
        Q_g_var = _wrap_var_dict(_read_npz_object(bundle, "Q_g", {}))

        lam_var_d = _wrap_var_dict(_read_npz_object(bundle, "lam_var", None))
        p_proc_d = _wrap_var_dict(_read_npz_object(bundle, "p_proc", None))
        pdc_e_d = _wrap_var_dict(_read_npz_object(bundle, "pdc_e", None))
        qdc_d = _wrap_var_dict(_read_npz_object(bundle, "qdc", None))
        rdc_d = _wrap_var_dict(_read_npz_object(bundle, "rdc", None))
        p_age_d = _wrap_var_dict(_read_npz_object(bundle, "p_age", None))
        y_mig_d = _wrap_var_dict(_read_npz_object(bundle, "y_mig", None))

        hc_arr = bundle["hc"] if "hc" in bundle.files else np.array([np.nan], dtype=float)
        hc_val = float(hc_arr[0]) if hc_arr.size else np.nan

        hct_d = {}
        if pdc_e_d is not None and K:
            for t in range(T):
                total = sum(pdc_e_d[k, t].X for k in K)
                hct_d[t] = _Val(total)

        model_status = int(meta.get("model_status", GRB.OPTIMAL))
        model_obj_val = float(meta.get("model_obj_val", 0.0))
        fake_model = _FakeModel(obj_val=model_obj_val, status=model_status)

        results = dict(
            model=fake_model,
            T=T,
            N=N,
            E=E,
            ppc_0=ppc_0,
            num_gen=num_gen,
            P=P_var,
            Q=Q_var,
            l=l_var,
            v=v_var,
            p=p_var,
            q=q_var,
            P_g=P_g_var,
            Q_g=Q_g_var,
            lam_var=lam_var_d,
            p_proc=p_proc_d,
            pdc_e=pdc_e_d,
            qdc=qdc_d,
            rdc=rdc_d,
            p_age=p_age_d,
            y_mig=y_mig_d,
            DC_data=DC_data,
            K=K,
            D=D,
            arcs=arcs,
            dc_bus_0=dc_bus_0,
            DC_at_bus=DC_at_bus,
            hc=_Val(hc_val),
            hct=hct_d,
            socp_gap_metrics=_read_npz_object(bundle, "socp_gap_metrics", {}) or {},
        )

    print(f"[LOADED] {model_type} 结果已从 {npz_path} 读取（T={T}）。")
    return results


def save_results(results, model_type: str, output_dir: str | None = None, debug_csv: bool = False):
    """保存求解结果，默认写入 NPZ；可选导出调试 CSV。"""
    if results is None:
        print(f"[SKIP] {model_type}: 无可行解，跳过保存。")
        return

    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    npz_path = _save_results_npz(results, model_type, output_dir)
    if debug_csv:
        _save_results_csv_debug(results, model_type, output_dir)
        print(f"[SAVED] {model_type} 结果已保存至 {npz_path}，并导出调试 CSV。")
    else:
        print(f"[SAVED] {model_type} 结果已保存至 {npz_path}。")


def load_results(output_dir: str, model_type: str):
    """读取结果，优先 NPZ，若不存在则回退到旧版 CSV。"""
    npz_results = _load_results_npz(output_dir, model_type)
    if npz_results is not None:
        return npz_results

    print(f"[INFO] 未找到 {model_type}{RESULTS_NPZ_SUFFIX}，回退到 CSV 兼容读取。")
    return _load_results_csv_legacy(output_dir, model_type)


# ===========================================================
# SECTION 4: 结果摘要
# ===========================================================
def print_scop_relaxation_gap(results_socp):
    # 松弛间隙统计（slack = l·v - P²-Q²）
    T, E = results_socp["T"], results_socp["E"]
    P_s, Q_s, l_s, v_s = results_socp["P"], results_socp["Q"], results_socp["l"], results_socp["v"]

    slack_vals = []
    for t in range(T):
        for (i, j, r, x) in E:
            Pv = P_s[t,i,j,r,x].X; Qv = Q_s[t,i,j,r,x].X
            lv = l_s[t,i,j,r,x].X; vv = v_s[t,i].X
            slack_vals.append(lv*vv - Pv**2 - Qv**2)

    slack_arr = np.array(slack_vals)
    print(f"\n  SOCP 松弛间隙统计（slack = l·v - P²-Q²）:")
    print(f"    最大值 = {slack_arr.max():.4e}")
    print(f"    平均值 = {slack_arr.mean():.4e}")
    print(f"    总和   = {slack_arr.sum():.4e}")
    tight = slack_arr.max() < 1e-6
    print(f"    结论   : {'松弛紧 (tight relaxation)' if tight else '松弛不紧'}")
    return slack_arr

def print_summary(results_socp, results_ac):
    """打印两模型的目标函数、松弛间隙统计。"""
    print("\n" + "="*80)
    print("模型对比摘要")
    print("="*80)

    for tag, res in [("SOCP", results_socp), ("AC", results_ac)]:
        if res is None:
            print(f"  {tag}: 无解")
            continue
        m = res["model"]
        status_str = "最优" if m.Status == GRB.OPTIMAL else f"Status={m.Status}"
        print(f"  {tag}: 状态={status_str}  目标值={m.ObjVal:.10f}")

    if results_socp is None or results_ac is None:
        return

    obj_s = results_socp["model"].ObjVal
    obj_a = results_ac["model"].ObjVal
    print(f"\n  目标值差异 |SOCP - AC| = {abs(obj_s-obj_a):.4e}")
    if abs(obj_a) > 1e-12:
        print(f"  相对差异           = {abs(obj_s-obj_a)/abs(obj_a)*100:.6f}%")

    # 松弛间隙统计（slack = l·v - P²-Q²）
    T, E = results_socp["T"], results_socp["E"]
    P_s, Q_s, l_s, v_s = results_socp["P"], results_socp["Q"], results_socp["l"], results_socp["v"]

    slack_vals = []
    for t in range(T):
        for (i, j, r, x) in E:
            Pv = P_s[t,i,j,r,x].X; Qv = Q_s[t,i,j,r,x].X
            lv = l_s[t,i,j,r,x].X; vv = v_s[t,i].X
            slack_vals.append(lv*vv - Pv**2 - Qv**2)

    slack_arr = np.array(slack_vals)
    print(f"\n  SOCP 松弛间隙统计（slack = l·v - P²-Q²）:")
    print(f"    最大值 = {slack_arr.max():.4e}")
    print(f"    平均值 = {slack_arr.mean():.4e}")
    print(f"    总和   = {slack_arr.sum():.4e}")
    tight = slack_arr.max() < 1e-6
    print(f"    结论   : {'松弛紧 (tight relaxation)' if tight else '松弛不紧'}")

    # 承载力统计
    K_s = results_socp.get("K", [])
    if K_s:
        # ---- hc（点承载力，标量：全时段最小承载功率）----
        hc_s = results_socp.get("hc")
        hc_a = results_ac.get("hc") if results_ac else None
        if hc_s is not None:
            val_s = hc_s.X if hasattr(hc_s, "X") else float(hc_s)
            print(f"\n  点承载力 hc（全时段最小承载功率）:")
            print(f"    SOCP hc = {val_s:.2f} kW")
            if hc_a is not None:
                val_a = hc_a.X if hasattr(hc_a, "X") else float(hc_a)
                print(f"    AC   hc = {val_a:.2f} kW")
                print(f"    差异 |SOCP-AC| = {abs(val_s - val_a):.4e} kW")

        # ---- hct（时序承载力，按时段）----
        hct_s = results_socp.get("hct")
        hct_a = results_ac.get("hct") if results_ac else None
        if hct_s is not None and len(hct_s) > 0:
            print(f"\n  时序承载力 hct（每时段配网承载功率，kW）:")
            print(f"  {'时段':<6} {'SOCP (kW)':>14}  {'AC (kW)':>14}")
            print(f"  {'-'*40}")
            for t in range(T):
                cs = hct_s[t].X if hasattr(hct_s[t], "X") else float(hct_s[t])
                ca = (hct_a[t].X if hasattr(hct_a[t], "X") else float(hct_a[t])) if hct_a else float("nan")
                print(f"  t={t:<4} {cs:>14.2f}  {ca:>14.2f}")
            tot_s = sum(hct_s[t].X if hasattr(hct_s[t], "X") else float(hct_s[t]) for t in range(T))
            tot_a = sum(hct_a[t].X if hasattr(hct_a[t], "X") else float(hct_a[t]) for t in range(T)) if hct_a else float("nan")
            avg_s = tot_s / T
            avg_a = tot_a / T if hct_a else float("nan")
            print(f"  {'-'*40}")
            print(f"  {'合计':<6} {tot_s:>14.2f}  {tot_a:>14.2f}")
            print(f"  {'平均':<6} {avg_s:>14.2f}  {avg_a:>14.2f}")


# ===========================================================
# SECTION 5: 可视化
# ===========================================================

def _get_array(results, key, shape_k, shape_t, shape_d=None):
    """从 results 中提取决策变量数组（避免重复代码）。"""
    var = results.get(key)
    if var is None:
        return None
    K, T = shape_k, shape_t
    if shape_d is None:
        arr = np.array([[var[k, t].X for t in range(T)] for k in range(K)])
    else:
        D = shape_d
        arr = np.array([[[var[k, t, d].X for d in range(D+1)] for t in range(T)] for k in range(K)])
    return arr

def visualize_one(results_socp):
    """
    可视化 SOCP 模型结果，仅绘制 SOCP 单一模型的决策变量，共生成以下图片：
      1. branch_timeseries.png     — 各支路 P/Q/l 随时段变化
      2. bus_voltage_timeseries.png— 各节点电压随时段变化
      3. gen_timeseries.png        — 发电机出力随时段变化
      4. dc_power_timeseries.png   — IDC 用电功率随时段变化
      5. dc_queue_heatmap.png      — IDC 各级队列 q/r/p_age 热力图（每个 DC 一组）
      6. dc_migration.png          — 任务迁移量随时段变化
      7. dc_timeseries.png         — IDC 功率随时段变化
      8. capacity_timeseries.png   — 配网承载力 C_t = Σ P^{IDC}_{t,k} 随时段变化
    """
    if results_socp is None:
        print("[VIZ] 缺少 SOCP 结果，无法可视化。")
        return

    # ----------------------------------------------------------
    # 图1：各支路 l（电流平方）随时段变化
    # ----------------------------------------------------------
    def make_fig_branch(res_s):
        T, E = res_s["T"], res_s["E"]
        t_ax = range(T)
        # 只绘前10条支路（避免过于拥挤）
        E_plot = E[:min(10, len(E))]

        fig, axes = plt.subplots(3, 1, figsize=(12, 10))

        ax = axes[0]
        for (i, j, r, x) in E_plot:
            vals = [res_s["P"][t,i,j,r,x].X * res_s["ppc_0"]["baseMVA"] for t in t_ax]
            ax.plot(t_ax, vals, marker="o", ms=4, label=f"{i+1}→{j+1}")
        ax.set(xlabel="时段", ylabel="有功功率 P (MW)", title="SOCP 支路有功功率随时段")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

        ax = axes[1]
        for (i, j, r, x) in E_plot:
            vals = [res_s["Q"][t,i,j,r,x].X * res_s["ppc_0"]["baseMVA"] for t in t_ax]
            ax.plot(t_ax, vals, marker="o", ms=4, label=f"{i+1}→{j+1}")
        ax.set(xlabel="时段", ylabel="无功功率 Q (MVar)", title="SOCP 支路无功功率随时段")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

        ax = axes[2]
        for (i, j, r, x) in E_plot:
            vals = [res_s["l"][t,i,j,r,x].X for t in t_ax]
            ax.plot(t_ax, vals, marker="o", ms=4, label=f"{i+1}→{j+1}")
        ax.set(xlabel="时段", ylabel="电流平方 l (p.u.)", title="SOCP 支路电流平方随时段")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

        fig.tight_layout()
        path = f"{output_dir}/SOCP_branch_timeseries.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_branch(results_socp)

    # ----------------------------------------------------------
    # 图2：各节点电压随时段变化
    # ----------------------------------------------------------
    def make_fig_voltage(res_s):
        T, N = res_s["T"], res_s["N"]
        t_ax = range(T)
        N_plot = N[:min(15, len(N))]

        fig, ax = plt.subplots(figsize=(12, 5))
        for j in N_plot:
            vals = [np.sqrt(max(res_s["v"][t,j].X, 0)) for t in t_ax]
            ax.plot(t_ax, vals, marker="o", ms=4, label=f"Bus{j+1}")
        ax.axhline(0.9, color="gray", ls=":", lw=1.5, label="限值")
        ax.axhline(1.1, color="gray", ls=":", lw=1.5)
        ax.set(xlabel="时段", ylabel="电压幅值 (p.u.)", title="SOCP 节点电压幅值随时段")
        ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3)
        fig.tight_layout()
        path = f"{output_dir}/SOCP_bus_voltage_timeseries.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_voltage(results_socp)

    # ----------------------------------------------------------
    # 图3：发电机出力随时段变化
    # ----------------------------------------------------------
    def make_fig_gen(res_s):
        T, num_gen = res_s["T"], res_s["num_gen"]
        baseMVA = res_s["ppc_0"]["baseMVA"]
        t_ax = range(T)

        fig, axes = plt.subplots(2, 1, figsize=(10, 7))
        for g in range(num_gen):
            Pg = [res_s["P_g"][t,g].X * baseMVA for t in t_ax]
            Qg = [res_s["Q_g"][t,g].X * baseMVA for t in t_ax]
            axes[0].plot(t_ax, Pg, marker="o", ms=5, label=f"Gen{g}")
            axes[1].plot(t_ax, Qg, marker="s", ms=5, label=f"Gen{g}")
        axes[0].set(xlabel="时段", ylabel="有功出力 (MW)",  title="SOCP 发电机有功出力")
        axes[1].set(xlabel="时段", ylabel="无功出力 (MVar)", title="SOCP 发电机无功出力")
        for ax in axes:
            ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout()
        path = f"{output_dir}/SOCP_gen_timeseries.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_gen(results_socp)

    # ----------------------------------------------------------
    # 以下图表仅在 DC_data 存在时绘制
    # ----------------------------------------------------------
    dc_ok = (results_socp is not None and results_socp["DC_data"] is not None
             and results_socp["K"])

    if not dc_ok:
        print("[VIZ] 未检测到 DC 数据，跳过 IDC 相关图表。")
        return

    # ----------------------------------------------------------
    # 图4：IDC 用电功率 + 总处理量随时段变化
    # ----------------------------------------------------------
    def make_fig_dc_power(res_s):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        t_ax = np.arange(res_s["T"])
        K = res_s["K"]

        pdc_arr  = np.array([[res_s["pdc_e"][k,t].X  for t in t_ax] for k in K])
        proc_arr = np.array([[res_s["p_proc"][k,t].X for t in t_ax] for k in K])
        tot_pdc  = pdc_arr.sum(axis=0)

        ax = axes[0]
        for k in K:
            ax.plot(t_ax, pdc_arr[k], marker="o", ms=5, label=f"DC{k}")
        ax.plot(t_ax, tot_pdc, "k--", marker="D", ms=5, lw=2, label="Total")
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        ax.set(xlabel="时段", ylabel="用电功率 (kW)", title="SOCP IDC 用电功率")
        ax.legend(); ax.grid(alpha=0.3)

        ax = axes[1]
        for k in K:
            ax.plot(t_ax, proc_arr[k], marker="s", ms=5, label=f"DC{k}")
        ax.set(xlabel="时段", ylabel="处理量 (job/period)", title="SOCP IDC 处理量 p_proc")
        ax.legend(); ax.grid(alpha=0.3)

        fig.tight_layout()
        path = f"{output_dir}/SOCP_dc_power_timeseries.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_dc_power(results_socp)

    # ----------------------------------------------------------
    # 图5：IDC 队列热力图（q / r / p_age 各级随时段的热力图）
    # ----------------------------------------------------------
    def make_fig_dc_queue(res_s):
        if res_s["qdc"] is None:
            return
        T, K = res_s["T"], res_s["K"]
        tau = np.array(res_s["DC_data"]["tau_max"], dtype=int)

        for k in K:
            Dk = int(tau[k])
            # 构造矩阵：行=级别 d，列=时段 t
            q_mat = np.array([[res_s["qdc"][k,t,d].X   for t in range(T)] for d in range(Dk+1)])
            r_mat = np.array([[res_s["rdc"][k,t,d].X   for t in range(T)] for d in range(Dk+1)])
            p_mat = np.array([[res_s["p_age"][k,t,d].X for t in range(T)] for d in range(Dk+1)])

            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for ax, mat, title in zip(axes,
                                      [q_mat, r_mat, p_mat],
                                      [f"q^(d) 队列到达 (DC{k})",
                                       f"r^(d) 队列剩余 (DC{k})",
                                       f"p_age^(d) 本地处理 (DC{k})"]):
                im = ax.imshow(mat, aspect="auto", origin="lower", cmap="YlOrRd")
                plt.colorbar(im, ax=ax)
                ax.set(xlabel="时段 t", ylabel="缓存级别 d", title=f"SOCP {title}")
                ax.set_xticks(range(T))
                ax.set_yticks(range(Dk+1))

            fig.suptitle(f"SOCP DC{k} 多级队列分布")
            fig.tight_layout()
            path = f"{output_dir}/SOCP_dc{k}_queue_heatmap.png"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"[VIZ] 已保存 {path}")

    make_fig_dc_queue(results_socp)

    # ----------------------------------------------------------
    # 图6：任务迁移量随时段变化
    # ----------------------------------------------------------
    def make_fig_migration(res_s):
        if res_s["y_mig"] is None or not res_s["arcs"]:
            return
        T, D, arcs = res_s["T"], res_s["D"], res_s["arcs"]
        t_ax = range(T)

        fig, axes = plt.subplots(len(arcs), 1, figsize=(10, 4*len(arcs)), squeeze=False)
        for row, (km, mm) in enumerate(arcs):
            ax = axes[row, 0]
            for d in range(D+1):
                vals = [res_s["y_mig"][km,mm,t,d].X for t in t_ax]
                ax.bar([t + d*0.15 for t in t_ax], vals, width=0.14,
                       label=f"d={d}", alpha=0.8)
            ax.set(xlabel="时段", ylabel="迁移量 (job/period)",
                   title=f"SOCP 任务迁移 DC{km}→DC{mm}")
            ax.legend(); ax.grid(alpha=0.3, axis="y")

        fig.tight_layout()
        path = f"{output_dir}/SOCP_dc_migration.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_migration(results_socp)

    # ----------------------------------------------------------
    # 图7：IDC 功率随时段变化
    # ----------------------------------------------------------
    def make_fig_dc_timeseries(res_s):
        T, K = res_s["T"], res_s["K"]
        t_ax = np.arange(T)

        pdc_s = np.array([[res_s["pdc_e"][k,t].X for t in t_ax] for k in K])
        tot_s = pdc_s.sum(axis=0)

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        ax = axes[0]
        ax.plot(t_ax, tot_s, "b-o", lw=2, ms=5, label="SOCP Total")
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        ax.set(ylabel="IDC 总功率 (kW)", title="IDC 总有功功率随时段")
        ax.legend(); ax.grid(alpha=0.3)

        ax = axes[1]
        colors = ["#1f77b4", "#ff7f0e"]
        for k in K:
            ax.plot(t_ax, pdc_s[k], marker="o", color=colors[k%2],
                    lw=1.5, label=f"SOCP DC{k}")
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        ax.set(xlabel="时段", ylabel="IDC 分中心功率 (kW)", title="IDC 各分中心功率随时段")
        ax.legend(ncol=2); ax.grid(alpha=0.3)

        fig.tight_layout()
        path = f"{output_dir}/SOCP_dc_timeseries.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_dc_timeseries(results_socp)

    # ----------------------------------------------------------
    # 图8：配网承载力随时段变化（C_t = Σ_k P^{IDC}_{t,k}）
    # ----------------------------------------------------------
    def make_fig_capacity(res_s):
        T_val = res_s["T"]
        K_val = res_s["K"]
        t_ax  = np.arange(T_val)

        cap_s = np.array([sum(res_s["pdc_e"][k, t].X for k in K_val) for t in t_ax])

        # 各 DC 分量
        pdc_s = np.array([[res_s["pdc_e"][k, t].X for t in t_ax] for k in K_val])

        # λ 最优值（任务到达量）
        lam_s = np.array([[res_s["lam_var"][k, t].X for t in t_ax] for k in K_val])

        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

        # 子图1：承载力
        ax = axes[0]
        ax.plot(t_ax, cap_s, "b-o", lw=2, ms=6, label="SOCP 总承载力")
        ax.fill_between(t_ax, 0, cap_s, alpha=0.12, color="blue")
        # 添加 hcgloble 参考线（承载力阈值）
        threshold = hcgloble_override if hcgloble_override is not None else hcgloble
        ax.axhline(threshold, color="red", ls="--", lw=1.5,
                   label=f"hcgloble = {threshold:.0f} kW")
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        ax.set(ylabel="承载功率 C_t (kW)",
               title="配网对算力中心的最大承载力 $C_t = \\sum_k P^{\\mathrm{IDC}}_{t,k}$")
        ax.legend(); ax.grid(alpha=0.3)

        # 子图2：各 DC 承载功率分解
        ax = axes[1]
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for k in K_val:
            ax.bar(t_ax + k * 0.35 / len(K_val), pdc_s[k],
                   width=0.3 / len(K_val), color=colors[k % len(colors)],
                   label=f"SOCP DC{k} (Bus{int(res_s['DC_data']['bus'][k])})",
                   alpha=0.85)
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        ax.set(ylabel="各 DC 承载功率 (kW)", title="各算力中心承载功率分解")
        ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3, axis="y")

        # 子图3：最优任务到达量 λ_{t,u}
        ax = axes[2]
        for k in K_val:
            ax.plot(t_ax, lam_s[k], marker="o", ms=5, lw=1.5,
                    color=colors[k % len(colors)],
                    label=f"SOCP λ DC{k}")
        ax.set(xlabel="时段 t", ylabel="任务到达量 λ (job/period)",
               title="最优任务到达量 $\\lambda_{t,u}$（决策变量）")
        ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)

        fig.tight_layout()
        path = f"{output_dir}/SOCP_capacity_timeseries.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[VIZ] 已保存 {path}")

    make_fig_capacity(results_socp)

    print("\n[VIZ] SOCP 单一模型可视化图片已保存完毕。")


# ===========================================================
# MAIN
# ===========================================================

if __name__ == "__main__":
    import sys

    # ---- 0. 支持通过命令行参数动态加载敏感性分析结果 ----
    # 用法: python SCOP_HCT.py [bmax] [tau_max]
    if len(sys.argv) > 1:
        try:
            bmax = float(sys.argv[1])
            tau_max = int(sys.argv[2]) if len(sys.argv) > 2 else None
            print(f"[INFO] 从命令行参数加载 hcgloble (bmax={bmax}, tau_max={tau_max})")
            set_hcgloble(bmax, tau_max)
        except (ValueError, IndexError) as e:
            print(f"[WARNING] 无法解析命令行参数: {e}")

    # ---- 1. 输入 ----
    ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs = load_network_data()

    # ---- 2. 处理（构建 + 求解）----
    model_socp, results_socp = build_and_solve(
        "SOCP", ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs
    )

    # ---- 3. 输出文件保存 ----
    save_results(results_socp, "SOCP")
    # save_results(results_ac,   "AC")
    results_socp = load_results(OUTPUT_DIR,"SOCP")
    # ---- 4. 结果摘要 ----
    print_scop_relaxation_gap(results_socp)
    # ---- 5. 可视化 ----
    visualize_one(results_socp)