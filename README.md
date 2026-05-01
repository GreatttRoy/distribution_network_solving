# SCOP_HC（重构版）

配电网承载力评估代码，已重构为 **input / functions / output** 三层：
- `input/`：数据与参数入口（可调参数集中在这里）
- `functions/`：核心实现代码（稳定/动态主流程与灵敏度流程）
- `output/`：稳定/动态结果输出目录

---

## 1. 目录结构

```text
code/SCOP_HC/
├── input/
│   ├── scenarios.csv
│   ├── shared/
│   │   └── case33_8.py
│   ├── stable/
│   │   ├── run_params.py
│   │   └── sensitivity_grid.py
│   └── dynamic/
│       ├── run_params.py
│       ├── sensitivity_grid.py
│       └── hc_source.py
├── functions/
│   ├── core/
│   │   ├── optimization_stable.py
│   │   ├── optimization_dynamic.py
│   │   ├── sensitivity_stable.py
│   │   ├── sensitivity_dynamic.py
│   │   ├── scenario_generator.py
│   │   ├── network_data.py
│   │   ├── metrics.py
│   │   ├── results_io.py
│   │   ├── plotting_stable.py
│   │   ├── plotting_dynamic.py
│   │   └── plotting_sensitivity.py
│   └── utils/
│       ├── parallel.py
│       ├── io.py
│       └── paths.py
├── output/
│   ├── stable/
│   │   ├── run/
│   │   ├── sensitivity/
│   │   └── multi_scenario/
│   └── dynamic/
│       ├── run/
│       ├── sensitivity/
│       └── multi_scenario/
├── SCOP_HC_stable.py            # 薄入口 wrapper
├── SCOP_HC_dynamic.py           # 薄入口 wrapper
├── SCOP_HC_stable_multi.py      # 稳态多场景入口
├── SCOP_HC_dynamic_multi.py     # 动态多场景入口
├── sensitivity_BD_Stable.py     # 薄入口 wrapper
└── sensitivity_BD_Dynamic.py    # 薄入口 wrapper
```

> 顶层 4 个 `.py` 仅保留入口兼容；真实实现在 `functions/core/*`。

---

## 2. 环境依赖

- Python 3.8+
- `numpy`
- `pandas`
- `matplotlib`
- `tqdm`
- `gurobipy`（需可用 Gurobi 许可证）

---

## 3. 运行方式

以下命令在 `code/SCOP_HC/` 目录执行。

### 3.1 稳态主流程

```bash
python SCOP_HC_stable.py
```

### 3.2 动态主流程

```bash
python SCOP_HC_dynamic.py
```

也可指定 `(bmax, tau_max)`，用于动态加载对应的 `hc`：

```bash
python SCOP_HC_dynamic.py 600 2
```

### 3.3 稳态多场景主流程

```bash
python SCOP_HC_stable_multi.py
```

### 3.4 动态多场景主流程

```bash
python SCOP_HC_dynamic_multi.py
```

> 多场景默认会按 `input/scenarios.csv` 进行组合（默认每类源 5 个场景，组合后较多），建议先在代码中设置较小 `limit` 做 smoke。

### 3.5 稳态灵敏度分析

```bash
python sensitivity_BD_Stable.py
```

### 3.6 动态灵敏度分析

```bash
python sensitivity_BD_Dynamic.py
```

---

## 4. Smoke Test（建议先跑）

### 4.1 多场景主流程 smoke（并行版，每类源1个场景 + 仅跑1个组合）

```bash
python - <<'PY'
from SCOP_HC_stable_multi import run_multi_scenario
from SCOP_HC_dynamic_multi import run_multi_scenario as run_dynamic_multi

# 稳态多场景（并行，限制2个worker）
summary_stable, hc_map = run_multi_scenario(
    scenarios_per_source=1, 
    limit=1,
    max_workers_cap=2,
    smoke_test=True
)

# 动态多场景（并行，读取稳态生成的 hc_map.npz）
summary_dynamic = run_dynamic_multi(
    scenarios_per_source=1,
    limit=1,
    max_workers_cap=2,
    smoke_test=True
)
PY
```

### 4.2 灵敏度 smoke

当前 smoke 参数在 `functions.core.sensitivity_*` 的 `run_sweep(...)` 中提供。

### 稳态 smoke

```bash
python - <<'PY'
from functions.core.sensitivity_stable import run_sweep
run_sweep(max_workers_cap=2, smoke_test=True, smoke_b_count=3, smoke_d_count=2)
PY
```

### 动态 smoke

```bash
python - <<'PY'
from functions.core.sensitivity_dynamic import run_sweep
run_sweep(max_workers_cap=2, smoke_test=True, smoke_b_count=3, smoke_d_count=2)
PY
```

---

## 5. 输出位置

### 5.1 稳态主流程
- 目录：`output/stable/run/`
- 典型输出：
  - `SOCP_results.npz`（主存储，压缩 NPZ 格式）
  - 可选调试 CSV（需显式开启 `debug_csv=True`）：
    - `SOCP_branch_t*.csv`
    - `SOCP_bus_t*.csv`
    - `SOCP_gen_t*.csv`
    - `SOCP_dc_t*.csv`
    - `SOCP_capacity.csv`
  - 若干 `SOCP_*_timeseries.png`

### 5.2 动态主流程
- 目录：`output/dynamic/run/`
- 输出类型与稳态主流程类似（默认 NPZ，可选 CSV）。

### 5.3 稳态灵敏度
- 目录：`output/stable/sensitivity/`
- 关键输出：
  - `sensitivity_results.csv`
  - `results_grid.npz`
  - `failed_cases/`
  - `hc_*` / `solve_time_*` 图像

### 5.4 动态灵敏度
- 目录：`output/dynamic/sensitivity/`
- 关键输出：
  - `sensitivity_dynamic_results.csv`
  - `results_grid.npz`
  - `failed_cases/`
  - `avg_cap_*` / `total_cap_*` / `solve_time_*` 图像

### 5.5 稳态多场景（并行版）
- 目录：`output/stable/multi_scenario/`
- 关键输出：
  - `summary.csv`（汇总元数据）
  - `hc_map.npz`（场景名 → hc_kW 映射，供动态多场景使用）
  - `scenario_<name>/SOCP_results.npz`（每个场景的完整结果）
  - 默认不生成 CSV（性能优化）

### 5.6 动态多场景（并行版）
- 目录：`output/dynamic/multi_scenario/`
- 关键输出：
  - `summary.csv`（汇总元数据）
  - `scenario_<name>/SOCP_results.npz`（每个场景的完整结果）
  - 默认不生成 CSV（性能优化）

---

## 6. 参数修改位置（只改 input）

- 稳态灵敏度网格：`input/stable/sensitivity_grid.py`
- 动态灵敏度网格：`input/dynamic/sensitivity_grid.py`
- 主流程输出与默认参数：
  - `input/stable/run_params.py`
  - `input/dynamic/run_params.py`
- 动态 `hc` 来源配置：`input/dynamic/hc_source.py`
- 场景输入数据：`input/scenarios.csv`
- 场景生成逻辑：`functions/core/scenario_generator.py`
- 网络输入数据：`input/shared/case33_8.py`（支持 `scenario` 可选覆盖）

---

## 7. 重要说明

### 7.1 存储格式优化
- **默认 NPZ 存储**：稳态/动态主流程及多场景默认使用压缩 NPZ 格式（`*_results.npz`），大幅减少 I/O 开销。
- **CSV 兼容**：`save_results(..., debug_csv=True)` 可导出调试 CSV；`load_results()` 自动兼容旧 CSV 目录。
- **多场景交互**：稳态多场景生成 `hc_map.npz`（场景名 → hc_kW），动态多场景优先读取此 NPZ（回退到 CSV）。

### 7.2 并行求解
- **多场景并行**：`SCOP_HC_stable_multi.py` 与 `SCOP_HC_dynamic_multi.py` 使用 `ProcessPoolExecutor` 并行求解。
- **参数控制**：`max_workers_cap` 限制并行进程数；`smoke_test=True` 自动限制场景数。
- **任务粒度**：每个场景作为一个独立任务，结果通过内存聚合，避免中间文件交换。

### 7.3 动态流程 hc 来源
1. 动态多场景优先读取 `output/stable/multi_scenario/hc_map.npz`。
2. 单场景动态流程默认查找 `output/stable/sensitivity/sensitivity_results.csv`。
3. 若上述文件不存在，回退到 `DEFAULT_HC_KW`（定义于 `input/dynamic/run_params.py`）。

### 7.4 代码组织
- `functions/` 不放可调参数常量；调参请改 `input/*`。
- 并行逻辑集中在 `functions/utils/parallel.py`。
- 结果序列化/反序列化在 `functions/core/optimization_*.py` 的 `_save_results_npz` / `_load_results_npz`。
