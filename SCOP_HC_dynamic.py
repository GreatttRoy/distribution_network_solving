"""Dynamic workflow wrapper (delegates implementation to functions.core)."""

from functions.core.optimization_dynamic import OUTPUT_DIR, build_and_solve, load_network_data
from functions.core.optimization_dynamic import load_results, save_results
from functions.core.optimization_dynamic import load_sensitivity_hc, print_scop_relaxation_gap, print_summary
from functions.core.optimization_dynamic import set_hcgloble, visualize_one

__all__ = [
    "OUTPUT_DIR",
    "load_network_data",
    "build_and_solve",
    "save_results",
    "load_results",
    "set_hcgloble",
    "load_sensitivity_hc",
    "print_scop_relaxation_gap",
    "print_summary",
    "visualize_one",
]


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        try:
            bmax = float(sys.argv[1])
            tau_max = int(sys.argv[2]) if len(sys.argv) > 2 else None
            print(f"[INFO] 从命令行参数加载 hcgloble (bmax={bmax}, tau_max={tau_max})")
            set_hcgloble(bmax, tau_max)
        except (ValueError, IndexError) as e:
            print(f"[WARNING] 无法解析命令行参数: {e}")

    ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs = load_network_data()
    model_socp, results_socp = build_and_solve(
        "SOCP", ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs
    )
    save_results(results_socp, "SOCP")
    results_socp = load_results(OUTPUT_DIR, "SOCP")
    print_scop_relaxation_gap(results_socp)
    visualize_one(results_socp)
