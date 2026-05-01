"""Stable workflow wrapper (delegates implementation to functions.core)."""

from functions.core.optimization_stable import OUTPUT_DIR, build_and_solve, load_network_data
from functions.core.optimization_stable import load_results, save_results
from functions.core.optimization_stable import print_scop_relaxation_gap, print_summary, visualize_one

__all__ = [
    "OUTPUT_DIR",
    "load_network_data",
    "build_and_solve",
    "save_results",
    "load_results",
    "print_scop_relaxation_gap",
    "print_summary",
    "visualize_one",
]


if __name__ == "__main__":
    ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs = load_network_data()
    model_socp, results_socp = build_and_solve(
        "SOCP", ppc_0, T, N, E, num_gen, DC_data, dc_bus_0, DC_at_bus, K, D, arcs
    )
    save_results(results_socp, "SOCP")
    results_socp = load_results(OUTPUT_DIR, "SOCP")
    print_scop_relaxation_gap(results_socp)
    visualize_one(results_socp)
