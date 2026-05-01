"""Stable sensitivity wrapper (delegates implementation to functions.core)."""

from functions.core.sensitivity_stable import plot_results, print_summary, run_sweep, solve_one

__all__ = ["solve_one", "run_sweep", "plot_results", "print_summary"]


if __name__ == "__main__":
    run_sweep()
    plot_results()
    print_summary()
