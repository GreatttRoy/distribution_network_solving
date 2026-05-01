"""Network-data accessors for stable/dynamic workflows."""

from functions.core.optimization_dynamic import load_network_data as load_dynamic_network_data
from functions.core.optimization_stable import load_network_data as load_stable_network_data

__all__ = ["load_stable_network_data", "load_dynamic_network_data"]
