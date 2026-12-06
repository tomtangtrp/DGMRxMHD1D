"""Reviewed JAX/Optimistix solver for the one-dimensional DG MRxMHD model.

Numerical API imports enable float64 through ``equilibrium``. Exports are
loaded on first use so ``src.reference`` and ``src.generate_profile`` remain
usable with their NumPy dependencies alone.
"""

from importlib import import_module


__all__ = [
    "Discretization",
    "EquilibriumSolution",
    "Operators",
    "Parameters",
    "assemble",
    "load_profile",
    "magnetic_energy",
    "raw_residual",
    "recover_Bz",
    "residual",
    "rhs",
    "solve_equilibrium",
    "solve_profile",
    "EquilibriumAttempt",
    "attempt_equilibrium",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = "attempts" if name in {"EquilibriumAttempt", "attempt_equilibrium"} else "equilibrium"
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
