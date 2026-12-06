"""Run ``python -m src --profile PATH`` to solve a DG equilibrium."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .equilibrium import magnetic_energy, solve_profile


def main(argv=None):
    parser = argparse.ArgumentParser(description="JAX/Optimistix 1-D DG equilibrium")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--elements-per-region", type=int, default=2)
    parser.add_argument("--penalty", type=float)
    parser.add_argument("--output", type=Path, help="Optional NumPy .npz field archive")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    try:
        solution = solve_profile(
            args.profile, args.degree, args.elements_per_region, args.penalty
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    num_regions = len(solution.element_sizes) // args.elements_per_region
    diagnostics = {
        "backend": "jax-optimistix",
        "implementation": "src",
        "degree": args.degree,
        "elements_per_region": args.elements_per_region,
        "num_regions": num_regions,
        "degrees_of_freedom": int(solution.By.size),
        "iterations": int(solution.iterations),
        "initialization_iterations": int(solution.initialization_iterations),
        "scaled_residual_norm": float(solution.scaled_residual_norm),
        "relative_raw_residual": float(solution.relative_raw_residual),
        "force_balance_max": float(solution.force_balance_max),
        "magnetic_energy": float(magnetic_energy(solution)),
    }
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.output,
                **{name: np.asarray(value) for name, value in solution._asdict().items()},
                degree=args.degree,
                elements_per_region=args.elements_per_region,
                num_regions=num_regions,
                diagnostics=json.dumps(diagnostics),
            )
        except OSError as error:
            parser.error(str(error))
        diagnostics["output"] = str(args.output)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
