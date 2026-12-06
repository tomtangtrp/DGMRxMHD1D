# Reviewed DG MRxMHD solver

`src` implements the one-dimensional slab equilibrium with JAX and Optimistix.
It uses the reviewed GLL reference data, symmetric IPDG operators, reconstructed
interface loads, and regional field recovery. It is independent of `oldsrc`
and `aisrc/jaxspec_ai`.

Install the dependencies listed in the [repository README](../README.md).
From the repository root, generate an input and solve:

```bash
python -m src.generate_profile --volumes 2 --output-dir results/profiles

JAX_PLATFORMS=cpu python -m src \
  --profile results/profiles/PreSPEC_nvol=3_id=18.csv \
  --degree 3 --elements-per-region 2 --output results/equilibrium.npz

MPLBACKEND=Agg python -m tools.plotting.plot_equilibrium \
  results/equilibrium.npz --output results/equilibrium.png
```

The CLI reports solver iterations, algebraic residuals, force balance, and
magnetic energy. The NPZ archive uses `By` and `Bz`, matching the solution
fields. Its grid retains duplicated element endpoints. Shared plotting also
accepts the lowercase archive keys produced by the reference implementations.

## Modules and notation

| Module | Responsibility |
| --- | --- |
| `reference.py` | GLL nodes, weights, and reference differentiation matrix `D_hat` |
| `operators.py` | Helmholtz matrix `A`, interior-face blocks, and unit Nitsche endpoint loads |
| `equilibrium.py` | Parameters, assembly, reconstructed traces, dogleg solve, and `recover_Bz` |
| `profiles.py` | Re-exports the reviewed `Parameters` and `load_profile` definitions |
| `attempts.py` | Host-side solve that retains the actual failed stage and its iterate |
| `diagnostics.py` | Host-side field derivatives, fluxes, error diagnostics, and HDF5 output |
| `generate_profile.py` | NumPy profile generation, independent of JAX |

Magnetic-field identifiers use `By`, `Bz`, `dBy`, and `dBz`. The parameter
`origin_reference_By` is the supplied origin normalisation for Bz recovery.
It does not prescribe the trial By boundary value. The aspect ratio is
`ASPECT_RATIO = R_0/a = 2`, and magnetic permeability is normalised to one.

`assemble` builds the fixed operators for one parameter set and DG space.
`rhs` updates the reconstructed interface data and returns the endpoint load
minus the nonlinear interface contribution. The raw equation is
`A @ By - rhs(By, params, operators) = 0`. Interface averages, pressure jumps,
physical derivative factors, and the vacuum treatment follow the manuscript.
At least two elements per region keep interface load blocks disjoint.

## Callable solver and differentiation

```python
import jax
from src import Discretization, load_profile, magnetic_energy, solve_equilibrium

params = load_profile("results/profiles/PreSPEC_nvol=3_id=18.csv")
space = Discretization(degree=3, elements_per_region=2)
solution = solve_equilibrium(params, space)
By, Bz = solution.By, solution.Bz

@jax.jit
def energy(mu_1):
    changed = params._replace(mu=params.mu.at[0].set(mu_1))
    return magnetic_energy(solve_equilibrium(changed, space))

sensitivity = jax.grad(energy)(params.mu[0])
```

The numerical API enables JAX float64. Package exports load on demand, so
importing `src.reference` or `src.generate_profile` does not load JAX or
Optimistix. File parsing, diagnostics, and plotting stay outside traced kernels.

In this derivative example only mu_1 varies; fluxes, rotational transforms,
pressures, pressure jumps, geometry, and the origin reference are held fixed.
The implicit adjoint differentiates the converged discrete equation. Geometry
and parameter-dependent operators remain in the differentiated computation.
The coarse initial guess chooses a root's basin; its iteration history is
not differentiated. A regular root on the same branch is required, and
geometry variations can encounter ties in the penalty maximum.

## Inspecting an unsuccessful solve

```python
from src import attempt_equilibrium

attempt = attempt_equilibrium(params, space)
print(attempt.converged, attempt.stage, attempt.message)
By, Bz = attempt.fields.By, attempt.fields.Bz
```

`attempt.space` and `attempt.operators` describe the retained fields and
`attempt.initial_By`; `attempt.requested_space` records the requested solve.
If coarse initialisation fails, the requested solve is not run. The arrays
`coarse_By` and `coarse_Bz` align with `coarse_grid`, with status in
`coarse_converged`. Failed iterates are diagnostic data, not equilibria.

`build_diagnostics` takes the actual `By`, `Bz`, and supplied analytic arrays
`exact_By`, `exact_Bz`, `exact_dBy`, `exact_dBz`. Optional overlays use
`initial_By`, `coarse_grid`, and `coarse_By`. It never solves an equilibrium.
Its historical energy diagnostic retains the original mu weighting and
endpoint convention for comparison; it is distinct from `magnetic_energy`.
Force balance uses prescribed pressure and actual solved endpoint traces,
and can remain nonzero at finite DG resolution despite a small algebraic residual.

Focused integration checks are in `tests/src/test_integration.py`:

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg python -m pytest tests/src/test_integration.py
```

The comparison with `jaxspec_ai` is optional and is skipped when that local
reference package is unavailable. Solver, diagnostic-output, and plotting
checks run with the committed files.

See the [AI-use acknowledgment](../README.md#ai-use-acknowledgment) for the role
of AI assistance in this implementation.
