# DGMRxMHD 1D

[![README check](https://github.com/tomtangtrp/DGMRxMHD1D/actions/workflows/readme-check.yml/badge.svg?branch=main&event=push)](https://github.com/tomtangtrp/DGMRxMHD1D/actions/workflows/readme-check.yml)

A one-dimensional Cartesian multi-region relaxed MHD equilibrium solver using
nodal interior-penalty discontinuous Galerkin methods, JAX, and Optimistix.
The model includes plasma regions and a final vacuum region. The implementation
uses reconstructed interface traces for the nonlinear solve and regional
Helmholtz solves to recover the second magnetic-field component.

The repository contains the reviewed implementation in `src/`, plotting tools
for saved results in `tools/plotting/`, and focused tests in `tests/src/`.
The NumPy and AI-reference implementations, manuscript, and other research
workspace files are maintained separately and are not required to run this
checkout. See [src/README.md](src/README.md) for the mathematical conventions,
module layout, differentiation API, and inspection of unsuccessful solves.

## Setup

Use Python 3.11 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Run the following commands from the checkout root. CPU execution is sufficient
for the small examples. The solver API enables JAX float64; the reference-element
and profile-generation modules can also be used without loading JAX.

## Generate, solve, and plot

Generate a profile with two plasma regions and one vacuum region:

```bash
python -m src.generate_profile --volumes 2 --output-dir results/profiles

JAX_PLATFORMS=cpu python -m src \
  --profile results/profiles/PreSPEC_nvol=3_id=18.csv \
  --degree 3 --elements-per-region 2 --output results/equilibrium.npz

MPLBACKEND=Agg python -m tools.plotting.plot_equilibrium \
  results/equilibrium.npz --output results/equilibrium.png
```

The generator refuses to overwrite existing inputs unless `--overwrite` is
supplied. Generated inputs, result archives, figures, and virtual environments
are excluded from Git.

The CLI reports nonlinear iterations, scaled and relative raw algebraic
residuals, force balance, and magnetic energy. Archives use `By` and `Bz` for
the magnetic-field components. DG element endpoints remain duplicated;
plotting draws each element separately. The shared field plotter also accepts
lowercase field names from older reference archives.

## Python API

```python
from src import Discretization, load_profile, solve_equilibrium

params = load_profile("results/profiles/PreSPEC_nvol=3_id=18.csv")
space = Discretization(degree=3, elements_per_region=2)
solution = solve_equilibrium(params, space)
By, Bz = solution.By, solution.Bz
```

The solver supports JIT compilation and implicit differentiation. Geometry and
parameter-dependent operators retain their dependence in the differentiated
computation. Analytic-adjoint derivations and Jacobian convergence studies
remain future work.

## Validation

The [SPEC cross-code verification example](examples/spec/README.md) compares
the DG fields with SPEC on fixed plasma interfaces. It includes the input
files, mesh refinement study and plotting commands for three slab experiments.
Only this example requires a separate SPEC executable.

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg python -m pytest tests/src/test_integration.py
```

The tests cover profile imports, retained failed attempts, diagnostic and HDF5
output, plotting, and CLI archives. A separate comparison with `jaxspec_ai`
runs when that reference package is available and is otherwise skipped.
Numerical convergence checks distinguish algebraic residuals from finite-DG
force-balance errors.

[README check](https://github.com/tomtangtrp/DGMRxMHD1D/actions/workflows/readme-check.yml)
runs on every push and pull request, and can also be started manually from the
Actions tab. Each job uses a fresh Ubuntu checkout and virtual environment with
Python 3.11 or 3.13, installs `requirements.txt`, checks dependency consistency,
executes the generate/solve/plot commands above, and runs the focused tests with
CPU JAX, float64, and noninteractive plotting. A standalone checkout is expected
to pass four tests and skip the optional AI-reference comparison.

Each run saves the generated profile, solution archive, plot, solver report,
installed dependency versions, and JUnit test report as downloadable artifacts
for 14 days. These checks validate the documented checkout workflow; analytic
adjoints and Jacobian convergence studies remain outside their scope.

## AI-use acknowledgment

All source code in this project was originally written by **Rongping Tang**.
**GPT6-Astra** subsequently assisted with improvements to the JAX implementation
and overall code refinement. Rongping Tang remains responsible for reviewing
the changes, validating the numerical results, and interpreting the science.
