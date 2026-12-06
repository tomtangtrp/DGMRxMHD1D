# DGMRxMHD 1D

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
python -m pip install \
  "numpy>=1.26" "pandas>=2.1" "h5py>=3.10" "matplotlib>=3.8" \
  "jax>=0.4.38,!=0.7.0,!=0.7.1,<0.13" "optimistix>=0.1.0,<0.2" \
  "pytest>=8.3,<10"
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

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg python -m pytest tests/src/test_integration.py
```

The tests cover profile imports, retained failed attempts, diagnostic and HDF5
output, plotting, and CLI archives. A separate comparison with `jaxspec_ai`
runs when that reference package is available and is otherwise skipped.
Numerical convergence checks distinguish algebraic residuals from finite-DG
force-balance errors.

## AI-use acknowledgment

OpenAI's ChatGPT and Codex assisted with portions of the JAX/Optimistix
implementation, code refactoring, documentation, and validation scripts.
AI assistance is part of the development process; responsibility for reviewing
the code, validating the numerical results, and interpreting the science
remains with the project author.
