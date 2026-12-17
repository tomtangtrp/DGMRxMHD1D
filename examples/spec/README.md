# Cross-code verification with SPEC

These three experiments reproduce the slab comparisons in Sections 4.5 and
4.6. Each case has four plasma regions and a constant vacuum field in the
fifth region. The wall stays at $r_{\mathrm{wall}}=1.5$. The DG solver holds
every interface fixed.

| Experiment | SPEC input | What to check |
| --- | --- | --- |
| A | [fixed.sp](inputs/fixed.sp) | Both codes use $r_l=l/4$ for $l=1,\ldots,4$. Compare SPEC with the exact profile and refine the DG mesh against SPEC. |
| B | [move.sp](inputs/move.sp) | Starting from displaced interfaces, SPEC alone recovers the positions in A. |
| C | [new.sp](inputs/new.sp) | SPEC determines a nonuniform equilibrium from prescribed pressures, toroidal fluxes and endpoint transforms. Pass the unrounded $r_l$ and $\mu_l$ to DG and compare the independently computed fields. |

The [profile for A](inputs/PreSPEC_nvol=5_id=18.csv) also supplies the exact
solution for the check in B. The four additional input files repeat A and C
at radial degrees 6 and 8 to assess the degree-10 SPEC reference.

## Run the comparison

Install the [Python dependencies](../../requirements.txt) as described in the
[repository setup](../../README.md#setup). Set `XSPEC` to the absolute path
of your standalone [SPEC](https://github.com/PrincetonUniversity/SPEC/tree/b23a240)
executable. The reference run used SPEC 3.23, Python 3.12, JAX and jaxlib
0.10.2, Optimistix 0.1.0, NumPy 2.5.1, h5py 3.16.0 and Matplotlib 3.11.0.

Run the following commands in Bash from the repository root. The separate
run directory keeps SPEC restart files and output away from the inputs.

```bash
export XSPEC=/absolute/path/to/xspec
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
out=results/spec
mkdir -p "$out/runs"
cp examples/spec/inputs/*.sp "$out/runs/"
(
  cd "$out/runs" || exit 1
  for deck in *.sp; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$XSPEC" "$deck" > "$deck.log" 2>&1 || exit 1
  done
) &&
python -m examples.spec.generate_spec_comparison "$out/runs" "$out/data" &&
python -m tools.plotting.plot_spec_comparison --data-dir "$out/data" --output-dir "$out/figures"
```

If you already have the seven `*.sp.h5` files, pass their directory as the
first argument to the [comparison script](generate_spec_comparison.py).
The [plotter](../../tools/plotting/plot_spec_comparison.py) reads only the
saved results and writes `spec_manufactured` and `spec_nonuniform` in PDF and PNG.

## Read the results

The comparison uses cubic DG elements, $\sigma=9.5$, $N_E=2,4,8,16$ elements
per region and relative and absolute solver tolerances of $10^{-13}$.
SPEC represents the vector potential by a Chebyshev expansion in each region.
The script differentiates that expansion at the physical DG nodes, preserving
both one-sided values at every shared endpoint.

| File in `results/spec/data/` | Contents |
| --- | --- |
| `reference.csv` | SPEC resolution study, checks against the exact solution and endpoint traces, and accepted interface errors. |
| `geometry.csv` | Position error and RMS total-pressure jump at every force evaluation in B. The last trial may differ from the accepted solution in `reference.csv`. |
| `dg_input.csv` | DG inputs for C. The prescribed data and the SPEC positions and multipliers determine this profile without sampled SPEC fields. |
| `comparison.csv` | Relative field errors and force balance for A and C at each mesh size. |
| `spec_fields.npz` | Fields at common nodes and dense samples within each element for C at $N_E=2$, including the vacuum. |

In `comparison.csv`, `Ey` and `Ez` measure the difference between DG and SPEC
relative to the corresponding SPEC component in the plasma. They use
Gauss–Lobatto–Legendre quadrature. `Ey_GL` and `Ez_GL` use ten Gauss–Legendre
points per element as an independent check. `Eforce` is the maximum absolute
DG total-pressure jump over all four interfaces, including the vacuum side
of $r_4$. The reference run for C showed approximately fourth-order decay
in all three errors.
