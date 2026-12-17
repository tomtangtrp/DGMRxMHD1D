"""Compare the fixed-interface DG solver with SPEC 3.23 in a planar, zero-mode slab.

Read seven SPEC HDF5 outputs, solve cases A and C with DG, and record
the interface history for case B. See examples/spec/README.md for the inputs.
"""

import argparse
import csv
from pathlib import Path

import h5py
import jax
import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval

from src import Discretization, load_profile, solve_equilibrium

INPUTS = Path(__file__).resolve().parent / "inputs"
PROFILE = INPUTS / "PreSPEC_nvol=5_id=18.csv"
a, R0 = 1.0, 2.0

# Prescribed C data in the input decks. The toroidal fluxes are divided by 2*pi*a.
TOR = np.array([0.18, 0.24, 0.21, 0.25, 0.46])
PRESSURE = np.array([0.55, 0.38, 0.28, 0.12, 0.0])
IOTA = np.array([1.1, 1.35, 1.92, 2.14, 2.6, 2.6])


def profile18():
    with PROFILE.open() as f:
        rows = csv.reader(f)
        next(rows)
        return {key: np.array([float(x or "nan") for x in vals]) for key, *vals in rows}


def maxabs(x):
    return np.max(np.abs(x))


def force_jumps(By, Bz, pressure):
    total = pressure[:, None] + (By**2 + Bz**2) / 2
    return total[1:, 0] - total[:-1, -1]


class Slab:
    """SPEC Cartesian zero harmonic, common Lrad, gamma=0 and pscale=1."""

    def __init__(self, path):
        with h5py.File(path) as f:
            out = f["output"]
            self.r = out["Rbc"][:, 0]
            self.mu = out["mu"][:]
            self.pressure = out["adiabatic"][:]
            self.L = int(out["Mrad"][0])
            scale = f["input/physics/phiedge"][0] / (2 * np.pi)
            self.tor = np.diff(out["tflux"][:], prepend=0.0) * scale / a
            self.pol = np.diff(out["pflux"][:], prepend=0.0) * scale / R0
            # Inner and outer trace in each volume. Convert covariant to Cartesian.
            self.By = out["Btemn"][:, :, 0] / a
            self.Bz = out["Bzemn"][:, :, 0] / R0
            self.rms = out["ForceErr"][0]
            self.initial_rms = f["iterations"][0]["ForceErr"] if len(f["iterations"]) else np.nan
            self.Ate, self.Aze = [
                f["vector_potential"][key][0].reshape(len(self.mu), self.L + 1)
                for key in ("Ate", "Aze")
            ]
        self.iota = (R0 / a) * self.By / self.Bz
        self.jumps = force_jumps(self.By, self.Bz, self.pressure)
        self.derivative_jump = self.mu[1:] * self.Bz[1:, 0] - self.mu[:-1] * self.Bz[:-1, 1]
        y, z = self.fields(np.array([-1.0, 1.0]))
        self.trace_error = max(maxabs(y - self.By), maxabs(z - self.Bz))

    def fields(self, s):
        """Evaluate the spectral field at regional coordinates -1 <= s <= 1."""
        h = np.diff(self.r)[:, None]

        def derivative(c):
            # SPEC basis (T_j(s) - (-1)^j)/(j+1) for j>0. Constants drop out.
            coeff = chebder((c / np.arange(1, self.L + 2)).T)
            return (
                chebval(s, coeff)
                if np.ndim(s) == 1
                else chebval(s, coeff[:, :, None], tensor=False)
            )

        return -2 * derivative(self.Aze) / (R0 * h), 2 * derivative(self.Ate) / (a * h)


def write_dg_input(spec, path):
    """Use only r and mu from the converged SPEC solution. No SPEC field samples."""
    np.testing.assert_allclose(spec.mu[-1], 0, atol=1e-12)
    mu = spec.mu.copy()
    mu[-1] = 0.0
    # Continuous prescribed angle, Bz positive, and no additional turns.
    theta = np.arctan(a * IOTA / R0)
    pol = TOR * np.tan((theta[:-1] + theta[1:]) / 2)
    By0 = mu[0] * TOR[0] * np.sin(theta[0]) / (np.sin(theta[1]) - np.sin(theta[0]))
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", *range(len(TOR))])
        writer.writerow(["r_ary", *spec.r[1:]])
        writer.writerow(["mu_ary", *mu])
        writer.writerow(["tflux_ary", *TOR])
        writer.writerow(["pflux_ary", *pol])
        writer.writerow(["iota_minus_interf_ary", *IOTA[1:]])
        writer.writerow(["pjump_exact_ary", *np.diff(PRESSURE), ""])
        writer.writerow(["pres_ary", *PRESSURE])
        writer.writerow(["By_interf", By0, *[""] * (len(TOR) - 1)])


def comparison(spec, solution):
    n = len(spec.mu)
    x, w, y, z = [
        np.asarray(v).reshape(n, -1)
        for v in (solution.grid, solution.quadrature_weights, solution.By, solution.Bz)
    ]
    s = 2 * (x - spec.r[:-1, None]) / np.diff(spec.r)[:, None] - 1
    ys, zs = spec.fields(s)

    # Plasma only. Keep both copies of every DG face with their own weights.
    def relative(b, ref):
        return np.sqrt(np.sum((w * (b - ref) ** 2)[:-1]) / np.sum((w * ref**2)[:-1]))

    jump = force_jumps(y, z, spec.pressure)
    return dict(
        Ey=relative(y, ys),
        Ez=relative(z, zs),
        Eforce=maxabs(jump),
        force_difference=maxabs(jump - spec.jumps),
        max_trace=max(maxabs(y[:, [0, -1]] - spec.By), maxabs(z[:, [0, -1]] - spec.Bz)),
        vacuum=max(maxabs(y[-1] - ys[-1]), maxabs(z[-1] - zs[-1])),
        max_plasma_pol_error=maxabs((np.sum(w * y, axis=1) - spec.pol)[:-1]),
        max_plasma_tor_error=maxabs((np.sum(w * z, axis=1) - spec.tor)[:-1]),
        rel_raw=float(solution.relative_raw_residual),
        scaled=float(solution.scaled_residual_norm),
    )


def save_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def common_fields(spec, dg, xi):
    """Evaluate each representation at the same reference points of each DG element.

    Array axes are region, element and evaluation point. Each element keeps its
    own traces, even when a neighbouring element shares the same x coordinate.
    """
    nodes = dg["x"]
    left, right = nodes[..., :1], nodes[..., -1:]
    x = left + (right - left) * ((xi + 1) / 2)
    basis = np.ones((*x.shape, nodes.shape[-1]))
    for j in range(nodes.shape[-1]):
        for i in range(nodes.shape[-1]):
            if i != j:
                basis[..., j] *= (x - nodes[..., i : i + 1]) / (
                    nodes[..., j : j + 1] - nodes[..., i : i + 1]
                )
    # Each component has independent GLL coefficients in the DG output.
    dg_values = tuple(np.einsum("leij,lej->lei", basis, dg[q]) for q in ("By", "Bz"))
    s = 2 * (x.reshape(len(spec.mu), -1) - spec.r[:-1, None]) / np.diff(spec.r)[:, None] - 1
    spec_values = tuple(q.reshape(x.shape) for q in spec.fields(s))
    return x, dg_values, spec_values


def integrated_errors(spec, dg):
    """Relative broken L² errors of the represented polynomials, plasma only."""
    # In a flat slab, dA/dx has degree <= Lrad-1. A rule with n points
    # integrates polynomials of degree <= 2*n-1, including the squared error.
    n = max(spec.L, dg["x"].shape[-1])
    xi, w = np.polynomial.legendre.leggauss(n)
    _, dg_values, spec_values = common_fields(spec, dg, xi)
    h = dg["x"][..., -1] - dg["x"][..., 0]
    weights = h[:-1, :, None] * w / 2

    def norm_squared(v):
        return np.sum(weights * v[:-1] ** 2)

    return tuple(
        np.sqrt(norm_squared(b - ref) / norm_squared(ref)) for b, ref in zip(dg_values, spec_values)
    )


def reference_study(folder, outputs, fixed, move, new):
    """Resolve the SPEC reference independently of DG refinement."""
    s = np.linspace(-1.0, 1.0, 65)
    profile = profile18()
    rows = []
    for name, reference in [("profile18", fixed), ("displaced", move), ("spec_first", new)]:
        for L in (6, 8, 10) if name != "displaced" else (10,):
            if L == 10:
                spec = reference
            else:
                spec = Slab(outputs / f"{name}_L{L}.sp.h5")
            y, z = spec.fields(s)
            y10, z10 = reference.fields(s)
            # Compare resolutions at fixed regional coordinate. Track geometry separately.
            if name == "spec_first":
                iota = IOTA[1:]
                y_error = z_error = np.nan
                r_error = maxabs(spec.r - new.r)
                pol = TOR * np.tan((np.arctan(IOTA[:-1] / 2) + np.arctan(IOTA[1:] / 2)) / 2)
            else:
                iota = profile["iota_minus_interf_ary"]
                pol = profile["pflux_ary"]
                r_error = maxabs(spec.r[1:] - profile["r_ary"])
                r = np.r_[0.0, profile["r_ary"]]
                x = r[:-1, None] + (s + 1) * np.diff(r)[:, None] / 2
                arg = profile["mu_ary"][:, None] * x
                C, D = profile["C_ary"][:, None], profile["D_ary"][:, None]
                ye, ze = C * np.sin(arg) - D * np.cos(arg), C * np.cos(arg) + D * np.sin(arg)
                ye[-1], ze[-1] = profile["By_vac"][-1], profile["Bz_vac"][-1]
                y_error, z_error = maxabs(y - ye), maxabs(z - ze)
            rows.append(
                dict(
                    case=name,
                    Lrad=L,
                    r_error=r_error,
                    mu_vs_L10=maxabs(spec.mu - reference.mu),
                    By_vs_L10=maxabs(y - y10),
                    Bz_vs_L10=maxabs(z - z10),
                    By_vs_exact=y_error,
                    Bz_vs_exact=z_error,
                    minus_iota_error=maxabs(spec.iota[:, 1] - iota),
                    iota_jump=maxabs(spec.iota[1:, 0] - spec.iota[:-1, 1]),
                    pol_error=maxabs(spec.pol - pol),
                    trace_crosscheck=spec.trace_error,
                    initial_rms=spec.initial_rms,
                    final_rms=spec.rms,
                    Eforce=maxabs(spec.jumps),
                )
            )
    save_table(folder / "reference.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec_outputs", type=Path, help="Directory of SPEC *.sp.h5 files")
    parser.add_argument(
        "output_dir", type=Path, help="Destination for CSV tables and field samples"
    )
    args = parser.parse_args()
    folder, outputs = args.output_dir, args.spec_outputs
    folder.mkdir(parents=True, exist_ok=True)
    fixed, move, new = [Slab(outputs / f"{name}.sp.h5") for name in ("fixed", "move", "new")]
    reference_study(folder, outputs, fixed, move, new)
    write_dg_input(new, folder / "dg_input.csv")

    # The iteration group contains trial force evaluations. SPEC returns the
    # accepted geometry and its force in the separate output group.
    with h5py.File(outputs / "move.sp.h5") as f:
        history = f["iterations"][:]
    save_table(
        folder / "geometry.csv",
        [
            dict(
                evaluation=i,
                position=maxabs(row["iRbc"][1:-1, 0] - fixed.r[1:-1]),
                rms=row["ForceErr"],
            )
            for i, row in enumerate(history, 1)
        ],
    )

    cases = [("A", fixed, load_profile(PROFILE)), ("C", new, load_profile(folder / "dg_input.csv"))]
    results = []
    for ne in (2, 4, 8, 16):
        space = Discretization(degree=3, elements_per_region=ne)
        solve = jax.jit(lambda p: solve_equilibrium(p, space, rtol=1e-13, atol=1e-13))
        for name, spec, params in cases:
            sol = solve(params)
            shape = (len(spec.mu), ne, space.degree + 1)
            dg = {
                key: np.asarray(values).reshape(shape)
                for key, values in [("x", sol.grid), ("By", sol.By), ("Bz", sol.Bz)]
            }
            ey_gl, ez_gl = integrated_errors(spec, dg)
            result = dict(
                case=name,
                NE=ne,
                dofs=sol.By.size,
                **comparison(spec, sol),
                Ey_GL=ey_gl,
                Ez_GL=ez_gl,
            )
            print(result)
            results.append(result)
            if name == "C" and ne == 2:
                # Preserve the discontinuities at every DG face and plasma interface.
                x, (y, z), (ys, zs) = common_fields(spec, dg, np.linspace(-1.0, 1.0, 161))
                nodal_s = (
                    2
                    * (dg["x"].reshape(len(spec.mu), -1) - spec.r[:-1, None])
                    / np.diff(spec.r)[:, None]
                    - 1
                )
                yn, zn = spec.fields(nodal_s)
                np.savez_compressed(
                    folder / "spec_fields.npz",
                    r=spec.r,
                    x=x,
                    By=y,
                    Bz=z,
                    spec_By=ys,
                    spec_Bz=zs,
                    nodes=dg["x"],
                    dg_nodes_By=dg["By"],
                    dg_nodes_Bz=dg["Bz"],
                    spec_nodes_By=yn.reshape(shape),
                    spec_nodes_Bz=zn.reshape(shape),
                    diff_By=dg["By"] - yn.reshape(shape),
                    diff_Bz=dg["Bz"] - zn.reshape(shape),
                )
    save_table(folder / "comparison.csv", results)
    print("C: jumps in mu Bz", new.derivative_jump)
    for case in ("A", "C"):
        rows = [row for row in results if row["case"] == case]
        for metric in ("Ey", "Ez", "Eforce"):
            slope = np.polyfit(
                np.log([r["dofs"] for r in rows]), np.log([r[metric] for r in rows]), 1
            )[0]
            print(case, metric, "slope", slope)


if __name__ == "__main__":
    main()
