"""Save the sixteen plots from the legacy Cartesian diagnostic workflow.

Plotting consumes saved/assembled diagnostics and never regenerates a profile
or runs an equilibrium solve. The vacuum enclosed-flux curves retain the legacy
constant-regional-total convention. Actual prescribed pressure is retained
separately from pressure reconstructed from the magnetic field.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PLOT_FILENAMES = (
    "00_By.png", "01_Bz.png", "02_pressure_comparison.png",
    "16_By_pointwise_error.png", "03_pressure.png", "04_toroidal_flux.png",
    "05_poloidal_flux.png", "06_iota.png", "07_cumulative_poloidal_flux.png",
    "08_iota_flux.png", "09_pressure_flux.png", "10_Jy_flux.png", "11_Jz_flux.png",
    "12_parameters_x.png", "13_parameters_flux.png", "15_pressure_paper.png",
)


def make_plots(data, output_dir, *, profile_name="", show=False, plot_3d=False):
    """Save all legacy default figures, returning their paths in legacy creation order."""
    d = data
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.asarray(d["grid"])
    boundaries = np.asarray(d["boundaries"])
    plasma_stop = int(d["plasma_stop"])
    flux = np.asarray(d["pflux_ncum"])
    figures = {}

    def single(filename, xlabel="x", ylabel="", title=""):
        fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        figures[filename] = fig
        return ax

    ax = single("00_By.png", ylabel=r"$B_y$", title=profile_name)
    ax.plot(x, d["By_h"], "r.", label=r"Numerical $B_y^h$")
    ax.plot(x, d["MMS_By"], "k", label=r"Analytic $B_y$")
    coarse_By_key = "coarse_By" if "coarse_By" in d else "coarse_by"
    initial_By_key = "initial_By" if "initial_By" in d else "initial_by"
    if "coarse_grid" in d and coarse_By_key in d:
        ax.plot(d["coarse_grid"], d[coarse_By_key], "g.", label=r"InitGuess $B_y^*$")
    elif initial_By_key in d:
        ax.plot(x, d[initial_By_key], "g.", label=r"InitGuess $B_y^*$")
    ax.legend()

    ax = single("01_Bz.png", ylabel=r"$B_z$")
    ax.plot(x, d["Bz_h"], "r.", label=r"Numerical $B_z^h$")
    ax.plot(x, d["MMS_Bz"], "k", label=r"Analytic $B_z$")
    ax.legend()

    ax = single("02_pressure_comparison.png", ylabel="Pressure")
    ax.plot(x, d["pressure_num"], "r.", label="Numerical Pressure")
    ax.plot(x, d["pressure_exact"], "k-", label="Exact Pressure")
    ax.legend()

    ax = single("16_By_pointwise_error.png", ylabel="pointwise error")
    error = np.asarray(d["By_grid_error"])
    ax.plot(x, np.where(error > 0, error, np.nan), "r.",
            label=r"$|B_y^h-B_y^{\mathrm{exact}}|(x_i)$")
    ax.set_yscale("log")
    ax.legend()

    ax = single("03_pressure.png", ylabel="Pressure", title="Pressure")
    ax.plot(x, d["pressure_num"], label="pressure (numerical)")

    ax = single("04_toroidal_flux.png", ylabel=r"$\psi_l^t$",
                title=r"Enclosed toroidal flux $\psi_l^t$")
    ax.plot(x, d["tflux_num"], label="enclosed tflux (numerical)")

    ax = single("05_poloidal_flux.png", ylabel=r"$\psi_l^p$",
                title=r"Enclosed poloidal flux $\psi_l^p$ in each region")
    ax.plot(x, d["pflux_num"], label="enclosed pflux (numerical)")

    ax = single("06_iota.png", ylabel=r"$\iota$", title=r"Rotational transform $\iota$")
    ax.plot(x, d["iota_num"], "b*", label="iota (numerical)")
    ax.plot(boundaries[1:], d["iota_minus_interf_num"], "r*", label="iota at inner interface")
    ax.legend()

    ax = single("07_cumulative_poloidal_flux.png", ylabel=r"Cumulative $\psi^p$",
                title=r"Cumulative $\psi^p$")
    ax.plot(x, d["pflux_cum"], "b.", label="cumulative pflux (numerical)")

    for filename, key, ylabel, title, style in (
        ("08_iota_flux.png", "iota_num", r"$\iota$", "Rotational transform versus normalized poloidal flux", "b."),
        ("09_pressure_flux.png", "pressure_num", r"$p$", "Pressure versus normalized poloidal flux", "b"),
        ("10_Jy_flux.png", "Jy_num", r"$J_y$", r"Current density component $J_y$", "b."),
        ("11_Jz_flux.png", "Jz_num", r"$J_z$", r"Current density component $J_z$", "b."),
    ):
        ax = single(filename, xlabel=r"$\psi^{np}$", ylabel=ylabel, title=title)
        ax.plot(flux, np.asarray(d[key])[:plasma_stop], style)

    fig, axes = plt.subplots(4, 1, figsize=(7, 8), layout="constrained", sharex=True)
    figures["12_parameters_x.png"] = fig
    for ax, key, ylabel in zip(
        axes, ("modB_num", "iota_num", "tflux_num", "pflux_num"),
        (r"$|B|$", r"$\iota$", r"$\psi_l^t$", r"$\psi_l^p$"),
    ):
        ax.plot(x, d[key], "b.-")
        ax.set_ylabel(ylabel)
    axes[1].plot(boundaries[1:], d["iota_minus_interf_num"], "r*")
    axes[-1].set_xticks(boundaries)
    fig.supxlabel("x")

    fig, axes = plt.subplots(4, 1, figsize=(7, 8), layout="constrained", sharex=True)
    figures["13_parameters_flux.png"] = fig
    for ax, key, ylabel in zip(
        axes, ("pressure_num", "iota_num", "Jy_num", "Jz_num"),
        (r"$p$", r"$\iota$", r"$J_y$", r"$J_z$"),
    ):
        ax.plot(flux, np.asarray(d[key])[:plasma_stop], "b.-")
        ax.set_ylabel(ylabel)
    fig.supxlabel(r"$\psi^{np}$")

    ax = single("15_pressure_paper.png", ylabel="p")
    ax.plot(x, d["pressure_num"], "b")
    ax.set_xticks(boundaries)

    if plot_3d:
        fig = plt.figure(figsize=(8, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
        figures["14_Bfield_3d.png"] = fig
        region_dim = int(d["region_dim"])
        transverse = np.linspace(0, boundaries[-1], 4)
        for region in range(int(d["nVol"])):
            indices = np.unique(np.linspace(region*region_dim, (region+1)*region_dim-1,
                                             min(region_dim, 10), dtype=int))
            X, Y, Z = np.meshgrid(x[indices], transverse, transverse, indexing="ij")
            By = np.broadcast_to(np.asarray(d["By_h"])[indices, None, None], X.shape)
            Bz = np.broadcast_to(np.asarray(d["Bz_h"])[indices, None, None], X.shape)
            ax.quiver(X, Y, Z, np.zeros_like(X), By, Bz, length=.08,
                      color=f"C{region % 10}")
        ax.set(xlabel="x", ylabel="y", zlabel="z")
        ax.view_init(25, -120)

    # The saved diagnostics carry solver status so standalone replotting also
    # marks every failed-iterate figure, including multi-panel and 3-D views.
    failed_title = ""
    if "solver_converged" in d and not bool(np.asarray(d["solver_converged"]).item()):
        stage = str(np.asarray(d["solver_stage"]).item())
        failed_title = f"UNCONVERGED {stage}, k={int(d['degree'])}"
    paths = []
    try:
        for filename, fig in figures.items():
            if failed_title:
                fig.suptitle(failed_title, color="firebrick", fontweight="bold")
            path = output_dir / filename
            fig.savefig(path, dpi=160)
            paths.append(path)
        if show:
            plt.show()
    finally:
        for fig in figures.values():
            plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Saved diagnostics NPZ from the JAX profile test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--plot-3d", action="store_true")
    args = parser.parse_args(argv)
    with np.load(args.data, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    paths = make_plots(data, args.output_dir, profile_name=args.data.stem,
                       show=args.show, plot_3d=args.plot_3d)
    print(f"Saved {len(paths)} plots in {args.output_dir}")


if __name__ == "__main__":
    main()
