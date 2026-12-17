"""Plot the saved DG and SPEC comparisons without rerunning either solver."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "^")
NUMERICAL_COLOR = "red"
ANALYTIC_COLOR = "black"


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.25,
            "axes.linewidth": 0.7,
            "mathtext.fontset": "dejavuserif",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig, output_dir, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plot_manufactured(data, out):
    rows = [r for r in read_rows(data / "comparison.csv") if r["case"] == "A"]
    history = read_rows(data / "geometry.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.7, 3.0), layout="constrained")
    dofs = [int(r["dofs"]) for r in rows]
    for i, (key, label) in enumerate(
        (
            ("Ey", r"$E_y^{\mathrm{SPEC}}$"),
            ("Ez", r"$E_z^{\mathrm{SPEC}}$"),
            ("Eforce", r"$E_{\mathrm{force}}$"),
        )
    ):
        a.loglog(
            dofs,
            [float(r[key]) for r in rows],
            color=COLORS[i],
            marker=MARKERS[i],
            markersize=4,
            markerfacecolor="white",
            label=label,
        )
    a.set(xlabel=r"$N_{\mathrm{dof}}$", ylabel="DG error", xticks=dofs)
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.legend(loc="lower left", frameon=False, handletextpad=0.5)
    for i, (key, label) in enumerate(
        (("position", r"$\max_l |r_l-l/4|$"), ("rms", "RMS total-pressure jump"))
    ):
        b.semilogy(
            [int(t["evaluation"]) for t in history],
            [float(t[key]) for t in history],
            color=COLORS[i],
            marker=MARKERS[i],
            markersize=4,
            markerfacecolor="white",
            label=label,
        )
    b.set(xlabel="SPEC force evaluation", ylabel="SPEC error", xticks=[1, 4, 8, 12, 16, 18])
    b.legend(loc="upper right", frameon=False, handletextpad=0.5)
    for ax in (a, b):
        ax.grid(True, which="major", color="0.88", linewidth=0.45)
        ax.minorticks_off()
    save_figure(fig, out, "spec_manufactured")


def plot_fields(data, out):
    with np.load(data / "spec_fields.npz") as saved:
        fields = dict(saved)
    x, nodes = fields["x"], fields["nodes"]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.7, 4.9), sharex="col", height_ratios=(1.45, 1), layout="constrained"
    )
    for j, q in enumerate(("y", "z")):
        top, lower = axes[:, j]
        dg, spec = fields[f"B{q}"], fields[f"spec_B{q}"]
        # Use identical abscissae and draw the open rings last, keeping both traces.
        top.plot(
            nodes.ravel(),
            fields[f"spec_nodes_B{q}"].ravel(),
            linestyle="none",
            marker="o",
            markersize=5.1,
            markeredgewidth=0,
            color=ANALYTIC_COLOR,
            label="SPEC",
            clip_on=False,
            zorder=3,
        )
        top.plot(
            nodes.ravel(),
            fields[f"dg_nodes_B{q}"].ravel(),
            linestyle="none",
            marker="o",
            markersize=3.1,
            markeredgewidth=0.85,
            markerfacecolor="none",
            color=NUMERICAL_COLOR,
            label="DG solution",
            clip_on=False,
            zorder=4,
        )
        for l, region_x in enumerate(x):
            for xe, ye, ref in zip(region_x, dg[l], spec[l]):
                lower.plot(xe, ye - ref, color=ANALYTIC_COLOR, lw=1.15)
        lower.plot(
            nodes.ravel(),
            fields[f"diff_B{q}"].ravel(),
            linestyle="none",
            marker="o",
            markersize=2.7,
            markeredgewidth=0.6,
            markerfacecolor="none",
            color=NUMERICAL_COLOR,
        )
        for ax in (top, lower):
            ax.axvline(fields["r"][-2], color="0.45", lw=1, ls="--", zorder=1.8)
            ax.set_xlim(0, 1.5)
            ax.grid(False)
        top.set_ylabel(rf"$B_{q}$")
        lower.set(xlabel=r"$x$", ylabel=rf"$B_{{{q},h}}-B_{q}^{{\mathrm{{SPEC}}}}$")
        lower.ticklabel_format(axis="y", style="sci", scilimits=(-7, -7), useMathText=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    save_figure(fig, out, "spec_nonuniform")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_manufactured(args.data_dir, args.output_dir)
    plot_fields(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
