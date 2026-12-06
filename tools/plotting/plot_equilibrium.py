"""Plot a saved field archive from the reviewed or reference implementations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="NPZ field archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    with np.load(args.data, allow_pickle=False) as data:
        # Reviewed src archives use the paper's By/Bz spelling. Reference
        # archives retain their original lowercase field names.
        field_names = ("By", "Bz") if "By" in data and "Bz" in data else ("by", "bz")
        x, By, Bz = (np.asarray(data[name]) for name in ("grid", *field_names))
        degree = int(data["degree"]) if "degree" in data else None
    if x.ndim != 1 or x.shape != By.shape or x.shape != Bz.shape:
        parser.error("grid, By and Bz must be matching one-dimensional arrays")
    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    # Each DG element is a separate line: never interpolate across a jump.
    width = degree + 1 if degree is not None else 1
    if len(x) % width:
        parser.error("field length must be divisible by degree + 1")
    for ax, field, label in zip(axes, (By, Bz), (r"$B_y$", r"$B_z$")):
        if width == 1:
            ax.plot(x, field, ".", color="C0")
        else:
            for start in range(0, len(x), width):
                part = slice(start, start + width)
                ax.plot(x[part], field[part], ".-", color="C0")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("x")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
