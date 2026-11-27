# annotations postpone the evaluation of type hints to runtime, 
# which allows for forward references and can improve performance in some cases.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROFILE_DIRECTORY = Path(__file__).resolve().parents[1] / "profiles"

#  magnetic permeability of free space is normalised tomu_free=1.
PROFILE_ID = 18
DEFAULT_VOLUMES = (2, 4, 8, 16, 32, 64, 128)
PLASMA_EDGE = 1.0
WALL = 1.5
ASPECT = 2.0
THETA_0 = np.pi / 6.0
IDEAL_PAR_CURRENT_MAG = 0.5  # ideal parallel current magnitude = |\mu_l|b_l = CONSTANT=0.5, with normalisation mu_free=1;
TOTAL_PRESSURE = 9.0 / 8.0

def ideal_fields(x):
    """
    Computes ideal MHD fields components B_y, Bz, and p on [0,1]
    """
    x = np.asarray(x, dtype=np.float64)
    if np.any(~np.isfinite(x)) or np.any((x < 0.0) | (x > PLASMA_EDGE)):
        raise ValueError("ideal_fields expects finite plasma coordinates in [0,1]")
    modB = 1.0 + x/2.0 # modB = sqrt(By^2 + Bz^2) := 1 + x/2
    theta = THETA_0 + np.log1p(x / 2.0) # \theta = theta_0 + log(1 + x/2)
    return (
        modB * np.sin(theta),  # By
        modB * np.cos(theta),  # Bz
        TOTAL_PRESSURE - 0.5 * modB**2 # p
    )

def generate_profile(num_plasma:int) -> pd.DataFrame:
    """Construct the Section 4.2 slab profile for M plasma regions.

    Parameters
    ----------
    num_plasma : int
        Number of plasma regions, M.

    Returns
    -------
    pandas.DataFrame
        Profile 18 in the solver's CSV layout, with named rows and M + 1
        float64 columns for the plasma regions followed by vacuum. Entries
        that do not apply are NaN. The flux rows contain the normalised
        integrals of B_z (toroidal) and B_y (poloidal).
        The field trace rows list the plasma left traces and the final
        plasma right trace. The iota rows follow the right endpoints in r_ary.

    Raises
    ------
    ValueError
        If num_plasma is not a positive integer.

    Notes
    -----
    Local arrays for the plasma partition (region index l runs from 1 to M):

    r : ndarray of float64, shape (M + 1,)
        Boundary coordinates r_0, ..., r_M, including endpoints r_0=0.0 and the plasma edge at r_M=1.0.
    r_left : ndarray of float64, shape (M,)
        r_left[l - 1] is the left endpoint r_{l-1} of region l.
    r_right : ndarray of float64, shape (M,)
        r_right[l - 1] is the right endpoint r_l of region l.
    h : ndarray of float64, shape (M,)
        h[l - 1] is the region width h_l = r_l - r_{l-1}.

    The regional arrays below have dtype float64 and shape (M,).
    Entry l - 1 corresponds to plasma region l.

    mu
        Beltrami coefficient mu_l, the regional average of 1/(2+x).
    C, D
        Coefficients C_l and D_l in global x. The field components are
        B_y,l = C_l*sin(mu_l*x) - D_l*cos(mu_l*x) and
        B_z,l = C_l*cos(mu_l*x) + D_l*sin(mu_l*x).
        The first pair uses b_1 = 1/(2*mu_1) and theta_0. Each subsequent
        pair matches the volume current across the intervening interface.
    By_left, Bz_left, By_right, Bz_right
        Field traces at r_{l-1}^+ (left) and r_l^- (right) of region l.
    b_squared, p
        Squared field magnitude b_l^2 = C_l^2 + D_l^2 and plasma pressure
        p_l = p_total - b_l^2/2. The pressure recursion starts at p_1.
    r_mid, By_mid, Bz_mid
        Region midpoint and the two field components evaluated there.
    psi_t_normalized, psi_p_normalized
        Exact regional fluxes psi_l^t/(2*pi*a) and psi_l^p/(2*pi*R_0).
    iota_minus
        Rotational transform iota_l^- = (R_0/a)*B_y/B_z at r_l^-.

    The array p_jumps has shape (M - 1,). Entry l - 1 is p_{l+1} - p_l
    at the internal interface r_l. The jump at r_M is -p_M and is added
    when the table is assembled.

    The vacuum field has squared magnitude b_squared_vac = 2*p_total.
    The factor scale_vac = sqrt(b_squared_vac/b_M^2) multiplies the traces
    at r_M^- to give By_vac and Bz_vac. The transform is
    iota_vac = (R_0/a)*By_vac/Bz_vac and vacuum_width = WALL - r_M.
    The table stores By_vac and Bz_vac in the last entries of By_vac_row
    and Bz_vac_row, with NaN elsewhere.
    """

    if (
        isinstance(num_plasma, (bool, np.bool_))
        or not isinstance(num_plasma, (int, np.integer))
        or num_plasma < 1
    ):
        raise ValueError("num_plasma must be a positive integer")

    # Example: r = [0, 1/3, 2/3, 1] for num_plasma=3
    r = np.linspace(0.0, PLASMA_EDGE, num_plasma + 1, dtype=np.float64) 
    r_left = r[:-1] # r_left = [0, 1/3, 2/3]
    r_right = r[1:] # r_right = [1/3, 2/3, 1]
    h = r_right - r_left

    # \mu_ideal = 1/(2+x) then \mu_l = 1/h * log(1 + h/(2+r_l))
    # Do not use log subtraction to avoid cancellation errors for small h. Derive adn use log1p instead.
    mu = np.log1p(h/(2.0 + r_left)) / h
    C = np.empty(num_plasma, dtype=np.float64)
    D = np.empty(num_plasma, dtype=np.float64)

    # plasma region numbering starts at 1 in the paper, but we use 0-based indexing in Python.
    b_1 = IDEAL_PAR_CURRENT_MAG / mu[0]
    C[0] = b_1 * np.cos(THETA_0)
    D[0] = -b_1 * np.sin(THETA_0)

    # Match J_l(r_l^-) and J_{l+1}(r_l^+) at each plasma interface.
    # Then solve the 2x2 linear system for C_{l+1} and D_{l+1} in terms of C_l=C[0] and D_l=D[0].
    for l in range(1, num_plasma):
        r_l = r[l]
        mu_l = mu[l - 1]
        mu_l_plus_1 = mu[l]
        C_l, D_l = C[l - 1], D[l - 1]

        sin_left = np.sin(mu_l * r_l)
        cos_left = np.cos(mu_l * r_l)
        J_left = mu_l * np.array([
            C_l * sin_left - D_l * cos_left,
            C_l * cos_left + D_l * sin_left,
        ])

        sin_right = np.sin(mu_l_plus_1 * r_l)
        cos_right = np.cos(mu_l_plus_1 * r_l)
        J_right_matrix = mu_l_plus_1 * np.array([
            [sin_right, -cos_right],
            [cos_right, sin_right],
        ])
        C[l], D[l] = np.linalg.solve(J_right_matrix, J_left)
    
    # Calculate the magnetic field components magnitude at the left and right boundaries of each region.
    By_left = C * np.sin(mu * r_left) - D * np.cos(mu * r_left)
    Bz_left = C * np.cos(mu * r_left) + D * np.sin(mu * r_left)
    By_right = C * np.sin(mu * r_right) - D * np.cos(mu * r_right)
    Bz_right = C * np.cos(mu * r_right) + D * np.sin(mu * r_right)
    b_squared = C**2 + D**2

    # Fix p_total = p_l + b_l^2/2 = 9/8 in every plasma region.
    # Each plasma-pressure jump balances the change in magnetic pressure. Set p_1
    # from p_total, then accumulate the jumps to get the remaining p_l.
    p_jumps = -0.5 * np.diff(b_squared)
    p_1 = TOTAL_PRESSURE - 0.5 * b_squared[0]
    p = p_1 + np.r_[0.0, np.cumsum(p_jumps)]

    # At r_M, p_vac = 0, so the vacuum magnetic pressure must equal p_total.
    # Scale both plasma-edge(plasma-vacuum boundary) field components by the same factor to preserve
    # the field direction and keep iota continuous across the interface.
    b_squared_vac = b_squared[-1] + 2.0 * p[-1]
    scale_vac = np.sqrt(b_squared_vac / b_squared[-1])
    By_vac = scale_vac * By_right[-1]
    Bz_vac = scale_vac * Bz_right[-1]
    vacuum_width = WALL - PLASMA_EDGE

    # Exact normalised fluxes over [r_{l-1}, r_l].
    # psi_l^t/(2*pi*a) = B_z(r_mid) * h_l * np.sinc(mu_l*h_l/(2*pi))
    # psi_l^p/(2*pi*R_0) = B_y(r_mid) * h_l * np.sinc(mu_l*h_l/(2*pi))
    # the identity comes from:
    # (NumPy defines np.sinc(z) = sin(pi*z)/(pi*z).
    # let u = theta_l(r_mid), v = mu_l*h_l/2, then the endpoint phases are u +/- v, 
    # Use sin(u+v) - sin(u-v) = 2*cos(u)*sin(v) for the toroidal flux
    # and cos(u-v) - cos(u+v) = 2*sin(u)*sin(v) for the poloidal flux.
    # In both cases, 2*sin(v)/mu_l = h_l*sin(v)/v gives the sinc factor.)
    # Integrate the regional fields exactly using the midpoint and sinc factor.
    # This avoids subtracting nearly equal endpoint values for small h_l.
    r_mid = 0.5 * (r_left + r_right)
    By_mid = C * np.sin(mu * r_mid) - D * np.cos(mu * r_mid)
    Bz_mid = C * np.cos(mu * r_mid) + D * np.sin(mu * r_mid)
    psi_t_normalized = Bz_mid * (h * np.sinc(mu * h / (2.0 * np.pi)))
    psi_p_normalized = By_mid * (h * np.sinc(mu * h / (2.0 * np.pi)))

    # Use the inner trace at r_l for iota_l^- and the constant field in vacuum.
    iota_minus = ASPECT * By_right / Bz_right
    iota_vac = ASPECT * By_vac / Bz_vac

    # Store vacuum-only fields in the last column and pad plasma columns with NaN.
    By_vac_row = np.full(num_plasma + 1, np.nan, dtype=np.float64)
    Bz_vac_row = np.full(num_plasma + 1, np.nan, dtype=np.float64)
    By_vac_row[-1] = By_vac
    Bz_vac_row[-1] = Bz_vac

    # The field trace rows use plasma left traces and the final plasma right trace.
    # The iota rows follow the right endpoints in r_ary, including the wall.
    profile_rows = {
        "r_ary": np.r_[r_right, WALL],
        "mu_ary": np.r_[mu, 0.0],
        "C_ary": np.r_[C, np.nan],
        "D_ary": np.r_[D, np.nan],
        "By_interf": np.r_[By_left, By_right[-1]],
        "By_vac": By_vac_row,
        "Bz_interf": np.r_[Bz_left, Bz_right[-1]],
        "Bz_vac": Bz_vac_row,
        "tflux_ary": np.r_[psi_t_normalized, Bz_vac * vacuum_width],
        "pflux_ary": np.r_[psi_p_normalized, By_vac * vacuum_width],
        "iota_minus_interf_ary": np.r_[iota_minus, iota_vac],
        "iota_plus_interf_ary": np.r_[
            ASPECT * By_left[1:] / Bz_left[1:], iota_vac, iota_vac
        ],
        "pjump_exact_ary": np.r_[p_jumps, -p[-1], np.nan],
        "pres_ary": np.r_[p, 0.0],
        "modBsq_exact_ary": np.r_[b_squared, b_squared_vac],
    }
    return pd.DataFrame.from_dict(profile_rows, orient="index", dtype=np.float64)


def main(argv=None) -> None:
    # Read the requested plasma region counts and CSV output options.
    parser = argparse.ArgumentParser(
        description=f"Generate profile {PROFILE_ID} for the requested plasma region counts."
    )
    parser.add_argument(
        "--volumes", nargs="+", type=int, default=DEFAULT_VOLUMES,
        metavar="M", help="number of plasma regions per profile, plus one vacuum region",
    )
    parser.add_argument("--output-dir", type=Path, default=PROFILE_DIRECTORY)
    parser.add_argument(
        "--overwrite", action="store_true",
        help=f"replace existing profile-{PROFILE_ID} files for the selected counts",
    )
    args = parser.parse_args(argv)

    # Keep the requested order while removing duplicate counts.
    plasma_counts = tuple(dict.fromkeys(args.volumes))
    if any(num_plasma < 1 for num_plasma in plasma_counts):
        parser.error("all plasma volume counts must be positive")

    # Include the vacuum in nvol and check every target before writing any CSV.
    output_dir = args.output_dir.expanduser().resolve()
    output_paths = [
        output_dir / f"PreSPEC_nvol={num_plasma + 1}_id={PROFILE_ID}.csv"
        for num_plasma in plasma_counts
    ]
    existing_paths = [path for path in output_paths if path.exists()]
    if existing_paths and not args.overwrite:
        parser.error(
            f"output already exists: {existing_paths[0]}; use --overwrite to regenerate"
        )

    # Write one CSV per count with row labels and blank cells for NaN.
    output_dir.mkdir(parents=True, exist_ok=True)
    for num_plasma, path in zip(plasma_counts, output_paths):
        profile = generate_profile(num_plasma)
        profile.to_csv(path, index=True, float_format="%.17g", na_rep="")
        print(f"M={num_plasma:3d} plasma volumes, nvol={num_plasma + 1:3d}: {path}")


if __name__ == "__main__":
    main()
