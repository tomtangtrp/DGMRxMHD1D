"""Host-side diagnostics matching the historical Cartesian test driver.

These routines consume arrays returned by the JAX solver; they never solve an
equilibrium or import the NumPy reference implementation. In particular,
``pressure_num`` is the legacy reconstruction from magnetic pressure, whereas
force-balance diagnostics always use the independently prescribed pressure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .equilibrium import ASPECT_RATIO, rhs
from .reference import reference_element


LEGACY_ENERGY_NOTE = (
    "Legacy energy diagnostic: derivative-square weighted by mu, with a "
    "first-to-last-node jump. Retained for comparison with DG_Energynorm; "
    "this is not the continuous broken H2 norm or a corrected DG energy norm."
)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else float("nan")


def legacy_energy_norm(field, derivative, element_sizes, mu, penalty, degree):
    """Reproduce oldsrc's historical diagnostic, including its boundary convention.

    The reference routine's endpoint branches never execute: its first jump
    wraps from the last global node to the first. Its derivative weight is mu,
    not mu squared. Keeping this explicit prevents silently changing the reported
    comparison quantity. For some negative-mu inputs this expression is not a norm.
    """
    nodes_per_element = degree + 1
    values = np.asarray(field).reshape(-1, nodes_per_element)
    field_derivative = np.asarray(derivative).reshape(-1, nodes_per_element)
    element_sizes, mu = np.asarray(element_sizes), np.asarray(mu)
    weights = reference_element(degree).weights
    jump = values[:, 0] - np.roll(values[:, -1], 1)
    energy_squared = np.sum(
        element_sizes / 2 * ((values**2) @ weights + mu * ((field_derivative**2) @ weights))
        + np.abs(penalty / element_sizes * jump**2)
    )
    return float(np.sqrt(energy_squared)) if energy_squared >= 0 else float("nan")


def build_diagnostics(
    params, operators, space, By, Bz,
    exact_By, exact_Bz, exact_dBy, exact_dBz,
    *, initial_By=None, coarse_grid=None, coarse_By=None,
):
    """Return host-side diagnostics on the solver's duplicated GLL grid.

    By, Bz, their analytic references, and the analytic derivatives are flat
    arrays ordered by region, element, then node. The derivatives are with
    respect to physical x. Flux arrays contain the normalised integrals of
    Bz and By, as in Parameters.toroidal_flux and Parameters.poloidal_flux.
    Optional initial_By belongs to this grid; coarse_By belongs to coarse_grid.
    """
    By, Bz = np.asarray(By, dtype=float), np.asarray(Bz, dtype=float)
    exact_By, exact_Bz, exact_dBy, exact_dBz = (
        np.asarray(value, dtype=float)
        for value in (exact_By, exact_Bz, exact_dBy, exact_dBz)
    )
    grid = np.asarray(operators.grid)
    if any(
        value.shape != grid.shape
        for value in (By, Bz, exact_By, exact_Bz, exact_dBy, exact_dBz)
    ):
        raise ValueError("Fields and analytic references must match the duplicated DG grid")
    boundaries = np.asarray(params.boundaries)
    mu = np.asarray(params.mu)
    pressure = np.asarray(params.pressure)
    num_regions = len(mu)
    degree = space.degree
    nodes_per_element = degree + 1
    elements_per_region = space.elements_per_region
    dofs_per_region = nodes_per_element * elements_per_region
    num_elements = num_regions * elements_per_region
    element_sizes = np.asarray(operators.element_sizes)
    regional_weights = np.asarray(operators.flux_weights)
    weights = regional_weights.ravel()
    element_mu = np.repeat(mu, elements_per_region)
    nodal_mu = np.repeat(mu, dofs_per_region)
    D_hat = reference_element(degree).derivative

    def derivative(field):
        # D_E = (2/h_E)*D_hat acts separately on each element's nodal field.
        return (
            (field.reshape(num_elements, nodes_per_element) @ D_hat.T)
            * (2 / element_sizes[:, None])
        ).ravel()

    def l2(field):
        return float(np.sqrt(np.sum(weights * np.asarray(field)**2)))

    dBy, dBz = derivative(By), derivative(Bz)
    By_regional = By.reshape(num_regions, dofs_per_region)
    Bz_regional = Bz.reshape(num_regions, dofs_per_region)
    tflux_volume = np.sum(regional_weights * Bz_regional, axis=1)
    pflux_volume = np.sum(regional_weights * By_regional, axis=1)
    # Match the legacy vacuum convention, which takes the recovered wall field.
    tflux_volume[-1] = Bz[-1] * np.diff(boundaries)[-1]
    pflux_volume[-1] = By[-1] * np.diff(boundaries)[-1]
    tflux_local = np.empty_like(By_regional)
    pflux_local = np.empty_like(By_regional)
    for region in range(num_regions - 1):
        if mu[region] == 0:
            raise ValueError("Only the final region may use the vacuum diagnostic convention")
        tflux_local[region] = (By_regional[region] - By_regional[region, 0]) / mu[region]
        pflux_local[region] = -(Bz_regional[region] - Bz_regional[region, 0]) / mu[region]
    # These are constant regional totals in the legacy plots, not vacuum ramps.
    tflux_local[-1] = tflux_volume[-1]
    pflux_local[-1] = pflux_volume[-1]
    cumulative = pflux_local + np.r_[0.0, np.cumsum(pflux_volume)[:-1]][:, None]
    plasma_stop = (num_regions - 1) * dofs_per_region
    plasma_cumulative = cumulative.ravel()[:plasma_stop]
    flux_scale = float(np.max(np.abs(plasma_cumulative)))
    normalized_flux = (
        np.abs(plasma_cumulative) / flux_scale
        if flux_scale > 0 else np.full_like(plasma_cumulative, np.nan)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        iota = ASPECT_RATIO * By / Bz
        iota_interface = ASPECT_RATIO * By_regional[:, -1] / Bz_regional[:, -1]
    B_squared = By**2 + Bz**2
    pressure_exact = np.repeat(pressure, dofs_per_region)
    pressure_num = pressure[0] - 0.5 * np.cumsum(np.r_[0.0, np.diff(B_squared)])
    total_pressure = pressure_exact + 0.5 * B_squared
    regional_total = total_pressure.reshape(num_regions, dofs_per_region)
    force = regional_total[1:, 0] - regional_total[:-1, -1]
    By_error, Bz_error = By - exact_By, Bz - exact_Bz
    dBy_error, dBz_error = dBy - exact_dBy, dBz - exact_dBz
    exact_By_energy = legacy_energy_norm(
        exact_By, exact_dBy, element_sizes, element_mu, space.penalty, degree
    )
    exact_Bz_energy = legacy_energy_norm(
        exact_Bz, exact_dBz, element_sizes, element_mu, space.penalty, degree
    )
    By_energy = legacy_energy_norm(
        By_error, dBy_error, element_sizes, element_mu, space.penalty, degree
    )
    Bz_energy = legacy_energy_norm(
        Bz_error, dBz_error, element_sizes, element_mu, space.penalty, degree
    )
    b_minus_N_hat = np.asarray(rhs(By, params, operators))
    A_By = np.asarray(operators.matrix) @ By
    raw_residual = A_By - b_minus_N_hat
    scaled_residual = (
        np.asarray(operators.scaled_matrix) @ By
        - np.asarray(operators.preconditioner_inverse) @ b_minus_N_hat
    )
    starts = np.arange(num_regions) * dofs_per_region
    ends = starts + dofs_per_region - 1
    phase = mu[:-1] * boundaries[:-2]
    By_left, Bz_left = exact_By[starts[:-1]], exact_Bz[starts[:-1]]
    C = By_left * np.sin(phase) + Bz_left * np.cos(phase)
    D = -By_left * np.cos(phase) + Bz_left * np.sin(phase)
    data = {
        "grid": grid, "boundaries": boundaries, "r_ary": boundaries[1:],
        "degree": degree, "elements_per_region": elements_per_region, "penalty": space.penalty,
        "nVol": num_regions, "nel": num_elements, "dim": len(By), "region_dim": dofs_per_region,
        "element_sizes": element_sizes, "quadrature_weights": weights,
        "mu_ary": mu, "pres_ary": pressure, "pressure_exact": pressure_exact,
        "tflux_ary": np.asarray(params.toroidal_flux),
        "pflux_ary": np.asarray(params.poloidal_flux),
        "iota_minus_interf_ary": np.asarray(params.iota),
        "pjump_exact_ary": np.asarray(params.pressure_jump),
        "origin_reference_By": float(params.origin_reference_By),
        "C_ary": C, "D_ary": D,
        "modBsq_exact_ary": (exact_By**2 + exact_Bz**2)[starts],
        "MMS_By": exact_By, "MMS_Bz": exact_Bz,
        "MMS_dBy": exact_dBy, "MMS_dBz": exact_dBz,
        "By_h": By, "Bz_h": Bz, "dBy_h": dBy, "dBz_h": dBz,
        "By_grid_error": np.abs(By_error), "Bz_grid_error": np.abs(Bz_error),
        "By_L2_error": _ratio(l2(By_error), l2(exact_By)),
        "Bz_L2_error": _ratio(l2(Bz_error), l2(exact_Bz)),
        "By_Energy_error": _ratio(By_energy, exact_By_energy),
        "Bz_Energy_error": _ratio(Bz_energy, exact_Bz_energy),
        "legacy_energy_note": LEGACY_ENERGY_NOTE,
        "tflux_vol_num": tflux_volume, "pflux_vol_num": pflux_volume,
        "tflux_num": tflux_local.ravel(), "pflux_num": pflux_local.ravel(),
        "pflux_cum": cumulative.ravel(), "pflux_ncum": normalized_flux,
        "plasma_stop": plasma_stop, "iota_num": iota,
        "iota_minus_interf_num": iota_interface,
        "Jy_num": nodal_mu * By, "Jz_num": nodal_mu * Bz,
        "modBsq_num": B_squared, "modB_num": np.sqrt(B_squared),
        "pressure_num": pressure_num, "total_pressure_num": total_pressure,
        "total_pressure_exact": pressure_exact + 0.5 * (exact_By**2 + exact_Bz**2),
        "ForceBalance_interf_num": force,
        "Force_error": float(np.linalg.norm(force)),
        "force_balance_max": float(np.max(np.abs(force))),
        "CurlBError_y": l2(-dBz - nodal_mu * By),
        "CurlBError_z": l2(dBy - nodal_mu * Bz),
        "raw_residual": raw_residual,
        "raw_residual_norm": float(np.linalg.norm(raw_residual)),
        "scaled_residual_norm": float(np.linalg.norm(scaled_residual)),
        "relative_raw_residual": float(np.linalg.norm(raw_residual) / max(
            np.linalg.norm(A_By), np.linalg.norm(b_minus_N_hat), 1.0)),
        "interf_dim_ary": np.r_[0, np.column_stack((ends[:-1], starts[1:])).ravel(), len(By)-1],
    }
    if initial_By is not None:
        data["initial_By"] = np.asarray(initial_By)
    if coarse_grid is not None and coarse_By is not None:
        data["coarse_grid"] = np.asarray(coarse_grid)
        data["coarse_By"] = np.asarray(coarse_By)
    return data


def print_diagnostics(data, *, elapsed_seconds=None):
    """Print the legacy scientific labels plus unambiguous algebraic residuals."""
    d = data
    num_regions = int(d["nVol"])
    print(f"number of plasma volume:{num_regions-1}")
    print(f"4M+2 input parameters = {4*num_regions-2}")
    print(f"input radial position of interface and r_wall:\n{d['r_ary']}")
    print(f"input mu:\n{d['mu_ary'][:-1]}")
    print(f"input enclosed toroidal flux:\n{d['tflux_ary']}")
    # Preserve the old label/slice for direct printout comparisons, then clarify it.
    print(f"input iota_0 and innner iota at interface:\n{d['iota_minus_interf_ary'][1:]}\n")
    print("The preceding historical label shows iota[1:]; all prescribed right-side values follow below.")
    if elapsed_seconds is not None:
        print(f"Computation time: {elapsed_seconds:.5f}s.\n")
    for label, exact, computed in (
        ("tflux_vol", "tflux_ary", "tflux_vol_num"),
        ("pflux_vol", "pflux_ary", "pflux_vol_num"),
        ("iota_interf", "iota_minus_interf_ary", "iota_minus_interf_num"),
    ):
        print(f"{label}_exact:\n{d[exact]}")
        print(f"{label}_num:\n{d[computed]}\n")
    print(f"Force_Error = {d['Force_error']}")
    print(f"curBError_y = {d['CurlBError_y']}")
    print(f"curBError_z = {d['CurlBError_z']}")
    print(f"DGDOF = {d['dim']}")
    for name in ("By_L2_error", "Bz_L2_error", "By_Energy_error", "Bz_Energy_error"):
        print(f"Relative {name} = {d[name]}")
    print(LEGACY_ENERGY_NOTE)
    print(f"Raw algebraic residual L2 = {d['raw_residual_norm']}")
    print(f"Scaled algebraic residual L2 = {d['scaled_residual_norm']}")
    print(f"Relative raw algebraic residual = {d['relative_raw_residual']}")
    print(f"Maximum interface force-balance error = {d['force_balance_max']}")
    print(f"k = {d['degree']}, sigma = {d['penalty']}")


def write_hdf5(data, path, *, solver_diagnostic=""):
    """Save legacy datasets, residuals and optional retained-iterate status.

    Field names follow By/Bz casing, including the optional Grid/coarse_By
    dataset. Historical group names and the By_init dataset are retained.
    """
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = data
    with h5py.File(path, "w") as out:
        for name, key in (("nVol", "nVol"), ("order", "degree"), ("sigma", "penalty"),
                          ("volume_nel", "elements_per_region"), ("nel", "nel"), ("dim", "dim")):
            out.attrs[name] = d[key]
        # Topology describes the actual retained stage; the requested solve may
        # not have been reached. Keep the historical group names for readers.
        status_keys = ("solver_converged", "solver_status", "solver_stage",
                       "solver_message", "requested_degree", "requested_elements_per_region")
        for key in status_keys:
            if key in d:
                out.attrs[key] = np.asarray(d[key]).item()
        analytic = out.create_group("Analytic")
        analytic_solution = analytic.create_group("Solution")
        for name in ("MMS_By", "MMS_Bz", "MMS_dBy", "MMS_dBz"):
            analytic_solution.create_dataset(name, data=d[name])
        parameters = analytic.create_group("Parameters")
        for name in ("C_ary", "D_ary", "r_ary", "pres_ary", "mu_ary", "tflux_ary",
                     "pflux_ary", "modBsq_exact_ary", "pjump_exact_ary", "iota_minus_interf_ary"):
            parameters.create_dataset(name, data=d[name])
        parameters.create_dataset("By Endpoints", data=d["MMS_By"][[0, -1]])
        parameters.create_dataset("Bz Endpoints", data=d["MMS_Bz"][[0, -1]])
        grid = out.create_group("Grid")
        grid.create_dataset("Grid_ary", data=d["grid"])
        grid.create_dataset("Interf_dim_ary", data=d["interf_dim_ary"])
        elements_per_region = int(d["elements_per_region"])
        region_edges = np.stack([
            np.linspace(left, right, elements_per_region + 1)
            for left, right in zip(d["boundaries"][:-1], d["boundaries"][1:])
        ])
        grid.create_dataset(
            "Vol_Elm_list",
            data=np.stack((region_edges[:, :-1], region_edges[:, 1:]), axis=-1),
        )
        if "initial_By" in d:
            grid.create_dataset("By_init", data=d["initial_By"])
        else:
            grid.attrs["initial_guess_note"] = (
                "Internal fine-grid initial guess is not exposed by the solver."
            )
        for name in ("coarse_grid", "coarse_By"):
            if name in d:
                grid.create_dataset(name, data=d[name])
        solution = out.create_group("Solution")
        for name in ("By_h", "Bz_h", "dBy_h", "dBz_h"):
            solution.create_dataset(name, data=d[name])
        solution.attrs["solverDiagnostic"] = solver_diagnostic
        solution.attrs["backend"] = "JAX/Optimistix"
        for key in status_keys:
            if key in d:
                solution.attrs[key] = np.asarray(d[key]).item()
        physics = out.create_group("PHYS")
        grid_physics = physics.create_group("GridPHYS")
        for name, key in (("pres_num", "pressure_num"), ("modBsq_num", "modBsq_num"),
                          ("tflux_num", "tflux_num"), ("pflux_num", "pflux_num"),
                          ("iota_num", "iota_num"), ("Jy_num", "Jy_num"), ("Jz_num", "Jz_num"),
                          ("prescribed_pressure", "pressure_exact"), ("total_pressure", "total_pressure_num"),
                          ("pflux_cum", "pflux_cum")):
            grid_physics.create_dataset(name, data=d[key])
        interface_physics = physics.create_group("InterfPHYS")
        for name in ("iota_minus_interf_num", "ForceBalance_interf_num"):
            interface_physics.create_dataset(name, data=d[name])
        volume_physics = physics.create_group("VolumePHYS")
        for name in ("tflux_vol_num", "pflux_vol_num"):
            volume_physics.create_dataset(name, data=d[name])
        error = out.create_group("Error")
        for name in ("By_grid_error", "Bz_grid_error", "By_L2_error", "Bz_L2_error",
                     "By_Energy_error", "Bz_Energy_error", "Force_error", "CurlBError_y", "CurlBError_z",
                     "raw_residual_norm", "scaled_residual_norm", "relative_raw_residual"):
            error.create_dataset(name, data=d[name])
        # Historical spelling retained for existing postprocessing scripts.
        error.create_dataset("CurlByError_y", data=d["CurlBError_y"])
        error.attrs["energy_convention"] = LEGACY_ENERGY_NOTE
    return path
