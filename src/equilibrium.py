"""Nodal DG equilibrium and implicit differentiation for the slab MRxMHD model.

Sections 3.2--3.3 give F(By) = A @ By + N_hat(By) - b(g_0(By), g_N).
Here ``rhs`` assembles b - N_hat, and ``raw_residual`` returns F.
``residual`` applies the tridiagonal left preconditioner used by the solver.

The mesh covers M plasma regions and one vacuum region. The discrete space
V_h consists of independent degree-k polynomials on each mesh element.
Nodal arrays are ordered by region, element, then GLL node; shared endpoints
remain duplicated. Array entry l - 1 corresponds to plasma region l, and
the last regional entry is the vacuum. Jumps are plus minus minus.

Read ``assemble`` -> ``rhs`` -> ``residual`` -> ``solve_equilibrium``.
Profile I/O is confined to ``load_profile`` and ``solve_profile`` below.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from .operators import beltrami_operators
from .reference import reference_element

# The equilibrium tolerances and scientific comparisons require float64.
jax.config.update("jax_enable_x64", True)

# R_0/a in the slab rotational transform iota = (R_0/a)*By/Bz.
# Magnetic permeability is normalised to one throughout this module.
ASPECT_RATIO = 2.0


class Parameters(NamedTuple):
    """Continuous inputs, represented as a JAX PyTree.

    Regional arrays have M + 1 entries, including vacuum with mu = 0.
    ``boundaries`` contains r_0, ..., r_M, r_wall; ``pressure_jump`` has
    M entries [p]_l = p_{l+1} - p_l, including the plasma--vacuum jump.
    ``iota`` contains the right/minus transforms iota_l^- and iota_vacuum.

    Fluxes are normalised: toroidal_flux = psi_l^t/(2*pi*a) = integral Bz,
    poloidal_flux = psi_l^p/(2*pi*R_0) = integral By. The residual recomputes
    plasma poloidal fluxes from the trial field. The supplied poloidal flux
    is used at the wall and in the origin convention for Bz recovery.

    Pressure and its jumps are separate inputs. When differentiating, state
    which inputs vary together. ``origin_reference_By`` is the supplied
    By(0) normalisation used to recover Bz, not a fixed boundary value for By.
    Interface iota, reconstructed By averages, and origin_reference_By must
    be nonzero.
    """

    boundaries: jax.Array
    mu: jax.Array
    toroidal_flux: jax.Array
    poloidal_flux: jax.Array
    iota: jax.Array
    pressure_jump: jax.Array
    pressure: jax.Array
    origin_reference_By: jax.Array


@dataclass(frozen=True)
class Discretization:
    """Static DG choices: degree k, elements per region, and penalty sigma.

    The default is sigma = k^2 + 0.5; endpoint penalties use sigma + k^2.
    At least two elements per region keep neighbouring plasma-interface
    load blocks disjoint. Capture this object in a closure for ``jax.jit``.
    """

    degree: int = 3
    elements_per_region: int = 2
    penalty: float | None = None

    def __post_init__(self):
        reference_element(self.degree)
        if (
            isinstance(self.elements_per_region, bool)
            or not isinstance(self.elements_per_region, int)
            or self.elements_per_region < 2
        ):
            raise ValueError("elements_per_region must be an integer >= 2")
        sigma = self.degree**2 + 0.5 if self.penalty is None else self.penalty
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("penalty must be finite and positive")
        object.__setattr__(self, "penalty", float(sigma))


class Operators(NamedTuple):
    """Matrices, load vectors, and geometry for a fixed DG topology.

    There are ``dofs_per_region = elements_per_region*(k + 1)`` nodal values
    per region. Global matrices act on all (M + 1)*dofs_per_region values.
    Regional matrices have shape (M + 1, dofs_per_region, dofs_per_region);
    regional loads and ``flux_weights`` have shape (M + 1, dofs_per_region).

    Each row of ``interface_indices`` selects the two elements adjacent
    to r_l. The corresponding ``derivative_loads`` and ``theta_loads``
    multiply [mu*Bz_hat]_l and Theta_hat_l in -N_hat, respectively, so their
    signs are opposite to the nonlinear residual vectors N_hat_l^-/+.
    These three interface arrays have shape (M, 2*(k + 1)).

    All parameter-dependent arrays remain available to differentiation.
    """

    matrix: jax.Array  # A
    scaled_matrix: jax.Array  # P^{-1} A
    preconditioner_inverse: jax.Array  # P^{-1}; P is the tridiagonal part of A
    left_load: jax.Array  # b_0 for g_0 = 1, embedded in the first element
    right_load: jax.Array  # b_N for g_N = 1, embedded in the last element
    derivative_loads: jax.Array
    theta_loads: jax.Array
    interface_indices: jax.Array
    regional_matrices: jax.Array
    regional_left_loads: jax.Array
    regional_right_loads: jax.Array
    flux_weights: jax.Array  # Physical GLL weights (h_E/2)*w_i, grouped by region
    grid: jax.Array  # x at every DG node, including duplicated endpoints
    element_sizes: jax.Array  # h_E in global element order


class EquilibriumSolution(NamedTuple):
    """Solved nodal fields and diagnostics, all compatible with JAX transforms.

    Field, grid, and quadrature arrays have the same flat DG ordering.
    Algebraic residual norms measure the nonlinear solve; force_balance_max
    measures jumps in p + (By^2 + Bz^2)/2 at actual solved endpoint traces.
    It can remain nonzero at finite DG resolution even at an accurate root.
    """

    By: jax.Array
    Bz: jax.Array
    grid: jax.Array
    element_sizes: jax.Array
    quadrature_weights: jax.Array
    scaled_residual_norm: jax.Array
    relative_raw_residual: jax.Array
    force_balance_max: jax.Array
    iterations: jax.Array
    initialization_iterations: jax.Array


def assemble(params: Parameters, space: Discretization = Discretization()) -> Operators:
    """Assemble A, P^{-1}, endpoint/interface loads, and regional operators.

    Elements are uniform within each region; region widths may differ.
    Only the reference GLL data are cached. Geometry, quadrature weights,
    and all dependent operators are rebuilt from the current parameters.
    """
    num_regions = params.mu.shape[0]
    elements_per_region = space.elements_per_region
    nodes_per_element = space.degree + 1
    dofs_per_region = elements_per_region * nodes_per_element
    reference = reference_element(space.degree)
    xi = jnp.asarray(reference.nodes)
    weights = jnp.asarray(reference.weights)
    D_hat = jnp.asarray(reference.derivative)

    # The manuscript numbers elements E_n = (x_{n-1}, x_n), n = 1,...,N,
    # over the full mesh including vacuum. Python element index n - 1
    # corresponds to E_n, so E_1 is index 0 and E_N is index N - 1.
    # Local GLL node j = 0,...,k has global index (n - 1)*(k + 1) + j.
    # Boundary subscripts 0 and N in b_0, g_0, tau_0 and b_N, g_N, tau_N
    # label endpoints x_0 and x_N, belonging to E_1 and E_N respectively.
    # T_E(xi) = x_{n-1} + h_E*(1 + xi)/2; M_E has diagonal (h_E/2)*w_i.
    r = params.boundaries
    region_widths = jnp.diff(r)
    regional_element_sizes = jnp.repeat(
        (region_widths / elements_per_region)[:, None], elements_per_region, axis=1
    )
    element_sizes = regional_element_sizes.ravel()
    element_left = r[:-1, None] + region_widths[:, None] * (
        jnp.arange(elements_per_region) / elements_per_region
    )
    grid = (
        element_left[:, :, None] + regional_element_sizes[:, :, None] * (xi + 1) / 2
    ).ravel()
    flux_weights = (regional_element_sizes[:, :, None] / 2 * weights).reshape(
        num_regions, dofs_per_region
    )

    linear = beltrami_operators(
        element_sizes, jnp.repeat(params.mu, elements_per_region), space.penalty, space.degree
    )
    A = linear.matrix
    P = (
        jnp.diag(jnp.diag(A))
        + jnp.diag(jnp.diag(A, -1), -1)
        + jnp.diag(jnp.diag(A, 1), 1)
    )
    # Dense representation of the fixed-parameter tridiagonal left scaling.
    # P still depends on mu and geometry when these parameters are varied.
    P_inverse = jnp.linalg.solve(P, jnp.eye(A.shape[0]))

    # Interface r_l joins E^- in region l to E^+ in region l + 1.
    e_L = jnp.eye(nodes_per_element)[0]
    e_R = jnp.eye(nodes_per_element)[-1]
    h_minus = regional_element_sizes[:-1, -1]
    h_plus = regional_element_sizes[1:, 0]
    tau = jnp.maximum(space.penalty / h_minus, space.penalty / h_plus)

    # b - N_hat uses -[mu*Bz_hat]_l*(e_R, e_L)/2. Its Theta_hat_l
    # coefficients are (-D_hat.T*e_R/h_minus + tau*e_R,
    #                   -D_hat.T*e_L/h_plus  - tau*e_L), with epsilon = 1.
    derivative_loads = jnp.broadcast_to(
        -0.5 * jnp.concatenate((e_R, e_L)), (num_regions - 1, 2 * nodes_per_element)
    )
    theta_loads = jnp.concatenate(
        (
            -D_hat[-1][None, :] / h_minus[:, None] + tau[:, None] * e_R,
            -D_hat[0][None, :] / h_plus[:, None] - tau[:, None] * e_L,
        ),
        axis=1,
    )
    interface_indices = (
        (jnp.arange(1, num_regions) * dofs_per_region - nodes_per_element)[:, None]
        + jnp.arange(2 * nodes_per_element)
    )

    # Independent regional Helmholtz solves transfer the coarse By guess
    # and recover Bz. Each region gets its own pair of Nitsche boundaries.
    regional = jax.vmap(
        lambda h_E, mu_l: beltrami_operators(h_E, mu_l, space.penalty, space.degree)
    )(regional_element_sizes, params.mu)
    return Operators(
        matrix=A,
        scaled_matrix=P_inverse @ A,
        preconditioner_inverse=P_inverse,
        left_load=linear.left_load,
        right_load=linear.right_load,
        derivative_loads=derivative_loads,
        theta_loads=theta_loads,
        interface_indices=interface_indices,
        regional_matrices=regional.matrix,
        regional_left_loads=regional.left_load,
        regional_right_loads=regional.right_load,
        flux_weights=flux_weights,
        grid=grid,
        element_sizes=element_sizes,
    )


def rhs(By, params: Parameters, operators: Operators):
    """Return b(g_0(By), g_N) - N_hat(By) using Section 3.3 reconstruction.

    At r_l, ``minus`` is the right trace of region l and ``plus`` is the
    reconstructed left trace of region l + 1. These hatted fields need not
    equal the actual polynomial traces at finite DG resolution.
    """
    # For fixed By, the interface form is linear in the test function v.
    # Let phi_i be the global DG nodal basis of V_h and v = sum_i v_i*phi_i,
    # with coefficient vector v_vec. Moving the interface form to the RHS
    # gives b_interf(By)[i] = -a_interf(By, phi_i), hence
    # v_vec.T @ b_interf(By) = -a_interf(By, v). Here b_interf = -N_hat.
    # This function returns b_boundary(By) + b_interf(By).
    By_regional = By.reshape(operators.flux_weights.shape)
    By_right = By_regional[:, -1]  # By(r_l^-), followed by By(r_wall)
    mu = params.mu
    iota_minus = params.iota
    psi_t_normalized = params.toroidal_flux

    # g_0 depends on the trial field through the first region's right trace.
    # g_N is the prescribed constant vacuum By from its poloidal flux.
    g_0 = By_right[0] - mu[0] * psi_t_normalized[0]
    vacuum_width = params.boundaries[-1] - params.boundaries[-2]
    g_N = params.poloidal_flux[-1] / vacuum_width
    # With epsilon = 1, b_boundary is the nodal vector representing
    # L_boundary(By, v) = g_0(By)*(v'(x_0) + tau_0*v(x_0))
    #                    + g_N*(-v'(x_N) + tau_N*v(x_N)).
    # Primes denote physical x derivatives and tau_0, tau_N are penalties.
    # Thus b_boundary(By)[i] = L_boundary(By, phi_i) and
    # v_vec.T @ b_boundary(By) = L_boundary(By, v). Its local vectors are
    # b_0 = g_0*(D_{E_1}.T @ e_L + tau_0*e_L), embedded in E_1, and
    # b_N = g_N*(-D_{E_N}.T @ e_R + tau_N*e_R), embedded in E_N.
    # D_E differentiates nodal values in x; e_L and e_R select endpoints.
    # The variable b below holds this assembled b_boundary(By).
    b = g_0 * operators.left_load + g_N * operators.right_load

    # psi_{l+1,h}^p/(2*pi*R_0) is recomputed from the trial By, including
    # both copies of element endpoints with their own quadrature weights.
    psi_p_h_normalized = jnp.sum(operators.flux_weights * By_regional, axis=1)
    By_hat_minus = By_right[:-1]
    By_hat_plus = By_right[1:] - mu[1:] * psi_t_normalized[1:]
    Bz_hat_minus = ASPECT_RATIO / iota_minus[:-1] * By_hat_minus
    Bz_hat_plus = (
        ASPECT_RATIO / iota_minus[1:] * By_right[1:] + mu[1:] * psi_p_h_normalized[1:]
    )

    # At r_M, mu_vacuum = 0 reduces the plus traces to the current trial
    # wall field and its rotational-transform relation, without dividing by mu.
    By_hat_average = (By_hat_minus + By_hat_plus) / 2
    jump_mu_Bz_hat = mu[1:] * Bz_hat_plus - mu[:-1] * Bz_hat_minus
    Theta_hat = (
        params.pressure_jump + (Bz_hat_plus**2 - Bz_hat_minus**2) / 2
    ) / By_hat_average
    # At r_l = x_{n_l}, define [v]_l = v(r_l^+) - v(r_l^-) and
    # {v}_l = (v(r_l^+) + v(r_l^-))/2, likewise for other traces.
    # The reconstructed interface form, with epsilon = 1, is
    # a_interf(By, v) = sum_{l=1}^M (
    #     [mu*Bz_hat]_l*{v}_l
    #     + Theta_hat_l*({v'}_l + tau_{n_l}*[v]_l)).
    # Here l = M includes the plasma--vacuum interface. The manuscript
    # polynomial-trace form uses [By']_l and Theta_l(By) in place of
    # [mu*Bz_hat]_l and Theta_hat_l. Each row below contains the nodal
    # coefficients of -a_interf on its two adjacent elements.
    interface_loads = (
        jump_mu_Bz_hat[:, None] * operators.derivative_loads
        + Theta_hat[:, None] * operators.theta_loads
    )

    # These element blocks are disjoint from one another and from the
    # global endpoint loads because there are at least two elements per region.
    return b.at[operators.interface_indices].set(interface_loads)


def raw_residual(By, params: Parameters, operators: Operators):
    """Return F(By) = A @ By + N_hat(By) - b(g_0(By), g_N)."""
    return operators.matrix @ By - rhs(By, params, operators)


def residual(By, args):
    """Return P^{-1} F(By), with Optimistix ``args = (params, operators)``.

    P^{-1} A is assembled once per parameter set; rhs is recomputed from
    the trial field. The Jacobian of F is A - d(rhs)/d(By), not A alone.
    """
    params, operators = args
    return (
        operators.scaled_matrix @ By
        - operators.preconditioner_inverse @ rhs(By, params, operators)
    )


def _root(By_initial, params, operators, rtol, atol, max_steps):
    """Solve the scaled equation; differentiate its root implicitly."""
    return optx.root_find(
        residual,
        optx.Dogleg(rtol=rtol, atol=atol),
        By_initial,
        args=(params, operators),
        adjoint=optx.ImplicitAdjoint(),
        max_steps=max_steps,
        throw=True,
    )


def _regional_solve(operators, g_left, g_right):
    """Solve -u_l'' - mu_l^2*u_l = 0 with regional Nitsche endpoint data.

    ``g_left`` and ``g_right`` contain one value per region, including
    vacuum. The returned nodal fields have shape (M + 1, dofs_per_region).
    """
    b_regional = (
        operators.regional_left_loads * g_left[:, None]
        + operators.regional_right_loads * g_right[:, None]
    )
    return jnp.linalg.solve(operators.regional_matrices, b_regional[..., None])[..., 0]


def recover_Bz(By, params: Parameters, operators: Operators):
    """Recover Bz by regional Helmholtz solves and set the vacuum constant.

    Recovery uses actual solved By endpoint values, not the reconstructed
    interface fields in ``rhs``. At a region's left endpoint, it uses the
    preceding region's prescribed right/minus iota. At the origin, it uses
    iota_0 = (R_0/a)*origin_reference_By/Bz_origin, with Bz_origin obtained
    from the first region's supplied poloidal flux and right By trace.
    This preserves the reference solver's origin-normalisation convention.
    """
    By_regional = By.reshape(operators.flux_weights.shape)
    iota_minus = params.iota
    Bz_first_right = ASPECT_RATIO / iota_minus[0] * By_regional[0, -1]
    Bz_origin = params.mu[0] * params.poloidal_flux[0] + Bz_first_right
    iota_0 = ASPECT_RATIO * params.origin_reference_By / Bz_origin
    iota_left = jnp.concatenate((iota_0[None], iota_minus[:-1]))
    Bz_left = ASPECT_RATIO / iota_left * By_regional[:, 0]
    Bz_right = ASPECT_RATIO / iota_minus * By_regional[:, -1]
    Bz_regional = _regional_solve(operators, Bz_left, Bz_right)

    # The vacuum field is constant; no use of By'/mu is made anywhere.
    Bz_vacuum = ASPECT_RATIO / iota_minus[-1] * By[-1]
    Bz_regional = Bz_regional.at[-1].set(jnp.full_like(Bz_regional[-1], Bz_vacuum))
    return Bz_regional.ravel()


def solve_equilibrium(
    params: Parameters,
    space: Discretization = Discretization(),
    *,
    rtol: float = 1e-11,
    atol: float = 1e-11,
    max_steps: int = 512,
) -> EquilibriumSolution:
    """Solve first with k = 2, then transfer to the requested DG space.

    The coarse solve uses two elements per region. Regional Helmholtz
    solves transfer its endpoint data into the requested space; this is
    not interpolation across DG jumps. A second dogleg solve finds the root.

    Capture ``space`` in a closure to apply ``jax.jit`` or ``jax.grad``.
    Optimistix differentiates the converged equation implicitly, not the
    dogleg iterations or coarse initialisation. Parameter perturbations
    must stay on the same regular solution branch. Penalty maxima can be
    nonsmooth at ties when geometry is varied.
    """
    coarse_space = Discretization(degree=2, elements_per_region=2, penalty=space.penalty)
    coarse_operators = assemble(params, coarse_space)
    vacuum_width = params.boundaries[-1] - params.boundaries[-2]
    g_N = params.poloidal_flux[-1] / vacuum_width

    # Preserve the reference solver's seed for the coarse problem. This
    # provisional g_0 is replaced by g_0(By) at every residual evaluation.
    g_0_initial = -params.mu[0] * params.toroidal_flux[0] + params.toroidal_flux[-1]
    By_coarse_initial = jnp.linalg.solve(
        coarse_operators.matrix,
        g_0_initial * coarse_operators.left_load + g_N * coarse_operators.right_load,
    )
    coarse_solution = _root(
        By_coarse_initial, params, coarse_operators, rtol, atol, max_steps
    )
    By_coarse = jax.lax.stop_gradient(coarse_solution.value).reshape(
        coarse_operators.flux_weights.shape
    )

    operators = assemble(params, space)
    By_initial = _regional_solve(operators, By_coarse[:, 0], By_coarse[:, -1])
    By_initial = By_initial.at[-1].set(jnp.full_like(By_initial[-1], By_coarse[-1, -1]))
    root = _root(By_initial.ravel(), params, operators, rtol, atol, max_steps)
    By = root.value
    Bz = recover_Bz(By, params, operators)

    # Check algebraic convergence separately from the force-balance diagnostic.
    scaled_residual_norm = jnp.linalg.norm(residual(By, (params, operators)))
    A_By = operators.matrix @ By
    b_minus_N_hat = rhs(By, params, operators)
    raw_residual_scale = jnp.maximum(
        jnp.maximum(jnp.linalg.norm(A_By), jnp.linalg.norm(b_minus_N_hat)), 1
    )
    relative_raw_residual = jnp.linalg.norm(A_By - b_minus_N_hat) / raw_residual_scale
    residual_tolerance = jnp.maximum(1e-10, 10 * (atol + rtol))
    failed = (
        ~jnp.all(jnp.isfinite(By))
        | ~jnp.all(jnp.isfinite(Bz))
        | ~jnp.isfinite(scaled_residual_norm)
        | ~jnp.isfinite(relative_raw_residual)
        | (scaled_residual_norm > residual_tolerance * jnp.maximum(1, jnp.linalg.norm(By)))
        | (relative_raw_residual > residual_tolerance)
    )
    By = eqx.error_if(By, failed, "Equilibrium failed its finite-field/residual checks")

    # Actual traces at r_l^-/+ need not coincide with the hatted residual data.
    magnetic_pressure = ((By**2 + Bz**2) / 2).reshape(operators.flux_weights.shape)
    total_pressure = params.pressure[:, None] + magnetic_pressure
    total_pressure_jump = total_pressure[1:, 0] - total_pressure[:-1, -1]
    force_balance_max = jnp.max(jnp.abs(total_pressure_jump))
    return EquilibriumSolution(
        By=By,
        Bz=Bz,
        grid=operators.grid,
        element_sizes=operators.element_sizes,
        quadrature_weights=operators.flux_weights.ravel(),
        scaled_residual_norm=scaled_residual_norm,
        relative_raw_residual=relative_raw_residual,
        force_balance_max=force_balance_max,
        iterations=root.stats["num_steps"],
        initialization_iterations=coarse_solution.stats["num_steps"],
    )


def magnetic_energy(solution: EquilibriumSolution):
    """GLL integral of (By^2 + Bz^2)/2 over the plasma and vacuum."""
    return jnp.sum(solution.quadrature_weights * (solution.By**2 + solution.Bz**2) / 2)


def load_profile(path: str | Path) -> Parameters:
    """Read the row-oriented profile CSV outside JAX transformations.

    The CSV stores region right endpoints; prepend the origin to obtain r.
    Flux rows already contain normalised integrals. The unused terminal
    pressure-jump entry is dropped, and By_interf[0] supplies the origin
    reference normalisation. Analytic field coefficients are not solver inputs.
    """
    with Path(path).open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        rows = {}
        for row in reader:
            if row:
                rows[row[0]] = np.asarray(
                    [float(value) if value.strip() else np.nan for value in row[1:]]
                )

    required = {
        "r_ary", "mu_ary", "tflux_ary", "pflux_ary", "iota_minus_interf_ary",
        "pjump_exact_ary", "pres_ary", "By_interf",
    }
    missing = required - rows.keys()
    if missing:
        raise ValueError(f"profile is missing rows: {', '.join(sorted(missing))}")
    num_regions = len(rows["r_ary"])
    if num_regions < 2:
        raise ValueError("profile requires at least one plasma region and a vacuum")
    if any(len(rows[name]) != num_regions for name in required):
        raise ValueError("all required profile rows must have one entry per region")
    for name in required - {"pjump_exact_ary", "By_interf"}:
        if not np.all(np.isfinite(rows[name])):
            raise ValueError(f"profile {name} must be finite")

    r = np.r_[0.0, rows["r_ary"]]
    if np.any(np.diff(r) <= 0):
        raise ValueError("profile boundaries must increase strictly from zero")
    if rows["mu_ary"][-1] != 0.0:
        raise ValueError("the final profile region must be a vacuum (mu=0)")
    if np.any(np.abs(rows["iota_minus_interf_ary"]) <= 1e-14):
        raise ValueError("interface iota must be nonzero")
    if not np.all(np.isfinite(rows["pjump_exact_ary"][:-1])):
        raise ValueError("interface pressure jumps must be finite")
    By_origin_reference = rows["By_interf"][0]
    if not np.isfinite(By_origin_reference) or abs(By_origin_reference) <= 1e-14:
        raise ValueError("the origin-iota convention requires nonzero By_interf[0]")

    return Parameters(
        boundaries=jnp.asarray(r),
        mu=jnp.asarray(rows["mu_ary"]),
        toroidal_flux=jnp.asarray(rows["tflux_ary"]),
        poloidal_flux=jnp.asarray(rows["pflux_ary"]),
        iota=jnp.asarray(rows["iota_minus_interf_ary"]),
        pressure_jump=jnp.asarray(rows["pjump_exact_ary"][:-1]),
        pressure=jnp.asarray(rows["pres_ary"]),
        origin_reference_By=jnp.asarray(By_origin_reference),
    )


def solve_profile(
    profile_path: str | Path,
    degree: int = 3,
    elements_per_region: int = 2,
    penalty: float | None = None,
    **solver_options,
) -> EquilibriumSolution:
    """Load a profile and solve; use ``solve_equilibrium`` inside AD transforms."""
    params = load_profile(profile_path)
    space = Discretization(degree, elements_per_region, penalty)
    return solve_equilibrium(params, space, **solver_options)
