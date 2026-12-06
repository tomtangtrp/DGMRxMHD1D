"""Host-side equilibrium attempts that retain the last iterate on failure.

Use ``solve_equilibrium`` for JIT, differentiation, and strict convergence.
This companion follows the same two-stage solve and returns the first
unsuccessful stage's actual iterate, initial guess, and DG grid for inspection.
Fields recovered from a failed attempt are diagnostic data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import optimistix as optx

from .equilibrium import (
    Discretization,
    EquilibriumSolution,
    Operators,
    Parameters,
    _regional_solve,
    assemble,
    recover_Bz,
    residual,
    rhs,
)


@dataclass(frozen=True)
class EquilibriumAttempt:
    """One attempt with fields and metadata for the stage actually reached.

    ``space`` and ``operators`` describe ``fields`` and ``initial_By``.
    If initialisation fails, they describe the degree-two coarse grid;
    ``requested_space`` still records the requested final discretisation.
    ``coarse_By`` and ``coarse_Bz`` are flat arrays aligned with
    ``coarse_grid``. Host-side status checks make this a diagnostic API
    outside JAX transformations.
    """

    fields: EquilibriumSolution
    space: Discretization
    requested_space: Discretization
    operators: Operators
    converged: bool
    stage: Literal["initialization", "equilibrium", "validation"]
    message: str
    initial_By: jax.Array
    coarse_grid: jax.Array
    coarse_By: jax.Array
    coarse_Bz: jax.Array
    coarse_converged: bool


def _root_attempt(By_initial, params, operators, rtol, atol, max_steps):
    """Use the strict solver's dogleg settings while retaining failed iterates."""
    return optx.root_find(
        residual,
        optx.Dogleg(rtol=rtol, atol=atol),
        By_initial,
        args=(params, operators),
        adjoint=optx.ImplicitAdjoint(),
        max_steps=max_steps,
        throw=False,
    )


def _fields(By, Bz, params, operators, iterations, initialization_iterations):
    """Evaluate the strict solver's field diagnostics on the retained stage."""
    scaled_residual_norm = jnp.linalg.norm(residual(By, (params, operators)))
    A_By = operators.matrix @ By
    b_minus_N_hat = rhs(By, params, operators)
    raw_residual_scale = jnp.maximum(
        jnp.maximum(jnp.linalg.norm(A_By), jnp.linalg.norm(b_minus_N_hat)), 1
    )
    relative_raw_residual = jnp.linalg.norm(A_By - b_minus_N_hat) / raw_residual_scale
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
        iterations=iterations,
        initialization_iterations=initialization_iterations,
    )


def attempt_equilibrium(
    params: Parameters,
    space: Discretization = Discretization(),
    *,
    rtol: float = 1e-11,
    atol: float = 1e-11,
    max_steps: int = 512,
) -> EquilibriumAttempt:
    """Run the usual solve, retaining the first unsuccessful stage for plotting.

    The coarse seed, regional transfer, solver settings, and final acceptance
    criteria match ``solve_equilibrium``. Operators, residuals, and Bz recovery
    are reused from that module. Optimistix convergence failures become status
    information; unrelated errors still propagate.
    """
    coarse_space = Discretization(degree=2, elements_per_region=2, penalty=space.penalty)
    coarse_operators = assemble(params, coarse_space)
    vacuum_width = params.boundaries[-1] - params.boundaries[-2]
    g_N = params.poloidal_flux[-1] / vacuum_width
    g_0_initial = -params.mu[0] * params.toroidal_flux[0] + params.toroidal_flux[-1]
    By_coarse_initial = jnp.linalg.solve(
        coarse_operators.matrix,
        g_0_initial * coarse_operators.left_load + g_N * coarse_operators.right_load,
    )
    coarse_solution = _root_attempt(
        By_coarse_initial, params, coarse_operators, rtol, atol, max_steps
    )
    By_coarse = jax.lax.stop_gradient(coarse_solution.value)
    Bz_coarse = recover_Bz(By_coarse, params, coarse_operators)
    coarse_converged = bool(coarse_solution.result == optx.RESULTS.successful)
    if not coarse_converged:
        fields = _fields(
            By_coarse, Bz_coarse, params, coarse_operators,
            coarse_solution.stats["num_steps"], coarse_solution.stats["num_steps"],
        )
        return EquilibriumAttempt(
            fields=fields,
            space=coarse_space,
            requested_space=space,
            operators=coarse_operators,
            converged=False,
            stage="initialization",
            message=optx.RESULTS[coarse_solution.result],
            initial_By=By_coarse_initial,
            coarse_grid=coarse_operators.grid,
            coarse_By=By_coarse,
            coarse_Bz=Bz_coarse,
            coarse_converged=False,
        )

    # Transfer actual coarse endpoint values into the requested DG space.
    By_coarse_regional = By_coarse.reshape(coarse_operators.flux_weights.shape)
    operators = assemble(params, space)
    By_initial = _regional_solve(
        operators, By_coarse_regional[:, 0], By_coarse_regional[:, -1]
    )
    By_initial = By_initial.at[-1].set(
        jnp.full_like(By_initial[-1], By_coarse_regional[-1, -1])
    )
    By_initial = By_initial.ravel()
    root = _root_attempt(By_initial, params, operators, rtol, atol, max_steps)
    By = root.value
    Bz = recover_Bz(By, params, operators)
    fields = _fields(
        By, Bz, params, operators,
        root.stats["num_steps"], coarse_solution.stats["num_steps"],
    )
    converged = bool(root.result == optx.RESULTS.successful)
    stage = "equilibrium"
    message = optx.RESULTS[root.result]
    if converged:
        # Match the strict solver's finite-field and algebraic residual checks.
        residual_tolerance = jnp.maximum(1e-10, 10 * (atol + rtol))
        failed = (
            ~jnp.all(jnp.isfinite(By))
            | ~jnp.all(jnp.isfinite(Bz))
            | ~jnp.isfinite(fields.scaled_residual_norm)
            | ~jnp.isfinite(fields.relative_raw_residual)
            | (fields.scaled_residual_norm
               > residual_tolerance * jnp.maximum(1, jnp.linalg.norm(By)))
            | (fields.relative_raw_residual > residual_tolerance)
        )
        if bool(failed):
            converged = False
            stage = "validation"
            message = "Equilibrium failed its finite-field/residual checks"
    return EquilibriumAttempt(
        fields=fields,
        space=space,
        requested_space=space,
        operators=operators,
        converged=converged,
        stage=stage,
        message=message,
        initial_By=By_initial,
        coarse_grid=coarse_operators.grid,
        coarse_By=By_coarse,
        coarse_Bz=Bz_coarse,
        coarse_converged=coarse_converged,
    )
