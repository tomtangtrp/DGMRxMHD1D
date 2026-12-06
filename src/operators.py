"""Dense JAX assembly of the symmetric interior-penalty DG operator.

Sections 3.1 and 3.2 use jumps [u] = u_plus - u_minus and epsilon = 1.
The nodal ordering is element first, then GLL node within each element.
Adjacent elements have separate degrees of freedom at their shared endpoint.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .reference import reference_element


# JAX recognizes NamedTuple, so jax.vmap can stack its arrays across regions.
class LinearOperators(NamedTuple):
    """Assembled matrix A and the load vectors for unit endpoint data."""

    matrix: jax.Array
    left_load: jax.Array
    right_load: jax.Array


def beltrami_operators(element_sizes, mu, penalty, degree: int) -> LinearOperators:
    """Assemble the nodal operator for -B_y'' - mu_l^2*B_y with Nitsche data.

    Parameters
    ----------
    element_sizes : array, shape (N,)
        Element widths h_E ordered from left to right.
    mu : scalar or array of shape (N,)
        Beltrami coefficient mu_l on each element of region l. A scalar
        uses the same coefficient on every element.
    penalty : scalar
        Interior penalty parameter sigma. The endpoint parameters are
        sigma_0 = sigma_N = sigma + k^2.
    degree : int
        Polynomial degree k, from 1 through 12.

    Returns
    -------
    LinearOperators
        Matrix A of shape (N*(k + 1), N*(k + 1)) and two vectors of length
        N*(k + 1). For Dirichlet data g_0 and g_N, the endpoint load is
        g_0*left_load + g_N*right_load.

    Notes
    -----
    The degree and element count define the static topology. Assembly uses
    JAX operations for the widths, Beltrami coefficients, and penalty so
    their dependence is available to automatic differentiation.
    """
    reference = reference_element(degree)
    weights = jnp.asarray(reference.weights)
    D_hat = jnp.asarray(reference.derivative)
    nodes_per_element = degree + 1
    num_elements = element_sizes.shape[0]
    num_dofs = num_elements * nodes_per_element

    # e_L and e_R select the left and right endpoint values on an element.
    e_L = jnp.eye(nodes_per_element)[0]
    e_R = jnp.eye(nodes_per_element)[-1]

    # K_E = (2/h_E)*D_hat.T*W_hat*D_hat - mu_l^2*(h_E/2)*W_hat.
    # Form the stiffness blocks with kron and subtract the GLL mass diagonal.
    reference_stiffness = D_hat.T @ (weights[:, None] * D_hat)
    A = jnp.kron(jnp.diag(2 / element_sizes), reference_stiffness)
    A -= jnp.diag(
        jnp.repeat(mu**2 * element_sizes / 2, nodes_per_element)
        * jnp.tile(weights, num_elements)
    )

    # At an interior face, take the right trace of E^- and the left trace
    # of E^+. The 1/h_E factors combine D_E = (2/h_E)*D_hat with the 1/2
    # in the average. The penalty takes the larger of the two sigma/h_E values.
    tau = jnp.maximum(penalty / element_sizes[:-1], penalty / element_sizes[1:])
    d_minus = D_hat[-1][None, :] / element_sizes[:-1, None]
    d_plus = D_hat[0][None, :] / element_sizes[1:, None]

    # C11, C12, C21, C22 are the four face blocks of Section 3.2.
    # Rows index test nodes and columns index trial nodes, ordered minus then plus.
    # Broadcasting computes all faces together and avoids unrolling a Python
    # loop under jax.jit. The outer-product formula with jax.vmap should run
    # similarly after compilation because jnp.outer itself uses broadcasting.
    #
    # For each face f, the broadcast expression is equivalent to
    # C11[f] = (-jnp.outer(e_R, d_minus[f]) - jnp.outer(d_minus[f], e_R)
    #           + tau[f] * jnp.outer(e_R, e_R))
    C11 = (
        -e_R[None, :, None] * d_minus[:, None, :]
        - d_minus[:, :, None] * e_R[None, None, :]
        + tau[:, None, None] * jnp.outer(e_R, e_R)
    )
    C12 = (
        -e_R[None, :, None] * d_plus[:, None, :]
        + d_minus[:, :, None] * e_L[None, None, :]
        - tau[:, None, None] * jnp.outer(e_R, e_L)
    )
    C21 = (
        e_L[None, :, None] * d_minus[:, None, :]
        - d_plus[:, :, None] * e_R[None, None, :]
        - tau[:, None, None] * jnp.outer(e_L, e_R)
    )
    C22 = (
        e_L[None, :, None] * d_plus[:, None, :]
        + d_plus[:, :, None] * e_L[None, None, :]
        + tau[:, None, None] * jnp.outer(e_L, e_L)
    )

    # Face f connects elements f and f + 1 in zero-based indexing.
    # The selectors place block[f, i, j] at global DOFs (e, i) and (g, j).
    select_minus = jnp.eye(num_elements - 1, num_elements)
    select_plus = jnp.eye(num_elements - 1, num_elements, k=1)
    for row_selector, block, column_selector in (
        (select_minus, C11, select_minus),
        (select_minus, C12, select_plus),
        (select_plus, C21, select_minus),
        (select_plus, C22, select_plus),
    ):
        A += jnp.einsum(
            "fe,fij,fg->eigj", row_selector, block, column_selector
        ).reshape(num_dofs, num_dofs)

    # Boundary derivatives use the full 2/h_E factor. The Nitsche derivative
    # terms enter with a plus sign at x_0 and a minus sign at x_N.
    d_0 = (2 / element_sizes[0]) * D_hat[0]
    d_N = (2 / element_sizes[-1]) * D_hat[-1]
    tau_0 = (penalty + degree**2) / element_sizes[0]
    tau_N = (penalty + degree**2) / element_sizes[-1]
    A = A.at[:nodes_per_element, :nodes_per_element].add(
        jnp.outer(e_L, d_0) + jnp.outer(d_0, e_L) + tau_0 * jnp.outer(e_L, e_L)
    )
    A = A.at[-nodes_per_element:, -nodes_per_element:].add(
        -jnp.outer(e_R, d_N) - jnp.outer(d_N, e_R) + tau_N * jnp.outer(e_R, e_R)
    )

    # Embed the unit-data loads in the first and last element blocks.
    left_load = jnp.zeros(num_dofs).at[:nodes_per_element].set(d_0 + tau_0 * e_L)
    right_load = jnp.zeros(num_dofs).at[-nodes_per_element:].set(-d_N + tau_N * e_R)
    return LinearOperators(A, left_load, right_load)
