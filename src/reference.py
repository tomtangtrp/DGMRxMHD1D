"""Gauss-Lobatto-Legendre data on the reference interval [-1, 1].

Section 3.2 of the manuscript uses nodes xi_i, quadrature weights w_i, and
the reference differentiation matrix D_hat[i, j] = ell_j'(xi_i). Assembly
maps these to an element of width h_E using h_E/2 for the quadrature weights
and 2/h_E for the differentiation matrix.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

# GLL nodes and weights for degrees k = 1, ..., 12.
# Each degree-k rule pairs k + 1 nodes with their quadrature weights in double precision(FP64).
# The nodes include both endpoints and the interior zeros of P_k', where
# P_k is the degree-k Legendre polynomial.
_RULES = {
    1: ([-1.0, 1.0], [1.0, 1.0]),
    2: (
        [-1.0, 0.0, 1.0],
        [0.3333333333333333, 1.3333333333333333, 0.3333333333333333],
    ),
    3: (
        [-1.0, -1.0 / np.sqrt(5.0), 1.0 / np.sqrt(5.0), 1.0],
        [1.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0, 1.0 / 6.0],
    ),
    4: (
        [-1.0, -np.sqrt(3.0 / 7.0), 0.0, np.sqrt(3.0 / 7.0), 1.0],
        [1.0 / 10.0, 49.0 / 90.0, 32.0 / 45.0, 49.0 / 90.0, 1.0 / 10.0],
    ),
    5: (
        [-1.0, -0.7650553239294647, -0.285231516480645,
         0.285231516480645, 0.7650553239294647, 1.0],
        [0.0666666666666667, 0.378474956297847, 0.5548583770354862,
         0.5548583770354862, 0.378474956297847, 0.0666666666666667],
    ),
    6: (
        [-1.0, -0.830223896278567, -0.4688487934707142, 0.0,
         0.4688487934707142, 0.830223896278567, 1.0],
        [0.0476190476190476, 0.2768260473615659, 0.4317453812098627,
         0.4876190476190476, 0.4317453812098627, 0.2768260473615659,
         0.0476190476190476],
    ),
    7: (
        [-1.0, -0.8717401485096066, -0.5917001814331423, -0.2092992179024789,
         0.2092992179024789, 0.5917001814331423, 0.8717401485096066, 1.0],
        [0.0357142857142857, 0.2107042271435061, 0.3411226924835044,
         0.4124587946587038, 0.4124587946587038, 0.3411226924835044,
         0.2107042271435061, 0.0357142857142857],
    ),
    8: (
        [-1.0, -0.8997579954114602, -0.6771862795107377, -0.3631174638261782, 0.0,
         0.3631174638261782, 0.6771862795107377, 0.8997579954114602, 1.0],
        [0.0277777777777778, 0.1654953615608055, 0.2745387125001617,
         0.3464285109730463, 0.3715192743764172, 0.3464285109730463,
         0.2745387125001617, 0.1654953615608055, 0.0277777777777778],
    ),
    9: (
        [-1.0, -0.9195339081664589, -0.738773865105505, -0.4779249498104445,
         -0.165278957666387, 0.165278957666387, 0.4779249498104445,
         0.738773865105505, 0.9195339081664589, 1.0],
        [0.0222222222222222, 0.1333059908510701, 0.2248893420631264,
         0.2920426836796838, 0.3275397611838976, 0.3275397611838976,
         0.2920426836796838, 0.2248893420631264, 0.1333059908510701,
         0.0222222222222222],
    ),
    10: (
        [-1.0, -0.9340014304080592, -0.7844834736631444, -0.565235326996205,
         -0.2957581355869394, 0.0, 0.2957581355869394, 0.565235326996205,
         0.7844834736631444, 0.9340014304080592, 1.0],
        [0.0181818181818182, 0.1096122732669949, 0.1871698817803052,
         0.2480481042640284, 0.286879124779008, 0.3002175954556907,
         0.286879124779008, 0.2480481042640284, 0.1871698817803052,
         0.1096122732669949, 0.0181818181818182],
    ),
    11: (
        [-1.0, -0.9448992722228822, -0.8192793216440067, -0.6328761530318606,
         -0.3995309409653489, -0.1365529328549276, 0.1365529328549276,
         0.3995309409653489, 0.6328761530318606, 0.8192793216440067,
         0.9448992722228822, 1.0],
        [0.0151515151515152, 0.0916845174131962, 0.1579747055643701,
         0.2125084177610211, 0.2512756031992013, 0.2714052409106962,
         0.2714052409106962, 0.2512756031992013, 0.2125084177610211,
         0.1579747055643701, 0.0916845174131962, 0.0151515151515152],
    ),
    12: (
        [-1.0, -0.9533098466421639, -0.8463475646518723, -0.6861884690817575,
         -0.4829098210913362, -0.24928693010624, 0.0, 0.24928693010624,
         0.4829098210913362, 0.6861884690817575, 0.8463475646518723,
         0.9533098466421639, 1.0],
        [0.0128205128205128, 0.0778016867468189, 0.1349819266896083,
         0.1836468652035501, 0.2207677935661101, 0.2440157903066763,
         0.2519308493334467, 0.2440157903066763, 0.2207677935661101,
         0.1836468652035501, 0.1349819266896083, 0.0778016867468189,
         0.0128205128205128],
    ),
}


class ReferenceElement(NamedTuple):
    """GLL nodes, quadrature weights, and nodal differentiation matrix."""

    nodes: np.ndarray  # xi_i, shape (k + 1,)
    weights: np.ndarray  # w_i, shape (k + 1,)
    derivative: np.ndarray  # D_hat, shape (k + 1, k + 1)


@lru_cache(maxsize=12) # Cache the reference element for each degree k = 1, ..., 12.
def reference_element(degree: int) -> ReferenceElement:
    """Reuse the same reference data for all elements of a given degree k."""
    if isinstance(degree, bool) or not isinstance(degree, int) or degree not in _RULES:
        raise ValueError("degree must be an integer from 1 through 12")
    nodes, weights = map(np.asarray, _RULES[degree])

    # Entry (i, j) is xi_i - xi_j. The diagonal zeros become ones so the
    # row product gives the denominator of lambda_i = 1/prod_{j != i}(xi_i - xi_j).
    node_differences = nodes[:, None] - nodes[None, :]
    off_diagonal = ~np.eye(degree + 1, dtype=bool)
    safe_differences = np.where(off_diagonal, node_differences, 1.0)
    barycentric_weights = 1.0 / np.prod(safe_differences, axis=1)

    # For i != j, ell_j'(xi_i) = lambda_j / (lambda_i * (xi_i - xi_j)).
    # DGSEM 1D differentiation matrix D_hat[i, j] = ell_j'(xi_i),
    # Also (DGSEM-GLL) 1D differentiation matrix's interior diagonal entries are zero.
    derivative = np.where(
        off_diagonal,
        barycentric_weights[None, :] / barycentric_weights[:, None] / safe_differences,
        0.0,
    )

    # The Lagrange basis sums to one, so each row of D_hat must sum to zero.
    # Set each diagonal to the negative sum of its off-diagonal entries.
    derivative -= np.diag(np.sum(derivative, axis=1))
    return ReferenceElement(nodes, weights, derivative)
