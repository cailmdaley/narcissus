"""Legendre polynomials, spherical Bessel functions and splines of the `fullshape` modules."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike


def legendre(ell: int, x: ArrayLike) -> ArrayLike:
    """Legendre polynomial `L_ell(x)` of a NumPy or JAX array, by the three-term recurrence."""
    previous, value = 0.0 * x, 0.0 * x + 1.0
    for n in range(ell):
        previous, value = value, ((2 * n + 1) * x * value - n * previous) / (n + 1)
    return value


def spherical_bessel_j(ell: int, x: ArrayLike) -> jax.Array:
    """Exact spherical Bessel function `j_l(x)` for `ell in (0, 2, 4)` with safe small-x expansion."""
    x = jnp.asarray(x)
    x2 = x * x

    if ell == 0:
        small = jnp.abs(x) < 0.05
        xs = jnp.where(small, 1.0, x)
        taylor = 1.0 - x2 / 6.0 + (x2 * x2) / 120.0 - (x2 ** 3) / 5040.0
        exact = jnp.sin(xs) / xs
        return jnp.where(small, taylor, exact)
    if ell == 2:
        small = jnp.abs(x) < 0.2
        xs = jnp.where(small, 1.0, x)
        xs2 = xs * xs
        taylor = (
            x2 / 15.0
            - (x2 * x2) / 210.0
            + (x2 ** 3) / 7560.0
            - (x2 ** 4) / 498960.0
            + (x2 ** 5) / 51891840.0
        )
        exact = ((3.0 / xs2 - 1.0) * jnp.sin(xs) - (3.0 / xs) * jnp.cos(xs)) / xs
        return jnp.where(small, taylor, exact)
    if ell == 4:
        # Use Taylor expansion below |x| = 0.5 to avoid 1/x^5 catastrophic cancellation
        small = jnp.abs(x) < 0.5
        xs = jnp.where(small, 1.0, x)
        xs2 = xs * xs
        xs3 = xs2 * xs
        xs4 = xs2 * xs2
        # j_4(x) = sum_{k=0}^inf (-1)^k x^{4+2k} / (2^k k! (2k + 9)!!)
        taylor = (
            (x2 * x2) / 945.0
            - (x2 ** 3) / 20790.0
            + (x2 ** 4) / 1081080.0
            - (x2 ** 5) / 97297200.0
            + (x2 ** 6) / 13232419200.0
            - (x2 ** 7) / 2514159648000.0
        )
        exact = (
            ((105.0 / xs4 - 45.0 / xs2 + 1.0) * jnp.sin(xs) - (105.0 / xs3 - 10.0 / xs) * jnp.cos(xs))
            / xs
        )
        return jnp.where(small, taylor, exact)
    raise ValueError(f"Unsupported multipole ell={ell}; supported are (0, 2, 4)")


def cubic_spline(
    x_eval: jax.Array, x_grid: jax.Array, y_grid: jax.Array
) -> jax.Array:
    """Differentiable natural cubic spline interpolation.

    Parameters
    ----------
    x_eval
        Query coordinates, arbitrary shape `(...)`.
    x_grid
        Strictly increasing 1D knot locations, shape `(n,)`.
    y_grid
        Values at `x_grid`, shape `(..., n)` (last axis matches `x_grid`).

    Returns
    -------
    Interpolated values of shape `(*y_grid.shape[:-1], *x_eval.shape)`.
    """
    x_grid = jnp.asarray(x_grid)
    y_grid = jnp.asarray(y_grid)
    x_eval = jnp.asarray(x_eval)
    dtype = jnp.result_type(x_grid, y_grid, x_eval)
    x_grid = x_grid.astype(dtype)
    y_grid = y_grid.astype(dtype)
    x_eval = x_eval.astype(dtype)

    n = x_grid.shape[0]
    batch_shape = y_grid.shape[:-1]
    y_2d = y_grid.reshape(-1, n)  # (B, n)
    eval_shape = x_eval.shape
    xe_1d = x_eval.reshape(-1)  # (M,)

    h = jnp.diff(x_grid)  # (n-1,)
    # Natural cubic spline tridiagonal system for interior second derivatives M_1..M_{n-2}
    dl = jnp.concatenate([jnp.zeros((1,), dtype=dtype), h[1:-1]])
    d = 2.0 * (h[:-1] + h[1:])
    du = jnp.concatenate([h[1:-1], jnp.zeros((1,), dtype=dtype)])

    dy = jnp.diff(y_2d, axis=-1) / h[None, :]  # (B, n-1)
    rhs = 6.0 * (dy[:, 1:] - dy[:, :-1])  # (B, n-2)
    # tridiagonal_solve expects (m_int, B)
    M_int = jax.lax.linalg.tridiagonal_solve(dl, d, du, rhs.T).T  # (B, n-2)
    zeros_b = jnp.zeros((y_2d.shape[0], 1), dtype=dtype)
    M = jnp.concatenate([zeros_b, M_int, zeros_b], axis=-1)  # (B, n)

    idx = jnp.clip(jnp.searchsorted(x_grid, xe_1d, side="right") - 1, 0, n - 2)
    x0 = x_grid[idx]
    hi = h[idx]
    t = (xe_1d - x0) / hi
    u = 1.0 - t

    y0 = y_2d[:, idx]
    y1 = y_2d[:, idx + 1]
    M0 = M[:, idx]
    M1 = M[:, idx + 1]

    vals = (
        u[None, :] * y0
        + t[None, :] * y1
        + (hi * hi / 6.0)[None, :] * ((u**3 - u)[None, :] * M0 + (t**3 - t)[None, :] * M1)
    )
    return vals.reshape(batch_shape + eval_shape)
