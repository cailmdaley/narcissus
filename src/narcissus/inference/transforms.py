"""Smooth bijections between unconstrained reals and bounded boxes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, ArrayLike, Float


def to_box(
    u: Float[ArrayLike, "..."],
    low: Float[ArrayLike, "..."],
    high: Float[ArrayLike, "..."],
) -> Float[Array, "..."]:
    """Map unconstrained reals to the open box ``(low, high)`` via the logistic sigmoid."""
    u_a, lo_a, hi_a = jnp.asarray(u), jnp.asarray(low), jnp.asarray(high)
    return lo_a + (hi_a - lo_a) * jax.nn.sigmoid(u_a)


def from_box(
    x: Float[ArrayLike, "..."],
    low: Float[ArrayLike, "..."],
    high: Float[ArrayLike, "..."],
) -> Float[Array, "..."]:
    """Map points in ``(low, high)`` to unconstrained reals via the logit transform."""
    x_a, lo_a, hi_a = jnp.asarray(x), jnp.asarray(low), jnp.asarray(high)
    return jnp.log(x_a - lo_a) - jnp.log(hi_a - x_a)


def log_det_to_box(
    u: Float[ArrayLike, "..."],
    low: Float[ArrayLike, "..."],
    high: Float[ArrayLike, "..."],
) -> Float[Array, ""]:
    """Log absolute Jacobian determinant of :func:`to_box` at ``u``."""
    u_a, lo_a, hi_a = jnp.asarray(u), jnp.asarray(low), jnp.asarray(high)
    log_width = jnp.broadcast_to(jnp.log(hi_a - lo_a), jnp.broadcast_shapes(u_a.shape, lo_a.shape, hi_a.shape))
    return jnp.sum(log_width - jax.nn.softplus(u_a) - jax.nn.softplus(-u_a))


def _flatten_bounds(
    bounds: Mapping[str, Any] | tuple[Any, Any],
    example: Any,
    dtype: jnp.dtype,
) -> tuple[Float[Array, "d"], Float[Array, "d"]]:
    """Expand ``bounds`` to flat ``(low, high)`` vectors aligned with ``ravel_pytree(example)``."""
    if isinstance(bounds, tuple) and len(bounds) == 2 and not isinstance(example, Mapping):
        lo = jnp.broadcast_to(jnp.asarray(bounds[0], dtype=dtype), jnp.asarray(example).shape)
        hi = jnp.broadcast_to(jnp.asarray(bounds[1], dtype=dtype), jnp.asarray(example).shape)
        return ravel_pytree(lo)[0], ravel_pytree(hi)[0]

    def _align(ex: Any, bnd: Any) -> tuple[Any, Any]:
        if isinstance(ex, Mapping):
            lo_d, hi_d = {}, {}
            bnd_map = bnd if isinstance(bnd, Mapping) else {}
            for k, v in ex.items():
                lo_d[k], hi_d[k] = _align(v, bnd_map.get(k))
            return lo_d, hi_d
        arr = jnp.asarray(ex, dtype=dtype)
        if bnd is None:
            return jnp.full_like(arr, -jnp.inf), jnp.full_like(arr, jnp.inf)
        lo_v, hi_v = bnd
        return (
            jnp.broadcast_to(jnp.asarray(lo_v, dtype=dtype), arr.shape),
            jnp.broadcast_to(jnp.asarray(hi_v, dtype=dtype), arr.shape),
        )

    lo_tree, hi_tree = _align(example, bounds)
    return ravel_pytree(lo_tree)[0], ravel_pytree(hi_tree)[0]


def _default_example(bounds: Mapping[str, Any] | tuple[Any, Any], dtype: jnp.dtype) -> Any:
    """Build a midpoint pytree from ``bounds`` when no explicit example is supplied."""
    if isinstance(bounds, Mapping):
        return {k: _default_example(v, dtype) for k, v in bounds.items()}
    lo, hi = jnp.asarray(bounds[0], dtype=dtype), jnp.asarray(bounds[1], dtype=dtype)
    if not bool(jnp.all(jnp.isfinite(lo) & jnp.isfinite(hi))):
        raise ValueError("Supply `example` when `bounds` contains non-finite entries.")
    return 0.5 * (lo + hi)


def unconstrain(
    log_density: Callable[[Any], Float[Array, ""]],
    bounds: Mapping[str, Any] | tuple[Any, Any],
    example: Any = None,
) -> tuple[
    Callable[[Float[Array, "d"]], Float[Array, ""]],
    Callable[[Float[Array, "... d"]], Any],
    Callable[[Any], Float[Array, "d"]],
]:
    """Turn ``log_density`` over bounded parameters into a density over a flat unconstrained vector.

    Parameters
    ----------
    log_density
        Target log density accepting a parameter dict, array, or nested pytree.
    bounds
        Mapping from parameter names to ``(low, high)`` pairs (matching the structure of
        ``example``; omitted keys or ``(-inf, inf)`` stay unconstrained), or a single
        ``(low, high)`` pair for an array-valued position.
    example
        Example parameter pytree defining leaf shapes and unconstrained keys. When omitted,
        constructed from the midpoints of ``bounds``.

    Returns
    -------
    log_density_u
        Log density on unconstrained flat vectors ``u`` including the logit log-Jacobian.
    to_constrained
        Maps unconstrained vector(s) of shape ``(..., d)`` back to the parameter pytree with
        matching leading batch axes.
    to_unconstrained
        Maps a constrained parameter pytree to a flat unconstrained vector of shape ``(d,)``.
    """
    dtype = jnp.asarray(0.0).dtype
    ex_tree = _default_example(bounds, dtype) if example is None else jax.tree.map(
        lambda v: jnp.asarray(v, dtype=dtype), example
    )
    _, unravel = ravel_pytree(ex_tree)
    lo, hi = _flatten_bounds(bounds, ex_tree, dtype)

    fin_lo = jnp.isfinite(lo)
    fin_hi = jnp.isfinite(hi)
    bounded = fin_lo & fin_hi
    if not isinstance(lo, jax.core.Tracer) and not isinstance(hi, jax.core.Tracer):
        if bool(jnp.any(fin_lo != fin_hi)):
            raise ValueError(
                "Half-bounded intervals are not supported by `unconstrain`; "
                "use finite `(low, high)` boxes or `(-inf, inf)`."
            )
        unbounded_bad = (~fin_lo) & (~fin_hi) & ((lo != -jnp.inf) | (hi != jnp.inf))
        if bool(jnp.any(unbounded_bad)) or bool(jnp.any(bounded & (lo >= hi))):
            raise ValueError("Bounds must satisfy `low < high` for every bounded dimension and `(-inf, inf)` when unbounded.")
    safe_lo = jnp.where(bounded, lo, 0.0)
    safe_hi = jnp.where(bounded, hi, 1.0)

    def _vec_to_x(u: Float[Array, "... d"]) -> Float[Array, "... d"]:
        return jnp.where(bounded, to_box(u, safe_lo, safe_hi), u)

    def _vec_log_det(u: Float[Array, "d"]) -> Float[Array, ""]:
        per_dim = jnp.log(safe_hi - safe_lo) - jax.nn.softplus(u) - jax.nn.softplus(-u)
        return jnp.sum(jnp.where(bounded, per_dim, 0.0))

    def to_constrained(u: Float[ArrayLike, "... d"]) -> Any:
        x = _vec_to_x(jnp.asarray(u, dtype=dtype))
        batch = x.shape[:-1]
        if not batch:
            return unravel(x)
        batched = jax.vmap(unravel)(x.reshape(-1, x.shape[-1]))
        return jax.tree.map(lambda a: a.reshape(*batch, *a.shape[1:]), batched)

    def to_unconstrained(params: Any) -> Float[Array, "d"]:
        x_flat, _ = ravel_pytree(jax.tree.map(lambda v: jnp.asarray(v, dtype=dtype), params))
        safe_x = jnp.where(bounded, x_flat, 0.5)
        return jnp.where(bounded, from_box(safe_x, safe_lo, safe_hi), x_flat)

    def log_density_u(u: Float[Array, "d"]) -> Float[Array, ""]:
        u_a = jnp.asarray(u, dtype=dtype)
        return log_density(unravel(_vec_to_x(u_a))) + _vec_log_det(u_a)

    return log_density_u, to_constrained, to_unconstrained
