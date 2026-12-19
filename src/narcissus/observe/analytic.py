"""Analytic catalogue-level observation: ``observe(c, cond, latents) -> c_hat``.

Applies shear response ``R``, multiplicative bias ``m``, and Gaussian shape
measurement noise under the shared catalogue schema beside `observe.pixels`
and `observe.emulated`.

Catalogue schema
----------------
- ``c``: length-``n`` arrays ``ra``, ``dec``, ``e_int`` ``(n, 2)``, ``gamma``
  ``(n, 2)``, ``e`` ``(n, 2)``, ``weight``, ``tomo_bin``.
- ``cond``: ``response``, ``m``, and ``sigma_meas`` (each scalar, per-bin
  ``(n_bins,)``, or per-galaxy ``(n,)``).
- ``latents``: dict with ``z_shape`` of shape ``(n, 2)`` (standard normal).
- ``c_hat``: aligned arrays ``ra``, ``dec``, ``p_det``, ``weight``, and
  ``e`` ``(n, 2)``, matching `observe.emulated.observe`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

__all__ = ["draw_latents", "observe"]


def _broadcast_per_galaxy(
    value: ArrayLike, tomo_bin: Array, n: int, dtype: Any
) -> Float[Array, "n"]:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n,))
    if arr.shape == (n,):
        return arr
    return arr[tomo_bin]


def draw_latents(
    key: PRNGKeyArray,
    cond: Mapping[str, Any],
    n: int,
    *,
    dtype: Any = None,
) -> dict[str, Array]:
    """Draw unit-normal measurement-noise latents `{'z_shape': (n, 2)}`."""
    del cond
    rdtype = (
        jnp.float64 if (dtype is None and jax.config.jax_enable_x64)
        else (jnp.float32 if dtype is None else dtype)
    )
    return {"z_shape": jax.random.normal(key, (int(n), 2), dtype=rdtype)}


# @sc [decision:recipe_observation_contract,decision:observe_and_transfer.observation_layer]
def observe(
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
    latents: Mapping[str, ArrayLike],
) -> dict[str, Array]:
    """Apply shear response, multiplicative bias `m`, and Gaussian shape noise."""
    e_int = jnp.asarray(c["e_int"])
    dtype = e_int.dtype
    n = e_int.shape[0]
    tomo_bin = jnp.asarray(c["tomo_bin"], dtype=jnp.int32)
    z = jnp.asarray(latents["z_shape"], dtype=dtype)

    resp = _broadcast_per_galaxy(cond["response"], tomo_bin, n, dtype)
    m = _broadcast_per_galaxy(cond["m"], tomo_bin, n, dtype)
    sigma_meas = _broadcast_per_galaxy(cond["sigma_meas"], tomo_bin, n, dtype)

    delta_e = jnp.asarray(c["e"], dtype=dtype) - e_int if "e" in c else jnp.asarray(c["gamma"], dtype=dtype)
    gain = resp * (1.0 + m)
    e_hat = e_int + gain[:, None] * delta_e + sigma_meas[:, None] * z

    return {
        "ra": jnp.asarray(c["ra"]),
        "dec": jnp.asarray(c["dec"]),
        "p_det": jnp.ones(n, dtype=dtype),
        "weight": jnp.asarray(c["weight"], dtype=dtype),
        "e": e_hat,
    }
