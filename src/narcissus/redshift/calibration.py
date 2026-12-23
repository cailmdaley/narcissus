"""Self-organising maps: groups of objects with similar features.

`train_som` fits a two-dimensional grid of cells to a feature matrix and
`assign_som` gives each object its nearest cell. Two distances are available:
the Euclidean distance between standardised features, and the noise-aware asinh
flux distance of DES's `NoiseSOM` (Sánchez et al. 2020, Appendix A) for fluxes
with errors. `group_som_cells` merges similar cells hierarchically.

`observe.selection.organised_visibility` groups sky pixels of similar observing
conditions this way. Assignment is discrete, so it has no useful gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SOM:
    """Self-organising map stored as a JAX pytree.

    Attributes
    ----------
    code : (n_cells, n_features) array
        Cell prototype vectors (standardised features for Euclidean SOMs,
        positive template fluxes for asinh SOMs).
    shape : (ny, nx) tuple of ints
        2D grid dimensions; ``ny * nx == n_cells``.
    center : (n_features,) array
        Feature mean subtracted before Euclidean assignment (zeros if unstandardised).
    scale : (n_features,) array
        Feature standard deviation divided before Euclidean assignment (ones if unstandardised).
    metric : str
        ``"euclidean"`` or ``"asinh"``.
    wrap : bool
        Whether the 2D grid has toroidal (periodic) boundary conditions.
    """

    code: jax.Array
    shape: tuple[int, int]
    center: jax.Array
    scale: jax.Array
    metric: str = "euclidean"
    wrap: bool = False

    @property
    def n_cells(self) -> int:
        return int(self.shape[0] * self.shape[1])

    def tree_flatten(self):
        return (self.code, self.center, self.scale), (self.shape, self.metric, self.wrap)

    @classmethod
    def tree_unflatten(cls, aux, children):
        code, center, scale = children
        shape, metric, wrap = aux
        return cls(code=code, shape=shape, center=center, scale=scale, metric=metric, wrap=wrap)


def _scale_grid(
    ln_scale_sigma: float,
    ln_scale_step: float,
    max_sigma: float,
    dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Scale factors ``s``, ``ln_s`` and quadratic penalty ``(ln s / sigma)^2``."""
    if ln_scale_sigma > 0.0:
        n_s = int(math.ceil(max_sigma * ln_scale_sigma / ln_scale_step))
        ln_s = jnp.linspace(
            -max_sigma * ln_scale_sigma,
            max_sigma * ln_scale_sigma,
            n_s,
            dtype=dtype,
        )
        s = jnp.exp(ln_s)
        s_penalty = (ln_s / ln_scale_sigma) ** 2
    else:
        ln_s = jnp.zeros((1,), dtype=dtype)
        s = jnp.ones((1,), dtype=dtype)
        s_penalty = jnp.zeros((1,), dtype=dtype)
    return s, ln_s, s_penalty


def _gaussian_1d_matrix(n: int, sigma: float, wrap: bool, dtype) -> jax.Array:
    """1D Gaussian smoothing matrix matching ``scipy.ndimage.gaussian_filter``."""
    if sigma <= 0.0:
        return jnp.eye(n, dtype=dtype)
    idx = np.arange(n, dtype=np.int64)
    diff = idx[:, None] - idx[None, :]
    if wrap:
        half = n // 2
        d = ((diff + half) % n) - half
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        return jnp.asarray(w, dtype=dtype)
    radius = int(4.0 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    phi = np.exp(-0.5 * (offsets / sigma) ** 2)
    phi /= phi.sum()
    mat = np.zeros((n, n), dtype=np.float64)
    mask = np.abs(diff) <= radius
    mat[mask] = phi[diff[mask] + radius]
    return jnp.asarray(mat, dtype=dtype)


def _euclidean_dsq_block(code: jax.Array, x: jax.Array) -> jax.Array:
    """Squared Euclidean distances ``(B, C)`` via BLAS matrix multiply."""
    x_sq = jnp.sum(x * x, axis=-1, keepdims=True)
    c_sq = jnp.sum(code * code, axis=-1)[None, :]
    return jnp.maximum(x_sq + c_sq - 2.0 * (x @ code.T), 0.0)


def _asinh_dsq_block(
    cells: jax.Array,
    fluxes: jax.Array,
    errors: jax.Array,
    s: jax.Array,
    ln_s: jax.Array,
    s_penalty: jax.Array,
) -> jax.Array:
    """DES ``AsinhMetric`` distance squared ``(B, C)``, minimised over the flux scale ``s``.

    A linear flux distance at low S/N that becomes logarithmic at high S/N. The
    scales are scanned one by one to bound memory.
    """
    vf = fluxes / errors
    df = jnp.arcsinh(vf)
    # Clamp the exponent at 10 (exp(20) >> 1000) so that it cannot overflow
    w = jnp.minimum(jnp.exp(2.0 * jnp.minimum(vf - 4.0, 10.0)), 1000.0)
    inv_1pw = 1.0 / (1.0 + w)
    h = jnp.sqrt(1.0 + vf * vf)

    inv_err = 1.0 / errors
    cells_t = cells.T  # (F, C): keep cell axis contiguous for CPU SIMD vectorisation
    vn = inv_err[:, :, None] * cells_t[None, :, :]  # (B, F, C)
    log_2_vn = jnp.log(2.0 * cells_t)[None, :, :] - jnp.log(errors)[:, :, None]
    w_b = w[:, :, None]
    inv_1pw_b = inv_1pw[:, :, None]
    df_b = df[:, :, None]
    h_b = h[:, :, None]

    def _one_scale(s_k, ln_s_k, pen_k):
        vn_s = s_k * vn
        dn = (jnp.arcsinh(vn_s) + w_b * (log_2_vn + ln_s_k)) * inv_1pw_b
        d = (dn - df_b) * h_b
        return jnp.sum(d * d, axis=1) + pen_k

    def _scan_min(best, elem):
        return jnp.minimum(best, _one_scale(*elem)), None

    dsq0 = _one_scale(s[0], ln_s[0], s_penalty[0])
    dsq, _ = jax.lax.scan(_scan_min, dsq0, (s[1:], ln_s[1:], s_penalty[1:]))
    return dsq


@jax.jit
def _euclid_chunk(code: jax.Array, x: jax.Array, center: jax.Array, scale: jax.Array):
    xs = (x - center) / scale
    dsq = _euclidean_dsq_block(code, xs)
    idx = jnp.argmin(dsq, axis=-1).astype(jnp.int32)
    best = jnp.take_along_axis(dsq, idx[:, None], axis=-1)[:, 0]
    return idx, best


@jax.jit
def _asinh_chunk(
    code: jax.Array,
    fluxes: jax.Array,
    errors: jax.Array,
    s: jax.Array,
    ln_s: jax.Array,
    s_penalty: jax.Array,
    min_error: ArrayLike,
):
    ee = jnp.maximum(errors, jnp.abs(fluxes) * min_error)
    dsq = _asinh_dsq_block(code, fluxes, ee, s, ln_s, s_penalty)
    idx = jnp.argmin(dsq, axis=-1).astype(jnp.int32)
    best = jnp.take_along_axis(dsq, idx[:, None], axis=-1)[:, 0]
    return idx, best


def _chunk(arr, start: int, batch_size: int, dtype, fill: float = 0.0) -> jax.Array:
    """Rows ``start : start + batch_size``, padded with ``fill`` past the end so that shapes stay static."""
    chunk = jnp.asarray(arr[start : start + batch_size], dtype=dtype)
    return jnp.pad(chunk, ((0, batch_size - len(chunk)), (0, 0)), constant_values=fill)


def assign_som(
    som: SOM,
    features: jax.Array | np.ndarray,
    *,
    errors: jax.Array | np.ndarray | None = None,
    min_error: float = 0.0,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    batch_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Nearest cell of each object, and the squared distance to it.

    Parameters
    ----------
    som : SOM
        Trained map, or one built from given cell prototypes.
    features : (n_obj, n_features) array
        Feature vectors (or fluxes when ``som.metric == "asinh"``).
    errors : (n_obj, n_features) array, optional
        Flux uncertainties, required when ``som.metric == "asinh"``.
    min_error, ln_scale_sigma, ln_scale_step, max_sigma : float
        Parameters of the asinh distance: fractional error floor, prior width of the
        log flux scale of each object, grid spacing in it, and half-range in units of
        the width. With ``ln_scale_sigma=0`` the scale is fixed to 1.
    batch_size : int, optional
        Chunk size along the object axis for bounded-memory evaluation on large
        catalogues. Defaults to 16384 (Euclidean) or 256 (asinh).

    Returns
    -------
    cells : (n_obj,) int32 array
    dsq : (n_obj,) array
    """
    n = len(features)
    dtype = jnp.result_type(som.code.dtype, features.dtype)
    code = som.code.astype(dtype)
    if som.metric == "euclidean":
        size = min(n, batch_size or 16384)
        center, scale = som.center.astype(dtype), som.scale.astype(dtype)

        def nearest(start):
            return _euclid_chunk(code, _chunk(features, start, size, dtype), center, scale)
    elif som.metric == "asinh":
        size = min(n, batch_size or 256)
        scales = _scale_grid(ln_scale_sigma, ln_scale_step, max_sigma, dtype)

        def nearest(start):
            fluxes, errs = _chunk(features, start, size, dtype), _chunk(errors, start, size, dtype, fill=1.0)
            return _asinh_chunk(code, fluxes, errs, *scales, min_error)
    else:
        raise ValueError(f"Unknown SOM metric {som.metric!r}")

    cells, dsq = np.empty(n, dtype=np.int32), np.empty(n, dtype=dtype)
    for start in range(0, n, size):
        m = min(size, n - start)
        cells_b, dsq_b = nearest(start)
        cells[start : start + m], dsq[start : start + m] = np.asarray(cells_b)[:m], np.asarray(dsq_b)[:m]
    return jnp.asarray(cells), jnp.asarray(dsq)


def _init_som_code(
    x: jax.Array,
    shape: tuple[int, int],
    init: str | jax.Array | np.ndarray,
    key: jax.Array | None,
    log_domain: bool,
    errors: jax.Array | None,
) -> jax.Array:
    ny, nx = shape
    n_cells = ny * nx
    dtype = x.dtype

    if not isinstance(init, str):
        arr = jnp.asarray(init, dtype=dtype).reshape(n_cells, x.shape[1])
        return arr

    work = jnp.log(jnp.maximum(x, errors)) if log_domain else x

    if init == "pca":
        work_c = work - jnp.mean(work, axis=0) if log_domain else work
        _, s, vt = jnp.linalg.svd(work_c, full_matrices=False)
        gx, gy = jnp.meshgrid(
            jnp.linspace(-2.0, 2.0, nx, dtype=dtype),
            jnp.linspace(-2.0, 2.0, ny, dtype=dtype),
        )
        grid = jnp.stack([gx, gy], axis=-1).reshape(-1, 2)
        code = grid @ (vt[:2] * s[:2, None] / math.sqrt(work.shape[0]))
        if log_domain:
            code = code + jnp.mean(work, axis=0)
        if key is not None:
            code = code + 0.001 * jax.random.normal(key, code.shape, dtype=dtype)
        return jnp.exp(code) if log_domain else code

    if init == "sample":
        idx = jax.random.choice(key, work.shape[0], shape=(n_cells,), replace=False)
        code = work[idx]
        return jnp.exp(code) if log_domain else code

    if init == "uniform":
        lo = jnp.min(work, axis=0)
        hi = jnp.max(work, axis=0)
        u = jax.random.uniform(key, (n_cells, work.shape[1]), dtype=dtype)
        code = lo + (hi - lo) * u
        return jnp.exp(code) if log_domain else code

    raise ValueError(f"Unknown init={init!r}; expected 'pca', 'sample', 'uniform', or an array.")


# @sc [decision:redshift_calibration.som_distance]
def train_som(
    features: jax.Array | np.ndarray,
    shape: tuple[int, int],
    *,
    metric: str = "euclidean",
    errors: jax.Array | np.ndarray | None = None,
    epochs: int = 60,
    sigma_init: float | None = None,
    sigma_final: float = 0.5,
    standardize: bool = True,
    wrap: bool = False,
    init: str | jax.Array | np.ndarray = "pca",
    key: jax.Array | None = None,
    min_error: float = 0.01,
    ln_scale_sigma: float = 0.4,
    ln_scale_step: float = 0.02,
    max_sigma: float = 3.0,
    batch_size: int | None = None,
) -> SOM:
    """Train a 2D batch self-organising map in JAX.

    For ``metric="euclidean"`` with ``wrap=False`` and ``init="pca"``, this matches
    ``sp_validation.nz.calibration.train``: PCA initialisation, geometric Gaussian
    neighbourhood decay, and batch cell updates smoothed on the 2D grid.

    For ``metric="asinh"``, assigns objects with DES's ``AsinhMetric`` (flux scale
    minimisation) and performs SNR-weighted batch updates in log-flux space so
    template fluxes stay strictly positive while negative/low-S/N bands do not bias
    the prototypes.

    Parameters
    ----------
    features : (n_train, n_features) array
        Training features (or fluxes for ``metric="asinh"``).
    shape : (ny, nx) tuple of ints
        2D SOM grid dimensions.
    metric : {"euclidean", "asinh"}
        Distance metric.
    errors : (n_train, n_features) array, optional
        Flux uncertainties, required for ``metric="asinh"``.
    epochs : int
        Number of batch training epochs.
    sigma_init, sigma_final : float
        Initial (default ``max(shape) / 5``) and final Gaussian smoothing radii.
    standardize : bool
        Standardise features to zero mean and unit variance for Euclidean SOMs.
    wrap : bool
        Toroidal (periodic) grid when True, planar when False.
    init : {"pca", "sample", "uniform"} or array
        Initialisation strategy, or explicit starting code array.
    key : jax.Array, optional
        PRNG key for random jitter (``"pca"``) or random initialisation.
    min_error, ln_scale_sigma, ln_scale_step, max_sigma : float
        Noise-aware metric parameters for ``metric="asinh"``.
    batch_size : int, optional
        Chunk size for the assignment within each epoch.
    """
    ny, nx = int(shape[0]), int(shape[1])
    n_cells = ny * nx
    x_raw = jnp.asarray(features)
    dtype = x_raw.dtype
    n_feat = x_raw.shape[1]

    sig0 = max(ny, nx) / 5.0 if sigma_init is None else float(sigma_init)
    sigmas = np.geomspace(sig0, float(sigma_final), int(epochs))

    if metric == "euclidean":
        if standardize:
            center = jnp.mean(x_raw, axis=0)
            scale = jnp.std(x_raw, axis=0)
            scale = jnp.where(scale == 0, jnp.ones_like(scale), scale)
            x = (x_raw - center) / scale
        else:
            center = jnp.zeros((n_feat,), dtype=dtype)
            scale = jnp.ones((n_feat,), dtype=dtype)
            x = x_raw

        code = _init_som_code(x, (ny, nx), init, key, log_domain=False, errors=None)
        zero_c = jnp.zeros((n_feat,), dtype=dtype)
        one_s = jnp.ones((n_feat,), dtype=dtype)

        @jax.jit
        def _euclid_update(code_cur, cells_idx, ky, kx):
            counts = jnp.zeros((n_cells,), dtype=dtype).at[cells_idx].add(1.0).reshape(ny, nx)
            sums = jnp.zeros((n_cells, n_feat), dtype=dtype).at[cells_idx].add(x).reshape(ny, nx, n_feat)
            den = (ky @ counts @ kx.T).reshape(n_cells)
            num = jnp.einsum("ay,bx,yxf->abf", ky, kx, sums).reshape(n_cells, n_feat)
            return jnp.where((den > 1e-15)[:, None], num / jnp.where(den > 1e-15, den, 1.0)[:, None], code_cur)

        for sigma in sigmas:
            tmp_som = SOM(code=code, shape=(ny, nx), center=zero_c, scale=one_s, metric="euclidean", wrap=wrap)
            cells_idx, _ = assign_som(tmp_som, x, batch_size=batch_size)
            ky = _gaussian_1d_matrix(ny, float(sigma), wrap, dtype)
            kx = _gaussian_1d_matrix(nx, float(sigma), wrap, dtype)
            code = _euclid_update(code, cells_idx, ky, kx)

        return SOM(code=code, shape=(ny, nx), center=center, scale=scale, metric="euclidean", wrap=wrap)

    if metric == "asinh":
        err_raw = jnp.asarray(errors, dtype=dtype)
        ee = jnp.maximum(err_raw, jnp.abs(x_raw) * min_error)
        code = _init_som_code(x_raw, (ny, nx), init, key, log_domain=True, errors=ee)

        vf_pos = jnp.maximum(x_raw / ee, 0.0)
        band_w = (vf_pos * vf_pos) / (1.0 + vf_pos * vf_pos)
        log_flux = jnp.log(jnp.maximum(x_raw, ee))
        wy = band_w * log_flux
        zero_c = jnp.zeros((n_feat,), dtype=dtype)
        one_s = jnp.ones((n_feat,), dtype=dtype)

        @jax.jit
        def _asinh_update(code_cur, cells_idx, ky, kx):
            w_sum = jnp.zeros((n_cells, n_feat), dtype=dtype).at[cells_idx].add(band_w).reshape(ny, nx, n_feat)
            wy_sum = jnp.zeros((n_cells, n_feat), dtype=dtype).at[cells_idx].add(wy).reshape(ny, nx, n_feat)
            den = jnp.einsum("ay,bx,yxf->abf", ky, kx, w_sum).reshape(n_cells, n_feat)
            num = jnp.einsum("ay,bx,yxf->abf", ky, kx, wy_sum).reshape(n_cells, n_feat)
            log_next = jnp.where(den > 1e-12, num / jnp.where(den > 1e-12, den, 1.0), jnp.log(code_cur))
            return jnp.exp(log_next)

        for sigma in sigmas:
            tmp_som = SOM(code=code, shape=(ny, nx), center=zero_c, scale=one_s, metric="asinh", wrap=wrap)
            cells_idx, _ = assign_som(
                tmp_som, x_raw, errors=ee, min_error=0.0,
                ln_scale_sigma=ln_scale_sigma, ln_scale_step=ln_scale_step,
                max_sigma=max_sigma, batch_size=batch_size,
            )
            ky = _gaussian_1d_matrix(ny, float(sigma), wrap, dtype)
            kx = _gaussian_1d_matrix(nx, float(sigma), wrap, dtype)
            code = _asinh_update(code, cells_idx, ky, kx)

        return SOM(code=code, shape=(ny, nx), center=zero_c, scale=one_s, metric="asinh", wrap=wrap)

    raise ValueError(f"Unknown metric={metric!r}; expected 'euclidean' or 'asinh'.")


def group_som_cells(som_or_code: SOM | jax.Array | np.ndarray, n_groups: int, *, method: str = "ward") -> np.ndarray:
    """Hierarchically cluster SOM cell prototypes into zero-based group IDs."""
    code = np.asarray(som_or_code.code if isinstance(som_or_code, SOM) else som_or_code, dtype=np.float64)
    return fcluster(linkage(code, method=method), int(n_groups), criterion="maxclust").astype(np.int32) - 1
