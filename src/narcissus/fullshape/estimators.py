"""Fast JAX/GPU-friendly 3D clustering estimators: P_l(k), xi(s, mu), xi_l(s), w_p(r_p).

Implements:
- Mesh assignment (`paint_mesh`) with NGP/CIC/TSC/PCS B-spline kernels in pure JAX,
  supporting both periodic boxes and cut-sky survey volumes, interlacing (Sefusatti et al.
  2016), and exact Hockney-Eastwood / Jing (2005) window compensation.
- Yamamoto FKP 3D power-spectrum multipole estimator (`power_spectrum_multipoles`) for
  even multipoles (ell = 0, 2, 4) using both fixed line-of-sight (periodic box) and
  Hand et al. (2017) spherical-harmonic FFT factorization (15 FFTs total for ell=0,2,4)
  for varying local line-of-sight cut-sky surveys, with shot-noise subtraction and exact
  rfftn Hermitian-weight mode counting.
- Configuration-space 3D correlation multipoles (`correlation_multipoles`: xi(s, mu) and
  xi_l(s)) and projected correlation function (`projected_correlation`: w_p(r_p)) using
  the Landy-Szalay estimator (and exact analytic RR for periodic boxes) with pluggable
  pair-counting backends (`scipy` cKDTree, `corrfunc`, and pure-`jax` chunked GPU/CPU).
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "PowerSpectrumMultipoles",
    "CorrelationMultipoles",
    "ProjectedCorrelation",
    "fkp_weights",
    "paint_mesh",
    "window_compensation",
    "power_spectrum_multipoles",
    "WindowMultipoles",
    "window_multipoles",
    "pair_counts_smu",
    "pair_counts_rppi",
    "correlation_multipoles",
    "projected_correlation",
]

Resampler = Literal["ngp", "cic", "tsc", "pcs"]
Backend = Literal["auto", "scipy", "corrfunc", "jax"]

_RESAMPLER_ORDER: dict[str, int] = {"ngp": 1, "cic": 2, "tsc": 3, "pcs": 4}


class PowerSpectrumMultipoles(NamedTuple):
    """Estimated 3D power-spectrum multipoles P_l(k).

    Attributes
    ----------
    k
        `(n_k,)` effective mode-weighted wavenumber in each bin (same inverse length
        units as `boxsize`, e.g. `h/Mpc` or `1/Mpc`).
    k_edges
        `(n_k + 1,)` bin edges.
    ells
        Tuple of multipole orders computed (e.g. `(0, 2, 4)`).
    poles
        `(len(ells), n_k)` shot-noise-subtracted power-spectrum multipoles.
    poles_raw
        `(len(ells), n_k)` power-spectrum multipoles before shot-noise subtraction.
    n_modes
        `(n_k,)` number of Fourier modes (counting Hermitian conjugates) in each bin.
    shot_noise
        Scalar shot-noise power subtracted from the monopole (`ell = 0`).
    norm
        FKP normalization `I = int d^3x nbar^2 w^2` (or `W_g^2 / V` for a periodic box).
    """

    k: jax.Array
    k_edges: jax.Array
    ells: tuple[int, ...]
    poles: jax.Array
    poles_raw: jax.Array
    n_modes: jax.Array
    shot_noise: jax.Array
    norm: jax.Array


class WindowMultipoles(NamedTuple):
    """Configuration-space survey-window multipoles `Q_l(s)` measured from randoms.

    Attributes
    ----------
    s
        `(n_s,)` mean separation of the mesh points in each bin (`nan` in empty bins).
    s_edges
        `(n_s + 1,)` separation bin edges.
    ells
        Multipole orders computed.
    poles
        `(len(ells), n_s)` window multipoles `Q_l(s)`, divided by `norm`.
    norm
        Normalisation the multipoles were divided by; pass the same value to
        `power_spectrum_multipoles` so `Q_0(s -> 0)` measures how far that normalisation
        is from the window's own.
    cellsize
        Mesh cell size; bins below about three cells carry the mesh's own smoothing.
    """

    s: np.ndarray
    s_edges: np.ndarray
    ells: tuple[int, ...]
    poles: np.ndarray
    norm: float
    cellsize: float


class CorrelationMultipoles(NamedTuple):
    """Estimated 3D configuration-space correlation function xi(s, mu) and multipoles xi_l(s).

    Attributes
    ----------
    s
        `(n_s,)` bin centers (midpoints of `s_edges`).
    s_edges
        `(n_s + 1,)` separation bin edges.
    mu_edges
        `(n_mu + 1,)` cosine angle bin edges in `[0, 1]` (folded `|mu|`) or `[-1, 1]`.
    ells
        Tuple of multipole orders computed.
    xi_smu
        `(n_s, n_mu)` 2D correlation function `xi(s, mu)`.
    poles
        `(len(ells), n_s)` Legendre multipoles `xi_l(s)`.
    dd, dr, rr
        `(n_s, n_mu)` normalized pair counts (`dr` is `None` in periodic analytic-RR mode).
    """

    s: np.ndarray
    s_edges: np.ndarray
    mu_edges: np.ndarray
    ells: tuple[int, ...]
    xi_smu: np.ndarray
    poles: np.ndarray
    dd: np.ndarray
    dr: np.ndarray | None
    rr: np.ndarray


class ProjectedCorrelation(NamedTuple):
    """Estimated projected 2-point correlation function w_p(r_p).

    Attributes
    ----------
    rp
        `(n_rp,)` transverse separation bin centers (geometric mean if log-spaced,
        else arithmetic mean).
    rp_edges
        `(n_rp + 1,)` transverse separation bin edges.
    pi_edges
        `(n_pi + 1,)` line-of-sight separation bin edges in `[0, pi_max]`.
    wp
        `(n_rp,)` projected correlation function `w_p(r_p) = 2 int_0^{pi_max} xi(r_p, pi) d pi`.
    xi_rppi
        `(n_rp, n_pi)` 2D correlation function `xi(r_p, pi)`.
    dd, dr, rr
        `(n_rp, n_pi)` normalized pair counts (`dr` is `None` in periodic analytic-RR mode).
    """

    rp: np.ndarray
    rp_edges: np.ndarray
    pi_edges: np.ndarray
    wp: np.ndarray
    xi_rppi: np.ndarray
    dd: np.ndarray
    dr: np.ndarray | None
    rr: np.ndarray


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fkp_weights(nbar: jax.Array, p0: float = 1e4) -> jax.Array:
    """Optimal Feldman-Kaiser-Peacock weights `w_FKP = 1 / (1 + nbar * P0)`."""
    nbar = jnp.asarray(nbar)
    return 1.0 / (1.0 + nbar * p0)


def _as_3tuple_float(x: float | Sequence[float]) -> tuple[float, float, float]:
    if np.ndim(x) == 0:
        v = float(x)
        return (v, v, v)
    t = tuple(float(v) for v in x)
    if len(t) != 3:
        raise ValueError(f"Expected scalar or length-3 sequence, got length {len(t)}")
    return t


def _as_3tuple_int(x: int | Sequence[int]) -> tuple[int, int, int]:
    if np.ndim(x) == 0:
        v = int(x)
        return (v, v, v)
    t = tuple(int(v) for v in x)
    if len(t) != 3:
        raise ValueError(f"Expected int or length-3 sequence, got length {len(t)}")
    return t


def _as_los_vector(los: str | Sequence[float]) -> tuple[float, float, float]:
    if isinstance(los, str):
        mapping = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        key = los.lower()
        if key not in mapping:
            raise ValueError(f"los string must be 'x', 'y', 'z', or 'firstpoint'/'local', got {los!r}")
        return mapping[key]
    v = np.asarray(los, dtype=np.float64)
    if v.shape != (3,):
        raise ValueError(f"los vector must have shape (3,), got {v.shape}")
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("los vector must be non-zero")
    return (float(v[0] / norm), float(v[1] / norm), float(v[2] / norm))


def _legendre(ell: int, mu: ArrayLike) -> jax.Array | np.ndarray:
    if ell == 0:
        return jnp.ones_like(mu)
    if ell == 2:
        return 0.5 * (3.0 * mu * mu - 1.0)
    if ell == 4:
        mu2 = mu * mu
        return 0.125 * (35.0 * mu2 * mu2 - 30.0 * mu2 + 3.0)
    raise ValueError(f"Unsupported multipole ell={ell}; supported are (0, 2, 4)")


def _real_ylm_basis(ell: int, x: ArrayLike, y: ArrayLike, z: ArrayLike) -> list[jax.Array | np.ndarray]:
    """Real spherical harmonics normalized so sum_m R_{lm}(k_hat) R_{lm}(r_hat) = L_l(k_hat . r_hat).

    Uses unit-vector components `(x, y, z)` with `x^2 + y^2 + z^2 = 1`.
    Number of components is `2 * ell + 1` (1 for ell=0, 5 for ell=2, 9 for ell=4).
    """
    if ell == 0:
        return [jnp.ones_like(x)]
    if ell == 2:
        s3 = math.sqrt(3.0)
        return [
            0.5 * (3.0 * z * z - 1.0),
            s3 * x * z,
            s3 * y * z,
            0.5 * s3 * (x * x - y * y),
            s3 * x * y,
        ]
    if ell == 4:
        x2, y2, z2 = x * x, y * y, z * z
        z4 = z2 * z2
        # Standard orthonormal real spherical harmonics multiplied by sqrt(4*pi / (2*4 + 1))
        # so that sum_m R_{4m}(u) R_{4m}(v) = L_4(u . v).
        c0 = 1.0 / 8.0
        c1 = math.sqrt(10.0) / 4.0
        c2 = math.sqrt(5.0) / 4.0
        c3 = math.sqrt(70.0) / 4.0
        c4 = math.sqrt(35.0) / 8.0
        return [
            c0 * (35.0 * z4 - 30.0 * z2 + 3.0),
            c1 * x * z * (7.0 * z2 - 3.0),
            c1 * y * z * (7.0 * z2 - 3.0),
            c2 * (x2 - y2) * (7.0 * z2 - 1.0),
            c2 * (2.0 * x * y) * (7.0 * z2 - 1.0),
            c3 * z * x * (x2 - 3.0 * y2),
            c3 * z * y * (3.0 * x2 - y2),
            c4 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2),
            c4 * 4.0 * x * y * (x2 - y2),
        ]
    raise ValueError(f"Unsupported multipole ell={ell}; supported are (0, 2, 4)")


# ---------------------------------------------------------------------------
# Mesh assignment, interlacing, and window compensation
# ---------------------------------------------------------------------------


def _1d_bspline_stencil(u: jax.Array, order: int) -> tuple[list[jax.Array], list[jax.Array]]:
    """Return `(indices, weights)` lists of length `order` for 1D B-spline assignment."""
    if order == 1:  # NGP
        i0 = jnp.floor(u + 0.5).astype(jnp.int32)
        return [i0], [jnp.ones_like(u)]
    if order == 2:  # CIC
        i0 = jnp.floor(u).astype(jnp.int32)
        d = u - i0
        return [i0, i0 + 1], [1.0 - d, d]
    if order == 3:  # TSC
        i0 = jnp.floor(u + 0.5).astype(jnp.int32)
        d = u - i0
        w_m1 = 0.5 * (0.5 - d) ** 2
        w_0 = 0.75 - d * d
        w_p1 = 0.5 * (0.5 + d) ** 2
        return [i0 - 1, i0, i0 + 1], [w_m1, w_0, w_p1]
    if order == 4:  # PCS
        i0 = jnp.floor(u).astype(jnp.int32)
        d = u - i0
        omd = 1.0 - d
        w_m1 = (1.0 / 6.0) * omd ** 3
        w_0 = (1.0 / 6.0) * (4.0 - 6.0 * d * d + 3.0 * d ** 3)
        w_p1 = (1.0 / 6.0) * (4.0 - 6.0 * omd * omd + 3.0 * omd ** 3)
        w_p2 = (1.0 / 6.0) * d ** 3
        return [i0 - 1, i0, i0 + 1, i0 + 2], [w_m1, w_0, w_p1, w_p2]
    raise ValueError(f"Unsupported assignment order {order}")


def paint_mesh(
    positions: jax.Array,
    boxsize: float | Sequence[float],
    nmesh: int | Sequence[int],
    *,
    weights: jax.Array | None = None,
    boxcenter: float | Sequence[float] | None = None,
    resampler: Resampler = "tsc",
    shift: float = 0.0,
) -> jax.Array:
    """Paint weighted 3D particle positions onto a uniform mesh using NGP/CIC/TSC/PCS.

    Pure JAX (differentiable w.r.t. `positions` and `weights`, runs on CPU and GPU).
    Particles are wrapped periodically mod `nmesh`; for cut-sky boxes choose `boxsize`
    with at least a few cells of padding beyond the catalog extent.

    Parameters
    ----------
    positions
        `(N, 3)` Cartesian positions.
    boxsize
        Box side length(s) `(Lx, Ly, Lz)` or scalar `L`.
    nmesh
        Grid size `(Nx, Ny, Nz)` or scalar `N`.
    weights
        Optional `(N,)` particle weights (defaults to ones).
    boxcenter
        Center of the box `(cx, cy, cz)`. Defaults to `boxsize / 2` so coordinates
        span `[0, L)`.
    resampler
        Mass-assignment scheme: `'ngp'`, `'cic'`, `'tsc'`, or `'pcs'`.
    shift
        Fractional grid-cell shift added to normalized coordinates (e.g. `0.5` for
        the interlaced mesh).

    Returns
    -------
    mesh
        `(Nx, Ny, Nz)` array of accumulated particle weights per cell.
    """
    key = resampler.lower()
    if key not in _RESAMPLER_ORDER:
        raise ValueError(f"Unknown resampler {resampler!r}; choose from {tuple(_RESAMPLER_ORDER)}")
    order = _RESAMPLER_ORDER[key]

    pos = jnp.asarray(positions)
    dtype = pos.dtype
    L = _as_3tuple_float(boxsize)
    N = _as_3tuple_int(nmesh)
    if boxcenter is None:
        origin = (0.0, 0.0, 0.0)
    else:
        c = _as_3tuple_float(boxcenter)
        origin = (c[0] - 0.5 * L[0], c[1] - 0.5 * L[1], c[2] - 0.5 * L[2])

    w = jnp.ones(pos.shape[0], dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)

    ux = (pos[:, 0] - origin[0]) * (N[0] / L[0]) + shift
    uy = (pos[:, 1] - origin[1]) * (N[1] / L[1]) + shift
    uz = (pos[:, 2] - origin[2]) * (N[2] / L[2]) + shift

    ixs, wxs = _1d_bspline_stencil(ux, order)
    iys, wys = _1d_bspline_stencil(uy, order)
    izs, wzs = _1d_bspline_stencil(uz, order)

    ixs = [jnp.mod(ix, N[0]) for ix in ixs]
    iys = [jnp.mod(iy, N[1]) for iy in iys]
    izs = [jnp.mod(iz, N[2]) for iz in izs]

    mesh = jnp.zeros(N, dtype=dtype)
    for ix, wx in zip(ixs, wxs):
        w_x = w * wx
        for iy, wy in zip(iys, wys):
            w_xy = w_x * wy
            for iz, wz in zip(izs, wzs):
                mesh = mesh.at[ix, iy, iz].add(w_xy * wz)
    return mesh


def window_compensation(
    kx: jax.Array,
    ky: jax.Array,
    kz: jax.Array,
    cellsize: tuple[float, float, float],
    resampler: Resampler = "tsc",
    interlaced: bool = True,
) -> jax.Array:
    """Inverse mass-assignment window factor `1 / W(k)` on the rfftn grid.

    When `interlaced=True`, returns the exact inverse B-spline Fourier kernel
    `prod_a sinc(k_a Delta_a / (2 pi))^{-p}` (Sefusatti et al. 2016).
    When `interlaced=False`, returns the Jing (2005) shot-noise-free alias-compensated
    factor `prod_a C_p(sin(k_a Delta_a / 2))^{-1/2}`.
    """
    key = resampler.lower()
    if key not in _RESAMPLER_ORDER:
        raise ValueError(f"Unknown resampler {resampler!r}")
    p = _RESAMPLER_ORDER[key]

    dx, dy, dz = cellsize
    if interlaced:
        # jnp.sinc(t) = sin(pi t) / (pi t), so t = k * Delta / (2 * pi)
        wx = jnp.sinc(kx * (dx / (2.0 * math.pi))) ** p
        wy = jnp.sinc(ky * (dy / (2.0 * math.pi))) ** p
        wz = jnp.sinc(kz * (dz / (2.0 * math.pi))) ** p
        w = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
        return 1.0 / w

    def _jing_1d(k: jax.Array, d: float) -> jax.Array:
        s2 = jnp.sin(0.5 * k * d) ** 2
        if p == 1:
            c = jnp.ones_like(s2)
        elif p == 2:
            c = 1.0 - (2.0 / 3.0) * s2
        elif p == 3:
            c = 1.0 - s2 + (2.0 / 15.0) * s2 * s2
        elif p == 4:
            c = 1.0 - (4.0 / 3.0) * s2 + (2.0 / 5.0) * s2 * s2 - (4.0 / 315.0) * (s2 ** 3)
        else:
            raise ValueError(f"Unsupported order {p}")
        return 1.0 / jnp.sqrt(c)

    return _jing_1d(kx, dx)[:, None, None] * _jing_1d(ky, dy)[None, :, None] * _jing_1d(kz, dz)[None, None, :]


def _rfftn_interlaced(
    positions: jax.Array,
    weights: jax.Array,
    boxsize: tuple[float, float, float],
    nmesh: tuple[int, int, int],
    boxcenter: tuple[float, float, float] | None,
    resampler: Resampler,
    interlaced: bool,
    phase: jax.Array | None,
    comp: jax.Array | None,
    randoms_positions: jax.Array | None = None,
    randoms_weights: jax.Array | None = None,
    alpha: jax.Array | float = 0.0,
) -> jax.Array:
    """Paint `(data - alpha * randoms)`, optionally interlace, rfftn, and compensate."""
    m0 = paint_mesh(positions, boxsize, nmesh, weights=weights, boxcenter=boxcenter, resampler=resampler, shift=0.0)
    if randoms_positions is not None:
        m0 = m0 - alpha * paint_mesh(
            randoms_positions, boxsize, nmesh, weights=randoms_weights, boxcenter=boxcenter, resampler=resampler, shift=0.0
        )
    fk = jnp.fft.rfftn(m0)

    if interlaced:
        m1 = paint_mesh(positions, boxsize, nmesh, weights=weights, boxcenter=boxcenter, resampler=resampler, shift=0.5)
        if randoms_positions is not None:
            m1 = m1 - alpha * paint_mesh(
                randoms_positions,
                boxsize,
                nmesh,
                weights=randoms_weights,
                boxcenter=boxcenter,
                resampler=resampler,
                shift=0.5,
            )
        fk = 0.5 * (fk + phase * jnp.fft.rfftn(m1))

    if comp is not None:
        fk = fk * comp
    return fk


def _auto_cutsky_box(
    positions: jax.Array,
    randoms_positions: jax.Array | None,
    pad_fraction: float = 0.1,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute a cubic bounding box `(boxsize, boxcenter)` padded by `pad_fraction`."""
    if randoms_positions is not None:
        pmin = jnp.minimum(jnp.min(positions, axis=0), jnp.min(randoms_positions, axis=0))
        pmax = jnp.maximum(jnp.max(positions, axis=0), jnp.max(randoms_positions, axis=0))
    else:
        pmin = jnp.min(positions, axis=0)
        pmax = jnp.max(positions, axis=0)
    center = 0.5 * (pmin + pmax)
    span = float(jnp.max(pmax - pmin))
    L = span * (1.0 + 2.0 * pad_fraction)
    return (L, L, L), (float(center[0]), float(center[1]), float(center[2]))


# ---------------------------------------------------------------------------
# Yamamoto FKP 3D power-spectrum multipole estimator
# ---------------------------------------------------------------------------


# @sc [decision:fullshape_clustering.fullshape_window_and_cov]
def power_spectrum_multipoles(
    positions: ArrayLike,
    *,
    k_edges: ArrayLike | Sequence[float],
    nmesh: int | Sequence[int] = 128,
    boxsize: float | Sequence[float] | None = None,
    boxcenter: float | Sequence[float] | None = None,
    weights: ArrayLike | None = None,
    randoms_positions: ArrayLike | None = None,
    randoms_weights: ArrayLike | None = None,
    randoms_nbar: ArrayLike | None = None,
    ells: Sequence[int] = (0, 2, 4),
    los: str | Sequence[float] = "z",
    resampler: Resampler = "tsc",
    interlaced: bool = True,
    compensated: bool = True,
    shot_noise: float | None = None,
    norm: float | None = None,
    los_origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> PowerSpectrumMultipoles:
    """Estimate 3D power-spectrum multipoles P_l(k) for periodic boxes or cut-sky surveys.

    Supports two geometries:
    - **Periodic box** (`randoms_positions is None` and fixed `los` like `'z'` or a unit
      3-vector): paints `positions`, transforms once (twice if interlaced), and averages
      `L_l(k_hat . los) * |delta(k)|^2 / V` in spherical `k`-shells.
    - **Cut-sky / Yamamoto FKP** (`randoms_positions is not None`, or `los='firstpoint'` /
      `'local'`): uses the Hand et al. (2017) real-spherical-harmonic factorization of the
      Yamamoto estimator (`2*ell + 1` FFTs per multipole, 15 total for `ells=(0, 2, 4)`),
      evaluating exact particle-level line-of-sight unit vectors `r_hat = (x - los_origin) / |x - los_origin|`.

    Parameters
    ----------
    positions
        `(N_d, 3)` Cartesian data positions (e.g. Mpc/h or Mpc).
    k_edges
        `(n_k + 1,)` wavenumber bin edges (inverse units of `positions`).
    nmesh
        Mesh grid size `(Nx, Ny, Nz)` or scalar `N`.
    boxsize
        Box side length(s). Required for periodic boxes; optional for cut-sky catalogs
        (auto-computed with 10% padding if omitted).
    boxcenter
        Center of the box. Defaults to `boxsize / 2` for periodic boxes, or catalog
        midpoint for cut-sky when `boxsize` is auto-computed.
    weights
        `(N_d,)` data weights (default ones; include FKP weights for cut-sky).
    randoms_positions
        `(N_r, 3)` random catalog positions for cut-sky FKP estimation.
    randoms_weights
        `(N_r,)` random catalog weights (default ones).
    randoms_nbar
        `(N_r,)` mean number density `nbar(r)` at random positions, used to compute the
        standard FKP normalization `I = alpha * sum(w_r^2 * nbar_r)`. If omitted in cut-sky
        mode and `norm` is not given, `I` is estimated directly from the random mesh.
    ells
        Multipole orders to compute (subset of `(0, 2, 4)`).
    los
        Line-of-sight specification: `'x'`, `'y'`, `'z'`, a 3-vector for fixed LOS,
        or `'firstpoint'` / `'local'` for varying local Yamamoto LOS (default when
        `randoms_positions` is provided and `los` is `'firstpoint'`/`'local'`).
    resampler
        Mass assignment kernel: `'ngp'`, `'cic'`, `'tsc'`, or `'pcs'`.
    interlaced
        If True, apply Sefusatti et al. (2016) interlacing to cancel odd Nyquist aliases.
    compensated
        If True, divide out the mass-assignment window kernel in Fourier space.
    shot_noise
        Override the shot-noise power subtracted from `ell = 0`.
    norm
        Override the FKP normalization `I`.
    los_origin
        Observer position for local Yamamoto line-of-sight (default `(0, 0, 0)`).

    Returns
    -------
    PowerSpectrumMultipoles
    """
    ells_tuple = tuple(int(e) for e in ells)
    for e in ells_tuple:
        if e not in (0, 2, 4):
            raise ValueError(f"Unsupported multipole ell={e}; supported are (0, 2, 4)")

    pos = jnp.asarray(positions)
    dtype = pos.dtype
    w_d = jnp.ones(pos.shape[0], dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)

    has_randoms = randoms_positions is not None
    if has_randoms:
        rpos = jnp.asarray(randoms_positions, dtype=dtype)
        w_r = jnp.ones(rpos.shape[0], dtype=dtype) if randoms_weights is None else jnp.asarray(randoms_weights, dtype=dtype)
    else:
        rpos = None
        w_r = None

    if boxsize is None:
        if not has_randoms:
            raise ValueError("boxsize is required when randoms_positions is None (periodic box mode)")
        L, center = _auto_cutsky_box(pos, rpos)
    else:
        L = _as_3tuple_float(boxsize)
        center = None if boxcenter is None else _as_3tuple_float(boxcenter)

    N = _as_3tuple_int(nmesh)
    cellsize = (L[0] / N[0], L[1] / N[1], L[2] / N[2])
    V = L[0] * L[1] * L[2]
    V_cell = cellsize[0] * cellsize[1] * cellsize[2]

    # Fourier-space wavevectors on rfftn grid
    kx = jnp.asarray(2.0 * math.pi * np.fft.fftfreq(N[0], d=cellsize[0]), dtype=dtype)
    ky = jnp.asarray(2.0 * math.pi * np.fft.fftfreq(N[1], d=cellsize[1]), dtype=dtype)
    kz = jnp.asarray(2.0 * math.pi * np.fft.rfftfreq(N[2], d=cellsize[2]), dtype=dtype)

    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    kmag = jnp.sqrt(k2)
    safe_k = jnp.where(kmag > 0, kmag, 1.0)
    khx = kx[:, None, None] / safe_k
    khy = ky[None, :, None] / safe_k
    khz = kz[None, None, :] / safe_k

    # Exact Hermitian conjugate weights for rfftn half-plane along axis 2
    hw_z = np.full(kz.shape[0], 2.0, dtype=np.float64)
    hw_z[0] = 1.0
    if N[2] % 2 == 0:
        hw_z[-1] = 1.0
    hw = jnp.broadcast_to(jnp.asarray(hw_z, dtype=dtype)[None, None, :], kmag.shape)
    # Exclude k = 0 mode
    hw = hw.at[0, 0, 0].set(0.0)

    # Interlacing phase factor exp(+i k . Delta / 2)
    if interlaced:
        phase_x = jnp.exp(0.5j * kx * cellsize[0])
        phase_y = jnp.exp(0.5j * ky * cellsize[1])
        phase_z = jnp.exp(0.5j * kz * cellsize[2])
        phase = phase_x[:, None, None] * phase_y[None, :, None] * phase_z[None, None, :]
    else:
        phase = None

    comp = window_compensation(kx, ky, kz, cellsize, resampler=resampler, interlaced=interlaced) if compensated else None

    # Determine whether local Yamamoto LOS or fixed LOS
    use_local_los = isinstance(los, str) and los.lower() in ("firstpoint", "local", "yamamoto")

    # Normalization & shot noise
    sum_wd = jnp.sum(w_d)
    sum_wd2 = jnp.sum(w_d * w_d)
    if has_randoms:
        sum_wr = jnp.sum(w_r)
        sum_wr2 = jnp.sum(w_r * w_r)
        alpha = sum_wd / sum_wr
        shot_sum = sum_wd2 + (alpha * alpha) * sum_wr2
        if norm is not None:
            I_norm = jnp.asarray(norm, dtype=dtype)
        elif randoms_nbar is not None:
            I_norm = alpha * jnp.sum((w_r * w_r) * jnp.asarray(randoms_nbar, dtype=dtype))
        else:
            # Unbiased mesh estimate of int nbar^2 w^2 d^3x from randoms
            mr = paint_mesh(rpos, L, N, weights=w_r, boxcenter=center, resampler="ngp")
            mr2 = paint_mesh(rpos, L, N, weights=w_r * w_r, boxcenter=center, resampler="ngp")
            I_norm = (alpha * alpha / V_cell) * jnp.sum(mr * mr - mr2)
        p_shot = jnp.asarray(shot_noise, dtype=dtype) if shot_noise is not None else shot_sum / I_norm
    else:
        alpha = jnp.asarray(0.0, dtype=dtype)
        I_norm = jnp.asarray(norm, dtype=dtype) if norm is not None else (sum_wd * sum_wd) / V
        p_shot = jnp.asarray(shot_noise, dtype=dtype) if shot_noise is not None else (V * sum_wd2) / (sum_wd * sum_wd)

    # Compute F_0(k)
    f0_k = _rfftn_interlaced(
        pos, w_d, L, N, center, resampler, interlaced, phase, comp, rpos, w_r, alpha
    )
    f0_conj = jnp.conj(f0_k)

    # Binning setup
    k_edges_arr = jnp.asarray(k_edges, dtype=dtype)
    n_k = k_edges_arr.shape[0] - 1
    kmag_flat = kmag.ravel()
    hw_flat = hw.ravel()
    bin_idx = jnp.searchsorted(k_edges_arr, kmag_flat, side="right") - 1
    valid = (bin_idx >= 0) & (bin_idx < n_k) & (hw_flat > 0)
    safe_bin = jnp.where(valid, bin_idx, n_k)  # overflow slot at n_k
    w_valid = jnp.where(valid, hw_flat, 0.0)

    n_modes = jnp.zeros(n_k + 1, dtype=dtype).at[safe_bin].add(w_valid)[:n_k]
    k_sum = jnp.zeros(n_k + 1, dtype=dtype).at[safe_bin].add(w_valid * kmag_flat)[:n_k]
    k_eff = jnp.where(n_modes > 0, k_sum / jnp.where(n_modes > 0, n_modes, 1.0), 0.5 * (k_edges_arr[:-1] + k_edges_arr[1:]))

    poles_raw_list = []
    poles_list = []

    if not use_local_los:
        # Fixed line-of-sight (periodic box or plane-parallel cut-sky)
        lx, ly, lz = _as_los_vector(los)
        mu_k = khx * lx + khy * ly + khz * lz
        p0_grid = (jnp.abs(f0_k) ** 2 / I_norm).ravel()
        mu_flat = mu_k.ravel()
        for ell in ells_tuple:
            leg = _legendre(ell, mu_flat)
            val = (2 * ell + 1) * p0_grid * leg
            p_sum = jnp.zeros(n_k + 1, dtype=dtype).at[safe_bin].add(w_valid * val)[:n_k]
            p_raw = jnp.where(n_modes > 0, p_sum / jnp.where(n_modes > 0, n_modes, 1.0), jnp.nan)
            poles_raw_list.append(p_raw)
            poles_list.append(p_raw - p_shot if ell == 0 else p_raw)
    else:
        # Local Yamamoto line-of-sight via Hand et al. (2017) real-Y_lm FFT factorization
        orig = jnp.asarray(los_origin, dtype=dtype)
        d_vec = pos - orig[None, :]
        d_rad = jnp.linalg.norm(d_vec, axis=1)
        d_safe = jnp.where(d_rad > 0, d_rad, 1.0)
        dx_hat, dy_hat, dz_hat = d_vec[:, 0] / d_safe, d_vec[:, 1] / d_safe, d_vec[:, 2] / d_safe

        if has_randoms:
            r_vec = rpos - orig[None, :]
            r_rad = jnp.linalg.norm(r_vec, axis=1)
            r_safe = jnp.where(r_rad > 0, r_rad, 1.0)
            rx_hat, ry_hat, rz_hat = r_vec[:, 0] / r_safe, r_vec[:, 1] / r_safe, r_vec[:, 2] / r_safe

        for ell in ells_tuple:
            if ell == 0:
                f_ell_k = f0_k
            else:
                k_basis = _real_ylm_basis(ell, khx, khy, khz)
                d_basis = _real_ylm_basis(ell, dx_hat, dy_hat, dz_hat)
                r_basis = _real_ylm_basis(ell, rx_hat, ry_hat, rz_hat) if has_randoms else [None] * len(d_basis)

                f_ell_k = jnp.zeros_like(f0_k)
                for kb, db, rb in zip(k_basis, d_basis, r_basis):
                    wd_m = w_d * db
                    wr_m = (w_r * rb) if has_randoms else None
                    fm_k = _rfftn_interlaced(
                        pos, wd_m, L, N, center, resampler, interlaced, phase, comp, rpos, wr_m, alpha
                    )
                    f_ell_k = f_ell_k + kb * fm_k

            pk_grid = ((2 * ell + 1) * jnp.real(f_ell_k * f0_conj) / I_norm).ravel()
            p_sum = jnp.zeros(n_k + 1, dtype=dtype).at[safe_bin].add(w_valid * pk_grid)[:n_k]
            p_raw = jnp.where(n_modes > 0, p_sum / jnp.where(n_modes > 0, n_modes, 1.0), jnp.nan)
            poles_raw_list.append(p_raw)
            poles_list.append(p_raw - p_shot if ell == 0 else p_raw)

    return PowerSpectrumMultipoles(
        k=k_eff,
        k_edges=k_edges_arr,
        ells=ells_tuple,
        poles=jnp.stack(poles_list, axis=0),
        poles_raw=jnp.stack(poles_raw_list, axis=0),
        n_modes=n_modes,
        shot_noise=p_shot,
        norm=I_norm,
    )


def window_multipoles(
    randoms_positions: np.ndarray,
    *,
    s_edges: np.ndarray | Sequence[float],
    norm: float,
    randoms_weights: np.ndarray | None = None,
    alpha: float = 1.0,
    nmesh: int = 512,
    boxsize: float | None = None,
    boxcenter: Sequence[float] | None = None,
    ells: Sequence[int] = (0, 2, 4),
    resampler: Resampler = "cic",
    los_origin: Sequence[float] = (0.0, 0.0, 0.0),
    pair_cells: float = 25.0,
    pair_budget: float = 2e8,
    seed: int = 0,
    slab: int = 32,
) -> WindowMultipoles:
    """Window multipoles `Q_l(s)` of a cut-sky survey from its randoms, by FFT on a mesh.

    `Q_l(s) = (2l + 1) < int d^3x W(x) W(x + s) L_l(s_hat . x_hat) >_shell / norm`, with
    `W = alpha * sum_r w_r delta_D(x - x_r)` and the line of sight `x_hat` at one end of the
    pair, matching the Yamamoto estimator in `power_spectrum_multipoles`. These are the
    multipoles `window.build_window_matrix` and `window.convolve_pk_multipoles` take
    (Wilson et al. 2017 convention). Each multipole needs `2l + 1` FFT pairs, using the
    same real spherical-harmonic factorisation as the estimator.

    Shells wholly beyond `pair_cells` mesh cells come from the mesh; the default box is
    twice the catalogue's extent, so the periodic mesh never wraps a pair onto a shorter
    separation. A shell closer in holds too few mesh points to average `L_l` over directions
    (at 3 to 20 cells, mesh shells miss an analytic slab window by up to 0.07), so those shells are counted
    directly from pairs of a random subsample, sized so about `pair_budget` pairs fall
    within `pair_cells` cells. Runs in NumPy (single precision on the mesh) because the
    window is a fixed input, not something to differentiate; peak memory is about
    `6 * 4 * nmesh^3` bytes plus `50 * pair_budget` bytes.
    """
    import scipy.fft

    ells_t = tuple(int(e) for e in ells)
    pos = np.asarray(randoms_positions, dtype=np.float64)
    w = np.ones(pos.shape[0]) if randoms_weights is None else np.asarray(randoms_weights, dtype=np.float64)
    w = alpha * w
    if boxsize is None:
        (L, _, _), center = _auto_cutsky_box(jnp.asarray(pos), None, pad_fraction=0.5)
    else:
        L = float(boxsize)
        center = tuple(float(c) for c in (boxcenter if boxcenter is not None else 0.5 * (pos.min(0) + pos.max(0))))
    N = int(nmesh)
    cell = L / N
    dV = cell**3

    rvec = pos - np.asarray(los_origin, dtype=np.float64)[None, :]
    rhat = rvec / np.linalg.norm(rvec, axis=1)[:, None]

    def paint(weights: np.ndarray) -> np.ndarray:
        m = paint_mesh(jnp.asarray(pos), L, N, weights=jnp.asarray(weights), boxcenter=center, resampler=resampler)
        return np.asarray(m, dtype=np.float32)

    w_k = np.conj(scipy.fft.rfftn(paint(w), workers=-1))

    edges = np.asarray(s_edges, dtype=np.float64)
    n_s = edges.size - 1
    off = (np.fft.fftfreq(N, d=1.0 / N) * cell).astype(np.float32)  # signed separations per axis
    sy, sz = np.meshgrid(off, off, indexing="ij")

    # Shell index of every mesh separation (int16), with the mean separation per shell.
    shell = np.empty((N, N, N), dtype=np.int16)
    counts = np.zeros(n_s + 1)
    s_sum = np.zeros(n_s + 1)
    for i0 in range(0, N, slab):
        smag = np.sqrt(off[i0 : i0 + slab][:, None, None] ** 2 + sy[None] ** 2 + sz[None] ** 2)
        idx = np.searchsorted(edges, smag, side="right") - 1
        idx = np.where((idx >= 0) & (idx < n_s), idx, n_s)
        shell[i0 : i0 + slab] = idx
        counts += np.bincount(idx.ravel(), minlength=n_s + 1)
        s_sum += np.bincount(idx.ravel(), weights=smag.ravel().astype(np.float64), minlength=n_s + 1)
    counts, s_sum = counts[:n_s], s_sum[:n_s]
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mean = s_sum / counts

    def shells(field: np.ndarray, ell: int, m: int) -> np.ndarray:
        """Shell sums of `field * R_lm(s_hat)`, slab by slab along x."""
        acc = np.zeros(n_s + 1)
        for i0 in range(0, N, slab):
            val = field[i0 : i0 + slab]
            if ell > 0:
                sx = off[i0 : i0 + slab][:, None, None]
                smag = np.sqrt(sx * sx + sy[None] ** 2 + sz[None] ** 2)
                safe = np.where(smag > 0, smag, 1.0)
                val = val * np.asarray(_real_ylm_basis(ell, sx / safe, sy[None] / safe, sz[None] / safe)[m])
            acc += np.bincount(
                shell[i0 : i0 + slab].ravel(), weights=val.ravel().astype(np.float64), minlength=n_s + 1
            )
        return acc[:n_s]

    use_mesh = edges[:-1] >= pair_cells * cell
    poles = np.full((len(ells_t), n_s), np.nan)
    for i, ell in enumerate(ells_t):
        total = np.zeros(n_s)
        rx, ry, rz = rhat[:, 0], rhat[:, 1], rhat[:, 2]
        for m, y_r in enumerate(_real_ylm_basis(ell, jnp.asarray(rx), jnp.asarray(ry), jnp.asarray(rz))):
            a_k = scipy.fft.rfftn(paint(w * np.asarray(y_r)), workers=-1)
            corr = scipy.fft.irfftn(w_k * a_k, s=(N, N, N), workers=-1)  # sum_x W Y(x_hat)(x) W(x + s)
            del a_k
            total += shells(corr, ell, m)
            del corr
        with np.errstate(invalid="ignore", divide="ignore"):
            poles[i, use_mesh] = ((2 * ell + 1) * total / counts / dV / norm)[use_mesh]
    del shell, w_k

    near = ~use_mesh
    if near.any():
        s_max = float(edges[1:][near].max())
        volume = np.count_nonzero(paint(np.ones(pos.shape[0])) > 0) * dV
        n_sub = int(min(pos.shape[0], np.sqrt(2.0 * pair_budget * volume / (4.0 / 3.0 * np.pi * s_max**3))))
        pick = np.random.default_rng(seed).choice(pos.shape[0], n_sub, replace=False)
        p_sub, w_sub, r_sub = pos[pick], w[pick], rhat[pick]
        scale = (w.sum() / w_sub.sum()) ** 2
        pairs = cKDTree(p_sub).query_pairs(s_max, output_type="ndarray")
        sums = np.zeros((len(ells_t), n_s + 1))
        for c0 in range(0, len(pairs), 20_000_000):
            i, j = pairs[c0 : c0 + 20_000_000].T
            d = p_sub[j] - p_sub[i]
            sep = np.linalg.norm(d, axis=1)
            idx = np.searchsorted(edges, sep, side="right") - 1
            idx = np.where((idx >= 0) & (idx < n_s), idx, n_s)
            ww = w_sub[i] * w_sub[j]
            mu_i = np.einsum("ij,ij->i", d, r_sub[i]) / sep  # line of sight at either end
            mu_j = np.einsum("ij,ij->i", d, r_sub[j]) / sep
            for k_ell, ell in enumerate(ells_t):
                val = ww * (_legendre(ell, mu_i) + _legendre(ell, mu_j))
                sums[k_ell] += np.bincount(idx, weights=np.asarray(val), minlength=n_s + 1)
        shell_vol = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        for k_ell, ell in enumerate(ells_t):
            q = (2 * ell + 1) * scale * sums[k_ell, :n_s] / shell_vol / norm
            poles[k_ell, near] = q[near]
        mid = np.sqrt(edges[:-1] * edges[1:])
        s_mean = np.where(near, mid, s_mean)

    return WindowMultipoles(
        s=s_mean, s_edges=edges, ells=ells_t, poles=poles, norm=float(norm), cellsize=cell
    )


# ---------------------------------------------------------------------------
# Configuration-space pair counting backends: (s, mu) and (r_p, pi)
# ---------------------------------------------------------------------------


def _resolve_backend(backend: Backend) -> str:
    if backend != "auto":
        return backend
    try:
        import Corrfunc  # noqa: F401
        return "corrfunc"
    except ImportError:
        return "scipy"


def _periodic_delta(d: np.ndarray, L: tuple[float, float, float]) -> np.ndarray:
    L_arr = np.asarray(L, dtype=d.dtype)
    return d - L_arr * np.round(d / L_arr)


def _pair_counts_smu_scipy(
    pos1: np.ndarray,
    pos2: np.ndarray | None,
    w1: np.ndarray,
    w2: np.ndarray | None,
    s_edges: np.ndarray,
    mu_edges: np.ndarray,
    boxsize: tuple[float, float, float] | None,
    los: str | Sequence[float],
    autocorr: bool,
) -> np.ndarray:
    """Exact 3D (s, mu) weighted pair counts using scipy.spatial.cKDTree."""
    s_max = float(s_edges[-1])
    s_min = float(s_edges[0])
    n_s = len(s_edges) - 1
    n_mu = len(mu_edges) - 1
    fold_mu = float(mu_edges[0]) >= 0.0
    use_midpoint_los = isinstance(los, str) and los.lower() in ("midpoint", "local", "firstpoint")
    los_vec = None if use_midpoint_los else np.asarray(_as_los_vector(los), dtype=np.float64)

    p1 = np.asarray(pos1, dtype=np.float64)
    if boxsize is not None:
        L_arr = np.asarray(boxsize, dtype=np.float64)
        p1 = np.mod(p1, L_arr)
        tree1 = cKDTree(p1, boxsize=L_arr)
    else:
        tree1 = cKDTree(p1)

    if autocorr:
        pairs = tree1.query_pairs(r=s_max, output_type="ndarray")
        if pairs.shape[0] == 0:
            return np.zeros((n_s, n_mu), dtype=np.float64)
        i_idx = pairs[:, 0]
        j_idx = pairs[:, 1]
        d = p1[j_idx] - p1[i_idx]
        if boxsize is not None:
            d = _periodic_delta(d, boxsize)
        dist = np.linalg.norm(d, axis=1)
        mask = (dist >= s_min) & (dist < s_max) & (dist > 0.0)
        i_idx, j_idx, d, dist = i_idx[mask], j_idx[mask], d[mask], dist[mask]
        if dist.size == 0:
            return np.zeros((n_s, n_mu), dtype=np.float64)

        if use_midpoint_los:
            mid = 0.5 * (p1[i_idx] + p1[j_idx])
            mid_norm = np.linalg.norm(mid, axis=1)
            mu = np.sum(d * mid, axis=1) / (dist * np.where(mid_norm > 0, mid_norm, 1.0))
        else:
            mu = (d @ los_vec) / dist

        wp = w1[i_idx] * w1[j_idx]
        if fold_mu:
            mu_val = np.abs(mu)
            # Each unordered pair (i, j) contributes twice to ordered pair counts
            counts, _, _ = np.histogram2d(dist, mu_val, bins=[s_edges, mu_edges], weights=2.0 * wp)
        else:
            # Ordered pairs (i, j) have +mu and (j, i) have -mu
            c_pos, _, _ = np.histogram2d(dist, mu, bins=[s_edges, mu_edges], weights=wp)
            c_neg, _, _ = np.histogram2d(dist, -mu, bins=[s_edges, mu_edges], weights=wp)
            counts = c_pos + c_neg
        return counts

    # Cross-correlation
    p2 = np.asarray(pos2, dtype=np.float64)
    if boxsize is not None:
        L_arr = np.asarray(boxsize, dtype=np.float64)
        p2 = np.mod(p2, L_arr)
        tree2 = cKDTree(p2, boxsize=L_arr)
    else:
        tree2 = cKDTree(p2)

    counts = np.zeros((n_s, n_mu), dtype=np.float64)
    # Process in chunks to keep peak memory bounded
    chunk = 4096
    n1 = p1.shape[0]
    for start in range(0, n1, chunk):
        stop = min(start + chunk, n1)
        nbrs = tree2.query_ball_point(p1[start:stop], r=s_max)
        lens = np.fromiter((len(x) for x in nbrs), dtype=np.int64, count=stop - start)
        total = int(lens.sum())
        if total == 0:
            continue
        i_idx = np.repeat(np.arange(start, stop, dtype=np.int64), lens)
        j_idx = np.concatenate([np.asarray(x, dtype=np.int64) for x in nbrs if len(x) > 0])
        d = p2[j_idx] - p1[i_idx]
        if boxsize is not None:
            d = _periodic_delta(d, boxsize)
        dist = np.linalg.norm(d, axis=1)
        mask = (dist >= s_min) & (dist < s_max) & (dist > 0.0)
        if not np.any(mask):
            continue
        i_idx, j_idx, d, dist = i_idx[mask], j_idx[mask], d[mask], dist[mask]
        if use_midpoint_los:
            mid = 0.5 * (p1[i_idx] + p2[j_idx])
            mid_norm = np.linalg.norm(mid, axis=1)
            mu = np.sum(d * mid, axis=1) / (dist * np.where(mid_norm > 0, mid_norm, 1.0))
        else:
            mu = (d @ los_vec) / dist
        if fold_mu:
            mu = np.abs(mu)
        wp = w1[i_idx] * w2[j_idx]
        c, _, _ = np.histogram2d(dist, mu, bins=[s_edges, mu_edges], weights=wp)
        counts += c
    return counts


def _pair_counts_rppi_scipy(
    pos1: np.ndarray,
    pos2: np.ndarray | None,
    w1: np.ndarray,
    w2: np.ndarray | None,
    rp_edges: np.ndarray,
    pi_edges: np.ndarray,
    boxsize: tuple[float, float, float] | None,
    los: str | Sequence[float],
    autocorr: bool,
) -> np.ndarray:
    """Exact 3D (r_p, |pi|) weighted pair counts using scipy.spatial.cKDTree."""
    rp_max = float(rp_edges[-1])
    pi_max = float(pi_edges[-1])
    s_max = math.hypot(rp_max, pi_max)
    n_rp = len(rp_edges) - 1
    n_pi = len(pi_edges) - 1
    use_midpoint_los = isinstance(los, str) and los.lower() in ("midpoint", "local", "firstpoint")
    los_vec = None if use_midpoint_los else np.asarray(_as_los_vector(los), dtype=np.float64)

    p1 = np.asarray(pos1, dtype=np.float64)
    if boxsize is not None:
        L_arr = np.asarray(boxsize, dtype=np.float64)
        p1 = np.mod(p1, L_arr)
        tree1 = cKDTree(p1, boxsize=L_arr)
    else:
        tree1 = cKDTree(p1)

    if autocorr:
        pairs = tree1.query_pairs(r=s_max, output_type="ndarray")
        if pairs.shape[0] == 0:
            return np.zeros((n_rp, n_pi), dtype=np.float64)
        i_idx, j_idx = pairs[:, 0], pairs[:, 1]
        d = p1[j_idx] - p1[i_idx]
        if boxsize is not None:
            d = _periodic_delta(d, boxsize)
        s2 = np.sum(d * d, axis=1)
        if use_midpoint_los:
            mid = 0.5 * (p1[i_idx] + p1[j_idx])
            mid_norm = np.linalg.norm(mid, axis=1)
            pi_val = np.abs(np.sum(d * mid, axis=1)) / np.where(mid_norm > 0, mid_norm, 1.0)
        else:
            pi_val = np.abs(d @ los_vec)
        rp_val = np.sqrt(np.maximum(s2 - pi_val * pi_val, 0.0))
        wp = 2.0 * w1[i_idx] * w1[j_idx]
        counts, _, _ = np.histogram2d(rp_val, pi_val, bins=[rp_edges, pi_edges], weights=wp)
        return counts

    p2 = np.asarray(pos2, dtype=np.float64)
    if boxsize is not None:
        L_arr = np.asarray(boxsize, dtype=np.float64)
        p2 = np.mod(p2, L_arr)
        tree2 = cKDTree(p2, boxsize=L_arr)
    else:
        tree2 = cKDTree(p2)

    counts = np.zeros((n_rp, n_pi), dtype=np.float64)
    chunk = 4096
    n1 = p1.shape[0]
    for start in range(0, n1, chunk):
        stop = min(start + chunk, n1)
        nbrs = tree2.query_ball_point(p1[start:stop], r=s_max)
        lens = np.fromiter((len(x) for x in nbrs), dtype=np.int64, count=stop - start)
        if int(lens.sum()) == 0:
            continue
        i_idx = np.repeat(np.arange(start, stop, dtype=np.int64), lens)
        j_idx = np.concatenate([np.asarray(x, dtype=np.int64) for x in nbrs if len(x) > 0])
        d = p2[j_idx] - p1[i_idx]
        if boxsize is not None:
            d = _periodic_delta(d, boxsize)
        s2 = np.sum(d * d, axis=1)
        if use_midpoint_los:
            mid = 0.5 * (p1[i_idx] + p2[j_idx])
            mid_norm = np.linalg.norm(mid, axis=1)
            pi_val = np.abs(np.sum(d * mid, axis=1)) / np.where(mid_norm > 0, mid_norm, 1.0)
        else:
            pi_val = np.abs(d @ los_vec)
        rp_val = np.sqrt(np.maximum(s2 - pi_val * pi_val, 0.0))
        wp = w1[i_idx] * w2[j_idx]
        c, _, _ = np.histogram2d(rp_val, pi_val, bins=[rp_edges, pi_edges], weights=wp)
        counts += c
    return counts


def _pair_counts_smu_jax(
    pos1: ArrayLike,
    pos2: ArrayLike | None,
    w1: ArrayLike,
    w2: ArrayLike | None,
    s_edges: ArrayLike,
    mu_edges: ArrayLike,
    boxsize: tuple[float, float, float] | None,
    los: str | Sequence[float],
    autocorr: bool,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Chunked pure-JAX 3D (s, mu) weighted pair counter (CPU/GPU)."""
    p1 = jnp.asarray(pos1)
    p2 = p1 if autocorr else jnp.asarray(pos2)
    ww1 = jnp.asarray(w1)
    ww2 = ww1 if autocorr else jnp.asarray(w2)
    se = jnp.asarray(s_edges)
    me = jnp.asarray(mu_edges)
    n_s = se.shape[0] - 1
    n_mu = me.shape[0] - 1
    fold_mu = bool(float(mu_edges[0]) >= 0.0)
    use_midpoint = isinstance(los, str) and los.lower() in ("midpoint", "local", "firstpoint")
    los_vec = None if use_midpoint else jnp.asarray(_as_los_vector(los), dtype=p1.dtype)
    L_arr = None if boxsize is None else jnp.asarray(boxsize, dtype=p1.dtype)

    @jax.jit
    def _chunk_counts(c_pos, c_w, c_idx):
        d = p2[None, :, :] - c_pos[:, None, :]
        if L_arr is not None:
            d = d - L_arr * jnp.round(d / L_arr)
        dist = jnp.linalg.norm(d, axis=-1)
        safe_dist = jnp.where(dist > 0, dist, 1.0)
        if use_midpoint:
            mid = 0.5 * (p2[None, :, :] + c_pos[:, None, :])
            mid_n = jnp.linalg.norm(mid, axis=-1)
            mu = jnp.sum(d * mid, axis=-1) / (safe_dist * jnp.where(mid_n > 0, mid_n, 1.0))
        else:
            mu = jnp.sum(d * los_vec[None, None, :], axis=-1) / safe_dist
        if fold_mu:
            mu = jnp.abs(mu)

        s_bin = jnp.searchsorted(se, dist, side="right") - 1
        mu_bin = jnp.searchsorted(me, mu, side="right") - 1
        valid = (s_bin >= 0) & (s_bin < n_s) & (mu_bin >= 0) & (mu_bin < n_mu) & (dist > 0)
        if autocorr:
            j_idx = jnp.arange(p2.shape[0])[None, :]
            valid = valid & (c_idx[:, None] != j_idx)
        flat_bin = jnp.where(valid, s_bin * n_mu + mu_bin, n_s * n_mu)
        wp = jnp.where(valid, c_w[:, None] * ww2[None, :], 0.0)
        hist = jnp.zeros(n_s * n_mu + 1, dtype=jnp.float64).at[flat_bin.ravel()].add(wp.ravel())
        return hist[:-1].reshape(n_s, n_mu)

    total = np.zeros((n_s, n_mu), dtype=np.float64)
    n1 = p1.shape[0]
    for start in range(0, n1, chunk_size):
        stop = min(start + chunk_size, n1)
        c_idx = jnp.arange(start, stop)
        total += np.asarray(_chunk_counts(p1[start:stop], ww1[start:stop], c_idx))
    return total


def _pair_counts_smu_corrfunc(
    pos1: np.ndarray,
    pos2: np.ndarray | None,
    w1: np.ndarray,
    w2: np.ndarray | None,
    s_edges: np.ndarray,
    mu_edges: np.ndarray,
    boxsize: tuple[float, float, float] | None,
    los: str | Sequence[float],
    autocorr: bool,
    nthreads: int = 4,
) -> np.ndarray:
    """Wrapper around Corrfunc.theory.DDsmu for periodic/Cartesian z-LOS boxes."""
    from Corrfunc.theory.DDsmu import DDsmu

    # Corrfunc.theory.DDsmu requires uniform mu bins in [0, mu_max] and z-axis LOS
    if boxsize is None or abs(boxsize[0] - boxsize[1]) > 1e-6 or abs(boxsize[0] - boxsize[2]) > 1e-6:
        return _pair_counts_smu_scipy(pos1, pos2, w1, w2, s_edges, mu_edges, boxsize, los, autocorr)
    if isinstance(los, str) and los.lower() != "z":
        return _pair_counts_smu_scipy(pos1, pos2, w1, w2, s_edges, mu_edges, boxsize, los, autocorr)
    if float(mu_edges[0]) < 0.0 or not np.allclose(np.diff(mu_edges), mu_edges[1] - mu_edges[0], rtol=1e-6):
        return _pair_counts_smu_scipy(pos1, pos2, w1, w2, s_edges, mu_edges, boxsize, los, autocorr)

    L = float(boxsize[0])
    p1 = np.mod(np.asarray(pos1, dtype=np.float64), L)
    w1_arr = np.asarray(w1, dtype=np.float64)
    n_s = len(s_edges) - 1
    n_mu = len(mu_edges) - 1
    mu_max = float(mu_edges[-1])

    kwargs = dict(
        autocorr=1 if autocorr else 0,
        nthreads=nthreads,
        binfile=np.asarray(s_edges, dtype=np.float64),
        mu_max=mu_max,
        nmu_bins=n_mu,
        X1=p1[:, 0],
        Y1=p1[:, 1],
        Z1=p1[:, 2],
        weights1=w1_arr,
        weight_type="pair_product",
        periodic=True,
        boxsize=L,
    )
    if not autocorr:
        p2 = np.mod(np.asarray(pos2, dtype=np.float64), L)
        kwargs.update(X2=p2[:, 0], Y2=p2[:, 1], Z2=p2[:, 2], weights2=np.asarray(w2, dtype=np.float64))

    res = DDsmu(**kwargs)
    counts = (res["npairs"] * res["weightavg"]).reshape(n_s, n_mu)
    return counts


def _pair_counts_rppi_corrfunc(
    pos1: np.ndarray,
    pos2: np.ndarray | None,
    w1: np.ndarray,
    w2: np.ndarray | None,
    rp_edges: np.ndarray,
    pi_edges: np.ndarray,
    boxsize: tuple[float, float, float] | None,
    los: str | Sequence[float],
    autocorr: bool,
    nthreads: int = 4,
) -> np.ndarray:
    """Wrapper around Corrfunc.theory.DDrppi for periodic cubic z-LOS boxes."""
    from Corrfunc.theory.DDrppi import DDrppi

    # Corrfunc DDrppi uses unit-width integer pi bins [0, 1, ..., pimax]
    dpi = np.diff(pi_edges)
    if (
        boxsize is None
        or abs(boxsize[0] - boxsize[1]) > 1e-6
        or abs(boxsize[0] - boxsize[2]) > 1e-6
        or (isinstance(los, str) and los.lower() != "z")
        or not np.allclose(dpi, 1.0, atol=1e-6)
        or abs(float(pi_edges[0])) > 1e-6
    ):
        return _pair_counts_rppi_scipy(pos1, pos2, w1, w2, rp_edges, pi_edges, boxsize, los, autocorr)

    L = float(boxsize[0])
    p1 = np.mod(np.asarray(pos1, dtype=np.float64), L)
    w1_arr = np.asarray(w1, dtype=np.float64)
    n_rp = len(rp_edges) - 1
    pimax = int(round(float(pi_edges[-1])))

    kwargs = dict(
        autocorr=1 if autocorr else 0,
        nthreads=nthreads,
        pimax=pimax,
        binfile=np.asarray(rp_edges, dtype=np.float64),
        X1=p1[:, 0],
        Y1=p1[:, 1],
        Z1=p1[:, 2],
        weights1=w1_arr,
        weight_type="pair_product",
        periodic=True,
        boxsize=L,
    )
    if not autocorr:
        p2 = np.mod(np.asarray(pos2, dtype=np.float64), L)
        kwargs.update(X2=p2[:, 0], Y2=p2[:, 1], Z2=p2[:, 2], weights2=np.asarray(w2, dtype=np.float64))

    res = DDrppi(**kwargs)
    counts = (res["npairs"] * res["weightavg"]).reshape(n_rp, pimax)
    return counts


def pair_counts_smu(
    pos1: ArrayLike,
    s_edges: ArrayLike | Sequence[float],
    mu_edges: ArrayLike | Sequence[float],
    *,
    pos2: ArrayLike | None = None,
    w1: ArrayLike | None = None,
    w2: ArrayLike | None = None,
    boxsize: float | Sequence[float] | None = None,
    los: str | Sequence[float] = "z",
    backend: Backend = "auto",
    nthreads: int = 4,
) -> tuple[np.ndarray, float]:
    """Count weighted 3D pairs in `(s, mu)` bins. Returns `(raw_counts, total_norm)`."""
    p1 = np.asarray(pos1, dtype=np.float64)
    autocorr = pos2 is None
    w1_arr = np.ones(p1.shape[0], dtype=np.float64) if w1 is None else np.asarray(w1, dtype=np.float64)
    if autocorr:
        p2 = None
        w2_arr = None
        total_norm = float(np.sum(w1_arr) ** 2 - np.sum(w1_arr ** 2))
    else:
        p2 = np.asarray(pos2, dtype=np.float64)
        w2_arr = np.ones(p2.shape[0], dtype=np.float64) if w2 is None else np.asarray(w2, dtype=np.float64)
        total_norm = float(np.sum(w1_arr) * np.sum(w2_arr))

    se = np.asarray(s_edges, dtype=np.float64)
    me = np.asarray(mu_edges, dtype=np.float64)
    L = None if boxsize is None else _as_3tuple_float(boxsize)
    be = _resolve_backend(backend)

    if be == "corrfunc":
        counts = _pair_counts_smu_corrfunc(p1, p2, w1_arr, w2_arr, se, me, L, los, autocorr, nthreads=nthreads)
    elif be == "jax":
        counts = _pair_counts_smu_jax(p1, p2, w1_arr, w2_arr, se, me, L, los, autocorr)
    elif be == "scipy":
        counts = _pair_counts_smu_scipy(p1, p2, w1_arr, w2_arr, se, me, L, los, autocorr)
    else:
        raise ValueError(f"Unknown backend {backend!r}; choose 'auto', 'scipy', 'corrfunc', or 'jax'")

    return counts, total_norm


def pair_counts_rppi(
    pos1: ArrayLike,
    rp_edges: ArrayLike | Sequence[float],
    pi_edges: ArrayLike | Sequence[float],
    *,
    pos2: ArrayLike | None = None,
    w1: ArrayLike | None = None,
    w2: ArrayLike | None = None,
    boxsize: float | Sequence[float] | None = None,
    los: str | Sequence[float] = "z",
    backend: Backend = "auto",
    nthreads: int = 4,
) -> tuple[np.ndarray, float]:
    """Count weighted 3D pairs in `(r_p, |pi|)` bins. Returns `(raw_counts, total_norm)`."""
    p1 = np.asarray(pos1, dtype=np.float64)
    autocorr = pos2 is None
    w1_arr = np.ones(p1.shape[0], dtype=np.float64) if w1 is None else np.asarray(w1, dtype=np.float64)
    if autocorr:
        p2 = None
        w2_arr = None
        total_norm = float(np.sum(w1_arr) ** 2 - np.sum(w1_arr ** 2))
    else:
        p2 = np.asarray(pos2, dtype=np.float64)
        w2_arr = np.ones(p2.shape[0], dtype=np.float64) if w2 is None else np.asarray(w2, dtype=np.float64)
        total_norm = float(np.sum(w1_arr) * np.sum(w2_arr))

    rpe = np.asarray(rp_edges, dtype=np.float64)
    pie = np.asarray(pi_edges, dtype=np.float64)
    L = None if boxsize is None else _as_3tuple_float(boxsize)
    be = _resolve_backend(backend)

    if be == "corrfunc":
        counts = _pair_counts_rppi_corrfunc(p1, p2, w1_arr, w2_arr, rpe, pie, L, los, autocorr, nthreads=nthreads)
    elif be == "scipy":
        counts = _pair_counts_rppi_scipy(p1, p2, w1_arr, w2_arr, rpe, pie, L, los, autocorr)
    elif be == "jax":
        # Reuse scipy for rppi or fall back cleanly; implement JAX rppi chunked if requested
        counts = _pair_counts_rppi_jax(p1, p2, w1_arr, w2_arr, rpe, pie, L, los, autocorr)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return counts, total_norm


def _pair_counts_rppi_jax(
    pos1: np.ndarray,
    pos2: np.ndarray | None,
    w1: np.ndarray,
    w2: np.ndarray | None,
    rp_edges: np.ndarray,
    pi_edges: np.ndarray,
    boxsize: tuple[float, float, float] | None,
    los: str | Sequence[float],
    autocorr: bool,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Chunked pure-JAX 3D (r_p, |pi|) weighted pair counter (CPU/GPU)."""
    p1 = jnp.asarray(pos1)
    p2 = p1 if autocorr else jnp.asarray(pos2)
    ww1 = jnp.asarray(w1)
    ww2 = ww1 if autocorr else jnp.asarray(w2)
    rpe = jnp.asarray(rp_edges)
    pie = jnp.asarray(pi_edges)
    n_rp = rpe.shape[0] - 1
    n_pi = pie.shape[0] - 1
    use_midpoint = isinstance(los, str) and los.lower() in ("midpoint", "local", "firstpoint")
    los_vec = None if use_midpoint else jnp.asarray(_as_los_vector(los), dtype=p1.dtype)
    L_arr = None if boxsize is None else jnp.asarray(boxsize, dtype=p1.dtype)

    @jax.jit
    def _chunk_counts(c_pos, c_w, c_idx):
        d = p2[None, :, :] - c_pos[:, None, :]
        if L_arr is not None:
            d = d - L_arr * jnp.round(d / L_arr)
        s2 = jnp.sum(d * d, axis=-1)
        if use_midpoint:
            mid = 0.5 * (p2[None, :, :] + c_pos[:, None, :])
            mid_n = jnp.linalg.norm(mid, axis=-1)
            pi_val = jnp.abs(jnp.sum(d * mid, axis=-1)) / jnp.where(mid_n > 0, mid_n, 1.0)
        else:
            pi_val = jnp.abs(jnp.sum(d * los_vec[None, None, :], axis=-1))
        rp_val = jnp.sqrt(jnp.maximum(s2 - pi_val * pi_val, 0.0))

        rp_bin = jnp.searchsorted(rpe, rp_val, side="right") - 1
        pi_bin = jnp.searchsorted(pie, pi_val, side="right") - 1
        valid = (rp_bin >= 0) & (rp_bin < n_rp) & (pi_bin >= 0) & (pi_bin < n_pi) & (s2 > 0)
        if autocorr:
            j_idx = jnp.arange(p2.shape[0])[None, :]
            valid = valid & (c_idx[:, None] != j_idx)
        flat_bin = jnp.where(valid, rp_bin * n_pi + pi_bin, n_rp * n_pi)
        wp = jnp.where(valid, c_w[:, None] * ww2[None, :], 0.0)
        hist = jnp.zeros(n_rp * n_pi + 1, dtype=jnp.float64).at[flat_bin.ravel()].add(wp.ravel())
        return hist[:-1].reshape(n_rp, n_pi)

    total = np.zeros((n_rp, n_pi), dtype=np.float64)
    n1 = p1.shape[0]
    for start in range(0, n1, chunk_size):
        stop = min(start + chunk_size, n1)
        total += np.asarray(_chunk_counts(p1[start:stop], ww1[start:stop], jnp.arange(start, stop)))
    return total


def _integrated_legendre_weights(ell: int, mu_edges: np.ndarray) -> np.ndarray:
    """Exact bin-integrated Legendre weights `int_{mu_j}^{mu_{j+1}} L_l(mu) d mu`."""
    a = mu_edges[:-1]
    b = mu_edges[1:]
    if ell == 0:
        return b - a
    if ell == 2:
        return 0.5 * ((b ** 3 - b) - (a ** 3 - a))
    if ell == 4:
        return 0.125 * ((7.0 * b ** 5 - 10.0 * b ** 3 + 3.0 * b) - (7.0 * a ** 5 - 10.0 * a ** 3 + 3.0 * a))
    raise ValueError(f"Unsupported multipole ell={ell}; supported are (0, 2, 4)")


def correlation_multipoles(
    positions: ArrayLike,
    *,
    s_edges: ArrayLike | Sequence[float],
    n_mu: int = 120,
    mu_edges: ArrayLike | Sequence[float] | None = None,
    weights: ArrayLike | None = None,
    randoms_positions: ArrayLike | None = None,
    randoms_weights: ArrayLike | None = None,
    boxsize: float | Sequence[float] | None = None,
    ells: Sequence[int] = (0, 2, 4),
    los: str | Sequence[float] = "z",
    backend: Backend = "auto",
    nthreads: int = 4,
) -> CorrelationMultipoles:
    """Estimate 3D correlation function `xi(s, mu)` and multipoles `xi_l(s)` via Landy-Szalay.

    In periodic-box mode (`randoms_positions is None` and `boxsize` provided), uses the
    exact analytic random pair count `RR(s, mu) = (4 pi / 3) (s_{i+1}^3 - s_i^3) d|mu| / V`
    (for folded `|mu| in [0, 1]`). In cut-sky mode (`randoms_positions` provided), uses
    the full Landy-Szalay estimator `(DD - 2 DR + RR) / RR`.
    """
    ells_tuple = tuple(int(e) for e in ells)
    se = np.asarray(s_edges, dtype=np.float64)
    me = np.linspace(0.0, 1.0, n_mu + 1) if mu_edges is None else np.asarray(mu_edges, dtype=np.float64)
    fold_mu = float(me[0]) >= 0.0

    dd_raw, norm_dd = pair_counts_smu(
        positions, se, me, w1=weights, boxsize=boxsize, los=los, backend=backend, nthreads=nthreads
    )
    dd = dd_raw / norm_dd

    if randoms_positions is None:
        if boxsize is None:
            raise ValueError("Provide either randoms_positions (cut-sky) or boxsize (periodic box)")
        L = _as_3tuple_float(boxsize)
        V = L[0] * L[1] * L[2]
        ds3 = se[1:] ** 3 - se[:-1] ** 3
        dmu = me[1:] - me[:-1]
        pref = (4.0 * math.pi / 3.0) if fold_mu else (2.0 * math.pi / 3.0)
        rr = (pref / V) * ds3[:, None] * dmu[None, :]
        dr = None
        xi_smu = dd / rr - 1.0
    else:
        dr_raw, norm_dr = pair_counts_smu(
            positions,
            se,
            me,
            pos2=randoms_positions,
            w1=weights,
            w2=randoms_weights,
            boxsize=boxsize,
            los=los,
            backend=backend,
            nthreads=nthreads,
        )
        rr_raw, norm_rr = pair_counts_smu(
            randoms_positions,
            se,
            me,
            w1=randoms_weights,
            boxsize=boxsize,
            los=los,
            backend=backend,
            nthreads=nthreads,
        )
        dr = dr_raw / norm_dr
        rr = rr_raw / norm_rr
        with np.errstate(divide="ignore", invalid="ignore"):
            xi_smu = np.where(rr > 0, (dd - 2.0 * dr + rr) / rr, np.nan)

    # Exact bin-integrated Legendre projection
    mu_norm = 1.0 if fold_mu else 0.5
    poles = np.empty((len(ells_tuple), len(se) - 1), dtype=np.float64)
    for idx, ell in enumerate(ells_tuple):
        w_leg = _integrated_legendre_weights(ell, me)
        poles[idx] = (2 * ell + 1) * mu_norm * np.sum(xi_smu * w_leg[None, :], axis=1)

    return CorrelationMultipoles(
        s=0.5 * (se[:-1] + se[1:]),
        s_edges=se,
        mu_edges=me,
        ells=ells_tuple,
        xi_smu=xi_smu,
        poles=poles,
        dd=dd,
        dr=dr,
        rr=rr,
    )


def projected_correlation(
    positions: ArrayLike,
    *,
    rp_edges: ArrayLike | Sequence[float],
    pi_max: float = 40.0,
    n_pi: int | None = None,
    pi_edges: ArrayLike | Sequence[float] | None = None,
    weights: ArrayLike | None = None,
    randoms_positions: ArrayLike | None = None,
    randoms_weights: ArrayLike | None = None,
    boxsize: float | Sequence[float] | None = None,
    los: str | Sequence[float] = "z",
    backend: Backend = "auto",
    nthreads: int = 4,
) -> ProjectedCorrelation:
    """Estimate projected 2-point correlation `w_p(r_p) = 2 int_0^{pi_max} xi(r_p, pi) d pi`."""
    rpe = np.asarray(rp_edges, dtype=np.float64)
    if pi_edges is not None:
        pie = np.asarray(pi_edges, dtype=np.float64)
    else:
        n_bins = int(round(pi_max)) if n_pi is None else int(n_pi)
        pie = np.linspace(0.0, float(pi_max), n_bins + 1)

    dd_raw, norm_dd = pair_counts_rppi(
        positions, rpe, pie, w1=weights, boxsize=boxsize, los=los, backend=backend, nthreads=nthreads
    )
    dd = dd_raw / norm_dd

    if randoms_positions is None:
        if boxsize is None:
            raise ValueError("Provide either randoms_positions (cut-sky) or boxsize (periodic box)")
        L = _as_3tuple_float(boxsize)
        V = L[0] * L[1] * L[2]
        drp2 = rpe[1:] ** 2 - rpe[:-1] ** 2
        dpi = pie[1:] - pie[:-1]
        # Cylinder volume for +/- pi is 2 * pi * (rp_{i+1}^2 - rp_i^2) * dpi
        rr = (2.0 * math.pi / V) * drp2[:, None] * dpi[None, :]
        dr = None
        xi_rppi = dd / rr - 1.0
    else:
        dr_raw, norm_dr = pair_counts_rppi(
            positions,
            rpe,
            pie,
            pos2=randoms_positions,
            w1=weights,
            w2=randoms_weights,
            boxsize=boxsize,
            los=los,
            backend=backend,
            nthreads=nthreads,
        )
        rr_raw, norm_rr = pair_counts_rppi(
            randoms_positions,
            rpe,
            pie,
            w1=randoms_weights,
            boxsize=boxsize,
            los=los,
            backend=backend,
            nthreads=nthreads,
        )
        dr = dr_raw / norm_dr
        rr = rr_raw / norm_rr
        with np.errstate(divide="ignore", invalid="ignore"):
            xi_rppi = np.where(rr > 0, (dd - 2.0 * dr + rr) / rr, np.nan)

    dpi = pie[1:] - pie[:-1]
    wp = 2.0 * np.sum(xi_rppi * dpi[None, :], axis=1)
    rp_center = np.sqrt(rpe[:-1] * rpe[1:]) if rpe[0] > 0 else 0.5 * (rpe[:-1] + rpe[1:])

    return ProjectedCorrelation(
        rp=rp_center,
        rp_edges=rpe,
        pi_edges=pie,
        wp=wp,
        xi_rppi=xi_rppi,
        dd=dd,
        dr=dr,
        rr=rr,
    )
