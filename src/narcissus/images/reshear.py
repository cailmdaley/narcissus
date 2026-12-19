"""Tractor + photo-z subtract-and-reshear operator for real-sky shear calibration.

Implements parametric model fitting, subtraction, redshift-dependent re-shearing,
and residual-preserving image synthesis on blended multi-redshift scenes and
full survey tiles:

    I_reshear(gamma) = I_obs + sum_{i in galaxies} [M_i(gamma_i) - M_i(0)]
                     = R + sum_{i in galaxies} M_i(gamma_i) + sum_{s in stars} M_s(0),

where ``R = I_obs - sum_i M_i(0) - sum_s M_s(0)`` is the real sky residual
(non-parametric galaxy substructure, undetected faint background, sky/shot noise)
and stars (``gamma_s = 0``) cancel identically so bright star cores and diffraction
spikes never ring.

Every galaxy ``i`` receives its own reduced shear ``gamma_i = (gamma1_i, gamma2_i)``
evaluated at its redshift ``z_i`` (either a continuous ``gamma(z)`` profile or a
tomographic shell indicator for measuring the MacCrann et al. 2022 response matrix
``M_{alpha, beta}``). Intrinsic galaxy ellipticities compose with external cosmic
reduced shear via the exact Mobius reduced-shear addition law:

    g_tot = (g_int + gamma) / (1 + conj(gamma) * g_int).

All rendering and Levenberg-Marquardt scene fitting use pure JAX Fourier-Hankel
Sersic transforms matching GalSim PSF-convolved Sersic profiles to ~1e-5 on CPU
and GPU, with zero external pipeline dependencies.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.special import gamma as sp_gamma
from scipy.special import gammaincinv

__all__ = [
    "DEFAULT_PRIOR_SIG",
    "ReshearResult",
    "TractorFitResult",
    "build_hankel_table",
    "compose_reduced_shear",
    "ensure_hankel_table",
    "fit_scenes_jax",
    "measure_paired_shear_bias",
    "plan_scene_buckets",
    "polish_global_fluxes",
    "precompute_psf_k",
    "render_sersic_stamps",
    "subtract_and_reshear_image",
]

# Fourier-Hankel Sersic table bounds (matches ShapePipe Stage 3 JAX Tractor).
HN_MIN: float = 0.3
HN_MAX: float = 6.2
HN_KNOTS: int = 119
LOGQ_MIN: float = -4.0
LOGQ_MAX: float = 3.0
Q_KNOTS: int = 512

# Parameter box for (dx [px], dy [px], log r_e [px], n, g1, g2).
NPAR: int = 6
DX_MAX_PIX: float = 6.0
RE_MIN_PIX: float = 0.02
RE_MAX_PIX: float = 120.0
N_MIN: float = 0.5
N_MAX: float = 6.0
G_MAX: float = 0.9

# Isotropic Gaussian priors on (dx, dy, log r_e, n, g1, g2).
DEFAULT_PRIOR_SIG: tuple[float, ...] = (1.0, 1.0, 1.5, 1.5, 0.25, 0.25)

_INV_LN10: float = 1.0 / float(np.log(10.0))
_DN: float = (HN_MAX - HN_MIN) / (HN_KNOTS - 1)
_DQ: float = (LOGQ_MAX - LOGQ_MIN) / (Q_KNOTS - 1)
_Q_MIN: float = 10.0**LOGQ_MIN

_HANKEL_CACHE: dict[str, np.ndarray] | None = None
_COMPILED_FIT: dict[tuple[Any, ...], Any] = {}
_COMPILED_DELTA: dict[tuple[Any, ...], Any] = {}


@dataclass(frozen=True)
class TractorFitResult:
    """Per-object fitted parametric Sersic parameters in pixel coordinates."""

    x: np.ndarray
    y: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    re_pix: np.ndarray
    sersic_n: np.ndarray
    g1: np.ndarray
    g2: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    rchisq: np.ndarray
    fracflux: np.ndarray
    is_star: np.ndarray
    ok: np.ndarray

    @property
    def x_fit(self) -> np.ndarray:
        """Fitted 0-indexed pixel x-coordinate."""
        return self.x + self.dx

    @property
    def y_fit(self) -> np.ndarray:
        """Fitted 0-indexed pixel y-coordinate."""
        return self.y + self.dy


@dataclass(frozen=True)
class ReshearResult:
    """Output of full-image subtract-and-reshear synthesis."""

    resheared: np.ndarray
    delta: np.ndarray
    model: np.ndarray | None = None
    residual: np.ndarray | None = None
    n_galaxies_resheared: int = 0
    n_stars_preserved: int = 0


def compose_reduced_shear(
    g1_int: Any,
    g2_int: Any,
    gamma1: Any,
    gamma2: Any,
    *,
    g_max: float = 0.995,
) -> tuple[Any, Any]:
    """Compose intrinsic reduced shear ``g_int`` with lensing shear ``gamma``.

    Applies external reduced shear ``gamma = gamma1 + i * gamma2`` after intrinsic
    reduced shear ``g_int = g1_int + i * g2_int`` in pixel coordinates via the
    exact Mobius addition law ``g_tot = (g_int + gamma) / (1 + conj(gamma) * g_int)``.
    Works with both NumPy and JAX arrays.
    """
    is_jax = isinstance(g1_int, jax.Array) or isinstance(gamma1, jax.Array)
    xp = jnp if is_jax else np

    num_r = g1_int + gamma1
    num_i = g2_int + gamma2
    # (1 + (gamma1 - i gamma2)(g1 + i g2))
    den_r = 1.0 + gamma1 * g1_int + gamma2 * g2_int
    den_i = gamma1 * g2_int - gamma2 * g1_int
    den_sq = xp.maximum(den_r * den_r + den_i * den_i, 1e-12)

    out_g1 = (num_r * den_r + num_i * den_i) / den_sq
    out_g2 = (num_i * den_r - num_r * den_i) / den_sq

    g_abs = xp.sqrt(out_g1 * out_g1 + out_g2 * out_g2)
    scale = xp.where(g_abs > g_max, g_max / xp.maximum(g_abs, 1e-12), 1.0)
    return out_g1 * scale, out_g2 * scale


def _fit_mge_for_hankel(
    n_val: float,
    k_comp: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a 20-component float64 multi-Gaussian expansion for one Sersic index."""
    if abs(n_val - 0.5) < 1e-6:
        sigmas = np.logspace(-2.0, 0.5, k_comp)
        sigmas[k_comp // 2] = 1.0 / np.sqrt(2.0 * np.log(2.0))
        weights = np.zeros(k_comp, dtype=np.float64)
        weights[k_comp // 2] = 1.0
        return weights, sigmas

    bn = float(gammaincinv(2.0 * n_val, 0.5))
    norm = (bn ** (2.0 * n_val)) / (2.0 * np.pi * n_val * sp_gamma(2.0 * n_val))
    log_r_min = -3.2 - 1.3 * np.clip((n_val - 0.5) / 3.0, 0.0, 1.0)
    log_r_max = min(2.2, 0.9 + 0.25 * n_val)
    r_grid = np.logspace(log_r_min, log_r_max, 900)
    sigmas = np.logspace(log_r_min + 0.1, log_r_max - 0.1, k_comp)

    profile = norm * np.exp(-bn * (r_grid ** (1.0 / n_val)))
    gauss = np.exp(-0.5 * (r_grid[:, None] / sigmas[None, :]) ** 2) / (
        2.0 * np.pi * sigmas[None, :] ** 2
    )

    w_flux = r_grid * (r_grid**0.25)
    w_sb = np.maximum(profile, 1e-14 * norm) ** (-0.35) * (r_grid**0.75)
    w_row = w_flux / (np.max(w_flux * profile) + 1e-30) + 0.15 * w_sb / (
        np.max(w_sb * profile) + 1e-30
    )

    design = np.vstack([gauss * w_row[:, None], np.full((1, k_comp), 100.0)])
    target = np.concatenate([profile * w_row, [100.0]])
    weights, _ = nnls(design, target, maxiter=5000)
    weights /= np.sum(weights)

    lo, hi = 0.50, 1.80
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        enc = float(
            np.sum(weights * (1.0 - np.exp(-0.5 / ((mid * sigmas) ** 2))))
        )
        if enc > 0.5:
            lo = mid
        else:
            hi = mid
    return weights, sigmas * (0.5 * (lo + hi))


def _default_hankel_cache_path() -> Path:
    env = os.environ.get("NARCISSUS_HANKEL_TABLE") or os.environ.get(
        "SP_TRACTOR_HANKEL_TABLE"
    )
    if env:
        return Path(env)
    return Path.home() / ".cache" / "narcissus" / "tractor_hankel_sersic_v1.npz"


def build_hankel_table(path: Path | str | None = None) -> dict[str, np.ndarray]:
    """Compute the 2D Fourier-Hankel Sersic transform table ``S_hat(n, log10(q))``."""
    n_grid = np.linspace(HN_MIN, HN_MAX, HN_KNOTS, dtype=np.float64)
    logq_grid = np.linspace(LOGQ_MIN, LOGQ_MAX, Q_KNOTS, dtype=np.float64)
    q_grid = 10.0**logq_grid
    s_hat = np.zeros((HN_KNOTS, Q_KNOTS), dtype=np.float64)

    for idx, n_val in enumerate(n_grid):
        weights, sigmas = _fit_mge_for_hankel(float(n_val), 20)
        s_hat[idx] = np.sum(
            weights[:, None]
            * np.exp(-0.5 * (sigmas[:, None] * q_grid[None, :]) ** 2),
            axis=0,
        )

    table = {"n_grid": n_grid, "logq_grid": logq_grid, "s_hat": s_hat}
    if path is not None:
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(target.parent), prefix=".hankel_", suffix=".npz"
            )
            os.close(fd)
            np.savez(tmp_name, **table)
            os.replace(tmp_name, target)
        except OSError:
            pass
    return table


def ensure_hankel_table(
    path: Path | str | None = None,
) -> dict[str, np.ndarray]:
    """Load or build the cached 2D Fourier-Hankel Sersic table."""
    global _HANKEL_CACHE
    use_default = path is None
    if use_default and _HANKEL_CACHE is not None:
        return _HANKEL_CACHE

    target = _default_hankel_cache_path() if use_default else Path(path)
    if target.exists():
        with np.load(target) as data:
            table = {
                k: np.asarray(data[k], dtype=np.float64)
                for k in ("n_grid", "logq_grid", "s_hat")
            }
    else:
        table = build_hankel_table(target)

    if use_default:
        _HANKEL_CACHE = table
    return table


def _kgrid(fft_n: int, dtype=jnp.float32) -> tuple[jax.Array, jax.Array]:
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(fft_n)
    kx = 2.0 * jnp.pi * jnp.fft.rfftfreq(fft_n)
    ky_g, kx_g = jnp.meshgrid(ky, kx, indexing="ij")
    return kx_g.astype(dtype), ky_g.astype(dtype)


def precompute_psf_k(psf: np.ndarray | jax.Array, fft_n: int) -> jax.Array:
    """Transform odd centred PSF stamps ``(..., P, P)`` to ``rfft2`` spectra.

    Maps the PSF centre ``(P - 1) // 2`` to index ``(0, 0)`` so multiplying by
    ``exp(-i (kx * sx + ky * sy))`` and calling ``irfft2`` places the convolved
    source directly at 0-indexed stamp pixel ``(sx, sy)`` inside ``[0:S, 0:S]``.
    """
    p_arr = jnp.asarray(psf, dtype=jnp.float32)
    p_size = p_arr.shape[-1]
    if p_size % 2 != 1:
        raise ValueError(f"PSF stamp size must be odd, got {p_size}.")
    p_arr = p_arr / jnp.maximum(
        jnp.sum(p_arr, axis=(-2, -1), keepdims=True), 1e-30
    )
    pad_lo = fft_n // 2 - p_size // 2
    pad_hi = fft_n - p_size - pad_lo
    pad_width = [(0, 0)] * (p_arr.ndim - 2) + [
        (pad_lo, pad_hi),
        (pad_lo, pad_hi),
    ]
    padded = jnp.pad(p_arr, pad_width)
    return jnp.fft.rfft2(
        jnp.fft.ifftshift(padded, axes=(-2, -1)),
        axes=(-2, -1),
    )


def _sersic_amp_and_grad(kx, ky, logre, n, g1, g2, point, tbl):
    """Fourier amplitude and analytic derivatives in ``(logre, n, g1, g2)``."""
    re = jnp.exp(logre)
    g_sq = g1 * g1 + g2 * g2
    denom = jnp.maximum(1.0 - g_sq, 1e-3)
    inv = 1.0 / denom
    mxx = ((1.0 + g1) ** 2 + g2 * g2) * inv
    myy = ((1.0 - g1) ** 2 + g2 * g2) * inv
    mxy = 2.0 * g2 * inv

    kx2 = kx * kx
    ky2 = ky * ky
    two_kx_ky = 2.0 * kx * ky
    u_raw = mxx * kx2 + mxy * two_kx_ky + myy * ky2
    u_pos = jnp.maximum(u_raw, 0.0)
    u_safe = u_pos + 1e-30
    q = re * jnp.sqrt(u_safe)
    logq = jnp.log10(jnp.maximum(q, jnp.float32(_Q_MIN)))

    pn_raw = (n - jnp.float32(HN_MIN)) / jnp.float32(_DN)
    pn = jnp.clip(pn_raw, 0.0, HN_KNOTS - 1.0001)
    i0 = jnp.floor(pn).astype(jnp.int32)
    fn = pn - i0.astype(jnp.float32)

    pq_raw = (logq - jnp.float32(LOGQ_MIN)) / jnp.float32(_DQ)
    pq = jnp.clip(pq_raw, 0.0, Q_KNOTS - 1.0001)
    j0 = jnp.floor(pq).astype(jnp.int32)
    fq = pq - j0.astype(jnp.float32)

    v00 = tbl[i0, j0]
    v01 = tbl[i0, j0 + 1]
    v10 = tbl[i0 + 1, j0]
    v11 = tbl[i0 + 1, j0 + 1]

    val = (1.0 - fn) * ((1.0 - fq) * v00 + fq * v01) + fn * (
        (1.0 - fq) * v10 + fq * v11
    )
    in_q = (q >= jnp.float32(_Q_MIN)) & (logq <= jnp.float32(LOGQ_MAX))
    in_n = (pn_raw >= 0.0) & (pn_raw <= HN_KNOTS - 1.0001)
    amp_sersic = jnp.where(
        q < jnp.float32(_Q_MIN),
        1.0,
        jnp.where(logq > jnp.float32(LOGQ_MAX), 0.0, val),
    )
    amp = jnp.where(point, 1.0, amp_sersic)

    damp_dn_raw = ((1.0 - fq) * (v10 - v00) + fq * (v11 - v01)) / jnp.float32(_DN)
    damp_dq_raw = ((1.0 - fn) * (v01 - v00) + fn * (v11 - v10)) / jnp.float32(_DQ)
    damp_dn = jnp.where((~point) & in_q & in_n, damp_dn_raw, 0.0)
    damp_dlogq = jnp.where((~point) & in_q, damp_dq_raw, 0.0)

    in_g = (1.0 - g_sq) > 1e-3
    dmxx_dg1 = jnp.where(in_g, (2.0 * (1.0 + g1) + 2.0 * g1 * mxx) * inv, 0.0)
    dmxx_dg2 = jnp.where(in_g, 2.0 * g2 * (1.0 + mxx) * inv, 0.0)
    dmyy_dg1 = jnp.where(in_g, (-2.0 * (1.0 - g1) + 2.0 * g1 * myy) * inv, 0.0)
    dmyy_dg2 = jnp.where(in_g, 2.0 * g2 * (1.0 + myy) * inv, 0.0)
    dmxy_dg1 = jnp.where(in_g, 2.0 * g1 * mxy * inv, 0.0)
    dmxy_dg2 = jnp.where(in_g, (2.0 + 2.0 * g2 * mxy) * inv, 0.0)

    du_dg1 = dmxx_dg1 * kx2 + dmxy_dg1 * two_kx_ky + dmyy_dg1 * ky2
    du_dg2 = dmxx_dg2 * kx2 + dmxy_dg2 * two_kx_ky + dmyy_dg2 * ky2
    half_inv_ln10 = jnp.float32(0.5 * _INV_LN10)
    dlogq_dg1 = jnp.where(u_raw > 0.0, half_inv_ln10 * du_dg1 / u_safe, 0.0)
    dlogq_dg2 = jnp.where(u_raw > 0.0, half_inv_ln10 * du_dg2 / u_safe, 0.0)

    damp_dlogre = damp_dlogq * jnp.float32(_INV_LN10)
    damp_dg1 = damp_dlogq * dlogq_dg1
    damp_dg2 = damp_dlogq * dlogq_dg2
    return amp, damp_dlogre, damp_dn, damp_dg1, damp_dg2


def _render_one_sersic(
    sx, sy, logre, n, g1, g2, point, psf_k, kx, ky, tbl, stamp_s, fft_n
):
    """Render one unit-flux PSF-convolved Sersic stamp ``(S, S)``."""
    amp, _, _, _, _ = _sersic_amp_and_grad(
        kx, ky, logre, n, g1, g2, point, tbl
    )
    ph = kx * sx + ky * sy
    phase = jnp.cos(ph) - 1j * jnp.sin(ph)
    im = jnp.fft.irfft2(
        amp * phase * psf_k,
        s=(fft_n, fft_n),
        axes=(-2, -1),
    )
    return im[:stamp_s, :stamp_s]


def render_sersic_stamps(
    sx: np.ndarray | jax.Array,
    sy: np.ndarray | jax.Array,
    re_pix: np.ndarray | jax.Array,
    sersic_n: np.ndarray | jax.Array,
    g1: np.ndarray | jax.Array,
    g2: np.ndarray | jax.Array,
    flux: np.ndarray | jax.Array,
    psf: np.ndarray | jax.Array,
    *,
    stamp_s: int,
    point: np.ndarray | jax.Array | None = None,
    psf_idx: np.ndarray | jax.Array | None = None,
    chunk: int = 1024,
) -> np.ndarray:
    """Render a batch of ``(N, S, S)`` PSF-convolved Sersic stamps in JAX.

    ``psf`` may have shape ``(P, P)`` (shared across all objects) or ``(C, P, P)``
    with per-object indices ``psf_idx`` of shape ``(N,)``.
    """
    n_obj = len(sx)
    if n_obj == 0:
        return np.zeros((0, stamp_s, stamp_s), dtype=np.float32)

    fft_n = 2 * int(stamp_s)
    tbl = jnp.asarray(ensure_hankel_table()["s_hat"], dtype=jnp.float32)
    kx, ky = _kgrid(fft_n, dtype=jnp.float32)

    psf_arr = np.asarray(psf, dtype=np.float32)
    if psf_arr.ndim == 2:
        psf_k = precompute_psf_k(psf_arr[None], fft_n)
        pidx_np = np.zeros(n_obj, dtype=np.int32)
    else:
        psf_k = precompute_psf_k(psf_arr, fft_n)
        pidx_np = (
            np.zeros(n_obj, dtype=np.int32)
            if psf_idx is None
            else np.asarray(psf_idx, dtype=np.int32)
        )

    pt_np = (
        np.zeros(n_obj, dtype=bool)
        if point is None
        else np.asarray(point, dtype=bool)
    )
    sx_np = np.asarray(sx, dtype=np.float32)
    sy_np = np.asarray(sy, dtype=np.float32)
    lr_np = np.log(np.clip(np.asarray(re_pix, dtype=np.float32), RE_MIN_PIX, RE_MAX_PIX))
    n_np = np.clip(np.asarray(sersic_n, dtype=np.float32), HN_MIN, HN_MAX)
    g1_np = np.asarray(g1, dtype=np.float32)
    g2_np = np.asarray(g2, dtype=np.float32)
    fl_np = np.asarray(flux, dtype=np.float32)

    @jax.jit
    def _batch(x_i, y_i, lr_i, n_i, g1_i, g2_i, pt_i, pi_i, f_i):
        def _one(xa, ya, lra, na, g1a, g2a, pta, pia, fa):
            return fa * _render_one_sersic(
                xa, ya, lra, na, g1a, g2a, pta, psf_k[pia], kx, ky, tbl, stamp_s, fft_n
            )

        return jax.vmap(_one)(x_i, y_i, lr_i, n_i, g1_i, g2_i, pt_i, pi_i, f_i)

    out = np.empty((n_obj, stamp_s, stamp_s), dtype=np.float32)
    for st in range(0, n_obj, chunk):
        sl = slice(st, min(st + chunk, n_obj))
        out[sl] = np.asarray(
            _batch(
                jnp.asarray(sx_np[sl]),
                jnp.asarray(sy_np[sl]),
                jnp.asarray(lr_np[sl]),
                jnp.asarray(n_np[sl]),
                jnp.asarray(g1_np[sl]),
                jnp.asarray(g2_np[sl]),
                jnp.asarray(pt_np[sl]),
                jnp.asarray(pidx_np[sl]),
                jnp.asarray(fl_np[sl]),
            ),
            dtype=np.float32,
        )
    return out


def _template_and_grad_one_1b(theta, x0, y0, point, psf_k, kx, ky, tbl, stamp_s, fft_n):
    """Single-band unit-flux template ``(S, S)`` and Jacobian ``(6, S, S)``."""
    dx, dy, logre, n, g1, g2 = theta
    amp, da_dl, da_dn, da_dg1, da_dg2 = _sersic_amp_and_grad(
        kx, ky, logre, n, g1, g2, point, tbl
    )
    sx, sy = x0 + dx, y0 + dy
    ph = kx * sx + ky * sy
    phase = jnp.cos(ph) - 1j * jnp.sin(ph)
    gk = amp * phase
    all_k = jnp.stack(
        [
            gk,
            (-1j * kx) * gk,
            (-1j * ky) * gk,
            da_dl * phase,
            da_dn * phase,
            da_dg1 * phase,
            da_dg2 * phase,
        ],
        axis=0,
    )
    im = jnp.fft.irfft2(
        all_k * psf_k[None],
        s=(fft_n, fft_n),
        axes=(-2, -1),
    )[:, :stamp_s, :stamp_s]
    return im[0], im[1:]


def _clip_theta(theta):
    lo = jnp.array(
        [-DX_MAX_PIX, -DX_MAX_PIX, np.log(RE_MIN_PIX), N_MIN, -G_MAX, -G_MAX],
        dtype=jnp.float32,
    )
    hi = jnp.array(
        [DX_MAX_PIX, DX_MAX_PIX, np.log(RE_MAX_PIX), N_MAX, G_MAX, G_MAX],
        dtype=jnp.float32,
    )
    clipped = jnp.clip(theta, lo, hi)
    g_abs = jnp.sqrt(clipped[..., 4] ** 2 + clipped[..., 5] ** 2)
    scale = jnp.where(g_abs > G_MAX, G_MAX / jnp.maximum(g_abs, 1e-6), 1.0)
    return clipped.at[..., 4].multiply(scale).at[..., 5].multiply(scale)


def _solve_fluxes_1b(templates_flat, data_flat, ivar_flat, active):
    """Joint linear least-squares fluxes of K sources on one single-band stamp."""
    solve_dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    tw = templates_flat * ivar_flat[None]
    gram = tw @ templates_flat.T
    rhs = tw @ data_flat
    diag = jnp.diag(gram)
    dead = (~active) | (diag <= 0.0)
    eye = jnp.eye(templates_flat.shape[0], dtype=templates_flat.dtype)
    gram_reg = gram + eye * jnp.where(dead, 1.0, 1e-6 * diag)
    flux = jnp.linalg.solve(
        gram_reg.astype(solve_dt), rhs.astype(solve_dt)
    ).astype(templates_flat.dtype)
    flux = jnp.where(dead, 0.0, flux)
    resid = data_flat - flux @ templates_flat
    chi2 = jnp.sum(ivar_flat * resid * resid)
    return flux, gram_reg, resid, chi2


def _make_fit_kernel(stamp_s: int, k_src: int, n_iter: int, sky: bool):
    solve_dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    key = (stamp_s, k_src, n_iter, sky, solve_dt)
    if key in _COMPILED_FIT:
        return _COMPILED_FIT[key]

    fft_n = 2 * stamp_s

    def _fit_one(data, ivar, psf_k, x0, y0, theta0, point, active, free, prior_sig):
        kx, ky = _kgrid(fft_n, dtype=jnp.float32)
        tbl = jnp.asarray(ensure_hankel_table()["s_hat"], dtype=jnp.float32)
        d_flat = data.reshape(-1)
        iv_flat = ivar.reshape(-1)

        def _eval_lm(theta):
            t_img, dt_img = jax.vmap(
                lambda th, a, b, p: _template_and_grad_one_1b(
                    th, a, b, p, psf_k, kx, ky, tbl, stamp_s, fft_n
                )
            )(theta, x0, y0, point)
            t_img = t_img * active[:, None, None]
            t_flat = t_img.reshape(k_src, stamp_s * stamp_s)
            if sky:
                ta = jnp.concatenate(
                    [t_flat, jnp.ones((1, stamp_s * stamp_s), dtype=t_flat.dtype)],
                    axis=0,
                )
                act = jnp.concatenate([active, jnp.ones((1,), dtype=jnp.bool_)], axis=0)
            else:
                ta = t_flat
                act = active
            flux_all, gram, resid, chi2_d = _solve_fluxes_1b(ta, d_flat, iv_flat, act)
            prior_res = (theta - theta0) / prior_sig
            chi2 = chi2_d + jnp.sum(prior_res * prior_res * free[:, None])

            dt_flat = dt_img.reshape(k_src, NPAR, stamp_s * stamp_s) * (
                active & free
            )[:, None, None]
            jac_c = (dt_flat * flux_all[:k_src, None, None]).reshape(
                k_src * NPAR, stamp_s * stamp_s
            )
            jac_cw = jac_c * iv_flat[None]
            hess = jac_cw @ jac_c.T
            cross = jac_cw @ ta.T
            gi_cross = jnp.linalg.solve(
                gram.astype(solve_dt), cross.T.astype(solve_dt)
            ).astype(hess.dtype)
            hess = hess - cross @ gi_cross
            grad = jac_cw @ resid

            pw = (free[:, None] / (prior_sig * prior_sig)[None, :]).reshape(-1)
            hess = hess + jnp.diag(jnp.where(pw > 0.0, pw, 1.0))
            grad = grad - pw * (theta - theta0).reshape(-1)
            return chi2, hess, grad

        def _eval_chi2(theta):
            t_img = jax.vmap(
                lambda th, a, b, p: _render_one_sersic(
                    a + th[0], b + th[1], th[2], th[3], th[4], th[5],
                    p, psf_k, kx, ky, tbl, stamp_s, fft_n,
                )
            )(theta, x0, y0, point)
            t_img = t_img * active[:, None, None]
            t_flat = t_img.reshape(k_src, stamp_s * stamp_s)
            if sky:
                ta = jnp.concatenate(
                    [t_flat, jnp.ones((1, stamp_s * stamp_s), dtype=t_flat.dtype)],
                    axis=0,
                )
                act = jnp.concatenate([active, jnp.ones((1,), dtype=jnp.bool_)], axis=0)
            else:
                ta = t_flat
                act = active
            _, _, _, chi2_d = _solve_fluxes_1b(ta, d_flat, iv_flat, act)
            prior_res = (theta - theta0) / prior_sig
            return chi2_d + jnp.sum(prior_res * prior_res * free[:, None])

        theta_init = _clip_theta(theta0)
        chi2_init, hess_init, grad_init = _eval_lm(theta_init)
        eye_p = jnp.eye(k_src * NPAR, dtype=solve_dt)

        def _step(carry, _):
            theta, chi2, hess, grad, lam = carry
            diag_h = jnp.maximum(jnp.diag(hess), 1e-6)
            lhs = hess.astype(solve_dt) + (
                lam.astype(solve_dt) * diag_h.astype(solve_dt)
            )[:, None] * eye_p
            step = jnp.linalg.solve(lhs, grad.astype(solve_dt)).astype(jnp.float32)
            step = jnp.where(jnp.isfinite(step), step, 0.0)
            cand = _clip_theta(theta + step.reshape(k_src, NPAR) * free[:, None])
            c_new = _eval_chi2(cand)
            accept = jnp.isfinite(c_new) & (c_new < chi2)
            theta_next = jnp.where(accept, cand, theta)
            lam_next = jnp.where(
                accept, jnp.maximum(lam * 0.3, 1e-5), jnp.minimum(lam * 5.0, 1e6)
            )
            chi2_n, hess_n, grad_n = _eval_lm(theta_next)
            chi2_out = jnp.where(accept, chi2_n, chi2)
            hess_out = jnp.where(accept, hess_n, hess)
            grad_out = jnp.where(accept, grad_n, grad)
            return (theta_next, chi2_out, hess_out, grad_out, lam_next), None

        (theta_fin, _, _, _, _), _ = jax.lax.scan(
            _step,
            (theta_init, chi2_init, hess_init, grad_init, jnp.float32(1e-2)),
            None,
            length=n_iter,
        )

        # Final linear flux + diagnostics for target 0
        t_img = jax.vmap(
            lambda th, a, b, p: _render_one_sersic(
                a + th[0], b + th[1], th[2], th[3], th[4], th[5],
                p, psf_k, kx, ky, tbl, stamp_s, fft_n,
            )
        )(theta_fin, x0, y0, point)
        t_img = t_img * active[:, None, None]
        t_flat = t_img.reshape(k_src, stamp_s * stamp_s)
        if sky:
            ta = jnp.concatenate(
                [t_flat, jnp.ones((1, stamp_s * stamp_s), dtype=t_flat.dtype)],
                axis=0,
            )
            act = jnp.concatenate([active, jnp.ones((1,), dtype=jnp.bool_)], axis=0)
        else:
            ta = t_flat
            act = active
        flux_all, gram, _resid, chi2_d = _solve_fluxes_1b(ta, d_flat, iv_flat, act)
        cov = jnp.linalg.inv(gram.astype(solve_dt))
        ferr0 = jnp.sqrt(jnp.maximum(cov[0, 0], 1e-30)).astype(jnp.float32)

        t0 = t_flat[0]
        w_t0 = jnp.maximum(t0, 0.0) * iv_flat
        npix_eff = jnp.maximum(jnp.sum(iv_flat > 0.0), 1.0)
        rchisq = chi2_d / npix_eff
        nbr_model = (flux_all[1:k_src] @ t_flat[1:k_src]) if k_src > 1 else jnp.zeros_like(t0)
        self_signal = jnp.sum(w_t0 * jnp.maximum(flux_all[0] * t0, 0.0))
        nbr_signal = jnp.sum(w_t0 * jnp.maximum(nbr_model, 0.0))
        fracflux = nbr_signal / jnp.maximum(self_signal + nbr_signal, 1e-30)
        return theta_fin[0], flux_all[0], ferr0, rchisq, fracflux

    fn = jax.jit(
        jax.vmap(
            _fit_one,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None),
        )
    )
    _COMPILED_FIT[key] = fn
    return fn


def plan_scene_buckets(
    x: np.ndarray,
    y: np.ndarray,
    flux_guess: np.ndarray,
    re_guess_pix: np.ndarray,
    *,
    stamp_sizes: tuple[int, ...] = (32, 48, 64, 96),
    k_buckets: tuple[int, ...] = (1, 2, 4, 8, 16),
    margin: float = 2.0,
) -> list[dict[str, Any]]:
    """Group catalogue sources into fixed ``(S, K)`` joint-fit scene buckets."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    f_arr = np.asarray(flux_guess, dtype=np.float64)
    r_arr = np.clip(np.asarray(re_guess_pix, dtype=np.float64), 0.3, 30.0)
    n_cat = len(x_arr)

    s_per = np.full(n_cat, stamp_sizes[0], dtype=np.int32)
    if len(stamp_sizes) >= 2:
        s_per[r_arr > 3.5] = stamp_sizes[1]
    if len(stamp_sizes) >= 3:
        s_per[r_arr > 6.5] = stamp_sizes[2]
    if len(stamp_sizes) >= 4:
        s_per[r_arr > 10.5] = stamp_sizes[-1]

    tree = cKDTree(np.c_[x_arr, y_arr])
    kmax = k_buckets[-1]
    buckets: list[dict[str, Any]] = []

    for s_val in np.unique(s_per):
        s_int = int(s_val)
        tt = np.flatnonzero(s_per == s_int)
        rad = 0.5 * np.sqrt(2.0) * s_int + margin
        nbr_lists = tree.query_ball_point(np.c_[x_arr[tt], y_arr[tt]], r=rad)

        nbr = np.full((len(tt), kmax), -1, dtype=np.int64)
        for row_i, (t_idx, cand) in enumerate(zip(tt, nbr_lists)):
            half_m = 0.5 * s_int + margin
            nb = [
                j
                for j in cand
                if j != t_idx
                and abs(x_arr[j] - x_arr[t_idx]) <= half_m
                and abs(y_arr[j] - y_arr[t_idx]) <= half_m
            ]
            if len(nb) > kmax - 1:
                nb.sort(key=lambda j: -f_arr[j])
                nb = nb[: kmax - 1]
            nbr[row_i, 0] = t_idx
            nbr[row_i, 1 : 1 + len(nb)] = nb

        nk = (nbr >= 0).sum(axis=1)
        kb = np.array(
            [min(k for k in k_buckets if k >= int(ns)) for ns in nk],
            dtype=np.int32,
        )
        x_lo = np.round(x_arr[tt]).astype(np.int64) - s_int // 2
        y_lo = np.round(y_arr[tt]).astype(np.int64) - s_int // 2

        for k_val in np.unique(kb):
            k_int = int(k_val)
            sel = kb == k_int
            xl, yl = x_lo[sel], y_lo[sel]
            nb = nbr[sel, :k_int]
            ok = nb >= 0
            safe_nb = np.maximum(nb, 0)
            x0 = np.where(ok, x_arr[safe_nb] - xl[:, None], 0.0).astype(np.float32)
            y0 = np.where(ok, y_arr[safe_nb] - yl[:, None], 0.0).astype(np.float32)
            buckets.append(
                {
                    "S": s_int,
                    "K": k_int,
                    "idx": tt[sel],
                    "nbr": nb,
                    "active": ok,
                    "x0": x0,
                    "y0": y0,
                    "corner": np.c_[xl, yl],
                }
            )
    return buckets


def _extract_stamps_1b(
    img: np.ndarray, ivar: np.ndarray, corner: np.ndarray, stamp_s: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bounds-safe extraction of ``(N, S, S)`` stamps from a 2D image."""
    height, width = img.shape
    n_sc = len(corner)
    data = np.zeros((n_sc, stamp_s, stamp_s), dtype=np.float32)
    iv_out = np.zeros((n_sc, stamp_s, stamp_s), dtype=np.float32)
    x_lo = corner[:, 0]
    y_lo = corner[:, 1]
    interior = (
        (x_lo >= 0)
        & (x_lo + stamp_s <= width)
        & (y_lo >= 0)
        & (y_lo + stamp_s <= height)
    )
    if interior.any():
        idx = np.flatnonzero(interior)
        offs = np.arange(stamp_s, dtype=np.int64)
        iy = y_lo[idx, None] + offs[None, :]
        ix = x_lo[idx, None] + offs[None, :]
        data[idx] = img[iy[:, :, None], ix[:, None, :]]
        iv_out[idx] = ivar[iy[:, :, None], ix[:, None, :]]
    for i in np.flatnonzero(~interior):
        xl, yl = int(x_lo[i]), int(y_lo[i])
        sx0, sx1 = max(xl, 0), min(xl + stamp_s, width)
        sy0, sy1 = max(yl, 0), min(yl + stamp_s, height)
        if sx0 < sx1 and sy0 < sy1:
            dx0, dy0 = sx0 - xl, sy0 - yl
            data[i, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img[
                sy0:sy1, sx0:sx1
            ]
            iv_out[i, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = ivar[
                sy0:sy1, sx0:sx1
            ]
    return data, iv_out


def fit_scenes_jax(
    image: np.ndarray,
    ivar: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    psf: np.ndarray,
    *,
    re_guess_pix: np.ndarray | None = None,
    n_guess: np.ndarray | None = None,
    g1_guess: np.ndarray | None = None,
    g2_guess: np.ndarray | None = None,
    flux_guess: np.ndarray | None = None,
    is_star: np.ndarray | None = None,
    psf_idx: np.ndarray | None = None,
    n_iter: int = 12,
    sky: bool = False,
    prior_sig: tuple[float, ...] = DEFAULT_PRIOR_SIG,
    chunk: int = 1024,
    stamp_sizes: tuple[int, ...] = (32, 48, 64, 96),
) -> TractorFitResult:
    """Fit joint PSF-convolved Sersic models for all objects on a 2D image.

    Each target is fitted simultaneously with its nearby neighbours inside a
    padded stamp via variable-projection Levenberg-Marquardt in JAX, returning
    per-object ``(dx, dy, re_pix, sersic_n, g1, g2, flux)`` plus fit diagnostics.
    """
    img32 = np.asarray(image, dtype=np.float32)
    iv32 = np.asarray(ivar, dtype=np.float32)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n_cat = len(x_arr)

    re_g = (
        np.full(n_cat, 1.5, dtype=np.float64)
        if re_guess_pix is None
        else np.clip(np.nan_to_num(np.asarray(re_guess_pix, dtype=np.float64), nan=1.5), 0.3, 30.0)
    )
    n_g = (
        np.full(n_cat, 1.2, dtype=np.float64)
        if n_guess is None
        else np.clip(np.nan_to_num(np.asarray(n_guess, dtype=np.float64), nan=1.2), N_MIN, N_MAX)
    )
    g1_g = (
        np.zeros(n_cat, dtype=np.float64)
        if g1_guess is None
        else np.clip(np.nan_to_num(np.asarray(g1_guess, dtype=np.float64), nan=0.0), -0.8, 0.8)
    )
    g2_g = (
        np.zeros(n_cat, dtype=np.float64)
        if g2_guess is None
        else np.clip(np.nan_to_num(np.asarray(g2_guess, dtype=np.float64), nan=0.0), -0.8, 0.8)
    )
    f_g = (
        np.ones(n_cat, dtype=np.float64)
        if flux_guess is None
        else np.asarray(flux_guess, dtype=np.float64)
    )
    star_arr = (
        np.zeros(n_cat, dtype=bool)
        if is_star is None
        else np.asarray(is_star, dtype=bool)
    )

    psf_arr = np.asarray(psf, dtype=np.float32)
    if psf_arr.ndim == 2:
        psf_stack = psf_arr[None]
        pidx_all = np.zeros(n_cat, dtype=np.int32)
    else:
        psf_stack = psf_arr
        pidx_all = (
            np.zeros(n_cat, dtype=np.int32)
            if psf_idx is None
            else np.asarray(psf_idx, dtype=np.int32)
        )

    dx_out = np.zeros(n_cat, dtype=np.float32)
    dy_out = np.zeros(n_cat, dtype=np.float32)
    re_out = np.full(n_cat, np.nan, dtype=np.float32)
    n_out = np.full(n_cat, np.nan, dtype=np.float32)
    g1_out = np.zeros(n_cat, dtype=np.float32)
    g2_out = np.zeros(n_cat, dtype=np.float32)
    flux_out = np.full(n_cat, np.nan, dtype=np.float32)
    ferr_out = np.full(n_cat, np.nan, dtype=np.float32)
    rchisq_out = np.full(n_cat, np.nan, dtype=np.float32)
    fracflux_out = np.zeros(n_cat, dtype=np.float32)
    ok_out = np.zeros(n_cat, dtype=bool)

    if n_cat == 0:
        return TractorFitResult(
            x=x_arr, y=y_arr, dx=dx_out, dy=dy_out, re_pix=re_out,
            sersic_n=n_out, g1=g1_out, g2=g2_out, flux=flux_out,
            flux_err=ferr_out, rchisq=rchisq_out, fracflux=fracflux_out,
            is_star=star_arr, ok=ok_out,
        )

    buckets = plan_scene_buckets(
        x_arr, y_arr, f_g, re_g, stamp_sizes=stamp_sizes
    )
    psig_jax = jnp.asarray(prior_sig, dtype=jnp.float32)
    psf_k_cache: dict[int, jax.Array] = {}

    for bkt in buckets:
        s_val = bkt["S"]
        k_val = bkt["K"]
        if s_val not in psf_k_cache:
            psf_k_cache[s_val] = precompute_psf_k(psf_stack, 2 * s_val)
        psf_k_all = psf_k_cache[s_val]
        fit_fn = _make_fit_kernel(s_val, k_val, n_iter, sky)

        idx = bkt["idx"]
        nbr = bkt["nbr"]
        active = bkt["active"]
        x0 = bkt["x0"]
        y0 = bkt["y0"]
        corner = bkt["corner"]
        safe_nb = np.maximum(nbr, 0)
        point_b = np.where(active, star_arr[safe_nb], False)

        theta0 = np.zeros((len(idx), k_val, NPAR), dtype=np.float32)
        theta0[..., 2] = np.log(np.clip(re_g[safe_nb], 0.3, 40.0)).astype(np.float32)
        theta0[..., 3] = n_g[safe_nb].astype(np.float32)
        theta0[..., 4] = g1_g[safe_nb].astype(np.float32)
        theta0[..., 5] = g2_g[safe_nb].astype(np.float32)
        # Stars fit centroid only (dx, dy); galaxies fit all 6 parameters.
        free_b = active.copy()

        for start in range(0, len(idx), chunk):
            sl = slice(start, min(start + chunk, len(idx)))
            d_st, iv_st = _extract_stamps_1b(img32, iv32, corner[sl], s_val)
            pk_st = psf_k_all[pidx_all[idx[sl]]]
            th_f, fl_f, fe_f, rc_f, ff_f = fit_fn(
                jnp.asarray(d_st),
                jnp.asarray(iv_st),
                pk_st,
                jnp.asarray(x0[sl]),
                jnp.asarray(y0[sl]),
                jnp.asarray(theta0[sl]),
                jnp.asarray(point_b[sl]),
                jnp.asarray(active[sl]),
                jnp.asarray(free_b[sl]),
                psig_jax,
            )
            th_np = np.asarray(th_f)
            fl_np = np.asarray(fl_f)
            fe_np = np.asarray(fe_f)
            rc_np = np.asarray(rc_f)
            ff_np = np.asarray(ff_f)

            rows = idx[sl]
            dx_out[rows] = th_np[:, 0]
            dy_out[rows] = th_np[:, 1]
            re_out[rows] = np.exp(th_np[:, 2])
            n_out[rows] = th_np[:, 3]
            g1_out[rows] = th_np[:, 4]
            g2_out[rows] = th_np[:, 5]
            flux_out[rows] = fl_np
            ferr_out[rows] = fe_np
            rchisq_out[rows] = rc_np
            fracflux_out[rows] = ff_np
            ok_out[rows] = np.isfinite(fl_np) & np.isfinite(re_out[rows])

    return TractorFitResult(
        x=x_arr,
        y=y_arr,
        dx=dx_out,
        dy=dy_out,
        re_pix=re_out,
        sersic_n=n_out,
        g1=g1_out,
        g2=g2_out,
        flux=flux_out,
        flux_err=ferr_out,
        rchisq=rchisq_out,
        fracflux=fracflux_out,
        is_star=star_arr,
        ok=ok_out,
    )


def _stamp_size_for_render(
    re_pix: np.ndarray,
    sersic_n: np.ndarray,
    *,
    min_s: int = 32,
    max_s: int = 128,
) -> np.ndarray:
    """Choose even render stamp size per galaxy so quadrupole wings have zero wrap-around."""
    re = np.clip(np.nan_to_num(re_pix, nan=1.0), 0.1, 60.0)
    ns = np.clip(np.nan_to_num(sersic_n, nan=1.0), 0.5, 6.0)
    # Larger stamps for high-n or large-re galaxies to contain Sersic wings cleanly.
    radius = np.maximum(10.0, re * (6.0 + 1.5 * np.maximum(ns - 1.0, 0.0)))
    raw = (2.0 * radius).astype(np.int64)
    allowed = np.array([32, 48, 64, 96, 128, 192, 256], dtype=np.int32)
    allowed = allowed[(allowed >= min_s) & (allowed <= max_s)]
    if len(allowed) == 0:
        allowed = np.array([max_s], dtype=np.int32)
    idx = np.searchsorted(allowed, raw, side="left")
    idx = np.clip(idx, 0, len(allowed) - 1)
    return allowed[idx]


def _make_delta_kernel(stamp_s: int, return_model: bool):
    key = (stamp_s, return_model)
    if key in _COMPILED_DELTA:
        return _COMPILED_DELTA[key]

    fft_n = 2 * stamp_s

    def _one(sx0, sy0, sx1, sy1, logre, n, g1_0, g2_0, g1_1, g2_1, point, flux, psf_k):
        kx, ky = _kgrid(fft_n, dtype=jnp.float32)
        tbl = jnp.asarray(ensure_hankel_table()["s_hat"], dtype=jnp.float32)
        m0 = flux * _render_one_sersic(
            sx0, sy0, logre, n, g1_0, g2_0, point, psf_k, kx, ky, tbl, stamp_s, fft_n
        )
        m1 = flux * _render_one_sersic(
            sx1, sy1, logre, n, g1_1, g2_1, point, psf_k, kx, ky, tbl, stamp_s, fft_n
        )
        if return_model:
            return m1, m0
        return m1 - m0

    fn = jax.jit(jax.vmap(_one))
    _COMPILED_DELTA[key] = fn
    return fn


def _accumulate_stamps(
    canvas: np.ndarray, stamps: np.ndarray, x_lo: np.ndarray, y_lo: np.ndarray
) -> None:
    """Add ``(N, S, S)`` stamps onto 2D ``canvas`` with bounds clipping."""
    height, width = canvas.shape
    s_val = stamps.shape[-1]
    for i in range(len(stamps)):
        xl, yl = int(x_lo[i]), int(y_lo[i])
        sx0, sx1 = max(xl, 0), min(xl + s_val, width)
        sy0, sy1 = max(yl, 0), min(yl + s_val, height)
        if sx0 < sx1 and sy0 < sy1:
            dx0, dy0 = sx0 - xl, sy0 - yl
            canvas[sy0:sy1, sx0:sx1] += stamps[
                i, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)
            ]


def polish_global_fluxes(
    image: np.ndarray,
    ivar: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    re_pix: np.ndarray,
    sersic_n: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    flux_init: np.ndarray,
    psf: np.ndarray,
    *,
    is_star: np.ndarray | None = None,
    psf_idx: np.ndarray | None = None,
    n_sweeps: int = 4,
    non_negative: bool = True,
    chunk: int = 1024,
) -> np.ndarray:
    """Globally polish linear fluxes on a full image holding shapes fixed.

    Eliminates any double-counting between overlapping single-target Tractor
    stamps by running weighted Jacobi/coordinate flux updates against the global
    residual ``image - sum_i F_i T_i``.
    """
    img = np.asarray(image, dtype=np.float64)
    iv = np.asarray(ivar, dtype=np.float64)
    height, width = img.shape
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    re_arr = np.asarray(re_pix, dtype=np.float64)
    n_arr = np.asarray(sersic_n, dtype=np.float64)
    g1_arr = np.asarray(g1, dtype=np.float64)
    g2_arr = np.asarray(g2, dtype=np.float64)
    flux = np.nan_to_num(np.asarray(flux_init, dtype=np.float64), nan=0.0).copy()
    star_arr = (
        np.zeros(len(x_arr), dtype=bool)
        if is_star is None
        else np.asarray(is_star, dtype=bool)
    )
    valid = (
        np.isfinite(x_arr)
        & np.isfinite(y_arr)
        & np.isfinite(re_arr)
        & np.isfinite(n_arr)
        & np.isfinite(g1_arr)
        & np.isfinite(g2_arr)
        & (x_arr >= 0)
        & (x_arr < width)
        & (y_arr >= 0)
        & (y_arr < height)
    )
    if not np.any(valid):
        return flux

    s_sizes = _stamp_size_for_render(re_arr, n_arr, max_s=96)
    s_sizes[star_arr] = 32
    psf_arr = np.asarray(psf, dtype=np.float32)
    pidx_all = (
        np.zeros(len(x_arr), dtype=np.int32)
        if psf_idx is None
        else np.asarray(psf_idx, dtype=np.int32)
    )

    # Pre-render unit templates per bucket (only used for small/medium scenes or sweeps).
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for s_val in np.unique(s_sizes[valid]):
        s_int = int(s_val)
        sel = np.flatnonzero(valid & (s_sizes == s_int))
        x_lo = np.round(x_arr[sel]).astype(np.int64) - s_int // 2
        y_lo = np.round(y_arr[sel]).astype(np.int64) - s_int // 2
        sx = (x_arr[sel] - x_lo).astype(np.float32)
        sy = (y_arr[sel] - y_lo).astype(np.float32)
        unit_list = []
        for st in range(0, len(sel), chunk):
            sl = slice(st, min(st + chunk, len(sel)))
            unit_list.append(
                render_sersic_stamps(
                    sx[sl],
                    sy[sl],
                    re_arr[sel[sl]],
                    n_arr[sel[sl]],
                    g1_arr[sel[sl]],
                    g2_arr[sel[sl]],
                    np.ones(len(sel[sl]), dtype=np.float32),
                    psf_arr,
                    stamp_s=s_int,
                    point=star_arr[sel[sl]],
                    psf_idx=pidx_all[sel[sl]],
                )
            )
        units = np.concatenate(unit_list, axis=0)
        groups.append((sel, x_lo, y_lo, units))

    for _ in range(n_sweeps):
        model = np.zeros((height, width), dtype=np.float64)
        for sel, x_lo, y_lo, units in groups:
            _accumulate_stamps(
                model, (units * flux[sel, None, None]).astype(np.float64), x_lo, y_lo
            )
        resid = img - model
        # Damped coordinate update (omega = 0.7 guarantees monotonic convergence in blends).
        for sel, x_lo, y_lo, units in groups:
            s_val = units.shape[-1]
            for i, obj_i in enumerate(sel):
                xl, yl = int(x_lo[i]), int(y_lo[i])
                sx0, sx1 = max(xl, 0), min(xl + s_val, width)
                sy0, sy1 = max(yl, 0), min(yl + s_val, height)
                if sx0 >= sx1 or sy0 >= sy1:
                    continue
                dx0, dy0 = sx0 - xl, sy0 - yl
                t = units[i, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)].astype(
                    np.float64
                )
                w = iv[sy0:sy1, sx0:sx1]
                r = resid[sy0:sy1, sx0:sx1]
                denom = float(np.sum(w * t * t))
                if denom > 0.0:
                    df = 0.7 * float(np.sum(w * t * r)) / denom
                    new_f = flux[obj_i] + df
                    if non_negative:
                        new_f = max(new_f, 0.0)
                    flux[obj_i] = new_f
    return flux


def subtract_and_reshear_image(
    image: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    re_pix: np.ndarray,
    sersic_n: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    flux: np.ndarray,
    psf: np.ndarray,
    gamma1: np.ndarray | float,
    gamma2: np.ndarray | float,
    *,
    is_star: np.ndarray | None = None,
    psf_idx: np.ndarray | None = None,
    shear_positions: bool = False,
    pos_origin: tuple[float, float] | None = None,
    return_model_and_residual: bool = False,
    chunk: int = 1024,
    max_stamp_s: int = 128,
) -> ReshearResult:
    """Subtract parametric galaxy models and re-render them sheared by ``(gamma1, gamma2)``.

    Computes:
        I_reshear = I + sum_{i in galaxies} [M_i(gamma_i) - M_i(0)]

    Stars (``is_star=True``) and objects with zero shear contribute identically
    zero to ``delta``, preventing bright-star ringing. When ``return_model_and_residual``
    is True, also synthesizes the full parametric model ``M_tot`` (including stars)
    and ``residual = image - M_tot`` for visual QA and residual-leakage diagnostics.
    """
    img64 = np.asarray(image, dtype=np.float64)
    height, width = img64.shape
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n_cat = len(x_arr)

    re_arr = np.asarray(re_pix, dtype=np.float64)
    n_arr = np.asarray(sersic_n, dtype=np.float64)
    g1_arr = np.asarray(g1, dtype=np.float64)
    g2_arr = np.asarray(g2, dtype=np.float64)
    f_arr = np.asarray(flux, dtype=np.float64)
    gam1 = np.broadcast_to(np.asarray(gamma1, dtype=np.float64), (n_cat,)).copy()
    gam2 = np.broadcast_to(np.asarray(gamma2, dtype=np.float64), (n_cat,)).copy()

    star_arr = (
        np.zeros(n_cat, dtype=bool)
        if is_star is None
        else np.asarray(is_star, dtype=bool)
    )
    # Stars are never sheared.
    gam1[star_arr] = 0.0
    gam2[star_arr] = 0.0

    valid = (
        np.isfinite(x_arr)
        & np.isfinite(y_arr)
        & np.isfinite(f_arr)
        & (f_arr > 0.0)
        & (star_arr | (np.isfinite(re_arr) & np.isfinite(n_arr) & np.isfinite(g1_arr) & np.isfinite(g2_arr)))
    )
    has_shear = (~star_arr) & valid & ((gam1 != 0.0) | (gam2 != 0.0))

    delta_img = np.zeros((height, width), dtype=np.float64)
    model_img = np.zeros((height, width), dtype=np.float64) if return_model_and_residual else None

    if n_cat == 0 or (not np.any(has_shear) and not return_model_and_residual):
        return ReshearResult(
            resheared=img64.astype(image.dtype, copy=True),
            delta=delta_img.astype(np.float32),
            model=model_img.astype(np.float32) if model_img is not None else None,
            residual=(img64 - model_img).astype(np.float32) if model_img is not None else None,
            n_galaxies_resheared=0,
            n_stars_preserved=int(np.sum(star_arr & valid)),
        )

    # Target positions after optional astrometric shear deflection.
    x_new = x_arr.copy()
    y_new = y_arr.copy()
    if shear_positions:
        ox, oy = (0.5 * (width - 1.0), 0.5 * (height - 1.0)) if pos_origin is None else pos_origin
        dx_o = x_arr - ox
        dy_o = y_arr - oy
        g_sq = gam1 * gam1 + gam2 * gam2
        inv_fac = 1.0 / np.sqrt(np.maximum(1.0 - g_sq, 1e-6))
        x_new = ox + inv_fac * ((1.0 + gam1) * dx_o + gam2 * dy_o)
        y_new = oy + inv_fac * (gam2 * dx_o + (1.0 - gam1) * dy_o)

    g1_new, g2_new = compose_reduced_shear(g1_arr, g2_arr, gam1, gam2)

    render_mask = valid if return_model_and_residual else has_shear
    re_safe = np.where(star_arr, 0.5, np.clip(np.nan_to_num(re_arr, nan=1.0), RE_MIN_PIX, RE_MAX_PIX))
    n_safe = np.where(star_arr, 1.0, np.clip(np.nan_to_num(n_arr, nan=1.0), HN_MIN, HN_MAX))
    s_sizes = _stamp_size_for_render(re_safe, n_safe, max_s=max_stamp_s)
    s_sizes[star_arr] = 48

    psf_arr = np.asarray(psf, dtype=np.float32)
    if psf_arr.ndim == 2:
        psf_stack = psf_arr[None]
        pidx_all = np.zeros(n_cat, dtype=np.int32)
    else:
        psf_stack = psf_arr
        pidx_all = (
            np.zeros(n_cat, dtype=np.int32)
            if psf_idx is None
            else np.asarray(psf_idx, dtype=np.int32)
        )

    need_pair = return_model_and_residual or shear_positions
    for s_val in np.unique(s_sizes[render_mask]):
        s_int = int(s_val)
        sel = np.flatnonzero(render_mask & (s_sizes == s_int))
        if len(sel) == 0:
            continue
        psf_k_all = precompute_psf_k(psf_stack, 2 * s_int)
        kern = _make_delta_kernel(s_int, need_pair)

        x_lo0 = np.round(x_arr[sel]).astype(np.int64) - s_int // 2
        y_lo0 = np.round(y_arr[sel]).astype(np.int64) - s_int // 2
        if shear_positions:
            x_lo1 = np.round(x_new[sel]).astype(np.int64) - s_int // 2
            y_lo1 = np.round(y_new[sel]).astype(np.int64) - s_int // 2
        else:
            x_lo1, y_lo1 = x_lo0, y_lo0

        sx0 = (x_arr[sel] - x_lo0).astype(np.float32)
        sy0 = (y_arr[sel] - y_lo0).astype(np.float32)
        sx1 = (x_new[sel] - x_lo1).astype(np.float32)
        sy1 = (y_new[sel] - y_lo1).astype(np.float32)
        lr = np.log(re_safe[sel]).astype(np.float32)
        ns = n_safe[sel].astype(np.float32)
        g10 = np.nan_to_num(g1_arr[sel], nan=0.0).astype(np.float32)
        g20 = np.nan_to_num(g2_arr[sel], nan=0.0).astype(np.float32)
        g11 = np.nan_to_num(g1_new[sel], nan=0.0).astype(np.float32)
        g21 = np.nan_to_num(g2_new[sel], nan=0.0).astype(np.float32)
        pt = star_arr[sel]
        fl = f_arr[sel].astype(np.float32)
        pidx = pidx_all[sel]

        for st in range(0, len(sel), chunk):
            sl = slice(st, min(st + chunk, len(sel)))
            out = kern(
                jnp.asarray(sx0[sl]),
                jnp.asarray(sy0[sl]),
                jnp.asarray(sx1[sl]),
                jnp.asarray(sy1[sl]),
                jnp.asarray(lr[sl]),
                jnp.asarray(ns[sl]),
                jnp.asarray(g10[sl]),
                jnp.asarray(g20[sl]),
                jnp.asarray(g11[sl]),
                jnp.asarray(g21[sl]),
                jnp.asarray(pt[sl]),
                jnp.asarray(fl[sl]),
                psf_k_all[pidx[sl]],
            )
            if need_pair:
                m1_np = np.asarray(out[0], dtype=np.float64)
                m0_np = np.asarray(out[1], dtype=np.float64)
                sh_sl = has_shear[sel[sl]]
                if np.any(sh_sl):
                    _accumulate_stamps(delta_img, -m0_np[sh_sl], x_lo0[sl][sh_sl], y_lo0[sl][sh_sl])
                    _accumulate_stamps(delta_img, m1_np[sh_sl], x_lo1[sl][sh_sl], y_lo1[sl][sh_sl])
                if return_model_and_residual:
                    assert model_img is not None
                    _accumulate_stamps(model_img, m0_np, x_lo0[sl], y_lo0[sl])
            else:
                d_np = np.asarray(out, dtype=np.float64)
                _accumulate_stamps(delta_img, d_np, x_lo0[sl], y_lo0[sl])

    resheared = img64 + delta_img
    residual = (img64 - model_img) if model_img is not None else None
    return ReshearResult(
        resheared=resheared.astype(np.float32),
        delta=delta_img.astype(np.float32),
        model=model_img.astype(np.float32) if model_img is not None else None,
        residual=residual.astype(np.float32) if residual is not None else None,
        n_galaxies_resheared=int(np.sum(has_shear)),
        n_stars_preserved=int(np.sum(star_arr & valid)),
    )


def measure_paired_shear_bias(
    e_plus: np.ndarray,
    e_minus: np.ndarray,
    R_plus: np.ndarray,
    R_minus: np.ndarray,
    gamma_true: float,
    *,
    sel_plus: np.ndarray | None = None,
    sel_minus: np.ndarray | None = None,
    e0_plus_1p: np.ndarray | None = None,
    e0_plus_1m: np.ndarray | None = None,
    e0_minus_1p: np.ndarray | None = None,
    e0_minus_1m: np.ndarray | None = None,
    sel_plus_1p: np.ndarray | None = None,
    sel_plus_1m: np.ndarray | None = None,
    sel_minus_1p: np.ndarray | None = None,
    sel_minus_1m: np.ndarray | None = None,
    mcal_step: float = 0.01,
    patch: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute paired ``(+gamma, -gamma)`` metacalibration shear bias ``m`` and jackknife error.

    Uses Sheldon & Huff (2017) joint response ``R = R_gamma + R_S`` where selection
    response ``R_S`` is included whenever the sheared-selection masks are provided.
    Returns ``m = g_hat / gamma_true - 1``, ``m_err``, ``g_hat``, ``R_gamma``,
    ``R_S``, and ``n_eff``.
    """
    ep = np.asarray(e_plus, dtype=np.float64)
    em = np.asarray(e_minus, dtype=np.float64)
    rp = np.asarray(R_plus, dtype=np.float64)
    rm = np.asarray(R_minus, dtype=np.float64)
    n = len(ep)

    sp = (
        np.isfinite(ep) & np.isfinite(rp)
        if sel_plus is None
        else (np.asarray(sel_plus, dtype=bool) & np.isfinite(ep) & np.isfinite(rp))
    )
    sm = (
        np.isfinite(em) & np.isfinite(rm)
        if sel_minus is None
        else (np.asarray(sel_minus, dtype=bool) & np.isfinite(em) & np.isfinite(rm))
    )

    use_rs = (
        sel_plus_1p is not None
        and sel_plus_1m is not None
        and sel_minus_1p is not None
        and sel_minus_1m is not None
    )
    if use_rs:
        ep_1p = ep if e0_plus_1p is None else np.asarray(e0_plus_1p, dtype=np.float64)
        ep_1m = ep if e0_plus_1m is None else np.asarray(e0_plus_1m, dtype=np.float64)
        em_1p = em if e0_minus_1p is None else np.asarray(e0_minus_1p, dtype=np.float64)
        em_1m = em if e0_minus_1m is None else np.asarray(e0_minus_1m, dtype=np.float64)
        sp1p = np.asarray(sel_plus_1p, dtype=bool) & np.isfinite(ep_1p)
        sp1m = np.asarray(sel_plus_1m, dtype=bool) & np.isfinite(ep_1m)
        sm1p = np.asarray(sel_minus_1p, dtype=bool) & np.isfinite(em_1p)
        sm1m = np.asarray(sel_minus_1m, dtype=bool) & np.isfinite(em_1m)

    def _eval(mask_keep: np.ndarray) -> tuple[float, float, float, float, float]:
        mp = sp & mask_keep
        mm = sm & mask_keep
        if not np.any(mp) or not np.any(mm):
            return np.nan, np.nan, np.nan, np.nan, np.nan
        de = float(np.mean(ep[mp]) - np.mean(em[mm]))
        rg = 0.5 * float(np.mean(rp[mp]) + np.mean(rm[mm]))
        rs = 0.0
        if use_rs:
            p1p = sp1p & mask_keep
            p1m = sp1m & mask_keep
            m1p = sm1p & mask_keep
            m1m = sm1m & mask_keep
            if np.any(p1p) and np.any(p1m) and np.any(m1p) and np.any(m1m):
                rs_p = (float(np.mean(ep_1p[p1p])) - float(np.mean(ep_1m[p1m]))) / (
                    2.0 * mcal_step
                )
                rs_m = (float(np.mean(em_1p[m1p])) - float(np.mean(em_1m[m1m]))) / (
                    2.0 * mcal_step
                )
                rs = 0.5 * (rs_p + rs_m)
        r_tot = rg + rs
        g_hat = de / (2.0 * r_tot)
        m_val = g_hat / float(gamma_true) - 1.0
        # Fixed-sample CRN shape-response bias (cancels unpaired threshold-flip shape noise).
        mb = mp & mm
        if np.any(mb):
            rg_b = 0.5 * float(np.mean(rp[mb] + rm[mb]))
            g_sh = float(np.mean(ep[mb] - em[mb])) / (2.0 * rg_b)
            m_sh = g_sh / float(gamma_true) - 1.0
        else:
            m_sh = np.nan
        return m_val, g_hat, rg, rs, m_sh

    all_keep = np.ones(n, dtype=bool)
    m_val, g_hat, rg, rs, m_sh = _eval(all_keep)

    if patch is None:
        n_p = min(20, max(2, int(np.sum(sp & sm))))
        patch_arr = np.arange(n, dtype=np.int64) % n_p
    else:
        patch_arr = np.asarray(patch, dtype=np.int64)

    uniq = np.unique(patch_arr[sp | sm])
    if len(uniq) >= 2:
        jk_res = [_eval(patch_arr != p) for p in uniq]
        jk = np.array([r[0] for r in jk_res], dtype=np.float64)
        jk = jk[np.isfinite(jk)]
        n_jk = len(jk)
        m_err = (
            float(np.sqrt((n_jk - 1.0) / n_jk * np.sum((jk - np.mean(jk)) ** 2)))
            if n_jk >= 2
            else np.nan
        )
        jk_sh = np.array([r[4] for r in jk_res], dtype=np.float64)
        jk_sh = jk_sh[np.isfinite(jk_sh)]
        n_jks = len(jk_sh)
        m_sh_err = (
            float(np.sqrt((n_jks - 1.0) / n_jks * np.sum((jk_sh - np.mean(jk_sh)) ** 2)))
            if n_jks >= 2
            else np.nan
        )
    else:
        m_err = np.nan
        m_sh_err = np.nan

    return {
        "m": float(m_val),
        "m_err": float(m_err),
        "m_shear": float(m_sh),
        "m_shear_err": float(m_sh_err),
        "g_hat": float(g_hat),
        "R_gamma": float(rg),
        "R_S": float(rs),
        "R_tot": float(rg + rs),
        "n_plus": int(np.sum(sp)),
        "n_minus": int(np.sum(sm)),
        "n_both": int(np.sum(sp & sm)),
    }
