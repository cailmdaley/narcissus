"""Correlated lognormal matter shells on the sphere.

Turns the angular power spectra of a set of matter shells, `shell_cls[i, j, ell]`, and
explicit white noise (`latents`) into full-sky maps of the matter overdensity `delta`
in each shell: correlated between shells as the spectra say, and lognormal in their
one-point statistics, as in GLASS. A realisation is a pure function of the spectra and
the noise, differentiable with respect to both.

The pipeline is four steps, each a public function:

1. `solve_gaussian_spectra` finds the Gaussian spectra whose lognormal transform
   reproduces the targets (Gauss-Newton on Gauss-Legendre Legendre transforms, with
   implicit differentiation).
2. `correlate_latents` turns white noise into correlated Gaussian `alm`, with a banded
   conditional sampler (`ncorr`) or the full Cholesky factor.
3. `gaussian_alms_to_lognormal_shells` synthesises each shell and exponentiates it.
4. `lognormal_shells` composes the three.

`white_noise_latents` draws the latents from a JAX key. Conventions: `alm` in HEALPix
m-major triangular packing, maps in HEALPix RING order or on a Gauss-Legendre grid
(`sht.gl_shape`), the shifted lognormal `delta = lambda (exp(g - var_g / 2) - 1)`.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from functools import lru_cache, partial
import math
from typing import Literal

import ducc0
import jax
import jax.numpy as jnp
from jaxbind import get_linear_call, load_kwargs
import numpy as np

from . import _gpu_sht, sht

__all__ = [
    "CORRELATION_FLOOR",
    "lognormal_shells",
    "iter_lognormal_shells",
    "white_noise_latents",
    "solve_gaussian_spectra",
    "solve_gaussian_spectrum",
    "gaussian_to_lognormal_spectra",
    "gaussian_to_lognormal_spectrum",
    "ensure_positive_definite",
    "correlate_latents",
    "iternorm_weights",
    "gaussian_alms_to_lognormal_shells",
    "cl2var",
    "cl2corr",
    "corr2cl",
    "batched_cholesky",
]

# Smallest eigenvalue allowed in the shells' Gaussian correlation matrix.
# @sc [decision:lightcone_engine.matter_field_model]
CORRELATION_FLOOR = 0.01


def lognormal_shells(
    shell_cls: jax.Array,
    latents: jax.Array,
    nside: int | None = None,
    *,
    shifts: float | jax.Array = 1.0,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool = True,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    nthreads: int = 1,
    sht_backend: str = "ducc0",
) -> jax.Array:
    """Generate correlated lognormal matter shells from target spectra and white noise.

    Solves the Gaussian spectra, correlates the latents, synthesises and exponentiates
    each shell. Differentiable with respect to `shell_cls`, `shifts` and `latents`.

    Parameters
    ----------
    shell_cls
        Symmetric target spectra of the lognormal shells, shape `(S, S, nl)`.
    latents
        Standard-normal white noise, shape `(S, (gen_lmax + 1)**2)`, in the packing of
        `white_noise_latents`.
    nside
        HEALPix resolution, required for `grid="healpix"`.
    shifts
        Lognormal shift `lambda`, scalar or `(S,)`.
    lmax
        Output band limit (default `nl - 1`).
    gen_lmax
        Band limit of the Gaussian field (default `lmax`; `shell_cls` must reach it).
        Above `lmax`, `exp(g)` is evaluated without aliasing and band-limited to `lmax`
        (see `gaussian_alms_to_lognormal_shells`).
    ncorr
        Largest shell lag correlated at high multipoles; `None` correlates all shells.
    ncorr_full_below_ell
        Below this multipole all shell pairs are solved and correlated with the full
        `(S, S)` Cholesky factor even when `ncorr` is set (default 0). Distant shells are
        anticorrelated on large scales; 50 keeps that.
    pad, cltol, maxiter, fix_monopole
        Settings of the Gaussian-spectrum solver (`solve_gaussian_spectra`), which runs
        in `float64` when `jax_enable_x64` is on.
    grid
        `"healpix"` or `"GL"` (Gauss-Legendre).
    gl_oversample
        Ring oversampling of the Gauss-Legendre grid, `>= 1`.
    dtype
        Real dtype of the maps (default: that of `latents`).
    nthreads
        Threads for the transforms and the solver.
    sht_backend
        `"ducc0"`, or `"shtns"` to run the Gauss-Legendre syntheses with SHTns (on a GPU
        when SHTns was built with CUDA; see `sht.alm2map_gl`).

    Returns
    -------
    jax.Array
        Overdensity maps, `(S, 12 * nside**2)` for HEALPix or `(S, ntheta, nphi)` for GL.
    """
    shell_cls = jnp.asarray(shell_cls)
    latents = jnp.asarray(latents)
    lmax_eff = shell_cls.shape[-1] - 1 if lmax is None else int(lmax)
    gen_lmax_eff = lmax_eff if gen_lmax is None else int(gen_lmax)
    solve_dtype = jnp.float64 if jax.config.jax_enable_x64 else shell_cls.dtype
    gls = solve_gaussian_spectra(
        shell_cls[:, :, : gen_lmax_eff + 1].astype(solve_dtype),
        shifts=shifts,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        pad=pad,
        cltol=cltol,
        maxiter=maxiter,
        fix_monopole=fix_monopole,
        nthreads=nthreads,
    )
    target_dtype = sht._real_dtype(latents.dtype) if dtype is None else jnp.dtype(dtype)
    alms = correlate_latents(
        gls,
        latents.astype(target_dtype),
        lmax=gen_lmax_eff,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
    )
    variances = cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T).astype(target_dtype)
    return gaussian_alms_to_lognormal_shells(
        alms,
        variances,
        nside,
        lmax=lmax_eff,
        shifts=shifts,
        grid=grid,
        gl_oversample=gl_oversample,
        nthreads=nthreads,
        sht_backend=sht_backend,
    )


def white_noise_latents(
    key: jax.Array,
    lmax: int,
    shape: tuple[int, ...] = (),
    *,
    dtype=jnp.float64,
    generator: str = "philox",
) -> jax.Array:
    """Draw standard-normal harmonic latents of shape `(*shape, (lmax + 1)**2)`.

    The latents are packed in the isometric real ordering of `sht.real_to_complex_alm`
    and are the white noise `lognormal_shells` and `correlate_latents` expect.
    Not differentiable (the output does not depend continuously on anything).

    Parameters
    ----------
    key
        Any JAX PRNG key.
    lmax
        Band limit.
    shape
        Leading shape, e.g. `(n_shells,)`.
    dtype
        Real dtype of the draw, which is made directly in it.
    generator
        `"philox"` (default): four words drawn from `key` seed XLA's counter-based
        `RngBitGenerator` (`impl="rbg"`), one call per row, 3 to 8 times faster than
        threefry on a 32-core CPU; under `jax.vmap` over keys it differs from unbatched
        draws. `"threefry"`: `jax.random.normal(key, ...)`, JAX's default generator, whose
        bits JAX keeps stable for a key; it reproduces skies drawn with `jax.random.normal`.
        Both give the same draws on a CPU and an A100 up to rounding in the normal
        transform (3e-15 in `float64`), and across JAX 0.10.2 and 0.12.1 up to 1e-12.
    """
    n_real = (int(lmax) + 1) ** 2
    shape = tuple(shape)
    if generator == "threefry":
        return jax.random.normal(key, shape + (n_real,), dtype=dtype)
    if generator != "philox":
        raise ValueError(f"generator must be 'philox' or 'threefry', got {generator!r}")
    fast_key = jax.random.wrap_key_data(jax.random.bits(key, (4,), jnp.uint32), impl="rbg")
    n_rows = math.prod(shape)
    if n_rows == 1 or n_rows > 64:
        return jax.random.normal(fast_key, shape + (n_real,), dtype=dtype)
    # One generator call per row runs the rows in parallel: 2 to 3 times faster than one call.
    keys = jax.random.split(fast_key, n_rows)
    rows = [jax.random.normal(keys[i], (n_real,), dtype=dtype) for i in range(n_rows)]
    return jnp.stack(rows).reshape(shape + (n_real,))


# @sc [decision:lightcone_engine.matter_field_model]
def solve_gaussian_spectra(
    shell_cls: jax.Array | np.ndarray,
    shifts: float | jax.Array | np.ndarray = 1.0,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool = True,
    nthreads: int = 1,
    device: str = "auto",
) -> jax.Array:
    """Solve for the symmetric matrix of Gaussian shell spectra.

    Solves each shell pair `(i, j)` with `i - j <= ncorr` (all pairs when `ncorr` is
    `None`) over all multipoles, with `solve_gaussian_spectrum`, and zeroes pairs beyond
    `ncorr`. When `ncorr_full_below_ell > 0` and `ncorr` truncates, the distant pairs are
    solved below `ncorr_full_below_ell`, so the low-multipole full Cholesky keeps their
    (negative) correlations. Called eagerly, uses equator-symmetric batched Gauss-Legendre
    BLAS/cuBLAS DGEMM on CPU or GPU (`device="auto"`). Differentiable with respect to
    `shell_cls` and `shifts`.

    Parameters
    ----------
    shell_cls
        Symmetric target spectra, shape `(S, S, nl)`.
    shifts
        Lognormal shift of each shell, scalar or `(S,)`.
    ncorr, ncorr_full_below_ell
        Banding of the shell correlations, as in `lognormal_shells`.
    pad, cltol, maxiter, fix_monopole, nthreads
        Settings of `solve_gaussian_spectrum`.
    device
        `"auto"` (GPU cuBLAS when CUDA is available, else CPU BLAS), `"cpu"`, or `"gpu"`.

    Returns
    -------
    jax.Array
        Symmetric Gaussian spectra, shape `(S, S, nl)`.
    """
    shell_cls = jnp.asarray(shell_cls)
    n_shells, _, n_ell = shell_cls.shape
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=shell_cls.dtype), (n_shells,))
    if pad is None:
        pad = 2 * n_ell
    l_cut = max(0, min(int(ncorr_full_below_ell), n_ell))
    max_lag = n_shells - 1 if ncorr is None or l_cut >= n_ell else min(int(ncorr), n_shells - 1)
    tasks = [
        (i, j, n_ell if i - j <= max_lag else l_cut)
        for i in range(n_shells)
        for j in range(i + 1)
        if i - j <= max_lag or l_cut > 0
    ]

    def _solve(cl, shift_prod, n, threads):
        return _solve_single_cl_core(
            cl, shift_prod, int(pad) if n == n_ell else 2 * n,
            float(cltol), int(maxiter), bool(fix_monopole), threads,
        )

    is_traced = isinstance(shell_cls, jax.core.Tracer) or isinstance(shifts_arr, jax.core.Tracer)
    if not is_traced:
        resolved_dev = _gpu_sht.resolve_device(device)
        cls_np = np.asarray(shell_cls, dtype=np.float64)
        shifts_np = np.asarray(shifts_arr, dtype=np.float64)
        tasks = [t for t in tasks if np.any(cls_np[t[0], t[1], : t[2]] != 0.0)]
        gls_np = np.zeros(cls_np.shape, dtype=np.float64)
        for n in sorted({t[2] for t in tasks}):
            group = [(i, j) for i, j, m in tasks if m == n]
            pad_n = int(pad) if n == n_ell else 2 * n
            cls_p = np.stack([cls_np[i, j, :n] for i, j in group], axis=0)
            sp_p = np.array([shifts_np[i] * shifts_np[j] for i, j in group], dtype=np.float64)
            if resolved_dev == "gpu":
                gls_p = _solve_batched_gpu(
                    cls_p, sp_p, pad_n, float(cltol), int(maxiter), bool(fix_monopole)
                )
            else:
                gls_p = _solve_batched_cpu(
                    cls_p, sp_p, pad_n, float(cltol), int(maxiter), bool(fix_monopole), int(nthreads)
                )
            for idx_p, (i, j) in enumerate(group):
                gls_np[i, j, :n] = gls_p[idx_p]
                gls_np[j, i, :n] = gls_p[idx_p]
        return jnp.asarray(gls_np, dtype=shell_cls.dtype)

    # Traced: one jax.lax.map per group of equal length, so the solver compiles once per group.
    gls = jnp.zeros_like(shell_cls)
    for n in sorted({t[2] for t in tasks}):
        ii = np.asarray([t[0] for t in tasks if t[2] == n], dtype=np.int32)
        jj = np.asarray([t[1] for t in tasks if t[2] == n], dtype=np.int32)
        gl = jax.lax.map(
            lambda pair: _solve(pair[0], pair[1], n, int(nthreads)),
            (shell_cls[ii, jj, :n], shifts_arr[ii] * shifts_arr[jj]),
        )
        gls = gls.at[ii, jj, :n].set(gl).at[jj, ii, :n].set(gl)
    return gls


def solve_gaussian_spectrum(
    cl: jax.Array,
    shift1: float | jax.Array = 1.0,
    shift2: float | jax.Array | None = None,
    *,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Solve for the Gaussian spectrum whose lognormal transform reproduces `cl`.

    Gauss-Newton iteration with a backtracking line search, as `glass.grf.solve`: the
    lognormal spectrum of a Gaussian spectrum `G` is `L^-1(lambda1 lambda2 expm1(L G))`,
    with `L` the Legendre transform to the correlation function on a Gauss-Legendre
    grid padded by `pad` multipoles. Differentiable with respect to `cl`, `shift1` and
    `shift2` (forward and reverse mode) by implicit differentiation: a derivative solves
    one symmetric positive-definite linear system instead of unrolling the iterations.

    Parameters
    ----------
    cl
        Target lognormal spectrum, shape `(nl,)`.
    shift1, shift2
        Lognormal shifts of the two fields (`shift2` defaults to `shift1`).
    pad
        Extra multipoles in the Legendre transforms (default `2 nl`).
    cltol
        Relative tolerance on the reproduced spectrum.
    maxiter
        Most Gauss-Newton steps.
    fix_monopole
        Hold the monopole at zero (default `True`).
    nthreads
        Threads for the Legendre transforms.

    Returns
    -------
    jax.Array
        Gaussian spectrum, shape `(nl,)`.
    """
    cl = jnp.asarray(cl)
    n = cl.shape[0]
    pad = 2 * n if pad is None else pad
    shift2 = shift1 if shift2 is None else shift2
    shift_prod = jnp.asarray(shift1, dtype=cl.dtype) * jnp.asarray(shift2, dtype=cl.dtype)
    fix_monopole = True if fix_monopole is None else fix_monopole
    return _solve_single_cl_core(
        cl, shift_prod, int(pad), float(cltol), int(maxiter), bool(fix_monopole), int(nthreads)
    )


def gaussian_to_lognormal_spectrum(
    gl: jax.Array,
    shift1: float | jax.Array = 1.0,
    shift2: float | jax.Array | None = None,
    *,
    pad: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Lognormal spectrum realised by the Gaussian spectrum `gl`, the forward map of the solver.

    Computes `L^-1(shift1 shift2 expm1(L gl))` with the padded Gauss-Legendre transforms
    of `solve_gaussian_spectrum`. Differentiable.

    Parameters
    ----------
    gl
        Gaussian spectrum, shape `(nl,)`.
    shift1, shift2
        Lognormal shifts (`shift2` defaults to `shift1`).
    pad, nthreads
        As in `solve_gaussian_spectrum`.

    Returns
    -------
    jax.Array
        Lognormal spectrum, shape `(nl,)`.
    """
    gl = jnp.asarray(gl)
    n = gl.shape[0]
    pad = 2 * n if pad is None else pad
    shift2 = shift1 if shift2 is None else shift2
    shift_prod = jnp.asarray(shift1, dtype=gl.dtype) * jnp.asarray(shift2, dtype=gl.dtype)
    gt = cl2corr(jnp.pad(gl, (0, int(pad))), nthreads=int(nthreads))
    return corr2cl(shift_prod * jnp.expm1(gt), nthreads=int(nthreads))[:n]


def gaussian_to_lognormal_spectra(
    gls: jax.Array | np.ndarray,
    shifts: float | jax.Array | np.ndarray = 1.0,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    nthreads: int = 1,
    device: str = "auto",
) -> jax.Array:
    """Realised lognormal spectra `(S, S, nl)` of a symmetric matrix of Gaussian spectra `gls`.

    Vectorized matrix counterpart to `gaussian_to_lognormal_spectrum`, using the
    equator-symmetric batched Gauss-Legendre forward/backward transform on CPU or GPU
    when called eagerly and `jax.lax.map` when traced.
    """
    gls = jnp.asarray(gls)
    n_shells, _, n_ell = gls.shape
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=gls.dtype), (n_shells,))
    if pad is None:
        pad = 2 * n_ell
    l_cut = max(0, min(int(ncorr_full_below_ell), n_ell))
    max_lag = n_shells - 1 if ncorr is None or l_cut >= n_ell else min(int(ncorr), n_shells - 1)
    tasks = [
        (i, j, n_ell if i - j <= max_lag else l_cut)
        for i in range(n_shells)
        for j in range(i + 1)
        if i - j <= max_lag or l_cut > 0
    ]

    is_traced = isinstance(gls, jax.core.Tracer) or isinstance(shifts_arr, jax.core.Tracer)
    if not is_traced:
        resolved_dev = _gpu_sht.resolve_device(device)
        gls_np = np.asarray(gls, dtype=np.float64)
        shifts_np = np.asarray(shifts_arr, dtype=np.float64)
        tasks = [t for t in tasks if np.any(gls_np[t[0], t[1], : t[2]] != 0.0)]
        cls_np = np.zeros(gls_np.shape, dtype=np.float64)
        for n in sorted({t[2] for t in tasks}):
            group = [(i, j) for i, j, m in tasks if m == n]
            pad_n = int(pad) if n == n_ell else 2 * n
            g_p = np.stack([gls_np[i, j, :n] for i, j in group], axis=0)
            sp_p = np.array([shifts_np[i] * shifts_np[j] for i, j in group], dtype=np.float64)
            if resolved_dev == "gpu":
                Fe, Fo, BeT, BoT = _gpu_half_basis(n, n + pad_n)
                c_p = _forward_lognormal_gpu(g_p, sp_p, Fe, Fo, BeT, BoT)
            else:
                Fe, Fo, BeT, BoT = _cpu_half_basis(n, n + pad_n)
                c_p = _forward_lognormal_cpu(g_p, sp_p, Fe, Fo, BeT, BoT)
            for idx_p, (i, j) in enumerate(group):
                cls_np[i, j, :n] = c_p[idx_p]
                cls_np[j, i, :n] = c_p[idx_p]
        return jnp.asarray(cls_np, dtype=gls.dtype)

    out = jnp.zeros_like(gls)
    for n in sorted({t[2] for t in tasks}):
        ii = np.asarray([t[0] for t in tasks if t[2] == n], dtype=np.int32)
        jj = np.asarray([t[1] for t in tasks if t[2] == n], dtype=np.int32)
        pad_n = int(pad) if n == n_ell else 2 * n
        cl_g = jax.lax.map(
            lambda pair, _pad=pad_n: gaussian_to_lognormal_spectrum(
                pair[0], pair[1], 1.0, pad=_pad, nthreads=int(nthreads)
            ),
            (gls[ii, jj, :n], shifts_arr[ii] * shifts_arr[jj]),
        )
        out = out.at[ii, jj, :n].set(cl_g).at[jj, ii, :n].set(cl_g)
    return out


def ensure_positive_definite(
    gls: jax.Array | np.ndarray,
    *,
    floor: float = CORRELATION_FLOOR,
    method: Literal["shrink", "clip"] = "shrink",
    rtol: float | None = None,
    nthreads: int = 1,
    device: str = "auto",
) -> tuple[jax.Array, jax.Array]:
    """Regularise shell Gaussian spectra `(S, S, nl)` to be positive semi-definite at every multipole.

    Two modes are supported:

    - `method="shrink"` (default): at each multipole where the smallest eigenvalue of the
      correlation matrix falls below `floor`, scales every off-diagonal cross-spectrum by
      the single factor raising that eigenvalue to `floor`; auto-spectra never change.
    - `method="clip"`: eigendecomposes `gls[:, :, ell]` at each multipole and clips
      eigenvalues below `rtol * max_eig` (default `rtol = S * eps`, matching
      `glass.regularized_spectra(method="clip", rtol=rtol)`), then reconstructs
      `V diag(w_clipped) V^T`.

    Differentiable with respect to `gls`.

    Parameters
    ----------
    gls
        Symmetric Gaussian spectra, shape `(S, S, nl)`.
    floor
        Smallest correlation eigenvalue allowed for `method="shrink"`.
    method
        `"shrink"` (default) or `"clip"`.
    rtol
        Relative eigenvalue floor for `method="clip"` (`None` defaults to `S * eps`).
    nthreads
        CPU threads for parallel multipole eigendecomposition when called eagerly on CPU.
    device
        `"auto"`, `"cpu"`, or `"gpu"`.

    Returns
    -------
    gls_pd
        Regularised spectra, shape `(S, S, nl)`.
    factor
        Per-multipole cross-spectrum shrink factor in `(0, 1]` for `method="shrink"`, or
        `1.0` where no eigenvalues were clipped (`min_orig_eig / max_eig` otherwise) for
        `method="clip"`, shape `(nl,)`.
    """
    if method not in ("shrink", "clip"):
        raise ValueError(f"method must be 'shrink' or 'clip', got {method!r}")
    gls = jnp.asarray(gls)
    dtype = gls.dtype
    n_shells, _, nl = gls.shape
    is_traced = isinstance(gls, jax.core.Tracer)
    resolved_dev = "cpu" if is_traced else _gpu_sht.resolve_device(device)

    if method == "clip":
        if not is_traced:
            g_np = np.moveaxis(np.asarray(gls, dtype=np.float64), -1, 0).copy()
            g_np = 0.5 * (g_np + np.swapaxes(g_np, -1, -2))
            rtol_val = float(n_shells * np.finfo(np.float64).eps if rtol is None else rtol)
            out_np = np.empty_like(g_np)
            fac_np = np.ones(nl, dtype=np.float64)

            def _clip_chunk(bounds):
                lo, hi = bounds
                w, v = np.linalg.eigh(g_np[lo:hi])
                w_max = np.max(w, axis=-1, keepdims=True)
                thresh = np.maximum(rtol_val * w_max, 0.0)
                w_min = w[:, 0]
                w_max_1d = w_max[:, 0]
                clipped = (w_max_1d > 0.0) & (w_min < thresh[:, 0])
                fac_np[lo:hi] = np.where(
                    clipped,
                    np.clip(w_min / np.where(w_max_1d > 0.0, w_max_1d, 1.0), -1.0, 1.0),
                    1.0,
                )
                w_pos = np.where(w_max > 0.0, np.maximum(w, thresh), 0.0)
                out_np[lo:hi] = np.matmul(v * w_pos[:, None, :], np.swapaxes(v, -1, -2))

            nt = max(1, int(nthreads))
            if nt > 1 and nl >= 64:
                chunk = max(32, (nl + nt - 1) // nt)
                ranges = [(i, min(i + chunk, nl)) for i in range(0, nl, chunk)]
                with _single_thread_blas(), ThreadPoolExecutor(max_workers=min(nt, len(ranges))) as pool:
                    list(pool.map(_clip_chunk, ranges))
            else:
                _clip_chunk((0, nl))
            return jnp.asarray(np.moveaxis(out_np, 0, -1), dtype=dtype), jnp.asarray(fac_np, dtype=dtype)

        g = jnp.moveaxis(gls, -1, 0)
        g = 0.5 * (g + jnp.swapaxes(g, -1, -2))
        active_ell = jnp.any(g != 0.0, axis=(-2, -1))
        # Distinct positive diagonal on zero slices prevents degenerate-eigenvalue NaNs in eigh VJP.
        guard = jnp.diag(jnp.arange(1, n_shells + 1, dtype=dtype))[None, :, :]
        g_safe = jnp.where(active_ell[:, None, None], g, guard)
        w, v = jnp.linalg.eigh(g_safe)
        rtol_val = float(n_shells * np.finfo(np.dtype(dtype)).eps if rtol is None else rtol)
        w_max = jnp.max(w, axis=-1, keepdims=True)
        thresh = jnp.maximum(jnp.asarray(rtol_val, dtype=dtype) * w_max, 0.0)
        w_pos = jnp.where(active_ell[:, None] & (w_max > 0.0), jnp.maximum(w, thresh), 0.0)
        g_pd = jnp.matmul(v * w_pos[:, None, :], jnp.swapaxes(v, -1, -2))
        g_pd = jnp.where(active_ell[:, None, None], g_pd, 0.0)
        w_min = w[:, 0]
        w_max_1d = w_max[:, 0]
        clipped = active_ell & (w_max_1d > 0.0) & (w_min < thresh[:, 0])
        factor = jnp.where(
            clipped,
            jnp.clip(w_min / jnp.where(w_max_1d > 0.0, w_max_1d, 1.0), -1.0, 1.0),
            jnp.ones(nl, dtype=dtype),
        )
        return jnp.moveaxis(g_pd, 0, -1), factor

    # method == "shrink"
    if not is_traced:
        g_np = np.moveaxis(np.asarray(gls, dtype=np.float64), -1, 0)
        diag = np.diagonal(g_np, axis1=-2, axis2=-1)
        active = diag > 0.0
        scale = np.sqrt(np.where(active, diag, 1.0))
        eye = np.eye(n_shells, dtype=np.float64)[None, :, :]
        active2d = active[:, :, None] & active[:, None, :]
        corr = np.where(active2d, g_np / (scale[:, :, None] * scale[:, None, :]), 0.0)
        corr += np.where(active[:, :, None], 0.0, eye)
        corr = 0.5 * (corr + np.swapaxes(corr, -1, -2))

        smallest = np.empty(nl, dtype=np.float64)
        nt = max(1, int(nthreads))
        if nt > 1 and nl >= 64:
            chunk = max(32, (nl + nt - 1) // nt)
            ranges = [(i, min(i + chunk, nl)) for i in range(0, nl, chunk)]

            def _eig_chunk(bounds):
                lo, hi = bounds
                smallest[lo:hi] = np.linalg.eigvalsh(corr[lo:hi])[:, 0]

            with _single_thread_blas(), ThreadPoolExecutor(max_workers=min(nt, len(ranges))) as pool:
                list(pool.map(_eig_chunk, ranges))
        else:
            smallest[:] = np.linalg.eigvalsh(corr)[:, 0]

        floor_f = float(floor)
        need = smallest < floor_f
        denom = np.maximum(1.0 - np.minimum(smallest, 1.0 - 1e-6), 1e-6)
        factor_np = np.where(need, (1.0 - floor_f) / denom, 1.0)
        off_diag = 1.0 - eye
        mult = eye + off_diag * factor_np[:, None, None]
        return jnp.asarray(np.moveaxis(g_np * mult, 0, -1), dtype=dtype), jnp.asarray(factor_np, dtype=dtype)

    g = jnp.moveaxis(gls, -1, 0)  # (nl, S, S)
    diag = jnp.diagonal(g, axis1=-2, axis2=-1)  # (nl, S)
    active = diag > 0.0
    scale = jnp.sqrt(jnp.where(active, diag, 1.0))
    eye = jnp.eye(n_shells, dtype=dtype)[None, :, :]
    active2d = active[:, :, None] & active[:, None, :]
    corr = jnp.where(active2d, g / (scale[:, :, None] * scale[:, None, :]), 0.0)
    corr = corr + jnp.where(active[:, :, None], 0.0, eye)
    corr = 0.5 * (corr + jnp.swapaxes(corr, -1, -2))

    smallest = jnp.linalg.eigvalsh(corr)[:, 0]  # (nl,)
    floor_j = jnp.asarray(floor, dtype=dtype)
    need = smallest < floor_j
    denom = jnp.maximum(1.0 - jnp.minimum(smallest, 1.0 - 1e-6), 1e-6)
    factor = jnp.where(need, (1.0 - floor_j) / denom, jnp.ones_like(smallest))

    off_diag = 1.0 - jnp.eye(n_shells, dtype=dtype)[None, :, :]
    mult = jnp.eye(n_shells, dtype=dtype)[None, :, :] + off_diag * factor[:, None, None]
    return jnp.moveaxis(g * mult, 0, -1), factor


def correlate_latents(
    gls: jax.Array,
    latents: jax.Array,
    lmax: int | None = None,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
) -> jax.Array:
    """Correlate white noise across shells into Gaussian `alm` with spectra `gls`.

    With `ncorr` set, shell `i` depends on shells `i - ncorr .. i` through the banded
    conditional weights of `iternorm_weights` (as `glass.generate`); with `ncorr=None`,
    on all earlier shells through the Cholesky factor of `gls`. When `ncorr_full_below_ell
    > 0`, multipoles below it use the full Cholesky factor. The weights are computed in
    `gls.dtype`; the output keeps the precision of `latents`. Differentiable with respect
    to `gls` and `latents`.

    Parameters
    ----------
    gls
        Symmetric Gaussian spectra, shape `(S, S, nl)`.
    latents
        Standard-normal white noise, shape `(S, (lmax + 1)**2)`.
    lmax
        Band limit (default `nl - 1`).
    ncorr, ncorr_full_below_ell
        Banding of the shell correlations, as in `lognormal_shells`.

    Returns
    -------
    jax.Array
        Complex Gaussian `alm`, shape `(S, nalm)`, `complex64` for `float32` latents.
    """
    gls = jnp.asarray(gls)
    latents = jnp.asarray(latents)
    rdtype = sht._real_dtype(latents.dtype)
    n_shells, _, nl = gls.shape
    lmax = nl - 1 if lmax is None else lmax
    gls_use = gls[:, :, : lmax + 1]
    u = sht.real_to_complex_alm(latents, lmax)  # (S, nalm)
    u_list = [x[0] for x in jnp.split(u, n_shells, axis=0)]
    ell, _ = sht.alm_ell_m(lmax)
    ell_j = jnp.asarray(ell)
    l_cut = max(0, min(int(ncorr_full_below_ell), lmax + 1))

    if ncorr is None or ncorr >= n_shells - 1 or l_cut >= lmax + 1:
        chol = _safe_cholesky_per_ell(gls_use).astype(rdtype)  # (lmax+1, S, S)
        alms = []
        for i in range(n_shells):
            acc = u_list[0] * chol[ell_j, i, 0]
            for j in range(1, i + 1):
                acc = acc + u_list[j] * chol[ell_j, i, j]
            alms.append(acc)
        return jnp.stack(alms, axis=0)

    if l_cut == 0:
        weights = iternorm_weights(gls_use, int(ncorr))
        alms = []
        for i in range(n_shells):
            w_i = weights[i].astype(rdtype)  # (lmax+1, n_used)
            n_used = w_i.shape[-1]
            j0 = i - n_used + 1
            acc = u_list[j0] * w_i[ell_j, 0]
            for r in range(1, n_used):
                acc = acc + u_list[j0 + r] * w_i[ell_j, r]
            alms.append(acc)
        return jnp.stack(alms, axis=0)

    # Hybrid: full (S, S) Cholesky for ell < l_cut, banded iternorm for ell >= l_cut.
    weights_hi = iternorm_weights(gls_use[:, :, l_cut:], int(ncorr))
    alms_list = []
    for i in range(n_shells):
        w_hi = weights_hi[i].astype(rdtype)
        n_used = w_hi.shape[-1]
        w_i = jnp.concatenate([jnp.zeros((l_cut, n_used), dtype=rdtype), w_hi], axis=0)
        j0 = i - n_used + 1
        acc = u_list[j0] * w_i[ell_j, 0]
        for r in range(1, n_used):
            acc = acc + u_list[j0 + r] * w_i[ell_j, r]
        alms_list.append(acc)
    alms = jnp.stack(alms_list, axis=0)

    low_idx = np.flatnonzero(ell < l_cut)
    ell_low = jnp.asarray(ell[low_idx])
    chol_low = _safe_cholesky_per_ell(gls_use[:, :, :l_cut]).astype(rdtype)  # (l_cut, S, S)
    u_low = u[:, low_idx]  # (S, n_low)
    alms_low = jax.vmap(lambda ek, uk: chol_low[ek] @ uk, in_axes=(0, 1), out_axes=1)(ell_low, u_low)
    return alms.at[:, low_idx].set(alms_low)


def iternorm_weights(gls: jax.Array, ncorr: int) -> list[jax.Array]:
    """Banded conditional-Gaussian weights matching `glass.fields.iternorm`.

    Differentiable with respect to `gls`.

    Parameters
    ----------
    gls
        Symmetric Gaussian spectra, shape `(S, S, nl)`.
    ncorr
        Largest shell lag.

    Returns
    -------
    list of jax.Array
        Entry `i` has shape `(nl, min(i, ncorr) + 1)`, ordered from the oldest correlated
        white noise `i - min(i, ncorr)` to the current one `i`.
    """
    n_shells, _, nl = gls.shape
    dtype = gls.dtype
    k = int(ncorr)
    m = jnp.zeros((nl, k, k), dtype=dtype)
    a = jnp.zeros((nl, k), dtype=dtype)
    s = jnp.ones((nl,), dtype=dtype)
    weights: list[jax.Array] = []

    for i in range(n_shells):
        if i > 0:
            atm = a[:, None, :] @ m  # (nl, 1, k)
            m_pad = jnp.concatenate([m, jnp.zeros((nl, m.shape[-2], 1), dtype=dtype)], axis=-1)
            u = jnp.where(s > 0.0, jnp.ones((nl,), dtype=dtype), jnp.zeros((nl,), dtype=dtype))
            r = jnp.concatenate([-atm, u[:, None, None]], axis=-1)
            s_safe = jnp.where(s > 0.0, s, jnp.ones((nl,), dtype=dtype))
            r = r / s_safe[:, None, None]
            m = jnp.concatenate([m_pad, r], axis=-2)
            m = m[:, m.shape[-2] - k :, m.shape[-1] - k :]

        # Correlation vector ordered oldest -> newest (lags k..1).
        c_cols = []
        for lag in range(k, 0, -1):
            j = i - lag
            c_cols.append(gls[i, j] if j >= 0 else jnp.zeros((nl,), dtype=dtype))
        c = jnp.stack(c_cols, axis=-1) if k > 0 else jnp.zeros((nl, 0), dtype=dtype)

        a = (m @ c[:, :, None])[:, :, 0]
        s_sq = gls[i, i] - jnp.sum(a * a, axis=-1)
        s_pos = s_sq > 0.0
        s = jnp.where(s_pos, jnp.sqrt(jnp.where(s_pos, s_sq, 1.0)), 0.0)

        w_full = jnp.concatenate([a, s[:, None]], axis=-1)  # (nl, k + 1)
        n_used = min(i, k) + 1
        weights.append(w_full[:, (k + 1) - n_used :])

    return weights


# @sc [decision:lightcone_engine.lognormal_oversampling,label:invariant] lognormal-gl-oversampling-bandlimit
# When gen_lmax > lmax, exponentiation runs on a GL grid with 2*ntheta - 1 >= 2*gen_lmax + lmax before band-limiting back to lmax.
def gaussian_alms_to_lognormal_shells(
    alms: jax.Array,
    variances: jax.Array,
    nside: int | None = None,
    *,
    lmax: int | None = None,
    shifts: float | jax.Array | np.ndarray = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    nthreads: int = 1,
    sht_backend: str = "ducc0",
) -> jax.Array:
    """Synthesise Gaussian `alm` to maps and apply the lognormal transform.

    Shell `i` is `shifts[i] * expm1(g_i - variances[i] / 2)` with `g_i` the synthesis of
    `alms[i]`. When the `alms` reach a band limit `gen_lmax` above `lmax`, `g_i` is
    synthesised on a Gauss-Legendre grid with `2 ntheta - 1 >= 2 gen_lmax + lmax`, so the
    products in the exponential do not alias onto `ell <= lmax`, the transform is applied
    there, the harmonics up to `lmax` are kept (exact `sht.map2alm_gl`), and they are
    synthesised onto the output grid. Differentiable with respect to `alms`, `variances`
    and `shifts`.

    Parameters
    ----------
    alms
        Correlated Gaussian `alm`, shape `(S, nalm)`.
    variances
        Point variance of each Gaussian shell, shape `(S,)` (`cl2var` of its spectrum).
    nside
        HEALPix resolution, required for `grid="healpix"`.
    lmax
        Output band limit (default: that of `alms`).
    shifts
        Lognormal shift, scalar or `(S,)`.
    grid
        `"healpix"` or `"GL"`.
    gl_oversample
        Ring oversampling of the Gauss-Legendre grid (`ntheta = ceil(gl_oversample lmax) + 1`).
    nthreads
        Threads for the transforms.
    sht_backend
        Backend of the Gauss-Legendre transforms, `"ducc0"` or `"shtns"` (`sht.alm2map_gl`).

    Returns
    -------
    jax.Array
        Overdensity maps, `(S, 12 * nside**2)` or `(S, ntheta, nphi)`.
    """
    alms = jnp.asarray(alms)
    n_shells = alms.shape[0]
    gen_lmax_eff = sht.alm_size_to_lmax(alms.shape[-1])
    lmax_eff = gen_lmax_eff if lmax is None else int(lmax)
    rdtype = sht._real_dtype(alms.dtype)
    variances_arr = jnp.asarray(variances, dtype=rdtype)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))
    half = jnp.asarray(0.5, dtype=rdtype)

    grid_key = grid.lower()
    if grid_key == "healpix" and nside is None:
        raise ValueError("nside is required when grid='healpix'")
    if grid_key not in ("healpix", "gl"):
        raise ValueError(f"Unsupported grid={grid!r}; expected 'healpix' or 'GL'")

    use_oversample = gen_lmax_eff > lmax_eff
    gen_gl_dims = _oversampled_gl_shape(lmax_eff, gen_lmax_eff, gl_oversample) if use_oversample else None

    alms_list = [x[0] for x in jnp.split(alms, n_shells, axis=0)]
    shells = []
    for i in range(n_shells):
        if use_oversample:
            g_map = sht.alm2map_gl(
                alms_list[i], lmax=gen_lmax_eff, spin=0, ntheta=gen_gl_dims[0], nphi=gen_gl_dims[1],
                nthreads=nthreads, backend=sht_backend,
            )
            delta_hi = shifts_arr[i] * jnp.expm1(g_map - half * variances_arr[i])
            alm_lo = sht.map2alm_gl(delta_hi, lmax_eff, spin=0, nthreads=nthreads, backend=sht_backend)
            if grid_key == "gl":
                delta = sht.alm2map_gl(
                    alm_lo, lmax=lmax_eff, spin=0, oversample=gl_oversample, nthreads=nthreads, backend=sht_backend
                )
            else:
                delta = sht.alm2map(alm_lo, nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
        elif grid_key == "gl":
            g_map = sht.alm2map_gl(
                alms_list[i], lmax=lmax_eff, spin=0, oversample=gl_oversample, nthreads=nthreads, backend=sht_backend
            )
            delta = shifts_arr[i] * jnp.expm1(g_map - half * variances_arr[i])
        else:
            g_map = sht.alm2map(alms_list[i], nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
            delta = shifts_arr[i] * jnp.expm1(g_map - half * variances_arr[i])
        shells.append(delta)
    return jnp.stack(shells, axis=0)


def iter_lognormal_shells(
    gls: jax.Array | np.ndarray,
    key: jax.Array,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    shifts: float | jax.Array | np.ndarray = 1.0,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    variances: jax.Array | np.ndarray | None = None,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    nthreads: int = 1,
    generator: str = "philox",
    device: str = "auto",
) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
    """Yield correlated lognormal matter shells `(shell_index, delta_map)` one at a time.

    Memory-bounded streaming replacement for `glass.generate`: draws per-shell white noise
    from `jax.random.split(key, S)` into an `O(ncorr + 1)` ring buffer (or full Cholesky
    buffer when `ncorr is None`), synthesises each shell on HEALPix RING or Gauss-Legendre,
    applies `shifts[i] * expm1(g_i - variances[i] / 2)`, and yields `(i, delta_i)`.
    """
    gls_j = jnp.asarray(gls, dtype=jnp.float64)
    n_shells, _, nl = gls_j.shape
    lmax_eff = nl - 1 if lmax is None else int(lmax)
    rdtype = sht._real_dtype(gls_j.dtype if dtype is None else dtype)
    np_rdtype = np.dtype(rdtype)
    np_cdtype = np.dtype(np.complex64 if np_rdtype == np.float32 else np.complex128)
    gls_use = gls_j[:, :, : lmax_eff + 1]

    if variances is None:
        var_np = np.asarray(cl2var(jnp.diagonal(gls_use, axis1=0, axis2=1).T), dtype=np.float64)
    else:
        var_np = np.asarray(variances, dtype=np.float64)
    shifts_np = np.broadcast_to(np.asarray(shifts, dtype=np.float64), (n_shells,))

    grid_key = grid.lower()
    if grid_key == "healpix" and nside is None:
        raise ValueError("nside is required when grid='healpix'")
    if grid_key not in ("healpix", "gl"):
        raise ValueError(f"Unsupported grid={grid!r}; expected 'healpix' or 'GL'")

    resolved_dev = _gpu_sht.resolve_device(device)
    use_gpu = resolved_dev == "gpu" and grid_key == "gl"

    l_cut = max(0, min(int(ncorr_full_below_ell), lmax_eff + 1))
    full_chol = ncorr is None or ncorr >= n_shells - 1 or l_cut >= lmax_eff + 1
    if full_chol:
        chol = np.asarray(_safe_cholesky_per_ell(gls_use), dtype=np_rdtype)  # (nl, S, S)
        k = n_shells - 1
        use_low_splice = False
        chol_low = None
        w_self = np.diagonal(chol, axis1=1, axis2=2).T.copy()  # (S, nl)
        w_slot = None
    else:
        k = int(ncorr)
        use_low_splice = l_cut > 0
        weights_hi = iternorm_weights(gls_use[:, :, l_cut:], k)
        w_self = np.zeros((n_shells, lmax_eff + 1), dtype=np_rdtype)
        w_slot = np.zeros((n_shells, lmax_eff + 1, k), dtype=np_rdtype) if k > 0 else None
        for i in range(n_shells):
            wi = np.asarray(weights_hi[i], dtype=np_rdtype)
            n_used = wi.shape[-1]
            if n_used < k + 1:
                wi = np.pad(wi, ((0, 0), (k + 1 - n_used, 0)))
            w_self[i, l_cut:] = wi[:, k]
            if k > 0 and w_slot is not None:
                perm = np.asarray([(s - i) % k for s in range(k)], dtype=np.int32)
                w_slot[i, l_cut:, :] = wi[:, perm]
        chol = None
        chol_low = (
            np.asarray(_safe_cholesky_per_ell(gls_use[:, :, :l_cut]), dtype=np_rdtype)
            if use_low_splice
            else None
        )

    ell_np, _ = sht.alm_ell_m(lmax_eff)
    nalm_v = sht.nalm(lmax_eff)
    keys = jax.random.split(key, n_shells)
    u_buf = np.zeros((n_shells if full_chol else max(k, 1), nalm_v), dtype=np_cdtype) if (full_chol or k > 0) else None
    low_idx = np.flatnonzero(ell_np < l_cut) if use_low_splice else None
    u_low = np.zeros((n_shells, low_idx.shape[0]), dtype=np_cdtype) if low_idx is not None else None

    if grid_key == "gl":
        ntheta, nphi = sht.gl_shape(lmax_eff, oversample=gl_oversample)
        if use_gpu:
            nphi = _gpu_sht._gpu_smooth_nphi(max(2 * lmax_eff + 1, 2 * ntheta - 1))
    else:
        hpx = sht._hpx_sht_info(int(nside))

    inv_sqrt2 = np_rdtype.type(math.sqrt(0.5))
    for i in range(n_shells):
        z_i = np.asarray(white_noise_latents(keys[i], lmax_eff, dtype=rdtype, generator=generator))
        u_i = np.empty(nalm_v, dtype=np_cdtype)
        u_i[: lmax_eff + 1] = z_i[: lmax_eff + 1]
        u_i[lmax_eff + 1 :] = z_i[lmax_eff + 1 :].view(np_cdtype) * inv_sqrt2

        if full_chol:
            assert chol is not None and u_buf is not None
            u_buf[i] = u_i
            alm_i = u_i * w_self[i, ell_np]
            for s in range(i):
                alm_i += u_buf[s] * chol[ell_np, i, s]
        else:
            alm_i = u_i * w_self[i, ell_np]
            if k > 0 and u_buf is not None and w_slot is not None:
                for s in range(k):
                    alm_i += u_buf[s] * w_slot[i, ell_np, s]
                u_buf[i % k] = u_i
            if use_low_splice and low_idx is not None and u_low is not None and chol_low is not None:
                u_low[i] = u_i[low_idx]
                ell_l = ell_np[low_idx]
                alm_low = np.zeros(low_idx.shape[0], dtype=np_cdtype)
                for s in range(i + 1):
                    alm_low += u_low[s] * chol_low[ell_l, i, s]
                alm_i[low_idx] = alm_low

        if use_gpu:
            g_map = _gpu_sht.alm2map_gl_gpu(
                jnp.asarray(alm_i), lmax=lmax_eff, spin=0, ntheta=ntheta, nphi=nphi
            )
            delta = jnp.asarray(shifts_np[i], dtype=rdtype) * jnp.expm1(
                g_map - jnp.asarray(0.5 * var_np[i], dtype=rdtype)
            )
            yield i, delta
        elif grid_key == "gl":
            g_map = ducc0.sht.synthesis_2d(
                alm=alm_i[None, :], spin=0, lmax=lmax_eff, mmax=lmax_eff,
                geometry="GL", ntheta=ntheta, nphi=nphi, nthreads=int(nthreads),
            )[0]
            g_map -= np_rdtype.type(0.5 * var_np[i])
            np.expm1(g_map, out=g_map)
            if shifts_np[i] != 1.0:
                g_map *= np_rdtype.type(shifts_np[i])
            yield i, g_map
        else:
            g_map = ducc0.sht.synthesis(
                alm=alm_i[None, :], theta=hpx["theta"], phi0=hpx["phi0"],
                nphi=hpx["nphi"], ringstart=hpx["ringstart"],
                spin=0, lmax=lmax_eff, mmax=lmax_eff, nthreads=int(nthreads),
            )[0]
            g_map -= np_rdtype.type(0.5 * var_np[i])
            np.expm1(g_map, out=g_map)
            if shifts_np[i] != 1.0:
                g_map *= np_rdtype.type(shifts_np[i])
            yield i, g_map


def cl2var(cl: jax.Array) -> jax.Array:
    """Point variance `sum_ell (2 ell + 1) / (4 pi) C_ell` of a field with spectrum `cl` (`(..., nl)`).

    Differentiable.
    """
    ell = jnp.arange(cl.shape[-1], dtype=cl.dtype)
    return jnp.sum(((2.0 * ell + 1.0) / (4.0 * math.pi)) * cl, axis=-1)


def cl2corr(cl: jax.Array, *, nthreads: int = 1) -> jax.Array:
    """Correlation function `xi(theta)` at the `nl` Gauss-Legendre nodes of a spectrum `cl` (`(nl,)`).

    Differentiable (linear, with its exact transpose).
    """
    n = cl.shape[0]
    ell = jnp.arange(n, dtype=cl.dtype)
    sqrt_d = jnp.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
    return _gl_syn(sqrt_d * cl, nthreads=nthreads)


def corr2cl(corr: jax.Array, *, nthreads: int = 1) -> jax.Array:
    """Spectrum `C_ell` of a correlation function sampled at the Gauss-Legendre nodes (`(nl,)`).

    Inverse of `cl2corr`; differentiable (linear, with its exact transpose).
    """
    n = corr.shape[0]
    ell = jnp.arange(n, dtype=corr.dtype)
    inv_sqrt_d = jnp.sqrt((4.0 * math.pi) / (2.0 * ell + 1.0))
    w_gl = jnp.asarray(_gl_weights(n), dtype=corr.dtype)
    return inv_sqrt_d * _gl_adj(w_gl * corr, nthreads=nthreads)


# --- Private helpers -------------------------------------------------------------------

_R2C = {
    np.dtype(np.float32): np.dtype(np.complex64),
    np.dtype(np.float64): np.dtype(np.complex128),
}


def batched_cholesky(a: jax.Array) -> jax.Array:
    """Lower Cholesky factors of a stack of small symmetric positive-definite matrices.

    Works column by column, each step vectorised over the stack. For the shell counts of
    a lightcone this is much faster than batched LAPACK, which pays a per-matrix call
    (2 ms per 4 x 4 matrix through FlexiBLAS on a 32-thread Narval node). Differentiable
    with respect to `a`.

    Parameters
    ----------
    a
        Matrices, shape `(nl, S, S)`; only the lower triangle is read.

    Returns
    -------
    jax.Array
        Lower-triangular factors `L` with `L @ L.T = a`, shape `(nl, S, S)`. A
        non-positive pivot gives NaN in its column and the columns after it, as LAPACK does.
    """
    n = a.shape[-1]
    chol = jnp.zeros_like(a)
    for j in range(n):
        d = jnp.sqrt(a[:, j, j] - jnp.sum(chol[:, j, :j] ** 2, axis=-1))
        col = (a[:, j + 1 :, j] - jnp.einsum("bik,bk->bi", chol[:, j + 1 :, :j], chol[:, j, :j])) / d[:, None]
        chol = chol.at[:, j, j].set(d).at[:, j + 1 :, j].set(col)
    return chol


def _gl_syn_impl(out, args, kwargs_dump):
    (x,) = args
    kw = load_kwargs(kwargs_dump)
    n = x.shape[0]
    alm = x.astype(_R2C[x.dtype])[None, :]
    res = ducc0.sht.synthesis_2d(
        alm=alm, lmax=n - 1, mmax=0, spin=0, geometry="GL", ntheta=n, nphi=1, nthreads=kw["nthreads"]
    )
    out[0][...] = res[0, :, 0]


def _gl_adj_impl(out, args, kwargs_dump):
    (x,) = args
    kw = load_kwargs(kwargs_dump)
    n = x.shape[0]
    res = ducc0.sht.adjoint_synthesis_2d(
        map=x[None, :, None], lmax=n - 1, mmax=0, spin=0, geometry="GL", nthreads=kw["nthreads"]
    )
    out[0][...] = res[0, :].real


def _gl_abstract(*args, **kwargs):
    (x,) = args
    return ((x.shape, x.dtype),)


_gl_syn_prim = get_linear_call(_gl_syn_impl, _gl_adj_impl, _gl_abstract, _gl_abstract)
_gl_adj_prim = get_linear_call(_gl_adj_impl, _gl_syn_impl, _gl_abstract, _gl_abstract)


def _gl_syn(a: jax.Array, nthreads: int = 1) -> jax.Array:
    (out,) = _gl_syn_prim(a, nthreads=nthreads)
    return out


def _gl_adj(xi: jax.Array, nthreads: int = 1) -> jax.Array:
    (out,) = _gl_adj_prim(xi, nthreads=nthreads)
    return out


@lru_cache(maxsize=64)
def _gl_weights(n: int) -> np.ndarray:
    """Gauss-Legendre ring quadrature weights summing to `4 pi`."""
    return np.asarray(ducc0.sht.get_gridweights("GL", n), dtype=np.float64)


def _scale_relerr(fl: jax.Array, cl: jax.Array) -> jax.Array:
    """Relative error guarded against zero crossings in cross-spectra."""
    cl_max = jnp.maximum(jnp.max(jnp.abs(cl)), jnp.asarray(1e-30, dtype=cl.dtype))
    denom = jnp.abs(cl) + jnp.asarray(1e-12, dtype=cl.dtype) * cl_max
    return jnp.max(jnp.abs(fl) / denom)


def _pcg_spd(matvec, precond, b: jax.Array, tol: float = 1e-12, maxiter: int = 60) -> jax.Array:
    """Preconditioned conjugate gradient for a symmetric positive-definite linear operator."""
    b_norm = jnp.linalg.norm(b)

    def _solve(_):
        x0 = jnp.zeros_like(b)
        r0 = b
        z0 = precond(r0)
        rz0 = jnp.dot(r0, z0)
        tol_abs = jnp.asarray(tol, dtype=b.dtype) * b_norm

        def cond(state):
            _, r, _, _, it = state
            return (it < maxiter) & (jnp.linalg.norm(r) > tol_abs)

        def body(state):
            x, r, p, rz, it = state
            ap = matvec(p)
            pap = jnp.dot(p, ap)
            alpha = jnp.where(pap > 0.0, rz / jnp.where(pap > 0.0, pap, 1.0), 0.0)
            x_new = x + alpha * p
            r_new = r - alpha * ap
            z_new = precond(r_new)
            rz_new = jnp.dot(r_new, z_new)
            beta = jnp.where(rz > 0.0, rz_new / jnp.where(rz > 0.0, rz, 1.0), 0.0)
            return (x_new, r_new, z_new + beta * p, rz_new, it + 1)

        x_sol, _, _, _, _ = jax.lax.while_loop(cond, body, (x0, r0, z0, rz0, jnp.int32(0)))
        return x_sol

    return jax.lax.cond(b_norm == 0.0, lambda _: jnp.zeros_like(b), _solve, operand=None)


@partial(jax.custom_jvp, nondiff_argnums=(2, 3, 4, 5, 6))
def _solve_single_cl_core(
    cl: jax.Array,
    shift_prod: jax.Array,
    pad: int,
    cltol: float,
    maxiter: int,
    fix_monopole: bool,
    nthreads: int,
) -> jax.Array:
    """Gauss-Newton solve of `P_n L^-1(shift_prod expm1(L(Z_N G))) = cl`."""
    n = cl.shape[0]
    dtype = cl.dtype
    mask = jnp.ones(n, dtype=dtype)
    if fix_monopole:
        mask = mask.at[0].set(0.0)

    # Direct band-limited inverse as the initial guess (as glass.grf.compute).
    xi_init = cl2corr(cl, nthreads=nthreads)
    arg = jnp.maximum(1.0 + xi_init / shift_prod, jnp.asarray(1e-12, dtype=dtype))
    gl0 = corr2cl(jnp.log(arg), nthreads=nthreads) * mask

    def eval_residual(gl):
        gt = cl2corr(jnp.pad(gl, (0, pad)), nthreads=nthreads)
        rl = corr2cl(shift_prod * jnp.expm1(gt), nthreads=nthreads)[:n]
        fl = (rl - cl) * mask
        return gt, fl, _scale_relerr(fl, cl)

    gt0, fl0, err0 = eval_residual(gl0)

    def outer_cond(state):
        _, _, _, err, it, converged = state
        return (it < maxiter) & (err > cltol) & (~converged)

    def outer_body(state):
        gl, gt, fl, err, it, _ = state
        ft = cl2corr(jnp.pad(fl, (0, pad)), nthreads=nthreads)
        dt = shift_prod * jnp.exp(gt)
        xl0 = -corr2cl(ft / dt, nthreads=nthreads)[:n] * mask

        # Backtracking line search halving the Gauss-Newton step until the error decreases.
        def ls_cond(ls_state):
            _, _, _, _, ls_it, improved = ls_state
            return (~improved) & (ls_it < 25)

        def ls_body(ls_state):
            xl, _, _, _, ls_it, _ = ls_state
            gt_try, fl_try, err_try = eval_residual(gl + xl)
            improved = err_try <= err
            xl_next = jnp.where(improved, xl, 0.5 * xl)
            return (xl_next, gt_try, fl_try, err_try, ls_it + 1, improved)

        init_ls = (xl0, gt, fl, err, jnp.int32(0), jnp.bool_(False))
        xl_acc, gt_new, fl_new, err_new, _, improved = jax.lax.while_loop(ls_cond, ls_body, init_ls)
        gl_new = jnp.where(improved, gl + xl_acc, gl)
        gt_new = jnp.where(improved, gt_new, gt)
        fl_new = jnp.where(improved, fl_new, fl)
        err_new = jnp.where(improved, err_new, err)
        step_small = _scale_relerr(xl_acc, gl_new) <= cltol
        return (gl_new, gt_new, fl_new, err_new, it + 1, (~improved) | step_small)

    init_state = (gl0, gt0, fl0, err0, jnp.int32(0), jnp.bool_(False))
    gl_star, _, _, _, _, _ = jax.lax.while_loop(outer_cond, outer_body, init_state)
    return gl_star


@_solve_single_cl_core.defjvp
def _solve_single_cl_jvp(pad, cltol, maxiter, fix_monopole, nthreads, primals, tangents):
    cl, shift_prod = primals
    cl_dot, shift_prod_dot = tangents
    gl_star = _solve_single_cl_core(cl, shift_prod, pad, cltol, maxiter, fix_monopole, nthreads)

    n = cl.shape[0]
    dtype = cl.dtype
    mask = jnp.ones(n, dtype=dtype)
    if fix_monopole:
        mask = mask.at[0].set(0.0)

    ell_n = jnp.arange(n, dtype=dtype)
    sqrt_d = jnp.sqrt((2.0 * ell_n + 1.0) / (4.0 * math.pi))
    w_gl = jnp.asarray(_gl_weights(n + pad), dtype=dtype)

    gt = cl2corr(jnp.pad(gl_star, (0, pad)), nthreads=nthreads)
    fprime = shift_prod * jnp.exp(gt)
    rl = corr2cl(shift_prod * jnp.expm1(gt), nthreads=nthreads)[:n]

    # Implicit equation J_G dG = mask (cl_dot - (rl / shift_prod) shift_prod_dot), with
    # J_G = D_n^{-1/2} S D_n^{1/2} and S symmetric positive definite:
    #   S(y) = mask (S_GL^T (w_gl fprime S_GL(pad(mask y))))[:n] + (1 - mask) y
    def s_matvec(y):
        z = _gl_syn(jnp.pad(y * mask, (0, pad)), nthreads=nthreads)
        out = _gl_adj(w_gl * fprime * z, nthreads=nthreads)[:n]
        return out * mask + y * (1.0 - mask)

    def s_precond(r):
        z = _gl_syn(jnp.pad(r * mask, (0, pad)), nthreads=nthreads)
        out = _gl_adj((w_gl / fprime) * z, nthreads=nthreads)[:n]
        return out * mask + r * (1.0 - mask)

    rhs = mask * (cl_dot - (rl / shift_prod) * shift_prod_dot)
    y_sol = jax.lax.custom_linear_solve(
        s_matvec, sqrt_d * rhs, solve=lambda mv, b: _pcg_spd(mv, s_precond, b), symmetric=True
    )
    return gl_star, y_sol / sqrt_d


@contextmanager
def _single_thread_blas():
    """Temporarily set OpenBLAS/SciPy-OpenBLAS to 1 thread around Python thread pools."""
    saved: list[tuple[object, int]] = []
    try:
        paths: list[str] = []
        with open("/proc/self/maps", encoding="utf-8") as fh:
            for line in fh:
                if "openblas" in line.lower() and ".so" in line:
                    p = line.strip().split()[-1]
                    if p not in paths:
                        paths.append(p)
        for p in paths:
            try:
                lib = ctypes.CDLL(p)
            except OSError:
                continue
            for get_sym, set_sym in (
                ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
                ("openblas_get_num_threads", "openblas_set_num_threads"),
            ):
                get_fn = getattr(lib, get_sym, None)
                set_fn = getattr(lib, set_sym, None)
                if get_fn is not None and set_fn is not None:
                    get_fn.restype = ctypes.c_int
                    set_fn.argtypes = [ctypes.c_int]
                    prev = int(get_fn())
                    if prev != 1:
                        set_fn(1)
                        saved.append((set_fn, prev))
    except OSError:
        pass
    try:
        yield
    finally:
        for set_fn, prev in saved:
            set_fn(prev)


def _safe_cholesky_per_ell(gls: jax.Array) -> jax.Array:
    """Lower-triangular factor `(nl, S, S)` of `gls` (`(S, S, nl)`), zero for empty shells.

    Cholesky where `gls` is positive definite; from its eigenvalues, clipped at zero, where it is only semi-definite.
    """
    if not isinstance(gls, jax.core.Tracer):
        g_np = np.moveaxis(np.asarray(gls, dtype=np.float64), -1, 0)
        n_shells = g_np.shape[-1]
        diag = np.diagonal(g_np, axis1=-2, axis2=-1)
        active = diag > 0.0
        active2d = active[:, :, None] & active[:, None, :]
        eye = np.eye(n_shells, dtype=np.float64)[None, :, :]
        g_safe = np.where(active2d, g_np, 0.0) + np.where(active[:, :, None], 0.0, eye)
        try:
            with np.errstate(invalid="ignore"):
                chol_safe = np.linalg.cholesky(g_safe)
        except np.linalg.LinAlgError:
            chol_safe = np.empty_like(g_safe)
            for i in range(g_safe.shape[0]):
                mat = g_safe[i]
                try:
                    chol_safe[i] = np.linalg.cholesky(mat)
                except np.linalg.LinAlgError:
                    sym = 0.5 * (mat + mat.T)
                    evals, evecs = np.linalg.eigh(sym)
                    scales = np.sqrt(np.maximum(evals, 0.0))
                    _, r = np.linalg.qr((evecs * scales).T, mode="reduced")
                    lower = r.T
                    signs = np.where(np.diag(lower) < 0.0, -1.0, 1.0)
                    chol_safe[i] = lower * signs[None, :]
        return jnp.asarray(np.where(active[:, :, None], chol_safe, 0.0), dtype=gls.dtype)

    g = jnp.moveaxis(gls, -1, 0)
    n_shells = g.shape[-1]
    diag = jnp.diagonal(g, axis1=-2, axis2=-1)  # (nl, S)
    active = diag > 0.0
    active2d = active[:, :, None] & active[:, None, :]
    eye = jnp.eye(n_shells, dtype=g.dtype)[None, :, :]
    g_safe = jnp.where(active2d, g, 0.0) + jnp.where(active[:, :, None], 0.0, eye)
    failed = ~jnp.all(jnp.isfinite(batched_cholesky(jax.lax.stop_gradient(g_safe))), axis=(1, 2))[:, None, None]
    chol_safe = batched_cholesky(jnp.where(failed, eye, g_safe))
    distinct = jnp.diag(jnp.arange(1.0, n_shells + 1.0, dtype=g.dtype))  # keeps the unused eigenvalues non-degenerate
    chol_safe = jax.lax.cond(
        jnp.any(failed),
        lambda: jnp.where(failed, _psd_factor(jnp.where(failed, g_safe, distinct)), chol_safe),
        lambda: chol_safe,
    )
    return jnp.where(active[:, :, None], chol_safe, 0.0)


def _psd_factor(g: jax.Array) -> jax.Array:
    """Lower-triangular `L` with `L L^T = g` for positive semi-definite `g` `(nl, S, S)`, eigenvalues clipped at zero."""
    evals, evecs = jnp.linalg.eigh(g)
    r = jnp.linalg.qr(jnp.swapaxes(evecs * jnp.sqrt(jnp.maximum(evals, 0.0))[:, None, :], 1, 2), mode="r")
    signs = jnp.where(jnp.diagonal(r, axis1=1, axis2=2) < 0.0, -1.0, 1.0)
    return jnp.swapaxes(r * signs[:, :, None], 1, 2)


def _oversampled_gl_shape(lmax: int, gen_lmax: int, gl_oversample: float) -> tuple[int, int]:
    """`(ntheta, nphi)` of a GL grid on which `gen_lmax` quadratic products do not alias below `lmax`.

    Enforces `2 ntheta - 1 >= 2 gen_lmax + lmax`.
    """
    l_eff = max(math.ceil(gl_oversample * gen_lmax), gen_lmax + (lmax + 1) // 2)
    return sht.gl_shape(l_eff, oversample=1.0)


# --- Equator-symmetric batched Gauss-Legendre Legendre-transform solver ----------------


def _gl_half_nodes(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Northern-hemisphere `(cos(theta), effective corr2cl weights)` via O(N) ducc0 GL."""
    thetas = ducc0.misc.GL_thetas(n_nodes)
    weights = ducc0.misc.GL_weights(n_nodes, 1)
    nh = (n_nodes + 1) // 2
    x_pos = np.cos(thetas[:nh]).astype(np.float64)
    w_eff = weights[:nh].astype(np.float64).copy()
    if (n_nodes % 2) == 1:
        w_eff[-1] *= 0.5
    return x_pos, w_eff


@lru_cache(maxsize=4)
def _cpu_half_basis(
    n: int, n_nodes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-scaled even/odd Legendre forward & backward matrices on CPU (`float64`)."""
    x_pos, w_eff = _gl_half_nodes(n_nodes)
    nh = x_pos.shape[0]
    n_even = (n + 1) // 2
    n_odd = n // 2
    l_e = np.empty((n_even, nh), dtype=np.float64)
    l_o = np.empty((n_odd, nh), dtype=np.float64)
    p_e = np.ones(nh, dtype=np.float64)
    p_o = x_pos.copy()
    l_e[0] = p_e
    if n_odd > 0:
        l_o[0] = p_o
    for ell in range(2, n, 2):
        p_e = ((2.0 * ell - 1.0) / float(ell)) * x_pos * p_o - ((ell - 1.0) / float(ell)) * p_e
        l_e[ell >> 1] = p_e
        lo = ell + 1
        if lo < n:
            p_o = ((2.0 * lo - 1.0) / float(lo)) * x_pos * p_e - ((lo - 1.0) / float(lo)) * p_o
            l_o[lo >> 1] = p_o
    ell_e = np.arange(0, n, 2, dtype=np.float64)
    ell_o = np.arange(1, n, 2, dtype=np.float64)
    fe = l_e * ((2.0 * ell_e + 1.0) / (4.0 * math.pi))[:, None]
    fo = l_o * ((2.0 * ell_o + 1.0) / (4.0 * math.pi))[:, None]
    bet = np.ascontiguousarray((l_e * w_eff[None, :]).T)
    bot = np.ascontiguousarray((l_o * w_eff[None, :]).T)
    return fe, fo, bet, bot


@partial(jax.jit, static_argnums=(1,))
def _build_half_legendre_gpu(x_pos: jax.Array, n: int) -> tuple[jax.Array, jax.Array]:
    p0 = jnp.ones_like(x_pos)
    p1 = x_pos
    n_pairs = (n - 1) // 2
    if n_pairs == 0:
        return p0[None, :], (p1[None, :] if n > 1 else jnp.empty((0, x_pos.shape[0]), dtype=jnp.float64))

    def step(carry, l_pair):
        pe, po = carry
        le = l_pair.astype(jnp.float64)
        lo = le + 1.0
        pe_new = ((2.0 * le - 1.0) * x_pos * po - (le - 1.0) * pe) / le
        po_new = ((2.0 * lo - 1.0) * x_pos * pe_new - (lo - 1.0) * po) / lo
        return (pe_new, po_new), (pe_new, po_new)

    ls = jnp.arange(2, 2 + 2 * n_pairs, 2, dtype=jnp.int32)
    _, (pe_rest, po_rest) = jax.lax.scan(step, (p0, p1), ls)
    l_e = jnp.concatenate([p0[None, :], pe_rest], axis=0)[: (n + 1) // 2]
    l_o = jnp.concatenate([p1[None, :], po_rest], axis=0)[: n // 2]
    return l_e, l_o


@lru_cache(maxsize=4)
def _gpu_half_basis(
    n: int, n_nodes: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pre-scaled even/odd Legendre forward & backward matrices on GPU (`float64`)."""
    x_pos, w_eff = _gl_half_nodes(n_nodes)
    with jax.enable_x64():
        l_e, l_o = _build_half_legendre_gpu(jnp.asarray(x_pos, dtype=jnp.float64), n)
        ell_e = jnp.arange(0, n, 2, dtype=jnp.float64)
        ell_o = jnp.arange(1, n, 2, dtype=jnp.float64)
        w_j = jnp.asarray(w_eff, dtype=jnp.float64)
        fe = l_e * ((2.0 * ell_e + 1.0) / (4.0 * math.pi))[:, None]
        fo = l_o * ((2.0 * ell_o + 1.0) / (4.0 * math.pi))[:, None]
        bet = (l_e * w_j[None, :]).T
        bot = (l_o * w_j[None, :]).T
        return fe, fo, bet, bot


def _forward_lognormal_cpu(
    gls_p: np.ndarray, sp_p: np.ndarray, fe: np.ndarray, fo: np.ndarray, bet: np.ndarray, bot: np.ndarray
) -> np.ndarray:
    p_cnt, n = gls_p.shape
    out = np.empty((p_cnt, n), dtype=np.float64)
    sp = sp_p[:, None]
    chunk = max(64, min(p_cnt, 512))
    for s in range(0, p_cnt, chunk):
        gb = gls_p[s : s + chunk]
        sb = sp[s : s + chunk]
        ep = gb[:, 0::2] @ fe
        op = gb[:, 1::2] @ fo
        yn = sb * np.expm1(ep + op)
        ys = sb * np.expm1(ep - op)
        out[s : s + chunk, 0::2] = (yn + ys) @ bet
        out[s : s + chunk, 1::2] = (yn - ys) @ bot
    return out


def _forward_lognormal_gpu(
    gls_p: np.ndarray, sp_p: np.ndarray, fe: jax.Array, fo: jax.Array, bet: jax.Array, bot: jax.Array
) -> np.ndarray:
    p_cnt, n = gls_p.shape
    out = np.empty((p_cnt, n), dtype=np.float64)
    nh = int(fe.shape[1])
    chunk = max(64, min(p_cnt, int(128_000_000 // max(nh, 1))))

    @jax.jit
    def _fwd_chunk(gb, sb, _fe, _fo, _bet, _bot):
        ep = gb[:, 0::2] @ _fe
        op = gb[:, 1::2] @ _fo
        yn = sb * jnp.expm1(ep + op)
        ys = sb * jnp.expm1(ep - op)
        res = jnp.empty((gb.shape[0], n), dtype=jnp.float64)
        res = res.at[:, 0::2].set((yn + ys) @ _bet)
        res = res.at[:, 1::2].set((yn - ys) @ _bot)
        return res

    with jax.enable_x64():
        for s in range(0, p_cnt, chunk):
            gb = jnp.asarray(gls_p[s : s + chunk], dtype=jnp.float64)
            sb = jnp.asarray(sp_p[s : s + chunk], dtype=jnp.float64)[:, None]
            out[s : s + chunk] = np.asarray(_fwd_chunk(gb, sb, fe, fo, bet, bot))
    return out


def _solve_batched_cpu(
    cls_pairs: np.ndarray,
    shift_prods: np.ndarray,
    pad: int,
    cltol: float,
    maxiter: int,
    fix_monopole: bool,
    nthreads: int = 1,
) -> np.ndarray:
    """Column-striped FP64 BLAS + lock-free `ducc0` tail Gauss-Newton solver on CPU."""
    p_cnt, n = cls_pairs.shape
    nt = max(1, int(nthreads))
    n_nodes = n + pad
    fe, fo, bet, bot = _cpu_half_basis(n, n_nodes)
    fe0, fo0, be0t, bo0t = _cpu_half_basis(n, n)
    nh = fe.shape[1]
    nh0 = fe0.shape[1]

    ell_n = np.arange(n, dtype=np.float64)
    sq_n = np.sqrt((2.0 * ell_n + 1.0) / (4.0 * math.pi))
    isq_n = 1.0 / sq_n
    w_t = _gl_weights(n_nodes)

    n_strips = min(nt, max(1, nh // 64))
    strips = [
        (
            np.ascontiguousarray(fe[:, (i * nh // n_strips) : ((i + 1) * nh // n_strips)]),
            np.ascontiguousarray(fo[:, (i * nh // n_strips) : ((i + 1) * nh // n_strips)]),
            np.ascontiguousarray(bet[(i * nh // n_strips) : ((i + 1) * nh // n_strips), :]),
            np.ascontiguousarray(bot[(i * nh // n_strips) : ((i + 1) * nh // n_strips), :]),
        )
        for i in range(n_strips)
    ]
    n_strips0 = min(nt, max(1, nh0 // 64))
    strips0 = [
        (
            np.ascontiguousarray(fe0[:, (i * nh0 // n_strips0) : ((i + 1) * nh0 // n_strips0)]),
            np.ascontiguousarray(fo0[:, (i * nh0 // n_strips0) : ((i + 1) * nh0 // n_strips0)]),
            np.ascontiguousarray(be0t[(i * nh0 // n_strips0) : ((i + 1) * nh0 // n_strips0), :]),
            np.ascontiguousarray(bo0t[(i * nh0 // n_strips0) : ((i + 1) * nh0 // n_strips0), :]),
        )
        for i in range(n_strips0)
    ]

    def ducc0_eval_one(g_row: np.ndarray, cl_row: np.ndarray, sp_val: float) -> tuple[np.ndarray, np.ndarray]:
        a = (sq_n * g_row).astype(np.complex128)[None, :]
        gt = ducc0.sht.synthesis_2d(
            alm=a, lmax=n - 1, mmax=0, spin=0, geometry="GL", ntheta=n_nodes, nphi=1, nthreads=1
        )[0, :, 0]
        rl = isq_n * ducc0.sht.adjoint_synthesis_2d(
            map=(w_t * (sp_val * np.expm1(gt)))[None, :, None],
            lmax=n - 1, mmax=0, spin=0, geometry="GL", nthreads=1,
        )[0, :].real
        fl = rl - cl_row
        if fix_monopole:
            fl[0] = 0.0
        return gt, fl

    def ducc0_newton_one(fl_row: np.ndarray, gt_row: np.ndarray, sp_val: float) -> np.ndarray:
        a = (sq_n * fl_row).astype(np.complex128)[None, :]
        ft = ducc0.sht.synthesis_2d(
            alm=a, lmax=n - 1, mmax=0, spin=0, geometry="GL", ntheta=n_nodes, nphi=1, nthreads=1
        )[0, :, 0]
        xl = -isq_n * ducc0.sht.adjoint_synthesis_2d(
            map=(w_t * (ft / (sp_val * np.exp(gt_row))))[None, :, None],
            lmax=n - 1, mmax=0, spin=0, geometry="GL", nthreads=1,
        )[0, :].real
        if fix_monopole:
            xl[0] = 0.0
        return xl

    def finish_pair(args):
        g_idx, gl_r, cl_r, sp_v, fl_r, err_r, denom_r, xl_init, ls_done, rem_iters = args
        gt_r = None
        if xl_init is not None:
            xl_r = 0.5 * xl_init
            gdenom = np.abs(gl_r) + 1e-12 * max(float(np.max(np.abs(gl_r))), 1e-30)
            improved = False
            for _ in range(25 - ls_done):
                if float(np.max(np.abs(xl_r) / gdenom)) <= cltol:
                    break
                gt_t, fl_t = ducc0_eval_one(gl_r + xl_r, cl_r, sp_v)
                err_t = float(np.max(np.abs(fl_t) / denom_r))
                if err_t <= err_r:
                    gl_r = gl_r + xl_r
                    gt_r = gt_t
                    fl_r = fl_t
                    err_r = err_t
                    improved = True
                    break
                xl_r *= 0.5
            if not improved or err_r <= cltol or float(np.max(np.abs(xl_r) / gdenom)) <= cltol:
                return g_idx, gl_r
            rem_iters -= 1
        if rem_iters <= 0 or err_r <= cltol:
            return g_idx, gl_r
        if gt_r is None:
            gt_r, fl_r = ducc0_eval_one(gl_r, cl_r, sp_v)
        for _ in range(rem_iters):
            if err_r <= cltol:
                break
            xl_r = ducc0_newton_one(fl_r, gt_r, sp_v)
            gdenom = np.abs(gl_r) + 1e-12 * max(float(np.max(np.abs(gl_r))), 1e-30)
            improved = False
            for _ in range(25):
                if float(np.max(np.abs(xl_r) / gdenom)) <= cltol:
                    break
                gt_t, fl_t = ducc0_eval_one(gl_r + xl_r, cl_r, sp_v)
                err_t = float(np.max(np.abs(fl_t) / denom_r))
                if err_t <= err_r:
                    gl_r = gl_r + xl_r
                    gt_r = gt_t
                    fl_r = fl_t
                    err_r = err_t
                    improved = True
                    break
                xl_r *= 0.5
            if not improved or float(np.max(np.abs(xl_r) / gdenom)) <= cltol:
                break
        return g_idx, gl_r

    gl_out = np.empty((p_cnt, n), dtype=np.float64)
    sp = shift_prods[:, None]
    b_max = max(64, min(p_cnt, 512))
    blas_min = 32 if n >= 2048 else 16
    n_blas_ls = 2 if n <= 4096 else 1
    tail_queue: list = []

    with _single_thread_blas():
        pool = ThreadPoolExecutor(max_workers=nt) if nt > 1 else None

        def _map(fn, items):
            return list(pool.map(fn, items)) if pool is not None else [fn(x) for x in items]

        def fwd_bwd_init(cl_b: np.ndarray, sp_b: np.ndarray) -> np.ndarray:
            ce, co = cl_b[:, 0::2], cl_b[:, 1::2]

            def _st(s):
                _fe, _fo, _bet, _bot = s
                ep = ce @ _fe
                op = co @ _fo
                yn = np.log(np.maximum(1.0 + (ep + op) / sp_b, 1e-12))
                ys = np.log(np.maximum(1.0 + (ep - op) / sp_b, 1e-12))
                return (yn + ys) @ _bet, (yn - ys) @ _bot

            parts = _map(_st, strips0)
            out = np.empty_like(cl_b)
            out[:, 0::2] = sum(p[0] for p in parts)
            out[:, 1::2] = sum(p[1] for p in parts)
            return out

        def eval_res_striped(gl_b: np.ndarray, cl_b: np.ndarray, sp_b: np.ndarray):
            ce, co = gl_b[:, 0::2], gl_b[:, 1::2]

            def _st(s):
                _fe, _fo, _bet, _bot = s
                ep = ce @ _fe
                op = co @ _fo
                gn = ep + op
                gs = ep - op
                yn = sp_b * np.expm1(gn)
                ys = sp_b * np.expm1(gs)
                return gn, gs, (yn + ys) @ _bet, (yn - ys) @ _bot

            parts = _map(_st, strips)
            rl = np.empty_like(cl_b)
            rl[:, 0::2] = sum(p[2] for p in parts)
            rl[:, 1::2] = sum(p[3] for p in parts)
            fl = rl - cl_b
            if fix_monopole:
                fl[:, 0] = 0.0
            return [p[0] for p in parts], [p[1] for p in parts], fl

        def newton_step_striped(fl_a: np.ndarray, gns_a, gss_a, sp_a: np.ndarray) -> np.ndarray:
            ce, co = fl_a[:, 0::2], fl_a[:, 1::2]

            def _st(idx):
                _fe, _fo, _bet, _bot = strips[idx]
                ep = ce @ _fe
                op = co @ _fo
                fn = ep + op
                fs = ep - op
                qn = fn / (sp_a * np.exp(gns_a[idx]))
                qs = fs / (sp_a * np.exp(gss_a[idx]))
                return (qn + qs) @ _bet, (qn - qs) @ _bot

            parts = _map(_st, range(n_strips))
            xl = np.empty_like(fl_a)
            xl[:, 0::2] = -sum(p[0] for p in parts)
            xl[:, 1::2] = -sum(p[1] for p in parts)
            if fix_monopole:
                xl[:, 0] = 0.0
            return xl

        try:
            for s0 in range(0, p_cnt, b_max):
                cl_b = cls_pairs[s0 : s0 + b_max]
                sp_b = sp[s0 : s0 + b_max]
                gl_b = fwd_bwd_init(cl_b, sp_b)
                if fix_monopole:
                    gl_b[:, 0] = 0.0
                cl_max = np.maximum(np.max(np.abs(cl_b), axis=1, keepdims=True), 1e-30)
                denom = np.abs(cl_b) + 1e-12 * cl_max

                gns, gss, fl = eval_res_striped(gl_b, cl_b, sp_b)
                err = np.max(np.abs(fl) / denom, axis=1)
                active = np.flatnonzero(err > cltol)
                it = 0
                while len(active) >= blas_min and it < maxiter:
                    it += 1
                    gns_a = [g[active] for g in gns]
                    gss_a = [g[active] for g in gss]
                    xl = newton_step_striped(fl[active], gns_a, gss_a, sp_b[active])
                    sub = np.arange(len(active))
                    improved = np.zeros(len(active), dtype=bool)
                    ls_done = 0
                    for _ in range(n_blas_ls):
                        if len(sub) < blas_min:
                            break
                        ls_done += 1
                        a_sub = active[sub]
                        gns_t, gss_t, fl_t = eval_res_striped(gl_b[a_sub] + xl[sub], cl_b[a_sub], sp_b[a_sub])
                        err_t = np.max(np.abs(fl_t) / denom[a_sub], axis=1)
                        ok = err_t <= err[a_sub]
                        if np.any(ok):
                            a_ok = a_sub[ok]
                            s_ok = sub[ok]
                            gl_b[a_ok] += xl[s_ok]
                            for k_st in range(n_strips):
                                gns[k_st][a_ok] = gns_t[k_st][ok]
                                gss[k_st][a_ok] = gss_t[k_st][ok]
                            fl[a_ok] = fl_t[ok]
                            err[a_ok] = err_t[ok]
                            improved[s_ok] = True
                        sub = sub[~ok]
                        if len(sub) > 0 and ls_done < n_blas_ls:
                            xl[sub] *= 0.5
                    # Evict pairs still needing backtracking into the async per-pair queue.
                    for s_rem in sub:
                        ai = int(active[s_rem])
                        tail_queue.append(
                            (s0 + ai, gl_b[ai].copy(), cl_b[ai], float(sp_b[ai, 0]), fl[ai].copy(),
                             float(err[ai]), denom[ai], xl[s_rem].copy(), ls_done, maxiter - it + 1)
                        )
                    ok_idx = np.flatnonzero(improved)
                    if ok_idx.size > 0:
                        a_ok = active[ok_idx]
                        gl_max = np.maximum(np.max(np.abs(gl_b[a_ok]), axis=1, keepdims=True), 1e-30)
                        step_err = np.max(np.abs(xl[ok_idx]) / (np.abs(gl_b[a_ok]) + 1e-12 * gl_max), axis=1)
                        active = a_ok[(err[a_ok] > cltol) & (step_err > cltol)]
                    else:
                        active = np.empty(0, dtype=np.intp)
                for ai_v in active:
                    ai = int(ai_v)
                    if it < maxiter:
                        tail_queue.append(
                            (s0 + ai, gl_b[ai].copy(), cl_b[ai], float(sp_b[ai, 0]), fl[ai].copy(),
                             float(err[ai]), denom[ai], None, 0, maxiter - it)
                        )
                gl_out[s0 : s0 + b_max] = gl_b
            if tail_queue:
                for g_idx, g_fin in _map(finish_pair, tail_queue):
                    gl_out[g_idx] = g_fin
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
    return gl_out


@lru_cache(maxsize=16)
def _make_gpu_solver_fn(n: int, fix_monopole: bool):
    @jax.jit
    def solve_chunk(cl_b, sp_b, valid_b, fe, fo, bet, bot, fe0, fo0, be0t, bo0t, cltol, maxiter):
        mask = jnp.ones((1, n), dtype=jnp.float64)
        if fix_monopole:
            mask = mask.at[0, 0].set(0.0)
        cl_max = jnp.maximum(jnp.max(jnp.abs(cl_b), axis=1, keepdims=True), 1e-30)
        denom = jnp.abs(cl_b) + 1e-12 * cl_max

        def relerr(fl):
            return jnp.max(jnp.abs(fl) / denom, axis=1)

        def fwd(g, _fe, _fo):
            ep = g[:, 0::2] @ _fe
            op = g[:, 1::2] @ _fo
            return ep + op, ep - op

        def bwd(yn, ys, _bet, _bot):
            ce = (yn + ys) @ _bet
            co = (yn - ys) @ _bot
            out = jnp.empty((yn.shape[0], n), dtype=jnp.float64)
            out = out.at[:, 0::2].set(ce)
            out = out.at[:, 1::2].set(co)
            return out

        xn0, xs0 = fwd(cl_b, fe0, fo0)
        gl = bwd(
            jnp.log(jnp.maximum(1.0 + xn0 / sp_b, 1e-12)),
            jnp.log(jnp.maximum(1.0 + xs0 / sp_b, 1e-12)),
            be0t,
            bo0t,
        ) * mask

        def eval_res(g):
            gn, gs = fwd(g, fe, fo)
            rl = bwd(sp_b * jnp.expm1(gn), sp_b * jnp.expm1(gs), bet, bot)
            fl = (rl - cl_b) * mask
            return gn, gs, fl, relerr(fl)

        gn, gs, fl, err = eval_res(gl)
        done = (~valid_b) | (err <= cltol)

        def outer_cond(state):
            _, _, _, _, _, done_s, it = state
            return (it < maxiter) & (~jnp.all(done_s))

        def outer_body(state):
            gl_s, gn_s, gs_s, fl_s, err_s, done_s, it = state
            fn, fs = fwd(fl_s, fe, fo)
            dn = sp_b * jnp.exp(gn_s)
            ds = sp_b * jnp.exp(gs_s)
            xl = -bwd(fn / dn, fs / ds, bet, bot) * mask
            xl = jnp.where(done_s[:, None], 0.0, xl)

            def ls_cond(ls):
                _, _, _, _, _, imp, ls_it = ls
                return (~jnp.all(imp | done_s)) & (ls_it < 25)

            def ls_body(ls):
                xl_c, gn_c, gs_c, fl_c, err_c, imp, ls_it = ls
                gn_t, gs_t, fl_t, err_t = eval_res(gl_s + xl_c)
                ok = (err_t <= err_s) & (~imp) & (~done_s)
                gn_new = jnp.where(ok[:, None], gn_t, gn_c)
                gs_new = jnp.where(ok[:, None], gs_t, gs_c)
                fl_new = jnp.where(ok[:, None], fl_t, fl_c)
                err_new = jnp.where(ok, err_t, err_c)
                imp_new = imp | ok
                xl_next = jnp.where((imp_new | done_s)[:, None], xl_c, 0.5 * xl_c)
                return (xl_next, gn_new, gs_new, fl_new, err_new, imp_new, ls_it + 1)

            xl_f, gn_f, gs_f, fl_f, err_f, imp_f, _ = jax.lax.while_loop(
                ls_cond,
                ls_body,
                (xl, gn_s, gs_s, fl_s, err_s, jnp.zeros_like(done_s), jnp.int32(0)),
            )
            take = imp_f & (~done_s)
            gl_new = jnp.where(take[:, None], gl_s + xl_f, gl_s)
            gn_new = jnp.where(take[:, None], gn_f, gn_s)
            gs_new = jnp.where(take[:, None], gs_f, gs_s)
            fl_new = jnp.where(take[:, None], fl_f, fl_s)
            err_new = jnp.where(take, err_f, err_s)
            gl_max = jnp.maximum(jnp.max(jnp.abs(gl_new), axis=1, keepdims=True), 1e-30)
            step_err = jnp.max(jnp.abs(xl_f) / (jnp.abs(gl_new) + 1e-12 * gl_max), axis=1)
            done_new = done_s | (err_new <= cltol) | (~take) | (step_err <= cltol)
            return (gl_new, gn_new, gs_new, fl_new, err_new, done_new, it + 1)

        gl_star, _, _, _, _, _, _ = jax.lax.while_loop(
            outer_cond, outer_body, (gl, gn, gs, fl, err, done, jnp.int32(0))
        )
        return gl_star

    return solve_chunk


def _solve_batched_gpu(
    cls_pairs: np.ndarray,
    shift_prods: np.ndarray,
    pad: int,
    cltol: float,
    maxiter: int,
    fix_monopole: bool,
) -> np.ndarray:
    """Batched FP64 cuBLAS DGEMM Gauss-Newton solver on GPU."""
    p_cnt, n = cls_pairs.shape
    with jax.enable_x64():
        fe, fo, bet, bot = _gpu_half_basis(n, n + pad)
        fe0, fo0, be0t, bo0t = _gpu_half_basis(n, n)
        nh = int(fe.shape[1])
        b_max = max(32, min(p_cnt, int(128_000_000 // max(nh, 1))))
        solve_chunk = _make_gpu_solver_fn(n, fix_monopole)
        out = np.empty((p_cnt, n), dtype=np.float64)
        for s in range(0, p_cnt, b_max):
            e = min(p_cnt, s + b_max)
            m = e - s
            if m == b_max:
                cl_j = jnp.asarray(cls_pairs[s:e], dtype=jnp.float64)
                sp_j = jnp.asarray(shift_prods[s:e], dtype=jnp.float64)[:, None]
                val_j = jnp.ones(b_max, dtype=bool)
            else:
                cl_b = np.zeros((b_max, n), dtype=np.float64)
                sp_b = np.ones((b_max, 1), dtype=np.float64)
                val_b = np.zeros(b_max, dtype=bool)
                cl_b[:m] = cls_pairs[s:e]
                sp_b[:m, 0] = shift_prods[s:e]
                val_b[:m] = True
                cl_j, sp_j, val_j = jnp.asarray(cl_b), jnp.asarray(sp_b), jnp.asarray(val_b)
            res = solve_chunk(cl_j, sp_j, val_j, fe, fo, bet, bot, fe0, fo0, be0t, bo0t, cltol, maxiter)
            out[s:e] = np.asarray(res[:m])
        return out
