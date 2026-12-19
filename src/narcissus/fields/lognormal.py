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

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import math

import ducc0
import jax
import jax.numpy as jnp
from jaxbind import get_linear_call, load_kwargs
import numpy as np

from . import sht

__all__ = [
    "CORRELATION_FLOOR",
    "lognormal_shells",
    "white_noise_latents",
    "solve_gaussian_spectra",
    "solve_gaussian_spectrum",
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
    shell_cls: jax.Array,
    shifts: float | jax.Array = 1.0,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool = True,
    nthreads: int = 1,
) -> jax.Array:
    """Solve for the symmetric matrix of Gaussian shell spectra.

    Solves each shell pair `(i, j)` with `i - j <= ncorr` (all pairs when `ncorr` is
    `None`) over all multipoles, with `solve_gaussian_spectrum`, and zeroes pairs beyond
    `ncorr`. When `ncorr_full_below_ell > 0` and `ncorr` truncates, the distant pairs are
    solved below `ncorr_full_below_ell`, so the low-multipole full Cholesky keeps their
    (negative) correlations. Called eagerly with `nthreads > 1`, independent pairs are
    solved in parallel threads. Differentiable with respect to `shell_cls` and `shifts`.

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
    # Each task solves pair (i, j) over its first n multipoles: the band to lmax,
    # distant pairs only below l_cut.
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
        # Eager: skip all-zero pairs. With nthreads > 1, solve pairs concurrently with one
        # thread each; ducc0's 1D Legendre transform has high per-call barrier overhead.
        cls_np = np.asarray(shell_cls)
        shifts_np = np.asarray(shifts_arr)
        tasks = [t for t in tasks if np.any(cls_np[t[0], t[1], : t[2]] != 0.0)]
        nthreads_i = max(1, int(nthreads))

        def _solve_task(t):
            i, j, n = t
            cl = jnp.asarray(cls_np[i, j, :n])
            sp = jnp.asarray(shifts_np[i] * shifts_np[j], dtype=shell_cls.dtype)
            return t, np.asarray(_solve(cl, sp, n, 1 if nthreads_i > 1 else nthreads_i))

        gls_np = np.zeros_like(cls_np)
        if tasks:
            results = [_solve_task(tasks[0])]  # compile once before fanning out
            if nthreads_i > 1 and len(tasks) > 1:
                with ThreadPoolExecutor(max_workers=min(nthreads_i, len(tasks) - 1)) as pool:
                    results += list(pool.map(_solve_task, tasks[1:]))
            else:
                results += [_solve_task(t) for t in tasks[1:]]
            for (i, j, n), gl in results:
                gls_np[i, j, :n] = gl
                gls_np[j, i, :n] = gl
        return jnp.asarray(gls_np)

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


def ensure_positive_definite(
    gls: jax.Array,
    *,
    floor: float = CORRELATION_FLOOR,
) -> tuple[jax.Array, jax.Array]:
    """Shrink shell cross-spectra where the Gaussian correlation matrix dips below `floor`.

    Thin neighbouring shells are strongly lognormal on small scales, where their
    Gaussianised correlations can lose positive definiteness. At each multipole where
    the smallest eigenvalue of the correlation matrix falls below `floor`, every
    cross-spectrum is scaled by the one factor that raises it to `floor`; auto-spectra
    never change. Differentiable with respect to `gls`.

    Parameters
    ----------
    gls
        Symmetric Gaussian spectra, shape `(S, S, nl)`.
    floor
        Smallest eigenvalue allowed.

    Returns
    -------
    gls_pd
        Regularised spectra, shape `(S, S, nl)`.
    factor
        Cross-spectrum scaling at each multipole, shape `(nl,)`, in `(0, 1]`.
    """
    gls = jnp.asarray(gls)
    dtype = gls.dtype
    n_shells = gls.shape[0]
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
    shifts: float | jax.Array = 1.0,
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


def _safe_cholesky_per_ell(gls: jax.Array) -> jax.Array:
    """Lower-triangular Cholesky factor `(nl, S, S)` of `gls` (`(S, S, nl)`), zero for empty shells."""
    g = jnp.moveaxis(gls, -1, 0)
    n_shells = g.shape[-1]
    diag = jnp.diagonal(g, axis1=-2, axis2=-1)  # (nl, S)
    active = diag > 0.0
    active2d = active[:, :, None] & active[:, None, :]
    eye = jnp.eye(n_shells, dtype=g.dtype)[None, :, :]
    g_safe = jnp.where(active2d, g, 0.0) + jnp.where(active[:, :, None], 0.0, eye)
    chol_safe = batched_cholesky(g_safe)
    return jnp.where(active[:, :, None], chol_safe, 0.0)


def _oversampled_gl_shape(lmax: int, gen_lmax: int, gl_oversample: float) -> tuple[int, int]:
    """`(ntheta, nphi)` of a GL grid on which `gen_lmax` quadratic products do not alias below `lmax`.

    Enforces `2 ntheta - 1 >= 2 gen_lmax + lmax`.
    """
    l_eff = max(math.ceil(gl_oversample * gen_lmax), gen_lmax + (lmax + 1) // 2)
    return sht.gl_shape(l_eff, oversample=1.0)
