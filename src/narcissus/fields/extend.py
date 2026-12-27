"""Conditional high-redshift lognormal extension of simulated matter shells.

Continues a set of base matter shells (for example, from an N-body or particle-mesh
lightcone ending around `z ~ 1.5 - 2`) out to last scattering with lognormal shells
drawn conditionally on the Gaussianised preceding shells in harmonic space (Fusari,
Jeffrey & Joachimi 2026, arXiv:2612.18793; reference code `glass.ext.extend`).

Every function is pure JAX with explicit harmonic white-noise `latents`, built on
`lognormal`, `condition`, and `sht`, and differentiable with respect to the base
shells, spectra, shifts, and latents.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from . import condition, lognormal, sht

__all__ = [
    "scale_factor_grid",
    "window_sizes_from_chi",
    "gaussianize_shells",
    "conditional_shell_weights",
    "extend_gaussian_alms",
    "extend_shells",
]


def scale_factor_grid(z_min: float, z_max: float, n_shells: int) -> np.ndarray:
    """Redshift edges of `n_shells` shells spaced uniformly in scale factor `a = 1 / (1 + z)`.

    Parameters
    ----------
    z_min, z_max
        Lower and upper redshift bounds (`z_min < z_max`).
    n_shells
        Number of shells.

    Returns
    -------
    np.ndarray
        Increasing redshift edges of shape `(n_shells + 1,)`.
    """
    a_max = 1.0 / (1.0 + float(z_min))
    a_min = 1.0 / (1.0 + float(z_max))
    a_edges = np.linspace(a_max, a_min, int(n_shells) + 1)
    return 1.0 / a_edges - 1.0


def window_sizes_from_chi(
    chi: np.ndarray | jax.Array,
    n_base: int,
    delta_chi: float,
    *,
    max_window: int | None = None,
) -> tuple[int, ...]:
    """Number of preceding shells within comoving distance `delta_chi` for each extension shell.

    Matches `glass.ext.extend`'s dynamic window: for each shell `s >= n_base`, counts
    immediately preceding shells with `chi[s] - chi[s - k] < delta_chi`, clamped to
    `[1, s]` (or `0` when `s == 0`) and capped at `max_window` when given.

    Parameters
    ----------
    chi
        Increasing comoving distances of all shells (base then extension), shape `(S,)`,
        in the same units as `delta_chi`.
    n_base
        Number of leading base shells.
    delta_chi
        Comoving correlation length.
    max_window
        Optional upper cap on the conditioning window size.

    Returns
    -------
    tuple of int
        Window size for each extension shell, length `S - n_base`.
    """
    chi_np = np.asarray(chi, dtype=np.float64)
    n_total = chi_np.shape[0]
    sizes: list[int] = []
    for s in range(int(n_base), n_total):
        if s == 0:
            sizes.append(0)
            continue
        k = 0
        for back in range(1, s + 1):
            if (chi_np[s] - chi_np[s - back]) >= delta_chi:
                break
            k = back
        cap = s if max_window is None else min(s, int(max_window))
        sizes.append(max(1, min(k, cap)))
    return tuple(sizes)


def gaussianize_shells(
    shells: ArrayLike,
    shifts: ArrayLike = 1.0,
    *,
    floor: float = 1e-12,
    zero_mean: bool = True,
) -> jax.Array:
    """Invert the shifted lognormal transform on matter overdensity shells.

    Computes `g = log(max(delta / shift + 1, floor))`, optionally subtracting the
    per-shell spatial mean. Because `log(delta / shift + 1) = log(delta + shift) - log(shift)`,
    the zero-mean map matches `glass.ext.extend.sampler.gaussian_from_shell` minus its mean.
    Differentiable wherever `delta / shift + 1 > floor`.

    Parameters
    ----------
    shells
        Overdensity maps, shape `(B, npix)` (HEALPix) or `(B, ntheta, nphi)` (GL).
    shifts
        Lognormal shift `lambda`, scalar or `(B,)`.
    floor
        Lower clamp on `delta / shift + 1` before the logarithm (protects empty N-body pixels
        with `delta = -1` when `shift = 1`).
    zero_mean
        Subtract each shell's mean pixel value (default `True`).

    Returns
    -------
    jax.Array
        Gaussianised maps with the same shape as `shells`.
    """
    shells = jnp.asarray(shells)
    n_base = shells.shape[0]
    shift_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=shells.dtype), (n_base,))
    shift_arr = shift_arr.reshape((n_base,) + (1,) * (shells.ndim - 1))
    arg = jnp.maximum(shells / shift_arr + 1.0, jnp.asarray(floor, dtype=shells.dtype))
    g = jnp.log(arg)
    if zero_mean:
        axes = tuple(range(1, g.ndim))
        g = g - jnp.mean(g, axis=axes, keepdims=True)
    return g


def _safe_sqrt(x: jax.Array) -> jax.Array:
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, jnp.ones_like(x))), jnp.zeros_like(x))


def conditional_shell_weights(
    gls: jax.Array,
    target_idx: int,
    k_prev: int,
    *,
    lmin: int = 0,
    ridge: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Per-multipole conditional Gaussian gain and innovation std for one shell.

    Given symmetric Gaussian spectra `gls` of shape `(S, S, nl)`, returns the linear
    gain `A_ell = Sigma_n^{-1} Sigma_12` of shape `(nl, k_prev)` predicting shell
    `target_idx` from the `k_prev` immediately preceding shells, and the conditional
    standard deviation `std_ell = sqrt(max(0, C_ss - Sigma_12 @ A_ell))` of shape `(nl,)`.
    Differentiable with respect to `gls`.

    Parameters
    ----------
    gls
        Symmetric Gaussian shell spectra, shape `(S, S, nl)`.
    target_idx
        Index `s` of the shell to draw.
    k_prev
        Number of immediately preceding shells to condition on (`0 <= k_prev <= s`).
    lmin
        Multipoles strictly below `lmin` are zeroed out (set `lmin=2` to match
        `glass.ext.extend`).
    ridge
        Relative diagonal stabilizer: adds `ridge * trace(Sigma_n) / k_prev * I` to
        `Sigma_n` before solving (default `0.0`; `glass.ext.extend` uses `1e-2`).

    Returns
    -------
    gain
        Conditional mean weights, shape `(nl, k_prev)`, ordered oldest to newest.
    std
        Conditional innovation standard deviation, shape `(nl,)`.
    """
    gls = jnp.asarray(gls)
    nl = gls.shape[-1]
    dtype = gls.dtype
    s = int(target_idx)
    k = int(k_prev)

    if k == 0:
        gain = jnp.zeros((nl, 0), dtype=dtype)
        std = _safe_sqrt(gls[s, s])
    else:
        sigma_n = jnp.moveaxis(gls[s - k : s, s - k : s, :], -1, 0)  # (nl, k, k)
        if ridge > 0.0:
            tr = jnp.trace(sigma_n, axis1=-2, axis2=-1) / float(k)  # (nl,)
            eye = jnp.eye(k, dtype=dtype)[None, :, :]
            sigma_n = sigma_n + (jnp.asarray(ridge, dtype=dtype) * tr)[:, None, None] * eye
        sigma_12 = jnp.moveaxis(gls[s - k : s, s : s + 1, :], -1, 0)  # (nl, k, 1)
        gain = condition._safe_solve_spd(sigma_n, sigma_12)[..., 0]  # (nl, k)
        v_sq = gls[s, s] - jnp.sum(sigma_12[..., 0] * gain, axis=-1)
        std = _safe_sqrt(v_sq)

    if lmin > 0:
        keep = (jnp.arange(nl) >= int(lmin)).astype(dtype)
        gain = gain * keep[:, None]
        std = std * keep
    return gain, std


def extend_gaussian_alms(
    base_alms: jax.Array,
    gls: jax.Array,
    latents: jax.Array,
    lmax: int | None = None,
    *,
    lmin: int = 0,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    window_sizes: tuple[int, ...] | list[int] | None = None,
    ridge: float = 0.0,
) -> jax.Array:
    """Draw Gaussian extension `alm`s sequentially conditioned on `base_alms`.

    Unlike `glass.ext.extend`, generated shells stay in harmonic space as they enter the
    conditioning window for subsequent shells, avoiding an extra round-trip SHT per shell.
    Differentiable with respect to `base_alms`, `gls`, and `latents`.

    Parameters
    ----------
    base_alms
        Complex Gaussian `alm`s of the `B` conditioning base shells, shape `(B, nalm)`.
    gls
        Symmetric Gaussian spectra of the `B` base shells followed by `E` extension shells,
        shape `(B + E, B + E, nl)`.
    latents
        Standard-normal real white-noise latents for the `E` extension shells, shape
        `(E, (lmax + 1)**2)` in the packing of `lognormal.white_noise_latents`.
    lmax
        Band limit (default `gls.shape[-1] - 1`).
    lmin
        Multipoles strictly below `lmin` are set to zero (default `0`; `2` matches
        `glass.ext.extend`).
    ncorr
        Largest preceding shell count used in the conditional draw (`None` conditions on
        all preceding shells). Ignored when `window_sizes` is given.
    ncorr_full_below_ell
        Below this multipole, condition on all preceding shells even when `ncorr` or
        `window_sizes` truncates (default `0`).
    window_sizes
        Explicit per-extension-shell conditioning window size of length `E` (e.g. from
        `window_sizes_from_chi`).
    ridge
        Relative diagonal stabilizer passed to `conditional_shell_weights` (default `0.0`).

    Returns
    -------
    jax.Array
        Complex Gaussian `alm`s of the `E` extension shells, shape `(E, nalm)`.
    """
    base_alms = jnp.asarray(base_alms)
    gls = jnp.asarray(gls)
    latents = jnp.asarray(latents)

    n_base = base_alms.shape[0]
    n_ext = latents.shape[0]
    n_total, _, nl = gls.shape
    if n_total != n_base + n_ext:
        raise ValueError(
            f"gls has {n_total} shells, expected n_base + n_ext = {n_base + n_ext}"
        )

    lmax_eff = nl - 1 if lmax is None else int(lmax)
    rdtype = sht._real_dtype(latents.dtype)
    cdtype = jnp.result_type(rdtype, jnp.complex64)
    gls_use = gls[:, :, : lmax_eff + 1]

    u = sht.real_to_complex_alm(latents, lmax_eff)  # (E, nalm)
    u_list = [x[0] for x in jnp.split(u, n_ext, axis=0)]
    all_alms = [x[0].astype(cdtype) for x in jnp.split(base_alms, n_base, axis=0)] if n_base > 0 else []

    ell, _ = sht.alm_ell_m(lmax_eff)
    ell_j = jnp.asarray(ell)
    l_cut = max(0, min(int(ncorr_full_below_ell), lmax_eff + 1))
    low_idx = np.flatnonzero(ell < l_cut) if l_cut > 0 else None
    ell_low = jnp.asarray(ell[low_idx]) if l_cut > 0 else None

    if window_sizes is not None:
        if len(window_sizes) != n_ext:
            raise ValueError(f"window_sizes has length {len(window_sizes)}, expected {n_ext}")
        k_list = [int(k) for k in window_sizes]
    else:
        k_list = [
            (n_base + e) if ncorr is None else min(n_base + e, int(ncorr))
            for e in range(n_ext)
        ]

    ext_alms: list[jax.Array] = []
    for e in range(n_ext):
        s = n_base + e
        k_hi = k_list[e] if l_cut < lmax_eff + 1 else s
        if l_cut == 0 or k_hi == s:
            gain, std = conditional_shell_weights(gls_use, s, k_hi, lmin=lmin, ridge=ridge)
            gain_r = gain.astype(rdtype)
            std_r = std.astype(rdtype)
            acc = u_list[e] * std_r[ell_j]
            for r in range(k_hi):
                acc = acc + all_alms[s - k_hi + r] * gain_r[ell_j, r]
        else:
            gain_hi, std_hi = conditional_shell_weights(
                gls_use[:, :, l_cut:], s, k_hi, lmin=max(0, lmin - l_cut), ridge=ridge
            )
            gain_pad = jnp.concatenate(
                [jnp.zeros((l_cut, k_hi), dtype=rdtype), gain_hi.astype(rdtype)], axis=0
            )
            std_pad = jnp.concatenate(
                [jnp.zeros((l_cut,), dtype=rdtype), std_hi.astype(rdtype)], axis=0
            )
            acc = u_list[e] * std_pad[ell_j]
            for r in range(k_hi):
                acc = acc + all_alms[s - k_hi + r] * gain_pad[ell_j, r]

            gain_lo, std_lo = conditional_shell_weights(
                gls_use[:, :, :l_cut], s, s, lmin=lmin, ridge=ridge
            )
            gain_lo_r = gain_lo.astype(rdtype)
            std_lo_r = std_lo.astype(rdtype)
            low_val = u_list[e][low_idx] * std_lo_r[ell_low]
            for r in range(s):
                low_val = low_val + all_alms[r][low_idx] * gain_lo_r[ell_low, r]
            acc = acc.at[low_idx].set(low_val)

        all_alms.append(acc)
        ext_alms.append(acc)

    return jnp.stack(ext_alms, axis=0)


def extend_shells(
    base_shells: jax.Array,
    shell_cls: jax.Array,
    latents: jax.Array,
    nside: int | None = None,
    *,
    shifts: float | jax.Array = 1.0,
    lmax: int | None = None,
    lmin: int = 0,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    chi: np.ndarray | jax.Array | None = None,
    delta_chi: float | None = None,
    ridge: float = 0.0,
    floor: float = 1e-12,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool = True,
    niter: int = 3,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    nthreads: int = 1,
    device: str = "auto",
) -> jax.Array:
    """Generate correlated lognormal extension shells conditioned on `base_shells`.

    Composes `lognormal.solve_gaussian_spectra`, `gaussianize_shells`, `sht.map2alm`,
    `extend_gaussian_alms`, and `lognormal.gaussian_alms_to_lognormal_shells`.
    Differentiable with respect to `base_shells`, `shell_cls`, `shifts`, and `latents`.

    Parameters
    ----------
    base_shells
        Conditioning base overdensity maps, shape `(B, npix)` (HEALPix) or
        `(B, ntheta, nphi)` (GL). Pass only the last `B` base shells needed for
        conditioning (not the entire low-redshift lightcone).
    shell_cls
        Symmetric target lognormal spectra for the `B` base shells followed by `E`
        extension shells, shape `(B + E, B + E, nl)`.
    latents
        Standard-normal real white noise for the `E` extension shells, shape
        `(E, (lmax + 1)**2)`, from `lognormal.white_noise_latents`.
    nside
        HEALPix resolution (inferred from `base_shells` when `grid="healpix"`).
    shifts
        Lognormal shift `lambda`, scalar or `(B + E,)`.
    lmax
        Band limit (default `nl - 1`).
    lmin
        Multipoles strictly below `lmin` are zeroed in the extension shells (default `0`).
    ncorr, ncorr_full_below_ell
        Banding of the Gaussian solve and conditional draw, as in `lognormal.lognormal_shells`.
    chi, delta_chi
        Optional comoving distances `(B + E,)` and correlation length for dynamic
        per-shell conditioning windows (`window_sizes_from_chi`).
    ridge
        Relative diagonal stabilizer passed to `conditional_shell_weights` (default `0.0`).
    floor
        Lower clamp on `delta / shift + 1` in `gaussianize_shells`.
    pad, cltol, maxiter, fix_monopole
        Settings of `lognormal.solve_gaussian_spectra`.
    niter
        Richardson iteration count for `sht.map2alm` on HEALPix base shells.
    grid
        `"healpix"` or `"GL"`.
    gl_oversample
        Ring oversampling of the Gauss-Legendre grid.
    dtype
        Real dtype of the output maps (default: that of `latents`).
    nthreads
        Threads for the transforms and solver.
    device
        Where the solver and the Gauss-Legendre transforms run: `"auto"`, `"cpu"` or `"gpu"` (see `sht`).

    Returns
    -------
    jax.Array
        Extension overdensity maps, shape `(E, 12 * nside**2)` for HEALPix or
        `(E, ntheta, nphi)` for GL.
    """
    base_shells = jnp.asarray(base_shells)
    shell_cls = jnp.asarray(shell_cls)
    latents = jnp.asarray(latents)

    n_base = base_shells.shape[0]
    n_ext = latents.shape[0]
    n_total = n_base + n_ext
    lmax_eff = shell_cls.shape[-1] - 1 if lmax is None else int(lmax)

    grid_key = grid.lower()
    if grid_key == "healpix" and nside is None and n_base > 0:
        nside = sht.npix2nside(base_shells.shape[-1])

    window_sizes = None
    solve_ncorr = ncorr
    if delta_chi is not None:
        if chi is None:
            raise ValueError("chi is required when delta_chi is set")
        window_sizes = window_sizes_from_chi(chi, n_base, float(delta_chi), max_window=ncorr)
        solve_ncorr = max(window_sizes) if window_sizes else 0

    solve_dtype = jnp.float64 if jax.config.jax_enable_x64 else shell_cls.dtype
    shifts_solve = jnp.broadcast_to(jnp.asarray(shifts, dtype=solve_dtype), (n_total,))
    gls = lognormal.solve_gaussian_spectra(
        shell_cls[:, :, : lmax_eff + 1].astype(solve_dtype),
        shifts=shifts_solve,
        ncorr=solve_ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        pad=pad,
        cltol=cltol,
        maxiter=maxiter,
        fix_monopole=fix_monopole,
        nthreads=nthreads,
        device=device,
    )

    target_dtype = sht._real_dtype(latents.dtype) if dtype is None else jnp.dtype(dtype)
    shifts_out = jnp.broadcast_to(jnp.asarray(shifts, dtype=target_dtype), (n_total,))

    if n_base > 0:
        base_g = gaussianize_shells(
            base_shells.astype(target_dtype), shifts=shifts_out[:n_base], floor=floor
        )
        g_list = [x[0] for x in jnp.split(base_g, n_base, axis=0)]
        if grid_key == "gl":
            base_alms = jnp.stack(
                [
                    sht.map2alm_gl(g, lmax_eff, spin=0, nthreads=nthreads, device=device)
                    for g in g_list
                ],
                axis=0,
            )
        else:
            base_alms = jnp.stack(
                [
                    sht.map2alm(g, lmax_eff, spin=0, niter=niter, nthreads=nthreads)
                    for g in g_list
                ],
                axis=0,
            )
    else:
        cdtype = jnp.result_type(target_dtype, jnp.complex64)
        base_alms = jnp.zeros((0, sht.nalm(lmax_eff)), dtype=cdtype)

    ext_alms = extend_gaussian_alms(
        base_alms,
        gls,
        latents.astype(target_dtype),
        lmax=lmax_eff,
        lmin=lmin,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        window_sizes=window_sizes,
        ridge=ridge,
    )
    ext_var = lognormal.cl2var(
        jnp.diagonal(gls[n_base:, n_base:], axis1=0, axis2=1).T
    ).astype(target_dtype)
    return lognormal.gaussian_alms_to_lognormal_shells(
        ext_alms,
        ext_var,
        nside,
        lmax=lmax_eff,
        shifts=shifts_out[n_base:],
        grid=grid,
        gl_oversample=gl_oversample,
        nthreads=nthreads,
        device=device,
    )
