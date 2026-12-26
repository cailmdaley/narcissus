"""Clustered galaxy catalogues from spherical matter shells.

Turns the matter shells of a `narcissus` lightcone into the galaxy samples of a
3x2pt analysis. The expected count of galaxies per HEALPix pixel
(`expected_counts`) is a differentiable function of the matter field, the
galaxy bias, the redshift distribution `n(z)`, the magnification slope and the
visibility. `sample_galaxies` draws a discrete catalogue from it: Poisson
counts, positions either uniform within pixels or following the band-limited
field exactly (rejection against a per-pixel envelope), and true redshifts by
exact inversion of the shell-restricted `n(z)`. The catalogue can then be moved
to redshift space (`shell_velocities`, `observed_redshifts`) and lensed
(`lens_galaxies`: deflection, convergence, shear and magnification at each
galaxy's own redshift), and a halo-occupation prescription places central and
satellite galaxies in haloes drawn from the same shells
(`sample_halo_galaxies`).

Every random draw is driven by an explicit JAX PRNG key and is reproducible
independently of the number of threads.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import math
from typing import Any, Callable, Literal, Sequence
import warnings

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from ..contracts.truth import Spin2Convention
from ..cosmology.theory import C_KMS, Cosmology, RadialWindow, comoving_distance, hubble_e, linear_growth
from ..fields import _gpu_sht, sht

__all__ = [
    "ARCMIN2_SPHERE",
    "GalaxyCatalog",
    "LensedGalaxies",
    "restrict_nz",
    "shell_weights",
    "effective_bias",
    "shell_average",
    "project_shells",
    "linear_bias",
    "loglinear_bias",
    "quadratic_bias",
    "hybrid_bias",
    "fit_hybrid_bias",
    "bias_closure",
    "stein_bias_correction",
    "tidal_field",
    "expected_counts",
    "sample_galaxies",
    "sample_galaxies_from_alm",
    "sample_redshifts",
    "sample_uniform_randoms",
    "shell_velocities",
    "observed_redshifts",
    "lens_galaxies",
    "HaloGalaxyCatalog",
    "populate_halos_hod",
    "sample_halo_galaxies",
]

ARCMIN2_SPHERE = (4.0 * math.pi) * (180.0 / math.pi) ** 2 * 3600.0
"""Solid angle of the full sphere in square arcminutes."""

BiasModel = Literal["linear", "loglinear", "quadratic"] | Callable[..., np.ndarray]
ShellParam = float | Callable[[np.ndarray], np.ndarray] | np.ndarray | jax.Array

_CHUNK = 1 << 18
_ENVELOPE_MARGIN = 1.25
_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)


@dataclass(frozen=True)
class GalaxyCatalog:
    """Galaxy catalogue drawn from lightcone matter shells.

    Attributes
    ----------
    ra, dec
        Positions in degrees (`ra` in `[0, 360)`, `dec` in `[-90, 90]`), shape `(N,)`.
    z
        True (cosmological) redshifts, shape `(N,)`.
    shell
        0-indexed matter shell each galaxy was drawn from, shape `(N,)`.
    shell_counts
        Number of galaxies drawn in each shell, shape `(S,)`.
    """

    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    shell: np.ndarray
    shell_counts: np.ndarray

    @property
    def size(self) -> int:
        return int(self.ra.shape[0])


@dataclass(frozen=True)
class HaloGalaxyCatalog(GalaxyCatalog):
    """Galaxy catalogue from a halo-occupation draw (`sample_halo_galaxies`).

    Attributes
    ----------
    central
        `True` for central galaxies, `False` for satellites, shape `(N,)`.
    halo
        Index of the host halo within this draw, shape `(N,)`.
    halo_mass
        Host halo mass `M_200m` in solar masses, shape `(N,)`.
    v_los
        Line-of-sight virial velocity in units of `c` (zero for centrals),
        shape `(N,)`; pass to `observed_redshifts` for fingers of god.
    host_ra, host_dec
        Position of the host halo's centre in degrees, shape `(N,)`; the
        satellites' radial alignment template is
        `halo_alignments.satellite_radial_unit(ra, dec, host_ra, host_dec)`.
    """

    central: np.ndarray
    halo: np.ndarray
    halo_mass: np.ndarray
    v_los: np.ndarray
    host_ra: np.ndarray
    host_dec: np.ndarray


@dataclass(frozen=True)
class LensedGalaxies:
    """Lensing quantities at each galaxy's own source redshift (`lens_galaxies`).

    Attributes
    ----------
    ra, dec
        Observed (deflected) positions in degrees, shape `(N,)`.
    kappa
        Convergence, shape `(N,)`.
    gamma1, gamma2
        Shear components in the `spin2` convention, shape `(N,)`.
    magnification
        `mu = 1 / ((1 - kappa)^2 - |gamma|^2)`, shape `(N,)`: multiply fluxes by
        `mu` and sizes by `sqrt(mu)`.
    spin2
        Spin-2 sign convention of `(gamma1, gamma2)` (`Spin2Convention.IAU` or
        `Spin2Convention.HEALPIX`).
    """

    ra: np.ndarray
    dec: np.ndarray
    kappa: np.ndarray
    gamma1: np.ndarray
    gamma2: np.ndarray
    magnification: np.ndarray
    spin2: Spin2Convention = Spin2Convention.IAU


# ---------------------------------------------------------------------------
# Redshift distributions per shell
# ---------------------------------------------------------------------------


def restrict_nz(
    z: ArrayLike,
    nz: ArrayLike,
    shell: RadialWindow,
) -> tuple[np.ndarray, ArrayLike]:
    """Restrict a redshift distribution to a shell window, `n_s(z) = W_s(z) n(z)`.

    Evaluates the product on the union of the `z` grid (inside the window
    support) and the window nodes `shell.za`, matching `glass.restrict`.
    Differentiable with respect to `nz`.

    Returns
    -------
    z_s, nz_s
        Union grid (NumPy) and restricted distribution on it (JAX if `nz` is JAX).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    za = np.asarray(shell.za, dtype=np.float64)
    wa = np.asarray(shell.wa, dtype=np.float64)
    in_shell = (z_arr >= za[0]) & (z_arr <= za[-1])
    z_union = np.unique(np.concatenate([za, z_arr[in_shell]]))
    w_union = np.interp(z_union, za, wa, left=0.0, right=0.0)
    if isinstance(nz, jax.Array):
        return z_union, jnp.interp(z_union, z_arr, nz, left=0.0, right=0.0) * w_union
    nz_union = np.interp(z_union, z_arr, np.asarray(nz, dtype=np.float64), left=0.0, right=0.0)
    return z_union, nz_union * w_union


def effective_bias(
    z: np.ndarray | jax.Array,
    bz: np.ndarray | jax.Array,
    shell: RadialWindow,
    *,
    nz: np.ndarray | jax.Array | None = None,
) -> float:
    """Window-averaged (and optionally `n(z)`-weighted) bias of a shell (`glass.effective_bias`)."""
    z_arr = np.asarray(z, dtype=np.float64)
    bz_arr = np.asarray(bz, dtype=np.float64)
    if nz is None:
        nz = np.ones_like(z_arr)
        za = np.asarray(shell.za, dtype=np.float64)
        z_arr = np.unique(np.concatenate([za, z_arr]))
        bz_arr = np.interp(z_arr, np.asarray(z, dtype=np.float64), bz_arr)
        nz = np.ones_like(z_arr)
    z_u, w_u = restrict_nz(z_arr, np.asarray(nz, dtype=np.float64), shell)
    norm = float(np.trapezoid(w_u, z_u))
    if norm <= 0.0:
        return float(np.interp(float(shell.zeff), z_arr, bz_arr))
    return float(np.trapezoid(np.interp(z_u, z_arr, bz_arr) * w_u, z_u) / norm)


def shell_average(
    param: ShellParam,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
) -> jax.Array:
    """Per-shell value of a redshift-dependent parameter, shape `(S,)`.

    A scalar is broadcast; a length-`S` array is returned as is; a callable
    `f(z)` is averaged over each shell with weight `n_s(z) = W_s(z) n(z)` (at the
    shell's effective redshift where `n_s` vanishes). Differentiable with respect
    to `nz`, to array values, and to any JAX parameters a callable closes over.
    """
    n_shells = len(shells)
    if callable(param):
        vals = []
        for sh in shells:
            z_s, nz_s = restrict_nz(z_nz, jnp.asarray(nz), sh)
            norm = jnp.trapezoid(nz_s, z_s)
            f_s = jnp.asarray(param(z_s))
            f_eff = jnp.asarray(param(np.asarray([float(sh.zeff)])))[0]
            safe = jnp.where(norm > 0.0, norm, 1.0)
            vals.append(jnp.where(norm > 0.0, jnp.trapezoid(f_s * nz_s, z_s) / safe, f_eff))
        return jnp.stack(vals)
    arr = jnp.asarray(param, dtype=jnp.result_type(float))
    if arr.ndim == 0:
        return jnp.full((n_shells,), arr)
    if arr.shape != (n_shells,):
        raise ValueError(f"Expected scalar, callable, or length-{n_shells} array; got shape {arr.shape}")
    return arr


def _shell_densities(
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float | jax.Array,
) -> jax.Array:
    """Surface density per shell `ngal * int n_s / sum_s int n_s` in arcmin^-2, shape `(S,)`."""
    nz_j = jnp.asarray(nz)
    weights = []
    for sh in shells:
        z_s, nz_s = restrict_nz(z_nz, nz_j, sh)
        weights.append(jnp.trapezoid(nz_s, z_s))
    w = jnp.stack(weights)
    return jnp.asarray(ngal) * w / jnp.sum(w)


def shell_weights(
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float | jax.Array = 1.0,
) -> jax.Array:
    """Normalised shell weights `ngal * int W_s(z) n(z) dz / sum_s int W_s(z) n(z) dz`, shape `(S,)`.

    Differentiable with respect to `nz` and `ngal`. For overlapping triangular shells where
    deconvolving the triangle kernel matters, prefer `cosmology.theory.partition_nz(..., method="nnls")`.
    """
    return _shell_densities(shells, z_nz, nz, ngal)


# @sc [decision:galaxies_and_survey.galaxy_bias_model,label:ordering] project-before-linear-bias
# Shell overdensities project onto n(z) before applying linear bias to avoid per-shell max(1 + b*delta, 0) rectification bias.
def project_shells(
    fields: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
) -> tuple[np.ndarray | jax.Array, list[RadialWindow]]:
    """Project shell fields `(S, ...)` onto a tomographic redshift distribution `n(z)`.

    Forms the normalised shell-weighted sum `sum_s p_s fields[s]` with
    `p_s = int W_s(z) n(z) dz / sum_{s'} int W_{s'}(z) n(z) dz`, and returns
    `(projected, [bin_window])` with leading axis `1` ready for `expected_counts`
    or `sample_galaxies`.

    Projecting onto a tomographic lens bin before applying `linear_bias` avoids
    the per-shell rectification bias (`max(1 + b delta_s, 0)`) that occurs on
    thin nonlinear lognormal shells when `b > 1` and `std(delta_s) ~ 1`. Works
    on HEALPix maps, Gauss-Legendre maps, or harmonic coefficients (`delta_alm`),
    and is differentiable with respect to `fields` and `nz`.
    """
    n_shells = len(shells)
    if fields.shape[0] != n_shells:
        raise ValueError(f"Expected {n_shells} shells along axis 0, got shape {fields.shape}")
    use_jax = isinstance(fields, jax.Array) or isinstance(nz, jax.Array)
    weights = _shell_densities(shells, z_nz, nz, 1.0)
    if use_jax:
        w = weights.astype(fields.dtype) if jnp.iscomplexobj(fields) else weights.astype(jnp.result_type(fields, weights))
        proj = jnp.tensordot(w, jnp.asarray(fields), axes=(0, 0))[None]
    else:
        w_np = np.asarray(weights, dtype=np.float64)
        proj = np.tensordot(w_np, np.asarray(fields), axes=(0, 0))[None]
    z_j = jnp.asarray(z_nz, dtype=jnp.float64)
    nz_j = jnp.asarray(nz, dtype=jnp.float64)
    norm = jnp.trapezoid(nz_j, z_j)
    mid = 0.5 * (z_j[0] + z_j[-1])
    zeff = jnp.where(norm > 0.0, jnp.trapezoid(z_j * nz_j, z_j) / jnp.where(norm > 0.0, norm, 1.0), mid)
    if not isinstance(nz, jax.Array):
        zeff = float(zeff)
    win = RadialWindow(za=z_j, wa=nz_j, zeff=zeff)
    return proj, [win]


# ---------------------------------------------------------------------------
# Bias models
# ---------------------------------------------------------------------------


def _xp(*arrays):
    return jnp if any(isinstance(a, jax.Array) for a in arrays) else np


def linear_bias(delta, b1):
    """Linear bias `delta_g = b1 * delta` (`glass.linear_bias`). Differentiable."""
    return b1 * delta


def loglinear_bias(delta, b1):
    """Log-linear bias `1 + delta_g = (1 + delta)^b1` (`glass.loglinear_bias`). Differentiable."""
    xp = _xp(delta, b1)
    return xp.expm1(b1 * xp.log1p(xp.maximum(delta, -1.0 + 1e-15)))


def quadratic_bias(delta, b1, b2, bs2=0.0, *, s2=None, delta2_mean=None, s2_mean=None):
    """Second-order local and tidal bias on a shell.

    `delta_g = b1 delta + (b2 / 2) (delta^2 - <delta^2>) + (bs2 / 2) (s^2 - <s^2>)`,
    where `s^2 = s_ab s_ab` is the squared traceless tidal tensor of the shell's
    angular density field (`tidal_field`). The means default to the averages
    of the given maps, so `<delta_g> = 0` over the full sky. Differentiable.

    Parameters
    ----------
    delta
        Matter overdensity, any shape.
    b1, b2, bs2
        Linear, quadratic and tidal bias coefficients.
    s2
        Squared tidal field `s^2` with the shape of `delta` (required when `bs2 != 0`).
    delta2_mean, s2_mean
        Means `<delta^2>` and `<s^2>` to subtract (default: the means of the inputs).
    """
    xp = _xp(delta, b1, b2, bs2, s2)
    d2m = xp.mean(delta * delta) if delta2_mean is None else delta2_mean
    out = b1 * delta + 0.5 * b2 * (delta * delta - d2m)
    if s2 is not None:
        s2m = xp.mean(s2) if s2_mean is None else s2_mean
        out = out + 0.5 * bs2 * (s2 - s2m)
    return out


def hybrid_bias(basis: dict, b1=0.0, b2=0.0, bs=0.0, bnabla=0.0) -> jax.Array:
    """Galaxy overdensity of hybrid Lagrangian bias from painted operator shells.

    `delta_g = (1 + delta_m) - 1 + b1 O_delta + (b2 / 2) O_delta2 + bs O_s2 + bnabla O_nabla2delta`,
    where each `O` is a shell of particles weighted by that operator of the linear field
    at their Lagrangian position and advected by the full particle displacement
    (`nbody.lpt_shells` or `nbody.pm_shells` with `operators`): the galaxy weight is
    `1 + b1 delta_L + (b2 / 2)(delta_L^2 - sigma^2) + bs (s^2 - <s^2>) + bnabla laplacian delta_L`.
    These are Lagrangian biases in the convention of `anzu` and `aemulus_heft`;
    on large scales the Eulerian ones of `spectra.NumberCounts` are `1 + b1`,
    `b2 + 8/21 b1`, `2 bs - 4/7 b1` and `bk2 = -bnabla` (the `bnabla` term is
    `-bnabla k^2 delta_L` in Fourier space). A nonzero coefficient whose operator is
    missing from `basis` raises; a traced coefficient counts as nonzero. Linear in the
    coefficients, which may be scalars or per-shell `(S,)` arrays, and differentiable.

    Parameters
    ----------
    basis
        Dict of `(S, npix)` basis shells with keys `"1"` and those of the nonzero terms.
    b1, b2, bs, bnabla
        Lagrangian bias coefficients; `bnabla` in Mpc^2.

    Returns
    -------
    delta_g
        `(S, npix)`; pass it to `expected_counts` as `deltas` with the default linear
        bias of one, which clips `1 + delta_g` at zero.
    """
    out = basis["1"] - 1.0
    for name, c in (("delta", b1), ("delta2", b2), ("s2", bs), ("nabla2delta", bnabla)):
        if name not in basis:
            if isinstance(c, jax.core.Tracer) or np.any(np.asarray(c)):
                raise ValueError(f"the {name!r} coefficient is nonzero but basis has no {name!r} shell; paint it with operators")
            continue
        c = jnp.asarray(c) * (0.5 if name == "delta2" else 1.0)
        out = out + (c[:, None] if c.ndim else c) * basis[name]
    return out


_BIAS_PARAM_NAMES = {"delta": "b1", "delta2": "b2", "s2": "bs", "nabla2delta": "bnabla"}


def _as_ensemble(arr: ArrayLike) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a[None, :] if a.ndim == 1 else a


def _solve_bias_from_alms(
    op_alms: dict[str, np.ndarray],
    target_alm: np.ndarray,
    matter_alm: np.ndarray,
    operators: Sequence[str],
    lmin: int,
    lmax: int,
    alm2cl_fn,
) -> dict[str, float]:
    n_ops = len(operators)
    ell = np.arange(lmax + 1, dtype=np.float64)
    w = np.where((ell >= lmin) & (ell <= lmax), 2.0 * ell + 1.0, 0.0)
    scales = [0.5 if op == "delta2" else 1.0 for op in operators]
    y_alm = target_alm - matter_alm

    mat = np.zeros((n_ops, n_ops), dtype=np.float64)
    rhs = np.zeros(n_ops, dtype=np.float64)
    for i, op_i in enumerate(operators):
        rhs[i] = scales[i] * float(np.sum(np.asarray(alm2cl_fn(op_alms[op_i], y_alm))[:, : lmax + 1] * w))
        for j in range(i, n_ops):
            val = scales[i] * scales[j] * float(
                np.sum(np.asarray(alm2cl_fn(op_alms[op_i], op_alms[operators[j]]))[:, : lmax + 1] * w)
            )
            mat[i, j] = mat[j, i] = val
    sol = np.linalg.solve(mat, rhs)
    coef = {"b1": 0.0, "b2": 0.0, "bs": 0.0, "bnabla": 0.0}
    for op, val in zip(operators, sol):
        coef[_BIAS_PARAM_NAMES[op]] = float(val)
    return coef


def fit_hybrid_bias(
    basis: Mapping[str, ArrayLike],
    delta_g: ArrayLike,
    *,
    lmax: int,
    lmin: int = 2,
    operators: Sequence[str] = ("delta", "delta2", "s2", "nabla2delta"),
    niter: int = 0,
    nthreads: int = 1,
) -> dict[str, float]:
    """Fit `hybrid_bias` coefficients `(b1, b2, bs, bnabla)` by field-level harmonic least squares.

    Minimises `sum_{r, l} (2 l + 1) C_l(delta_g - delta_g_model)` over `lmin <= l <= lmax`
    across one map `(npix,)` or an ensemble `(n_real, npix)` of HEALPix RING maps.
    Coefficients for operators omitted from `operators` are returned as `0.0`.
    """
    from ..fields import sht

    lmax = int(lmax)
    dg = _as_ensemble(delta_g)
    dm = _as_ensemble(basis["1"]) - 1.0
    to_alm = lambda maps: np.stack(  # noqa: E731
        [np.asarray(sht.map2alm(jnp.asarray(m), lmax, spin=0, niter=niter, nthreads=nthreads)) for m in maps], axis=0
    )
    op_alms = {op: to_alm(_as_ensemble(basis[op])) for op in operators}
    alm2cl_fn = lambda a, b: np.asarray(sht.alm2cl(jnp.asarray(a), jnp.asarray(b), lmax=lmax), dtype=np.float64)  # noqa: E731
    return _solve_bias_from_alms(op_alms, to_alm(dg), to_alm(dm), operators, int(lmin), lmax, alm2cl_fn)


def bias_closure(
    basis: Mapping[str, ArrayLike],
    delta_g: ArrayLike,
    ell_edges: ArrayLike,
    *,
    lmax: int,
    lmin_fit: int = 2,
    lmax_fit: int | None = None,
    shot_noise: ArrayLike | None = None,
    operators: Sequence[str] = ("delta", "delta2", "s2", "nabla2delta"),
    niter: int = 0,
    nthreads: int = 1,
) -> dict[str, Any]:
    """Fit `hybrid_bias` to an oracle galaxy field (such as an HOD draw) and compare spectra.

    Fits `(b1, b2, bs, bnabla)` on `lmin_fit <= l <= lmax_fit` via field-level harmonic least
    squares, then computes ensemble-mean binned auto-spectra `C_l^{gg}`, galaxy-matter
    cross-spectra `C_l^{gm}`, error spectra `C_l^{err} = C_l(delta_g - delta_g_model)`,
    matter spectra `C_l^{mm}`, cross-correlation coefficients, and standard errors of the
    mean across realizations. When `shot_noise` is given (scalar or `(n_real,)`), subtracts
    it from `cl_gg_oracle` and `cl_err`, and returns the fitted mean excess stochasticity
    `c_shot` over the fit range.
    """
    from ..fields import sht

    lmax = int(lmax)
    lmax_f = lmax if lmax_fit is None else int(lmax_fit)
    dg = _as_ensemble(delta_g)
    n_real = dg.shape[0]
    dm = _as_ensemble(basis["1"]) - 1.0
    to_alm = lambda maps: np.stack(  # noqa: E731
        [np.asarray(sht.map2alm(jnp.asarray(m), lmax, spin=0, niter=niter, nthreads=nthreads)) for m in maps], axis=0
    )
    dg_alm = to_alm(dg)
    dm_alm = to_alm(dm)
    op_alms = {op: to_alm(_as_ensemble(basis[op])) for op in operators}
    alm2cl_fn = lambda a, b=None: np.asarray(  # noqa: E731
        sht.alm2cl(jnp.asarray(a), None if b is None else jnp.asarray(b), lmax=lmax), dtype=np.float64
    )

    coef = _solve_bias_from_alms(op_alms, dg_alm, dm_alm, operators, int(lmin_fit), lmax_f, alm2cl_fn)
    model_alm = dm_alm.copy()
    for op in operators:
        scale = 0.5 if op == "delta2" else 1.0
        model_alm = model_alm + (scale * coef[_BIAS_PARAM_NAMES[op]]) * op_alms[op]

    shot = np.zeros(n_real, dtype=np.float64) if shot_noise is None else np.broadcast_to(np.asarray(shot_noise, dtype=np.float64), (n_real,))
    cl_gg_ora = alm2cl_fn(dg_alm) - shot[:, None]
    cl_gg_mod = alm2cl_fn(model_alm)
    cl_gm_ora = alm2cl_fn(dg_alm, dm_alm)
    cl_gm_mod = alm2cl_fn(model_alm, dm_alm)
    cl_mm = alm2cl_fn(dm_alm)
    cl_err = alm2cl_fn(dg_alm - model_alm) - shot[:, None]
    cl_om = alm2cl_fn(dg_alm, model_alm)

    ell = np.arange(lmax + 1, dtype=np.float64)
    w_fit = np.where((ell >= lmin_fit) & (ell <= lmax_f), 2.0 * ell + 1.0, 0.0)
    c_shot = float(np.sum(cl_err.mean(axis=0) * w_fit) / np.sum(w_fit))

    win = sht._tophat_bandpower_windows(ell_edges, lmax)
    ell_eff = win @ ell

    def _stats(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        binned = arr @ win.T
        mean = binned.mean(axis=0)
        se = binned.std(axis=0, ddof=1) / math.sqrt(n_real) if n_real > 1 else np.full_like(mean, np.nan)
        return mean, se

    gg_o, se_gg_o = _stats(cl_gg_ora)
    gg_m, se_gg_m = _stats(cl_gg_mod)
    gg_m_stoch, se_gg_ms = _stats(cl_gg_mod + c_shot)
    gm_o, se_gm_o = _stats(cl_gm_ora)
    gm_m, se_gm_m = _stats(cl_gm_mod)
    err_m, se_err = _stats(cl_err)
    mm_m, _ = _stats(cl_mm)
    diff_gg, se_diff_gg = _stats(cl_gg_mod + c_shot - cl_gg_ora)
    diff_gm, se_diff_gm = _stats(cl_gm_mod - cl_gm_ora)
    om_m, _ = _stats(cl_om)
    denom = np.sqrt(np.maximum(gg_o * gg_m, 0.0))
    r_cc = np.where(denom > 0.0, om_m / np.where(denom > 0.0, denom, 1.0), np.nan)

    return {
        "coefficients": coef,
        "c_shot": c_shot,
        "n_real": n_real,
        "ell_eff": ell_eff,
        "cl_gg_oracle": gg_o,
        "se_gg_oracle": se_gg_o,
        "cl_gg_model": gg_m,
        "se_gg_model": se_gg_m,
        "cl_gg_model_with_shot": gg_m_stoch,
        "se_gg_model_with_shot": se_gg_ms,
        "cl_gm_oracle": gm_o,
        "se_gm_oracle": se_gm_o,
        "cl_gm_model": gm_m,
        "se_gm_model": se_gm_m,
        "cl_err": err_m,
        "se_err": se_err,
        "cl_mm": mm_m,
        "diff_gg_with_shot": diff_gg,
        "se_diff_gg_with_shot": se_diff_gg,
        "diff_gm": diff_gm,
        "se_diff_gm": se_diff_gm,
        "ratio_gg": gg_m / gg_o,
        "ratio_gg_with_shot": gg_m_stoch / gg_o,
        "ratio_gm": gm_m / gm_o,
        "r_cc": r_cc,
    }


def tidal_field(
    delta_alm: jax.Array,
    nside: int,
    *,
    lmax: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Squared traceless tidal field `s^2 = s_ab s_ab` of a shell, as a HEALPix RING map.

    With `nabla^2 phi = delta` on the sphere, `s_ab = (nabla_a nabla_b - g_ab nabla^2 / 2) phi`;
    its spin-2 components are half the shear field of a convergence equal to
    `delta`, so `s^2 = |gamma[delta]|^2 / 2` with
    `gamma_lm = -sqrt((l + 2)(l - 1) / (l (l + 1))) delta_lm`.
    Differentiable with respect to `delta_alm` (shape `(nalm,)`).
    """
    from ..fields import lensing, sht

    if lmax is None:
        lmax = sht.alm_size_to_lmax(delta_alm.shape[-1])
    gamma_alm = lensing.kappa_alm_to_shear_alm(jnp.asarray(delta_alm), lmax=lmax)
    g = sht.alm2map(gamma_alm, nside, lmax=lmax, spin=2, nthreads=nthreads)
    return 0.5 * (g[0] * g[0] + g[1] * g[1])


def _resolve_bias_model(bias_model: BiasModel) -> Callable[..., np.ndarray]:
    if callable(bias_model):
        return bias_model
    models = {"linear": linear_bias, "loglinear": loglinear_bias, "quadratic": quadratic_bias}
    if bias_model not in models:
        raise ValueError(f"bias_model must be one of {sorted(models)} or callable; got {bias_model!r}")
    return models[bias_model]


def _bias_params(bias, shells, z_nz, nz) -> jax.Array:
    """Per-shell bias parameters `(S, k)` from a parameter or a tuple of `k` parameters."""
    params = bias if isinstance(bias, tuple) else (bias,)
    return jnp.stack([shell_average(p, shells, z_nz, nz) for p in params], axis=1)


# ---------------------------------------------------------------------------
# Expected counts
# ---------------------------------------------------------------------------


def _count_factor(xp, delta, params, model, *, s2=None, means=None, kappa=None, c_mag=None, vis=None):
    """`max(1 + delta_g, 0) * max(1 + c_mag kappa, 0) * vis` for one shell."""
    if model is quadratic_bias:
        dg = model(delta, *params, s2=s2, delta2_mean=means[0], s2_mean=means[1])
    else:
        dg = model(delta, *params)
        if means is not None:
            dg = dg - means[0]
    fac = xp.maximum(1.0 + dg, 0.0)
    if kappa is not None:
        fac = fac * xp.maximum(1.0 + c_mag * kappa, 0.0)
    if vis is not None:
        fac = fac * xp.maximum(vis, 0.0)
    return fac


def expected_counts(
    deltas: ArrayLike,
    shells: Sequence[RadialWindow],
    z_nz: ArrayLike,
    nz: ArrayLike,
    ngal: ArrayLike,
    *,
    bias: ShellParam | tuple[ShellParam, ...] = 1.0,
    bias_model: BiasModel = "linear",
    tidal: ArrayLike | None = None,
    kappa: ArrayLike | None = None,
    mag_alpha: ShellParam | None = None,
    visibility: ArrayLike | None = None,
    remove_monopole: bool = False,
) -> jax.Array:
    """Expected number of galaxies per HEALPix pixel in each shell. Differentiable.

    `lambda_s(p) = nbar_s A_pix max(1 + delta_g,s(p), 0) max(1 + 2 (alpha_s - 1) kappa_s(p), 0) vis(p)`,
    with `nbar_s = ngal int n_s(z) dz / sum_s int n_s(z) dz`, `A_pix` the pixel
    area in arcmin^2 and `delta_g,s` the bias model applied to shell `s`.
    Summing over shells gives the expected count map of the whole sample.
    The draw in `sample_galaxies` is Poisson in exactly this quantity.

    Differentiable (JAX) with respect to `deltas`, `nz`, `ngal`, bias
    parameters (arrays, or JAX parameters a callable closes over), `tidal`,
    `kappa`, `mag_alpha` and `visibility`.

    Parameters
    ----------
    deltas
        Matter overdensity HEALPix RING maps, shape `(S, npix)`.
    shells
        `S` radial windows (`theory.RadialWindow`).
    z_nz, nz
        Redshift grid and distribution `n(z)` (any normalisation).
    ngal
        Total surface density of the sample over the full sky in arcmin^-2.
    bias
        Bias parameter(s), each a scalar, a callable `b(z)` (averaged over each
        shell with `n_s(z)`), or a length-`S` array. A tuple gives several
        parameters, e.g. `(b1, b2, bs2)` for `"quadratic"`.
    bias_model
        `"linear"`, `"loglinear"`, `"quadratic"` (`quadratic_bias`), or a
        callable `f(delta, *params)` returning `delta_g`.
    tidal
        Squared tidal fields `s^2` per shell, shape `(S, npix)` (`tidal_field`),
        for the `"quadratic"` model's tidal term.
    kappa
        Convergence per shell, shape `(S, npix)`, for magnification of the counts.
    mag_alpha
        Magnification slope `alpha` (counts scale as `1 + 2 (alpha - 1) kappa`;
        `2 (alpha - 1) = 5 s - 2`); scalar, callable or length-`S` array.
    visibility
        Visibility in `[0, 1]`, shape `(npix,)` or `(S, npix)`.
    remove_monopole
        Subtract the full-sky mean of `delta_g` in each shell (`glass.positions_from_delta`).

    Returns
    -------
    lam
        Expected counts, shape `(S, npix)`.
    """
    deltas = jnp.asarray(deltas)
    n_shells, npix = deltas.shape
    nbar = _shell_densities(shells, z_nz, nz, ngal) * (ARCMIN2_SPHERE / npix)
    params = _bias_params(bias, shells, z_nz, nz)
    model = _resolve_bias_model(bias_model)
    c_mag = None if mag_alpha is None else 2.0 * (shell_average(mag_alpha, shells, z_nz, nz) - 1.0)
    vis = None if visibility is None else jnp.asarray(visibility)
    out = []
    for s in range(n_shells):
        d = deltas[s]
        s2 = None if tidal is None else jnp.asarray(tidal)[s]
        if model is quadratic_bias:
            means = (jnp.mean(d * d), None if s2 is None else jnp.mean(s2))
        elif remove_monopole:
            means = (jnp.mean(model(d, *params[s])),)
        else:
            means = None
        fac = _count_factor(
            jnp,
            d,
            params[s],
            model,
            s2=s2,
            means=means,
            kappa=None if kappa is None else jnp.asarray(kappa)[s],
            c_mag=None if c_mag is None else c_mag[s],
            vis=None if vis is None else (vis[s] if vis.ndim == 2 else vis),
        )
        out.append(nbar[s] * fac)
    return jnp.stack(out)


# ---------------------------------------------------------------------------
# Discrete draws
# ---------------------------------------------------------------------------


def _seed_words(key: jax.Array) -> tuple[int, ...]:
    return tuple(int(w) for w in np.asarray(jax.random.bits(key, shape=(4,), dtype=jnp.uint32)))


def _generator(words: tuple[int, ...], *spawn: int) -> np.random.Generator:
    return np.random.Generator(np.random.SFC64(np.random.SeedSequence(words, spawn_key=spawn)))


def _parallel(fn, items, nthreads: int) -> list:
    if nthreads <= 1 or len(items) <= 1:
        return [fn(it) for it in items]
    with ThreadPoolExecutor(nthreads) as ex:
        return list(ex.map(fn, items))


def _chunks(n: int, size: int = _CHUNK) -> list[tuple[int, int, int]]:
    return [(c, i, min(i + size, n)) for c, i in enumerate(range(0, n, size))]


def _pix_to_radec(
    nside: int,
    ipix: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    ra: np.ndarray | None = None,
    dec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map sorted RING pixels and in-pixel face coordinates `(u, v)` in `[0, 1)` to `(ra, dec)` degrees.

    The HEALPix projection is equal-area in face coordinates, so uniform `(u, v)`
    gives positions uniform in solid angle inside the pixel. `ipix` must be
    sorted, so pixels entirely in a polar cap or in the equatorial belt form
    contiguous slices; the two rings straddling `|z| = 2/3` are split point by
    point. `ra` and `dec` may be preallocated outputs; `u` and `v` are overwritten.
    """
    n = ipix.shape[0]
    ra = np.empty(n) if ra is None else ra
    dec = np.empty(n) if dec is None else dec
    if n == 0:
        return ra, dec
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    cuts = np.searchsorted(ipix, [ncap, ncap + 4 * nside, npix - ncap - 4 * nside, npix - ncap])
    xyf = ducc0.healpix.Healpix_Base(int(nside), "RING").pix2xyf(ipix)
    x = np.add(xyf[:, 0], u, out=u)
    y = np.add(xyf[:, 1], v, out=v)
    face = xyf[:, 2]
    jp = _JPLL[face].astype(np.float64)
    jr = _JRLL[face] * float(nside)
    jr -= x
    jr -= y
    x -= y  # x - y, the azimuthal offset

    def cap(jr_, x_, jp_, sign):
        # z = sign (1 - r^2 / (3 nside^2)), phi = pi/4 (jp + (x - y) / r), r the face distance from the pole
        r = jr_ if sign > 0 else 4.0 * nside - jr_
        return sign * (1.0 - r * r / (3.0 * nside * nside)), (0.25 * math.pi) * (jp_ + x_ / r)

    def belt(jr_, x_, jp_):
        # z = (2 nside - jr) 2 / (3 nside), phi = pi / (4 nside) (jp nside + x - y)
        return (2.0 * nside - jr_) * (2.0 / (3.0 * nside)), (0.25 * math.pi / nside) * (jp_ * nside + x_)

    for sl, fn in (
        (slice(0, cuts[0]), lambda *a: cap(*a, 1.0)),
        (slice(cuts[1], cuts[2]), belt),
        (slice(cuts[3], n), lambda *a: cap(*a, -1.0)),
    ):
        dec[sl], ra[sl] = fn(jr[sl], x[sl], jp[sl])
    for lo, hi in ((cuts[0], cuts[1]), (cuts[2], cuts[3])):
        idx = np.arange(lo, hi)
        north = jr[idx] < nside
        south = jr[idx] > 3 * nside
        for sel, fn in (
            (idx[north], lambda *a: cap(*a, 1.0)),
            (idx[south], lambda *a: cap(*a, -1.0)),
            (idx[~(north | south)], belt),
        ):
            dec[sel], ra[sel] = fn(jr[sel], x[sel], jp[sel])
    np.mod(ra, 2.0 * math.pi, out=ra)
    np.degrees(ra, out=ra)
    np.clip(dec, -1.0, 1.0, out=dec)
    np.arcsin(dec, out=dec)
    np.degrees(dec, out=dec)
    return ra, dec


def _draw_in_pixels(rate_fn, npix: int, words: tuple[int, ...], stream: tuple[int, ...], nthreads: int):
    """Poisson counts per pixel at `rate_fn(i, j)` and uniform positions inside each pixel.

    Returns `(ipix, ra, dec, u)` with one extra uniform `u` per point (for thinning).
    """
    nside = int(round(math.sqrt(npix / 12.0)))

    def work(chunk):
        c, i, j = chunk
        rng = _generator(words, *stream, c)
        counts = rng.poisson(rate_fn(i, j))
        nzp = np.flatnonzero(counts)
        ipix = np.repeat(nzp + i, counts[nzp])
        uvw = rng.random((3, ipix.shape[0]))
        ra, dec = _pix_to_radec(nside, ipix, uvw[0], uvw[1])
        return ipix, ra, dec, uvw[2]

    parts = _parallel(work, _chunks(npix), nthreads)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def _neighbour_max(values: np.ndarray, nthreads: int) -> np.ndarray:
    """Maximum of a RING map over each pixel and its (up to 8) neighbours."""
    npix = values.shape[0]
    hb = ducc0.healpix.Healpix_Base(int(round(math.sqrt(npix / 12.0))), "RING")

    def work(chunk):
        _, i, j = chunk
        nb = hb.neighbors(np.arange(i, j, dtype=np.int64))
        vals = values[np.where(nb >= 0, nb, np.arange(i, j)[:, None])]
        return np.maximum(values[i:j], vals.max(axis=1))

    return np.concatenate(_parallel(work, _chunks(npix), nthreads))


def _pdf_tables(z: np.ndarray, pdf: np.ndarray):
    z = np.asarray(z, dtype=np.float64)
    p = np.maximum(np.asarray(pdf, dtype=np.float64), 0.0)
    seg = 0.5 * (p[:-1] + p[1:]) * np.diff(z)
    total = float(np.sum(seg))
    if total <= 0.0:
        raise ValueError("PDF integral must be strictly positive")
    cdf = np.concatenate([[0.0], np.cumsum(seg / total)])
    cdf[-1] = 1.0
    return z, p, seg / total, cdf


def _invert_piecewise_linear(u: np.ndarray, tables) -> np.ndarray:
    """Exact inverse CDF of a piecewise-linear PDF at uniforms `u`."""
    z, p, area, cdf = tables
    dz = np.diff(z)
    idx = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, len(dz) - 1)
    a = area[idx]
    t = np.clip(np.where(a > 0.0, (u - cdf[idx]) / np.where(a > 0.0, a, 1.0), 0.0), 0.0, 1.0)
    p0 = p[idx]
    p1 = p[idx + 1]
    # Root of (p1 - p0) s^2 + 2 p0 s - t (p0 + p1) = 0, stable at p0 == p1 and p0 == 0
    denom = p0 + np.sqrt(np.maximum(p0 * p0 + t * (p1 * p1 - p0 * p0), 0.0))
    s = np.where(denom > 0.0, t * (p0 + p1) / np.where(denom > 0.0, denom, 1.0), t)
    return z[idx] + s * dz[idx]


def _draw_redshifts(n: int, tables, words, stream, nthreads: int) -> np.ndarray:
    def work(chunk):
        c, i, j = chunk
        return _invert_piecewise_linear(_generator(words, *stream, c).random(j - i), tables)

    if n == 0:
        return np.empty(0)
    return np.concatenate(_parallel(work, _chunks(n, _CHUNK // 8), nthreads))


def sample_redshifts(
    count: int,
    z: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    key: jax.Array,
    *,
    nthreads: int = 1,
) -> np.ndarray:
    """Draw `count` redshifts from the piecewise-linear distribution `(z, nz)` by exact inversion."""
    tables = _pdf_tables(np.asarray(z), np.asarray(nz))
    return _draw_redshifts(int(count), tables, _seed_words(key), (0,), nthreads)


def _healpix_values(maps: np.ndarray | None, s: int) -> np.ndarray | None:
    if maps is None:
        return None
    return maps[s] if maps.ndim == 2 else maps


# @sc [decision:galaxies_and_survey.galaxy_bias_model,decision:galaxies_and_survey.galaxy_position_sampling]
def sample_galaxies(
    deltas: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float,
    key: jax.Array,
    *,
    bias: ShellParam | tuple[ShellParam, ...] = 1.0,
    bias_model: BiasModel = "linear",
    tidal: np.ndarray | None = None,
    kappa_shells: np.ndarray | jax.Array | None = None,
    mag_alpha: ShellParam | None = None,
    visibility: np.ndarray | jax.Array | None = None,
    remove_monopole: bool = False,
    delta_alm: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
    device: jax.Device | None = None,
) -> GalaxyCatalog:
    """Draw a clustered galaxy catalogue with true redshifts from matter shells.

    Galaxy counts are Poisson in the expected counts of `expected_counts` (same
    arguments). Positions are uniform within each HEALPix pixel unless
    `delta_alm` is given, in which case they follow the band-limited field
    exactly: candidates are drawn at an envelope rate (1.25 times the largest
    expected count among the pixel and its neighbours) and kept with
    probability `lambda(x) / envelope`, where `lambda(x)` uses the matter field
    synthesised at the candidate's exact position. True redshifts are drawn
    from each shell's `n_s(z) = W_s(z) n(z)` by exact inversion.

    Not differentiable (discrete draws); see `expected_counts` for the
    differentiable path. Reproducible for a given `key` at any `nthreads`.

    Parameters
    ----------
    deltas, shells, z_nz, nz, ngal, bias, bias_model, tidal, visibility, remove_monopole
        As in `expected_counts`.
    key
        JAX PRNG key.
    kappa_shells, mag_alpha
        Convergence maps `(S, npix)` and magnification slope, as `kappa` and
        `mag_alpha` in `expected_counts`.
    delta_alm
        Harmonic coefficients of `deltas`, shape `(S, nalm)`. When given, the
        matter field is evaluated at each candidate's exact position (the
        other fields at its pixel) and positions carry no pixel window.
    nthreads
        Threads for the draws and transforms.
    device
        A JAX device (a GPU) to draw on instead: shells are moved there one at
        a time and positions are uniform within pixels. The random numbers
        differ from the CPU draw's for the same `key`.

    Returns
    -------
    GalaxyCatalog
    """
    if device is not None:
        if delta_alm is not None:
            raise ValueError("exact positions (`delta_alm`) run on the CPU only")
        return _sample_galaxies_device(
            deltas, shells, z_nz, nz, ngal, key, device, bias=bias, bias_model=bias_model, tidal=tidal,
            kappa_shells=kappa_shells, mag_alpha=mag_alpha, visibility=visibility, remove_monopole=remove_monopole,
        )
    deltas_np = np.asarray(deltas)
    n_shells, npix = deltas_np.shape
    if len(shells) != n_shells:
        raise ValueError(f"Expected {n_shells} shells, got {len(shells)}")
    nbar = np.asarray(_shell_densities(shells, z_nz, nz, ngal)) * (ARCMIN2_SPHERE / npix)
    params = np.asarray(_bias_params(bias, shells, z_nz, nz))
    model = _resolve_bias_model(bias_model)
    c_mag = None if mag_alpha is None else 2.0 * (np.asarray(shell_average(mag_alpha, shells, z_nz, nz)) - 1.0)
    kappa_np = None if kappa_shells is None else np.asarray(kappa_shells)
    vis_np = None if visibility is None else np.asarray(visibility)
    tidal_np = None if tidal is None else np.asarray(tidal)
    alm_np = None if delta_alm is None else np.asarray(delta_alm)
    words = _seed_words(key)

    nz_np = np.asarray(nz, dtype=np.float64)
    rates, factors, tables = [], [], []
    for s in range(n_shells):
        d_s = deltas_np[s]
        s2_s = None if tidal_np is None else tidal_np[s]
        k_s = None if kappa_np is None else kappa_np[s]
        v_s = _healpix_values(vis_np, s)
        means = _shell_means(model, d_s, params[s], s2_s, remove_monopole, nthreads) if nbar[s] > 0 else None
        cm = None if c_mag is None else float(c_mag[s])

        def factor(delta, sel, _s2=s2_s, _k=k_s, _v=v_s, _p=params[s], _m=means, _cm=cm):
            # `sel` is a pixel slice or an array of pixel indices
            return _count_factor(
                np,
                delta.astype(np.float64, copy=False),
                tuple(_p),
                model,
                s2=None if _s2 is None else _s2[sel],
                means=_m,
                kappa=None if _k is None else _k[sel],
                c_mag=_cm,
                vis=None if _v is None else _v[sel],
            )

        def rate(i, j, _d=d_s, _n=nbar[s], _f=factor):
            return _n * _f(_d[i:j], slice(i, j))

        rates.append(rate if nbar[s] > 0 else None)
        factors.append(factor)
        tables.append(_pdf_tables(*restrict_nz(z_nz, nz_np, shells[s])) if nbar[s] > 0 else None)

    if alm_np is None:
        ra, dec, z, shell, shell_counts = _draw_catalogue(rates, tables, npix, words, nthreads)
        return GalaxyCatalog(ra=ra, dec=dec, z=z, shell=shell, shell_counts=shell_counts)

    out_ra, out_dec, out_z = [], [], []
    shell_counts = np.zeros(n_shells, dtype=np.int64)
    for s in range(n_shells):
        if rates[s] is None:
            continue
        ra, dec, z = _thin_to_field(rates[s], factors[s], nbar[s], alm_np[s], npix, tables[s], words, s, nthreads)
        out_ra.append(ra), out_dec.append(dec), out_z.append(z)
        shell_counts[s] = ra.shape[0]
    return GalaxyCatalog(
        ra=np.concatenate(out_ra) if out_ra else np.empty(0),
        dec=np.concatenate(out_dec) if out_dec else np.empty(0),
        z=np.concatenate(out_z) if out_z else np.empty(0),
        shell=np.repeat(np.arange(n_shells, dtype=np.int32), shell_counts),
        shell_counts=shell_counts,
    )


def _draw_catalogue(rates, tables, npix: int, words, nthreads: int):
    """Poisson counts, uniform in-pixel positions and redshifts for all shells, written in place.

    Pass 1 draws the counts of every (shell, pixel chunk); pass 2 places the
    galaxies of each chunk at its offset in preallocated output arrays.
    """
    nside = int(round(math.sqrt(npix / 12.0)))
    tasks = [(s, c, i, j) for s, r in enumerate(rates) if r is not None for c, i, j in _chunks(npix)]

    def count(task):
        s, c, i, j = task
        cnt = _generator(words, s, 0, c).poisson(rates[s](i, j))
        top = int(cnt.max()) if cnt.size else 0
        return cnt.astype(np.uint8 if top < 256 else np.uint16 if top < 65536 else np.int64)

    counts = _parallel(count, tasks, nthreads)
    sizes = np.array([int(np.sum(c, dtype=np.int64)) for c in counts], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    n = int(offsets[-1])
    ra, dec, z = np.empty(n), np.empty(n), np.empty(n)
    shell = np.empty(n, dtype=np.int32)

    def place(k):
        s, c, i, j = tasks[k]
        cnt = counts[k]
        nzp = np.flatnonzero(cnt)
        ipix = np.repeat(nzp + i, cnt[nzp])
        lo, hi = offsets[k], offsets[k + 1]
        u = _generator(words, s, 1, c).random((3, ipix.shape[0]))
        _pix_to_radec(nside, ipix, u[0], u[1], ra[lo:hi], dec[lo:hi])
        z[lo:hi] = _invert_piecewise_linear(u[2], tables[s])
        shell[lo:hi] = s
        counts[k] = None

    _parallel(place, list(range(len(tasks))), nthreads)
    shell_counts = np.zeros(len(rates), dtype=np.int64)
    np.add.at(shell_counts, [t[0] for t in tasks], sizes)
    return ra, dec, z, shell, shell_counts


def _alm_lmax(nalm: int) -> int:
    return int(round((math.sqrt(8 * nalm + 1) - 3) / 2))


def _shell_means(model, delta, params, s2, remove_monopole: bool, nthreads: int):
    """Full-sky means the bias model subtracts, computed in threaded chunks."""

    def chunk_sum(fn):
        n = delta.shape[0]
        return float(sum(_parallel(lambda ch: float(np.sum(fn(ch[1], ch[2]))), _chunks(n), nthreads))) / n

    if model is quadratic_bias:
        d2 = chunk_sum(lambda i, j: delta[i:j].astype(np.float64) ** 2)
        s2m = None if s2 is None else chunk_sum(lambda i, j: s2[i:j].astype(np.float64))
        return (d2, s2m)
    if remove_monopole:
        return (chunk_sum(lambda i, j: model(delta[i:j].astype(np.float64), *params)),)
    return None


def _thin_to_field(lam_pix, factor, nbar, alm, npix, table, words, s, nthreads):
    """Positions following the band-limited field (envelope draw, then rejection) and redshifts."""
    lam_map = np.concatenate(_parallel(lambda ch: lam_pix(ch[1], ch[2]), _chunks(npix), nthreads))
    envelope = _ENVELOPE_MARGIN * _neighbour_max(lam_map, nthreads)
    del lam_map
    ipix, ra, dec, u = _draw_in_pixels(lambda i, j: envelope[i:j], npix, words, (s, 0), nthreads)
    if ipix.size == 0:
        return ra, dec, np.empty(0)
    loc = np.empty((ipix.size, 2))
    np.subtract(90.0, dec, out=loc[:, 0])
    np.radians(loc[:, 0], out=loc[:, 0])
    np.radians(ra, out=loc[:, 1])
    d_pts = ducc0.sht.synthesis_general(
        alm=np.asarray(alm, dtype=np.complex128)[None],
        spin=0,
        lmax=_alm_lmax(alm.shape[-1]),
        loc=loc,
        epsilon=1e-7,
        nthreads=nthreads,
    )[0]
    del loc

    def accept(chunk):
        c, i, j = chunk
        pix = ipix[i:j]
        lam_pts = nbar * factor(d_pts[i:j], pix)
        env_pts = envelope[pix]
        keep = u[i:j] * env_pts < lam_pts
        z = _invert_piecewise_linear(_generator(words, s, 2, c).random(int(np.count_nonzero(keep))), table)
        return ra[i:j][keep], dec[i:j][keep], z, int(np.count_nonzero(lam_pts > env_pts))

    parts = _parallel(accept, _chunks(ipix.size), nthreads)
    over = sum(p[3] for p in parts)
    if over:
        warnings.warn(
            f"shell {s}: {over} of {ipix.size} candidates exceed their envelope; "
            "their acceptance is capped at 1",
            stacklevel=3,
        )
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def _ring2xyf_jax(nside: int, pix: jax.Array):
    """RING pixel index to face coordinates `(ix, iy, face)` (HEALPix `ring2xyf`)."""
    pix = pix.astype(jnp.int64)
    nl2 = 2 * nside
    ncap = 2 * nside * (nside - 1)
    npix = 12 * nside * nside
    jrll = jnp.asarray(_JRLL)
    jpll = jnp.asarray(_JPLL)
    ir_n = (1 + jnp.floor(jnp.sqrt(1.0 + 2.0 * pix)).astype(jnp.int64)) >> 1
    ir_n = jnp.where(2 * ir_n * (ir_n - 1) > pix, ir_n - 1, ir_n)
    ir_n = jnp.where(2 * (ir_n + 1) * ir_n <= pix, ir_n + 1, ir_n)
    iphi_n = pix + 1 - 2 * ir_n * (ir_n - 1)
    face_n = (iphi_n - 1) // jnp.maximum(ir_n, 1)
    ip = pix - ncap
    tmp = ip // (4 * nside)
    ir_e = tmp + nside
    iphi_e = ip - tmp * 4 * nside + 1
    ifm = (iphi_e - (tmp + 1) // 2 + nside - 1) // nside
    ifp = (iphi_e - (nl2 + 1 - tmp) // 2 + nside - 1) // nside
    face_e = jnp.where(ifp == ifm, ifp | 4, jnp.where(ifp < ifm, ifp, ifm + 8))
    ips = npix - pix
    ir_s = (1 + jnp.floor(jnp.sqrt(2.0 * ips - 1.0)).astype(jnp.int64)) >> 1
    ir_s = jnp.where(2 * ir_s * (ir_s - 1) >= ips, ir_s - 1, ir_s)
    ir_s = jnp.where(2 * (ir_s + 1) * ir_s < ips, ir_s + 1, ir_s)
    iphi_s = 4 * ir_s + 1 - (ips - 2 * ir_s * (ir_s - 1))
    face_s = (iphi_s - 1) // jnp.maximum(ir_s, 1) + 8
    north = pix < ncap
    south = pix >= npix - ncap
    iring = jnp.where(north, ir_n, jnp.where(south, 2 * nl2 - ir_s, ir_e))
    iphi = jnp.where(north, iphi_n, jnp.where(south, iphi_s, iphi_e))
    nr = jnp.where(north, ir_n, jnp.where(south, ir_s, nside))
    kshift = jnp.where(north | south, 0, (ir_e + nside) & 1)
    face = jnp.where(north, face_n, jnp.where(south, face_s, face_e))
    irt = iring - jrll[face] * nside + 1
    ipt = 2 * iphi - jpll[face] * nr - kshift - 1
    ipt = jnp.where(ipt >= nl2, ipt - 8 * nside, ipt)
    return (ipt - irt) >> 1, (-ipt - irt) >> 1, face


def _xyf_to_radec_jax(nside: int, x, y, face):
    """Continuous face coordinates to `(ra, dec)` in degrees (JAX twin of `_pix_to_radec`)."""
    jr = jnp.asarray(_JRLL)[face] * nside - x - y
    jp = jnp.asarray(_JPLL)[face]
    north = jr < nside
    south = jr > 3 * nside
    rn = jnp.where(north, jr, 1.0)
    rs = jnp.where(south, 4 * nside - jr, 1.0)
    cos_th = jnp.where(
        north,
        1.0 - rn * rn / (3.0 * nside * nside),
        jnp.where(south, -1.0 + rs * rs / (3.0 * nside * nside), (2.0 * nside - jr) * (2.0 / (3.0 * nside))),
    )
    phi = jnp.where(
        north,
        (0.25 * math.pi) * (jp + (x - y) / rn),
        jnp.where(south, (0.25 * math.pi) * (jp + (x - y) / rs), (0.25 * math.pi / nside) * (jp * nside + (x - y))),
    )
    return jnp.degrees(jnp.mod(phi, 2.0 * math.pi)), jnp.degrees(jnp.arcsin(jnp.clip(cos_th, -1.0, 1.0)))


def _invert_piecewise_linear_jax(u, z, p, area, cdf):
    dz = jnp.diff(z)
    idx = jnp.clip(jnp.searchsorted(cdf, u, side="right") - 1, 0, dz.shape[0] - 1)
    a = area[idx]
    t = jnp.clip(jnp.where(a > 0.0, (u - cdf[idx]) / jnp.where(a > 0.0, a, 1.0), 0.0), 0.0, 1.0)
    p0 = p[idx]
    p1 = p[idx + 1]
    denom = p0 + jnp.sqrt(jnp.maximum(p0 * p0 + t * (p1 * p1 - p0 * p0), 0.0))
    s = jnp.where(denom > 0.0, t * (p0 + p1) / jnp.where(denom > 0.0, denom, 1.0), t)
    return z[idx] + s * dz[idx]


_DEVICE_BLOCK = 1 << 26


@partial(jax.jit, static_argnums=(2, 3))
def _draw_block_jax(key, lam, nside: int, capacity: int, table, offset):
    """Poisson counts in the pixel block `lam` starting at RING pixel `offset`, and the first
    `capacity` galaxies' positions and redshifts (device path)."""
    k_count, k_pos = jax.random.split(key)
    csum = jnp.cumsum(jax.random.poisson(k_count, lam, dtype=jnp.int32))
    ipix = jnp.searchsorted(csum, jnp.arange(capacity, dtype=jnp.int32), side="right")
    ix, iy, face = _ring2xyf_jax(nside, offset + jnp.minimum(ipix, lam.shape[0] - 1))
    u = jax.random.uniform(k_pos, (3, capacity), dtype=jnp.float64)
    ra, dec = _xyf_to_radec_jax(nside, ix + u[0], iy + u[1], face)
    return csum[-1], ra, dec, _invert_piecewise_linear_jax(u[2], *table)


def _bucket(n: float) -> int:
    """Smallest `m 2^k >= n` with `2 < m <= 4`, so shells of similar size share one compiled draw."""
    k = max(int(math.ceil(math.log2(max(n, 4.0)))) - 2, 0)
    return int(math.ceil(n / 2**k)) * 2**k


def _sample_galaxies_device(deltas, shells, z_nz, nz, ngal, key, device, *, bias, bias_model, tidal, kappa_shells,
                            mag_alpha, visibility, remove_monopole) -> GalaxyCatalog:
    """`sample_galaxies` on a JAX device, one shell at a time: same expected counts, JAX random numbers."""
    n_shells, npix = deltas.shape
    nside = int(round(math.sqrt(npix / 12.0)))
    nbar = _shell_densities(shells, z_nz, nz, ngal) * (ARCMIN2_SPHERE / npix)
    params = _bias_params(bias, shells, z_nz, nz)
    model = _resolve_bias_model(bias_model)
    c_mag = None if mag_alpha is None else 2.0 * (shell_average(mag_alpha, shells, z_nz, nz) - 1.0)
    put = partial(jax.device_put, device=device)
    vis = None if visibility is None else np.asarray(visibility)
    tables = [_pdf_tables(*restrict_nz(z_nz, np.asarray(nz, dtype=np.float64), sh)) for sh in shells]
    width = max(t[0].size for t in tables)
    out = {"ra": [], "dec": [], "z": []}
    shell_counts = np.zeros(n_shells, dtype=np.int64)

    def collect(s, capacity, drawn):
        n = int(drawn[0])
        if n > capacity:
            raise RuntimeError(f"shell {s}: drew {n} galaxies, above the capacity {capacity}")
        for name, arr in zip(("ra", "dec", "z"), drawn[1:]):
            out[name].append(np.asarray(arr)[:n])
        shell_counts[s] += n

    pending = None
    for s in range(n_shells):
        if float(nbar[s]) <= 0.0:
            continue
        d_s = np.asarray(deltas[s])
        s2_s = None if tidal is None else np.asarray(tidal[s])
        k_s = None if kappa_shells is None else np.asarray(kappa_shells[s])
        v_s = None if vis is None else (vis[s] if vis.ndim == 2 else vis)
        if model is quadratic_bias:
            m_d2 = sum(
                float(np.sum(np.asarray(d_s[i : i + _DEVICE_BLOCK], dtype=np.float64) ** 2))
                for i in range(0, npix, _DEVICE_BLOCK)
            ) / npix
            m_s2 = None if s2_s is None else sum(
                float(np.sum(np.asarray(s2_s[i : i + _DEVICE_BLOCK], dtype=np.float64)))
                for i in range(0, npix, _DEVICE_BLOCK)
            ) / npix
            means = (m_d2, m_s2)
        elif remove_monopole:
            m_dg = sum(
                float(jnp.sum(model(put(d_s[i : i + _DEVICE_BLOCK]), *params[s])))
                for i in range(0, npix, _DEVICE_BLOCK)
            ) / npix
            means = (m_dg,)
        else:
            means = None
        pad = width - tables[s][0].size
        table = tuple(
            put(np.concatenate([t, np.full(pad, fill)]))
            for t, fill in zip(tables[s], (tables[s][0][-1], 0.0, 0.0, 1.0))
        )
        table = (table[0], table[1], table[2][: width - 1], table[3])
        # pixel blocks bound the device memory; each block's results are copied to the
        # host while the next one is drawn
        for blk, start in enumerate(range(0, npix, _DEVICE_BLOCK)):
            end = min(start + _DEVICE_BLOCK, npix)
            d_b = put(d_s[start:end])
            s2_b = None if s2_s is None else put(s2_s[start:end])
            k_b = None if k_s is None else put(k_s[start:end])
            v_b = None if v_s is None else put(v_s[start:end])
            lam_b = (nbar[s] * _count_factor(
                jnp, d_b, params[s], model, s2=s2_b, means=means,
                kappa=k_b, c_mag=None if c_mag is None else c_mag[s], vis=v_b,
            )).astype(jnp.float32)  # single precision halves the device memory of the rate
            del d_b, s2_b, k_b, v_b
            total = float(jnp.sum(lam_b))
            if total <= 0.0:
                del lam_b
                continue
            capacity = _bucket(total + 8.0 * math.sqrt(total) + 64.0)
            key_b = jax.random.fold_in(jax.random.fold_in(key, s), blk)
            drawn = _draw_block_jax(key_b, lam_b, nside, capacity, table, start)
            del lam_b
            if pending is not None:
                collect(*pending)
            pending = (s, capacity, drawn)
    if pending is not None:
        collect(*pending)
    cat = {k: np.concatenate(v) if v else np.empty(0) for k, v in out.items()}
    return GalaxyCatalog(shell=np.repeat(np.arange(n_shells, dtype=np.int32), shell_counts), shell_counts=shell_counts, **cat)


def sample_uniform_randoms(
    ngal: float,
    key: jax.Array,
    *,
    visibility: np.ndarray | jax.Array | None = None,
    z_nz: np.ndarray | jax.Array | None = None,
    nz: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Unclustered random positions `(ra, dec)` in degrees and optional redshifts.

    With a HEALPix `visibility` map, the counts are Poisson in
    `ngal * A_pix * visibility` with uniform positions inside each pixel;
    otherwise positions are uniform over the sphere.
    """
    words = _seed_words(key)
    if visibility is None:
        rng = _generator(words, 0)
        n_tot = int(rng.poisson(ARCMIN2_SPHERE * float(ngal)))
        ra = rng.uniform(0.0, 360.0, size=n_tot)
        dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n_tot)))
    else:
        vis = np.asarray(visibility)
        npix = vis.shape[0]
        nbar = ARCMIN2_SPHERE / npix * float(ngal)
        _, ra, dec, _ = _draw_in_pixels(
            lambda i, j: nbar * np.maximum(vis[i:j].astype(np.float64), 0.0), npix, words, (0,), nthreads
        )
    if z_nz is None or nz is None:
        return ra, dec, None
    tables = _pdf_tables(np.asarray(z_nz), np.asarray(nz))
    return ra, dec, _draw_redshifts(ra.shape[0], tables, words, (1,), nthreads)


# ---------------------------------------------------------------------------
# Fields along the line of sight: velocities, lensing
# ---------------------------------------------------------------------------


def _radial_basis(shells: Sequence[RadialWindow], z: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition-of-unity weights `B_i(z) = W_i(z) / sum_j W_j(z)` as `(index, weight)` per shell.

    For triangular windows (`theory.linear_windows`) this is linear interpolation
    between the shells' effective redshifts.
    """
    z = np.asarray(z, dtype=np.float64)
    total = np.zeros_like(z)
    raw = []
    for sh in shells:
        za = np.asarray(sh.za, dtype=np.float64)
        idx = np.flatnonzero((z > za[0]) & (z < za[-1]) | (z == float(sh.zeff)))
        w = np.interp(z[idx], za, np.asarray(sh.wa, dtype=np.float64), left=0.0, right=0.0)
        total[idx] += w
        raw.append((idx, w))
    return [(idx, np.where(total[idx] > 0.0, w / np.where(total[idx] > 0.0, total[idx], 1.0), 0.0)) for idx, w in raw]


def _synthesis_at(alm: np.ndarray, spin: int, ra: np.ndarray, dec: np.ndarray, nthreads: int) -> np.ndarray:
    """Evaluate `alm` (`(ncomp, nalm)`) at `(ra, dec)` degrees with no pixel window."""
    if ra.shape[0] == 0:
        return np.zeros((alm.shape[0], 0))
    loc = np.column_stack([np.radians(90.0 - dec), np.radians(np.mod(ra, 360.0))])
    return ducc0.sht.synthesis_general(
        alm=np.ascontiguousarray(alm, dtype=np.complex128),
        spin=spin,
        lmax=_alm_lmax(alm.shape[-1]),
        loc=loc,
        epsilon=1e-7,
        nthreads=nthreads,
    )


def _interpolate_shells(alm_fn, shells, ra, dec, z, ncomp: int, nthreads: int) -> np.ndarray:
    """`sum_i B_i(z) F_i(ra, dec)` for shell fields given as `alm_fn(i) -> (spin, alm)`."""
    out = np.zeros((ncomp, ra.shape[0]))
    for i, (idx, w) in enumerate(_radial_basis(shells, z)):
        if idx.size == 0:
            continue
        spin, alm = alm_fn(i)
        out[:, idx] += w * _synthesis_at(alm, spin, ra[idx], dec[idx], nthreads)
    return out


def _background(cosmo: Cosmology, z: np.ndarray):
    """Comoving distance (Mpc), growth `D`, growth rate `f` and `H / c` (Mpc^-1) on `z`."""
    zj = jnp.asarray(z, dtype=jnp.float64)
    chi = np.asarray(comoving_distance(cosmo, zj), dtype=np.float64)
    growth = np.asarray(linear_growth(cosmo, zj), dtype=np.float64)
    eps = 1e-4
    lna = -np.log1p(z)
    d_hi = np.asarray(linear_growth(cosmo, jnp.asarray(np.expm1(-(lna + eps)))), dtype=np.float64)
    d_lo = np.asarray(linear_growth(cosmo, jnp.asarray(np.expm1(-(lna - eps)))), dtype=np.float64)
    rate = (np.log(d_hi) - np.log(d_lo)) / (2.0 * eps)
    h_over_c = np.asarray(hubble_e(cosmo, zj), dtype=np.float64) * (100.0 * float(cosmo.h) / C_KMS)
    return chi, growth, rate, h_over_c


def _power_integrals(x0: np.ndarray, x1: np.ndarray, n: np.ndarray) -> np.ndarray:
    """`int_x0^x1 x^n dx` for each segment (columns) and power (rows)."""
    n = n[:, None]
    np1 = n + 1.0
    safe = np.where(np1 == 0.0, 1.0, np1)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        val = (x1[None, :] ** np1 - x0[None, :] ** np1) / safe
    return np.where(np1 == 0.0, np.log(x1 / x0)[None, :], val)


def _velocity_kernel(shells, cosmo: Cosmology, lmax: int, n_grid: int = 4096) -> np.ndarray:
    """Linear map `K[l, t, i]` from shell overdensities `delta_i,lm` to `v_r / c` at node `t`."""
    za = np.concatenate([np.asarray(sh.za, dtype=np.float64) for sh in shells])
    z_grid = np.linspace(za.min(), za.max(), n_grid)
    zeff = np.array([float(sh.zeff) for sh in shells])
    z_all = np.unique(np.concatenate([z_grid, zeff]))
    chi, growth, rate, h_over_c = _background(cosmo, z_all)
    basis = np.zeros((len(shells), z_all.size))
    for i, (idx, w) in enumerate(_radial_basis(shells, z_all)):
        basis[i, idx] = w
    g = basis / growth[None, :]  # delta(chi', t) = D_t sum_i delta_i B_i(chi') / D(chi')
    ell = np.arange(lmax + 1, dtype=np.float64)
    kern = np.zeros((lmax + 1, len(shells), len(shells)))
    for t, zt in enumerate(zeff):
        k = int(np.searchsorted(z_all, zt))
        chi_t = chi[k]
        x = chi / chi_t
        x0, x1 = x[:-1], x[1:]
        slope = (g[:, 1:] - g[:, :-1]) / (x1 - x0)
        icpt = g[:, :-1] - slope * x0
        inner = np.arange(x0.size) < k
        # x < 1: (l + 1) / (2l + 1) int x^(l+2) g dx ; x > 1: -l / (2l + 1) int x^(1-l) g dx
        pa = _power_integrals(x0[inner], x1[inner], ell + 2.0)
        pa1 = _power_integrals(x0[inner], x1[inner], ell + 3.0)
        pb = _power_integrals(x0[~inner], x1[~inner], 1.0 - ell)
        pb1 = _power_integrals(x0[~inner], x1[~inner], 2.0 - ell)
        ia = pa @ icpt[:, inner].T + pa1 @ slope[:, inner].T
        ib = pb @ icpt[:, ~inner].T + pb1 @ slope[:, ~inner].T
        dphi = chi_t * growth[k] * (((ell + 1.0) / (2.0 * ell + 1.0))[:, None] * ia - (ell / (2.0 * ell + 1.0))[:, None] * ib)
        a_t = 1.0 / (1.0 + zt)
        kern[:, t, :] = -a_t * h_over_c[k] * rate[k] * dphi
    return kern


def shell_velocities(
    delta_alm: jax.Array,
    shells: Sequence[RadialWindow],
    cosmo: Cosmology,
    *,
    lmax: int | None = None,
) -> jax.Array:
    """Linear-theory radial peculiar velocity `v_r / c` at each shell's effective redshift.

    The shells define a three-dimensional overdensity
    `delta(chi, n) = sum_i delta_i(n) B_i(chi)` (`B_i` the shell windows
    normalised to sum to one; linear interpolation in redshift for triangular
    windows), evolved to a common time with the linear growth factor. The
    velocity potential solves `nabla^2 Phi = delta` with the radial Green's
    function `-r_<^l / ((2l + 1) r_>^(l + 1))` for each multipole, integrated
    exactly over the piecewise-linear profile, and
    `v_r = -a H f d Phi / d chi`. Positive `v_r` is away from the observer.

    Differentiable with respect to `delta_alm` (the map is linear); not with
    respect to the cosmology.

    Parameters
    ----------
    delta_alm
        Shell overdensity harmonic coefficients, shape `(S, nalm)`.
    shells
        The `S` radial windows of the shells.
    cosmo
        Cosmology for distances, growth and expansion rate.
    lmax
        Band limit of the velocity field (default: that of `delta_alm`).

    Returns
    -------
    v_alm
        Harmonic coefficients of `v_r / c` at each shell's effective redshift,
        shape `(S, nalm(lmax))`.
    """
    from ..fields import sht

    delta_alm = jnp.asarray(delta_alm)
    lmax_in = sht.alm_size_to_lmax(delta_alm.shape[-1])
    lmax = lmax_in if lmax is None else int(lmax)
    if lmax < lmax_in:
        ell_in, m_in = sht.alm_ell_m(lmax_in)
        delta_alm = delta_alm[:, np.flatnonzero(ell_in <= lmax)]
    kern = _velocity_kernel(shells, cosmo, lmax)
    ell_idx, _ = sht.alm_ell_m(lmax)
    n_shells = len(shells)
    rows = []
    for t in range(n_shells):
        acc = jnp.zeros(delta_alm.shape[-1], dtype=delta_alm.dtype)
        scale = np.max(np.abs(kern[:, t, :]))
        for i in range(n_shells):
            if np.max(np.abs(kern[:, t, i])) > 1e-12 * scale:
                acc = acc + jnp.asarray(kern[ell_idx, t, i]) * delta_alm[i]
        rows.append(acc)
    return jnp.stack(rows)


def observed_redshifts(
    z: np.ndarray,
    ra: np.ndarray,
    dec: np.ndarray,
    v_alm: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    *,
    v_los: np.ndarray | None = None,
    nthreads: int = 1,
) -> np.ndarray:
    """Redshift-space (observed) redshifts `1 + z_obs = (1 + z)(1 + v_r / c)`.

    The radial velocity at each galaxy is the shell velocity field
    (`shell_velocities`) evaluated at its exact position and interpolated
    between shells with the same radial basis, plus an optional extra
    line-of-sight velocity `v_los` (in units of `c`, per galaxy), such as the
    virial motions of satellites (`HaloGalaxyCatalog.v_los`) that produce
    fingers of god.

    Not differentiable (evaluation at discrete positions).
    """
    z = np.asarray(z, dtype=np.float64)
    v_np = np.asarray(v_alm)
    v = _interpolate_shells(
        lambda i: (0, v_np[i][None]),
        shells,
        np.asarray(ra, dtype=np.float64),
        np.asarray(dec, dtype=np.float64),
        z,
        1,
        nthreads,
    )[0]
    if v_los is not None:
        v = v + np.asarray(v_los, dtype=np.float64)
    return (1.0 + z) * (1.0 + v) - 1.0


def _radec_to_xyz(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    r, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def _xyz_to_radec(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.sqrt(np.sum(v * v, axis=0))
    ra = np.degrees(np.mod(np.arctan2(v[1], v[0]), 2.0 * math.pi))
    return ra, np.degrees(np.arcsin(np.clip(v[2] / norm, -1.0, 1.0)))


def _displace(ra: np.ndarray, dec: np.ndarray, a_theta: np.ndarray, a_phi: np.ndarray):
    """Move points along great circles by the angle `|a|` (radians) towards `(a_theta, a_phi)`."""
    th = np.radians(90.0 - dec)
    ph = np.radians(ra)
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    d = np.hypot(a_theta, a_phi)
    sinc = np.where(d > 0.0, np.sin(d) / np.where(d > 0.0, d, 1.0), 1.0)
    cd = np.cos(d)
    x = cd * st * cp + sinc * (a_theta * ct * cp - a_phi * sp)
    y = cd * st * sp + sinc * (a_theta * ct * sp + a_phi * cp)
    zc = cd * ct - sinc * a_theta * st
    ra_new = np.degrees(np.mod(np.arctan2(y, x), 2.0 * math.pi))
    dec_new = np.degrees(np.arcsin(np.clip(zc / np.sqrt(x * x + y * y + zc * zc), -1.0, 1.0)))
    return ra_new, dec_new


# @sc [decision:spin2_convention]
def lens_galaxies(
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    kappa_alm: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    *,
    deflection_alm: np.ndarray | jax.Array | None = None,
    spin2: Spin2Convention | str = Spin2Convention.IAU,
    deflect: bool = True,
    n_iter: int = 3,
    nthreads: int = 1,
) -> LensedGalaxies:
    """Lens each galaxy by the convergence of its own source redshift.

    `kappa_alm[i]` is the Born convergence for sources at shell `i`'s effective
    redshift (`lensing.born_convergence` maps, then `lensing.kappa_to_alm`);
    the fields at a galaxy are interpolated between shells with the radial
    basis of `shell_velocities`. When `deflect=True` (default), the deflection
    `alpha = grad psi`, with `psi_lm = -2 kappa_lm / (l (l + 1))`, is a field
    on the image plane, so the observed position `theta` of a galaxy at true
    position `beta` solves the lens equation `beta = exp_theta(-alpha(theta))`
    (moving along great circles); `n_iter` fixed-point iterations start from
    `theta = exp_beta(alpha(beta))`. When `deflect=False`, positions are left
    at `(ra, dec)` and convergence, shear, and magnification are evaluated
    there. Convergence, shear and the magnification
    `mu = 1 / ((1 - kappa)^2 - |gamma|^2)` are evaluated at the returned
    positions.

    `spin2` sets the sign convention of the returned `(gamma1, gamma2)` and is
    recorded on `LensedGalaxies.spin2`: `Spin2Convention.IAU` by default
    (`gamma2_IAU = -gamma2_HEALPix`, matching `catalog.paint_sources`,
    `TruthCatalog`, and `observe.pixels`), or `Spin2Convention.HEALPIX` for
    field-level HEALPix components.

    For a flux-limited sample, draw galaxies deeper than the limit, multiply
    fluxes by `mu` (and sizes by `sqrt(mu)`), and apply the cut: the counts
    then carry magnification bias with the sample's own slope, and the
    deflection dilutes their density by the remaining `1 / mu`.

    `deflection_alm`, shape `(S, 2, nalm)`, replaces the Born gradient by a
    given deflection field per shell: spin-1 `[E, B]` harmonic coefficients in
    the HEALPix convention, whose synthesis gives `(alpha_theta, alpha_phi)`
    in radians along the local south and east unit vectors
    (`E_lm = sqrt(l (l + 1)) psi_lm = -2 kappa_lm / sqrt(l (l + 1))` for the
    Born potential; the convention of `narcissus.fields.raytrace`).

    Not differentiable (evaluation at discrete positions).
    """
    from ..fields import lensing, sht

    conv = Spin2Convention.parse(spin2)
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    k_np = np.asarray(kappa_alm)
    lmax = _alm_lmax(k_np.shape[-1])
    ell_idx, _ = sht.alm_ell_m(lmax)
    ell = np.arange(lmax + 1, dtype=np.float64)
    shear_fl = np.asarray(lensing.kappa_to_shear_factor(lmax))[ell_idx]
    defl_fl = np.where(ell > 0, -2.0 / np.sqrt(np.maximum(ell * (ell + 1.0), 1.0)), 0.0)[ell_idx]
    zero = np.zeros(k_np.shape[-1], dtype=np.complex128)
    basis = _radial_basis(shells, z)

    def field(alm_of, spin, ncomp, r_all, d_all):
        out = np.zeros((ncomp, r_all.shape[0]))
        for i, (idx, w) in enumerate(basis):
            if idx.size:
                out[:, idx] += w * _synthesis_at(alm_of(i), spin, r_all[idx], d_all[idx], nthreads)
        return out

    if deflect:
        def alpha_at(r_all, d_all):
            if deflection_alm is None:
                return field(lambda i: np.stack([defl_fl * k_np[i], zero]), 1, 2, r_all, d_all)
            return field(lambda i: np.asarray(deflection_alm[i]), 1, 2, r_all, d_all)

        beta = _radec_to_xyz(ra, dec)
        ra_obs, dec_obs = _displace(ra, dec, *alpha_at(ra, dec))
        for _ in range(n_iter):
            a = alpha_at(ra_obs, dec_obs)
            back = _radec_to_xyz(*_displace(ra_obs, dec_obs, -a[0], -a[1]))
            theta = _radec_to_xyz(ra_obs, dec_obs) + (beta - back)
            ra_obs, dec_obs = _xyz_to_radec(theta)
    else:
        ra_obs, dec_obs = ra.copy(), dec.copy()
    kap = field(lambda i: k_np[i][None], 0, 1, ra_obs, dec_obs)[0]
    gam = field(lambda i: np.stack([shear_fl * k_np[i], zero]), 2, 2, ra_obs, dec_obs)
    gamma2 = -gam[1] if conv is Spin2Convention.IAU else gam[1]
    mu = 1.0 / ((1.0 - kap) ** 2 - gam[0] ** 2 - gam[1] ** 2)
    return LensedGalaxies(
        ra=ra_obs,
        dec=dec_obs,
        kappa=kap,
        gamma1=gam[0],
        gamma2=gamma2,
        magnification=mu,
        spin2=conv,
    )


# ---------------------------------------------------------------------------
# Halo occupation on the shells
# ---------------------------------------------------------------------------

_RHO_CRIT_H2 = 2.77536627e11  # critical density today in Msun / Mpc^3 / h^2
_G_MPC_KMS2 = 4.30091727e-9  # Newton's constant in Mpc (km/s)^2 / Msun


def _duffy_concentration(mass: np.ndarray, z: np.ndarray, h: float) -> np.ndarray:
    """Duffy et al. (2008) full-sample `c_200m(M, z)`."""
    return 10.14 * (mass / (2e12 / h)) ** -0.081 * (1.0 + z) ** -1.01


def populate_halos_hod(
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    halo_mass: np.ndarray,
    cosmo: Cosmology,
    key: jax.Array,
    *,
    log10_m_min: float,
    sigma_log10_m: float,
    log10_m0: float,
    log10_m1: float,
    alpha_sat: float,
    shell: np.ndarray | None = None,
    n_shells: int = 1,
    v_rad: np.ndarray | None = None,
    concentration: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> HaloGalaxyCatalog:
    """Populate a discrete halo catalog with central and satellite galaxies (Zheng et al. 2007).

    Each halo of mass `M` (`M_200m` in solar masses) hosts a central galaxy with
    probability `[1 + erf((log10 M - log10_m_min) / sigma_log10_m)] / 2` and, if it
    has one, a Poisson number of satellites with mean `((M - M_0) / M_1)^alpha_sat`.
    Satellites follow an NFW profile truncated at `r_200m` (Duffy et al. 2008
    concentration by default) in three dimensions, and receive a Gaussian
    line-of-sight virial velocity of dispersion `sqrt(G M / (2 r_200m))` added to
    any host radial velocity `v_rad` (in units of `c`).

    Not differentiable (discrete draws).
    """
    from scipy.special import erf, lambertw

    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    mass = np.asarray(halo_mass, dtype=np.float64)
    nh = ra.size
    sh_arr = np.zeros(nh, dtype=np.int32) if shell is None else np.asarray(shell, dtype=np.int32)
    n_sh = max(int(n_shells), int(sh_arr.max()) + 1 if nh else 1)
    if nh == 0:
        empty = np.empty(0, dtype=np.float64)
        return HaloGalaxyCatalog(
            ra=empty, dec=empty, z=empty, shell=np.empty(0, dtype=np.int32),
            shell_counts=np.zeros(n_sh, dtype=np.int64),
            central=np.empty(0, dtype=bool), halo=np.empty(0, dtype=np.int64),
            halo_mass=empty, v_los=empty, host_ra=empty, host_dec=empty,
        )

    words = _seed_words(key)
    rng = _generator(words, 2)
    lgm = np.log10(np.maximum(mass, 1.0))
    p_cen = 0.5 * (1.0 + erf((lgm - log10_m_min) / sigma_log10_m))
    has_cen = rng.random(nh) < p_cen
    m0 = 10.0**log10_m0
    m1 = 10.0**log10_m1
    lam_sat = np.where(mass > m0, np.maximum(mass - m0, 0.0) / m1, 0.0) ** alpha_sat
    n_sat = np.where(has_cen, rng.poisson(lam_sat), 0)

    cen = np.flatnonzero(has_cen)
    host = np.repeat(np.arange(nh, dtype=np.int64), n_sat)
    v_host = np.zeros(nh, dtype=np.float64) if v_rad is None else np.asarray(v_rad, dtype=np.float64)

    if host.size:
        z_min = max(0.0, float(z[host].min()) - 0.01)
        z_max = float(z[host].max()) + 0.01
        z_tab = np.linspace(z_min, z_max, 512)
        chi_tab, _, _, hc_tab = _background(cosmo, z_tab)
        zh = z[host]
        mh = mass[host]
        chi_h = np.interp(zh, z_tab, chi_tab)
        hc_h = np.interp(zh, z_tab, hc_tab)
        rho_m = float(cosmo.omega_m) * _RHO_CRIT_H2 * float(cosmo.h) ** 2
        conc = concentration or (lambda m, zz: _duffy_concentration(m, zz, float(cosmo.h)))
        r200 = (3.0 * mh / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
        c = np.asarray(conc(mh, zh), dtype=np.float64)
        m_c = np.log1p(c) - c / (1.0 + c)
        q = rng.random(host.size) * m_c
        x = -1.0 / np.real(lambertw(-np.exp(-q - 1.0))) - 1.0
        r = x * r200 / c
        mu = rng.uniform(-1.0, 1.0, host.size)
        phi = rng.uniform(0.0, 2.0 * math.pi, host.size)
        r_perp = r * np.sqrt(1.0 - mu * mu) / np.maximum(chi_h, 1e-6)
        ra_s, dec_s = _displace(ra[host], dec[host], r_perp * np.cos(phi), r_perp * np.sin(phi))
        z_s = zh + r * mu * hc_h
        sigma = np.sqrt(_G_MPC_KMS2 * mh / (2.0 * r200)) * np.sqrt(1.0 + zh) / C_KMS
        v_s = v_host[host] + sigma * rng.standard_normal(host.size)
    else:
        ra_s = dec_s = z_s = v_s = np.empty(0, dtype=np.float64)

    sh_out = np.concatenate([sh_arr[cen], sh_arr[host]])
    return HaloGalaxyCatalog(
        ra=np.concatenate([ra[cen], ra_s]),
        dec=np.concatenate([dec[cen], dec_s]),
        z=np.concatenate([z[cen], z_s]),
        shell=sh_out,
        shell_counts=np.bincount(sh_out, minlength=n_sh).astype(np.int64),
        central=np.concatenate([np.ones(cen.size, dtype=bool), np.zeros(host.size, dtype=bool)]),
        halo=np.concatenate([cen.astype(np.int64), host]),
        halo_mass=np.concatenate([mass[cen], mass[host]]),
        v_los=np.concatenate([v_host[cen], v_s]),
        host_ra=np.concatenate([ra[cen], ra[host]]),
        host_dec=np.concatenate([dec[cen], dec[host]]),
    )


def sample_halo_galaxies(
    deltas: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    cosmo: Cosmology,
    z_halo: np.ndarray,
    log10_mass: np.ndarray,
    halo_density: np.ndarray,
    halo_bias: np.ndarray,
    key: jax.Array,
    *,
    log10_m_min: float,
    sigma_log10_m: float,
    log10_m0: float,
    log10_m1: float,
    alpha_sat: float,
    concentration: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    visibility: np.ndarray | jax.Array | None = None,
    delta_alm: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
) -> HaloGalaxyCatalog:
    """Central and satellite galaxies in haloes drawn from the matter shells.

    Haloes of each mass bin are a Poisson sample of the shells with linear bias
    `b_h(M, z)` and comoving density `dn/dlog10 M` (`sample_galaxies`, so
    positions are exact when `delta_alm` is given). Each halo hosts a central
    with probability `<N_c> = [1 + erf((log10 M - log10_m_min) / sigma_log10_m)] / 2`
    and, if it has one, a Poisson number of satellites with mean
    `((M - M_0) / M_1)^alpha_sat` (Zheng et al. 2007). Satellites follow an NFW
    profile truncated at `r_200m` (concentration `c_200m(M, z)`, Duffy et al.
    2008 by default) in three dimensions, which displaces them on the sky and
    in redshift, and carry a Gaussian line-of-sight velocity of dispersion
    `sqrt(G M / (2 r_200m))`.

    Not differentiable (discrete draws).

    Parameters
    ----------
    deltas, shells
        Matter shells `(S, npix)` and their radial windows.
    cosmo
        Cosmology for distances and the mean matter density.
    z_halo, log10_mass
        Redshift grid `(Z,)` and equally spaced mass-bin centres `(M,)` (`log10` of `M_200m` in solar masses).
    halo_density
        Comoving halo mass function `dn/dlog10 M` in Mpc^-3, shape `(Z, M)`.
    halo_bias
        Linear halo bias, shape `(Z, M)`.
    key
        JAX PRNG key.
    log10_m_min, sigma_log10_m, log10_m0, log10_m1, alpha_sat
        Halo-occupation parameters (masses in `log10` solar masses).
    concentration
        Optional `c_200m(M, z)`.
    visibility, delta_alm, nthreads
        As in `sample_galaxies`.

    Returns
    -------
    HaloGalaxyCatalog
    """
    from scipy.special import erf, lambertw

    z_halo = np.asarray(z_halo, dtype=np.float64)
    log10_mass = np.asarray(log10_mass, dtype=np.float64)
    dlog = float(np.mean(np.diff(log10_mass))) if log10_mass.size > 1 else 1.0
    chi, _, _, h_over_c = _background(cosmo, z_halo)
    sr_to_arcmin2 = (180.0 * 60.0 / math.pi) ** 2
    rho_m = float(cosmo.omega_m) * _RHO_CRIT_H2 * float(cosmo.h) ** 2
    conc = concentration or (lambda m, z: _duffy_concentration(m, z, float(cosmo.h)))
    words = _seed_words(key)

    parts = []
    n_haloes = 0
    for m, lgm in enumerate(log10_mass):
        nz_bin = np.asarray(halo_density, dtype=np.float64)[:, m] * dlog * chi**2 / h_over_c
        ngal = 0.0
        for sh in shells:
            z_s, nz_s = restrict_nz(z_halo, nz_bin, sh)
            ngal += float(np.trapezoid(nz_s, z_s)) / sr_to_arcmin2
        if ngal <= 0.0:
            continue
        b_m = np.asarray(halo_bias, dtype=np.float64)[:, m]
        haloes = sample_galaxies(
            deltas,
            shells,
            z_halo,
            nz_bin,
            ngal,
            jax.random.fold_in(key, m),
            bias=lambda z, _b=b_m: np.interp(z, z_halo, _b),
            visibility=visibility,
            delta_alm=delta_alm,
            nthreads=nthreads,
        )
        nh = haloes.size
        if nh == 0:
            continue
        mass = 10.0**lgm
        rng = _generator(words, 1, m)
        p_cen = 0.5 * (1.0 + erf((lgm - log10_m_min) / sigma_log10_m))
        has_cen = rng.random(nh) < p_cen
        lam_sat = ((mass - 10.0**log10_m0) / 10.0**log10_m1) ** alpha_sat if mass > 10.0**log10_m0 else 0.0
        n_sat = np.where(has_cen, rng.poisson(lam_sat, size=nh), 0)

        host = np.repeat(np.arange(nh), n_sat)
        zh = haloes.z[host]
        chi_h = np.interp(zh, z_halo, chi)
        hc_h = np.interp(zh, z_halo, h_over_c)
        r200 = (3.0 * mass / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
        c = np.asarray(conc(np.full(host.size, mass), zh), dtype=np.float64)
        m_c = np.log1p(c) - c / (1.0 + c)
        q = rng.random(host.size) * m_c
        x = -1.0 / np.real(lambertw(-np.exp(-q - 1.0))) - 1.0
        r = x * r200 / c
        mu = rng.uniform(-1.0, 1.0, host.size)
        phi = rng.uniform(0.0, 2.0 * math.pi, host.size)
        r_perp = r * np.sqrt(1.0 - mu * mu) / chi_h
        ra_s, dec_s = _displace(haloes.ra[host], haloes.dec[host], r_perp * np.cos(phi), r_perp * np.sin(phi))
        z_s = zh + r * mu * hc_h
        sigma = math.sqrt(_G_MPC_KMS2 * mass / (2.0 * r200)) * np.sqrt(1.0 + zh) / C_KMS
        v_s = sigma * rng.standard_normal(host.size)

        cen = np.flatnonzero(has_cen)
        parts.append(
            dict(
                ra=np.concatenate([haloes.ra[cen], ra_s]),
                dec=np.concatenate([haloes.dec[cen], dec_s]),
                z=np.concatenate([haloes.z[cen], z_s]),
                shell=np.concatenate([haloes.shell[cen], haloes.shell[host]]),
                central=np.concatenate([np.ones(cen.size, bool), np.zeros(host.size, bool)]),
                halo=n_haloes + np.concatenate([cen, host]),
                halo_mass=np.full(cen.size + host.size, mass),
                v_los=np.concatenate([np.zeros(cen.size), v_s]),
                host_ra=np.concatenate([haloes.ra[cen], haloes.ra[host]]),
                host_dec=np.concatenate([haloes.dec[cen], haloes.dec[host]]),
            )
        )
        n_haloes += nh

    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else None
    if cols is None:
        empty = np.empty(0)
        cols = dict(ra=empty, dec=empty, z=empty, shell=np.empty(0, np.int32), central=np.empty(0, bool),
                    halo=np.empty(0, np.int64), halo_mass=empty, v_los=empty, host_ra=empty, host_dec=empty)
    return HaloGalaxyCatalog(
        shell_counts=np.bincount(cols["shell"], minlength=len(shells)).astype(np.int64),
        **cols,
    )


def stein_bias_correction(delta: ArrayLike, b_target: float, *, damping: float = 0.85) -> float:
    """Invert Stein's lemma on a lognormal overdensity map so clipped `1 + b_raw * delta`
    realises target linear-scale bias `b_target`.

    For `b_target <= 1.0`, `1 + b * delta > 0` everywhere on a lognormal shell (no clipping),
    so `b_raw == b_target`.
    """
    b_t = float(b_target)
    if b_t <= 1.0:
        return b_t
    arr = np.asarray(delta).ravel()
    step = max(1, arr.size // 250_000)
    d = arr[::step].astype(np.float64)

    def b_lin(br: float) -> float:
        x = 1.0 + br * d
        pos = x > 0.0
        den = float(np.mean(np.where(pos, x, 0.0)))
        if den <= 0.0:
            return br
        raw_lin = br * float(np.mean((1.0 + d) * pos)) / den
        return br + damping * (raw_lin - br)

    lo, hi = b_t, b_t * 2.5
    while b_lin(hi) < b_t and hi < 12.0:
        hi *= 1.5
    if b_lin(hi) < b_t:
        return hi
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if b_lin(mid) < b_t:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _uniform_points_in_footprint(
    visibility: np.ndarray | None,
    n: int,
    rng: np.random.Generator,
    *,
    subpixel_depth: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw `n` positions proportional to a HEALPix RING `visibility` map (or full-sky if `None`)."""
    if n <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if visibility is None:
        ra = rng.uniform(0.0, 360.0, size=n)
        dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n)))
        return ra, dec
    vis = np.asarray(visibility, dtype=np.float64)
    nside = sht.npix2nside(vis.shape[0])
    inside = np.flatnonzero(vis > 0.0)
    if inside.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    p = vis[inside]
    p = p / np.sum(p)
    hpx_coarse = ducc0.healpix.Healpix_Base(nside, "RING")
    parent_ring = rng.choice(inside, size=n, p=p)
    parent_nest = hpx_coarse.ring2nest(parent_ring)
    scale = 1 << int(subpixel_depth)
    sub = parent_nest.astype(np.int64) * (scale * scale) + rng.integers(0, scale * scale, size=n)
    hpx_fine = ducc0.healpix.Healpix_Base(nside * scale, "NEST")
    ang = hpx_fine.pix2ang(sub)  # (n, 2) (theta, phi)
    return np.degrees(ang[:, 1]), 90.0 - np.degrees(ang[:, 0])


def sample_galaxies_from_alm(
    delta_alm: ArrayLike,
    ngal: float,
    key: jax.Array,
    *,
    visibility: ArrayLike | None = None,
    region_map: ArrayLike | None = None,
    region_weights: ArrayLike | None = None,
    lmax: int | None = None,
    envelope_margin: float = 1.2,
    subpixel_depth: int = 6,
    epsilon: float | None = None,
    nthreads: int = 1,
    device: str = "auto",
    return_over: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, int]:
    """Sample off-grid Poisson galaxy positions from a harmonic overdensity field `delta_alm`.

    Draws candidates at uniform intensity `top * nbar` inside `visibility` (or full sky)
    and thins each candidate with probability `clip(1 + delta(ra, dec), 0, inf) * r(ra, dec) / top`
    using exact off-grid spherical harmonic evaluation (zero HEALPix pixel window).

    Parameters
    ----------
    delta_alm
        Spin-0 complex harmonic coefficients `(nalm,)` of the galaxy overdensity field `delta_g`.
    ngal
        Mean galaxy surface density in `arcmin^-2` over the full-coverage sky.
    key
        Explicit JAX PRNG key.
    visibility
        Optional 1D HEALPix RING coverage map in `[0, 1]` (or nonnegative weights).
    region_map, region_weights
        Optional HEALPix RING integer region index map and per-region density multiplier array
        (e.g. imaging-survey depth steps).
    lmax
        Band limit (inferred from `delta_alm` if omitted).
    envelope_margin
        Safety factor multiplying the grid maximum of `1 + delta` for the thinning envelope.
    subpixel_depth
        HEALPix nested sub-pixel depth (`4^subpixel_depth` sub-pixels per visibility pixel).
    epsilon
        Accuracy target for CPU `ducc0.sht.synthesis_general`.
    nthreads
        CPU threads for `ducc0`.
    device
        `"auto"` (GPU when available, else CPU), `"cpu"`, or `"gpu"`.
    return_over
        If `True`, return `(ra, dec, n_over)` where `n_over` counts candidates whose local
        intensity exceeded the thinning envelope `top`.
    """
    alm_j = jnp.asarray(delta_alm)
    if alm_j.ndim != 1:
        raise ValueError(f"Expected 1D delta_alm (nalm,), got shape {alm_j.shape}")
    lmax_val = sht.alm_size_to_lmax(alm_j.shape[0]) if lmax is None else int(lmax)
    resolved_dev = _gpu_sht.resolve_device(device)

    # Estimate upper bound of (1 + delta) via fast GL synthesis at lmax
    nt, nph = sht.gl_shape(lmax_val, oversample=1.0)
    if resolved_dev == "gpu":
        d_grid = _gpu_sht.alm2map_gl_gpu(alm_j, lmax=lmax_val, spin=0, ntheta=nt, nphi=nph)
        d_max = float(jnp.max(d_grid))
        del d_grid
    else:
        alm_np = np.asarray(alm_j)
        d_grid = ducc0.sht.synthesis_2d(
            alm=alm_np[None, :], spin=0, lmax=lmax_val, mmax=lmax_val,
            geometry="GL", ntheta=nt, nphi=nph, nthreads=int(nthreads),
        )[0]
        d_max = float(np.max(d_grid))
        del d_grid

    if region_weights is not None:
        if region_map is None:
            raise ValueError("region_weights requires region_map")
        step = np.asarray(region_weights, dtype=np.float64)
        reg_max = float(np.max(step))
    else:
        step = None
        reg_max = 1.0

    top = float(envelope_margin) * reg_max * max(1.0 + d_max, 1e-6)
    vis_np = None if visibility is None else np.asarray(visibility, dtype=np.float64)
    if vis_np is None:
        area_arcmin2 = ARCMIN2_SPHERE
    else:
        area_arcmin2 = float(np.mean(vis_np)) * ARCMIN2_SPHERE

    seed_words = np.asarray(jax.random.bits(key, (4,), dtype=jnp.uint32), dtype=np.uint32)
    rng = np.random.default_rng(seed_words)
    n_cand = int(rng.poisson(max(top * float(ngal) * area_arcmin2, 0.0)))
    if n_cand == 0:
        empty = np.empty(0, dtype=np.float64)
        return (empty, empty, 0) if return_over else (empty, empty)

    ra_c, dec_c = _uniform_points_in_footprint(vis_np, n_cand, rng, subpixel_depth=subpixel_depth)
    if resolved_dev == "gpu":
        delta_c_j, _, _ = _gpu_sht.synthesis_points_kqu_gpu(
            alm_j.astype(jnp.complex64), None, ra_c, dec_c, lmax=lmax_val
        )
        delta_c = np.asarray(delta_c_j, dtype=np.float64)
    else:
        alm_np = np.asarray(alm_j)
        eps = sht._default_epsilon(sht._real_dtype(alm_j.dtype), epsilon)
        loc = np.empty((n_cand, 2), dtype=np.float64)
        np.subtract(90.0, dec_c, out=loc[:, 0])
        np.deg2rad(loc[:, 0], out=loc[:, 0])
        np.mod(ra_c, 360.0, out=loc[:, 1])
        np.deg2rad(loc[:, 1], out=loc[:, 1])
        delta_c = ducc0.sht.synthesis_general(
            alm=alm_np[None, :], spin=0, lmax=lmax_val, mmax=lmax_val,
            loc=loc, epsilon=eps, nthreads=int(nthreads),
        )[0].astype(np.float64, copy=False)

    mu = 1.0 + delta_c
    if step is not None and region_map is not None:
        rmap = np.asarray(region_map)
        r_nside = sht.npix2nside(rmap.shape[0])
        hpx_r = ducc0.healpix.Healpix_Base(r_nside, "RING")
        loc_r = np.column_stack([np.radians(90.0 - dec_c), np.radians(np.mod(ra_c, 360.0))])
        mu = mu * step[rmap[hpx_r.ang2pix(loc_r)]]

    n_over = int(np.sum(mu > top))
    keep = rng.uniform(0.0, top, size=n_cand) < mu
    ra_out = ra_c[keep]
    dec_out = dec_c[keep]
    if return_over:
        return ra_out, dec_out, n_over
    return ra_out, dec_out
