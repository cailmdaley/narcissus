"""Intrinsic alignments of galaxy shapes on lightcone matter shells.

Galaxies are stretched by the tidal field of the matter around them, so their
intrinsic shapes are correlated with each other (II) and with the lensing
shear of galaxies behind them (GI). This module builds the intrinsic shear
field $\\gamma^I$ of every matter shell from the shell's density and returns
it as spin-2 harmonic coefficients, in the same convention as the lensing
shear of `narcissus.fields.lensing`, so a catalogue can add it to the intrinsic
ellipticity of each galaxy before lensing (`catalog.paint_sources`).

Three models are provided.

- **NLA** (non-linear alignment): $\\gamma^I = C_1(z)\\, s_{ij}$, with $s_{ij}$
  the trace-free tidal tensor of the non-linear matter field. On a shell this
  is an effective convergence $F(z)\\,\\delta$ passed through the spherical
  Kaiser-Squires operator, exact in the thin-shell (Limber) limit.
- **TATT** (tidal alignment and tidal torquing, Blazek et al. 2019): adds the
  density-weighting term $C_{1\\delta}\\,\\delta\\, s_{ij}$ and the torquing term
  $C_2\\,(s_{ik}s_{kj} - s^2\\delta_{ij}/3)$. These are quadratic in the 3D
  field, and a product of shell-projected fields misses the radial modes
  shorter than a shell, so their contribution is drawn as a Gaussian field
  whose shell spectra, and cross-spectra with the shell density, are the
  one-loop TATT spectra projected onto the shells. NLA remains the
  deterministic linear part, so with $C_{1\\delta} = C_2 = 0$ TATT reduces
  exactly to NLA.
- **Infusion** (Harnois-Deraps et al. 2026): the density-weighted NLA and
  tidal-torquing terms formed as products of shell fields,
  $\\gamma^I = [C_1 + (C_{1\\delta} + C_2/3)\\,\\delta]\\,\\gamma[\\delta]$, which keeps
  their non-Gaussian structure but misses the radial modes shorter than a shell.
- **Lagrangian alignments** (`lagrangian_intrinsic_shear_alm`, after HYMALAIA, Maion
  et al. 2024, and Kokron, Ivanov & Sullivan 2026): the shape field is a sum of tensor
  operators of the linear field, $s_{ij}$, $\\delta s_{ij}$ and $s_{ik}s_{kj}$, carried
  by particles from their Lagrangian positions and painted on the lightcone by
  `nbody.pm_shells(..., operators=...)`. The quadratic terms are products in 3D,
  advected by the particle dynamics, so the field is non-Gaussian and density
  weighted by construction.

Conventions follow CCL (`pyccl.nl_pt.translate_IA_norm`):
$C_1 = -A_1 \\bar C_1 \\rho_{\\rm crit} \\Omega_m / D(z)$,
$C_{1\\delta} = -A_{1\\delta} \\bar C_1 \\rho_{\\rm crit} \\Omega_m / D(z)$ and
$C_2 = 5 A_2 \\bar C_1 \\rho_{\\rm crit} \\Omega_m / D(z)^2$, with
$\\bar C_1 \\rho_{\\rm crit} = 5 \\times 10^{-14}\\,h^{-2} M_\\odot^{-1}{\\rm Mpc}^3
\\times \\rho_{\\rm crit,0}$ and $D(0) = 1$. A positive $A_1$ gives $C^{GI}_\\ell < 0$.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Complex, Float
import numpy as np

from ..cosmology import theory
from . import lensing, sht

__all__ = [
    "C1_RHO_CRIT",
    "nla_amplitude",
    "tatt_amplitudes",
    "shell_nz_weights",
    "intrinsic_convergence",
    "intrinsic_shear_alm",
    "tatt_basis_pk",
    "tatt_shell_spectra",
    "tatt_intrinsic_shear_alm",
    "lagrangian_intrinsic_shear_alm",
    "intrinsic_shear_at",
    "infusion_intrinsic_shear",
]

# 5e-14 h^-2 Msun^-1 Mpc^3 times rho_crit,0 = 2.77536627e11 h^2 Msun Mpc^-3 (CCL's constant).
C1_RHO_CRIT = 5e-14 * 2.77536627e11


def _redshift_scaling(z: jax.Array, eta: float | jax.Array, z_pivot: float) -> jax.Array:
    return ((1.0 + z) / (1.0 + z_pivot)) ** eta


# @sc [decision:astrophysics_and_cmb.ia_field_model]
def nla_amplitude(
    cosmo: theory.Cosmology,
    z: jax.Array,
    *,
    a_ia: float | jax.Array = 1.0,
    eta: float | jax.Array = 0.0,
    z_pivot: float = 0.62,
) -> jax.Array:
    """NLA coefficient $F(z)$ that turns a matter overdensity into an effective convergence.

    $$F(z) = -A_{\\rm IA} \\left(\\frac{1+z}{1+z_{\\rm pivot}}\\right)^{\\eta}
    \\frac{\\bar C_1 \\rho_{\\rm crit} \\Omega_m}{D(z)}$$

    Differentiable with respect to `cosmo`, `a_ia` and `eta`.

    Parameters
    ----------
    cosmo
        Cosmology; uses `omega_m` (total matter) and the linear growth `D(z)`, `D(0) = 1`.
    z
        Redshifts, any shape (typically the shells' effective redshifts).
    a_ia
        Alignment amplitude $A_{\\rm IA}$: a scalar, or an array broadcasting against `z`
        (for example one value per shell, already multiplied by a luminosity
        scaling $\\langle (L/L_0)^\\beta \\rangle$).
    eta, z_pivot
        Power-law redshift dependence $((1+z)/(1+z_{\\rm pivot}))^\\eta$.

    Returns
    -------
    Array of the shape of `z` (broadcast with `a_ia`), dimensionless.
    """
    z = jnp.asarray(z, dtype=jnp.float64)
    growth = theory.linear_growth(cosmo, z)
    scale = _redshift_scaling(z, eta, z_pivot)
    return -jnp.asarray(a_ia) * scale * C1_RHO_CRIT * jnp.asarray(cosmo.omega_m) / growth


# @sc [decision:astrophysics_and_cmb.ia_field_model]
def tatt_amplitudes(
    cosmo: theory.Cosmology,
    z: jax.Array,
    *,
    a1: float | jax.Array = 1.0,
    a1delta: float | jax.Array | None = None,
    bias_ta: float | jax.Array = 0.0,
    a2: float | jax.Array = 0.0,
    eta1: float | jax.Array = 0.0,
    eta2: float | jax.Array = 0.0,
    z_pivot: float = 0.62,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """TATT coefficients $(C_1, C_{1\\delta}, C_2)$ at redshifts `z`, in CCL's convention.

    $C_1$ is `nla_amplitude` with $(A_1, \\eta_1)$;
    $C_{1\\delta} = A_{1\\delta} \\cdot (C_1 / A_1)$ with
    $A_{1\\delta} = b_{\\rm TA} A_1$ unless `a1delta` is given;
    $C_2 = 5 A_2 ((1+z)/(1+z_{\\rm pivot}))^{\\eta_2} \\bar C_1\\rho_{\\rm crit}\\Omega_m / D(z)^2$
    (the DES convention of `translate_IA_norm`, `Om_m2_for_c2=False`).
    Differentiable with respect to every argument but `z_pivot`.

    Returns
    -------
    `(c1, c1delta, c2)`, each of the shape of `z`, dimensionless.
    """
    z = jnp.asarray(z, dtype=jnp.float64)
    growth = theory.linear_growth(cosmo, z)
    base = C1_RHO_CRIT * jnp.asarray(cosmo.omega_m)
    scale1 = _redshift_scaling(z, eta1, z_pivot)
    a1 = jnp.asarray(a1)
    a1d = bias_ta * a1 if a1delta is None else jnp.asarray(a1delta)
    c1 = -a1 * scale1 * base / growth
    c1delta = -a1d * scale1 * base / growth
    c2 = 5.0 * jnp.asarray(a2) * _redshift_scaling(z, eta2, z_pivot) * base / growth**2
    return c1, c1delta, c2


def shell_nz_weights(
    shells: Sequence[theory.RadialWindow],
    z: np.ndarray,
    nz: jax.Array,
) -> jax.Array:
    """Fraction of each source bin's galaxies that sits in each shell.

    $p_{bs} = \\int W_s(z)\\, n_b(z)\\, dz \\,/\\, \\sum_{s'} \\int W_{s'}(z)\\, n_b(z)\\, dz$,
    integrated by the trapezoid rule on the union of `z` and the window nodes.
    For triangular windows, which sum to one, this is the partition of `n_b(z)`
    onto the shells. Differentiable with respect to `nz`.

    Parameters
    ----------
    shells
        Radial windows (`theory.RadialWindow` or `glass.RadialWindow`).
    z
        Redshift grid of `nz`, shape `(Nz,)`, increasing.
    nz
        Source redshift distributions, shape `(Nz,)` or `(B, Nz)`; need not be normalised.

    Returns
    -------
    Weights of shape `(S,)` or `(B, S)`, summing to one along the last axis.
    """
    z = np.asarray(z, dtype=np.float64)
    nodes = np.concatenate([z] + [np.asarray(s.za, dtype=np.float64) for s in shells])
    z_u = np.unique(nodes[(nodes >= z[0]) & (nodes <= z[-1])])
    nz = jnp.asarray(nz)
    nz_u = jax.vmap(lambda f: jnp.interp(z_u, z, f))(jnp.atleast_2d(nz))  # (B, Nu)
    win = np.stack(
        [np.interp(z_u, np.asarray(s.za), np.asarray(s.wa), left=0.0, right=0.0) for s in shells]
    )  # (S, Nu)
    dz = np.diff(z_u)
    trap = np.zeros_like(z_u)
    trap[:-1] += 0.5 * dz
    trap[1:] += 0.5 * dz
    mass = nz_u @ jnp.asarray((win * trap).T)  # (B, S)
    weights = mass / jnp.sum(mass, axis=-1, keepdims=True)
    return weights[0] if jnp.ndim(nz) == 1 else weights


def intrinsic_convergence(
    delta: jax.Array,
    amplitude: jax.Array,
    *,
    weights: jax.Array | None = None,
) -> jax.Array:
    """NLA effective convergence $\\kappa^I = F\\,\\delta$ of shells, or of source bins.

    Linear in `delta`, so it works on maps (HEALPix `(S, npix)` or Gauss-Legendre
    `(S, ntheta, nphi)`) and on harmonic coefficients `(S, nalm)` alike. With
    `weights`, returns $\\kappa^I_b = \\sum_s p_{bs} F_s \\delta_s$ per source bin; the
    rows `weights * amplitude` can also be stacked with the Born source weights
    and passed to `lensing.stream_born_convergence`, which then returns the
    lensing and intrinsic convergence of every bin in one streaming pass.
    Pass the result to `lensing.kappa_to_shear` (maps) or
    `lensing.kappa_alm_to_shear_alm` (coefficients) for the intrinsic shear.
    Differentiable with respect to every input.

    Parameters
    ----------
    delta
        Shell overdensities, `(S, ...)`.
    amplitude
        Per-shell NLA coefficient $F_s$ from `nla_amplitude`, shape `(S,)`.
    weights
        Optional `(B, S)` source weights from `shell_nz_weights`.

    Returns
    -------
    `(S, ...)`, or `(B, ...)` with `weights`.
    """
    delta = jnp.asarray(delta)
    rdtype = delta.real.dtype
    amp = jnp.asarray(amplitude).astype(rdtype)
    if weights is None:
        return amp.reshape(amp.shape + (1,) * (delta.ndim - 1)) * delta
    rows = jnp.asarray(weights).astype(rdtype) * amp[None, :]
    return jnp.tensordot(rows, delta, axes=(1, 0))


def intrinsic_shear_alm(
    delta_alm: jax.Array,
    amplitude: jax.Array,
    *,
    weights: jax.Array | None = None,
    lmax: int | None = None,
) -> jax.Array:
    """NLA intrinsic shear of matter shells, or of source bins, as spin-2 `[E, B]` coefficients.

    `intrinsic_convergence` followed by the spherical Kaiser-Squires factor of
    `lensing.kappa_alm_to_shear_alm`, so the intrinsic shear has the sign and
    normalisation of the lensing shear and $B = 0$. Linear, and differentiable
    with respect to every input.

    Parameters
    ----------
    delta_alm
        Matter overdensity coefficients of the shells, shape `(S, nalm)`
        (HEALPix ordering, for example `sht.map2alm` of lognormal shells).
    amplitude
        Per-shell NLA coefficient $F_s$ from `nla_amplitude`, shape `(S,)`.
    weights
        Optional `(B, S)` source weights from `shell_nz_weights`; with them the
        output is one field per source bin instead of one per shell.
    lmax
        Band limit of `delta_alm` (inferred when omitted).

    Returns
    -------
    `(S, 2, nalm)`, or `(B, 2, nalm)` with `weights`.
    """
    delta_alm = jnp.asarray(delta_alm)
    if lmax is None:
        lmax = sht.alm_size_to_lmax(delta_alm.shape[-1])
    kappa_ia = intrinsic_convergence(delta_alm, amplitude, weights=weights)
    return jax.vmap(lambda a: lensing.kappa_alm_to_shear_alm(a, lmax=lmax))(kappa_ia)


_TATT_BASIS = (
    "delta_cdelta",
    "delta_c2",
    "cdelta_cdelta",
    "c2_c2",
    "cdelta_c2",
    "cdelta_cdelta_bb",
    "c2_c2_bb",
    "cdelta_c2_bb",
)


def tatt_basis_pk(
    k: np.ndarray,
    pk_lin: jax.Array | np.ndarray,
    *,
    low_extrap: float = -5.0,
    high_extrap: float = 3.0,
    c_window: float = 0.75,
) -> dict[str, jax.Array]:
    """One-loop TATT basis power spectra at $z = 0$.

    With the default CCL `EulerianPTCalculator` settings
    (`low_extrap=-5.0`, `high_extrap=3.0`, `c_window=0.75`), delegates to the
    pure-JAX FAST-PT implementation in `narcissus.cosmology.spectra.one_loop_pk`, so the
    basis is differentiable with respect to `pk_lin` with no optional `fastpt`
    dependency. Non-default extrapolation or window settings fall back to the
    optional `fastpt` package. At redshift $z$ each spectrum is multiplied by
    $D(z)^4$.

    Parameters
    ----------
    k
        Logarithmically spaced wavenumbers in Mpc^-1, shape `(Nk,)`.
    pk_lin
        Linear matter power spectrum at $z = 0$ in Mpc^3, shape `(Nk,)`.
    low_extrap, high_extrap, c_window
        FAST-PT extrapolation range ($\\log_{10} k$) and window, as in CCL.

    Returns
    -------
    Dict of `(Nk,)` arrays in Mpc^3: `delta_cdelta` ($A_{0|0E} + C_{0|0E}$,
    multiplies $C_{1\\delta}$ in $P_{\\delta I}$), `delta_c2` ($A_{0|E2} + B_{0|E2}$),
    `cdelta_cdelta` ($A_{0E0E}$), `c2_c2` ($A_{E2E2}$), `cdelta_c2` ($D_{0E|E2}$),
    and the B-mode counterparts `cdelta_cdelta_bb`, `c2_c2_bb`, `cdelta_c2_bb`.
    """
    if (low_extrap, high_extrap, c_window) == (-5.0, 3.0, 0.75):
        from ..cosmology import spectra

        return spectra.one_loop_pk(np.asarray(k, dtype=np.float64), jnp.asarray(pk_lin), names=_TATT_BASIS)

    import fastpt

    k = np.asarray(k, dtype=np.float64)
    pt = fastpt.FASTPT(
        k, to_do=["IA"], low_extrap=low_extrap, high_extrap=high_extrap, n_pad=len(k)
    )
    kw = {"P": np.asarray(pk_lin, dtype=np.float64), "P_window": None, "C_window": c_window}
    a00e, c00e, a0e0e, a0b0b = pt.IA_ta(**kw)
    ae2e2, ab2b2 = pt.IA_tt(**kw)
    a0e2, b0e2, d0ee2, d0bb2 = pt.IA_mix(**kw)
    terms = (a00e + c00e, a0e2 + b0e2, a0e0e, ae2e2, d0ee2, a0b0b, ab2b2, d0bb2)
    return {name: jnp.asarray(t, dtype=jnp.float64) for name, t in zip(_TATT_BASIS, terms)}


def tatt_shell_spectra(
    cosmo: theory.Cosmology,
    shells: Sequence[theory.RadialWindow],
    lmax: int,
    k: np.ndarray,
    basis: dict[str, np.ndarray],
) -> dict[str, jax.Array]:
    """Project the TATT basis spectra onto shell pairs in the Limber approximation.

    For each basis spectrum $T(k)$, returns
    $B_{ss'}(\\ell) = \\int d\\chi\\, w_s w_{s'} \\chi^{-2}\\, D^4(z)\\, T((\\ell + 1/2)/\\chi)$,
    with $w_s$ the normalised shell windows, through `theory.shell_cls_from_pk`
    (`method="limber"`). These are the shell spectra that `tatt_intrinsic_shear_alm`
    combines with the per-shell coefficients. Differentiable with respect to the
    background of `cosmo` (the basis itself is fixed).

    Returns
    -------
    Dict with the keys of `basis`, each `(S, S, lmax + 1)`.
    """
    log_k = jnp.log(jnp.asarray(k, dtype=jnp.float64))

    def project(table: np.ndarray) -> jax.Array:
        table_j = jnp.asarray(table, dtype=jnp.float64)

        def pk_fn(c: theory.Cosmology, kk: jax.Array, z: jax.Array) -> jax.Array:
            kk = jnp.broadcast_to(kk, (z.shape[0],) + kk.shape[-1:])
            growth4 = theory.linear_growth(c, z) ** 4
            vals = jnp.interp(jnp.log(kk), log_k, table_j, left=0.0, right=0.0)
            return growth4[:, None] * vals

        return theory.shell_cls_from_pk(cosmo, shells, lmax, pk_fn, method="limber")

    return {name: project(basis[name]) for name in _TATT_BASIS}


def _psd_factor(cov: jax.Array) -> jax.Array:
    """Factor `F` with `F F^T` the positive part of each `(S, S)` matrix of `(S, S, nl)` spectra.

    Negative eigenvalues are clipped to zero; returns `(nl, S, S)`.
    """
    g = jnp.moveaxis(cov, -1, 0)
    g = 0.5 * (g + jnp.swapaxes(g, -1, -2))
    lam, vec = jnp.linalg.eigh(g)
    pos = lam > 0.0
    root = jnp.where(pos, jnp.sqrt(jnp.where(pos, lam, 1.0)), 0.0)
    return vec * root[:, None, :]


def _correlated_alm(factor: jax.Array, latents: jax.Array, lmax: int, dtype, *, chunk: int = 256) -> jax.Array:
    """Gaussian `alm` `(S, nalm)` with cross-spectra `F_l F_l^T` from a per-multipole factor `(nl, S, S)`.

    For each block of `chunk` multipoles, gathers the coefficients onto an `(S, l, m)` grid,
    applies the factors as one batched matrix product over `l`, and scatters back:
    `O(lmax^2 S^2)` operations and `O(chunk lmax S)` working memory.
    """
    nl = lmax + 1
    n_alm = sht.nalm(lmax)
    u = jnp.pad(sht.real_to_complex_alm(jnp.asarray(latents, dtype=dtype), lmax), ((0, 0), (0, 1)))
    f = factor.astype(dtype)
    out = jnp.zeros_like(u)
    m = np.arange(nl)[None, :]
    for l0 in range(0, nl, chunk):
        ell = np.arange(l0, min(l0 + chunk, nl))[:, None]
        grid = np.where(m <= ell, m * (2 * lmax + 1 - m) // 2 + ell, n_alm)  # (l, m) -> alm index
        block = jnp.einsum("lsj,jlm->slm", f[l0 : l0 + ell.shape[0]], u[:, grid])
        out = out.at[:, grid].set(block)
    return out[:, :n_alm]


def _tatt_split(
    cls: jax.Array,
    basis_cls: dict[str, jax.Array],
    c1delta: jax.Array,
    c2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Split the quadratic TATT terms into a gain on the shell density and residual spectra.

    Returns the per-shell gain `a` `(S, nl)` and factors `(nl, S, S)` of the E- and
    B-mode residual spectra (negative eigenvalues clipped) drawn by `tatt_intrinsic_shear_alm`.
    """
    c1delta = jnp.asarray(c1delta, dtype=jnp.float64)
    c2 = jnp.asarray(c2, dtype=jnp.float64)
    b = basis_cls

    def diag(m: jax.Array) -> jax.Array:
        return jnp.diagonal(m, axis1=0, axis2=1).T  # (S, nl)

    x_diag = c1delta[:, None] * diag(b["delta_cdelta"]) + c2[:, None] * diag(b["delta_c2"])
    c_diag = diag(cls)
    a = jnp.where(c_diag > 0.0, x_diag / jnp.where(c_diag > 0.0, c_diag, 1.0), 0.0)

    def quad(cd_cd: jax.Array, c2_c2: jax.Array, cd_c2: jax.Array) -> jax.Array:
        cd_i, cd_j = c1delta[:, None, None], c1delta[None, :, None]
        c2_i, c2_j = c2[:, None, None], c2[None, :, None]
        return cd_i * cd_j * cd_cd + c2_i * c2_j * c2_c2 + (cd_i * c2_j + c2_i * cd_j) * cd_c2

    q_e = quad(b["cdelta_cdelta"], b["c2_c2"], b["cdelta_c2"])
    q_b = quad(b["cdelta_cdelta_bb"], b["c2_c2_bb"], b["cdelta_c2_bb"])
    f_e = _psd_factor(q_e - a[:, None, :] * a[None, :, :] * cls)
    f_b = _psd_factor(q_b)
    return a, f_e, f_b


def tatt_intrinsic_shear_alm(
    delta_alm: Complex[ArrayLike, "S nalm"],
    cls: Float[ArrayLike, "S S nl"],
    basis_cls: Mapping[str, Float[ArrayLike, "S S nl_b"]],
    c1: Float[ArrayLike, "S"],
    c1delta: Float[ArrayLike, "S"],
    c2: Float[ArrayLike, "S"],
    latents: Float[ArrayLike, "2 S n_real"],
    *,
    weights: Float[ArrayLike, "B S"] | None = None,
) -> Complex[Array, "_ 2 nalm"]:
    """TATT intrinsic shear of matter shells, or of source bins, as spin-2 `[E, B]` coefficients.

    The E-mode effective convergence of shell $s$ is
    $\\kappa^I_s = C_{1,s}\\,\\delta_s + a_s(\\ell)\\,\\delta_s + r_s$: the deterministic
    NLA term, the part of the quadratic TATT terms correlated with the shell
    density, $a_s = X_{ss}/C_{ss}$, and a Gaussian residual $r$ correlated across
    shells with spectra $Q_{ss'} - a_s a_{s'} C_{ss'}$. Here
    $X_{ss'} = C_{1\\delta,s'} B^{\\delta,1\\delta}_{ss'} + C_{2,s'} B^{\\delta,2}_{ss'}$
    and $Q_{ss'} = C_{1\\delta,s}C_{1\\delta,s'}B^{1\\delta,1\\delta}_{ss'}
    + C_{2,s}C_{2,s'}B^{2,2}_{ss'} + (C_{1\\delta,s}C_{2,s'} + C_{2,s}C_{1\\delta,s'})B^{1\\delta,2}_{ss'}$
    are the shell projections of the one-loop TATT spectra. The B mode is a
    Gaussian field with the analogous B-mode spectra. Both pass through the
    spherical Kaiser-Squires factor, so each shell's II and GI auto-spectra are
    those of CCL's TATT model. Where the model violates the Cauchy-Schwarz bound
    $Q_{ss} C_{ss} \\geq X_{ss}^2$ (it can when $C_{1\\delta}$ dominates), the residual
    spectra are clipped to be positive semi-definite and II comes out above
    the model there.

    With `c1delta = c2 = 0` the result equals `intrinsic_shear_alm(delta_alm, c1)`.
    Differentiable with respect to `delta_alm`, `cls`, `c1`, `c1delta`, `c2` and `latents`.

    Parameters
    ----------
    delta_alm
        Shell overdensity coefficients, shape `(S, nalm)`.
    cls
        Their angular spectra, `(S, S, lmax + 1)` (the spectra the shells were drawn from).
    basis_cls
        Output of `tatt_shell_spectra`, at least `lmax + 1` multipoles.
    c1, c1delta, c2
        Per-shell TATT coefficients from `tatt_amplitudes`, each `(S,)`.
    latents
        Standard-normal white-noise harmonic latents for the E and B residuals,
        shape `(2, S, (lmax + 1)**2)`, in the packing of `lognormal.white_noise_latents`.
    weights
        Optional `(B, S)` source weights from `shell_nz_weights`.

    Returns
    -------
    `(S, 2, nalm)`, or `(B, 2, nalm)` with `weights`.
    """
    delta_alm = jnp.asarray(delta_alm)
    latents_arr = jnp.asarray(latents)
    lmax = sht.alm_size_to_lmax(delta_alm.shape[-1])
    rdtype = delta_alm.real.dtype
    nl = lmax + 1
    a, f_e, f_b = _tatt_split(
        jnp.asarray(cls)[:, :, :nl],
        {name: jnp.asarray(v)[:, :, :nl] for name, v in basis_cls.items()},
        c1delta,
        c2,
    )

    resid_e = _correlated_alm(f_e, latents_arr[0], lmax, rdtype)
    resid_b = _correlated_alm(f_b, latents_arr[1], lmax, rdtype)

    ell, _ = sht.alm_ell_m(lmax)
    kappa_e = (c1.astype(rdtype)[:, None] + a.astype(rdtype)[:, ell]) * delta_alm + resid_e
    kappa_b = resid_b
    if weights is not None:
        w = jnp.asarray(weights).astype(rdtype)
        kappa_e = w @ kappa_e
        kappa_b = w @ kappa_b
    fl = lensing.kappa_to_shear_factor(lmax, dtype=rdtype)
    return jnp.stack(
        [sht.almxfl(kappa_e, fl, lmax=lmax), sht.almxfl(kappa_b, fl, lmax=lmax)], axis=-2
    )


def lagrangian_intrinsic_shear_alm(
    basis: dict,
    c_s: jax.Array | float,
    c_delta_s: jax.Array | float = 0.0,
    c_ss: jax.Array | float = 0.0,
    c_t: jax.Array | float = 0.0,
    c_nabla2s: jax.Array | float = 0.0,
    *,
    lmax: int,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Lagrangian intrinsic shear from painted tensor-operator shells, as spin-2 `[E, B]` coefficients.

    $\\gamma^I = c_s\\,\\Gamma_s + c_{\\delta s}\\,\\Gamma_{\\delta s} + c_{ss}\\,\\Gamma_{ss}
    + c_t\\,\\Gamma_t + c_{\\nabla^2 s}\\,\\Gamma_{\\nabla^2 s}$, where
    each $\\Gamma$ is the shell painted with particles carrying that tensor of the linear
    field at their Lagrangian position (times $D(a)$ or $D(a)^2$ at their crossing),
    projected on the sky in the HEALPix convention as
    $(O_{\\phi\\phi} - O_{\\theta\\theta}, -2 O_{\\theta\\phi})$
    (`nbody.pm_shells(..., operators=("s", "delta_s", "s_s", "t", "nabla2s"))`). These
    are the operators of Chen & Kokron (2023) through second order, $t_{ij}$ being the
    velocity shear, plus the one-loop counterterm $\\nabla^2 s_{ij}$ (Mpc$^2$
    coefficient). The painted fields are particle (density) weighted, as a
    galaxy-averaged shape field is.

    In this projection the linear term is NLA: with $c_s$ equal to
    `nla_amplitude` it reproduces `intrinsic_shear_alm` on scales where the matter is
    linear (in the Limber limit). The coefficients are Lagrangian: density weighting
    and advection supply the $\\delta s_{ij}$ term of TATT with
    $C_{1\\delta} = C_1$ ($b_{\\rm TA} = 1$) already, so on large scales
    $C_{1\\delta} \\approx c_s + c_{\\delta s}$ and $C_2 \\approx c_{ss}$ in the CCL
    convention of `tatt_amplitudes`. Linear in the coefficients and differentiable.

    Parameters
    ----------
    basis
        Dict with the `(S, 2, npix)` HEALPix shells of the nonzero terms; a nonzero
        (or traced) coefficient whose shell is missing raises.
    c_s, c_delta_s, c_ss, c_t, c_nabla2s
        Coefficients, scalars or per-shell `(S,)` arrays (e.g. `nla_amplitude` and
        `tatt_amplitudes` at the shells' effective redshifts); `c_nabla2s` in Mpc^2.
    lmax
        Band limit of the output.
    weights
        Optional `(B, S)` source weights from `shell_nz_weights`, for one field per
        source bin instead of one per shell.
    nthreads
        Threads of the spherical harmonic transform.

    Returns
    -------
    `(S, 2, nalm)`, or `(B, 2, nalm)` with `weights`.
    """
    gamma = 0.0
    for name, c in (("s", c_s), ("delta_s", c_delta_s), ("s_s", c_ss), ("t", c_t), ("nabla2s", c_nabla2s)):
        if name not in basis:
            if isinstance(c, jax.core.Tracer) or np.any(np.asarray(c)):
                raise ValueError(f"the {name!r} coefficient is nonzero but basis has no {name!r} shell; paint it with operators")
            continue
        c = jnp.asarray(c)
        gamma = gamma + (c[:, None, None] if c.ndim else c) * basis[name]
    if weights is not None:
        gamma = jnp.tensordot(jnp.asarray(weights, dtype=gamma.dtype), gamma, axes=(1, 0))
    return jnp.stack([sht.map2alm(g, lmax, spin=2, nthreads=nthreads) for g in gamma])


def intrinsic_shear_at(
    ra: Float[ArrayLike, "N"],
    dec: Float[ArrayLike, "N"],
    shear_alm: Complex[ArrayLike, "... 2 nalm"],
    *,
    index: ArrayLike | None = None,
    amplitude: Float[ArrayLike, "N"] | None = None,
    epsilon: float | None = None,
    nthreads: int = 1,
) -> tuple[Float[Array, "N"], Float[Array, "N"]]:
    """Evaluate intrinsic shear fields at galaxy positions, with no pixel window.

    Each galaxy reads the field of its shell or source bin, chosen by `index`.
    The result, in the HEALPix spin-2 convention, goes to
    `catalog.paint_sources(..., intrinsic_shear=...)`. Differentiable with
    respect to `shear_alm` and `amplitude`.

    Parameters
    ----------
    ra, dec
        Positions in degrees, shape `(N,)`.
    shear_alm
        Intrinsic shear `[E, B]` coefficients, shape `(2, nalm)` or `(F, 2, nalm)`.
    index
        Integer field index per galaxy in `0..F-1` (a shell, as in
        `clustering.GalaxyCatalog.shell`, or a source bin); required when `F > 1`.
    amplitude
        Optional per-galaxy multiplier, shape `(N,)`, such as a luminosity
        scaling $(L/L_0)^\\beta$.
    epsilon, nthreads
        Passed to `sht.synthesis_points`.

    Returns
    -------
    `(gamma1, gamma2)`, each of shape `(N,)`, HEALPix convention.
    """
    shear_alm = jnp.asarray(shear_alm)
    lmax = sht.alm_size_to_lmax(shear_alm.shape[-1])
    if shear_alm.ndim == 2:
        g = sht.synthesis_points(shear_alm, ra, dec, lmax, spin=2, epsilon=epsilon, nthreads=nthreads)
    else:
        index = np.asarray(index, dtype=np.int64)
        g = jnp.zeros((2, index.shape[0]), dtype=shear_alm.real.dtype)
        for f in np.unique(index):
            sel = np.flatnonzero(index == f)
            g_f = sht.synthesis_points(
                shear_alm[f], ra[sel], dec[sel], lmax, spin=2, epsilon=epsilon, nthreads=nthreads
            )
            g = g.at[:, sel].set(g_f, unique_indices=True)
    if amplitude is not None:
        g = g * jnp.asarray(amplitude, dtype=g.dtype)[None, :]
    return g[0], g[1]


def infusion_intrinsic_shear(
    delta: jax.Array,
    tidal_shear: jax.Array,
    c1: jax.Array,
    c1delta: jax.Array,
    c2: jax.Array,
    *,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Density-weighted NLA and tidal-torquing intrinsic shear as products of shell fields.

    The "infusion" models of Harnois-Deraps et al. (2026, arXiv:2509.25166) on
    projected shells: $\\delta$NLA, $C_1(1 + b_{\\rm TA}\\delta)\\,s_{ij}$, and TT,
    $C_2(s_{ik}s_{kj} - \\delta_{ij}s^2/3)$, with $s_{ij}$ the tidal tensor of the
    shell's density restricted to the sky. That tensor has trace $\\delta/3$, so
    the traceless part of $s_{ik}s_{kj}$ is $(\\delta/3)$ times the traceless part
    of $s_{ij}$ (their Eq. B6), and both terms are a density-weighted NLA:

    $$\\gamma^I = [C_1 + (C_{1\\delta} + C_2/3)\\,\\delta]\\,\\gamma[\\delta],$$

    with $\\gamma[\\delta]$ the shear of a convergence equal to $\\delta$, so
    $C_1\\gamma[\\delta]$ is NLA. On a shell the tidal-torquing term therefore adds
    no new spatial pattern, only a second amplitude with the $D(z)^{-2}$
    scaling of $C_2$. Evaluate $\\delta$ and $\\gamma[\\delta]$ from the same
    (smoothed) shell; elementwise, so it works on maps and on values at galaxy
    positions. With `c1delta = c2 = 0` it is NLA exactly. Differentiable with
    respect to every input.

    Parameters
    ----------
    delta
        Shell overdensities, `(S, ...)` (HEALPix maps, or values at points).
    tidal_shear
        `[gamma1, gamma2]` of each shell, `(S, 2, ...)`, from
        `lensing.kappa_to_shear` of `delta` (maps) or `intrinsic_shear_at`
        with unit amplitude (points).
    c1, c1delta, c2
        Per-shell coefficients from `tatt_amplitudes`, each `(S,)`.
    weights
        Optional `(B, S)` source weights from `shell_nz_weights`, summing the
        shells into source bins (for maps, uniform source weighting).

    Returns
    -------
    `(S, 2, ...)`, or `(B, 2, ...)` with `weights`, in the lensing convention.
    """
    delta = jnp.asarray(delta)
    tidal_shear = jnp.asarray(tidal_shear)
    extra = (1,) * (delta.ndim - 1)
    a = jnp.asarray(c1).reshape(-1, *extra) + (
        jnp.asarray(c1delta).reshape(-1, *extra) + jnp.asarray(c2).reshape(-1, *extra) / 3.0
    ) * delta
    out = a[:, None] * tidal_shear
    if weights is None:
        return out
    return jnp.tensordot(jnp.asarray(weights, dtype=out.dtype), out, axes=(1, 0))
