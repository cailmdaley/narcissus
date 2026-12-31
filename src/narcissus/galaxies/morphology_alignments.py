"""Morphology- and colour-dependent intrinsic alignments of red spheroids and blue discs.

LSx (Murray et al., arXiv:2611.26593) measures tangential alignment of large
star-forming blue discs (22.5 sigma) and radial alignment of red spheroids
(65 sigma), with two distinct physical scalings recorded in Pando:

- **Red spheroids** point along the tidal stretching axis with a linear amplitude
  $A_1^{\\rm red}(M_*, z)$ that is nearly flat at $A_1 \\approx 3$ up to
  $\\log_{10}(M_*/M_\\odot) \\approx 11.2$ and rises steeply to $+4.8$ at $11.34$,
  $+9$ at $11.58$, and $+16\\text{--}18$ at $11.81$, with redshift bins collapsing
  in stellar mass.
- **Blue discs** (and red discs) align through their 3D angular-momentum (spin)
  vector $\\hat{\\mathbf{j}}$. Their projected alignment $A_1^{\\rm blue}(R_e, M_*, z)$
  turns smoothly with physical half-light radius $R_e$ from radial for small
  discs ($R_e < R_0 \\approx 4.6\\,\\mathrm{kpc}$) to tangential for large discs
  ($R_e > R_0$), crossing zero near $4.6\\,\\mathrm{kpc}$ (also reproduced in
  TNG300-1 and FLAMINGO L1\\_m8).

Following Narcissus's oracle-and-emulator design, this module provides both:

- **3D physical oracles** (`draw_disc_spin_shapes`, `draw_spheroid_tidal_shapes`,
  `sample_morphology_shapes`): draw 3D disc spin vectors $\\hat{\\mathbf{j}}$ and
  prolate spheroid major axes $\\hat{\\mathbf{a}}$ conditioned on the 3D traceless
  tidal tensor $s_{ij}$ (and optional quadratic tidal torque $s_{ik}s_{kj}$), and
  project them onto the local sky basis $(\\hat{\\mathbf{e}}_E, \\hat{\\mathbf{e}}_N)$.
  Both are rejection-free, vectorized, and differentiable in JAX.
- **Fast deterministic evaluator** (`morphology_intrinsic_shear`): evaluates the
  exact linear-regime expectation $\\langle \\gamma^I \\rangle$ per galaxy directly
  from the projected tidal shear $(\\gamma^t_1, \\gamma^t_2)$ without Monte Carlo
  orientation noise, calibrated analytically to match the 3D oracles.

Conventions match `narcissus.fields.alignments` and `narcissus.galaxies.halo_alignments`:
HEALPix spin-2 $(e_1, e_2)$ with $e_1 > 0$ along east-west and $e_2 > 0$ along
north-east, $C_1 = -A_1 \\bar C_1 \\rho_{\\rm crit} \\Omega_m / D(z)$ with $D(0) = 1$,
and $A_1 > 0$ radial ($C^{GI}_\\ell < 0$), $A_1 < 0$ tangential ($C^{GI}_\\ell > 0$).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from ..cosmology import theory
from ..fields import alignments
from .halo_alignments import _east_north

__all__ = [
    "MorphologyAlignmentParams",
    "default_lsx_params",
    "red_spheroid_a1",
    "blue_disc_a1",
    "galaxy_alignment_amplitudes",
    "disc_projection_factor",
    "spheroid_projection_factor",
    "project_tidal_tensor",
    "draw_disc_spin_shapes",
    "draw_spheroid_tidal_shapes",
    "sample_morphology_shapes",
    "morphology_intrinsic_shear",
    "unions_bin_effective_amplitudes",
]


# 16-point Gauss-Legendre nodes/weights on [0, 1] for exact disc/spheroid projection integrals.
# Kept as NumPy arrays so dtype follows jax_enable_x64 at call time.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_MU_NODES = 0.5 * (_GL_X + 1.0)
_MU_WEIGHTS = 0.5 * _GL_W


class MorphologyAlignmentParams(NamedTuple):
    """Parameters of the morphology- and colour-dependent alignment model.

    Defaults are calibrated to LSx (arXiv:2611.26593) and the Pando size/mass
    findings (`red-spheroid-alignment-follows-mass-not-size`,
    `disc-alignment-changes-sign-near-five-kpc`,
    `unions-blue-sources-straddle-the-crossing`).

    Attributes
    ----------
    red_a1_floor
        Low-mass plateau of red-spheroid $A_1$ below `red_logm_knee`.
    red_a1_high
        Amplitude of the steep high-mass rise above `red_logm_knee`.
    red_logm_knee
        Stellar-mass knee $\\log_{10}(M_*/M_\\odot)$ where red-spheroid $A_1$ turns up.
    red_logm_width
        Softplus transition width in dex.
    red_mass_power
        Power-law exponent of the high-mass rise.
    red_eta
        Redshift evolution exponent $((1+z)/(1+z_p))^{\\eta}$ for red spheroids.
    red_b_ta
        Density-weighting bias $b_{\\rm TA}$ for red spheroids.
    red_a2
        Quadratic tidal-torquing amplitude $A_2$ for red spheroids (0 in LSx baseline).
    blue_size_slope
        Slope $dA_1 / d\\log_{10} R_e$ for discs (negative: large discs are tangential).
    blue_r0_kpc
        Physical half-light radius $R_0$ in kpc where disc alignment crosses zero
        at reference mass `blue_logm_pivot`.
    blue_r0_mass_slope
        Weak dependence $d\\log_{10} R_0 / d\\log_{10} M_*$ from LSx Phase E.
    blue_logm_pivot
        Pivot stellar mass $\\log_{10}(M_*/M_\\odot)$ for $R_0(M_*)$.
    blue_a1_clip
        Smooth ceiling on $|A_1^{\\rm blue}|$ at extreme sizes.
    blue_eta
        Redshift evolution exponent for discs.
    blue_b_ta
        Density-weighting bias $b_{\\rm TA}$ for blue discs.
    blue_a2
        Quadratic tidal-torquing amplitude $A_2$ for blue discs (0 in LSx baseline).
    blue_spheroid_scale
        Fraction of the red-spheroid amplitude carried by rare blue spheroids.
    z_pivot
        Pivot redshift $z_p$ for redshift evolution.
    disc_q0
        Intrinsic oblate thickness $q_0 = c/a$ of discs in the 3D spin oracle.
    spheroid_q0
        Intrinsic prolate axis ratio $q_0 = b/a$ of spheroids in the 3D tidal oracle.
    """

    red_a1_floor: float = 3.0
    red_a1_high: float = 0.88
    red_logm_knee: float = 11.18
    red_logm_width: float = 0.14
    red_mass_power: float = 1.85
    red_eta: float = 0.0
    red_b_ta: float = 1.0
    red_a2: float = 0.0
    blue_size_slope: float = -7.5
    blue_r0_kpc: float = 4.6
    blue_r0_mass_slope: float = 0.08
    blue_logm_pivot: float = 10.3
    blue_a1_clip: float = 6.0
    blue_eta: float = 0.0
    blue_b_ta: float = -0.4
    blue_a2: float = 0.0
    blue_spheroid_scale: float = 0.5
    z_pivot: float = 0.30
    disc_q0: float = 0.20
    spheroid_q0: float = 0.60


def default_lsx_params() -> MorphologyAlignmentParams:
    """Default parameters calibrated to published LSx measurements in Pando."""
    return MorphologyAlignmentParams()


# ---------------------------------------------------------------------------
# Amplitude laws (colour, morphology/size, stellar mass, redshift)
# ---------------------------------------------------------------------------


def red_spheroid_a1(
    log10_mstar: ArrayLike,
    z: ArrayLike = 0.30,
    params: MorphologyAlignmentParams = MorphologyAlignmentParams(),
) -> jax.Array:
    """Linear alignment amplitude $A_1(M_*, z)$ for red spheroids.

    Matches the LSx mass curve recorded in Pando (`red-spheroid-alignment-follows-mass-not-size`):
    flat at $\\approx 3.0$ below $\\log_{10} M_* \\approx 11.2$, rising to
    $\\approx 4.8$ at $11.34$, $\\approx 9.0$ at $11.58$, and $\\approx 16\\text{--}18$ at $11.81$.
    Differentiable with respect to `log10_mstar`, `z`, and `params`.
    """
    lgm = jnp.asarray(log10_mstar, dtype=jnp.float64)
    z_arr = jnp.asarray(z, dtype=jnp.float64)
    x = (lgm - params.red_logm_knee) / params.red_logm_width
    excess = jax.nn.softplus(x)
    base = params.red_a1_floor + params.red_a1_high * (excess ** params.red_mass_power)
    z_scale = ((1.0 + z_arr) / (1.0 + params.z_pivot)) ** params.red_eta
    return base * z_scale


def blue_disc_a1(
    r_e_kpc: ArrayLike,
    log10_mstar: ArrayLike = 10.3,
    z: ArrayLike = 0.30,
    params: MorphologyAlignmentParams = MorphologyAlignmentParams(),
) -> jax.Array:
    """Linear alignment amplitude $A_1(R_e, M_*, z)$ for star-forming discs.

    Crosses smoothly from radial ($A_1 > 0$) for small discs ($R_e < R_0$) to
    tangential ($A_1 < 0$) for large discs ($R_e > R_0 \\approx 4.6\\,\\mathrm{kpc}$),
    with a smooth `tanh` ceiling at extreme sizes. Differentiable with respect to
    `r_e_kpc`, `log10_mstar`, `z`, and `params`.
    """
    re = jnp.maximum(jnp.asarray(r_e_kpc, dtype=jnp.float64), 0.1)
    lgm = jnp.asarray(log10_mstar, dtype=jnp.float64)
    z_arr = jnp.asarray(z, dtype=jnp.float64)
    log_r0 = jnp.log10(params.blue_r0_kpc) + params.blue_r0_mass_slope * (lgm - params.blue_logm_pivot)
    raw = params.blue_size_slope * (jnp.log10(re) - log_r0)
    clipped = params.blue_a1_clip * jnp.tanh(raw / params.blue_a1_clip)
    z_scale = ((1.0 + z_arr) / (1.0 + params.z_pivot)) ** params.blue_eta
    return clipped * z_scale


def galaxy_alignment_amplitudes(
    red_fraction: ArrayLike,
    disc_fraction: ArrayLike,
    log10_mstar: ArrayLike,
    r_e_kpc: ArrayLike,
    z: ArrayLike,
    params: MorphologyAlignmentParams = MorphologyAlignmentParams(),
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-galaxy $(A_1, A_{1\\delta}, A_2)$ from colour, morphology, mass, size and redshift.

    `red_fraction` and `disc_fraction` may be binary (`0`/`1` per galaxy) or
    continuous probabilities in `[0, 1]`. Consistent with LSx
    (`red-spheroid-alignment-follows-mass-not-size`), both blue and red discs
    follow the disc size relation, while spheroids follow the stellar-mass curve
    (scaled by `blue_spheroid_scale` for blue spheroids).

    Returns
    -------
    `(a1, a1delta, a2)`, each broadcast to the common shape of the inputs.
    """
    f_red = jnp.asarray(red_fraction, dtype=jnp.float64)
    f_disc = jnp.asarray(disc_fraction, dtype=jnp.float64)
    a1_red_sph = red_spheroid_a1(log10_mstar, z, params)
    a1_disc = blue_disc_a1(r_e_kpc, log10_mstar, z, params)

    w_red_sph = f_red * (1.0 - f_disc)
    w_blue_sph = (1.0 - f_red) * (1.0 - f_disc)
    w_disc = f_disc

    a1 = w_red_sph * a1_red_sph + w_blue_sph * (params.blue_spheroid_scale * a1_red_sph) + w_disc * a1_disc
    a1delta = (
        w_red_sph * (params.red_b_ta * a1_red_sph)
        + w_blue_sph * (params.red_b_ta * params.blue_spheroid_scale * a1_red_sph)
        + w_disc * (params.blue_b_ta * a1_disc)
    )
    a2 = (1.0 - f_disc) * params.red_a2 + f_disc * params.blue_a2
    return a1, a1delta, a2


# ---------------------------------------------------------------------------
# Exact 3D projection factors and sky-plane tidal projection
# ---------------------------------------------------------------------------


def disc_projection_factor(q0: float | jax.Array = 0.20) -> jax.Array:
    """Exact integral $K_{\\rm disc}(q_0) = \\int_0^1 |e_{\\rm oblate}(\\mu)|(1 - \\mu^2)\\,d\\mu$.

    Relates the 3D spin-tidal coupling $\\lambda$ to the projected linear
    ellipticity expectation via $\\langle \\epsilon_{\\rm disc} \\rangle = -\\frac{3}{4}\\lambda K_{\\rm disc}(q_0)\\,(s_{EE} - s_{NN} + 2i s_{EN})$.
    For a razor-thin disc ($q_0 = 0$), $K_{\\rm disc}(0) = 1/3$ exactly.
    """
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    mu = jnp.asarray(_MU_NODES, dtype=jnp.float64)
    w = jnp.asarray(_MU_WEIGHTS, dtype=jnp.float64)
    q_proj = jnp.sqrt(mu**2 + q0**2 * (1.0 - mu**2))
    e_mod = (1.0 - q_proj) / (1.0 + q_proj)
    return jnp.sum(w * e_mod * (1.0 - mu**2))


def spheroid_projection_factor(q0: float | jax.Array = 0.60) -> jax.Array:
    """Exact integral $K_{\\rm sph}(q_0) = \\int_0^1 |e_{\\rm prolate}(\\mu)|(1 - \\mu^2)\\,d\\mu$.

    Relates the 3D major-axis tidal coupling $\\lambda$ to the projected linear
    ellipticity expectation via $\\langle \\epsilon_{\\rm sph} \\rangle = +\\frac{3}{4}\\lambda K_{\\rm sph}(q_0)\\,(s_{EE} - s_{NN} + 2i s_{EN})$.
    """
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    mu = jnp.asarray(_MU_NODES, dtype=jnp.float64)
    w = jnp.asarray(_MU_WEIGHTS, dtype=jnp.float64)
    q_proj = q0 / jnp.sqrt(q0**2 * mu**2 + (1.0 - mu**2))
    e_mod = (1.0 - q_proj) / (1.0 + q_proj)
    return jnp.sum(w * e_mod * (1.0 - mu**2))


def _unpack_symmetric_3x3(tensor6: jax.Array) -> jax.Array:
    """Convert `(..., 6)` packed `(xx, yy, zz, xy, xz, yz)` to `(..., 3, 3)`."""
    t = jnp.asarray(tensor6, dtype=jnp.float64)
    xx, yy, zz, xy, xz, yz = t[..., 0], t[..., 1], t[..., 2], t[..., 3], t[..., 4], t[..., 5]
    row0 = jnp.stack([xx, xy, xz], axis=-1)
    row1 = jnp.stack([xy, yy, yz], axis=-1)
    row2 = jnp.stack([xz, yz, zz], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def _traceless_square(s_mat: jax.Array) -> jax.Array:
    """Traceless quadratic tensor $s_{ik}s_{kj} - \\frac{1}{3}\\mathrm{Tr}(s^2)\\delta_{ij}$."""
    s2 = jnp.einsum("...ik,...kj->...ij", s_mat, s_mat)
    tr = (s2[..., 0, 0] + s2[..., 1, 1] + s2[..., 2, 2]) / 3.0
    eye = jnp.eye(3, dtype=s_mat.dtype)
    return s2 - tr[..., None, None] * eye


def project_tidal_tensor(
    ra: ArrayLike,
    dec: ArrayLike,
    tidal_tensor: ArrayLike,
) -> tuple[jax.Array, jax.Array]:
    """Project 3D symmetric tidal tensors onto the local sky basis in HEALPix spin-2 convention.

    Computes $(s_{EE} - s_{NN},\\; 2 s_{EN})$, matching the sign and normalisation of
    `narcissus.fields.nbody` (`(O_phiphi - O_thetatheta, -2 O_thetaphi)`) and
    `narcissus.fields.lensing.kappa_alm_to_shear_alm`.

    Parameters
    ----------
    ra, dec
        Sky positions in degrees, shape `(N,)`.
    tidal_tensor
        Either `(N, 6)` packed as `(xx, yy, zz, xy, xz, yz)` or `(N, 3, 3)`.

    Returns
    -------
    `(t1, t2)`, each `(N,)`.
    """
    t = jnp.asarray(tidal_tensor, dtype=jnp.float64)
    s_mat = _unpack_symmetric_3x3(t) if t.ndim == 2 and t.shape[-1] == 6 else t
    _, east, north = _east_north(jnp.asarray(ra, dtype=jnp.float64), jnp.asarray(dec, dtype=jnp.float64))
    # east, north have shape (3, N); transpose to (N, 3)
    e = east.T
    n = north.T
    s_ee = jnp.einsum("ni,nij,nj->n", e, s_mat, e)
    s_nn = jnp.einsum("ni,nij,nj->n", n, s_mat, n)
    s_en = jnp.einsum("ni,nij,nj->n", e, s_mat, n)
    return s_ee - s_nn, 2.0 * s_en


def _draw_isotropic_unit_vectors(key: jax.Array, n: int) -> jax.Array:
    """Draw `n` isotropic unit vectors on $S^2$, shape `(n, 3)`."""
    u = jax.random.normal(key, (n, 3), dtype=jnp.float64)
    norm = jnp.linalg.norm(u, axis=-1, keepdims=True)
    return u / jnp.maximum(norm, 1e-15)


# ---------------------------------------------------------------------------
# 3D physical oracles (exact spin projection & triaxial spheroid projection)
# ---------------------------------------------------------------------------


def draw_disc_spin_shapes(
    ra: ArrayLike,
    dec: ArrayLike,
    tidal_tensor: ArrayLike,
    c1: ArrayLike,
    key: jax.Array,
    *,
    c2: ArrayLike = 0.0,
    q0: float | jax.Array = 0.20,
    u_iso: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """3D spin-alignment oracle for oblate disc galaxies.

    Draws each disc's 3D spin axis $\\hat{\\mathbf{j}}$ by deforming an isotropic
    unit vector $\\mathbf{u} \\sim \\mathrm{Unif}(S^2)$ with the local 3D tidal
    tensor $\\mathbf{s}$ and optional quadratic torque $\\mathbf{s}^2 - \\frac{1}{3}\\mathrm{Tr}(\\mathbf{s}^2)\\mathbf{I}$:

    $$\\hat{\\mathbf{j}} = \\frac{(\\mathbf{I} + \\lambda_1 \\mathbf{s} + \\lambda_2 \\mathbf{q})\\mathbf{u}}{\\|(\\mathbf{I} + \\lambda_1 \\mathbf{s} + \\lambda_2 \\mathbf{q})\\mathbf{u}\\|},$$

    with $\\lambda_1 = -\\frac{4}{3 K_{\\rm disc}(q_0)} C_1$ and
    $\\lambda_2 = -\\frac{4}{3 K_{\\rm disc}(q_0)} C_2$.
    The oblate disc (minor axis $\\hat{\\mathbf{j}}$, thickness $q_0$) is then
    projected onto the local sky plane $(\\hat{\\mathbf{e}}_E, \\hat{\\mathbf{e}}_N)$,
    where its major axis is perpendicular to the projected spin.

    In the linear regime, $\\langle (e_1, e_2) \\mid \\mathbf{s} \\rangle = C_1 (s_{EE} - s_{NN},\\; 2 s_{EN}) + C_2 (q_{EE} - q_{NN},\\; 2 q_{EN})$
    exactly, while the nonlinear normalisation on $S^2$ naturally induces shape
    noise and realistic higher-order projection terms. Differentiable with respect
    to `tidal_tensor`, `c1`, `c2`, and `q0`.

    Returns
    -------
    `(e1, e2, spin_vec)` where `e1, e2` have shape `(N,)` in HEALPix convention
    and `spin_vec` has shape `(N, 3)`.
    """
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    dec_a = jnp.asarray(dec, dtype=jnp.float64)
    t = jnp.asarray(tidal_tensor, dtype=jnp.float64)
    s_mat = _unpack_symmetric_3x3(t) if t.ndim == 2 and t.shape[-1] == 6 else t
    n_gal = s_mat.shape[0]
    u = _draw_isotropic_unit_vectors(key, n_gal) if u_iso is None else jnp.asarray(u_iso, dtype=jnp.float64)

    k_disc = disc_projection_factor(q0)
    lam1 = -(4.0 / (3.0 * k_disc)) * jnp.asarray(c1, dtype=jnp.float64)
    lam2 = -(4.0 / (3.0 * k_disc)) * jnp.asarray(c2, dtype=jnp.float64)

    su = jnp.einsum("nij,nj->ni", s_mat, u)
    v = u + lam1[:, None] * su if lam1.ndim > 0 else u + lam1 * su
    q_mat = _traceless_square(s_mat)
    qu = jnp.einsum("nij,nj->ni", q_mat, u)
    v = v + (lam2[:, None] * qu if lam2.ndim > 0 else lam2 * qu)
    j_hat = v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-15)

    radial, east, north = _east_north(ra_a, dec_a)
    mu = jnp.abs(jnp.sum(j_hat * radial.T, axis=-1))
    j_e = jnp.sum(j_hat * east.T, axis=-1)
    j_n = jnp.sum(j_hat * north.T, axis=-1)
    perp2 = j_e**2 + j_n**2
    safe = jnp.where(perp2 > 1e-30, perp2, 1.0)

    q_proj = jnp.sqrt(mu**2 + jnp.asarray(q0, dtype=jnp.float64) ** 2 * (1.0 - mu**2))
    e_mod = (1.0 - q_proj) / (1.0 + q_proj)
    # Major axis is perpendicular to projected spin: minus sign on (j_E + i j_N)^2.
    e1 = -e_mod * jnp.where(perp2 > 1e-30, (j_e**2 - j_n**2) / safe, 0.0)
    e2 = -e_mod * jnp.where(perp2 > 1e-30, 2.0 * j_e * j_n / safe, 0.0)
    return e1, e2, j_hat


def draw_spheroid_tidal_shapes(
    ra: ArrayLike,
    dec: ArrayLike,
    tidal_tensor: ArrayLike,
    c1: ArrayLike,
    key: jax.Array,
    *,
    c2: ArrayLike = 0.0,
    q0: float | jax.Array = 0.60,
    u_iso: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """3D tidal-alignment oracle for prolate spheroid galaxies.

    Draws each spheroid's 3D major axis $\\hat{\\mathbf{a}}$ by deforming an
    isotropic unit vector $\\mathbf{u} \\sim \\mathrm{Unif}(S^2)$ with the local
    3D tidal tensor $\\mathbf{s}$:

    $$\\hat{\\mathbf{a}} = \\frac{(\\mathbf{I} + \\lambda_1 \\mathbf{s} + \\lambda_2 \\mathbf{q})\\mathbf{u}}{\\|(\\mathbf{I} + \\lambda_1 \\mathbf{s} + \\lambda_2 \\mathbf{q})\\mathbf{u}\\|},$$

    with $\\lambda_1 = +\\frac{4}{3 K_{\\rm sph}(q_0)} C_1$ (negative for radial
    $A_1 > 0$, aligning $\\hat{\\mathbf{a}}$ with the tidal stretching eigenvector)
    and $\\lambda_2 = +\\frac{4}{3 K_{\\rm sph}(q_0)} C_2$. Projects the prolate
    ellipsoid onto $(\\hat{\\mathbf{e}}_E, \\hat{\\mathbf{e}}_N)$.

    Returns
    -------
    `(e1, e2, major_axis)` where `e1, e2` have shape `(N,)` in HEALPix convention
    and `major_axis` has shape `(N, 3)`.
    """
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    dec_a = jnp.asarray(dec, dtype=jnp.float64)
    t = jnp.asarray(tidal_tensor, dtype=jnp.float64)
    s_mat = _unpack_symmetric_3x3(t) if t.ndim == 2 and t.shape[-1] == 6 else t
    n_gal = s_mat.shape[0]
    u = _draw_isotropic_unit_vectors(key, n_gal) if u_iso is None else jnp.asarray(u_iso, dtype=jnp.float64)

    k_sph = spheroid_projection_factor(q0)
    lam1 = (4.0 / (3.0 * k_sph)) * jnp.asarray(c1, dtype=jnp.float64)
    lam2 = (4.0 / (3.0 * k_sph)) * jnp.asarray(c2, dtype=jnp.float64)

    su = jnp.einsum("nij,nj->ni", s_mat, u)
    v = u + lam1[:, None] * su if lam1.ndim > 0 else u + lam1 * su
    q_mat = _traceless_square(s_mat)
    qu = jnp.einsum("nij,nj->ni", q_mat, u)
    v = v + (lam2[:, None] * qu if lam2.ndim > 0 else lam2 * qu)
    a_hat = v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-15)

    radial, east, north = _east_north(ra_a, dec_a)
    mu = jnp.abs(jnp.sum(a_hat * radial.T, axis=-1))
    a_e = jnp.sum(a_hat * east.T, axis=-1)
    a_n = jnp.sum(a_hat * north.T, axis=-1)
    perp2 = a_e**2 + a_n**2
    safe = jnp.where(perp2 > 1e-30, perp2, 1.0)

    q0_a = jnp.asarray(q0, dtype=jnp.float64)
    q_proj = q0_a / jnp.sqrt(q0_a**2 * mu**2 + (1.0 - mu**2))
    e_mod = (1.0 - q_proj) / (1.0 + q_proj)
    # Major axis is along projected a_hat: plus sign on (a_E + i a_N)^2.
    e1 = e_mod * jnp.where(perp2 > 1e-30, (a_e**2 - a_n**2) / safe, 0.0)
    e2 = e_mod * jnp.where(perp2 > 1e-30, 2.0 * a_e * a_n / safe, 0.0)
    return e1, e2, a_hat


def sample_morphology_shapes(
    cosmo: theory.Cosmology,
    ra: ArrayLike,
    dec: ArrayLike,
    z: ArrayLike,
    tidal_tensor: ArrayLike,
    is_red: ArrayLike,
    is_disc: ArrayLike,
    log10_mstar: ArrayLike,
    r_e_kpc: ArrayLike,
    key: jax.Array,
    *,
    delta: ArrayLike | None = None,
    params: MorphologyAlignmentParams = MorphologyAlignmentParams(),
) -> tuple[jax.Array, jax.Array]:
    """Sample 3D-projected intrinsic ellipticities for a mixed population of spheroids and discs.

    Uses `draw_spheroid_tidal_shapes` for spheroids (`~is_disc`) and
    `draw_disc_spin_shapes` for discs (`is_disc`), with per-galaxy amplitudes from
    `galaxy_alignment_amplitudes` and density weighting $(1 + b_{\\rm TA}\\delta)$
    when `delta` is supplied.
    """
    is_disc_b = jnp.asarray(is_disc, dtype=bool)
    a1, a1d, a2 = galaxy_alignment_amplitudes(
        jnp.asarray(is_red, dtype=jnp.float64),
        jnp.asarray(is_disc_b, dtype=jnp.float64),
        log10_mstar,
        r_e_kpc,
        z,
        params,
    )
    c1, c1d, c2 = alignments.tatt_amplitudes(
        cosmo, jnp.asarray(z, dtype=jnp.float64), a1=a1, a1delta=a1d, a2=a2
    )
    if delta is not None:
        c1 = c1 + c1d * jnp.asarray(delta, dtype=jnp.float64)

    k_disc, k_sph = jax.random.split(key)
    e1_d, e2_d, _ = draw_disc_spin_shapes(ra, dec, tidal_tensor, c1, k_disc, c2=c2, q0=params.disc_q0)
    e1_s, e2_s, _ = draw_spheroid_tidal_shapes(ra, dec, tidal_tensor, c1, k_sph, c2=c2, q0=params.spheroid_q0)
    return jnp.where(is_disc_b, e1_d, e1_s), jnp.where(is_disc_b, e2_d, e2_s)


# ---------------------------------------------------------------------------
# Fast differentiable field-level / per-galaxy intrinsic shear evaluator
# ---------------------------------------------------------------------------


@jax.jit
def morphology_intrinsic_shear(
    cosmo: theory.Cosmology,
    z: ArrayLike,
    red_fraction: ArrayLike,
    disc_fraction: ArrayLike,
    log10_mstar: ArrayLike,
    r_e_kpc: ArrayLike,
    tidal_g1: ArrayLike,
    tidal_g2: ArrayLike,
    *,
    delta: ArrayLike | None = None,
    tidal_q1: ArrayLike | None = None,
    tidal_q2: ArrayLike | None = None,
    params: MorphologyAlignmentParams = MorphologyAlignmentParams(),
) -> tuple[jax.Array, jax.Array]:
    """Fast deterministic intrinsic shear per galaxy, checked against the 3D oracles.

    Evaluates the exact linear-regime expectation of `sample_morphology_shapes`:

    $$\\gamma^I = (C_1 + C_{1\\delta}\\,\\delta)\\,(\\gamma^t_1, \\gamma^t_2)
      + C_2\\,(q^t_1, q^t_2),$$

    where $(C_1, C_{1\\delta}, C_2)$ come from `galaxy_alignment_amplitudes` and
    `alignments.tatt_amplitudes`, $(\\gamma^t_1, \\gamma^t_2)$ is the projected
    tidal shear $(s_{EE} - s_{NN},\\; 2 s_{EN})$ (from `project_tidal_tensor` or
    `alignments.intrinsic_shear_at` with unit amplitude), and $(q^t_1, q^t_2)$ is
    the optional projected traceless tidal square.

    Fully differentiable with respect to every continuous argument and `params`.
    The output goes directly to `catalog.paint_sources(..., intrinsic_shear=...)`.
    """
    a1, a1d, a2 = galaxy_alignment_amplitudes(
        red_fraction, disc_fraction, log10_mstar, r_e_kpc, z, params
    )
    c1, c1d, c2 = alignments.tatt_amplitudes(
        cosmo, jnp.asarray(z, dtype=jnp.float64), a1=a1, a1delta=a1d, a2=a2
    )
    eff_c1 = c1 if delta is None else c1 + c1d * jnp.asarray(delta, dtype=jnp.float64)
    g1 = eff_c1 * jnp.asarray(tidal_g1, dtype=jnp.float64)
    g2 = eff_c1 * jnp.asarray(tidal_g2, dtype=jnp.float64)
    if tidal_q1 is not None and tidal_q2 is not None:
        g1 = g1 + c2 * jnp.asarray(tidal_q1, dtype=jnp.float64)
        g2 = g2 + c2 * jnp.asarray(tidal_q2, dtype=jnp.float64)
    return g1, g2


# ---------------------------------------------------------------------------
# Summary helper: effective per-bin amplitudes for a survey mix (e.g. UNIONS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinEffectiveIA:
    """Effective TATT amplitudes of a tomographic bin's red/blue mix."""

    a1_eff: np.ndarray
    a1_red: np.ndarray
    a1_blue: np.ndarray
    b_ta_eff: np.ndarray
    a2_eff: np.ndarray


def unions_bin_effective_amplitudes(
    f_red: ArrayLike,
    z_eff: ArrayLike,
    blue_r_e_kpc: ArrayLike,
    red_log10_mstar: ArrayLike,
    blue_log10_mstar: ArrayLike,
    *,
    red_disc_fraction: float = 0.0,
    params: MorphologyAlignmentParams = MorphologyAlignmentParams(),
) -> BinEffectiveIA:
    """Compute effective $(A_1, b_{\\rm TA}, A_2)$ per tomographic bin from red/blue populations.

    Weights red and blue populations linearly by `f_red` and `1 - f_red`, matching
    the leading-order shear-weighted average of a multi-population bin.
    """
    fr = np.asarray(f_red, dtype=np.float64)
    z = np.asarray(z_eff, dtype=np.float64)
    re_b = np.asarray(blue_r_e_kpc, dtype=np.float64)
    lgm_r = np.asarray(red_log10_mstar, dtype=np.float64)
    lgm_b = np.asarray(blue_log10_mstar, dtype=np.float64)

    a1_r, a1d_r, a2_r = galaxy_alignment_amplitudes(
        np.ones_like(fr), np.full_like(fr, red_disc_fraction), lgm_r, re_b, z, params
    )
    a1_b, a1d_b, a2_b = galaxy_alignment_amplitudes(
        np.zeros_like(fr), np.ones_like(fr), lgm_b, re_b, z, params
    )
    a1_r, a1d_r, a2_r = np.asarray(a1_r), np.asarray(a1d_r), np.asarray(a2_r)
    a1_b, a1d_b, a2_b = np.asarray(a1_b), np.asarray(a1d_b), np.asarray(a2_b)

    a1_eff = fr * a1_r + (1.0 - fr) * a1_b
    a1d_eff = fr * a1d_r + (1.0 - fr) * a1d_b
    b_ta_eff = np.where(np.abs(a1_eff) > 1e-6, a1d_eff / a1_eff, 0.0)
    a2_eff = fr * a2_r + (1.0 - fr) * a2_b
    return BinEffectiveIA(
        a1_eff=a1_eff, a1_red=a1_r, a1_blue=a1_b, b_ta_eff=b_ta_eff, a2_eff=a2_eff
    )
