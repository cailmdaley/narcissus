"""Halo-based intrinsic alignments of central and satellite galaxies (Gatti 2026).

Gatti (2026, arXiv:2609.37254) builds the intrinsic-alignment (IA) field of a
lightcone from its haloes. Each galaxy carries a unit template: a central
takes the projected ellipticity $\\epsilon_h$ of its host halo, a satellite a
radial spin-2 orientation towards its host's centre. Its intrinsic shear is

$$\\gamma^I_i = A_{c}\\left(\\frac{1+z_i}{1+z_p}\\right)^{\\eta_c}[1 + b_{c}\\delta_i]\\,u_{c,i}
 + A_{s}\\left(\\frac{1+z_i}{1+z_p}\\right)^{\\eta_s}[1 + b_{s}\\delta_i]\\,u_{s,i},
 \\quad z_p = 0.67,$$

with $\\delta_i$ the matter overdensity of the galaxy's shell at its position.
The four-parameter "portable" model fixes $\\eta = b = 0$ and draws the
galaxies from the haloes with an abundance-matched occupation
(`occupation`, `draw_halo_sources`) controlled by $f_c$ and $f_{\\rm sat}$.

This module ports the model from `LSS_forward_model/halo_ia.py` (MIT) to JAX:

- `project_inertia_tensor`: the projected ellipticity of a 3D halo shape tensor.
- `occupation`: central probabilities and mean satellite counts that match a
  target number of sources, with the threshold solved by bisection.
- `projected_nfw_radius`: the exact inverse of the truncated projected-NFW
  radial distribution.
- `place_satellites`, `draw_halo_sources`: centrals at their hosts and
  satellites on elliptical projected-NFW orbits with radial templates.
- `satellite_radial_unit`: the radial template of a satellite from its own
  and its host's position (for `clustering.sample_halo_galaxies` catalogues).
- `tidal_central_unit`: a substitute central template for haloes without
  shapes, oriented by the local tidal field; this substitute is not part of
  Gatti's model and has not been tested against simulated halo shapes.
- `halo_intrinsic_shear`: the intrinsic shear above, per galaxy.

Ellipticities and shears are in the HEALPix convention, like every shear of
`fields.lensing`; `catalog.paint_sources` takes them so and converts them to the
convention of the catalogue it writes. In an IAU catalogue $e_2$ has the other
sign. $e_1 > 0$ is along the east-west direction and
$e_2 > 0$ along north-east, the same as Gatti's east/north convention (his
Eq. 5). Positive amplitudes give radial alignment, the sign of NLA with
$A_{\\rm IA} > 0$.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

__all__ = [
    "HaloSources",
    "project_inertia_tensor",
    "occupation",
    "projected_nfw_radius",
    "place_satellites",
    "draw_halo_sources",
    "satellite_radial_unit",
    "tidal_central_unit",
    "halo_intrinsic_shear",
]


# ---------------------------------------------------------------------------
# Halo shapes
# ---------------------------------------------------------------------------


def _east_north(ra: jax.Array, dec: jax.Array):
    """Radial, east and north unit vectors at `(ra, dec)` in degrees, each `(3, N)`."""
    a, d = jnp.radians(ra), jnp.radians(dec)
    sa, ca, sd, cd = jnp.sin(a), jnp.cos(a), jnp.sin(d), jnp.cos(d)
    radial = jnp.stack([cd * ca, cd * sa, sd])
    east = jnp.stack([-sa, ca, jnp.zeros_like(a)])
    north = jnp.stack([-sd * ca, -sd * sa, cd])
    return radial, east, north


@jax.jit
def project_inertia_tensor(ra: jax.Array, dec: jax.Array, inertia: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Projected ellipticity of 3D halo shape tensors on the sky.

    The tensor $S$ is projected on the local east/north basis,
    $Q_{ab} = \\hat e_a^T S \\hat e_b$, and turned into
    $\\epsilon = (Q_{EE} - Q_{NN} + 2iQ_{EN}) / (Q_{EE} + Q_{NN} + 2\\sqrt{\\det Q})$,
    so $|\\epsilon| = (a - b)/(a + b)$ for projected axes $a \\geq b$.
    Differentiable with respect to `inertia`.

    Parameters
    ----------
    ra, dec
        Halo positions in degrees, shape `(N,)`.
    inertia
        Shape tensors packed as `(xx, yy, zz, xy, xz, yz)` in equatorial
        Cartesian axes, shape `(N, 6)`; any normalisation.

    Returns
    -------
    `(e1, e2)`, each `(N,)`, in the HEALPix convention.
    """
    inertia = jnp.asarray(inertia)
    _, east, north = _east_north(jnp.asarray(ra), jnp.asarray(dec))
    ixx, iyy, izz, ixy, ixz, iyz = inertia.T

    def quad(u, v):
        return (
            u[0] * v[0] * ixx + u[1] * v[1] * iyy + u[2] * v[2] * izz
            + (u[0] * v[1] + u[1] * v[0]) * ixy
            + (u[0] * v[2] + u[2] * v[0]) * ixz
            + (u[1] * v[2] + u[2] * v[1]) * iyz
        )

    q11, q22, q12 = quad(east, east), quad(north, north), quad(east, north)
    denom = q11 + q22 + 2.0 * jnp.sqrt(q11 * q22 - q12 * q12)
    return (q11 - q22) / denom, 2.0 * q12 / denom


# ---------------------------------------------------------------------------
# Occupation
# ---------------------------------------------------------------------------


def _central_probability(log10_mass, threshold, f_c, sigma):
    return 0.5 * f_c * (1.0 + jax.scipy.special.erf((log10_mass - threshold) / sigma))


@jax.jit
def occupation(
    log10_mass: jax.Array,
    target_count: float | jax.Array,
    f_sat: float | jax.Array,
    *,
    f_c: float | jax.Array = 1.0,
    sigma: float | jax.Array = 0.2,
    alpha: float | jax.Array = 1.0,
    virtual_log10_mass: jax.Array | None = None,
    virtual_count: jax.Array | None = None,
    cap: ArrayLike = 0.98,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Central probabilities and mean satellite counts that host a target number of sources.

    Centrals follow $\\langle N_c\\rangle = (f_c/2)[1 + {\\rm erf}((\\log_{10}M - \\log_{10}M_{\\rm min})/\\sigma)]$
    and satellites $\\langle N_s\\rangle = A_s \\langle N_c\\rangle (M/M_{\\rm min})^{\\alpha}$
    (Gatti 2026, Eqs. 15-16). $M_{\\rm min}$ is set so that the haloes host
    $(1 - f_{\\rm sat})\\,N$ centrals in expectation, and $A_s$ so that they
    host $f_{\\rm sat}\\,N$ satellites, with $N$ the target count of the
    redshift interval. Virtual haloes (counts per mass bin below the
    catalogue's mass cut) enter both sums but host no returned galaxy. When
    the requested centrals exceed `cap` times the capacity
    $f_c(N_{\\rm halo} + N_{\\rm virtual})$, the target is lowered to that
    bound and the rest of the sources are unhosted.

    $M_{\\rm min}$ is found by 50 bisection steps and one Newton step, so the
    outputs are differentiable with respect to `target_count`, `f_sat`, `f_c`,
    `sigma`, `alpha` and the masses (implicit-function gradients).

    Parameters
    ----------
    log10_mass
        Halo masses, `log10` of solar masses, shape `(N,)`.
    target_count
        Expected number of sources the interval should host.
    f_sat, f_c, sigma, alpha
        Satellite fraction, central completeness at high mass, width of the
        central step in dex and slope of the satellite power law.
    virtual_log10_mass, virtual_count
        Optional mass-bin centres and expected halo counts per bin below the
        catalogue's mass cut, shape `(V,)`.
    cap
        Largest fraction of the central capacity the centrals may use.

    Returns
    -------
    `(p_cen, n_sat, log10_m_min, hosted_fraction)`: per-halo central
    probability and mean satellite count `(N,)`, the threshold, and the
    expected fraction of `target_count` hosted by the catalogue haloes.
    """
    lgm = jnp.asarray(log10_mass, dtype=jnp.float64)
    if virtual_log10_mass is None:
        v_lgm = jnp.zeros(0)
        v_n = jnp.zeros(0)
    else:
        v_lgm = jnp.asarray(virtual_log10_mass, dtype=jnp.float64)
        v_n = jnp.asarray(virtual_count, dtype=jnp.float64)
    f_sat = jnp.asarray(f_sat, dtype=jnp.float64)
    f_c = jnp.asarray(f_c, dtype=jnp.float64)
    sigma = jnp.asarray(sigma, dtype=jnp.float64)
    requested = jnp.asarray(target_count, dtype=jnp.float64)
    capacity = f_c * (lgm.shape[0] + jnp.sum(v_n))
    target = jnp.minimum(requested, cap * capacity / (1.0 - f_sat))
    n_cen = (1.0 - f_sat) * target

    def excess(threshold):
        return (
            jnp.sum(_central_probability(lgm, threshold, f_c, sigma))
            + jnp.sum(v_n * _central_probability(v_lgm, threshold, f_c, sigma))
            - n_cen
        )

    lo = jnp.minimum(jnp.min(lgm), jnp.min(v_lgm, initial=jnp.inf)) - 40.0 * sigma
    hi = jnp.max(lgm) + 40.0 * sigma

    def step(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        above = excess(mid) > 0.0  # too many centrals: raise the threshold
        return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 50, step, jax.lax.stop_gradient((lo, hi)))
    t0 = jax.lax.stop_gradient(0.5 * (lo + hi))
    threshold = t0 - excess(t0) / jax.grad(excess)(t0)

    p_cen = _central_probability(lgm, threshold, f_c, sigma)
    shape = p_cen * 10.0 ** (alpha * (lgm - threshold))
    v_shape = v_n * _central_probability(v_lgm, threshold, f_c, sigma) * 10.0 ** (alpha * (v_lgm - threshold))
    n_sat = f_sat * target * shape / (jnp.sum(shape) + jnp.sum(v_shape))
    hosted = (jnp.sum(p_cen) + jnp.sum(n_sat)) / requested
    return p_cen, n_sat, threshold, hosted


# ---------------------------------------------------------------------------
# Satellite positions
# ---------------------------------------------------------------------------


def _nfw_h(x: jax.Array) -> jax.Array:
    """`arccosh(1/x)/sqrt(1-x^2)` (x < 1), `arccos(1/x)/sqrt(x^2-1)` (x > 1), with its series at 1."""
    t = x - 1.0
    near = jnp.abs(t) < 1e-3
    xs = jnp.where(near, 0.5, x)
    lo = jnp.arccosh(1.0 / jnp.minimum(xs, 0.999)) / jnp.sqrt(1.0 - jnp.minimum(xs, 0.999) ** 2)
    hi = jnp.arccos(1.0 / jnp.maximum(xs, 1.001)) / jnp.sqrt(jnp.maximum(xs, 1.001) ** 2 - 1.0)
    series = 1.0 - 2.0 * t / 3.0 + 7.0 * t * t / 15.0 - 12.0 * t**3 / 35.0
    return jnp.where(near, series, jnp.where(x < 1.0, lo, hi))


def _nfw_enclosed(x: jax.Array) -> jax.Array:
    """Projected NFW mass inside radius `x = R/r_s`, `ln(x/2) + h(x)`, without cancellation at small `x`."""
    xs = jnp.minimum(x, 0.5)
    s = jnp.sqrt(1.0 - xs * xs)
    small = (jnp.log1p(0.5 * (s - 1.0)) + xs * xs / (1.0 + s) * jnp.log(2.0 / xs)) / s
    return jnp.where(x < 0.5, small, jnp.log(jnp.maximum(x, 0.5) / 2.0) + _nfw_h(jnp.maximum(x, 0.5)))


def _nfw_surface(x: jax.Array) -> jax.Array:
    """Dimensionless projected NFW surface density `(1 - h(x)) / (x^2 - 1)`, `1/3` at `x = 1`."""
    t = x - 1.0
    near = jnp.abs(t) < 1e-3
    xs = jnp.where(near, 0.5, x)
    series = 1.0 / 3.0 - 0.4 * t + 13.0 / 35.0 * t * t  # Taylor expansion of (1 - h)/(x^2 - 1) at x = 1
    return jnp.where(near, series, (1.0 - _nfw_h(xs)) / (xs * xs - 1.0))


_LOG_C = np.linspace(math.log(0.1), math.log(300.0), 129)
_LOG_U = np.linspace(math.log(1e-12), 0.0, 2049)


@functools.cache
def _nfw_inverse_table() -> np.ndarray:
    """`ln R` at `(ln c, ln u)` on the grids `_LOG_C`, `_LOG_U`, by interpolating the exact CDF."""
    log_r = np.linspace(math.log(1e-13), 0.0, 20001)
    c = np.exp(_LOG_C)[:, None]
    with jax.ensure_compile_time_eval():
        cdf = np.asarray(_nfw_enclosed(jnp.asarray(c * np.exp(log_r)[None])) / _nfw_enclosed(jnp.asarray(c)))
    return np.stack([np.interp(_LOG_U, np.log(np.maximum(row, 1e-300)), log_r) for row in cdf])


@jax.jit
def projected_nfw_radius(concentration: jax.Array, u: jax.Array) -> jax.Array:
    """Projected radius $R/R_{200}$ with cumulative probability `u` under a truncated projected NFW.

    The radius follows $p(R) \\propto R\\,\\Sigma_{\\rm NFW}(cR)$ on $0 \\leq R \\leq 1$
    (Gatti 2026, Eq. 23), whose cumulative distribution is
    $g(cR)/g(c)$ with $g(x) = \\ln(x/2) + h(x)$ the projected mass in a
    cylinder. The inverse starts from a table in $(\\ln c, \\ln u)$ and takes
    three Newton steps in $\\ln R$ and a last one in $R$: the CDF of the
    result matches `u` to $3\\times10^{-13}$ (relative error below $10^{-8}$
    down to $u = 10^{-12}$), and it is differentiable with respect to
    `concentration` and `u`.

    Parameters
    ----------
    concentration
        NFW concentration $c = R_{200}/r_s$, any shape; the table spans 0.1 to 300.
    u
        Uniform deviates in `[0, 1]`, broadcasting against `concentration`.
    """
    c = jnp.asarray(concentration, dtype=jnp.float64)
    u = jnp.asarray(u, dtype=jnp.float64)
    c, u = jnp.broadcast_arrays(c, u)
    total = _nfw_enclosed(c)
    cs, us = jax.lax.stop_gradient((c, u))
    i = (jnp.log(cs) - _LOG_C[0]) / (_LOG_C[1] - _LOG_C[0])
    j = (jnp.log(jnp.maximum(us, 1e-12)) - _LOG_U[0]) / (_LOG_U[1] - _LOG_U[0])
    log_r = jax.scipy.ndimage.map_coordinates(jnp.asarray(_nfw_inverse_table()), [i, j], order=1, mode="nearest")
    tot = jax.lax.stop_gradient(total)
    for _ in range(3):
        r = jnp.exp(log_r)
        slope = cs * cs * r * r * _nfw_surface(cs * r) / tot  # d CDF / d ln R
        log_r = jnp.minimum(log_r - (_nfw_enclosed(cs * r) / tot - us) / slope, 0.0)
    r0 = jnp.exp(log_r)
    pdf = c * c * r0 * _nfw_surface(c * r0) / total
    return jnp.clip(r0 - (_nfw_enclosed(c * r0) / total - u) / pdf, 0.0, 1.0)


# @sc [decision:astrophysics_and_cmb.ia_field_model]
@jax.jit
def place_satellites(
    host_ra: jax.Array,
    host_dec: jax.Array,
    host_chi: jax.Array,
    r200: jax.Array,
    concentration: jax.Array,
    host_e1: jax.Array,
    host_e2: jax.Array,
    u_radius: jax.Array,
    u_azimuth: jax.Array,
    *,
    minimum_axis_ratio: float = 0.15,
    position_ellipticity_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Satellite positions on elliptical projected-NFW orbits and their radial templates.

    In the frame of the host's projected major axis, the offset is
    $(X, Y) = R_{200}\\,u\\,(\\cos\\phi,\\ q\\sin\\phi)$ with $u$ from
    `projected_nfw_radius` and $\\phi = 2\\pi u_\\phi$, $q$ the host's projected
    axis ratio (Gatti 2026, Eqs. 21-25). The offset is rotated to the east/north
    basis, and the satellite is moved along the great circle in that direction
    by the angle $|d|/\\chi$. The radial template
    $u_s = (d_E + i d_N)^2/|d|^2$ is parallel-transported to the satellite.
    Deterministic given the deviates; differentiable with respect to all
    continuous inputs.

    Parameters
    ----------
    host_ra, host_dec
        Host positions in degrees, shape `(N,)`, one entry per satellite.
    host_chi, r200
        Comoving distance and comoving $R_{200}$ of the host in Mpc.
    concentration
        Host NFW concentration.
    host_e1, host_e2
        Projected host ellipticity (`project_inertia_tensor`); its modulus is
        clipped at $(1 - q_{\\rm min})/(1 + q_{\\rm min})$.
    u_radius, u_azimuth
        Uniform deviates for the radius and the azimuth.
    minimum_axis_ratio
        Smallest projected axis ratio $q_{\\rm min}$.
    position_ellipticity_scale
        Scales the flattening of the satellite distribution, $q_{\\rm pos} = 1 - s(1 - q)$.

    Returns
    -------
    `(ra, dec, unit_e1, unit_e2)`, each `(N,)`.
    """
    eps = jnp.asarray(host_e1) + 1j * jnp.asarray(host_e2)
    emax = (1.0 - minimum_axis_ratio) / (1.0 + minimum_axis_ratio)
    mod = jnp.minimum(jnp.abs(eps), emax)
    q = (1.0 - mod) / (1.0 + mod)
    angle = 0.5 * jnp.angle(eps)
    q_pos = 1.0 - position_ellipticity_scale * (1.0 - q)

    radius = projected_nfw_radius(concentration, u_radius)
    phi = 2.0 * math.pi * jnp.asarray(u_azimuth)
    major = r200 * radius * jnp.cos(phi)
    minor = r200 * radius * q_pos * jnp.sin(phi)
    ca, sa = jnp.cos(angle), jnp.sin(angle)
    d_e = major * ca - minor * sa
    d_n = major * sa + minor * ca
    dist = jnp.hypot(d_e, d_n)
    safe = jnp.where(dist > 0.0, dist, 1.0)

    radial, east, north = _east_north(jnp.asarray(host_ra), jnp.asarray(host_dec))
    tangent = jnp.where(dist > 0.0, (d_e * east + d_n * north) / safe, east)
    sep = dist / host_chi
    pos = jnp.cos(sep) * radial + jnp.sin(sep) * tangent
    ra = jnp.degrees(jnp.arctan2(pos[1], pos[0])) % 360.0
    dec = jnp.degrees(jnp.arcsin(jnp.clip(pos[2], -1.0, 1.0)))
    unit_e1, unit_e2 = satellite_radial_unit(ra, dec, host_ra, host_dec)
    return ra, dec, unit_e1, unit_e2


@dataclass(frozen=True)
class HaloSources:
    """Galaxies drawn from haloes by `draw_halo_sources`.

    Attributes
    ----------
    ra, dec, z
        Positions in degrees and the host's redshift, shape `(G,)`.
    central
        `True` for centrals.
    host
        Index of the host halo in the input arrays.
    unit_e1, unit_e2
        IA template: the clipped projected host ellipticity for centrals, the
        radial unit spin-2 orientation for satellites.
    """

    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    central: np.ndarray
    host: np.ndarray
    unit_e1: np.ndarray
    unit_e2: np.ndarray


def draw_halo_sources(
    key: jax.Array,
    ra: jax.Array,
    dec: jax.Array,
    z: jax.Array,
    chi: jax.Array,
    host_e1: jax.Array,
    host_e2: jax.Array,
    p_cen: jax.Array,
    n_sat: jax.Array,
    r200: jax.Array,
    concentration: jax.Array,
    *,
    minimum_axis_ratio: float = 0.15,
    position_ellipticity_scale: float = 1.0,
) -> HaloSources:
    """Draw centrals and satellites from halo occupations (Gatti 2026, Eq. 19).

    Each halo hosts a central with probability `p_cen` and, independently, a
    Poisson number of satellites of mean `n_sat`, placed by `place_satellites`.
    Centrals sit at the halo centre with the halo's projected ellipticity
    (modulus clipped as in `place_satellites`) as template.
    Not differentiable (discrete draws); the templates enter
    `halo_intrinsic_shear` linearly, so the shear stays differentiable in the
    IA parameters at a fixed draw.

    Parameters
    ----------
    key
        JAX PRNG key.
    ra, dec, z, chi
        Halo positions (degrees), redshifts and comoving distances (Mpc), `(N,)`.
    host_e1, host_e2
        Projected halo ellipticities (`project_inertia_tensor`, or `tidal_central_unit`).
    p_cen, n_sat
        Central probability and mean satellite count per halo (`occupation`).
    r200, concentration
        Comoving $R_{200}$ in Mpc and NFW concentration per halo.
    minimum_axis_ratio, position_ellipticity_scale
        As in `place_satellites`.

    Returns
    -------
    HaloSources
    """
    k_cen, k_sat, k_rad, k_az = jax.random.split(key, 4)
    n = len(ra)
    ra, dec, z, chi, host_e1, host_e2, p_cen, n_sat, r200, concentration = (
        np.asarray(a) for a in (ra, dec, z, chi, host_e1, host_e2, p_cen, n_sat, r200, concentration)
    )
    has_cen = np.asarray(jax.random.uniform(k_cen, (n,))) < p_cen
    # NumPy's Poisson sampler, seeded from the key, is ~20x faster than jax.random.poisson at small means.
    count = np.random.default_rng(np.asarray(jax.random.key_data(k_sat))).poisson(n_sat)
    cen = np.flatnonzero(has_cen)
    sat = np.repeat(np.arange(n), count)
    ns = sat.size

    eps = host_e1[cen] + 1j * host_e2[cen]
    emax = (1.0 - minimum_axis_ratio) / (1.0 + minimum_axis_ratio)
    eps = np.where(np.abs(eps) > emax, eps * emax / np.maximum(np.abs(eps), emax), eps)

    # Pad the satellites to a power of two so that the compiled `place_satellites` is reused across draws.
    padded = max(1024, 1 << (ns - 1).bit_length())
    sat_p = np.concatenate([sat, np.zeros(padded - ns, sat.dtype)])
    take = lambda a: a[sat_p]  # noqa: E731
    s_ra, s_dec, s_e1, s_e2 = (
        np.asarray(v)[:ns]
        for v in place_satellites(
            take(ra), take(dec), take(chi), take(r200), take(concentration), take(host_e1), take(host_e2),
            jax.random.uniform(k_rad, (padded,), dtype=jnp.float64),
            jax.random.uniform(k_az, (padded,), dtype=jnp.float64),
            minimum_axis_ratio=minimum_axis_ratio,
            position_ellipticity_scale=position_ellipticity_scale,
        )
    )
    host = np.concatenate([cen, sat])
    return HaloSources(
        ra=np.concatenate([ra[cen], s_ra]),
        dec=np.concatenate([dec[cen], s_dec]),
        z=z[host],
        central=np.concatenate([np.ones(cen.size, bool), np.zeros(ns, bool)]),
        host=host,
        unit_e1=np.concatenate([eps.real, s_e1]),
        unit_e2=np.concatenate([eps.imag, s_e2]),
    )


# ---------------------------------------------------------------------------
# Templates and the intrinsic shear
# ---------------------------------------------------------------------------


def satellite_radial_unit(
    ra: ArrayLike, dec: ArrayLike, host_ra: ArrayLike, host_dec: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Unit spin-2 template of a satellite pointing at its host, in the satellite's own basis.

    $u_s = (t_E + i t_N)^2 / (t_E^2 + t_N^2)$ with $t$ the direction of the
    great circle to the host at the satellite. This equals Gatti's template
    (the host-frame offset direction parallel-transported to the satellite),
    since a great circle's tangent is parallel-transported along it. A
    satellite at its host's centre gets $u_s = 1$.
    Differentiable with respect to the positions away from that point.

    Parameters
    ----------
    ra, dec
        Satellite positions in degrees, `(N,)`.
    host_ra, host_dec
        Host-centre positions in degrees, `(N,)`.

    Returns
    -------
    `(e1, e2)`, each `(N,)`, in the HEALPix convention.
    """
    _, east, north = _east_north(jnp.asarray(ra), jnp.asarray(dec))
    host, _, _ = _east_north(jnp.asarray(host_ra), jnp.asarray(host_dec))
    t_e = jnp.sum(host * east, axis=0)
    t_n = jnp.sum(host * north, axis=0)
    r2 = t_e * t_e + t_n * t_n
    safe = jnp.where(r2 > 0.0, r2, 1.0)
    return jnp.where(r2 > 0.0, (t_e * t_e - t_n * t_n) / safe, 1.0), jnp.where(r2 > 0.0, 2.0 * t_e * t_n / safe, 0.0)


def tidal_central_unit(
    tidal_g1: jax.Array,
    tidal_g2: jax.Array,
    ellipticity: float | jax.Array,
    alignment: float | jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Substitute central template for haloes without shapes, oriented by the local tidal field.

    Not part of Gatti (2026), and not tested there or here against simulated
    halo shapes. The halo's projected major axis is drawn around the stretching
    axis of the tidal field: with $\\hat t = -\\gamma[\\delta]/|\\gamma[\\delta]|$ the
    spin-2 direction of NLA alignment (the shear of a convergence equal to the
    shell density, `lensing.kappa_alm_to_shear_alm`, at the halo),
    $u_c = e\\,\\hat t\\,e^{i\\Psi}$, where the spin-2 misalignment $\\Psi$
    (twice the position-angle offset) follows a wrapped Cauchy distribution
    with mean resultant length $\\rho$ = `alignment`, drawn by its inverse CDF
    $\\Psi = 2\\arctan[(1-\\rho)/(1+\\rho)\\,\\tan(\\pi(v - 1/2))]$. Then
    $\\langle u_c \\mid \\hat t\\rangle = e\\,\\rho\\,\\hat t$ exactly: $\\rho = 1$ aligns
    every halo with the tidal field, $\\rho = 0$ orients them at random.
    Differentiable with respect to the tidal field, `ellipticity` and `alignment`.

    Parameters
    ----------
    tidal_g1, tidal_g2
        Shear of the shell density at each halo, `(N,)`, in the lensing
        convention (smooth the density first to choose the tidal scale).
    ellipticity
        Projected halo ellipticity modulus $(a-b)/(a+b)$, scalar or `(N,)`.
    alignment
        Mean resultant length $\\rho \\in [0, 1]$ of the spin-2 misalignment.
    key
        JAX PRNG key.

    Returns
    -------
    `(e1, e2)`, each `(N,)`.
    """
    g = jnp.asarray(tidal_g1) + 1j * jnp.asarray(tidal_g2)
    t_hat = -g / jnp.abs(g)
    rho = jnp.asarray(alignment, dtype=jnp.float64)
    v = jax.random.uniform(key, g.shape, dtype=jnp.float64)
    psi = 2.0 * jnp.arctan((1.0 - rho) / (1.0 + rho) * jnp.tan(math.pi * (v - 0.5)))
    u = jnp.asarray(ellipticity) * t_hat * jnp.exp(1j * psi)
    return u.real, u.imag


# @sc [decision:astrophysics_and_cmb.ia_field_model]
@jax.jit
def halo_intrinsic_shear(
    z: ArrayLike,
    central: ArrayLike,
    unit_e1: ArrayLike,
    unit_e2: ArrayLike,
    delta: ArrayLike | None = None,
    *,
    a_c: float | jax.Array,
    a_s: float | jax.Array,
    eta_c: float | jax.Array = 0.0,
    eta_s: float | jax.Array = 0.0,
    b_c: float | jax.Array = 0.0,
    b_s: float | jax.Array = 0.0,
    z_pivot: float = 0.67,
) -> tuple[jax.Array, jax.Array]:
    """Intrinsic shear of central and satellite galaxies (Gatti 2026, Eq. 27).

    $\\gamma^I = A\\,((1+z)/(1+z_p))^{\\eta}\\,(1 + b\\,\\delta)\\,u$ with the central
    parameters for centrals and the satellite ones for satellites. Linear in
    the amplitudes and differentiable with respect to every input but `central`.
    The result goes to `catalog.paint_sources(..., intrinsic_shear=...)`.

    Parameters
    ----------
    z
        Galaxy redshifts, `(N,)`.
    central
        Boolean, `(N,)`.
    unit_e1, unit_e2
        Templates (`HaloSources`, `satellite_radial_unit`, `tidal_central_unit`).
    delta
        Matter overdensity of each galaxy's shell at its position; needed only
        when `b_c` or `b_s` is non-zero.
    a_c, a_s, eta_c, eta_s, b_c, b_s
        Amplitudes at the pivot, redshift slopes and density responses.
    z_pivot
        Pivot redshift $z_p$.

    Returns
    -------
    `(gamma1, gamma2)`, each `(N,)`, in the HEALPix convention.
    """
    central = jnp.asarray(central)
    scale = (1.0 + jnp.asarray(z)) / (1.0 + z_pivot)
    amp = jnp.where(central, a_c * scale**eta_c, a_s * scale**eta_s)
    if delta is not None:
        amp = amp * (1.0 + jnp.where(central, b_c, b_s) * jnp.asarray(delta))
    return amp * jnp.asarray(unit_e1), amp * jnp.asarray(unit_e2)
