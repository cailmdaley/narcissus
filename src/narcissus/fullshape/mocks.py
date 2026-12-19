"""End-to-end differentiable 3D redshift-space box and lightcone forward mocks.

Builds 3D matter density and peculiar-velocity fields from Zel'dovich (1LPT),
second-order Lagrangian perturbation theory (2LPT), FastPM particle-mesh gravity
(reusing `narcissus.fields.nbody`), and a lognormal + Zel'dovich baseline. Applies exact
redshift-space distortion (RSD) displacements

    s = x + n_hat * (v . n_hat) / (a H(a)) = x + n_hat * (dx / dln a . n_hat)

in both periodic-box (plane-parallel) and full lightcone (radial / wide-angle)
geometry, followed by differentiable Lagrangian/Eulerian galaxy bias, Zheng07 HOD
satellite/central population, angular footprint masks, radial `n(z)` selection,
SPHEREx/photo-z radial scatter, and fiber-collision incompleteness.

Units match `narcissus.fields.nbody` and `narcissus.cosmology.theory`:
- comoving coordinates, box sizes, and RSD displacements in Mpc;
- wavenumbers `k` in Mpc^-1 and power spectra `P(k)` in Mpc^3;
- physical peculiar velocities `v = a H(a) dx/dln a` in km/s;
- sky coordinates `(ra, dec)` in degrees.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..fields import nbody
from ..cosmology.theory import C_KMS, Cosmology

__all__ = [
    "ParticleField",
    "GridFields",
    "LightconeParticles",
    "HODParams",
    "MockCatalog",
    "growth_rate",
    "fsigma8",
    "tidal_tensor_s2",
    "box_particles",
    "lognormal_za_fields",
    "apply_rsd",
    "lightcone_particles",
    "lagrangian_bias_weights",
    "eulerian_bias_field",
    "hod_expected_counts",
    "sample_hod_galaxies",
    "apply_angular_mask",
    "apply_radial_selection",
    "apply_photoz_scatter",
    "photoz_comoving_sigma",
    "apply_fiber_collisions",
    "paint_cic",
    "sample_box_catalog",
    "extract_lightcone_catalog",
    "measure_pk_multipoles",
    "measure_xi_multipoles",
    "kaiser_pk_multipoles",
    "fit_kaiser_fsigma8",
]

GravityModel = Literal["za", "2lpt", "pm"]


# ---------------------------------------------------------------------------
# Data structures (JAX pytrees)
# ---------------------------------------------------------------------------


class ParticleField(NamedTuple):
    """Periodic-box 3D particle positions, velocities, and Lagrangian fields.

    Attributes
    ----------
    pos
        `(N, 3)` comoving real-space positions in Mpc (not wrapped).
    vel
        `(N, 3)` physical peculiar velocities `a H(a) dx/dln a` in km/s.
    rsd_disp
        `(N, 3)` comoving RSD displacement vectors `v / (a H(a)) = dx/dln a` in Mpc.
    delta_lag
        `(N,)` linear density contrast at `z` evaluated at Lagrangian sites `q`.
    s2_lag
        `(N,)` tidal shear scalar `s^2 = s_ij s^ij` at `z` evaluated at `q`.
    a
        Scale factor `1 / (1 + z)`.
    z
        Redshift.
    box_size
        Comoving box side in Mpc.
    """

    pos: jax.Array
    vel: jax.Array
    rsd_disp: jax.Array
    delta_lag: jax.Array
    s2_lag: jax.Array
    a: jax.Array
    z: jax.Array
    box_size: float


class GridFields(NamedTuple):
    """Eulerian 3D density and peculiar-velocity fields on a regular `(n, n, n)` mesh.

    Attributes
    ----------
    delta
        `(n, n, n)` matter overdensity field at redshift `z`.
    vel
        `(n, n, n, 3)` physical peculiar velocity field in km/s.
    rsd_disp
        `(n, n, n, 3)` comoving RSD displacement field `v / (a H(a))` in Mpc.
    a
        Scale factor `1 / (1 + z)`.
    z
        Redshift.
    box_size
        Comoving box side in Mpc.
    """

    delta: jax.Array
    vel: jax.Array
    rsd_disp: jax.Array
    a: jax.Array
    z: jax.Array
    box_size: float


class LightconeParticles(NamedTuple):
    """Particles crossing the observer's past lightcone with exact radial RSD.

    All arrays have leading dimension `N` (fixed static shape for `jit`/`grad`).
    Particles outside `[z_min, z_max]` have `in_cone == False`.
    """

    pos: jax.Array
    pos_rsd: jax.Array
    vel: jax.Array
    rsd_disp: jax.Array
    ra: jax.Array
    dec: jax.Array
    z_cosmo: jax.Array
    z_rsd: jax.Array
    chi_cosmo: jax.Array
    chi_rsd: jax.Array
    delta_lag: jax.Array
    s2_lag: jax.Array
    in_cone: jax.Array


class HODParams(NamedTuple):
    """Five-parameter Zheng et al. (2007) Halo Occupation Distribution.

    Masses are `log10(M / M_sun)`.
    """

    log_m_min: float | jax.Array = 12.5
    sigma_log_m: float | jax.Array = 0.25
    log_m0: float | jax.Array = 12.5
    log_m1: float | jax.Array = 13.7
    alpha: float | jax.Array = 1.0


class MockCatalog(NamedTuple):
    """Simulated 3D galaxy mock catalogue (box or lightcone)."""

    pos: jax.Array
    pos_rsd: jax.Array
    vel: jax.Array
    weights: jax.Array
    ra: jax.Array | None
    dec: jax.Array | None
    z_true: jax.Array
    z_rsd: jax.Array
    z_obs: jax.Array
    box_size: float | None


# ---------------------------------------------------------------------------
# Cosmology & growth helpers
# ---------------------------------------------------------------------------


def growth_rate(cosmo: Cosmology, z: float | jax.Array) -> jax.Array:
    """Linear growth rate `f(z) = d ln D_1 / d ln a` using `nbody.background`."""
    bg = nbody.background(cosmo)
    a = 1.0 / (1.0 + jnp.asarray(z, dtype=bg.d1.dtype))
    return bg.at(bg.f1, a) / bg.at(bg.d1, a)


def fsigma8(cosmo: Cosmology, z: float | jax.Array) -> jax.Array:
    """Linear growth combination `f(z) sigma_8(z)` in `nbody.background` conventions."""
    bg = nbody.background(cosmo)
    a = 1.0 / (1.0 + jnp.asarray(z, dtype=bg.d1.dtype))
    if cosmo.sigma_8 is None:
        raise ValueError("fsigma8 requires cosmo.sigma_8 to be set")
    return bg.at(bg.f1, a) * jnp.asarray(cosmo.sigma_8, dtype=bg.d1.dtype)


def photoz_comoving_sigma(cosmo: Cosmology, z: float | jax.Array, sigma_z: float | jax.Array) -> jax.Array:
    """Comoving radial scatter `sigma_chi = c * sigma_z * (1 + z) / H(z)` in Mpc."""
    bg = nbody.background(cosmo)
    z_arr = jnp.asarray(z, dtype=bg.e.dtype)
    a = 1.0 / (1.0 + z_arr)
    h_z = 100.0 * jnp.asarray(cosmo.h, dtype=bg.e.dtype) * bg.at(bg.e, a)
    return (C_KMS * jnp.asarray(sigma_z, dtype=bg.e.dtype) * (1.0 + z_arr)) / h_z


# ---------------------------------------------------------------------------
# 3D density, tidal, and peculiar-velocity field generators
# ---------------------------------------------------------------------------


def tidal_tensor_s2(delta: jax.Array, box_size: float) -> jax.Array:
    """Traceless tidal shear invariant `s^2 = s_ij s^ij` of a 3D field `delta`.

    Defined spectrally via `s_ij(k) = (k_i k_j / k^2 - delta_ij / 3) delta(k)`.
    Differentiable with respect to `delta`.
    """
    n = delta.shape[0]
    kvec = nbody._wavevectors(n, box_size, delta.dtype)
    k2 = kvec[0] ** 2 + kvec[1] ** 2 + kvec[2] ** 2
    inv_k2 = jnp.where(k2 > 0, 1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
    dk = jnp.fft.rfftn(delta)
    s2 = jnp.zeros_like(delta)
    for i in range(3):
        s_ii = jnp.fft.irfftn((kvec[i] * kvec[i] * inv_k2 - 1.0 / 3.0) * dk, s=delta.shape)
        s2 = s2 + s_ii * s_ii
    for i, j in ((0, 1), (0, 2), (1, 2)):
        s_ij = jnp.fft.irfftn((kvec[i] * kvec[j] * inv_k2) * dk, s=delta.shape)
        s2 = s2 + 2.0 * s_ij * s_ij
    return s2


def box_particles(
    cosmo: Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    z: float | jax.Array = 0.0,
    model: GravityModel = "2lpt",
    a_init: float = 0.1,
    n_steps: int = 10,
    mesh_factor: int = 2,
) -> ParticleField:
    """Evolve a 3D periodic-box particle lattice to redshift `z`.

    Supports Zel'dovich (`"za"`), second-order LPT (`"2lpt"`), and FastPM
    particle-mesh (`"pm"`, delegating to `narcissus.fields.nbody.pm_particles`).
    Differentiable with respect to `cosmo` and `delta`.

    Parameters
    ----------
    cosmo
        Cosmology (`omega_m`, `w0`, `h`).
    delta
        `(n, n, n)` linear matter overdensity at `z = 0` (`nbody.linear_field`).
    box_size
        Comoving box side in Mpc.
    z
        Target redshift.
    model
        Gravity model: `"za"`, `"2lpt"`, or `"pm"`.
    a_init, n_steps, mesh_factor
        Particle-mesh settings (used only when `model == "pm"`).
    """
    if model not in ("za", "2lpt", "pm"):
        raise ValueError(f"Unknown model={model!r}; expected 'za', '2lpt', or 'pm'.")

    n = delta.shape[0]
    dtype = delta.dtype
    bg = nbody.background(cosmo)
    z_arr = jnp.asarray(z, dtype=dtype)
    a = 1.0 / (1.0 + z_arr)
    d1 = bg.at(bg.d1, a).astype(dtype)
    f1 = bg.at(bg.f1, a).astype(dtype)
    d2 = bg.at(bg.d2, a).astype(dtype)
    f2 = bg.at(bg.f2, a).astype(dtype)
    e_a = bg.at(bg.e, a).astype(dtype)
    h_a = 100.0 * jnp.asarray(cosmo.h, dtype=dtype) * e_a  # km/s/Mpc

    delta_z = d1 * delta
    s2_z = tidal_tensor_s2(delta_z, box_size)

    if model == "pm":
        pos, mom = nbody.pm_particles(
            cosmo,
            delta,
            box_size=box_size,
            a_final=a,
            a_init=a_init,
            n_steps=n_steps,
            mesh_factor=mesh_factor,
        )
        rsd_disp = mom / (a * a * e_a)
    else:
        psi1, psi2 = nbody.lpt(delta, box_size)
        q = nbody._lattice(n, box_size, dtype).reshape(-1, 3)
        p1 = psi1.reshape(-1, 3)
        if model == "za":
            pos = q + d1 * p1
            rsd_disp = f1 * p1
        else:
            p2 = psi2.reshape(-1, 3)
            pos = q + d1 * p1 + d2 * p2
            rsd_disp = f1 * p1 + f2 * p2

    vel = (a * h_a) * rsd_disp
    return ParticleField(
        pos=pos,
        vel=vel,
        rsd_disp=rsd_disp,
        delta_lag=delta_z.reshape(-1),
        s2_lag=s2_z.reshape(-1),
        a=a,
        z=z_arr,
        box_size=box_size,
    )


def lognormal_za_fields(
    cosmo: Cosmology,
    latents: jax.Array,
    k: jax.Array,
    pk: jax.Array,
    *,
    box_size: float,
    z: float | jax.Array = 0.0,
    exact_pk_transform: bool = False,
) -> GridFields:
    """Differentiable 3D lognormal density + Zel'dovich peculiar-velocity baseline.

    Generates the linear Gaussian field `delta_0` at `z = 0` from `latents` and
    `(k, pk)`, scales it by `D_1(z)` to get `delta_g(x) = D_1(z) delta_0(x)`,
    maps it to a positive-definite lognormal overdensity

        1 + delta_LN(x) = exp(delta_G(x) - 0.5 * Var(delta_G))

    and computes the Zel'dovich RSD displacement `dx/dln a = f_1(a) psi_1(x)` on
    the Eulerian grid. When `exact_pk_transform=True`, the Gaussian power spectrum
    is pre-warped via 3D FFT `xi_G(r) = ln(1 + xi_lin(r))` so the lognormal field
    reproduces the target `P(k)` more closely on quasi-linear scales.

    Differentiable with respect to `cosmo`, `latents`, and `pk`.
    """
    n = latents.shape[0]
    dtype = latents.dtype
    bg = nbody.background(cosmo)
    z_arr = jnp.asarray(z, dtype=dtype)
    a = 1.0 / (1.0 + z_arr)
    d1 = bg.at(bg.d1, a).astype(dtype)
    f1 = bg.at(bg.f1, a).astype(dtype)
    e_a = bg.at(bg.e, a).astype(dtype)
    h_a = 100.0 * jnp.asarray(cosmo.h, dtype=dtype) * e_a

    delta_0 = nbody.linear_field(latents, box_size, k, pk)
    psi1, _ = nbody.lpt(delta_0, box_size)
    rsd_disp = f1 * psi1
    vel = (a * h_a) * rsd_disp

    if exact_pk_transform:
        kx, ky, kz = nbody._wavevectors(n, box_size, dtype)
        kk = jnp.sqrt(kx**2 + ky**2 + kz**2)
        log_pk = jnp.interp(
            jnp.log(jnp.where(kk > 0, kk, 1.0)),
            jnp.log(jnp.asarray(k, dtype=dtype)),
            jnp.log(jnp.asarray(pk, dtype=dtype)),
        )
        pk_grid = jnp.where(kk > 0, (d1 * d1) * jnp.exp(log_pk), 0.0)
        cell_vol = (box_size / n) ** 3
        xi_lin = jnp.fft.irfftn(pk_grid / cell_vol, s=latents.shape)
        xi_g = jnp.log1p(jnp.maximum(xi_lin, -0.99))
        pk_g = jnp.maximum(jnp.fft.rfftn(xi_g).real * cell_vol, 0.0)
        pos = (kk > 0) & (pk_g > 0.0)
        amp_g = jnp.where(pos, jnp.sqrt(jnp.where(pos, pk_g / cell_vol, 1.0)), 0.0)
        delta_g = jnp.fft.irfftn(jnp.fft.rfftn(latents) * amp_g.astype(dtype), s=latents.shape)
    else:
        delta_g = d1 * delta_0

    var_g = jnp.mean(delta_g * delta_g)
    delta_ln = jnp.expm1(delta_g - 0.5 * var_g)

    return GridFields(
        delta=delta_ln,
        vel=vel,
        rsd_disp=rsd_disp,
        a=a,
        z=z_arr,
        box_size=box_size,
    )


def _los_vectors(
    pos: jax.Array,
    los: str | jax.Array,
    observer: Sequence[float] | jax.Array,
) -> jax.Array:
    """Unit line-of-sight vectors `(N, 3)` for plane-parallel or radial geometry."""
    dtype = pos.dtype
    if isinstance(los, str):
        if los == "x":
            return jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0], dtype=dtype), pos.shape)
        if los == "y":
            return jnp.broadcast_to(jnp.asarray([0.0, 1.0, 0.0], dtype=dtype), pos.shape)
        if los == "z":
            return jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=dtype), pos.shape)
        if los == "radial":
            obs = jnp.asarray(observer, dtype=dtype)
            rel = pos - obs
            r = jnp.linalg.norm(rel, axis=-1, keepdims=True)
            return rel / jnp.where(r > 0, r, 1.0)
        raise ValueError(f"Unknown los={los!r}; expected 'x', 'y', 'z', 'radial', or a 3-vector.")
    vec = jnp.asarray(los, dtype=dtype)
    if vec.shape == (3,):
        unit = vec / jnp.linalg.norm(vec)
        return jnp.broadcast_to(unit, pos.shape)
    if vec.shape == pos.shape:
        norm = jnp.linalg.norm(vec, axis=-1, keepdims=True)
        return vec / jnp.where(norm > 0, norm, 1.0)
    raise ValueError(f"los array must have shape (3,) or {pos.shape}, got {vec.shape}.")


def apply_rsd(
    pos: jax.Array,
    rsd_disp: jax.Array,
    *,
    los: str | jax.Array = "z",
    box_size: float | None = None,
    observer: Sequence[float] | jax.Array = (0.0, 0.0, 0.0),
    sigma_fog: float | jax.Array = 0.0,
    key: jax.Array | None = None,
) -> jax.Array:
    """Apply exact redshift-space distortion displacement `s = x + n_hat (rsd_disp . n_hat)`.

    Supports plane-parallel (`los='x'|'y'|'z'` or a 3-vector) and radial
    lightcone (`los='radial'`) geometry, plus an optional reparameterized
    Finger-of-God radial velocity dispersion `sigma_fog` (in Mpc, i.e.
    `sigma_v / (a H)`). Differentiable with respect to `pos`, `rsd_disp`, and
    `sigma_fog`.
    """
    n_hat = _los_vectors(pos, los, observer)
    v_par = jnp.sum(rsd_disp * n_hat, axis=-1, keepdims=True)
    if key is not None:
        eps = jax.random.normal(key, (pos.shape[0], 1), dtype=pos.dtype)
        v_par = v_par + jnp.asarray(sigma_fog, dtype=pos.dtype) * eps
    pos_rsd = pos + v_par * n_hat
    if box_size is not None:
        pos_rsd = jnp.mod(pos_rsd, box_size)
    return pos_rsd


def _replica_offsets(chi_min: float, chi_max: float, box_size: float, margin: float) -> np.ndarray:
    """Integer replica offsets `(M, 3)` in Mpc whose box `[0, L)^3 + off` intersects `[chi_min, chi_max]`."""
    reach = int(math.ceil((chi_max + margin) / box_size)) + 1
    rep = np.arange(-reach, reach + 1)
    lo1 = rep * box_size - margin
    hi1 = lo1 + box_size + 2.0 * margin
    near1 = np.maximum(np.maximum(lo1, -hi1), 0.0)
    far1 = np.maximum(np.abs(lo1), np.abs(hi1))
    near = np.sqrt(near1[:, None, None] ** 2 + near1[None, :, None] ** 2 + near1[None, None, :] ** 2)
    far = np.sqrt(far1[:, None, None] ** 2 + far1[None, :, None] ** 2 + far1[None, None, :] ** 2)
    keep = np.argwhere((near <= chi_max) & (far >= chi_min))
    return (rep[keep] * box_size).astype(np.float64)


def _cartesian_to_radec(rel: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Convert `(N, 3)` observer-relative Cartesian Mpc coordinates to `(ra_deg, dec_deg, chi)`."""
    rho = jnp.sqrt(rel[:, 0] ** 2 + rel[:, 1] ** 2)
    chi = jnp.sqrt(rho**2 + rel[:, 2] ** 2)
    ra = jnp.degrees(jnp.mod(jnp.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi))
    dec = jnp.degrees(jnp.arctan2(rel[:, 2], jnp.where(rho > 0, rho, 1e-30)))
    return ra, dec, chi


def lightcone_particles(
    cosmo: Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    z_min: float,
    z_max: float,
    model: GravityModel = "2lpt",
    observer: Sequence[float] | jax.Array = (0.0, 0.0, 0.0),
    margin: float = 64.0,
    a_init: float = 0.1,
    n_steps: int = 8,
    mesh_factor: int = 2,
) -> LightconeParticles:
    """Generate 3D lightcone particles with exact per-particle crossing time and radial RSD.

    Tiles the periodic box of side `box_size` around `observer` to cover
    `[chi(z_min), chi(z_max)]`. For `"za"` and `"2lpt"`, solves the exact
    lightcone crossing condition `||x(a) - x_obs|| = chi(a)` per particle via
    fixed-point iteration and evaluates `x(a)` and `dx/dln a(a)` at each
    particle's crossing scale factor. For `"pm"`, evolves the periodic box to
    the mid-lightcone scale factor with `nbody.pm_particles` and drifts particles
    along their linear-growth trajectory to their crossing time.

    Differentiable with respect to `cosmo` and `delta` (fixed static array shape;
    use `in_cone` as a mask or call `extract_lightcone_catalog`).
    """
    if model not in ("za", "2lpt", "pm"):
        raise ValueError(f"Unknown model={model!r}; expected 'za', '2lpt', or 'pm'.")

    n = delta.shape[0]
    dtype = delta.dtype
    bg = nbody.background(cosmo)
    obs = jnp.asarray(observer, dtype=dtype)

    # Static replica tiling using concrete comoving distances for z_min/z_max.
    chi_min_val = float(np.asarray(jax.lax.stop_gradient(bg.at(bg.chi, jnp.asarray(1.0 / (1.0 + z_min))))))
    chi_max_val = float(np.asarray(jax.lax.stop_gradient(bg.at(bg.chi, jnp.asarray(1.0 / (1.0 + z_max))))))
    offsets = jnp.asarray(_replica_offsets(chi_min_val, chi_max_val, box_size, margin), dtype=dtype)

    q_base = nbody._lattice(n, box_size, dtype).reshape(-1, 3)
    s2_0 = tidal_tensor_s2(delta, box_size).reshape(-1)
    delta_0 = delta.reshape(-1)

    if model in ("za", "2lpt"):
        psi1, psi2 = nbody.lpt(delta, box_size)
        p1 = psi1.reshape(-1, 3)
        p2 = psi2.reshape(-1, 3)

        def eval_replica(off):
            x0 = q_base + off - obs

            def position(a):
                d1 = bg.at(bg.d1, a)[:, None].astype(dtype)
                if model == "za":
                    return x0 + d1 * p1
                d2 = bg.at(bg.d2, a)[:, None].astype(dtype)
                return x0 + d1 * p1 + d2 * p2

            a = bg.a_of_chi(jnp.linalg.norm(x0, axis=-1))
            for _ in range(3):
                a = bg.a_of_chi(jnp.linalg.norm(position(a), axis=-1))

            rel = position(a)
            f1 = bg.at(bg.f1, a)[:, None].astype(dtype)
            if model == "za":
                rsd_disp = f1 * p1
            else:
                f2 = bg.at(bg.f2, a)[:, None].astype(dtype)
                rsd_disp = f1 * p1 + f2 * p2
            d1_s = bg.at(bg.d1, a).astype(dtype)
            return rel + obs, rsd_disp, a.astype(dtype), d1_s * delta_0, (d1_s * d1_s) * s2_0

        pos, rsd_disp, a_cross, d_lag, s2_lag = jax.vmap(eval_replica)(offsets)
    else:
        a_mid = 1.0 / (1.0 + 0.5 * (z_min + z_max))
        x_mid, p_mid = nbody.pm_particles(
            cosmo,
            delta,
            box_size=box_size,
            a_final=a_mid,
            a_init=a_init,
            n_steps=n_steps,
            mesh_factor=mesh_factor,
        )
        d1_mid = bg.at(bg.d1, jnp.asarray(a_mid, dtype=dtype)).astype(dtype)
        gp_mid = bg.gp(jnp.asarray(a_mid, dtype=dtype)).astype(dtype)

        def eval_replica_pm(off):
            x0 = x_mid + off - obs

            def position(a):
                d1 = bg.at(bg.d1, a)[:, None].astype(dtype)
                return x0 + ((d1 - d1_mid) / gp_mid) * p_mid

            a = bg.a_of_chi(jnp.linalg.norm(x0, axis=-1))
            for _ in range(3):
                a = bg.a_of_chi(jnp.linalg.norm(position(a), axis=-1))

            rel = position(a)
            e_a = bg.at(bg.e, a)[:, None].astype(dtype)
            rsd_disp = p_mid / ((a[:, None].astype(dtype) ** 2) * e_a)
            d1_s = bg.at(bg.d1, a).astype(dtype)
            return rel + obs, rsd_disp, a.astype(dtype), d1_s * delta_0, (d1_s * d1_s) * s2_0

        pos, rsd_disp, a_cross, d_lag, s2_lag = jax.vmap(eval_replica_pm)(offsets)

    pos = pos.reshape(-1, 3)
    rsd_disp = rsd_disp.reshape(-1, 3)
    a_cross = a_cross.reshape(-1)
    d_lag = d_lag.reshape(-1)
    s2_lag = s2_lag.reshape(-1)

    e_cross = bg.at(bg.e, a_cross).astype(dtype)
    h_cross = 100.0 * jnp.asarray(cosmo.h, dtype=dtype) * e_cross
    vel = (a_cross * h_cross)[:, None] * rsd_disp

    pos_rsd = apply_rsd(pos, rsd_disp, los="radial", observer=obs)
    ra, dec, chi_cosmo = _cartesian_to_radec(pos - obs)
    _, _, chi_rsd = _cartesian_to_radec(pos_rsd - obs)

    z_cosmo = 1.0 / a_cross - 1.0
    a_rsd = bg.a_of_chi(chi_rsd).astype(dtype)
    z_rsd = 1.0 / a_rsd - 1.0

    in_cone = (z_cosmo >= z_min) & (z_cosmo <= z_max)

    return LightconeParticles(
        pos=pos,
        pos_rsd=pos_rsd,
        vel=vel,
        rsd_disp=rsd_disp,
        ra=ra,
        dec=dec,
        z_cosmo=z_cosmo,
        z_rsd=z_rsd,
        chi_cosmo=chi_cosmo,
        chi_rsd=chi_rsd,
        delta_lag=d_lag,
        s2_lag=s2_lag,
        in_cone=in_cone,
    )


# ---------------------------------------------------------------------------
# Differentiable bias, HOD, and survey realism
# ---------------------------------------------------------------------------


def _make_positive(w: jax.Array, mode: str, softness: float) -> jax.Array:
    """Enforce non-negative tracer weights smoothly or via clipping."""
    if mode == "none":
        return w
    if mode == "clip":
        return jnp.maximum(w, 0.0)
    if mode == "softplus":
        return jax.nn.softplus(w / softness) * softness
    raise ValueError(f"Unknown positive_mode={mode!r}; expected 'none', 'clip', or 'softplus'.")


def lagrangian_bias_weights(
    delta_lag: jax.Array,
    *,
    b1: float | jax.Array = 1.0,
    b2: float | jax.Array = 0.0,
    b_s2: float | jax.Array = 0.0,
    s2_lag: jax.Array | None = None,
    positive_mode: str = "none",
    softness: float = 0.05,
) -> jax.Array:
    """Lagrangian galaxy bias weights `w(q)` for displaced particles.

    Because moving particles from `q` to `x = q + Psi` already generates unit
    Eulerian bias (`delta_m = -div Psi`), linear Eulerian bias `b1` corresponds
    to Lagrangian bias `b1_L = b1 - 1`:

        w(q) = 1 + (b1 - 1) delta_lag + 0.5 b2 (delta_lag^2 - <delta_lag^2>)
               + 0.5 b_s2 (s2_lag - <s2_lag>)

    Differentiable with respect to `delta_lag`, `s2_lag`, `b1`, `b2`, `b_s2`.
    """
    dtype = delta_lag.dtype
    b1_l = jnp.asarray(b1, dtype=dtype) - 1.0
    b2_a = jnp.asarray(b2, dtype=dtype)
    bs2_a = jnp.asarray(b_s2, dtype=dtype)

    d2 = delta_lag * delta_lag
    w = 1.0 + b1_l * delta_lag + 0.5 * b2_a * (d2 - jnp.mean(d2))
    if s2_lag is not None:
        w = w + 0.5 * bs2_a * (s2_lag - jnp.mean(s2_lag))
    w = _make_positive(w, positive_mode, softness)
    return w / jnp.mean(w)


def eulerian_bias_field(
    delta: jax.Array,
    *,
    b1: float | jax.Array = 1.0,
    b2: float | jax.Array = 0.0,
    b_s2: float | jax.Array = 0.0,
    s2: jax.Array | None = None,
    mode: Literal["linear", "quadratic", "lognormal"] = "linear",
    positive_mode: str = "softplus",
    softness: float = 0.05,
) -> jax.Array:
    """Eulerian galaxy density factor `1 + delta_g` on a 3D grid (mean normalised to 1).

    Differentiable with respect to `delta`, `s2`, `b1`, `b2`, `b_s2`.
    """
    dtype = delta.dtype
    b1_a = jnp.asarray(b1, dtype=dtype)
    if mode == "lognormal":
        # Treat input `delta` as 1 + delta_m = exp(delta_G - var/2) -> (1 + delta)^b1
        log_1pd = jnp.log(jnp.maximum(1.0 + delta, 1e-6))
        raw = jnp.exp(b1_a * log_1pd)
        return raw / jnp.mean(raw)
    if mode == "linear":
        raw = 1.0 + b1_a * delta
    elif mode == "quadratic":
        b2_a = jnp.asarray(b2, dtype=dtype)
        bs2_a = jnp.asarray(b_s2, dtype=dtype)
        d2 = delta * delta
        raw = 1.0 + b1_a * delta + 0.5 * b2_a * (d2 - jnp.mean(d2))
        if s2 is not None:
            raw = raw + 0.5 * bs2_a * (s2 - jnp.mean(s2))
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'linear', 'quadratic', or 'lognormal'.")
    raw = _make_positive(raw, positive_mode, softness)
    return raw / jnp.mean(raw)


def hod_expected_counts(
    log10_mass: jax.Array,
    hod: HODParams,
    *,
    softness: float = 0.05,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Smooth, differentiable Zheng et al. (2007) expected central and satellite counts.

    Parameters
    ----------
    log10_mass
        `(N,)` halo `log10(M / M_sun)`.
    hod
        `HODParams(log_m_min, sigma_log_m, log_m0, log_m1, alpha)`.
    softness
        Width of the smooth `softplus` transition above `M_0` (in units of `M_1`),
        keeping derivatives finite everywhere.

    Returns
    -------
    n_cen, n_sat, n_tot
        `(N,)` expected central, satellite, and total galaxy counts per halo.
    """
    dtype = log10_mass.dtype
    log_m_min = jnp.asarray(hod.log_m_min, dtype=dtype)
    sig = jnp.asarray(hod.sigma_log_m, dtype=dtype)
    log_m0 = jnp.asarray(hod.log_m0, dtype=dtype)
    log_m1 = jnp.asarray(hod.log_m1, dtype=dtype)
    alpha = jnp.asarray(hod.alpha, dtype=dtype)

    n_cen = 0.5 * (1.0 + jax.lax.erf((log10_mass - log_m_min) / sig))
    # Work in ratio M / M1 and M0 / M1 to avoid overflow in 10^14 for float32.
    m_over_m1 = jnp.power(10.0, log10_mass - log_m1)
    m0_over_m1 = jnp.power(10.0, log_m0 - log_m1)
    excess = jax.nn.softplus((m_over_m1 - m0_over_m1) / softness) * softness
    n_sat = n_cen * jnp.power(excess + 1e-12, alpha)
    return n_cen, n_sat, n_cen + n_sat


def sample_hod_galaxies(
    halo_pos: jax.Array,
    halo_vel: jax.Array,
    halo_log10_mass: jax.Array,
    hod: HODParams,
    *,
    key: jax.Array,
    r_vir: jax.Array | None = None,
    sigma_vir: jax.Array | None = None,
    max_sat_per_halo: int = 4,
    box_size: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Differentiable HOD central + satellite tracer generator.

    Produces one central tracer per halo (weight `<N_cen>`) at `(halo_pos, halo_vel)`
    and `max_sat_per_halo` reparameterized satellite tracers per halo (each carrying
    weight `<N_sat> / max_sat_per_halo`), offset by isotropic Gaussian halo profiles
    of scale `r_vir` (Mpc) and virial velocity dispersion `sigma_vir` (km/s).

    Because both weights and phase-space offsets are reparameterized, `jax.grad`
    flows cleanly through all five HOD parameters and halo positions/velocities.

    Returns
    -------
    pos, vel, weights, is_central
        Concatenated `(N_tot, 3)` positions, `(N_tot, 3)` velocities, `(N_tot,)`
        differentiable occupation weights, and `(N_tot,)` boolean central flags.
    """
    dtype = halo_pos.dtype
    n_halos = halo_pos.shape[0]
    n_cen, n_sat, _ = hod_expected_counts(halo_log10_mass, hod)

    if r_vir is None:
        # Rough virial radius scaling: ~0.25 Mpc at 10^12 M_sun, R ~ M^(1/3)
        r_vir = 0.25 * jnp.power(10.0, (halo_log10_mass - 12.0) / 3.0)
    if sigma_vir is None:
        # Rough 1D virial velocity dispersion: ~120 km/s at 10^12 M_sun, sigma ~ M^(1/3)
        sigma_vir = 120.0 * jnp.power(10.0, (halo_log10_mass - 12.0) / 3.0)

    k_pos, k_vel = jax.random.split(key)
    u_pos = jax.random.normal(k_pos, (n_halos, max_sat_per_halo, 3), dtype=dtype)
    u_vel = jax.random.normal(k_vel, (n_halos, max_sat_per_halo, 3), dtype=dtype)

    sat_pos = halo_pos[:, None, :] + (r_vir[:, None, None] / math.sqrt(3.0)) * u_pos
    sat_vel = halo_vel[:, None, :] + sigma_vir[:, None, None] * u_vel
    sat_w = jnp.broadcast_to((n_sat / max_sat_per_halo)[:, None], (n_halos, max_sat_per_halo))

    pos = jnp.concatenate([halo_pos, sat_pos.reshape(-1, 3)], axis=0)
    vel = jnp.concatenate([halo_vel, sat_vel.reshape(-1, 3)], axis=0)
    weights = jnp.concatenate([n_cen, sat_w.reshape(-1)], axis=0)
    is_central = jnp.concatenate(
        [jnp.ones(n_halos, dtype=bool), jnp.zeros(n_halos * max_sat_per_halo, dtype=bool)],
        axis=0,
    )
    if box_size is not None:
        pos = jnp.mod(pos, box_size)
    return pos, vel, weights, is_central


def apply_angular_mask(
    ra: jax.Array,
    dec: jax.Array,
    mask_map: jax.Array | None = None,
    *,
    ra_bounds: tuple[float, float] | None = None,
    dec_bounds: tuple[float, float] | None = None,
    smooth_edge_deg: float = 0.0,
) -> jax.Array:
    """Evaluate an angular survey footprint mask at `(ra, dec)` in degrees.

    Supports:
    - a HEALPix RING `mask_map` (length `12 * nside^2`), evaluated via
      differentiable bilinear interpolation (`nbody.healpix_interp_weights`);
    - analytic `(ra_bounds, dec_bounds)` rectangular footprint (hard or
      smooth sigmoid edge of width `smooth_edge_deg`).

    Returns `(N,)` completeness weights in `[0, 1]`.
    """
    dtype = ra.dtype
    w = jnp.ones_like(ra)

    if mask_map is not None:
        mask_arr = jnp.asarray(mask_map, dtype=dtype)
        nside = int(round(math.sqrt(mask_arr.shape[0] / 12.0)))
        if 12 * nside * nside != mask_arr.shape[0]:
            raise ValueError(f"mask_map length {mask_arr.shape[0]} is not 12 * nside^2.")
        theta = jnp.radians(90.0 - dec)
        phi = jnp.radians(jnp.mod(ra, 360.0))
        pix, bw = nbody.healpix_interp_weights(theta, phi, nside)
        w = w * jnp.sum(mask_arr[pix] * bw, axis=-1)

    if ra_bounds is not None:
        lo, hi = ra_bounds
        if smooth_edge_deg > 0:
            w = w * jax.nn.sigmoid((ra - lo) / smooth_edge_deg) * jax.nn.sigmoid((hi - ra) / smooth_edge_deg)
        else:
            w = w * ((ra >= lo) & (ra <= hi)).astype(dtype)

    if dec_bounds is not None:
        lo, hi = dec_bounds
        if smooth_edge_deg > 0:
            w = w * jax.nn.sigmoid((dec - lo) / smooth_edge_deg) * jax.nn.sigmoid((hi - dec) / smooth_edge_deg)
        else:
            w = w * ((dec >= lo) & (dec <= hi)).astype(dtype)

    return w


def apply_radial_selection(
    z: jax.Array,
    z_grid: jax.Array,
    nz_grid: jax.Array,
    *,
    p0_fkp: float | jax.Array = 1e4,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable radial selection probability `S(z)` and FKP weights `w_FKP(z)`.

    Parameters
    ----------
    z
        `(N,)` galaxy redshifts.
    z_grid, nz_grid
        Tabulated comoving number density `n(z)` in `Mpc^-3` on increasing `z_grid`.
    p0_fkp
        FKP reference power `P_0` in `Mpc^3`.

    Returns
    -------
    sel_prob
        `(N,)` normalised radial selection probability `n(z) / max(n(z))` in `[0, 1]`.
    w_fkp
        `(N,)` optimal FKP weight `1 / (1 + n(z) * P_0)`.
    """
    dtype = z.dtype
    zg = jnp.asarray(z_grid, dtype=dtype)
    nzg = jnp.asarray(nz_grid, dtype=dtype)
    nz_eval = jnp.interp(z, zg, nzg, left=0.0, right=0.0)
    nz_max = jnp.maximum(jnp.max(nzg), 1e-30)
    sel_prob = jnp.clip(nz_eval / nz_max, 0.0, 1.0)
    w_fkp = 1.0 / (1.0 + nz_eval * jnp.asarray(p0_fkp, dtype=dtype))
    return sel_prob, w_fkp


def apply_photoz_scatter(
    z_rsd: jax.Array,
    sigma_z: float | jax.Array,
    *,
    key: jax.Array,
    f_cat: float | jax.Array = 0.0,
    sigma_cat: float | jax.Array = 0.15,
    z_min: float = 0.0,
) -> jax.Array:
    """Apply SPHEREx / photometric redshift scatter and optional catastrophic outliers.

    Uses the reparameterization trick so `jax.grad` flows through `sigma_z`,
    `sigma_cat`, and `z_rsd`. For `f_cat > 0`, draws outlier flags from `key`
    and applies broader Gaussian scatter `sigma_cat * (1 + z_rsd)`.
    """
    dtype = z_rsd.dtype
    k1, k2 = jax.random.split(key)
    eps = jax.random.normal(k1, z_rsd.shape, dtype=dtype)
    sig_core = jnp.asarray(sigma_z, dtype=dtype) * (1.0 + z_rsd)
    sig_out = jnp.asarray(sigma_cat, dtype=dtype) * (1.0 + z_rsd)
    u = jax.random.uniform(k2, z_rsd.shape, dtype=dtype)
    is_cat = u < jnp.asarray(f_cat, dtype=dtype)
    dz = jnp.where(is_cat, sig_out * eps, sig_core * eps)
    return jnp.maximum(z_rsd + dz, z_min)


def apply_fiber_collisions(
    ra: jax.Array,
    dec: jax.Array,
    *,
    theta_fc_deg: float = 62.0 / 3600.0,
    p_fc: float | jax.Array = 1.0,
    key: jax.Array | None = None,
    differentiable: bool = False,
    local_density_per_deg2: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Model spectroscopic fiber-collision incompleteness.

    Two modes:
    - `differentiable=True`: returns smooth Poisson-proximity completeness weights
      `w_fc = 1 - p_fc * (1 - exp(-Sigma * pi * theta_fc^2))` where `Sigma` is
      `local_density_per_deg2` (or estimated smoothly via pairwise Gaussian angular
      kernel if `N <= 4096`), fully differentiable w.r.t. `p_fc`, `ra`, `dec`.
    - `differentiable=False`: exact angular pair-collision thinning using a
      3D unit-sphere cKDTree (SciPy): for every colliding pair within `theta_fc_deg`,
      one galaxy is dropped with probability `p_fc` and the surviving neighbour
      receives nearest-neighbour upweighting (`w_nn`).

    Returns
    -------
    weights
        `(N,)` completeness / NN weights (0 for dropped galaxies in discrete mode).
    observed_mask
        `(N,)` boolean mask of surviving galaxies (all True in differentiable mode).
    """
    dtype = ra.dtype
    n = ra.shape[0]
    p_fc_arr = jnp.asarray(p_fc, dtype=dtype)

    if differentiable:
        area = math.pi * (theta_fc_deg**2)
        if local_density_per_deg2 is None:
            # Smooth pairwise angular proximity count on the unit sphere.
            ra_r = jnp.radians(ra)
            dec_r = jnp.radians(dec)
            u = jnp.stack([jnp.cos(dec_r) * jnp.cos(ra_r), jnp.cos(dec_r) * jnp.sin(ra_r), jnp.sin(dec_r)], axis=-1)
            # Chord distance squared = 2 - 2 cos(theta) ~ theta^2
            diff = u[:, None, :] - u[None, :, :]
            d2 = jnp.sum(diff * diff, axis=-1)
            sig2 = (math.radians(theta_fc_deg)) ** 2
            # Exclude self-pair along diagonal.
            prox = jnp.exp(-0.5 * d2 / sig2) * (1.0 - jnp.eye(n, dtype=dtype))
            n_near = jnp.sum(prox, axis=-1)
            p_collide = 1.0 - jnp.exp(-n_near)
        else:
            p_collide = 1.0 - jnp.exp(-jnp.asarray(local_density_per_deg2, dtype=dtype) * area)
        weights = 1.0 - p_fc_arr * p_collide
        return weights, jnp.ones(n, dtype=bool)

    from scipy.spatial import cKDTree

    ra_np = np.asarray(ra, dtype=np.float64)
    dec_np = np.asarray(dec, dtype=np.float64)
    ra_r = np.radians(ra_np)
    dec_r = np.radians(dec_np)
    xyz = np.column_stack([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)])
    chord = 2.0 * math.sin(0.5 * math.radians(theta_fc_deg))
    pairs = cKDTree(xyz).query_pairs(r=chord, output_type="ndarray")

    rng = np.random.default_rng(
        int(np.asarray(jax.random.bits(key, dtype=jnp.uint32))) if key is not None else 0
    )
    alive = np.ones(n, dtype=bool)
    nn_weight = np.ones(n, dtype=np.float64)
    p_val = float(np.asarray(p_fc))

    if len(pairs) > 0 and p_val > 0.0:
        order = rng.permutation(len(pairs))
        for idx in order:
            i, j = int(pairs[idx, 0]), int(pairs[idx, 1])
            if alive[i] and alive[j] and rng.random() < p_val:
                if rng.random() < 0.5:
                    alive[j] = False
                    nn_weight[i] += nn_weight[j]
                    nn_weight[j] = 0.0
                else:
                    alive[i] = False
                    nn_weight[j] += nn_weight[i]
                    nn_weight[i] = 0.0

    return jnp.asarray(nn_weight, dtype=dtype), jnp.asarray(alive, dtype=bool)


# ---------------------------------------------------------------------------
# Painting & discrete mock catalogue sampling
# ---------------------------------------------------------------------------


def paint_cic(
    pos: jax.Array,
    box_size: float,
    n_mesh: int,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Cloud-in-cell density contrast `delta(x)` on an `(n_mesh, n_mesh, n_mesh)` periodic mesh.

    Differentiable with respect to `pos` and `weights`.
    """
    if weights is None:
        w = jnp.ones(pos.shape[:1], dtype=pos.dtype)
    else:
        w = jnp.asarray(weights, dtype=pos.dtype)
    mesh = nbody._cic_paint(pos, w, n_mesh, box_size / n_mesh).reshape((n_mesh,) * 3)
    mean = jnp.mean(mesh)
    return mesh / jnp.where(mean != 0, mean, 1.0) - 1.0


def sample_box_catalog(
    cosmo: Cosmology,
    latents: jax.Array,
    k: jax.Array,
    pk: jax.Array,
    *,
    box_size: float,
    z: float = 0.5,
    nbar: float = 5e-4,
    key: jax.Array,
    model: Literal["za", "2lpt", "pm", "lognormal"] = "2lpt",
    b1: float = 1.5,
    b2: float = 0.0,
    b_s2: float = 0.0,
    los: str | jax.Array = "z",
    sigma_fog: float = 0.0,
    sigma_z: float = 0.0,
    f_cat: float = 0.0,
    sigma_cat: float = 0.15,
    a_init: float = 0.1,
    n_steps: int = 10,
    mesh_factor: int = 2,
) -> MockCatalog:
    """Generate a discrete Poisson-sampled 3D redshift-space mock galaxy catalogue in a box.

    For `model in ("za", "2lpt", "pm")`, computes particle trajectories and
    Lagrangian bias weights `w(q)` (with `b1_L = b1 - 1`), draws Poisson galaxy
    counts per particle with mean `nbar * V_cell * w(q)`, and applies exact RSD
    (plus optional FoG and photo-z comoving scatter).

    For `model == "lognormal"`, draws Poisson galaxies from the Eulerian
    lognormal galaxy field `1 + delta_g` with uniform sub-cell jitter and
    displaces them by the Zel'dovich RSD displacement at each cell.
    """
    n = latents.shape[0]
    dtype = latents.dtype
    cell = box_size / n
    cell_vol = cell**3
    k_pois, k_jit, k_fog, k_pz, k_cat = jax.random.split(key, 5)

    sigma_chi = float(np.asarray(photoz_comoving_sigma(cosmo, z, sigma_z))) if sigma_z > 0 else 0.0
    sigma_cat_chi = float(np.asarray(photoz_comoving_sigma(cosmo, z, sigma_cat))) if f_cat > 0 else 0.0

    if model == "lognormal":
        # Pre-warp Gaussian power spectrum for the biased galaxy field b1^2 P_lin(k)
        # so 1 + delta_g = exp(delta_G - 0.5 Var) reproduces b1^2 P_lin(k) cleanly.
        gf = lognormal_za_fields(cosmo, latents, k, (b1 * b1) * jnp.asarray(pk), box_size=box_size, z=z, exact_pk_transform=True)
        # Rescale ZA velocity back by 1/b1 since pk was scaled by b1^2 (delta_0 scaled by b1).
        one_plus_dg = 1.0 + gf.delta
        lam = jnp.maximum(nbar * cell_vol * one_plus_dg.reshape(-1), 0.0)
        counts = np.asarray(jax.random.poisson(k_pois, lam), dtype=np.int64)
        idx = np.repeat(np.arange(n**3, dtype=np.int64), counts)
        q = np.asarray(nbody._lattice(n, box_size, dtype).reshape(-1, 3))
        jitter = np.asarray(jax.random.uniform(k_jit, (len(idx), 3), maxval=cell, dtype=dtype))
        pos = jnp.mod(jnp.asarray(q[idx] + jitter, dtype=dtype), box_size)
        rsd_disp = jnp.asarray(np.asarray(gf.rsd_disp.reshape(-1, 3))[idx] / b1, dtype=dtype)
        vel = jnp.asarray(np.asarray(gf.vel.reshape(-1, 3))[idx] / b1, dtype=dtype)
    else:
        delta0 = nbody.linear_field(latents, box_size, k, pk)
        pf = box_particles(
            cosmo,
            delta0,
            box_size=box_size,
            z=z,
            model=model,
            a_init=a_init,
            n_steps=n_steps,
            mesh_factor=mesh_factor,
        )
        w_lag = lagrangian_bias_weights(
            pf.delta_lag,
            b1=b1,
            b2=b2,
            b_s2=b_s2,
            s2_lag=pf.s2_lag,
            positive_mode="clip",
        )
        lam = jnp.maximum(nbar * cell_vol * w_lag, 0.0)
        counts = np.asarray(jax.random.poisson(k_pois, lam), dtype=np.int64)
        idx = np.repeat(np.arange(n**3, dtype=np.int64), counts)
        pos = jnp.mod(jnp.asarray(np.asarray(pf.pos)[idx], dtype=dtype), box_size)
        rsd_disp = jnp.asarray(np.asarray(pf.rsd_disp)[idx], dtype=dtype)
        vel = jnp.asarray(np.asarray(pf.vel)[idx], dtype=dtype)

    pos_rsd = apply_rsd(pos, rsd_disp, los=los, box_size=box_size, sigma_fog=sigma_fog, key=k_fog if sigma_fog > 0 else None)
    if sigma_chi > 0 or f_cat > 0:
        n_hat = _los_vectors(pos_rsd, los, (0.0, 0.0, 0.0))
        eps_pz = jax.random.normal(k_pz, (pos_rsd.shape[0], 1), dtype=dtype)
        if f_cat > 0:
            is_cat = jax.random.uniform(k_cat, (pos_rsd.shape[0], 1), dtype=dtype) < f_cat
            dz_chi = jnp.where(is_cat, sigma_cat_chi * eps_pz, sigma_chi * eps_pz)
        else:
            dz_chi = sigma_chi * eps_pz
        pos_rsd = jnp.mod(pos_rsd + dz_chi * n_hat, box_size)

    z_arr = jnp.full((pos.shape[0],), z, dtype=dtype)
    return MockCatalog(
        pos=pos,
        pos_rsd=pos_rsd,
        vel=vel,
        weights=jnp.ones((pos.shape[0],), dtype=dtype),
        ra=None,
        dec=None,
        z_true=z_arr,
        z_rsd=z_arr,
        z_obs=z_arr,
        box_size=box_size,
    )


def extract_lightcone_catalog(
    lc: LightconeParticles,
    cosmo: Cosmology,
    *,
    key: jax.Array,
    b1: float = 1.5,
    b2: float = 0.0,
    b_s2: float = 0.0,
    mask_map: jax.Array | None = None,
    ra_bounds: tuple[float, float] | None = None,
    dec_bounds: tuple[float, float] | None = None,
    z_grid: jax.Array | None = None,
    nz_grid: jax.Array | None = None,
    p0_fkp: float = 1e4,
    sigma_z: float = 0.0,
    f_cat: float = 0.0,
    sigma_cat: float = 0.15,
    theta_fc_deg: float = 0.0,
    p_fc: float = 1.0,
    n_target_per_particle: float = 0.5,
) -> MockCatalog:
    """Sample a discrete survey-realistic lightcone catalogue from `LightconeParticles`.

    Applies Lagrangian bias, angular footprint mask, radial `n(z)` selection,
    Poisson sampling, optional SPHEREx/photo-z scatter, and optional angular
    fiber-collision thinning.
    """
    k_pois, k_pz, k_fc = jax.random.split(key, 3)
    in_c = np.asarray(lc.in_cone, dtype=bool)
    pos = lc.pos[in_c]
    pos_rsd = lc.pos_rsd[in_c]
    vel = lc.vel[in_c]
    ra = lc.ra[in_c]
    dec = lc.dec[in_c]
    z_true = lc.z_cosmo[in_c]
    z_rsd = lc.z_rsd[in_c]
    d_lag = lc.delta_lag[in_c]
    s2_lag = lc.s2_lag[in_c]

    w_bias = lagrangian_bias_weights(d_lag, b1=b1, b2=b2, b_s2=b_s2, s2_lag=s2_lag, positive_mode="clip")
    w_ang = apply_angular_mask(ra, dec, mask_map=mask_map, ra_bounds=ra_bounds, dec_bounds=dec_bounds)
    if z_grid is not None and nz_grid is not None:
        sel_z, w_fkp = apply_radial_selection(z_rsd, z_grid, nz_grid, p0_fkp=p0_fkp)
    else:
        sel_z = jnp.ones_like(z_rsd)
        w_fkp = jnp.ones_like(z_rsd)

    lam = jnp.maximum(n_target_per_particle * w_bias * w_ang * sel_z, 0.0)
    counts = np.asarray(jax.random.poisson(k_pois, lam), dtype=np.int64)
    idx = np.repeat(np.arange(len(counts), dtype=np.int64), counts)

    pos = pos[idx]
    pos_rsd = pos_rsd[idx]
    vel = vel[idx]
    ra = ra[idx]
    dec = dec[idx]
    z_true = z_true[idx]
    z_rsd = z_rsd[idx]
    weights = w_fkp[idx]

    if sigma_z > 0.0 or f_cat > 0.0:
        z_obs = apply_photoz_scatter(z_rsd, sigma_z, key=k_pz, f_cat=f_cat, sigma_cat=sigma_cat)
    else:
        z_obs = z_rsd

    if theta_fc_deg > 0.0 and len(idx) > 0:
        w_fc, alive = apply_fiber_collisions(ra, dec, theta_fc_deg=theta_fc_deg, p_fc=p_fc, key=k_fc, differentiable=False)
        alive_np = np.asarray(alive, dtype=bool)
        pos = pos[alive_np]
        pos_rsd = pos_rsd[alive_np]
        vel = vel[alive_np]
        ra = ra[alive_np]
        dec = dec[alive_np]
        z_true = z_true[alive_np]
        z_rsd = z_rsd[alive_np]
        z_obs = z_obs[alive_np]
        weights = (weights * w_fc)[alive_np]

    # Map observed redshift to observed comoving position along the line of sight.
    bg = nbody.background(cosmo)
    chi_obs = bg.at(bg.chi, 1.0 / (1.0 + z_obs)).astype(pos.dtype)
    n_hat = _los_vectors(pos_rsd, "radial", (0.0, 0.0, 0.0))
    pos_obs = chi_obs[:, None] * n_hat

    return MockCatalog(
        pos=pos,
        pos_rsd=pos_obs,
        vel=vel,
        weights=weights,
        ra=ra,
        dec=dec,
        z_true=z_true,
        z_rsd=z_rsd,
        z_obs=z_obs,
        box_size=None,
    )


# ---------------------------------------------------------------------------
# Differentiable 3D multipole measurement & Kaiser closure helpers
# ---------------------------------------------------------------------------


def _legendre(ell: int, mu: jax.Array) -> jax.Array:
    """Legendre polynomial `L_ell(mu)` for `ell in (0, 2, 4)`."""
    if ell == 0:
        return jnp.ones_like(mu)
    if ell == 2:
        return 0.5 * (3.0 * mu * mu - 1.0)
    if ell == 4:
        mu2 = mu * mu
        return 0.125 * (35.0 * mu2 * mu2 - 30.0 * mu2 + 3.0)
    raise ValueError(f"Unsupported multipole ell={ell}; expected 0, 2, or 4.")


def _los_unit_vector_np(los: str | Sequence[float]) -> np.ndarray:
    if isinstance(los, str):
        mapping = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}
        if los not in mapping:
            raise ValueError(f"Periodic-box estimator requires los in ('x', 'y', 'z') or a 3-vector; got {los!r}.")
        return np.asarray(mapping[los], dtype=np.float64)
    v = np.asarray(los, dtype=np.float64)
    return v / np.linalg.norm(v)


def measure_pk_multipoles(
    delta: jax.Array,
    box_size: float,
    k_edges: Sequence[float] | np.ndarray,
    *,
    los: str | Sequence[float] = "z",
    ells: Sequence[int] = (0, 2, 4),
    shot_noise: float | jax.Array = 0.0,
    compensate_cic: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Differentiable periodic-box 3D power-spectrum multipoles `P_ell(k)`.

    Uses the exact Hermitian rfftn mode weights (multiplicity 1 for `kz=0, Nyq`
    and 2 for `0 < kz < Nyq`), optional CIC window deconvolution, and Legendre
    projection `P_ell(k) = (2 ell + 1) <(|delta_k|^2 / V - P_shot) L_ell(mu)>`.

    Differentiable with respect to `delta` and `shot_noise`.

    Returns
    -------
    k_eff
        `(n_bins,)` mean wavenumber in each bin (Mpc^-1).
    pk_ells
        `(len(ells), n_bins)` measured multipoles (Mpc^3).
    n_modes
        `(n_bins,)` effective number of Fourier modes per bin.
    """
    n = delta.shape[0]
    dtype = delta.dtype
    edges = np.asarray(k_edges, dtype=np.float64)
    n_bins = len(edges) - 1

    dk = jnp.fft.rfftn(delta) * ((box_size / n) ** 3)
    kx, ky, kz = nbody._wavevectors(n, box_size, dtype)
    p3d = (dk.real * dk.real + dk.imag * dk.imag) / (box_size**3)
    shot = jnp.asarray(shot_noise, dtype=dtype)

    if compensate_cic:
        cell = box_size / n
        # Exact Jing (2005) CIC shot-noise window C_CIC(k) = prod(1 - 2/3 sin^2(k_i cell / 2)).
        c_cic = (
            (1.0 - (2.0 / 3.0) * jnp.sin(0.5 * kx * cell) ** 2)
            * (1.0 - (2.0 / 3.0) * jnp.sin(0.5 * ky * cell) ** 2)
            * (1.0 - (2.0 / 3.0) * jnp.sin(0.5 * kz * cell) ** 2)
        )
        w_cic = (
            (jnp.sinc(kx * cell / (2.0 * math.pi)) ** 2)
            * (jnp.sinc(ky * cell / (2.0 * math.pi)) ** 2)
            * (jnp.sinc(kz * cell / (2.0 * math.pi)) ** 2)
        )
        p3d_sub = (p3d - shot * c_cic) / (w_cic * w_cic)
    else:
        p3d_sub = p3d - shot

    # Mode multiplicity for rfftn along the last axis.
    nz_k = n // 2 + 1
    mult_z = np.full(nz_k, 2.0, dtype=np.float64)
    mult_z[0] = 1.0
    if n % 2 == 0:
        mult_z[-1] = 1.0
    mult = jnp.broadcast_to(jnp.asarray(mult_z, dtype=dtype)[None, None, :], p3d_sub.shape).ravel()

    n_hat = _los_unit_vector_np(los)
    k_par = n_hat[0] * kx + n_hat[1] * ky + n_hat[2] * kz
    kk = jnp.sqrt(kx**2 + ky**2 + kz**2)
    mu = jnp.where(kk > 0, k_par / jnp.where(kk > 0, kk, 1.0), 0.0).ravel()
    k_flat = kk.ravel()
    p_flat = p3d_sub.ravel()

    # Static bin assignment.
    bin_idx = jnp.searchsorted(jnp.asarray(edges, dtype=dtype), k_flat, side="right") - 1
    valid = (k_flat > 0) & (bin_idx >= 0) & (bin_idx < n_bins)
    bin_safe = jnp.where(valid, bin_idx, n_bins)
    w_mode = jnp.where(valid, mult, 0.0)

    n_modes = jnp.zeros(n_bins + 1, dtype=dtype).at[bin_safe].add(w_mode)[:n_bins]
    k_sum = jnp.zeros(n_bins + 1, dtype=dtype).at[bin_safe].add(w_mode * k_flat)[:n_bins]
    denom = jnp.where(n_modes > 0, n_modes, 1.0)
    k_eff = k_sum / denom

    pk_list = []
    for ell in ells:
        leg = _legendre(ell, mu)
        val = (2 * ell + 1) * p_flat * leg
        p_sum = jnp.zeros(n_bins + 1, dtype=dtype).at[bin_safe].add(w_mode * val)[:n_bins]
        pk_list.append(p_sum / denom)

    return k_eff, jnp.stack(pk_list, axis=0), n_modes


def measure_xi_multipoles(
    delta: jax.Array,
    box_size: float,
    s_edges: Sequence[float] | np.ndarray,
    *,
    los: str | Sequence[float] = "z",
    ells: Sequence[int] = (0, 2, 4),
    shot_noise: float | jax.Array = 0.0,
    compensate_cic: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Differentiable periodic-box 3D correlation multipoles `xi_ell(s)` via FFT.

    Computes the exact periodic 3D correlation function `xi(s) = IFFT(|delta_k|^2 / V - P_shot)`
    and bins it into radial shells weighted by `(2 ell + 1) L_ell(mu)`.
    Differentiable with respect to `delta` and `shot_noise`.
    """
    n = delta.shape[0]
    dtype = delta.dtype
    edges = np.asarray(s_edges, dtype=np.float64)
    n_bins = len(edges) - 1

    dk = jnp.fft.rfftn(delta)
    if compensate_cic:
        kx, ky, kz = nbody._wavevectors(n, box_size, dtype)
        cell = box_size / n
        wx = jnp.sinc(kx * cell / (2.0 * math.pi)) ** 2
        wy = jnp.sinc(ky * cell / (2.0 * math.pi)) ** 2
        wz = jnp.sinc(kz * cell / (2.0 * math.pi)) ** 2
        dk = dk / (wx * wy * wz)

    p3d_cell = (dk.real * dk.real + dk.imag * dk.imag) / (n**3)
    # Subtract shot noise P_shot / V_cell from Fourier power before inverse FFT.
    cell_vol = (box_size / n) ** 3
    p3d_cell = p3d_cell - jnp.asarray(shot_noise, dtype=dtype) / cell_vol
    p3d_cell = p3d_cell.at[0, 0, 0].set(0.0)
    xi3d = jnp.fft.irfftn(p3d_cell, s=delta.shape)

    # Signed periodic separation vector s in [-L/2, L/2).
    coords = np.fft.fftfreq(n, 1.0 / n) * (box_size / n)
    sx = jnp.asarray(coords, dtype=dtype)[:, None, None]
    sy = jnp.asarray(coords, dtype=dtype)[None, :, None]
    sz = jnp.asarray(coords, dtype=dtype)[None, None, :]
    n_hat = _los_unit_vector_np(los)
    s_par = n_hat[0] * sx + n_hat[1] * sy + n_hat[2] * sz
    ss = jnp.sqrt(sx**2 + sy**2 + sz**2)
    mu = jnp.where(ss > 0, s_par / jnp.where(ss > 0, ss, 1.0), 0.0).ravel()
    s_flat = ss.ravel()
    xi_flat = xi3d.ravel()

    bin_idx = jnp.searchsorted(jnp.asarray(edges, dtype=dtype), s_flat, side="right") - 1
    valid = (s_flat > 0) & (bin_idx >= 0) & (bin_idx < n_bins)
    bin_safe = jnp.where(valid, bin_idx, n_bins)
    w_cell = valid.astype(dtype)

    n_pairs = jnp.zeros(n_bins + 1, dtype=dtype).at[bin_safe].add(w_cell)[:n_bins]
    s_sum = jnp.zeros(n_bins + 1, dtype=dtype).at[bin_safe].add(w_cell * s_flat)[:n_bins]
    denom = jnp.where(n_pairs > 0, n_pairs, 1.0)
    s_eff = s_sum / denom

    xi_list = []
    for ell in ells:
        leg = _legendre(ell, mu)
        val = (2 * ell + 1) * xi_flat * leg
        x_sum = jnp.zeros(n_bins + 1, dtype=dtype).at[bin_safe].add(w_cell * val)[:n_bins]
        xi_list.append(x_sum / denom)

    return s_eff, jnp.stack(xi_list, axis=0), n_pairs


def kaiser_pk_multipoles(
    k: jax.Array,
    pk_lin: jax.Array,
    b1: float | jax.Array,
    f: float | jax.Array,
    *,
    ells: Sequence[int] = (0, 2, 4),
    sigma_fog: float | jax.Array = 0.0,
    sigma_z_chi: float | jax.Array = 0.0,
    f_cat: float | jax.Array = 0.0,
    sigma_cat_chi: float | jax.Array = 0.0,
) -> jax.Array:
    """Analytic Kaiser (+ FoG + photo-z smearing & catastrophic outlier dilution) `P_ell(k)`.

    Uses the radial photo-z smearing kernel

        W_z(k_par) = (1 - f_cat) exp(-0.5 (k_par sigma_z_chi)^2)
                     + f_cat exp(-0.5 (k_par sigma_cat_chi)^2)

    so `P_obs(k, mu) = (b1 + f mu^2)^2 exp(-(k mu sigma_fog)^2) W_z(k mu)^2 P_lin(k)`,
    integrated by 32-point Gauss-Legendre quadrature (accurate even in the strong
    `sigma_NMAD ~ 0.01` damping regime). Differentiable with respect to all parameters.
    """
    k_arr = jnp.asarray(k)
    pk_arr = jnp.asarray(pk_lin, dtype=k_arr.dtype)
    dtype = k_arr.dtype
    b1_a = jnp.asarray(b1, dtype=dtype)
    f_a = jnp.asarray(f, dtype=dtype)
    sig_fog2 = jnp.asarray(sigma_fog, dtype=dtype) ** 2
    sig_z2 = jnp.asarray(sigma_z_chi, dtype=dtype) ** 2
    sig_cat2 = jnp.asarray(sigma_cat_chi, dtype=dtype) ** 2
    fc = jnp.asarray(f_cat, dtype=dtype)

    mu_nodes, mu_w = np.polynomial.legendre.leggauss(32)
    mu = jnp.asarray(mu_nodes, dtype=dtype)[None, :]
    w = jnp.asarray(mu_w, dtype=dtype)[None, :]

    kpar2 = (k_arr[:, None] * mu) ** 2
    kaiser = (b1_a + f_a * (mu**2)) ** 2
    fog_damp = jnp.exp(-kpar2 * sig_fog2)
    w_z = (1.0 - fc) * jnp.exp(-0.5 * kpar2 * sig_z2) + fc * jnp.exp(-0.5 * kpar2 * sig_cat2)
    integrand = kaiser * fog_damp * (w_z * w_z)

    out = []
    for ell in ells:
        leg = _legendre(ell, mu)
        coeff = 0.5 * (2 * ell + 1) * jnp.sum(w * integrand * leg, axis=-1)
        out.append(coeff * pk_arr)
    return jnp.stack(out, axis=0)


def fit_kaiser_fsigma8(
    k_eff: np.ndarray | jax.Array,
    pk_ells: np.ndarray | jax.Array,
    pk_lin_at_k: np.ndarray | jax.Array,
    sigma8_z: float,
    *,
    pk_err: np.ndarray | jax.Array | None = None,
    ells: Sequence[int] = (0, 2),
    k_min: float = 0.0,
    k_max: float = 0.12,
    fit_fog: bool = False,
    sigma_z_chi: float = 0.0,
    f_cat: float = 0.0,
    sigma_cat_chi: float = 0.0,
) -> dict[str, float]:
    """Fit Kaiser (+ optional FoG damping and known photo-z kernel) to recover `(b1 * sigma8, f * sigma8)`.

    Uses SciPy nonlinear least squares on `k_min <= k_eff <= k_max`. Returns a
    dictionary with `b1`, `f`, `b1_sigma8`, `f_sigma8`, `sigma_fog`, `chi2`,
    and `ndof`.
    """
    from scipy.optimize import least_squares

    k_np = np.asarray(k_eff, dtype=np.float64)
    p_np = np.asarray(pk_ells, dtype=np.float64)
    plin_np = np.asarray(pk_lin_at_k, dtype=np.float64)

    sel = (k_np >= k_min) & (k_np <= k_max) & np.isfinite(k_np) & (k_np > 0)
    k_use = k_np[sel]
    p_use = p_np[: len(ells), sel]
    plin_use = plin_np[sel]
    if pk_err is None:
        err_use = np.maximum(0.05 * np.abs(p_use[0])[None, :], 1.0)
        err_use = np.broadcast_to(err_use, p_use.shape)
    else:
        err_use = np.asarray(pk_err, dtype=np.float64)[: len(ells), sel]

    def residuals(theta):
        b1_val, f_val = theta[0], theta[1]
        sig_val = theta[2] if fit_fog else 0.0
        model = np.asarray(
            kaiser_pk_multipoles(
                jnp.asarray(k_use),
                jnp.asarray(plin_use),
                b1_val,
                f_val,
                ells=ells,
                sigma_fog=sig_val,
                sigma_z_chi=sigma_z_chi,
                f_cat=f_cat,
                sigma_cat_chi=sigma_cat_chi,
            )
        )
        return ((p_use - model) / err_use).ravel()

    x0 = [1.5, 0.7, 3.0] if fit_fog else [1.5, 0.7]
    bounds = ([0.1, 0.0, 0.0], [10.0, 3.0, 30.0]) if fit_fog else ([0.1, 0.0], [10.0, 3.0])
    res = least_squares(residuals, x0=x0, bounds=bounds)
    b1_hat = float(res.x[0])
    f_hat = float(res.x[1])
    sig_hat = float(res.x[2]) if fit_fog else 0.0
    chi2 = float(np.sum(res.fun**2))
    ndof = int(res.fun.size - len(res.x))
    return {
        "b1": b1_hat,
        "f": f_hat,
        "b1_sigma8": b1_hat * float(sigma8_z),
        "f_sigma8": f_hat * float(sigma8_z),
        "sigma_fog": sig_hat,
        "chi2": chi2,
        "ndof": ndof,
    }
