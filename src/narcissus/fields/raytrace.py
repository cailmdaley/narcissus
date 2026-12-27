"""Multi-plane ray tracing through matter shells on the sphere, and lensing deflection of positions.

`raytrace` follows light rays backwards from the observer through a stack of matter
shells treated as thin lens planes, deflecting each ray at each plane by the angular
gradient of that plane's lensing potential and propagating the distortion matrix
`A = d(beta) / d(theta)` with the plane's tidal field. It returns convergence, shear,
rotation and the unlensed (source) position of every ray at each source distance:
the lensing fields beyond the Born approximation, including lens-lens coupling,
the Born correction and field rotation.

Fields are evaluated at the exact (off-grid) ray positions with
`ducc0.sht.synthesis_general`. Ray positions are unit vectors and the distortion
matrix is carried in a frame parallel-transported along each ray, so the poles and
the `phi = 0` meridian need no special handling and no spurious rotation is
introduced. Everything is differentiable with respect to the shells, the plane
weights and the ray positions.

`deflect` and `lens_positions` apply the deflection of a single convergence field:
`deflect` maps observed positions to source positions, and `lens_positions`
inverts that map to place sources drawn at their true positions where an observer
sees them.

Conventions: positions are ICRS `(ra, dec)` in degrees; shear components follow
`lensing.kappa_to_shear` (HEALPix spin-2 convention). With `Psi` the matrix of
covariant second derivatives of the lensing potential in the local
`(e_theta, e_phi)` basis, the distortion matrix is

    A = I - Psi = [[1 - kappa + gamma1, gamma2 - omega],
                   [gamma2 + omega,     1 - kappa - gamma1]],

so `gamma` has the sign `lensing.kappa_to_shear` gives a Born convergence map.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from . import lensing, sht

__all__ = [
    "RayTraceResult",
    "lens_plane_weights",
    "raytrace",
    "deflect",
    "lens_positions",
]


class RayTraceResult(NamedTuple):
    """Lensing fields of each ray at each source distance, shape `(M, N)` for `M` sources and `N` rays.

    Attributes
    ----------
    kappa, gamma1, gamma2, omega
        Convergence, shear (HEALPix convention, as `lensing.kappa_to_shear`) and
        field rotation from the ray-traced distortion matrix.
    ra, dec
        Source (unlensed) position of each ray in degrees.
    """

    kappa: jax.Array
    gamma1: jax.Array
    gamma2: jax.Array
    omega: jax.Array
    ra: jax.Array | None
    dec: jax.Array | None


def lens_plane_weights(
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
) -> jax.Array:
    """Convergence per unit overdensity of each lens plane, `(S,)`.

    A plane at `chi_k` holding the overdensity `delta_k` of a shell of effective
    width `w_lens_k / E_k` (in `c / H0`) has surface convergence
    `kappa_k = 1.5 * omega_m0 * chi_k * (1 + z_k) * w_lens_k / E_k * delta_k`;
    its lensing potential `psi_k` solves `laplacian(psi_k) = 2 * kappa_k`. A source
    at `chi_s` behind a single plane sees `kappa_k * D(chi_k, chi_s) / D(chi_s)`,
    so in the Born limit these weights reproduce `lensing.born_weights(...,
    quadrature=False)`. Arguments are as in `lensing.born_lensing`. Differentiable.
    """
    z_eff = jnp.asarray(z_eff)
    dtype = z_eff.dtype
    return (
        1.5
        * jnp.asarray(omega_m0, dtype=dtype)
        * jnp.asarray(chi, dtype=dtype)
        * (1.0 + z_eff)
        * jnp.asarray(w_lens, dtype=dtype)
        / jnp.asarray(h_over_h0, dtype=dtype)
    )


# @sc [decision:lightcone_engine.lensing_transport]
def raytrace(
    delta_shells,
    z_eff: ArrayLike,
    w_lens: ArrayLike,
    chi: ArrayLike,
    h_over_h0: ArrayLike,
    omega_m0: ArrayLike,
    chi_sources: ArrayLike,
    *,
    ra: ArrayLike | None = None,
    dec: ArrayLike | None = None,
    nside: int | None = None,
    lmax: int | None = None,
    nz_weights: ArrayLike | None = None,
    omega_k0: ArrayLike = 0.0,
    deflect_rays: bool = True,
    epsilon: float | None = None,
    nthreads: int = 1,
) -> RayTraceResult:
    """Trace rays through matter shells and return the lensing fields at each source distance.

    Each shell is a thin lens plane at its distance `chi_k`. A ray seen at `theta`
    reaches plane `k + 1` at

        beta_{k+1} = (1 - eta_k) beta_{k-1} + eta_k beta_k - xi_k alpha_k(beta_k),

    with `eta_k = D_k D_{k-1,k+1} / (D_{k+1} D_{k-1,k})`, `xi_k = D_{k,k+1} / D_{k+1}`,
    `D` transverse comoving distances and `alpha_k = grad(psi_k)` the deflection of
    plane `k` (`lens_plane_weights`). On the sphere the linear combination is taken
    in the tangent plane at `beta_k` (logarithmic and exponential maps). The
    distortion matrix obeys the same recurrence with `alpha_k` replaced by
    `Psi_k(beta_k) A_k`, carried in a frame parallel-transported along the ray.

    Differentiable with respect to the shells, `omega_m0` and the ray positions;
    reverse mode keeps the ray state of every plane (one checkpoint per plane).

    Parameters
    ----------
    delta_shells
        Matter overdensity of each plane, HEALPix `(S, npix)` or Gauss-Legendre
        `(S, ntheta, nphi)`; anything indexable along its first axis (a NumPy
        memmap streams one shell at a time).
    z_eff, w_lens, chi, h_over_h0, omega_m0
        Shell effective redshifts, lensing weights, distances `D_M / D_H`, Hubble
        rates `H / H0` and `Omega_m0`, as in `lensing.born_lensing`. Planes must be
        ordered by increasing `chi`.
    chi_sources
        Source distances `(M,)` in `D_M / D_H`, in any order. `chi` and `chi_sources`
        must be concrete (NumPy or concrete JAX arrays): they set the order in which
        planes and sources are met. Gradients flow through `omega_m0`, the plane
        weights, the shells and the ray positions, not through the distances.
    ra, dec
        Observed ray positions `(N,)` in degrees. Default: the centres of the HEALPix
        pixels at `nside`.
    nside
        HEALPix resolution of the default rays (default: that of HEALPix shells).
    lmax
        Band limit of the plane potentials (default: `3 * nside - 1` for HEALPix
        shells, `ntheta - 1` for GL shells).
    nz_weights
        Source-bin weights `(B, M)` over `chi_sources`, normalised to sum to one along
        the last axis as in `lensing.born_lensing`: the fields are then the `B` bin
        averages at fixed observed position, and no source positions are returned.
    omega_k0
        Curvature density parameter.
    deflect_rays
        If `False`, every plane is evaluated along the undeflected direction while the
        distortion matrix is still propagated. Use it for shells already stored in the
        image frame (the density each observed ray met, as in the published Takahashi
        et al. 2017 shells), where deflecting the rays again would apply the remapping
        twice; on true-frame shells it isolates lens-lens coupling.
    epsilon, nthreads
        Accuracy of the off-grid synthesis (default `1e-10` in `float64`, `1e-5`
        in `float32` shells) and `ducc0` threads.

    Returns
    -------
    RayTraceResult
        `kappa`, `gamma1`, `gamma2`, `omega` and source positions `ra`, `dec`, each
        `(M, N)` (or `(B, N)` with `nz_weights`, then `ra = dec = None`) in the dtype
        of the shells; rays are traced in `float64`. Sources in front of the first
        plane are unlensed.
    """
    n_shells = len(delta_shells)
    first = jnp.asarray(delta_shells[0])
    map_dtype = first.dtype
    if first.ndim == 1:
        shell_nside = sht.npix2nside(first.shape[0])
        lmax = 3 * shell_nside - 1 if lmax is None else int(lmax)
        nside = shell_nside if nside is None else int(nside)
    else:
        lmax = first.shape[0] - 1 if lmax is None else int(lmax)
    if ra is None:
        theta, phi = _healpix_centres(nside)
    else:
        theta = jnp.deg2rad(90.0 - jnp.asarray(dec, dtype=jnp.float64))
        phi = jnp.deg2rad(jnp.asarray(ra, dtype=jnp.float64))
    eps = sht._default_epsilon(map_dtype, epsilon)

    weights = lens_plane_weights(z_eff, w_lens, chi, h_over_h0, omega_m0)
    chi_np = np.asarray(chi, dtype=np.float64)
    chi_src_np = np.asarray(chi_sources, dtype=np.float64)
    chi = jnp.asarray(chi_np, dtype=weights.dtype)
    ok0 = jnp.asarray(omega_k0, dtype=weights.dtype)
    last_plane = np.searchsorted(chi_np, chi_src_np, side="left") - 1  # last plane in front of each source

    n0 = _unit_vector(theta, phi)
    e_theta0, _ = _local_basis(n0)
    eye = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), n0.shape[:1] + (2, 2))
    if nz_weights is None:
        fields = [jnp.zeros((4,) + n0.shape[:1], dtype=map_dtype)] * chi_src_np.size
        positions = [jnp.array(n0, dtype=map_dtype, copy=True)] * chi_src_np.size
    else:
        nw = jnp.asarray(nz_weights, dtype=map_dtype)
        nw = nw / jnp.sum(nw, axis=-1, keepdims=True)
        binned = jnp.zeros((nw.shape[0], 4) + n0.shape[:1], dtype=map_dtype)
    state = tuple(jnp.array(x, copy=True) for x in (n0, n0, e_theta0, eye, eye))
    for k in range(n_shells):
        chi_prev = jnp.zeros((), dtype=chi.dtype) if k == 0 else chi[k - 1]
        record = np.flatnonzero(last_plane == k)
        targets = chi_src_np[record] if k == n_shells - 1 else np.append(chi_src_np[record], chi_np[k + 1])
        alm = weights[k].astype(map_dtype) * lensing.kappa_to_alm(
            jnp.asarray(delta_shells[k]), lmax=lmax, nthreads=nthreads
        )
        # Outside autodiff and tracing the ray state is updated in place; under them it must survive.
        traced = any(isinstance(x, jax.core.Tracer) for x in (alm, *state))
        state, rec_fields, rec_n = (_plane_step if traced else _plane_step_in_place)(
            state, alm, chi_prev, chi[k], jnp.asarray(targets, dtype=chi.dtype), ok0,
            lmax, eps, int(nthreads), bool(deflect_rays), k < n_shells - 1,
        )
        state = (state[1], state[0], state[2], state[4], state[3])
        for i, m in enumerate(record):
            if nz_weights is None:
                fields[m] = rec_fields[i].astype(map_dtype)
                positions[m] = rec_n[i].astype(map_dtype)
            else:
                binned = binned + nw[:, m, None, None] * rec_fields[i].astype(map_dtype)

    if nz_weights is None:
        out = jnp.stack(fields)
        theta_s, phi_s = _angles(jnp.stack(positions))
        ra_s, dec_s = jnp.rad2deg(phi_s), 90.0 - jnp.rad2deg(theta_s)
    else:
        out = binned
        ra_s = dec_s = None
    return RayTraceResult(
        kappa=out[:, 0], gamma1=out[:, 1], gamma2=out[:, 2], omega=out[:, 3], ra=ra_s, dec=dec_s
    )


def deflect(
    ra: ArrayLike,
    dec: ArrayLike,
    kappa_alm: ArrayLike,
    *,
    lmax: int | None = None,
    epsilon: float | None = None,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Source positions `beta = theta - grad(psi)` of observed positions `(ra, dec)` in degrees.

    `psi` is the lensing potential of the convergence `kappa_alm` (`(nalm,)`, e.g. a
    Born source plane from `lensing.born_lensing` and `lensing.kappa_to_alm`), with
    `laplacian(psi) = 2 kappa`; the displacement follows the great circle along
    `-grad(psi)`. Differentiable with respect to `kappa_alm` and the positions.
    """
    kappa_alm = jnp.asarray(kappa_alm)
    lmax = sht.alm_size_to_lmax(kappa_alm.shape[-1]) if lmax is None else int(lmax)
    eps = sht._default_epsilon(sht._real_dtype(kappa_alm.dtype), epsilon)
    n = _unit_vector(jnp.deg2rad(90.0 - jnp.asarray(dec, dtype=jnp.float64)),
                     jnp.deg2rad(jnp.asarray(ra, dtype=jnp.float64)))
    alpha = _deflection(kappa_alm, n, lmax, eps, nthreads)
    theta_s, phi_s = _angles(_exp_map(n, -alpha))
    return jnp.rad2deg(phi_s), 90.0 - jnp.rad2deg(theta_s)


# @sc [decision:lightcone_engine.lensing_transport]
def lens_positions(
    ra: ArrayLike,
    dec: ArrayLike,
    kappa_alm: ArrayLike,
    *,
    n_iter: int = 4,
    lmax: int | None = None,
    epsilon: float | None = None,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Observed positions `theta` of sources at true positions `(ra, dec)`: the inverse of `deflect`.

    Solves `theta = beta + grad(psi)(theta)` by fixed-point iteration from
    `theta = beta`; each iteration shrinks the error by about the convergence and
    shear (`|kappa|, |gamma| << 1` in the weak-lensing regime), so `n_iter = 4`
    leaves residuals far below the deflection's own accuracy. Positions are in
    degrees; differentiable with respect to `kappa_alm` and the positions.
    """
    kappa_alm = jnp.asarray(kappa_alm)
    lmax = sht.alm_size_to_lmax(kappa_alm.shape[-1]) if lmax is None else int(lmax)
    eps = sht._default_epsilon(sht._real_dtype(kappa_alm.dtype), epsilon)
    beta = _unit_vector(jnp.deg2rad(90.0 - jnp.asarray(dec, dtype=jnp.float64)),
                        jnp.deg2rad(jnp.asarray(ra, dtype=jnp.float64)))
    n = beta
    for _ in range(int(n_iter)):
        alpha = _deflection(kappa_alm, n, lmax, eps, nthreads)
        n = _exp_map(beta, _transport(alpha, n, beta))
    theta, phi = _angles(n)
    return jnp.rad2deg(phi), 90.0 - jnp.rad2deg(theta)


# ---------------------------------------------------------------------------
# One lens plane
# ---------------------------------------------------------------------------


def _plane_step_impl(state, alm, chi_prev, chi_k, targets, ok0, lmax, epsilon, nthreads, deflect_rays, advance_rays):
    """Deflect every ray at plane `k` and carry it to each distance in `targets`.

    The last target is the next plane when `advance_rays`; the others are sources behind
    plane `k` and in front of the next one, whose lensing fields `(m, 4, N)` and positions
    `(m, N, 3)` are returned.
    """
    n_prev, n_cur, e1, a_prev, a_cur = state
    alpha_l, (kappa, g1, g2) = _plane_fields(alm, n_cur, lmax, epsilon, nthreads, deflect_rays)
    h00, h01, h11 = kappa + g1, g2, kappa - g1  # tidal matrix in the local (e_theta, e_phi) basis
    if deflect_rays:
        e_theta, e_phi = _local_basis(n_cur)
        c = jnp.sum(e1 * e_theta, axis=-1)  # transported frame (e1, n x e1) = local basis rotated by (c, s)
        s = jnp.sum(e1 * e_phi, axis=-1)
        h00, h01, h11 = (c * c * h00 + 2.0 * c * s * h01 + s * s * h11,
                         c * s * (h11 - h00) + (c * c - s * s) * h01,
                         s * s * h00 - 2.0 * c * s * h01 + c * c * h11)
        alpha3 = alpha_l[0][:, None] * e_theta + alpha_l[1][:, None] * e_phi
        back = _log_map(n_cur, n_prev)
    d_k = _transverse(jnp.zeros_like(chi_k), chi_k, ok0)
    d_prev_k = _transverse(chi_prev, chi_k, ok0)
    out_dtype = sht._real_dtype(alm.dtype)

    def advance(chi_to):
        d_to = _transverse(jnp.zeros_like(chi_k), chi_to, ok0)
        eta = d_k * _transverse(chi_prev, chi_to, ok0) / (d_to * d_prev_k)
        xi = _transverse(chi_k, chi_to, ok0) / d_to
        h = jnp.stack([jnp.stack([h00, h01], -1), jnp.stack([h01, h11], -1)], -2)
        a_to = (1.0 - eta) * a_prev + eta * a_cur - xi * (h[..., :, :, None] * a_cur[..., None, :, :]).sum(-2)
        n_to = _exp_map(n_cur, (1.0 - eta) * back - xi * alpha3) if deflect_rays else n_cur
        return n_to, a_to

    n_src = targets.shape[0] - int(advance_rays)
    rec_fields, rec_n = [], []
    for m in range(n_src):
        n_m, a_m = advance(targets[m])
        rec_fields.append(_lensing_fields(a_m).astype(out_dtype))
        rec_n.append(n_m.astype(out_dtype))
    if advance_rays:
        n_next, a_next = advance(targets[-1])
        e1_next = _transport(e1, n_cur, n_next) if deflect_rays else e1
        state = (n_next, n_cur, e1_next, a_next, a_cur)  # the next plane overwrites the previous one
    return state, rec_fields, rec_n


_plane_step = jax.jit(
    jax.checkpoint(_plane_step_impl, static_argnums=(6, 7, 8, 9, 10)), static_argnums=(6, 7, 8, 9, 10)
)
_plane_step_in_place = jax.jit(_plane_step_impl, static_argnums=(6, 7, 8, 9, 10), donate_argnums=(0,))


def _lensing_fields(a):
    """`(kappa, gamma1, gamma2, omega)` `(4, N)` from distortion matrices `(N, 2, 2)`; see the module docstring."""
    return jnp.stack([
        1.0 - 0.5 * (a[:, 0, 0] + a[:, 1, 1]),
        0.5 * (a[:, 0, 0] - a[:, 1, 1]),
        0.5 * (a[:, 0, 1] + a[:, 1, 0]),
        0.5 * (a[:, 1, 0] - a[:, 0, 1]),
    ])


def _transverse(x1, x2, ok0):
    """Transverse comoving distance between distances `x1 < x2` (`D_M / D_H`)."""
    return lensing._transverse_distance_between(x1, x2, ok0)


# @sc [decision:spin2_convention,decision:lightcone_engine.lensing_transport,label:coupling] raytrace-tidal-hessian-sign
# Tidal Hessian Psi uses +sqrt(...) inverted by A = I - Psi so raytraced (gamma1, gamma2) match lensing.kappa_to_shear in the Born limit.
def _plane_fields(alm, n, lmax, epsilon, nthreads, with_deflection=True):
    """Deflection `(2, N)` (or `None`) and `(kappa, gamma1, gamma2)` of a plane's tidal field at unit vectors `n`.

    Components are in the local `(e_theta, e_phi)` basis; `gamma` here is the traceless part
    of the Hessian of the potential, the opposite sign to `lensing.kappa_to_shear`.
    """
    ell = jnp.asarray(sht.alm_ell_m(lmax)[0], dtype=sht._real_dtype(alm.dtype))
    ell_safe = jnp.maximum(ell, 1.0)
    shear_g = jnp.where(ell >= 2, jnp.sqrt((ell_safe + 2.0) * (ell_safe - 1.0) / (ell_safe * (ell_safe + 1.0))), 0.0) * alm
    zeros = jnp.zeros_like(alm)
    loc = _loc(n)
    alpha = None
    if with_deflection:
        alpha_g = jnp.where(ell >= 1, -2.0 / jnp.sqrt(ell_safe * (ell_safe + 1.0)), 0.0) * alm
        alpha = _field(jnp.stack([alpha_g, zeros]), loc, 1, lmax, epsilon, nthreads)
    kappa = _field(alm[None], loc, 0, lmax, epsilon, nthreads)[0]
    g1, g2 = _field(jnp.stack([shear_g, zeros]), loc, 2, lmax, epsilon, nthreads)
    return alpha, (kappa, g1, g2)


def _deflection(kappa_alm, n, lmax, epsilon, nthreads):
    """Deflection `grad(psi)` of a convergence field at unit vectors `n`, as 3-vectors `(N, 3)`."""
    ell = jnp.asarray(sht.alm_ell_m(lmax)[0], dtype=sht._real_dtype(kappa_alm.dtype))
    ell_safe = jnp.maximum(ell, 1.0)
    g = jnp.where(ell >= 1, -2.0 / jnp.sqrt(ell_safe * (ell_safe + 1.0)), 0.0) * kappa_alm
    a_t, a_p = _field(jnp.stack([g, jnp.zeros_like(g)]), _loc(n), 1, lmax, epsilon, nthreads)
    e_theta, e_phi = _local_basis(n)
    return a_t[:, None].astype(jnp.float64) * e_theta + a_p[:, None].astype(jnp.float64) * e_phi


# ---------------------------------------------------------------------------
# Off-grid spin-s synthesis, differentiable in the positions
# ---------------------------------------------------------------------------


def _synth(alm2, loc, spin, lmax, epsilon, nthreads):
    (values,) = sht._general_sht_prim(
        loc, alm2, lmax=int(lmax), spin=int(spin), epsilon=float(epsilon), nthreads=int(nthreads)
    )
    return values


@partial(jax.custom_jvp, nondiff_argnums=(2, 3, 4, 5))
def _field(alm2, loc, spin, lmax, epsilon, nthreads):
    """Components `(ncomp, N)` of the spin-`spin` field with `ducc0` coefficients `alm2` at `loc` `(N, 2)`.

    `alm2` is `(1, nalm)` for `spin = 0` and `[G, C]` `(2, nalm)` otherwise.
    """
    return _synth(alm2, loc, spin, lmax, epsilon, nthreads)


@partial(_field.defjvp, symbolic_zeros=True)
def _field_jvp(spin, lmax, epsilon, nthreads, primals, tangents):
    alm2, loc = primals
    d_alm, d_loc = tangents
    out = _field(alm2, loc, spin, lmax, epsilon, nthreads)
    d_out = jnp.zeros_like(out)
    if not isinstance(d_alm, jax.custom_derivatives.SymbolicZero):
        d_out = d_out + _synth(d_alm, loc, spin, lmax, epsilon, nthreads)
    if not isinstance(d_loc, jax.custom_derivatives.SymbolicZero):
        d_theta, d_phi = _field_gradient(alm2, loc, spin, lmax, epsilon, nthreads, out)
        d_out = d_out + (d_theta * d_loc[:, 0] + d_phi * d_loc[:, 1]).astype(out.dtype)
    return out, d_out


def _field_gradient(alm2, loc, spin, lmax, epsilon, nthreads, values):
    """Coordinate derivatives `(d/dtheta, d/dphi)` of each component, each `(ncomp, N)`.

    With `F = Q + iU` and the spin raising and lowering operators `edth`, `edth_bar`,
    `dF/dtheta = -(edth F + edth_bar F) / 2` and
    `dF/dphi = i sin(theta) (edth F - edth_bar F) / 2 - i s cos(theta) F`.
    """
    ell = jnp.asarray(sht.alm_ell_m(lmax)[0], dtype=sht._real_dtype(alm2.dtype))
    theta = loc[:, 0]
    if spin == 0:
        grad = _field(jnp.stack([jnp.sqrt(ell * (ell + 1.0)) * alm2[0], jnp.zeros_like(alm2[0])]),
                      loc, 1, lmax, epsilon, nthreads)
        return grad[0][None], (jnp.sin(theta) * grad[1])[None]
    up = _field(alm2 * jnp.sqrt(jnp.maximum((ell - spin) * (ell + spin + 1.0), 0.0)), loc, spin + 1, lmax, epsilon, nthreads)
    low_fac = jnp.sqrt(jnp.maximum((ell + spin) * (ell - spin + 1.0), 0.0))
    if spin == 1:
        down = jnp.concatenate([
            _field((alm2[0] * low_fac)[None], loc, 0, lmax, epsilon, nthreads),
            _field((alm2[1] * low_fac)[None], loc, 0, lmax, epsilon, nthreads),
        ])
    else:
        down = _field(-alm2 * low_fac, loc, spin - 1, lmax, epsilon, nthreads)
    f_up = up[0] + 1j * up[1]
    f_down = down[0] + 1j * down[1]
    f = values[0] + 1j * values[1]
    d_theta = -0.5 * (f_up + f_down)
    d_phi = 0.5j * jnp.sin(theta) * (f_up - f_down) - 1j * spin * jnp.cos(theta) * f
    return jnp.stack([d_theta.real, d_theta.imag]), jnp.stack([d_phi.real, d_phi.imag])


# ---------------------------------------------------------------------------
# Geometry on the unit sphere
# ---------------------------------------------------------------------------


def _healpix_centres(nside: int) -> tuple[jax.Array, jax.Array]:
    """Colatitude and longitude `(npix,)` of the HEALPix RING pixel centres."""
    base = ducc0.healpix.Healpix_Base(int(nside), "RING")
    ang = base.pix2ang(np.arange(12 * int(nside) ** 2, dtype=np.int64))
    return jnp.asarray(ang[:, 0]), jnp.asarray(ang[:, 1])


def _unit_vector(theta, phi):
    st = jnp.sin(theta)
    return jnp.stack([st * jnp.cos(phi), st * jnp.sin(phi), jnp.cos(theta)], axis=-1)


def _axis_distance(n):
    """Distance `rho` of `n` from the polar axis, and `(cos phi, sin phi)`; `phi = 0` at the poles."""
    x, y = n[..., 0], n[..., 1]
    pole = (x == 0.0) & (y == 0.0)
    safe = jnp.hypot(jnp.where(pole, 1.0, x), y)
    return jnp.where(pole, 0.0, safe), jnp.where(pole, 1.0, x / safe), jnp.where(pole, 0.0, y / safe)


def _angles(n):
    rho, cos_phi, sin_phi = _axis_distance(n)
    return jnp.arctan2(rho, n[..., 2]), jnp.mod(jnp.arctan2(sin_phi, cos_phi), 2.0 * np.pi)


def _loc(n):
    theta, phi = _angles(n)
    return jnp.stack([theta, phi], axis=-1)


def _local_basis(n):
    """Unit vectors `(e_theta, e_phi)` at positions `n` `(..., 3)`; at the poles, those of `phi = 0`."""
    rho, cos_phi, sin_phi = _axis_distance(n)
    e_theta = jnp.stack([cos_phi * n[..., 2], sin_phi * n[..., 2], -rho], axis=-1)
    e_phi = jnp.stack([-sin_phi, cos_phi, jnp.zeros_like(rho)], axis=-1)
    return e_theta, e_phi


def _norm(v):
    """Euclidean norm along the last axis with a finite gradient at zero."""
    sq = jnp.sum(v * v, axis=-1)
    safe = jnp.where(sq > 0.0, sq, 1.0)
    return jnp.where(sq > 0.0, jnp.sqrt(safe), 0.0)


def _exp_map(n, v):
    """Point reached from `n` along the great circle with initial tangent vector `v`."""
    r = _norm(v)
    r_safe = jnp.where(r > 0.0, r, 1.0)
    sinc = jnp.where(r > 0.0, jnp.sin(r_safe) / r_safe, 1.0 - r * r / 6.0)
    out = jnp.cos(r)[..., None] * n + sinc[..., None] * v
    return out / _norm(out)[..., None]


def _log_map(n, p):
    """Tangent vector at `n` pointing to `p` with length equal to their angular separation."""
    cos_d = jnp.sum(n * p, axis=-1)
    perp = p - cos_d[..., None] * n
    sin_d = _norm(perp)
    d = jnp.arctan2(sin_d, cos_d)
    sin_safe = jnp.where(sin_d > 0.0, sin_d, 1.0)
    fac = jnp.where(sin_d > 0.0, d / sin_safe, 1.0)
    return fac[..., None] * perp


def _transport(t, n1, n2):
    """Parallel-transport tangent vectors `t` from `n1` to `n2` along the great circle."""
    return t - (jnp.sum(t * n2, axis=-1) / (1.0 + jnp.sum(n1 * n2, axis=-1)))[..., None] * (n1 + n2)
