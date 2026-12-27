"""Tomographic angular power spectra: the theory data vector of 3x2pt and 6x2pt analyses.

A tracer is a description of an observed field in tomographic bins: galaxy number counts
(`NumberCounts`: linear and one-loop bias, residual shot noise, redshift-space distortions,
lensing magnification), cosmic shear (`WeakLensing`: with intrinsic alignments in the tidal
alignment and tidal torquing (TATT) model, of which nonlinear alignment (NLA) is the
linear part) and CMB lensing convergence (`CMBLensing`). `angular_cls` turns a list of
tracers into every auto- and cross-spectrum `C_ell^{ab}` for a cosmology and a matter
power spectrum `P(k, z)`; `correlation` turns spectra into the bin-averaged real-space
statistics `w(theta)`, `gamma_t(theta)` and `xi_+/-(theta)`, and `bandpower_windows` bins
them into band powers. `one_loop_pk` gives the one-loop perturbation-theory templates the
quadratic bias and alignment terms need.

Every field is a sum of terms `Delta_ell^a(k) = F(ell) int dchi K_a(chi) J_ell(k chi)`, where
`K_a` is a radial kernel per unit comoving distance, `J_ell` is `j_ell` (density),
`j_ell''` (redshift-space distortions) or `j_ell / x^2` (lensing and alignments, through the
Poisson equation), and `F(ell)` is `1`, `ell (ell + 1)` (convergence) or
`sqrt((ell + 2)! / (ell - 2)!)` (spin-2 shear), as in CCL (Chisari et al. 2019). Then

    C_ell^{ab} = (2 / pi) int dk k^2 P(k) Delta_ell^a(k) Delta_ell^b(k),

with unequal-time power taken as `sqrt(P(k, z_1) P(k, z_2))`. The Limber approximation
evaluates it for all multipoles with the full nonlinear `P(k, z)`; below `ell_limber` the
difference between the exact projection and Limber is added for a power spectrum whose time
dependence is separable, `P(k, z) = D(z)^2 P(k, z_a) / D(z_a)^2` with `z_a` the mean redshift
of each kernel, so the exact projection is a single FFTLog per term. Fang et al. (2020, the
FKEM scheme used by CCL) do this for the linear spectrum, which leaves errors of about 1% on
shells 0.025 wide in redshift.

The quadratic fields (galaxy bias `b2 delta^2 / 2 + bs s^2 / 2`; the alignment terms
`C1delta delta s_ij` and `C2 (s_ik s_kj - s^2 delta_ij / 3)`) correlate with the matter
and with each other through one-loop spectra that scale as `D(z)^4`, and the third-order
bias `b3nl` with the matter alone. They are added in the Limber approximation, as in CCL's
`EulerianPTCalculator`; the templates are computed from `P_lin(k, 0)` by the FAST-PT
algorithm (McEwen et al. 2016, Fang et al. 2017), written here in JAX, and
`sigma3_sq`. The `k^2` counterterm `bk2` of the same order is added with them.

Everything is a JAX function of the cosmology, the bias, magnification and alignment
parameters, and the redshift distributions, so `jax.grad` and `jax.jacfwd` differentiate
the full data vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import loggamma

from narcissus.cosmology.theory import C1_RHO_CRIT, C_KMS, Cosmology, growth_rate, hubble_e, linear_growth

__all__ = [
    "NumberCounts",
    "WeakLensing",
    "CMBLensing",
    "angular_cls",
    "one_loop_pk",
    "sigma3_sq",
    "coevolution_bias",
    "shift_stretch_nz",
    "correlation",
    "bandpower_windows",
]

PkFn = Callable[[Cosmology, jax.Array, jax.Array], jax.Array]

# Redshift of the CMB last-scattering surface
# @sc [decision:theory_and_spectra.tomographic_spectra_projection]
Z_CMB = 1089.9

# Bessel-derivative type and multipole factor of each kernel family
_DER = {"density": 0, "rsd": 2, "convergence": -1, "shear": -1}
# Kernel families that trace cold dark matter and baryons rather than all matter
_CB = ("density", "rsd")
# Higher-order fields, each with the kernel family whose multipole factor it carries: the
# galaxy bias terms delta^2 / 2, s^2 / 2, the third-order tidal field and k^2 delta, and the
# alignment terms delta s_ij and the tidal torque s_ik s_kj - s^2 delta_ij / 3
_ONE_LOOP = {
    "delta2": "density", "s2": "density", "third": "density", "k2_delta": "density",
    "delta_s": "shear", "torque": "shear",
}
# One-loop spectrum of each pair of fields ("matter" is the linear part of every tracer),
# as (template, factor): the templates of `one_loop_pk`, which grow as D^4, and
# "k2_lin" = k^2 P_lin, which grows as D^2
_ONE_LOOP_PAIRS = {
    ("matter", "third"): ("sigma3", 1.0),
    ("matter", "k2_delta"): ("k2_lin", 1.0),
    ("matter", "delta2"): ("d1d2", 0.5),
    ("matter", "s2"): ("d1s2", 0.5),
    ("delta2", "delta2"): ("d2d2", 0.25),
    ("delta2", "s2"): ("d2s2", 0.25),
    ("s2", "s2"): ("s2s2", 0.25),
    ("matter", "delta_s"): ("delta_cdelta", 1.0),
    ("matter", "torque"): ("delta_c2", 1.0),
    ("delta_s", "delta_s"): ("cdelta_cdelta", 1.0),
    ("torque", "torque"): ("c2_c2", 1.0),
    ("delta_s", "torque"): ("cdelta_c2", 1.0),
}
# Wavenumbers of the one-loop templates [Mpc^-1], CCL's EulerianPTCalculator grid
_PT_K = np.logspace(-4.0, 2.0, 120)
# FFTLog bias exponent per Bessel-derivative type: inside the Mellin strip of every ell >= 0
# (ell >= 1 for j_ell / x^2), with the transfer function decaying at both ends of the k grid
_NU = {0: 0.0, 2: 0.0, -1: -0.5}


# ---------------------------------------------------------------------------
# Tracers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NumberCounts:
    """Galaxy number counts in tomographic bins.

    The observed overdensity is the galaxy overdensity plus linear redshift-space distortions
    (Kaiser) and lensing magnification `(5 s - 2) kappa`. The galaxy overdensity is expanded
    in the matter overdensity `delta` and its tidal field `s_ij` (`s^2 = s_ij s_ij`) to the
    order of the one-loop power spectrum, so that

        P_gm = b P + b2 P_d1d2 / 2 + bs P_d1s2 / 2 + b3nl sigma_3^2 P_lin + bk2 k^2 P_lin
        P_gg = b^2 P + b b2 P_d1d2 + b bs P_d1s2 + b2^2 P_d2d2 / 4 + b2 bs P_d2s2 / 2
               + bs^2 P_s2s2 / 4 + 2 b b3nl sigma_3^2 P_lin + 2 b bk2 k^2 P_lin + p_shot

    with `P` the nonlinear matter power and the templates of `one_loop_pk`. These are the
    conventions of `fullshape` (`bk2 = c_gm / h^2` of `fullshape.eft.EFTParams`). In CCL's
    `PTNumberCountsTracer`, which normalises `b3nl` by FAST-PT's
    `sig3nl` and divides both terms by two, `b3nl` is 315/32 times and `bk2` twice the value here.

    The higher-order terms correlate with the linear alignment term `C1 s_ij` as with the
    matter (the linear tidal field is a linear function of `delta`), but not with the
    quadratic alignment terms; CCL neglects both.

    Parameters
    ----------
    z
        Redshift grid of `nz`, shape `(n_z,)`.
    nz
        Redshift distributions, shape `(n_bins, n_z)`; each is normalised to unit integral.
    bias
        Linear galaxy bias: scalar, per bin `(n_bins,)`, or `b(z)` on `z`, `(n_bins, n_z)`.
    b2
        Quadratic bias, in the same shapes as `bias`; `None` omits it.
    bs
        Tidal bias, in the same shapes as `bias`; `None` omits it.
        `coevolution_bias(b)` gives `(bs, b3nl)` for local Lagrangian bias,
        `-4/7 (b - 1)` and `32/315 (b - 1)`.
    b3nl
        Third-order nonlocal bias, in the same shapes as `bias`; `None` omits it.
    bk2
        Coefficient of the `k^2` counterterm (higher-derivative bias) in Mpc^2, in the same
        shapes as `bias`; negative values suppress small scales. `None` omits it.
    p_shot
        Residual shot noise in Mpc^3, in the same shapes as `bias`: the white-noise power
        left by halo exclusion, satellites and the renormalised `k -> 0` limit of the
        quadratic bias terms. The Poisson noise `1 / n` is not part of it, nor of the
        spectra. Bins are taken as parts of one sample, so two bins that overlap in redshift
        share it, with the mean of their values; separate `NumberCounts` do not.
        `None` omits it.
    magnification_slope
        Slope `s = d log10 N / dm` of the cumulative number counts at the flux limit, in the
        same shapes as `bias`; `None` omits magnification.
    rsd
        Include linear redshift-space distortions.
    """

    z: ArrayLike
    nz: ArrayLike
    bias: ArrayLike = 1.0
    b2: ArrayLike | None = None
    bs: ArrayLike | None = None
    b3nl: ArrayLike | None = None
    bk2: ArrayLike | None = None
    p_shot: ArrayLike | None = None
    magnification_slope: ArrayLike | None = None
    rsd: bool = field(default=False, metadata=dict(static=True))

    def _kernels(self, bg: _Background) -> dict[str, jax.Array]:
        n = _nz_on_grid(self.z, self.nz, bg.z)
        w = n * bg.h_over_c
        out = {"density": _on_grid(self.bias, self.z, bg.z, n.shape) * w}
        for name, value in (("delta2", self.b2), ("s2", self.bs), ("third", self.b3nl), ("k2_delta", self.bk2)):
            if value is not None:
                out[name] = _on_grid(value, self.z, bg.z, n.shape) * w
        if self.rsd:
            out["rsd"] = -bg.rate * w
        if self.magnification_slope is not None:
            s = _on_grid(self.magnification_slope, self.z, bg.z, n.shape)
            out["convergence"] = _lensing_efficiency((5.0 * s - 2.0) * n, bg)
        return out

    def _residual_shot_noise(self, bg: _Background, weights: jax.Array) -> jax.Array:
        """`int dchi / chi^2 K_a K_b (P_a + P_b) / 2` for white noise of power `p_shot`, `(n_bins, n_bins)`.

        White noise projects to the same value at every multipole, exactly.
        """
        w = _nz_on_grid(self.z, self.nz, bg.z) * bg.h_over_c
        half = jnp.einsum("az,bz,z->ab", 0.5 * _on_grid(self.p_shot, self.z, bg.z, w.shape) * w, w, weights)
        return half + half.T


# @sc [decision:theory_and_spectra.tomographic_spectra_projection]
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WeakLensing:
    """Cosmic shear (E-mode) in tomographic bins, with TATT intrinsic alignments.

    The intrinsic shear is `C1 s_ij + C1delta delta s_ij + C2 (s_ik s_kj - s^2 delta_ij / 3)`
    in the tidal field `s_ij` and overdensity `delta` of the matter (tidal alignment and
    tidal torquing, Blazek et al. 2019), with CCL's (`translate_IA_norm`, DES) amplitudes

        C1      = -A1      C1 rho_crit Omega_m / D(z)    ((1 + z) / (1 + z_pivot))^eta1
        C1delta = -A1delta C1 rho_crit Omega_m / D(z)    ((1 + z) / (1 + z_pivot))^eta1
        C2      = 5 A2     C1 rho_crit Omega_m / D(z)^2  ((1 + z) / (1 + z_pivot))^eta2

    (`C1 rho_crit` is `theory.C1_RHO_CRIT`; `D(0) = 1`). The linear term alone is the
    nonlinear-alignment (NLA) model of Bridle & King (2007), which uses the nonlinear
    matter power; the other two enter through one-loop spectra (`one_loop_pk`). A positive
    `A1` makes the galaxy-intrinsic cross-spectrum negative.

    Parameters
    ----------
    z
        Redshift grid of `nz`, shape `(n_z,)`.
    nz
        Redshift distributions, shape `(n_bins, n_z)`; each is normalised to unit integral.
    a1
        Tidal-alignment amplitude `A1`: scalar or per bin `(n_bins,)`; `None` omits it.
    a1delta
        Density-weighting amplitude `A1delta` (`b_TA A1` in DES's parametrisation), same
        shapes; `None` omits it.
    a2
        Tidal-torquing amplitude `A2`, same shapes; `None` omits it.
    eta1, eta2
        Power-law indices of the redshift dependence of the `A1`, `A1delta` and `A2` terms.
    z_pivot
        Pivot redshift of the redshift dependence.
    """

    z: ArrayLike
    nz: ArrayLike
    a1: ArrayLike | None = None
    a1delta: ArrayLike | None = None
    a2: ArrayLike | None = None
    eta1: ArrayLike = 0.0
    eta2: ArrayLike = 0.0
    z_pivot: ArrayLike = 0.62

    def _kernels(self, bg: _Background) -> dict[str, jax.Array]:
        n = _nz_on_grid(self.z, self.nz, bg.z)
        w = n * bg.h_over_c
        out = {"shear": _lensing_efficiency(n, bg)}
        if self.a1 is not None:
            out["shear"] = out["shear"] + self._amplitude(self.a1, self.eta1, 1, bg) * w
        if self.a1delta is not None:
            out["delta_s"] = self._amplitude(self.a1delta, self.eta1, 1, bg) * w
        if self.a2 is not None:
            out["torque"] = -5.0 * self._amplitude(self.a2, self.eta2, 2, bg) * w
        return out

    def _amplitude(self, a, eta, power: int, bg: _Background) -> jax.Array:
        """`-A C1 rho_crit Omega_m / D^power ((1 + z) / (1 + z_pivot))^eta` on the grid, `(n_bins | 1, n)`."""
        a, eta = (jnp.reshape(jnp.asarray(x), (-1, 1)) for x in (a, eta))
        evolution = ((1.0 + bg.z) / (1.0 + self.z_pivot)) ** eta
        return -a * evolution * C1_RHO_CRIT * bg.omega_m / bg.growth**power


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CMBLensing:
    """CMB lensing convergence, one field with source plane at `z_source`."""

    z_source: float = field(default=Z_CMB, metadata=dict(static=True))

    def _kernels(self, bg: _Background) -> dict[str, jax.Array]:
        chi_s = jnp.interp(np.log1p(self.z_source), np.log1p(bg.z), bg.chi)
        q = bg.lens * (1.0 + bg.z) * bg.chi * jnp.maximum(chi_s - bg.chi, 0.0) / chi_s
        return {"convergence": q[None, :]}


Tracer = NumberCounts | WeakLensing | CMBLensing


def _n_fields(tracer: Tracer) -> int:
    return 1 if isinstance(tracer, CMBLensing) else tracer.nz.shape[0]


# ---------------------------------------------------------------------------
# Background on the integration grid
# ---------------------------------------------------------------------------


class _Background(NamedTuple):
    z: np.ndarray  # (n,) integration grid
    chi: jax.Array  # (n,) comoving distance [Mpc]
    h_over_c: jax.Array  # (n,) H(z) / c [Mpc^-1]
    growth: jax.Array  # (n,) D(z), D(0) = 1
    rate: jax.Array  # (n,) f(z) = d ln D / d ln a
    weights: jax.Array  # (n,) trapezoid weights in chi [Mpc]
    lens: jax.Array  # 3/2 Omega_m (H0 / c)^2 [Mpc^-2]
    omega_m: jax.Array


def _z_grid(z_max: float, n_z: int, z_source: float | None) -> np.ndarray:
    """Integration grid: log-spaced below `z = 0.05`, uniform up to `z_max`, then uniform in
    `ln(1 + z)` up to `z_source` if that is higher.

    The log-spaced start resolves lensing kernels, which grow linearly in `chi`, where the
    Limber integrand of low multipoles peaks (a few tens of Mpc).
    """
    uniform = np.linspace(0.0, z_max, n_z)
    z = np.concatenate([[0.0], np.geomspace(1e-4, 0.05, 48)[:-1], uniform[uniform >= 0.05]])
    if z_source is None or z_source <= z_max:
        return z
    n_tail = max(int(math.ceil(np.log((1.0 + z_source) / (1.0 + z_max)) / 0.01)), 2)
    tail = np.geomspace(1.0 + z_max, 1.0 + z_source, n_tail + 1)[1:] - 1.0
    return np.concatenate([z, tail])


def _background(cosmo: Cosmology, z: np.ndarray) -> _Background:
    h_over_c = hubble_e(cosmo, jnp.asarray(z)) * (100.0 * cosmo.h / C_KMS)
    u = np.log1p(z)
    integrand = (1.0 + z) / h_over_c
    chi = jnp.concatenate(
        [jnp.zeros(1), jnp.cumsum(0.5 * np.diff(u) * (integrand[1:] + integrand[:-1]))]
    )
    dchi = jnp.diff(chi)
    weights = 0.5 * (jnp.concatenate([dchi, jnp.zeros(1)]) + jnp.concatenate([jnp.zeros(1), dchi]))
    lens = 1.5 * cosmo.omega_m * (100.0 * cosmo.h / C_KMS) ** 2
    return _Background(
        z=z,
        chi=chi,
        h_over_c=h_over_c,
        growth=linear_growth(cosmo, jnp.asarray(z)),
        rate=growth_rate(cosmo, jnp.asarray(z)),
        weights=weights,
        lens=lens,
        omega_m=jnp.asarray(cosmo.omega_m),
    )


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    dx = np.diff(x)
    return 0.5 * (np.concatenate([dx, [0.0]]) + np.concatenate([[0.0], dx]))


def _interp_cubic(x: ArrayLike, xp: ArrayLike, fp: ArrayLike) -> jax.Array:
    """Cubic Hermite interpolation of `fp(xp)` at `x` with three-point slopes; zero outside `xp`.

    Third-order accurate where linear interpolation is second-order (which biases the
    integral of a squared peaked kernel by about `(h / sigma)^2 / 8`); differentiable with
    respect to `x`, `xp` and `fp`.
    """
    xp, fp = jnp.asarray(xp), jnp.asarray(fp)
    h = jnp.diff(xp)
    d = jnp.diff(fp) / h
    slopes = jnp.concatenate([d[:1], (d[:-1] * h[1:] + d[1:] * h[:-1]) / (h[:-1] + h[1:]), d[-1:]])
    i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, xp.shape[0] - 2)
    t = (x - xp[i]) / h[i]
    y = (
        (1.0 + 2.0 * t) * (1.0 - t) ** 2 * fp[i]
        + t * (1.0 - t) ** 2 * h[i] * slopes[i]
        + t * t * (3.0 - 2.0 * t) * fp[i + 1]
        + t * t * (t - 1.0) * h[i] * slopes[i + 1]
    )
    return jnp.where((x >= xp[0]) & (x <= xp[-1]), y, 0.0)


def _nz_on_grid(z: ArrayLike, nz: ArrayLike, z_grid: np.ndarray) -> jax.Array:
    """Interpolate `(n_bins, n_z)` distributions onto `z_grid` and normalise each to unit integral."""
    n = jax.vmap(lambda row: _interp_cubic(z_grid, z, row))(jnp.atleast_2d(nz))
    return n / (n @ _trapezoid_weights(z_grid))[:, None]


def _on_grid(value, z: ArrayLike, z_grid: np.ndarray, shape: tuple[int, int]) -> jax.Array:
    """Broadcast a scalar, per-bin `(n_bins,)` or on-`z` `(n_bins, n_z)` parameter to `shape`."""
    value = jnp.asarray(value)
    if value.ndim == 2:
        return jax.vmap(lambda row: _interp_cubic(z_grid, z, row))(value)
    return jnp.broadcast_to(jnp.reshape(value, (-1, 1)), shape)


def _lensing_efficiency(n: jax.Array, bg: _Background) -> jax.Array:
    """Lensing kernel `q(chi) = 3/2 Omega_m (H0/c)^2 (chi / a) int_z dz' n(z') (1 - chi / chi')`.

    `n` has shape `(n_bins, n)` on the integration grid; the integrals are reverse cumulative
    trapezoids, so the cost is linear in the grid size.
    """
    dz = np.diff(bg.z)
    inv_chi = jnp.where(bg.chi > 0.0, 1.0 / jnp.where(bg.chi > 0.0, bg.chi, 1.0), 0.0)

    def tail_integral(g):
        seg = 0.5 * dz * (g[:, 1:] + g[:, :-1])
        rev = jnp.cumsum(seg[:, ::-1], axis=1)[:, ::-1]
        return jnp.concatenate([rev, jnp.zeros((g.shape[0], 1))], axis=1)

    a = tail_integral(n)
    b = tail_integral(n * inv_chi)
    return bg.lens * (1.0 + bg.z) * bg.chi * (a - bg.chi * b)


# ---------------------------------------------------------------------------
# Angular power spectra
# ---------------------------------------------------------------------------


# @sc [decision:theory_and_spectra.tomographic_spectra_projection,label:coupling] spectra-cb-total-matter-split
# Galaxy clustering and RSD use pk_cb_fn (CDM+baryons) while lensing and IA use total-matter pk_fn; cross-spectra use sqrt(P_cb P).
def angular_cls(
    cosmo: Cosmology,
    tracers: Sequence[Tracer],
    ell: np.ndarray,
    pk_fn: PkFn,
    *,
    pk_lin_fn: PkFn | None = None,
    pk_cb_fn: PkFn | None = None,
    ell_limber: int = 800,
    z_max: float = 4.0,
    n_z: int = 801,
) -> jax.Array:
    """Every auto- and cross-spectrum of the fields in `tracers`.

    Parameters
    ----------
    cosmo
        Cosmological parameters (`theory.Cosmology`, a JAX pytree).
    tracers
        Sequence of `NumberCounts`, `WeakLensing` and `CMBLensing`. Their fields, one per
        tomographic bin (one for CMB lensing), are numbered in order.
    ell
        Integer multipoles, shape `(n_ell,)`, static (a NumPy array).
    pk_fn
        Nonlinear matter power spectrum `(cosmo, k, z) -> P(k, z)` in Mpc^3 for `k` in
        Mpc^-1, with the `theory.shell_cls_from_pk` contract (e.g. `theory.make_cloelib_pk`,
        whose `"mead2020_feedback"` model carries baryonic feedback through
        `cosmo.log10_T_AGN`). If it has a `z_max` attribute (`theory.CloelibPowerSpectrum`,
        `theory.TabulatedPowerSpectrum`), `P` above `z_max` is `P(k, z_max)` scaled by the
        linear growth squared.
    pk_lin_fn
        Linear matter power spectrum with the same contract. Only the higher-order bias (`b2`,
        `bs`, `b3nl`, `bk2`) and alignment (`a1delta`, `a2`) terms need it: their templates are
        computed from `P_lin(k, 0)`.
    pk_cb_fn
        Power spectrum of cold dark matter and baryons, used for the density and
        redshift-space-distortion terms of number counts (galaxies trace CDM and baryons,
        not neutrinos); cross-spectra with lensing use `sqrt(P_cb P)`. Default `pk_fn`.
    ell_limber
        Multipoles up to this one get the exact (non-Limber) projection; -1 gives Limber
        at every multipole.
    z_max
        Upper end of the redshift integration grid; distributions are truncated there.
    n_z
        Number of points of the uniform redshift grid on `[0, z_max]`. CMB lensing extends
        the grid to its source redshift with steps of 0.01 in `ln(1 + z)`.

    Returns
    -------
    cls
        Array of shape `(N, N, n_ell)`, `N` the total number of fields; dimensionless.

    Notes
    -----
    Differentiable with respect to `cosmo`, every array field of the tracers (bias,
    magnification slope, alignment parameters, `nz` and its redshift grid `z`) and the
    tables inside `pk_fn` and `pk_lin_fn`.
    """
    ell = np.asarray(ell, dtype=np.int64)
    z_source = max((t.z_source for t in tracers if isinstance(t, CMBLensing)), default=None)
    zg = _z_grid(z_max, n_z, z_source)
    bg = _background(cosmo, zg)

    tables = _kernel_tables(tracers, bg)
    higher_order = {name: tables.pop(name) for name in tuple(tables) if name in _ONE_LOOP}
    pk_cb_fn = pk_fn if pk_cb_fn is None else pk_cb_fn

    nodes, interp = _nodes(ell)
    k = (nodes[:, None] + 0.5) / _safe_chi(bg.chi)[None, :]
    sp = _sqrt_pk(cosmo, pk_fn, k.T, jnp.asarray(bg.z), bg.growth).T
    sp_cb = sp if pk_cb_fn is pk_fn else _sqrt_pk(cosmo, pk_cb_fn, k.T, jnp.asarray(bg.z), bg.growth).T
    w = jnp.where(bg.chi > 0.0, bg.weights / _safe_chi(bg.chi) ** 2, 0.0)
    cl_nodes = _limber(tables, bg.chi, w, nodes, {name: sp_cb if name in _CB else sp for name in tables}, bg.growth)
    if higher_order:
        if pk_lin_fn is None:
            raise ValueError("higher-order bias and alignment terms need pk_lin_fn")
        cl_nodes = cl_nodes + _one_loop_limber(
            tables, higher_order, w, nodes, k, bg.growth, pk_lin_fn(cosmo, jnp.asarray(_PT_K), 0.0)
        )
    cls = _apply(interp, cl_nodes)

    ell_nl = ell[ell <= ell_limber]
    if ell_nl.size:
        nodes_nl, interp_nl = _nodes(ell_nl)
        dcl = _apply(interp_nl, _nonlimber_correction(cosmo, tables, bg, nodes_nl, pk_fn, pk_cb_fn))
        cls = cls.at[..., : ell_nl.size].add(dcl) if np.all(np.diff(ell) >= 0) else cls + _scatter(
            dcl, ell <= ell_limber
        )

    start = 0
    for tracer in tracers:
        stop = start + _n_fields(tracer)
        if isinstance(tracer, NumberCounts) and tracer.p_shot is not None:
            cls = cls.at[start:stop, start:stop].add(tracer._residual_shot_noise(bg, w)[..., None])
        start = stop
    return cls


def _scatter(dcl: jax.Array, mask: np.ndarray) -> jax.Array:
    """Place `(N, N, mask.sum())` values at the positions where `mask` is true."""
    return jnp.zeros(dcl.shape[:-1] + mask.shape, dtype=dcl.dtype).at[..., np.flatnonzero(mask)].set(dcl)


def _kernel_tables(tracers: Sequence[Tracer], bg: _Background) -> dict[str, jax.Array]:
    """Stack every tracer's kernels into `(N, n)` tables, one per kernel family."""
    n_total = sum(_n_fields(t) for t in tracers)
    tables: dict[str, jax.Array] = {}
    start = 0
    for tracer in tracers:
        stop = start + _n_fields(tracer)
        for name, kernel in tracer._kernels(bg).items():
            table = tables.get(name, jnp.zeros((n_total, bg.z.size)))
            tables[name] = table.at[start:stop].add(kernel)
        start = stop
    return tables


def _safe_chi(chi: jax.Array) -> jax.Array:
    return jnp.where(chi > 0.0, chi, chi[1])


def _sqrt_pk(cosmo: Cosmology, pk_fn: PkFn, k: jax.Array, z: jax.Array, growth: jax.Array) -> jax.Array:
    """`sqrt(P(k, z))` at `k` of shape `(n_z, n_k)` and `z` of shape `(n_z,)`, scaled by the growth past `pk_fn.z_max`."""
    z_max_pk = getattr(pk_fn, "z_max", None)
    z_eval = jnp.asarray(z) if z_max_pk is None else jnp.minimum(z, z_max_pk)
    sqrt_pk = jnp.sqrt(jnp.maximum(pk_fn(cosmo, k, z_eval), 0.0))
    if z_max_pk is not None:
        sqrt_pk = sqrt_pk * jnp.where(z > z_max_pk, growth / linear_growth(cosmo, z_eval), 1.0)[:, None]
    return sqrt_pk


def _ell_factor(name: str, ell: np.ndarray) -> np.ndarray:
    ell = ell.astype(np.float64)
    if name == "convergence":
        return ell * (ell + 1.0)
    if name == "shear":
        return np.sqrt(np.maximum((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0), 0.0))
    return np.ones_like(ell)


def _limber_factor(name: str, ell: np.ndarray) -> np.ndarray:
    """Multipole factor of a kernel family in the Limber form, `F(ell)` over `(ell + 1/2)^2` for `j_ell / x^2`."""
    return _ell_factor(name, ell) / ((ell + 0.5) ** 2 if _DER[name] == -1 else 1.0)


def _limber(
    tables: dict[str, jax.Array],
    chi: jax.Array,
    weights: jax.Array,
    ell: np.ndarray,
    sqrt_pk: dict[str, jax.Array],
    growth: jax.Array | float = 1.0,
) -> jax.Array:
    """Limber spectra `int dchi / chi^2 K_a K_b P((ell + 1/2) / chi, z)`, shape `(N, N, n_ell)`.

    `tables` hold the kernels on `chi`, `weights` the quadrature weights including `1 / chi^2`,
    and `sqrt_pk` each family's root power spectrum at `k = (ell + 1/2) / chi` and the
    redshift of `chi`, `(n_ell, n_chi)` or one per field, `(N, n_ell, n_chi)`. `growth` (the linear growth on `chi`) carries the
    redshift-space-distortion terms, which the Limber form evaluates at rescaled
    distances, to the time of those distances.
    """
    integrand = 0.0
    for name, table in tables.items():
        factor = _limber_factor(name, ell)
        if name == "rsd":
            kernel = _rsd_limber_kernel(table * growth, chi, ell) / growth
        else:
            kernel = table[:, None, :]
        integrand = integrand + factor[None, :, None] * kernel * sqrt_pk[name]
    return jnp.einsum("alz,blz,z->abl", integrand, integrand, weights)


def _rsd_limber_kernel(table: jax.Array, chi: jax.Array, ell: np.ndarray) -> jax.Array:
    """Limber form of the `j_ell''` kernel, shape `(N, n_ell, n)`.

    Uses `j'' = c_- j_{ell-2} + c_0 j_ell + c_+ j_{ell+2}` and evaluates each term at its own
    Limber distance `chi (L + 1/2) / (ell + 1/2)`.
    """
    l = ell.astype(np.float64)
    coef = {
        -2: l * (l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 1.0)),
        0: -(2.0 * l * l + 2.0 * l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 3.0)),
        2: (l + 1.0) * (l + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)),
    }
    out = 0.0
    for shift, c in coef.items():
        big_l = l + shift
        valid = big_l >= 0
        ratio = np.where(valid, (big_l + 0.5) / (l + 0.5), 1.0)
        weight = np.where(valid, c * np.sqrt((2.0 * l + 1.0) / np.where(valid, 2.0 * big_l + 1.0, 1.0)), 0.0)
        x = chi[None, :] * ratio[:, None]  # (n_ell, n)
        shifted = jax.vmap(lambda row: _interp_cubic(x, chi, row))(table)
        out = out + weight[None, :, None] * shifted
    return out


def _one_loop_limber(
    tables: dict[str, jax.Array],
    higher_order: dict[str, jax.Array],
    weights: jax.Array,
    ell: np.ndarray,
    k: jax.Array,
    growth: jax.Array,
    pk_lin0: jax.Array,
) -> jax.Array:
    """Limber spectra of the one-loop terms, shape `(N, N, n_ell)`.

    Every tracer's linear part (all kernel families but redshift-space distortions, which
    have no one-loop terms here) is the "matter" field; it and the higher-order fields
    correlate through `D^4` times the templates of `one_loop_pk`, or `D^2 k^2 P_lin(k, 0)`,
    evaluated at the Limber wavenumbers `k` `(n_ell, n)` of the grid.
    """
    fields = {
        "matter": sum(
            _limber_factor(name, ell)[None, :, None] * table[:, None, :] for name, table in tables.items() if name != "rsd"
        )
    }
    for name, table in higher_order.items():
        fields[name] = _limber_factor(_ONE_LOOP[name], ell)[None, :, None] * table[:, None, :]
    pairs = {pair: spec for pair, spec in _ONE_LOOP_PAIRS.items() if pair[0] in fields and pair[1] in fields}
    names = sorted({name for name, _ in pairs.values()})
    templates = one_loop_pk(_PT_K, pk_lin0, [n for n in names if n != "k2_lin"]) | {"k2_lin": _PT_K**2 * pk_lin0}
    on_grid = jax.vmap(lambda t: _interp_cubic(jnp.log(k), np.log(_PT_K), t))(jnp.stack([templates[n] for n in names]))
    power = {n: growth ** (2 if n == "k2_lin" else 4) * p for n, p in zip(names, on_grid)}
    # C^ab = sum over ordered pairs (x, y) of int F_x^a F_y^b P_xy: one contraction over (x, chi)
    left, right = [], []
    for x in fields:
        terms = [(y, pairs.get((x, y)) or pairs.get((y, x))) for y in fields]
        terms = [(y, spec) for y, spec in terms if spec]
        if terms:
            left.append(fields[x])
            right.append(sum(factor * power[name] * fields[y] for y, (name, factor) in terms))
    return jnp.einsum("xalz,xblz,z->abl", jnp.stack(left), jnp.stack(right), weights)


# ---------------------------------------------------------------------------
# Non-Limber correction (FFTLog, power separable around each field's mean redshift)
# ---------------------------------------------------------------------------


class _FFTLogGrid(NamedTuple):
    chi: np.ndarray  # (n,) log-spaced comoving distance [Mpc]
    k: np.ndarray  # (n,) log-spaced wavenumber [Mpc^-1]
    eta: np.ndarray  # (n // 2 + 1,) Mellin frequencies
    window: np.ndarray  # (n // 2 + 1,) taper of the highest frequencies
    taper: np.ndarray  # (n,) taper of the kernels below 10 Mpc
    dlnx: float


@lru_cache(maxsize=1)
def _fftlog_grid(n: int = 1024, chi_min: float = 0.5, k_min: float = 1e-6, log_range: float = 17.7) -> _FFTLogGrid:
    """Log-spaced `chi` and `k` grids for the FFTLog projection.

    The highest eighth of the Mellin frequencies is tapered to suppress ringing (the
    `c_window` of McEwen et al. 2016). Kernels are tapered to zero between 1 and 10 Mpc
    (`z < 0.0023`), which removes the slowly decaying high-`k` tail that lensing kernels,
    linear in `chi` near the observer, would otherwise alias across the periodic grid.
    """
    dlnx = log_range / n
    x = np.exp(np.arange(n) * dlnx)
    m = np.arange(n // 2 + 1)
    n_cut = n // 8
    theta = np.clip((m[-1] - m) / n_cut, 0.0, 1.0)
    window = np.where(m > m[-1] - n_cut, theta - np.sin(2.0 * np.pi * theta) / (2.0 * np.pi), 1.0)
    chi = chi_min * x
    t = np.clip(np.log(chi) / np.log(10.0), 0.0, 1.0)
    taper = t - np.sin(2.0 * np.pi * t) / (2.0 * np.pi)
    return _FFTLogGrid(chi=chi, k=k_min * x, eta=2.0 * np.pi * m / log_range, window=window, taper=taper, dlnx=dlnx)


def _log_mellin_j(ell: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`ln int_0^inf x^(s-1) j_ell(x) dx = ln[sqrt(pi) 2^(s-2) Gamma((ell+s)/2) / Gamma((3+ell-s)/2)]`."""
    return 0.5 * np.log(np.pi) + (s - 2.0) * np.log(2.0) + loggamma(0.5 * (ell + s)) - loggamma(0.5 * (3.0 + ell - s))


@lru_cache(maxsize=32)
def _mellin_kernel(ell: tuple[int, ...], der: int) -> np.ndarray:
    """Mellin transform of `J_ell` at `s = 1 - nu + i eta`, times the grid phase and window, `(n_ell, n_m)`.

    `j_ell / x^2` is `M_ell(s - 2)`; `j_ell''` is the exact combination
    `c_- j_{ell-2} + c_0 j_ell + c_+ j_{ell+2}`, whose Mellin transforms all converge at
    `nu = 0` for every `ell >= 0`.
    """
    grid = _fftlog_grid()
    l = np.asarray(ell, dtype=np.float64)[:, None]
    s = 1.0 - _NU[der] + 1j * grid.eta[None, :]
    if der == 0:
        m = np.exp(_log_mellin_j(l, s))
    elif der == -1:
        m = np.exp(_log_mellin_j(l, s - 2.0))
    else:
        c_minus = l * (l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 1.0))
        c_zero = -(2.0 * l * l + 2.0 * l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 3.0))
        c_plus = (l + 1.0) * (l + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0))
        m_minus = np.where(l >= 2, np.exp(_log_mellin_j(np.maximum(l - 2.0, 0.0), s)), 0.0)
        m = c_minus * m_minus + c_zero * np.exp(_log_mellin_j(l, s)) + c_plus * np.exp(_log_mellin_j(l + 2.0, s))
    phase = np.exp(-1j * grid.eta * np.log(grid.chi[0] * grid.k[0]))
    return m * (phase * grid.window)[None, :]


def _nonlimber_correction(
    cosmo: Cosmology,
    tables: dict[str, jax.Array],
    bg: _Background,
    ell: np.ndarray,
    pk_fn: PkFn,
    pk_cb_fn: PkFn,
) -> jax.Array:
    """Exact minus Limber projection of a separable nonlinear spectrum, shape `(N, N, n_ell)`.

    Each field takes the spectrum at the mean redshift `z_a` of its kernel, carried to other
    redshifts by the linear growth: `sqrt(P(k, z)) = D(z) S_a(k)`, `S_a = sqrt(P(k, z_a)) / D(z_a)`.
    This is exact in the linear regime, where broad kernels depart from Limber, and close to
    `P(k, z)` over a kernel narrow enough to depart from it on nonlinear scales. The transfer
    function `Delta_ell(k) = S_a(k) int dchi K(chi) D(chi) J_ell(k chi)` is then one FFTLog: the
    kernel times `chi^nu` is expanded in powers `chi^(i eta)`, each of which projects analytically.
    """
    grid = _fftlog_grid()
    on_grid, sqrt_pk, sqrt_pk_limber = {}, {}, {}
    ln_k = np.log((ell[:, None] + 0.5) / grid.chi[None, :] / grid.k[0]) / grid.dlnx
    for name, table in tables.items():
        kernel = table * bg.growth
        on_grid[name] = jax.vmap(lambda row: _interp_cubic(grid.chi, bg.chi, row))(kernel) * grid.taper
        weight = jnp.abs(kernel) * bg.weights
        z_mean = (weight @ bg.z) / jnp.maximum(jnp.sum(weight, axis=1), 1e-300)
        growth = linear_growth(cosmo, z_mean)
        k = jnp.broadcast_to(grid.k, (z_mean.size, grid.k.size))
        sqrt_pk[name] = _sqrt_pk(cosmo, pk_cb_fn if name in _CB else pk_fn, k, z_mean, growth) / growth[:, None]
        sqrt_pk_limber[name] = _shift_cubic(sqrt_pk[name], ln_k)

    # Limber projection of the same kernels on the same grid, so the difference is the
    # projection alone (rectangle rule in ln chi), over the distances the Limber spectra
    # of `angular_cls` integrate (the redshift-space-distortion kernel is evaluated at
    # rescaled distances, which can fall beyond them)
    w_lim = jnp.where(grid.chi <= bg.chi[-1], grid.dlnx / grid.chi, 0.0)
    cl_limber = _limber(on_grid, jnp.asarray(grid.chi), w_lim, ell, sqrt_pk_limber)

    ell_t = tuple(int(e) for e in ell)
    transfer = 0.0
    for name, f in on_grid.items():
        der = _DER[name]
        coeff = jnp.fft.rfft(f * grid.chi ** _NU[der], axis=-1)
        mellin = jnp.asarray(_mellin_kernel(ell_t, der))
        delta = jnp.fft.irfft(jnp.conj(coeff[:, None, :] * mellin[None]), n=grid.chi.size, axis=-1)
        factor = _ell_factor(name, ell)[None, :, None] * grid.k ** (_NU[der] - 1.0)
        transfer = transfer + factor * delta * sqrt_pk[name][:, None, :]
    w = (2.0 / np.pi) * grid.dlnx * grid.k**3
    cl_exact = jnp.einsum("alk,blk,k->abl", transfer, transfer, w)
    return cl_exact - cl_limber


def _shift_cubic(f: jax.Array, x: np.ndarray) -> jax.Array:
    """`f`, sampled at integers along its last axis, at the static positions `x` by four-point interpolation.

    `f` has shape `(N, n)` and `x` `(n_ell, n_chi)`; returns `(N, n_ell, n_chi)`, zero outside the samples.
    """
    n = f.shape[-1]
    i = np.clip(np.floor(x).astype(np.int64), 1, n - 3)
    t = x - i
    weights = (-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2, -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6)
    inside = (x >= 0) & (x <= n - 1)
    return sum(f[:, i + m - 1] * (w * inside) for m, w in enumerate(weights))


# ---------------------------------------------------------------------------
# One-loop templates (the FAST-PT algorithm in JAX)
# ---------------------------------------------------------------------------

# Each template is a sum of tensor integrals J^{alpha beta}_{l1 l2 l}(k) of two linear
# spectra (Fang et al. 2017), rows (alpha, beta, l1, l2, l, coefficient), with FAST-PT 4.1's
# coefficients: tidal alignment (IA_ta), mixed (IA_mix), tidal torquing (IA_tt), and the
# scalar integrals J_{alpha beta l} = J^{alpha beta}_{0 0 l} of the bias terms (dd_bias)
_PT_TABLES = {
    "deltaE1": ((0, 0, 0, 2, 0, 17 / 21), (0, 0, 0, 2, 2, 4 / 21), (1, -1, 0, 2, 1, 1 / 2), (-1, 1, 0, 2, 1, 1 / 2)),
    "0E0E": ((0, 0, 0, 0, 0, 29 / 90), (0, 0, 2, 0, 0, 5 / 63), (0, 0, 2, 2, 0, 19 / 18), (0, 0, 0, 4, 0, 19 / 35)),
    "0B0B": (
        (0, 0, 0, 0, 0, 2 / 45), (0, 0, 2, 0, 0, -44 / 63), (0, 0, 2, 2, 0, -8 / 9), (0, 0, 0, 4, 0, -16 / 35),
        (0, 0, 1, 1, 1, 2.0),
    ),
    "A": (
        (0, 0, 0, 0, 0, -31 / 210), (0, 0, 2, 0, 0, -34 / 63), (0, 0, 0, 0, 2, -47 / 147), (0, 0, 2, 0, 2, -8 / 63),
        (0, 0, 1, 1, 1, 93 / 70), (0, 0, 1, 1, 3, 6 / 35), (0, 0, 0, 0, 4, -8 / 245), (1, -1, 0, 0, 1, -3 / 10),
        (1, -1, 2, 0, 1, -1 / 3), (1, -1, 1, 1, 0, 1 / 2), (1, -1, 1, 1, 2, 1.0), (1, -1, 0, 2, 1, -1 / 3),
        (1, -1, 0, 0, 3, -1 / 5),
    ),
    "DEE": (
        (0, 0, 0, 0, 0, -43 / 540), (0, 0, 2, 0, 0, -167 / 756), (0, 0, 4, 0, 0, -19 / 105), (0, 0, 0, 0, 2, 1 / 18),
        (0, 0, 2, 0, 2, -7 / 18), (0, 0, 1, 1, 1, 11 / 20), (0, 0, 3, 1, 1, 19 / 20), (0, 0, 2, 2, 0, -19 / 54),
    ),
    "DBB": (
        (0, 0, 0, 0, 0, 13 / 135), (0, 0, 2, 0, 0, 86 / 189), (0, 0, 4, 0, 0, 16 / 105), (0, 0, 0, 0, 2, 2 / 9),
        (0, 0, 2, 0, 2, 4 / 9), (0, 0, 1, 1, 1, -13 / 15), (0, 0, 3, 1, 1, -4 / 5), (0, 0, 2, 2, 0, 8 / 27),
    ),
    "EE": (
        (0, 0, 0, 0, 0, 16 / 81), (0, 0, 2, 0, 0, 713 / 1134), (0, 0, 4, 0, 0, 38 / 315), (0, 0, 2, 2, 0, 95 / 162),
        (0, 0, 1, 1, 1, -107 / 60), (0, 0, 3, 1, 1, -19 / 15), (0, 0, 0, 0, 2, 239 / 756), (0, 0, 2, 0, 2, 11 / 9),
        (0, 0, 2, 2, 2, 19 / 27), (0, 0, 1, 1, 3, -7 / 10), (0, 0, 0, 0, 4, 3 / 35),
    ),
    "BB": (
        (0, 0, 0, 0, 0, -41 / 405), (0, 0, 2, 0, 0, -298 / 567), (0, 0, 4, 0, 0, -32 / 315), (0, 0, 2, 2, 0, -40 / 81),
        (0, 0, 1, 1, 1, 59 / 45), (0, 0, 3, 1, 1, 16 / 15), (0, 0, 0, 0, 2, -2 / 9), (0, 0, 2, 0, 2, -20 / 27),
        (0, 0, 2, 2, 2, -16 / 27), (0, 0, 1, 1, 3, 2 / 5),
    ),
    "J000": ((0, 0, 0, 0, 0, 1.0),),
    "J002": ((0, 0, 0, 0, 2, 1.0),),
    "J004": ((0, 0, 0, 0, 4, 1.0),),
    "J1-11": ((1, -1, 0, 0, 1, 1.0),),
    "J1-13": ((1, -1, 0, 0, 3, 1.0),),
}
# Templates as sums of (coefficient, table); "deltaE2" and "Btype2" are FAST-PT's type-II
# terms, one-dimensional convolutions in ln k (`_type2_kernel`)
_PT_TEMPLATES = {
    "delta_cdelta": ((2.0, "deltaE1"), (2.0, "deltaE2")),
    "delta_c2": ((2.0, "A"), (4.0, "Btype2")),
    "cdelta_cdelta": ((1.0, "0E0E"),),
    "c2_c2": ((2.0, "EE"),),
    "cdelta_c2": ((2.0, "DEE"),),
    "cdelta_cdelta_bb": ((1.0, "0B0B"),),
    "c2_c2_bb": ((2.0, "BB"),),
    "cdelta_c2_bb": ((2.0, "DBB"),),
    "d1d2": ((34 / 21, "J000"), (2.0, "J1-11"), (8 / 21, "J002")),
    "d2d2": ((2.0, "J000"),),
    "d1s2": ((16 / 315, "J000"), (8 / 15, "J1-11"), (508 / 441, "J002"), (4 / 5, "J1-13"), (32 / 245, "J004")),
    "d2s2": ((4 / 3, "J002"),),
    "s2s2": ((8 / 45, "J000"), (16 / 63, "J002"), (16 / 35, "J004")),
}
# k -> 0 limits of the bias auto-templates, in units of sigma^4 = int dk k^2 P_lin^2 / (2 pi^2)
_PT_LOW_K = {"d2d2": 2.0, "d2s2": 4 / 3, "s2s2": 8 / 9}


def one_loop_pk(
    k: ArrayLike, pk_lin: ArrayLike, names: Sequence[str] = (*_PT_TEMPLATES, "sigma3")
) -> dict[str, jax.Array]:
    """One-loop perturbation-theory templates at `z = 0`, by the FAST-PT algorithm in JAX.

    Each template, times `D(z)^4`, is the one-loop power spectrum of a pair of fields
    quadratic in the linear matter field, in the normalisation of FAST-PT and CCL:

    - alignments (Blazek et al. 2019): `"delta_cdelta"` (`A_0|0E + C_0|0E`, matter with
      `delta s_ij`), `"delta_c2"` (`A_0|E2 + B_0|E2`, matter with the tidal torque),
      `"cdelta_cdelta"` (`A_0E0E`), `"c2_c2"` (`A_E2E2`), `"cdelta_c2"` (`D_0E|E2`), and the
      B-mode spectra `"cdelta_cdelta_bb"`, `"c2_c2_bb"`, `"cdelta_c2_bb"`;
    - galaxy bias: `"d1d2"`, `"d2d2"`, `"d1s2"`, `"d2s2"`, `"s2s2"` (`P_d1d2` etc.: matter or
      `delta^2` or `s^2` with `delta^2` or `s^2`), of which `d2d2`, `d2s2` and
      `s2s2` are renormalised (below);
    - third-order galaxy bias: `"sigma3"`, `sigma_3^2(k) P_lin(k)` with
      `sigma3_sq` (FAST-PT's `sig3nl` is 64/315 of it).

    The auto-spectra of the quadratic bias fields tend to constants as `k -> 0`, 2, 4/3 and
    8/9 times `sigma^4 = int dk k^2 P_lin^2 / (2 pi^2)`, which come from small scales where
    perturbation theory fails and cannot be told from shot noise. They are subtracted, so
    the templates vanish on large scales (and are negative on small ones); their amplitude
    belongs to `NumberCounts.p_shot`.

    The settings are those of CCL's `EulerianPTCalculator`: `P` is extended by power laws
    to `log10 k = -5` and `3`, padded with `len(k)` zeros on each side, and its Fourier
    coefficients are tapered (`C_window = 0.75`).

    Parameters
    ----------
    k
        Log-spaced wavenumbers in Mpc^-1, shape `(n_k,)`, static (a NumPy array); the
        extended grid must have an even number of points.
    pk_lin
        Linear matter power spectrum at `z = 0` on `k`, in Mpc^3, shape `(n_k,)`.
    names
        Templates to compute.

    Returns
    -------
    templates
        Dict of arrays of shape `(n_k,)`, in Mpc^3. Differentiable with respect to `pk_lin`.
    """
    out = {}
    if "sigma3" in names:
        out["sigma3"] = sigma3_sq(jnp.asarray(k), jnp.asarray(k), jnp.asarray(pk_lin)) * pk_lin
    k_tuple, names = tuple(float(x) for x in np.asarray(k)), tuple(n for n in names if n != "sigma3")
    if not names:
        return out
    grid = _pt_grid(k_tuple)
    rows = _pt_rows(k_tuple, names)
    k_np = np.asarray(k_tuple)
    p = jnp.asarray(pk_lin)
    log_p = jnp.log(p)
    slope_lo = (log_p[1] - log_p[0]) / grid.dlnk
    slope_hi = (log_p[-1] - log_p[-2]) / grid.dlnk
    p_ext = jnp.concatenate([p[0] * (grid.k_low / k_np[0]) ** slope_lo, p, p[-1] * (grid.k_high / k_np[-1]) ** slope_hi])
    values = _j_sum(p_ext, rows, grid)[:, grid.k_low.size : grid.k_low.size + k_np.size]
    sigma4 = jnp.sum(grid.k_ext**3 * p_ext**2) * grid.dlnk / (2.0 * np.pi**2)
    for i, name in enumerate(names):
        out[name] = values[i] - _PT_LOW_K.get(name, 0.0) * sigma4
        for coefficient, kernel, norm in rows.type2[i]:
            convolved = jnp.convolve(p, jnp.asarray(kernel))[k_np.size - 1 : 2 * k_np.size - 1] * grid.dlnk
            out[name] = out[name] + coefficient * norm * k_np**3 * p * convolved
    return out


def sigma3_sq(k: ArrayLike, k_in: ArrayLike, pk_in: ArrayLike) -> jax.Array:
    """Kernel `sigma_3^2(k)` of the third-order nonlocal bias term `b3nl`.

    McDonald & Roy (2009, arXiv:0902.0991) Eqs. 17, 18 and 22; Saito et al.
    (2014, arXiv:1405.1447) Eq. 10; Beutler et al. (2017, arXiv:1607.03150) Eq. 37:

        sigma_3^2(k) = (105/16) int d^3q/(2 pi)^3 P_L(q) [D_2(-q, k) S_2(q, k - q) + 8/63]
                     = int d ln q Delta^2(q) I_R(q/k),

    with `S_2(a, b) = (a.b / ab)^2 - 1/3`, `D_2(a, b) = (2/7) [(a.b / ab)^2 - 1]`,
    `Delta^2(q) = q^3 P_L(q) / (2 pi^2)` and

        I_R(r) = 5 / (128 r^4) [(1 + r^2)(-3 + 14 r^2 - 3 r^4)
                                + 3 (r^2 - 1)^4 / (2 r) ln|(1 + r) / (1 - r)|].

    (Saito et al. 2014 Eq. 11 prints the logarithm's coefficient as 3/256
    instead of 15/256.) `I_R(r) -> 1 - 3 r^2 / 7` as `r -> 0` and
    `I_R(r) -> 1/r^2` as `r -> infinity`, so `sigma_3^2(k) -> k^2 int dq P_L(q) / (2 pi^2)`
    as `k -> 0`: the `k -> 0` constant of the integral has been absorbed into `b1`.

    In this normalisation the `b3nl` term is `2 b1 b3nl sigma_3^2 P_L` in `P_gg` and
    `b3nl sigma_3^2 P_L` in `P_gm` and `P_g theta` (Saito et al. 2014 Eqs. A22, 12, 22),
    and local Lagrangian bias gives `b3nl = 32/315 (b1 - 1)` (`coevolution_bias`).
    FAST-PT's `sig3nl` is `(64/315) sigma_3^2 P_L`.

    Parameters
    ----------
    k
        Wavenumbers of the output, shape `(n_k,)`.
    k_in, pk_in
        Linear power spectrum `P_L(k_in)`, shape `(n_in,)`, interpolated and continued as
        power laws. `k` and `k_in` need only the same units.

    Returns
    -------
    Dimensionless array of shape `(n_k,)`, differentiable with respect to `k` and `pk_in`.
    """
    grid = np.linspace(np.log(1e-6), np.log(1e4), 1024)
    ln_q = jnp.asarray(grid, dtype=jnp.result_type(k, k_in, pk_in))
    ln_k, ln_p = jnp.log(k_in), jnp.log(pk_in)
    inside = jnp.clip(ln_q, ln_k[0], ln_k[-1])
    slope_lo = (ln_p[1] - ln_p[0]) / (ln_k[1] - ln_k[0])
    slope_hi = (ln_p[-1] - ln_p[-2]) / (ln_k[-1] - ln_k[-2])
    ln_pq = _interp_cubic(inside, ln_k, ln_p) + (ln_q - inside) * jnp.where(ln_q < ln_k[0], slope_lo, slope_hi)
    delta2 = jnp.exp(3.0 * ln_q + ln_pq) / (2.0 * np.pi**2)
    r = jnp.exp(ln_q)[None, :] / jnp.asarray(k)[:, None]

    # I_R(r) = I_R(1/r) / r^2, so the kernel is needed for t <= 1 alone; by its series below
    # t = 0.3, where the closed form cancels to O(t^4)
    t = jnp.minimum(r, 1.0 / r)
    x = t * t
    series = 1.0 - 3.0 * x / 7.0 + x**2 / 21.0 + x**3 / 231.0
    regular = (t > 0.3) & (t < 1.0)
    t_safe = jnp.where(regular, t, 0.5)
    log_term = jnp.where(regular, 1.5 * (x - 1.0) ** 4 / t_safe * jnp.log((1.0 + t_safe) / (1.0 - t_safe)), 0.0)
    closed = 5.0 / (128.0 * jnp.where(t > 0.3, x, 1.0) ** 2) * ((1.0 + x) * (-3.0 + 14.0 * x - 3.0 * x * x) + log_term)
    kernel = jnp.where(t > 0.3, closed, series) * jnp.where(r > 1.0, x, 1.0)
    return kernel @ (delta2 * (grid[1] - grid[0]))  # the integrand vanishes at both ends


def coevolution_bias(b1: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Tidal and third-order bias `(bs, b3nl)` of galaxies whose Lagrangian bias is local in the matter density.

    `bs = -4/7 (b1 - 1)` (Baldauf et al. 2012) and `b3nl = 32/315 (b1 - 1)` (Saito et al.
    2014 Eq. 42), the latter in the normalisation of `sigma3_sq`.
    """
    b1 = jnp.asarray(b1)
    return -4.0 / 7.0 * (b1 - 1.0), 32.0 / 315.0 * (b1 - 1.0)


class _PTGrid(NamedTuple):
    k_low: np.ndarray  # power-law extension below the input grid [Mpc^-1]
    k_high: np.ndarray  # and above it
    k_ext: np.ndarray  # (n_ext,) extended grid
    n_pad: int  # zeros added on each side of the extended grid
    eta: np.ndarray  # (N + 1,) Fourier frequencies, N = n_ext + 2 n_pad
    tau: np.ndarray  # (2 N + 1,) frequencies of the convolution of two coefficient sets
    window: np.ndarray  # (N + 1,) taper of the Fourier coefficients
    dlnk: float


@lru_cache(maxsize=4)
def _pt_grid(k: tuple[float, ...]) -> _PTGrid:
    """FAST-PT's extended, padded grid and its frequencies, with CCL's settings."""
    ln_k = np.log(np.asarray(k))
    dlnk = ln_k[1] - ln_k[0]

    def count(span: float) -> int:
        n = max(int(span / dlnk), 0)
        return n + n % 2

    n_lo, n_hi = count(ln_k[0] - np.log(1e-5)), count(np.log(1e3) - ln_k[-1])
    k_low = np.exp(ln_k[0] - dlnk * np.arange(n_lo, 0, -1))
    k_high = np.exp(ln_k[-1] + dlnk * np.arange(1, n_hi + 1))
    k_ext = np.concatenate([k_low, np.asarray(k), k_high])
    n_pad = len(k)
    n = k_ext.size + 2 * n_pad
    omega = 2.0 * np.pi * (k_ext.size - 1) / (n * np.log(k_ext[-1] / k_ext[0]))
    m = np.arange(-(n // 2), n // 2 + 1)
    n_cut = int(0.75 * n // 2)
    theta = (n // 2 - np.abs(m)) / (n_cut - 1)
    window = np.where(np.abs(m) > n // 2 - n_cut, theta - np.sin(2.0 * np.pi * theta) / (2.0 * np.pi), 1.0)
    return _PTGrid(k_low, k_high, k_ext, n_pad, omega * m, omega * np.arange(-n, n + 1), window, dlnk)


class _PTRows(NamedTuple):
    alpha: np.ndarray  # (r,) powers of the two wavevectors
    beta: np.ndarray
    weights: np.ndarray  # (n_templates, r) prefactor of each row in each template
    g_m: np.ndarray  # (r, N + 1) Mellin factors of the two spectra
    g_n: np.ndarray
    h_l: np.ndarray  # (r, 2 N + 1) Mellin factor of their product
    type2: tuple[tuple[tuple[float, np.ndarray, float], ...], ...]  # per template: (coefficient, kernel, norm)


@lru_cache(maxsize=32)
def _pt_rows(k: tuple[float, ...], names: tuple[str, ...]) -> _PTRows:
    """Bessel-function rows of the templates `names` on the grid of `k` (FAST-PT's `J_table`, `tensor_stuff`)."""
    grid = _pt_grid(k)
    rows, type2 = [], []
    for i, name in enumerate(names):
        type2.append([])
        for coefficient, table in _PT_TEMPLATES[name]:
            if table in ("deltaE2", "Btype2"):
                type2[i].append((coefficient, *_type2_kernel(table, len(k), grid.dlnk)))
                continue
            for alpha, beta, l1, l2, l, a in _PT_TABLES[table]:
                for j1, j2, jk, b in _bessel_rows(int(l1), int(l2), int(l)):
                    rows.append((i, alpha, beta, j1, j2, jk, coefficient * a * b * np.pi**1.5 / 8.0))
    template, alpha, beta, j1, j2, jk, pf = (np.array(column) for column in zip(*rows))
    weights = np.zeros((len(names), len(rows)))
    weights[template.astype(int), np.arange(len(rows))] = pf
    q = -0.5 + 1j * grid.eta[None, :]
    return _PTRows(
        alpha=alpha.astype(np.float64),
        beta=beta.astype(np.float64),
        weights=weights,
        g_m=_gamma_ratio(j1[:, None] + 0.5, q),
        g_n=_gamma_ratio(j2[:, None] + 0.5, q),
        h_l=_gamma_ratio(jk[:, None] + 0.5, -0.5 - 1j * grid.tau[None, :]),
        type2=tuple(tuple(t) for t in type2),
    )


def _gamma_ratio(mu: np.ndarray, q: np.ndarray) -> np.ndarray:
    """`Gamma((mu + 1 + q) / 2) / Gamma((mu + 1 - q) / 2)`, the Mellin transform of `j_(mu - 1/2)` up to constants."""
    return np.exp(loggamma(0.5 * (mu + 1.0 + q)) - loggamma(0.5 * (mu + 1.0 - q)))


def _bessel_rows(l1: int, l2: int, l: int) -> list[tuple[int, int, int, float]]:
    """Expansion of `P_l1 P_l2 P_l` into products of three Bessel functions: `(J1, J2, Jk, B)`."""
    out = []
    for j1 in range(abs(l2 - l), l2 + l + 1):
        for j2 in range(abs(l1 - l), l1 + l + 1):
            for jk in range(abs(l1 - l2), l1 + l2 + 1):
                if (j1 + l2 + l) % 2 or (l1 + j2 + l) % 2 or (l1 + l2 + jk) % 2:
                    continue
                b = (
                    (-1) ** (l + (j1 + j2 + jk) // 2)
                    * (2 * j1 + 1) * (2 * j2 + 1) * (2 * jk + 1) / np.pi**3
                    * _three_j0(j1, l2, l) * _three_j0(l1, j2, l) * _three_j0(l1, l2, jk) * _three_j0(j1, j2, jk)
                    * _six_j(j1, j2, jk, l1, l2, l)
                )
                if b != 0.0:
                    out.append((j1, j2, jk, b))
    return out


def _three_j0(j1: int, j2: int, j3: int) -> float:
    """Wigner 3j symbol `(j1 j2 j3; 0 0 0)`."""
    g2 = j1 + j2 + j3
    if g2 % 2 or j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    g, f = g2 // 2, math.factorial
    root = math.sqrt(f(g2 - 2 * j1) * f(g2 - 2 * j2) * f(g2 - 2 * j3) / f(g2 + 1))
    return (-1) ** g * root * f(g) / (f(g - j1) * f(g - j2) * f(g - j3))


def _six_j(j1: int, j2: int, j3: int, j4: int, j5: int, j6: int) -> float:
    """Wigner 6j symbol `{j1 j2 j3; j4 j5 j6}` by the Racah formula."""
    f = math.factorial
    triads = ((j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3))
    if any(c < abs(a - b) or c > a + b for a, b, c in triads):
        return 0.0
    delta = math.prod(math.sqrt(f(a + b - c) * f(a - b + c) * f(b + c - a) / f(a + b + c + 1)) for a, b, c in triads)
    lows = [a + b + c for a, b, c in triads]
    highs = (j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4)
    total = sum(
        (-1) ** t * f(t + 1) / (math.prod(f(t - s) for s in lows) * math.prod(f(u - t) for u in highs))
        for t in range(max(lows), min(highs) + 1)
    )
    return delta * total


def _type2_kernel(name: str, n: int, dlnk: float) -> tuple[np.ndarray, float]:
    """Kernel `r Z(r)`, `r = q / k`, on `ln(k / q) = (1 - n .. n - 1) dlnk`, and normalisation of a type-II term.

    The term is `norm k^3 P(k) int dln q P(q) r Z(r)`; `Z` is evaluated by its series
    beyond `|ln r| = 3`, as in FAST-PT.
    """
    s = np.arange(1 - n, n) * dlnk
    r = np.exp(-s)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_term = np.log(np.abs(r - 1.0) / (r + 1.0))
        if name == "deltaE2":
            mid = 30 + 146 * r**2 - 110 * r**4 + 30 * r**6 + log_term * (15 / r - 60 * r + 90 * r**3 - 60 * r**5 + 15 * r**7)
            small = 256 * r**2 - 256 * r**4 + 768 * r**6 / 7 - 256 * r**8 / 21 - 256 * r**10 / 231 - 256 * r**12 / 1001 - 256 * r**14 / 3003
            large = 768 / 7 - 256 / (7293 * r**10) - 256 / (3003 * r**8) - 256 / (1001 * r**6) - 256 / (231 * r**4) - 256 / (21 * r**2)
            centre, norm = 96.0, 1.0 / (896.0 * np.pi**2)
        else:
            poly = 2 * r * (225 - 600 * r**2 + 1198 * r**4 - 600 * r**6 + 225 * r**8)
            mid = ((poly + 225 * (r**2 - 1) ** 4 * (r**2 + 1) * log_term) / (20160 * r**3) - 29 / 315 * r**2) / 2
            small = (
                -16 * r**4 / 147 + 32 * r**6 / 441 - 16 * r**8 / 1617 - 64 * r**10 / 63063 - 16 * r**12 / 63063
                - 32 * r**14 / 357357 - 16 * r**16 / 415701
            ) / 2
            large = (
                -16 / 147 - 16 / (415701 * r**12) - 32 / (357357 * r**10) - 16 / (63063 * r**8) - 64 / (63063 * r**6)
                - 16 / (1617 * r**4) + 32 / (441 * r**2)
            ) / 2
            centre, norm = -1.0 / 42.0, 1.0 / (2.0 * np.pi**2)
    z = np.where(s > 3.0, small, np.where(s < -3.0, large, mid))
    z[n - 1] = centre
    return z * r, norm


def _pt_coefficients(x: jax.Array, grid: _PTGrid) -> jax.Array:
    """Tapered Fourier coefficients `c_m`, `m = -N/2 .. N/2`, of `x` zero-padded on the grid."""
    c = jnp.fft.rfft(jnp.pad(x, grid.n_pad))
    n = 2 * (c.size - 1)
    return jnp.concatenate([jnp.conj(c[:0:-1]), c]) / n * grid.window


def _j_sum(p_ext: jax.Array, rows: _PTRows, grid: _PTGrid) -> jax.Array:
    """Weighted sums of the tensor integrals of `rows` on the extended grid, `(n_templates, n_ext)`.

    Each integral (FAST-PT's `J_k_tensor`) is a discrete convolution of the Fourier
    coefficients of the biased spectra `P k^(2 + alpha)` and `P k^(2 + beta)`, times Mellin
    factors, transformed back.
    """
    n = grid.eta.size - 1
    n_fft = 1 << (2 * n).bit_length()  # at least 2 n + 1, the length of the convolution
    coefficients = {e: _pt_coefficients(p_ext * grid.k_ext ** (2.0 + e), grid) for e in {*rows.alpha, *rows.beta}}
    a = jnp.stack([coefficients[e] for e in rows.alpha]) * rows.g_m
    b = jnp.stack([coefficients[e] for e in rows.beta]) * rows.g_n
    conv = jnp.fft.ifft(jnp.fft.fft(a, n_fft) * jnp.fft.fft(b, n_fft))[:, : 2 * n + 1]  # index i is l = i - n
    c = jnp.einsum("tr,rl->tl", rows.weights, rows.h_l * conv)
    c = jnp.concatenate([c[:, n : 2 * n], c[:, :n]], axis=1)
    a_k = jnp.real(jnp.fft.ifft(c, axis=1))[:, ::2] * (2 * n)
    return a_k[:, grid.n_pad : grid.n_pad + grid.k_ext.size] / grid.k_ext


# ---------------------------------------------------------------------------
# Multipole nodes
# ---------------------------------------------------------------------------


def _nodes(ell: np.ndarray, *, dense_below: int = 30, per_decade: int = 40) -> tuple[np.ndarray, np.ndarray | None]:
    """Multipoles at which to evaluate spectra, and the spline matrix from them to `ell`.

    Spectra are computed at `ell` itself when that is cheaper than at every integer up to
    `dense_below` plus `per_decade` log-spaced nodes; otherwise they are computed at the
    nodes and interpolated by a cubic spline in `ln(ell + 1)`.
    """
    lo, hi = int(ell.min()), int(ell.max())
    dense = np.arange(lo, min(hi, dense_below) + 1)
    if hi > dense_below:
        n_log = max(int(math.ceil(per_decade * np.log10(hi / max(dense_below, lo)))), 2)
        sparse = np.round(np.geomspace(max(dense_below, lo), hi, n_log)).astype(np.int64)
        nodes = np.unique(np.concatenate([dense, sparse]))
    else:
        nodes = dense
    if ell.size <= nodes.size:
        return ell, None
    x = np.log1p(nodes.astype(np.float64))
    spline = CubicSpline(x, np.eye(nodes.size), axis=0)
    return nodes, np.asarray(spline(np.log1p(ell.astype(np.float64))))


def _apply(interp: np.ndarray | None, values: jax.Array) -> jax.Array:
    return values if interp is None else jnp.einsum("...k,lk->...l", values, jnp.asarray(interp))


# ---------------------------------------------------------------------------
# Redshift distributions
# ---------------------------------------------------------------------------


def shift_stretch_nz(
    z: ArrayLike,
    nz: ArrayLike,
    *,
    shift: ArrayLike = 0.0,
    stretch: ArrayLike = 1.0,
) -> jax.Array:
    """Shift and stretch redshift distributions about their means.

    Returns `n'(z) = n((z - <z> - shift) / stretch + <z>) / stretch` on the same grid, the
    standard parametrisation of photometric-redshift uncertainty (mean shift and width).

    Parameters
    ----------
    z
        Redshift grid, shape `(n_z,)`.
    nz
        Distributions, shape `(n_bins, n_z)`.
    shift, stretch
        Scalars or per-bin arrays `(n_bins,)`.

    Returns
    -------
    Array of shape `(n_bins, n_z)`, differentiable with respect to `nz`, `shift` and `stretch`.
    """
    nz = jnp.atleast_2d(nz)
    mean = jnp.trapezoid(nz * z, z, axis=-1) / jnp.trapezoid(nz, z, axis=-1)
    shift = jnp.broadcast_to(jnp.asarray(shift), mean.shape)
    stretch = jnp.broadcast_to(jnp.asarray(stretch), mean.shape)

    def one(row, m, dz, s):
        return _interp_cubic((z - m - dz) / s + m, z, row) / s

    return jax.vmap(one)(nz, mean, shift, stretch)


# ---------------------------------------------------------------------------
# Real space and band powers
# ---------------------------------------------------------------------------

_SPINS = {"w": (0, 0), "gamma_t": (2, 0), "xi_plus": (2, 2), "xi_minus": (2, -2)}


def correlation(cl: ArrayLike, theta_edges: ArrayLike, kind: str) -> jax.Array:
    """Bin-averaged real-space correlation functions on the curved sky.

    `xi(theta) = sum_ell (2 ell + 1) / (4 pi) C_ell d^ell_{m1 m2}(theta)`, averaged over each
    angular bin with weight `sin(theta)` (pair counts of a uniform field):

    - `"w"`: galaxy clustering `w(theta)`, `d_00 = P_ell`, from `C^{gg}`;
    - `"gamma_t"`: tangential shear, `d_20`, from `C^{gE}` (galaxy-shear);
    - `"xi_plus"`, `"xi_minus"`: shear correlations, `d_22` and `d_2-2`, from `C^{EE}`.

    Parameters
    ----------
    cl
        Spectra at every multipole `0 .. lmax`, shape `(..., lmax + 1)`.
    theta_edges
        Bin edges in degrees, shape `(n_theta + 1,)`, static.
    kind
        One of `"w"`, `"gamma_t"`, `"xi_plus"`, `"xi_minus"`.

    Returns
    -------
    Array of shape `(..., n_theta)`; linear in `cl`, so differentiable.
    """
    lmax = cl.shape[-1] - 1
    edges = tuple(float(t) for t in np.asarray(theta_edges))
    return cl @ jnp.asarray(_correlation_matrix(edges, lmax, kind)).T


@lru_cache(maxsize=16)
def _correlation_matrix(theta_edges: tuple[float, ...], lmax: int, kind: str) -> np.ndarray:
    """`(n_theta, lmax + 1)` matrix of bin-averaged `(2 ell + 1) / (4 pi) d^ell_{m1 m2}`.

    The Wigner d-functions follow the three-term recurrence in `ell` (stable for all
    `ell`), evaluated on Gauss-Legendre nodes in `cos(theta)` within each bin, with enough
    nodes to resolve `lmax` oscillations across the widest bin.
    """
    m1, m2 = _SPINS[kind]
    edges = np.radians(np.asarray(theta_edges))
    x_lo, x_hi = np.cos(edges[1:]), np.cos(edges[:-1])
    n_gl = int(max(16, math.ceil(2.0 * lmax * np.max(np.diff(edges)) / np.pi) + 16))
    gx, gw = np.polynomial.legendre.leggauss(n_gl)
    x = 0.5 * (x_hi - x_lo)[:, None] * gx[None, :] + 0.5 * (x_hi + x_lo)[:, None]
    w = gw[None, :] / 2.0  # each row sums to one: the sin(theta)-weighted bin average

    out = np.zeros((len(x_lo), lmax + 1))
    l0 = max(abs(m1), abs(m2))
    if l0 == 0:
        d_prev, d_cur = np.zeros_like(x), np.ones_like(x)
    elif (m1, m2) == (2, 2):
        d_prev, d_cur = np.zeros_like(x), ((1.0 + x) / 2.0) ** 2
    elif (m1, m2) == (2, -2):
        d_prev, d_cur = np.zeros_like(x), ((1.0 - x) / 2.0) ** 2
    else:
        d_prev, d_cur = np.zeros_like(x), np.sqrt(3.0 / 8.0) * (1.0 - x * x)
    for l in range(l0, lmax + 1):
        out[:, l] = (2 * l + 1) / (4.0 * np.pi) * np.sum(w * d_cur, axis=1)
        if l == lmax:
            break
        if l == 0:
            d_prev, d_cur = d_cur, x.copy()
            continue
        a = (2 * l + 1) * (l * (l + 1) * x - m1 * m2)
        b = (l + 1) * math.sqrt((l * l - m1 * m1) * (l * l - m2 * m2))
        c = l * math.sqrt(((l + 1) ** 2 - m1 * m1) * ((l + 1) ** 2 - m2 * m2))
        d_prev, d_cur = d_cur, (a * d_cur - b * d_prev) / c
    return out


def bandpower_windows(ell_edges: ArrayLike, lmax: int) -> np.ndarray:
    """Top-hat band-power windows with equal weight per multipole, shape `(n_bands, lmax + 1)`.

    Band `b` averages `C_ell` over `ell_edges[b] <= ell < ell_edges[b + 1]`, as NaMaster's
    `NmtBin.from_edges`; band powers are `cl @ windows.T`.
    """
    ell = np.arange(lmax + 1)
    edges = np.asarray(ell_edges)
    inside = (ell[None, :] >= edges[:-1, None]) & (ell[None, :] < edges[1:, None])
    return inside / inside.sum(axis=1, keepdims=True)
