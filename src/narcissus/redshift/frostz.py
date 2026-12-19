"""Differentiable JAX ``frostz`` template-fitting photometric redshift forward model.

Implements the six-equation intrinsic-property-marginalized template likelihood of
``frostz`` in pure JAX so that photometry -> ``P(z)`` ->
tomographic ``n(z)`` -> 2D/3D clustering is end-to-end differentiable with respect
to fluxes, per-band zero-points, error parameters, template corrections, and
redshift priors:

1. **Corrected template SEDs** on a rest-frame log-wavelength hat basis ``H``::

       T_k(lam) = T0_k(lam) * exp(H(lam) @ (a0 + a_k))

2. **Redshifted band-averaged fluxes** with observed-frame log zero-points ``g``::

       Phi_{z,k,b} = exp(g_b) * sum_lam R_{z,b,lam} * T_{k,lam}

3. **Effective per-band flux variance** with error scaling ``alpha`` and fractional
   flux floor ``s``::

       V_{i,b} = (alpha_b * e_{i,b})^2 + (s_b * max(f_{i,b}, 0))^2

4. **Amplitude-marginalized template log-likelihood** (integrating over ``d ln A``)::

       ln p(f_i | z, k) = -0.5 * chi2(A_hat) + ln clip(sigma_A / A_hat, 1e-5, 1)

5. **Redshift and template prior** ``ln pi(z, k | m)`` supporting:
   - ``"flat"``: template weights only, flat in ``z``.
   - ``"learnt"``: colour-group softmax ``P(g | m)`` and Benitez/BPZ-style
     ``z^alpha * exp(-(z / z0(m))^beta)`` per colour group.
   - Optional pure **geometric comoving-volume prior**
     ``P_vol(z) propto min(z / z_cap, 1)^gamma`` (cuts low-z multimodal shelf
     and downward plume with zero magnitude or colour dependence).

6. **Posterior ``P(z | f, m)``**, summaries (mean, std, quantiles, mode, odds, PIT),
   smooth differentiable tomographic ``n(z)`` stacking, and conditional + generative
   training objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

# ---------------------------------------------------------------------------
# 1. Precomputed grids, basis functions, IGM, and filter responses
# ---------------------------------------------------------------------------


# @sc [decision:redshift_calibration.photometric_nz_method]
def make_zgrid(
    zmax: float = 3.5,
    step: float = 0.008,
    zmin: float = 0.005,
) -> np.ndarray:
    """Log-spaced redshift grid ``exp(arange(ln(1+zmin), ln(1+zmax), step)) - 1``."""
    return np.expm1(np.arange(np.log1p(zmin), np.log1p(zmax), step))


def trap_weights(zg: np.ndarray | jax.Array) -> jax.Array:
    """Trapezoidal integration weights on a 1D redshift grid ``zg``."""
    z = jnp.asarray(zg)
    mid = 0.5 * (z[2:] - z[:-2])
    first = 0.5 * (z[1:2] - z[0:1])
    last = 0.5 * (z[-1:] - z[-2:-1])
    return jnp.concatenate([first, mid, last], axis=0)


def madau_igm(lam_obs_um: np.ndarray, z: float) -> np.ndarray:
    """Madau (1995) mean Lyman-series IGM transmission at observed wavelength (um)."""
    lo = np.asarray(lam_obs_um, dtype=np.float64) * 1e4
    tau = np.zeros_like(lo)
    for lj, aj in (
        (1216.0, 0.0036),
        (1026.0, 0.0017),
        (973.0, 0.0012),
        (950.0, 0.00093),
    ):
        tau += np.where(lo < lj * (1.0 + z), aj * (lo / lj) ** 3.46, 0.0)
    return np.exp(-tau)


def hat_basis(
    wave_um: np.ndarray,
    lmin_um: float = 0.0912,
    lmax_um: float = 1.2,
    step: float = 0.05,
    *,
    dtype=np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear hat basis ``H`` ``(nlam, n_knots)`` in ``ln(wave_um)``.

    Returns
    -------
    H : (nlam, n_knots) ndarray
        Basis evaluation matrix whose rows sum to 1 inside ``[lmin_um, lmax_um]``.
    knots_um : (n_knots,) ndarray
        Knot wavelengths in microns.
    """
    x = np.log(np.asarray(wave_um, dtype=np.float64))
    knots = np.arange(np.log(lmin_um), np.log(lmax_um) + step, step)
    H = np.zeros((len(x), len(knots)), dtype=dtype)
    idx = np.clip(np.searchsorted(knots, x) - 1, 0, len(knots) - 2)
    t = np.clip((x - knots[idx]) / step, 0.0, 1.0)
    rows = np.arange(len(x))
    H[rows, idx] = (1.0 - t).astype(dtype)
    H[rows, idx + 1] = t.astype(dtype)
    return H, np.exp(knots)


def colour_groups(
    wave_um: np.ndarray,
    t0: np.ndarray,
    n_groups: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition templates into ``n_groups`` equal-size rest-frame colour groups.

    Templates are ranked blue-to-red by ``-2.5 log10(F_nu(0.36 um) / F_nu(0.62 um))``.
    """
    w = np.asarray(wave_um, dtype=np.float64)
    t = np.asarray(t0, dtype=np.float64)
    blue = t[:, (w > 0.33) & (w < 0.39)].mean(axis=1)
    red = t[:, (w > 0.56) & (w < 0.68)].mean(axis=1)
    colour = -2.5 * np.log10(np.maximum(blue, 1e-30) / np.maximum(red, 1e-30))
    rank = np.argsort(np.argsort(colour))
    grp = (rank * n_groups // len(colour)).astype(np.int64)
    return grp, colour


def compute_band_response(
    wave_um: np.ndarray,
    zg: np.ndarray,
    filters: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    apply_igm: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """Photon-counting band response matrix ``R`` of shape ``(nz, B, nlam)``.

    Parameters
    ----------
    wave_um : (nlam,) array
        Log-spaced rest-frame wavelength grid in microns.
    zg : (nz,) array
        Redshift grid nodes.
    filters : sequence of (lam_um, transmission)
        One ``(wavelength_um, throughput)`` pair per photometric band.
    apply_igm : bool
        Multiply by Madau (1995) Lyman-series IGM transmission (default ``True``).
    """
    w = np.asarray(wave_um, dtype=np.float64)
    z_arr = np.asarray(zg, dtype=np.float64)
    dln = float(np.log(w[1] / w[0]))
    R = np.zeros((len(z_arr), len(filters), len(w)), dtype=dtype)
    for b, (lam_um, s_raw) in enumerate(filters):
        lam = np.asarray(lam_um, dtype=np.float64)
        s = np.clip(np.asarray(s_raw, dtype=np.float64), 0.0, None)
        norm = float(np.trapezoid(s / lam, lam))
        for i, z in enumerate(z_arr):
            lo = w * (1.0 + z)
            trans = np.interp(lo, lam, s, left=0.0, right=0.0)
            if apply_igm:
                trans = trans * madau_igm(lo, float(z))
            R[i, b] = (trans * dln / norm).astype(dtype)
    return R


def load_filter_dat(path: str | Path, *, wave_scale_to_um: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Load a two-column ASCII filter transmission file (default Angstroms -> um)."""
    d = np.loadtxt(path)
    return d[:, 0] * wave_scale_to_um, np.clip(d[:, 1], 0.0, None)


def reference_magnitude(
    flux: np.ndarray | jax.Array,
    ok: np.ndarray | jax.Array,
    *,
    band_priority: Sequence[int] = (2, 3, 1),
    zp_ab: float = 23.9,
    m0: float = 22.0,
    mclip: tuple[float, float] = (17.0, 26.5),
) -> jax.Array:
    """Reference AB magnitude with band fallback (e.g. UNIONS ``r -> i -> g``)."""
    f = jnp.asarray(flux)
    ok_b = jnp.asarray(ok, dtype=bool)
    m = jnp.full((f.shape[0],), jnp.nan, dtype=f.dtype)
    for b in band_priority:
        use = jnp.isnan(m) & ok_b[:, b]
        # Mask before arithmetic so NaN/inf in masked bands cannot poison reverse-mode grads
        fb_safe = jnp.where(ok_b[:, b], f[:, b], 1.0)
        mb = zp_ab - 2.5 * jnp.log10(jnp.maximum(fb_safe, 1e-3))
        m = jnp.where(use, mb, m)
    m = jnp.where(jnp.isnan(m), jnp.asarray(m0, dtype=f.dtype), m)
    return jnp.clip(m, mclip[0], mclip[1])


# ---------------------------------------------------------------------------
# 2. JAX Pytrees: Grid, Parameters, Geometric Volume Prior
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FrostzGrid:
    """Precomputed template library, redshift grid, hat basis, and band responses.

    Attributes
    ----------
    zg : (nz,) array
        Redshift grid nodes.
    lntw : (nz,) array
        Log trapezoidal integration weights ``ln(tw)``.
    ln_t0 : (K, nlam) array
        Log base template fluxes normalized to unit median over ``0.4-1.0 um``.
    H : (nlam, nb) array
        Rest-frame log-wavelength hat basis.
    R : (nz, B, nlam) array
        Photon-counting band response matrix.
    grp : (K,) int array
        Colour-group index ``0..n_groups-1`` for each template.
    n_groups : int
        Number of colour groups ``G``.
    m0 : float
        Pivot magnitude for the learnt redshift prior.
    """

    zg: jax.Array
    lntw: jax.Array
    ln_t0: jax.Array
    H: jax.Array
    R: jax.Array
    grp: jax.Array
    n_groups: int = 6
    m0: float = 22.0

    @property
    def n_z(self) -> int:
        return int(self.zg.shape[0])

    @property
    def n_templates(self) -> int:
        return int(self.ln_t0.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.R.shape[1])

    @property
    def n_knots(self) -> int:
        return int(self.H.shape[1])

    def tree_flatten(self):
        return (self.zg, self.lntw, self.ln_t0, self.H, self.R, self.grp), (
            self.n_groups,
            self.m0,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        zg, lntw, ln_t0, H, R, grp = children
        n_groups, m0 = aux
        return cls(zg=zg, lntw=lntw, ln_t0=ln_t0, H=H, R=R, grp=grp, n_groups=n_groups, m0=m0)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FrostzParams:
    """Differentiable parameters of the ``frostz`` forward model.

    Attributes
    ----------
    a : (K, nb) array
        Per-template rest-frame log-flux basis coefficients.
    a0 : (nb,) array
        Shared rest-frame log-flux basis coefficients.
    g : (B,) array
        Per-band observed-frame log zero-point multipliers.
    ln_alpha : (B,) array
        Log per-band flux-error scaling factors.
    ln_sig : (B,) array
        Log per-band fractional flux error floors.
    ln_w : (K,) array
        Unnormalized log template weights.
    pc, pd, p_al, p_z0, p_zk, p_db : (G,) arrays
        Colour-group magnitude-dependent redshift prior parameters:
        ``P(g | m) = softmax(pc + pd * (m - m0))``,
        ``p(z | g, m) propto z^alpha * exp(-(z / z0(m))^beta)`` with
        ``alpha = exp(p_al)``, ``beta = alpha * exp(p_db)``,
        ``z0(m) = max(softplus(p_z0 + p_zk * (m - m0)), 0.02)``.
    """

    a: jax.Array
    a0: jax.Array
    g: jax.Array
    ln_alpha: jax.Array
    ln_sig: jax.Array
    ln_w: jax.Array
    pc: jax.Array
    pd: jax.Array
    p_al: jax.Array
    p_z0: jax.Array
    p_zk: jax.Array
    p_db: jax.Array

    def tree_flatten(self):
        return (
            self.a,
            self.a0,
            self.g,
            self.ln_alpha,
            self.ln_sig,
            self.ln_w,
            self.pc,
            self.pd,
            self.p_al,
            self.p_z0,
            self.p_zk,
            self.p_db,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    @classmethod
    def zeros(
        cls,
        n_templates: int,
        n_knots: int,
        n_bands: int,
        n_groups: int = 6,
        *,
        sig0: float = 0.03,
        dtype=jnp.float32,
    ) -> FrostzParams:
        """Default initial parameters matching standalone ``frostz``."""
        return cls(
            a=jnp.zeros((n_templates, n_knots), dtype=dtype),
            a0=jnp.zeros((n_knots,), dtype=dtype),
            g=jnp.zeros((n_bands,), dtype=dtype),
            ln_alpha=jnp.zeros((n_bands,), dtype=dtype),
            ln_sig=jnp.full((n_bands,), float(np.log(sig0)), dtype=dtype),
            ln_w=jnp.zeros((n_templates,), dtype=dtype),
            pc=jnp.zeros((n_groups,), dtype=dtype),
            pd=jnp.zeros((n_groups,), dtype=dtype),
            p_al=jnp.full((n_groups,), float(np.log(2.0)), dtype=dtype),
            p_z0=jnp.full((n_groups,), 0.5, dtype=dtype),
            p_zk=jnp.full((n_groups,), 0.1, dtype=dtype),
            p_db=jnp.zeros((n_groups,), dtype=dtype),
        )

    @classmethod
    def from_npz(cls, path: str | Path, *, dtype=None) -> FrostzParams:
        """Load trained parameters from a standalone ``frostz`` ``params.npz`` file."""
        cast = (lambda x: jnp.asarray(x, dtype=dtype)) if dtype is not None else jnp.asarray
        with np.load(path, allow_pickle=False) as z:
            return cls(
                a=cast(z["a"]),
                a0=cast(z["a0"]),
                g=cast(z["g"]),
                ln_alpha=cast(z["lnalpha"]),
                ln_sig=cast(z["lnsig"]),
                ln_w=cast(z["lnw"]),
                pc=cast(z["pc"]),
                pd=cast(z["pd"]),
                p_al=cast(z["pal"]),
                p_z0=cast(z["pz0"]),
                p_zk=cast(z["pzk"]),
                p_db=cast(z["pdb"]),
            )

    def to_npz(self, path: str | Path) -> None:
        """Save parameters in standalone ``frostz`` ``params.npz`` format."""
        np.savez(
            path,
            a=np.asarray(self.a),
            a0=np.asarray(self.a0),
            g=np.asarray(self.g),
            lnalpha=np.asarray(self.ln_alpha),
            lnsig=np.asarray(self.ln_sig),
            lnw=np.asarray(self.ln_w),
            pc=np.asarray(self.pc),
            pd=np.asarray(self.pd),
            pal=np.asarray(self.p_al),
            pz0=np.asarray(self.p_z0),
            pzk=np.asarray(self.p_zk),
            pdb=np.asarray(self.p_db),
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GeometricVolumePrior:
    """Pure geometric comoving-volume prior ``P(z) propto min(z / z_cap, 1)^gamma``.

    Suppresses low-redshift multimodal posterior collapse (shelf and downward
    plume) with zero magnitude or colour dependence. Default ``z_cap=0.10,
    gamma=2.0`` cuts the LSx low-z shelf by 83% and deep plume by 61% while
    leaving overall ``sigma_NMAD`` unchanged.
    """

    z_cap: jax.Array | float = 0.10
    gamma: jax.Array | float = 2.0

    def log_weight(self, zg: jax.Array) -> jax.Array:
        """Unnormalized log prior weight ``gamma * ln(min(z / z_cap, 1))``."""
        z = jnp.asarray(zg)
        z_cap = jnp.asarray(self.z_cap, dtype=z.dtype)
        gamma = jnp.asarray(self.gamma, dtype=z.dtype)
        ratio = jnp.minimum(jnp.maximum(z, 1e-12) / z_cap, 1.0)
        return gamma * jnp.log(ratio)

    def tree_flatten(self):
        return (self.z_cap, self.gamma), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        z_cap, gamma = children
        return cls(z_cap=z_cap, gamma=gamma)


# ---------------------------------------------------------------------------
# 3. Core 6-equation differentiable forward model
# ---------------------------------------------------------------------------


def template_spectra(grid: FrostzGrid, params: FrostzParams) -> jax.Array:
    """Eq. 1: Corrected rest-frame template spectra ``T`` of shape ``(K, nlam)``."""
    return jnp.exp(grid.ln_t0 + (params.a + params.a0[None, :]) @ grid.H.T)


def template_fluxes(grid: FrostzGrid, params: FrostzParams) -> jax.Array:
    """Eq. 2: Redshifted band-averaged template fluxes ``Phi`` of shape ``(nz, K, B)``."""
    T = template_spectra(grid, params)
    # R: (nz, B, nlam), T: (K, nlam) -> (nz, K, B)
    phi = jnp.einsum("zbl,kl->zkb", grid.R, T)
    return phi * jnp.exp(params.g)[None, None, :]


def prepare_photometry(
    flux: jax.Array,
    err: jax.Array,
    ok: jax.Array,
    params: FrostzParams,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Eq. 3: Effective variances and precision-weighted photometry.

    Returns
    -------
    wf : (N, B) array
        Precision-weighted fluxes ``w * f`` (zero where ``~ok``).
    w : (N, B) array
        Inverse effective variances ``1 / V`` (zero where ``~ok``).
    q : (N,) array
        Weighted data norm ``sum_b w * f^2``.
    logdet_v : (N,) array
        Sum of ``ln V_{i,b}`` over valid bands ``ok``.
    """
    f = jnp.asarray(flux)
    e = jnp.asarray(err, dtype=f.dtype)
    ok_b = jnp.asarray(ok, dtype=bool)
    # Double-where guard: mask inputs before arithmetic so NaN/inf in ~ok bands yield 0 grad
    ff = jnp.where(ok_b, f, jnp.zeros_like(f))
    ee = jnp.where(ok_b, e, jnp.ones_like(e))
    alpha = jnp.exp(params.ln_alpha)[None, :]
    sig = jnp.exp(params.ln_sig)[None, :]
    f_pos = jnp.maximum(ff, 0.0)
    v_raw = (ee * alpha) ** 2 + (f_pos * sig) ** 2
    v = jnp.where(ok_b, v_raw, jnp.ones_like(v_raw))
    w = jnp.where(ok_b, 1.0 / v, jnp.zeros_like(v))
    wf = w * ff
    q = jnp.sum(wf * ff, axis=1)
    logdet_v = jnp.sum(jnp.where(ok_b, jnp.log(v), jnp.zeros_like(v)), axis=1)
    return wf, w, q, logdet_v


def log_likelihood_zk(
    phi: jax.Array,
    wf: jax.Array,
    w: jax.Array,
    q: jax.Array,
    *,
    eps_den: float = 1e-30,
    min_ratio: float = 1e-5,
) -> jax.Array:
    """Eq. 4: Amplitude-marginalized template log-likelihood ``ln p(f | z, k)``.

    Computes ``(N, nz, K)`` via two dense GEMMs over the band axis ``B``.
    """
    nz, n_k, n_b = phi.shape
    phi_2d = phi.reshape(nz * n_k, n_b)
    # (N, B) @ (B, nz*K) -> (N, nz, K)
    num = (wf @ phi_2d.T).reshape(-1, nz, n_k)
    den = jnp.maximum((w @ (phi_2d * phi_2d).T).reshape(-1, nz, n_k), eps_den)
    sA = jax.lax.rsqrt(den)
    A = jnp.maximum(num / den, sA)
    chi2 = q[:, None, None] - 2.0 * A * num + (A * A) * den
    ratio = jnp.clip(sA / A, min_ratio, 1.0)
    return -0.5 * chi2 + jnp.log(ratio)


def log_prior_zk(
    grid: FrostzGrid,
    params: FrostzParams,
    ref_mag: jax.Array | None = None,
    *,
    prior: str = "flat",
    volume_prior: GeometricVolumePrior | None = None,
) -> jax.Array:
    """Eq. 5: Log prior ``ln pi(z, k | m)`` broadcastable to ``(N, nz, K)``.

    Parameters
    ----------
    prior : ``"flat"`` or ``"learnt"``
        ``"flat"`` uses only template weights ``log_softmax(ln_w)``.
        ``"learnt"`` uses colour-group softmax ``P(g | m)`` and generalized
        BPZ-style ``z^alpha * exp(-(z / z0(m))^beta)`` per colour group.
    volume_prior : GeometricVolumePrior, optional
        If supplied, multiplies the redshift prior by ``min(z / z_cap, 1)^gamma``
        and re-normalizes over ``z`` with ``grid.lntw``.
    """
    if prior == "flat":
        ln_p = jax.nn.log_softmax(params.ln_w, axis=0)[None, None, :]  # (1, 1, K)
        if volume_prior is not None:
            ln_vol = volume_prior.log_weight(grid.zg)
            ln_vol = ln_vol - jax.scipy.special.logsumexp(ln_vol + grid.lntw, axis=0)
            ln_p = ln_p + ln_vol[None, :, None]
        return ln_p

    if prior != "learnt":
        raise ValueError(f"Unknown prior kind {prior!r}; expected 'flat' or 'learnt'.")
    if ref_mag is None:
        raise ValueError("ref_mag is required when prior='learnt'.")

    m = jnp.asarray(ref_mag, dtype=grid.zg.dtype)
    mt = m[:, None] - grid.m0  # (N, 1)
    ln_pg = jax.nn.log_softmax(params.pc[None, :] + params.pd[None, :] * mt, axis=1)  # (N, G)
    al = jnp.exp(params.p_al)[None, None, :]  # (1, 1, G)
    z0 = jnp.maximum(
        jax.nn.softplus(params.p_z0[None, :] + params.p_zk[None, :] * mt), 0.02
    )[:, None, :]  # (N, 1, G)
    zz = jnp.maximum(grid.zg, 1e-12)[None, :, None]  # (1, nz, 1)
    beta = al * jnp.exp(params.p_db)[None, None, :]  # (1, 1, G)
    ln_pz = al * jnp.log(zz) - (zz / z0) ** beta  # (N, nz, G)
    if volume_prior is not None:
        ln_pz = ln_pz + volume_prior.log_weight(grid.zg)[None, :, None]
    ln_pz = ln_pz - jax.scipy.special.logsumexp(
        ln_pz + grid.lntw[None, :, None], axis=1, keepdims=True
    )

    # Within-group normalized template weights (exact, no 1e-30 leakage)
    grp = jnp.asarray(grid.grp, dtype=jnp.int32)
    mask = grp[:, None] == jnp.arange(grid.n_groups, dtype=jnp.int32)[None, :]  # (K, G)
    masked_lnw = jnp.where(mask, params.ln_w[:, None], -jnp.inf)
    grp_lse = jax.scipy.special.logsumexp(masked_lnw, axis=0)  # (G,)
    ln_w_in_grp = params.ln_w - grp_lse[grp]  # (K,)
    return (ln_pg[:, None, :] + ln_pz)[:, :, grp] + ln_w_in_grp[None, None, :]


def log_posterior_z(
    grid: FrostzGrid,
    params: FrostzParams,
    flux: jax.Array,
    err: jax.Array,
    ok: jax.Array,
    ref_mag: jax.Array | None = None,
    *,
    prior: str = "flat",
    volume_prior: GeometricVolumePrior | None = None,
    phi: jax.Array | None = None,
    return_aux: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Eq. 6: Normalized log posterior density ``ln p(z | f, m)`` of shape ``(N, nz)``.

    Normalized so that ``sum_z exp(ln_pz) * tw == 1`` for every object.
    """
    if phi is None:
        phi = template_fluxes(grid, params)
    wf, w, q, logdet_v = prepare_photometry(flux, err, ok, params)
    lnl = log_likelihood_zk(phi, wf, w, q)
    lnp_zk = lnl + log_prior_zk(grid, params, ref_mag, prior=prior, volume_prior=volume_prior)
    ln_unnorm = jax.scipy.special.logsumexp(lnp_zk, axis=2)  # (N, nz)
    ln_norm = jax.scipy.special.logsumexp(ln_unnorm + grid.lntw[None, :], axis=1, keepdims=True)
    ln_pz = ln_unnorm - ln_norm
    if not return_aux:
        return ln_pz
    best_lnl = jnp.max(lnl, axis=(1, 2))
    k_best = jnp.argmax(jnp.max(lnp_zk, axis=1), axis=1)
    return ln_pz, {
        "ln_unnorm": ln_unnorm,
        "logdet_v": logdet_v,
        "chi2_min": -2.0 * best_lnl,
        "k_best": k_best,
    }


def posterior_z(
    grid: FrostzGrid,
    params: FrostzParams,
    flux: jax.Array,
    err: jax.Array,
    ok: jax.Array,
    ref_mag: jax.Array | None = None,
    *,
    prior: str = "flat",
    volume_prior: GeometricVolumePrior | None = None,
    phi: jax.Array | None = None,
) -> jax.Array:
    """Normalized posterior density ``p(z | f, m)`` of shape ``(N, nz)``."""
    return jnp.exp(
        log_posterior_z(
            grid,
            params,
            flux,
            err,
            ok,
            ref_mag,
            prior=prior,
            volume_prior=volume_prior,
            phi=phi,
        )
    )


# ---------------------------------------------------------------------------
# 4. Posterior summaries & differentiable tomographic n(z) bridge
# ---------------------------------------------------------------------------


def posterior_summaries(
    ln_pz: jax.Array,
    zg: jax.Array,
    tw: jax.Array | None = None,
    z_true: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Compute point estimates, quantiles, odds, and optional PIT from ``ln_pz``.

    ``zmean``, ``zstd``, and quantiles (``z025``, ``z16``, ``z50``, ``z84``,
    ``z975``) are differentiable with respect to ``ln_pz`` (piecewise-linear
    CDF inversion for quantiles; exact smooth expectations for ``zmean`` and
    ``zstd``).
    """
    z = jnp.asarray(zg)
    w = trap_weights(z) if tw is None else jnp.asarray(tw, dtype=z.dtype)
    lnp = jnp.asarray(ln_pz, dtype=z.dtype)
    shifted = lnp - jnp.max(lnp, axis=1, keepdims=True)
    p_unnorm = jnp.exp(shifted) * w[None, :]
    tot = jnp.sum(p_unnorm, axis=1, keepdims=True)
    fail = (~jnp.isfinite(tot[:, 0])) | (tot[:, 0] <= 0.0)
    safe_tot = jnp.where(fail[:, None], 1.0, tot)
    p = jnp.where(fail[:, None], 1.0 / z.shape[0], p_unnorm / safe_tot)

    cdf = jnp.cumsum(p, axis=1) - 0.5 * p
    n_obj, n_z = cdf.shape
    rows = jnp.arange(n_obj)
    out: dict[str, jax.Array] = {}
    for name, qv in (
        ("z025", 0.025),
        ("z16", 0.16),
        ("z50", 0.50),
        ("z84", 0.84),
        ("z975", 0.975),
    ):
        j = jnp.clip(jnp.sum(cdf < qv, axis=1), 1, n_z - 1)
        c0 = cdf[rows, j - 1]
        c1 = cdf[rows, j]
        frac = (qv - c0) / jnp.maximum(c1 - c0, 1e-12)
        out[name] = z[j - 1] + frac * (z[j] - z[j - 1])

    zmean = p @ z
    zvar = jnp.sum(p * (z[None, :] - zmean[:, None]) ** 2, axis=1)
    out["zmean"] = zmean
    out["zstd"] = jnp.sqrt(jnp.maximum(zvar, 1e-12))

    jm = jnp.argmax(p / w[None, :], axis=1)
    z_ml = z[jm]
    out["z_ml"] = z_ml
    out["odds"] = jnp.sum(
        (jnp.abs(z[None, :] - z_ml[:, None]) <= 0.06 * (1.0 + z_ml[:, None])) * p,
        axis=1,
    )
    out["fail"] = fail

    if z_true is not None:
        zs = jnp.asarray(z_true, dtype=z.dtype)
        j = jnp.clip(jnp.searchsorted(z, zs), 1, n_z - 1)
        c0 = cdf[rows, j - 1]
        c1 = cdf[rows, j]
        out["pit"] = jnp.clip(
            c0 + (zs - z[j - 1]) / (z[j] - z[j - 1]) * (c1 - c0), 0.0, 1.0
        )
    return out


def tomographic_nz(
    pz: jax.Array,
    tw: jax.Array,
    z_point: jax.Array,
    bin_edges: jax.Array,
    *,
    weights: jax.Array | None = None,
    temperature: float | None = None,
    eps: float = 1e-12,
) -> tuple[jax.Array, jax.Array]:
    """Stack per-galaxy posteriors ``pz`` into tomographic ``n_b(z)`` bins.

    Parameters
    ----------
    pz : (N, nz) array
        Normalized posterior densities ``p(z_i | f_i)``.
    tw : (nz,) array
        Trapezoidal weights on the redshift grid.
    z_point : (N,) array
        Point estimate per galaxy used for tomographic bin assignment (e.g.
        ``zmean`` or ``z50``).
    bin_edges : (n_bins + 1,) array
        Monotonic tomographic bin edges.
    weights : (N,) array, optional
        Per-galaxy lensing or clustering weights (defaults to ones).
    temperature : float, optional
        If ``None``, uses hard indicator bin assignment. If positive, uses
        smooth sigmoid bin membership
        ``sigmoid((z - lo) / T) - sigmoid((z - hi) / T)`` so the entire
        photometry -> ``P(z)`` -> tomographic ``n(z)`` chain is smooth and
        differentiable via ``jax.grad`` / ``jax.jacrev``.

    Returns
    -------
    nz_bins : (n_bins, nz) array
        Normalized redshift distribution ``n_b(z)`` in each tomographic bin
        (``sum_z nz_bins[b] * tw == 1`` for non-empty bins).
    bin_weights : (n_bins,) array
        Total galaxy weight assigned to each tomographic bin.
    """
    p = jnp.asarray(pz)
    w_z = jnp.asarray(tw, dtype=p.dtype)
    zp = jnp.asarray(z_point, dtype=p.dtype)
    edges = jnp.asarray(bin_edges, dtype=p.dtype)
    w_obj = jnp.ones((p.shape[0],), dtype=p.dtype) if weights is None else jnp.asarray(weights, dtype=p.dtype)

    lo = edges[:-1][None, :]  # (1, n_bins)
    hi = edges[1:][None, :]   # (1, n_bins)
    if temperature is None:
        mem = ((zp[:, None] >= lo) & (zp[:, None] < hi)).astype(p.dtype)
    else:
        inv_t = 1.0 / jnp.asarray(temperature, dtype=p.dtype)
        mem = jax.nn.sigmoid((zp[:, None] - lo) * inv_t) - jax.nn.sigmoid((zp[:, None] - hi) * inv_t)

    w_mem = mem * w_obj[:, None]  # (N, n_bins)
    bin_weights = jnp.sum(w_mem, axis=0)  # (n_bins,)
    stacked = w_mem.T @ p  # (n_bins, nz)
    norms = jnp.sum(stacked * w_z[None, :], axis=1, keepdims=True)
    nz_bins = stacked / jnp.maximum(norms, eps)
    return nz_bins, bin_weights


# @sc [decision:redshift_calibration.photometric_nz_method,label:adjoint] frostz-masked-ad-guard
# Double-jnp.where guards log and sqrt on masked/zero-flux entries so reverse-mode autodiff never produces NaN gradients.
def tomographic_weights(pz: ArrayLike, zg: ArrayLike, bin_edges: ArrayLike | Sequence[float]) -> jax.Array:
    """Probability of each galaxy to lie in each tomographic bin, ``w_gb = int_bin p_g(z) dz``.

    Used as weights, these put every galaxy in every bin its posterior reaches. Galaxy ``g``
    then contributes ``w_gb p_g(z)`` to the redshift distribution of bin ``b``, which is
    ``weights.T @ pz`` up to normalisation, and the bins share galaxies, so their shot noise
    is correlated (``shot_noise_matrix``). Any other weight per galaxy multiplies the rows.

    Parameters
    ----------
    pz : (N, nz) array
        Posterior densities ``p(z | f)`` of unit integral on ``zg``, from any photo-z code.
    zg : (nz,) array
        Redshift grid; ``p`` is linear between its points, so bin edges can fall anywhere.
    bin_edges : (n_bins + 1,) array
        Increasing bin edges.

    Returns
    -------
    weights : (N, n_bins) array
        Linear in ``pz``; differentiable with respect to ``pz`` and ``bin_edges``.
    """
    z, edges = jnp.asarray(zg), jnp.asarray(bin_edges)
    dz = jnp.diff(z)
    t = jnp.clip((edges[:, None] - z[:-1]) / dz, 0.0, 1.0)  # fraction of each grid interval below each edge
    cumulative = jnp.pad(dz * (t - 0.5 * t**2), ((0, 0), (0, 1))) + jnp.pad(dz * 0.5 * t**2, ((0, 0), (1, 0)))
    return jnp.asarray(pz) @ jnp.diff(cumulative, axis=0).T


def shot_noise_matrix(weights: ArrayLike, area: ArrayLike) -> jax.Array:
    """Shot-noise power between tomographic bins that share weighted galaxies.

    For overdensities ``delta_b = sum_g w_gb delta_D(n - n_g) / mean - 1``, Poisson sampling
    adds to every angular power spectrum ``C_ell^{ab}`` the constant

        ``N_ab = area * sum_g w_ga w_gb / (sum_g w_ga  sum_g w_gb)``,

    diagonal, with entries ``1 / n_b``, when each galaxy is in one bin only.

    Parameters
    ----------
    weights : (N, n_bins) array
        Weight of each galaxy in each bin (``tomographic_weights``, or 0 and 1).
    area : float
        Survey area in steradians.

    Returns
    -------
    noise : (n_bins, n_bins) array
        In steradians, the unit of the dimensionless spectra of ``cosmology.spectra``.
    """
    w = jnp.asarray(weights)
    total = jnp.sum(w, axis=0)
    return area * (w.T @ w) / (total[:, None] * total[None, :])


# ---------------------------------------------------------------------------
# 5. Differentiable training objective & smoothness regularization
# ---------------------------------------------------------------------------


def prior_penalty(
    params: FrostzParams,
    n_train: float,
    *,
    tau: float = 0.3,
    tau0: float = 0.5,
    tau_s: float = 0.05,
    tau_s0: float = 0.2,
    tau_g: float = 0.1,
) -> jax.Array:
    """Gaussian amplitude + second-difference smoothness penalty on ``(a, a0, g)``."""
    da = params.a[:, 2:] - 2.0 * params.a[:, 1:-1] + params.a[:, :-2]
    d0 = params.a0[2:] - 2.0 * params.a0[1:-1] + params.a0[:-2]
    pen = (
        0.5 * jnp.sum(params.a ** 2) / (tau ** 2)
        + 0.5 * jnp.sum(da ** 2) / (tau_s ** 2)
        + 0.5 * jnp.sum(params.a0 ** 2) / (tau0 ** 2)
        + 0.5 * jnp.sum(d0 ** 2) / (tau_s0 ** 2)
        + 0.5 * jnp.sum(params.g ** 2) / (tau_g ** 2)
    )
    return pen / jnp.asarray(n_train, dtype=params.a.dtype)


def training_loss(
    grid: FrostzGrid,
    params: FrostzParams,
    flux: jax.Array,
    err: jax.Array,
    ok: jax.Array,
    z_true: jax.Array,
    ref_mag: jax.Array | None = None,
    *,
    sample_weights: jax.Array | None = None,
    prior: str = "flat",
    volume_prior: GeometricVolumePrior | None = None,
    lam_cond: float = 1.0,
    lam_gen: float = 1.0,
    clip_cond: float = 8.0,
    clip_gen: float = 30.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Conditional + generative negative log-likelihood objective for ``frostz``."""
    phi = template_fluxes(grid, params)
    wf, w, q, logdet_v = prepare_photometry(flux, err, ok, params)
    lnl = log_likelihood_zk(phi, wf, w, q)
    lnp_zk = lnl + log_prior_zk(grid, params, ref_mag, prior=prior, volume_prior=volume_prior)
    L = jax.scipy.special.logsumexp(lnp_zk, axis=2)  # (N, nz)

    u = jnp.log1p(grid.zg)
    ut = jnp.log1p(jnp.asarray(z_true, dtype=grid.zg.dtype))
    j = jnp.clip(jnp.searchsorted(u, ut) - 1, 0, grid.n_z - 2)
    fr = jnp.clip((ut - u[j]) / (u[j + 1] - u[j]), 0.0, 1.0)
    rows = jnp.arange(L.shape[0])
    Lz = (1.0 - fr) * L[rows, j] + fr * L[rows, j + 1]

    ln_norm = jax.scipy.special.logsumexp(L + grid.lntw[None, :], axis=1)
    cond = jnp.maximum(Lz - ln_norm, -clip_cond)
    nb = jnp.maximum(jnp.sum(jnp.asarray(ok, dtype=L.dtype), axis=1), 1.0)
    gen = jnp.maximum((Lz - 0.5 * logdet_v) / nb, -clip_gen)

    wt = jnp.ones((L.shape[0],), dtype=L.dtype) if sample_weights is None else jnp.asarray(sample_weights, dtype=L.dtype)
    loss = -lam_cond * jnp.mean(wt * cond) - lam_gen * jnp.mean(wt * gen)
    return loss, {"cond": jnp.mean(cond), "gen": jnp.mean(gen)}


# ---------------------------------------------------------------------------
# 6. Convenience builders & batched evaluation
# ---------------------------------------------------------------------------


def build_grid(
    wave_um: np.ndarray,
    t0: np.ndarray,
    filters: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    zg: np.ndarray | None = None,
    n_groups: int = 6,
    lmin_um: float = 0.0912,
    lmax_um: float = 1.2,
    knot_step: float = 0.05,
    m0: float = 22.0,
    apply_igm: bool = True,
    dtype=jnp.float32,
) -> FrostzGrid:
    """Build a ``FrostzGrid`` from a rest-frame template library and filter curves."""
    w = np.asarray(wave_um, dtype=np.float64)
    keep = w <= lmax_um
    w = w[keep]
    t = np.asarray(t0[:, keep], dtype=np.float64)
    ref = np.median(t[:, (w > 0.4) & (w < 1.0)], axis=1, keepdims=True)
    t_norm = np.maximum(t / np.maximum(ref, 1e-30), 1e-8)

    z_arr = make_zgrid() if zg is None else np.asarray(zg, dtype=np.float64)
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    H, _ = hat_basis(w, lmin_um=lmin_um, lmax_um=lmax_um, step=knot_step, dtype=np_dtype)
    R = compute_band_response(w, z_arr, filters, apply_igm=apply_igm, dtype=np_dtype)
    grp, _ = colour_groups(w, t_norm, n_groups=n_groups)
    z_j = jnp.asarray(z_arr, dtype=dtype)
    lntw = jnp.log(trap_weights(z_j))
    return FrostzGrid(
        zg=z_j,
        lntw=lntw,
        ln_t0=jnp.asarray(np.log(t_norm), dtype=dtype),
        H=jnp.asarray(H, dtype=dtype),
        R=jnp.asarray(R, dtype=dtype),
        grp=jnp.asarray(grp, dtype=jnp.int32),
        n_groups=n_groups,
        m0=m0,
    )


def evaluate_catalog(
    grid: FrostzGrid,
    params: FrostzParams,
    flux: np.ndarray | jax.Array,
    err: np.ndarray | jax.Array,
    ok: np.ndarray | jax.Array,
    ref_mag: np.ndarray | jax.Array | None = None,
    *,
    prior: str = "flat",
    volume_prior: GeometricVolumePrior | None = None,
    batch_size: int = 1024,
    z_true: np.ndarray | None = None,
    return_pz: bool = False,
) -> dict[str, np.ndarray]:
    """JIT-compiled batched catalog inference returning NumPy summary arrays.

    Pads only the final partial batch so XLA compiles a single static shape.
    """
    n_total = len(flux)
    phi = template_fluxes(grid, params)
    tw = jnp.exp(grid.lntw)
    dtype = grid.zg.dtype
    use_mag = prior == "learnt"
    use_zt = z_true is not None
    if use_mag and ref_mag is None:
        raise ValueError("ref_mag is required when prior='learnt'.")

    @jax.jit
    def _step(f_b, e_b, ok_b, m_b, zt_b):
        ln_pz, aux = log_posterior_z(
            grid,
            params,
            f_b,
            e_b,
            ok_b,
            m_b if use_mag else None,
            prior=prior,
            volume_prior=volume_prior,
            phi=phi,
            return_aux=True,
        )
        sm = posterior_summaries(ln_pz, grid.zg, tw, zt_b if use_zt else None)
        sm["chi2_min"] = aux["chi2_min"]
        sm["k_best"] = aux["k_best"]
        if return_pz:
            sm["pz"] = jnp.exp(ln_pz)
        return sm

    chunks: dict[str, list[np.ndarray]] = {}
    for start in range(0, n_total, batch_size):
        stop = min(start + batch_size, n_total)
        n_cur = stop - start
        f_np = np.asarray(flux[start:stop])
        e_np = np.asarray(err[start:stop])
        ok_np = np.asarray(ok[start:stop])
        m_np = np.asarray(ref_mag[start:stop]) if use_mag else np.zeros((n_cur,), dtype=np.float32)
        zt_np = np.asarray(z_true[start:stop]) if use_zt else np.zeros((n_cur,), dtype=np.float32)

        if n_cur < batch_size:
            pad = batch_size - n_cur
            f_np = np.pad(f_np, ((0, pad), (0, 0)))
            e_np = np.pad(e_np, ((0, pad), (0, 0)), constant_values=1.0)
            ok_np = np.pad(ok_np, ((0, pad), (0, 0)), constant_values=False)
            m_np = np.pad(m_np, (0, pad), constant_values=grid.m0)
            zt_np = np.pad(zt_np, (0, pad), constant_values=0.5)

        res = _step(
            jnp.asarray(f_np, dtype=dtype),
            jnp.asarray(e_np, dtype=dtype),
            jnp.asarray(ok_np, dtype=bool),
            jnp.asarray(m_np, dtype=dtype),
            jnp.asarray(zt_np, dtype=dtype),
        )
        for k, v in res.items():
            chunks.setdefault(k, []).append(np.asarray(v[:n_cur]))

    return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}


__all__ = [
    "FrostzGrid",
    "FrostzParams",
    "GeometricVolumePrior",
    "build_grid",
    "colour_groups",
    "compute_band_response",
    "evaluate_catalog",
    "hat_basis",
    "load_filter_dat",
    "log_likelihood_zk",
    "log_posterior_z",
    "log_prior_zk",
    "madau_igm",
    "make_zgrid",
    "posterior_summaries",
    "posterior_z",
    "prepare_photometry",
    "prior_penalty",
    "reference_magnitude",
    "shot_noise_matrix",
    "template_fluxes",
    "template_spectra",
    "tomographic_nz",
    "tomographic_weights",
    "training_loss",
    "trap_weights",
]
