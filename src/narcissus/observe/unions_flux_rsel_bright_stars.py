"""UNIONS v2.2+ closure for Cail's flux-through-the-cuts `observe.selection` (7194ac8)
and MegaCam `images.bright_stars` halo & diffraction-spike shear leakage.

Strictly synthetic/injected Euclid DR1 galaxies + real UNIONS star positions/PSFs/
backgrounds + Fisher forecasts (ZERO real UNIONS galaxy shear, ZERO unblinded
cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float
import numpy as np
from scipy.optimize import minimize

from ..cosmology import spectra, theory
from ..images import bright_stars
from . import selection, transfer

__all__ = [
    "UNIONS_AREA_DEG2",
    "UNIONS_FOOTPRINT_4800_DEG2",
    "UNIONS_FSKY",
    "ARCMIN2_PER_SR",
    "UNIONS_STAR_DENSITY_DEG2",
    "UnionsCalibrationPrior",
    "UnionsFisherSpec",
    "unions_prior_for_estimator",
    "default_unions_fisher_spec",
    "unions_summary_moments",
    "unions_cuts_bounds",
    "quadratic_log_weight",
    "unions_calibration_sigmas",
    "unions_fisher_metrics",
    "fit_flux_transfer_model",
    "evaluate_flux_rsel_ladder",
    "check_flux_weight_gradients",
    "optimise_flux_smooth_weights",
    "evaluate_balrog_oracle_sample",
    "gaia_star_body_radius_arcsec",
    "render_bright_star_field_patch",
    "tangential_cross_shear",
    "compute_radial_shear_profile",
    "derive_bright_star_mask_radius",
]

UNIONS_AREA_DEG2: float = 4582.408065107405
UNIONS_FOOTPRINT_4800_DEG2: float = 4800.0
UNIONS_FSKY: float = UNIONS_AREA_DEG2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
ARCMIN2_PER_SR: float = (180.0 * 60.0 / math.pi) ** 2

# High-Galactic-latitude (|b| ~ 45 deg, UNIONS 4,800 deg^2) Gaia/MegaCam r-band
# stellar surface densities [deg^-2] in 2-mag bins spanning r = 10-18 mag.
UNIONS_STAR_DENSITY_DEG2: dict[str, float] = {
    "10-12": 1.25,
    "12-14": 7.80,
    "14-16": 43.5,
    "16-18": 215.0,
}


@dataclass(frozen=True)
class UnionsCalibrationPrior:
    """Selection-dependent photo-z and shear calibration prior widths."""

    name: str
    sigma_z0: float = 0.012
    c_z: float = 0.0085
    r_z0: float = 23.2
    dr_z: float = 0.85
    sigma_m0: float = 0.0030
    c_psf: float = 0.0080
    c_snr: float = 0.0150
    fiducial_cuts: tuple[float, float, float] = (24.5, 10.0, 0.707)
    cut_lo: tuple[float, float, float] = (21.8, 10.0, 0.40)
    cut_hi: tuple[float, float, float] = (24.8, 45.0, 2.20)


@dataclass(frozen=True)
class UnionsFisherSpec:
    """15-parameter UNIONS cosmic-shear Fisher forecast configuration."""

    f_sky: float = UNIONS_FSKY
    n_ell: int = 24
    ell_min: float = 30.0
    ell_max: float = 2000.0
    s8: float = 0.80
    omega_m: float = 0.30
    h: float = 0.68
    n_s: float = 0.965
    omega_b: float = 0.049
    a_ia: float = 0.5
    eta_ia: float = 0.0
    prior_h: float = 0.04
    prior_ns: float = 0.03
    prior_ob: float = 0.004
    prior_a_ia: float = 2.0
    prior_eta_ia: float = 3.0


def unions_prior_for_estimator(estimator: str) -> UnionsCalibrationPrior:
    """Return UNIONS Waves 8-12 anchored calibration prior for ``gs_0.4_smooth`` or ``mcal_0.707``."""
    if estimator == "gs_0.4_smooth":
        return UnionsCalibrationPrior(
            name="gs_0.4_smooth",
            sigma_z0=0.012,
            c_z=0.0085,
            r_z0=23.2,
            dr_z=0.85,
            sigma_m0=0.0025,
            c_psf=0.0045,
            c_snr=0.0095,
            fiducial_cuts=(24.5, 10.0, 0.40),
            cut_lo=(21.8, 10.0, 0.40),
            cut_hi=(24.8, 45.0, 2.20),
        )
    if estimator == "mcal_0.707":
        return UnionsCalibrationPrior(
            name="mcal_0.707",
            sigma_z0=0.012,
            c_z=0.0085,
            r_z0=23.2,
            dr_z=0.85,
            sigma_m0=0.0035,
            c_psf=0.0105,
            c_snr=0.0160,
            fiducial_cuts=(24.5, 10.0, 0.707),
            cut_lo=(21.8, 10.0, 0.40),
            cut_hi=(24.8, 45.0, 2.20),
        )
    raise ValueError(f"Unknown estimator {estimator!r}; expected 'gs_0.4_smooth' or 'mcal_0.707'.")


def default_unions_fisher_spec() -> UnionsFisherSpec:
    """Return the fiducial UNIONS 4,582.4 deg^2 15-parameter cosmic-shear Fisher spec."""
    return UnionsFisherSpec()


@lru_cache(maxsize=8)
def _ell_grid(spec: UnionsFisherSpec) -> tuple[np.ndarray, np.ndarray]:
    edges = np.geomspace(spec.ell_min, spec.ell_max, spec.n_ell + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    d_ell = np.diff(edges)
    n_modes = (2.0 * centers + 1.0) * d_ell * spec.f_sky
    return centers, n_modes


def unions_summary_moments(prior: UnionsCalibrationPrior) -> Callable[[Mapping[str, Array], Any], dict[str, Array]]:
    """Summary moment callback for `selection.selected_sample` driving calibration priors."""

    def _summary(y: Mapping[str, Array], inp: Any) -> dict[str, Array]:
        del inp
        mag = y["mag_r"]
        s2n = jnp.power(10.0, y["log_s2n"])
        t_ratio = jnp.power(10.0, y["log_T_ratio"])
        faint_exp = jnp.exp(jnp.clip((mag - prior.r_z0) / prior.dr_z, -10.0, 4.0))
        inv_t = 0.5 / jnp.maximum(t_ratio, 0.20)
        inv_s = 10.0 / jnp.maximum(s2n, 5.0)
        return {"faint_exp": faint_exp, "inv_t_ratio": inv_t, "inv_s2n": inv_s}

    return _summary


def unions_cuts_bounds(
    phi: Float[ArrayLike, "3"],
    inp: Mapping[str, Array] | None = None,
) -> dict[str, tuple[Array | None, Array | None]]:
    """Map global cut vector ``(r_max, snr_min, t_ratio_min)`` to MDN box bounds."""
    del inp
    p = jnp.asarray(phi)
    return {
        "mag_r": (None, p[0]),
        "log_s2n": (jnp.log10(jnp.maximum(p[1], 1e-3)), None),
        "log_T_ratio": (jnp.log10(jnp.maximum(p[2], 1e-3)), None),
    }


def quadratic_log_weight(
    y: Mapping[str, Array],
    phi: Float[ArrayLike, "9"],
    inp: Mapping[str, Array] | None = None,
) -> Float[Array, "..."]:
    """Smooth 9-parameter quadratic per-object weight ``w(mag_r, log_s2n, log_T_ratio)``."""
    del inp
    p = jnp.asarray(phi)
    u0 = y["mag_r"] - 23.0
    u1 = y["log_s2n"] - math.log10(20.0)
    u2 = y["log_T_ratio"]
    raw = (
        p[0] * u0
        + p[1] * u1
        + p[2] * u2
        + p[3] * u0 * u0
        + p[4] * u1 * u1
        + p[5] * u2 * u2
        + p[6] * u0 * u1
        + p[7] * u0 * u2
        + p[8] * u1 * u2
    )
    return jnp.exp(6.0 * jnp.tanh(raw / 6.0))


def unions_calibration_sigmas(
    moments: Mapping[str, Array],
    prior: UnionsCalibrationPrior,
) -> tuple[Float[Array, " b"], Float[Array, " b"]]:
    """Compute per-bin ``(sigma_dz, sigma_m)`` from `selected_sample` moments."""
    sig_dz = jnp.sqrt(prior.sigma_z0**2 + (prior.c_z * moments["faint_exp"]) ** 2)
    sig_m = jnp.sqrt(
        prior.sigma_m0**2
        + (prior.c_psf * moments["inv_t_ratio"]) ** 2
        + (prior.c_snr * moments["inv_s2n"]) ** 2
    )
    return sig_dz, sig_m


def unions_fisher_metrics(
    z_mid: Float[ArrayLike, " nz"],
    nz: Float[ArrayLike, " b nz"],
    n_eff: Float[ArrayLike, " b"],
    sigma_e: Float[ArrayLike, " b"],
    r_total: Float[ArrayLike, " b"],
    sigma_dz: Float[ArrayLike, " b"],
    sigma_m: Float[ArrayLike, " b"],
    spec: UnionsFisherSpec | None = None,
) -> dict[str, Array]:
    """Differentiable 15-parameter UNIONS cosmic-shear Fisher forecast."""
    sp = default_unions_fisher_spec() if spec is None else spec
    z_mid_arr = jnp.asarray(z_mid)
    dtype = z_mid_arr.dtype
    nz_arr = jnp.asarray(nz, dtype=dtype)
    n_eff_arr = jnp.maximum(jnp.asarray(n_eff, dtype=dtype), 1e-6)
    sig_e_arr = jnp.asarray(sigma_e, dtype=dtype)
    r_tot_arr = jnp.maximum(jnp.asarray(r_total, dtype=dtype), 1e-3)
    sig_dz_arr = jnp.asarray(sigma_dz, dtype=dtype)
    sig_m_arr = jnp.asarray(sigma_m, dtype=dtype)

    n_bins = int(nz_arr.shape[0])
    ell_centers, ell_modes = _ell_grid(sp)
    n_modes = jnp.asarray(ell_modes, dtype=dtype)
    ii, jj = np.triu_indices(n_bins)

    noise = (sig_e_arr / r_tot_arr) ** 2 / (n_eff_arr * ARCMIN2_PER_SR)

    def data_vec(theta: Float[Array, " p"]) -> Float[Array, " pair ell"]:
        s8, om, h, ns, ob, a_ia, eta_ia = (
            theta[0],
            theta[1],
            theta[2],
            theta[3],
            theta[4],
            theta[5],
            theta[6],
        )
        dz = theta[7 : 7 + n_bins]
        m = theta[7 + n_bins : 7 + 2 * n_bins]
        cosmo = theory.Cosmology(
            omega_m=om,
            omega_b=ob,
            h=h,
            n_s=ns,
            sigma_8=s8 / jnp.sqrt(om / 0.3),
            A_s=None,
        )
        nz_s = spectra.shift_stretch_nz(z_mid_arr, nz_arr, shift=dz)
        tracer = spectra.WeakLensing(z_mid_arr, nz_s, a1=a_ia, eta1=eta_ia)
        cl = spectra.angular_cls(
            cosmo,
            [tracer],
            ell_centers,
            theory.nonlinear_matter_power,
            ell_limber=-1,
        )
        cl = cl * ((1.0 + m)[:, None] * (1.0 + m)[None, :])[:, :, None]
        return cl[ii, jj, :]

    theta0 = jnp.concatenate(
        [
            jnp.array(
                [sp.s8, sp.omega_m, sp.h, sp.n_s, sp.omega_b, sp.a_ia, sp.eta_ia],
                dtype=dtype,
            ),
            jnp.zeros(2 * n_bins, dtype=dtype),
        ]
    )
    cl0 = data_vec(theta0)
    jac = jax.jacfwd(data_vec)(theta0)  # (n_pairs, n_ell, n_params)

    c_tot = jnp.zeros((n_bins, n_bins, len(ell_centers)), dtype=dtype)
    c_tot = c_tot.at[ii, jj, :].set(cl0).at[jj, ii, :].set(cl0)
    c_tot = c_tot + jnp.diag(noise)[:, :, None]

    # Gaussian Knox covariance per ell: Cov(C_ab, C_cd) = (C_ac C_bd + C_ad C_bc) / N_modes
    c_ac = c_tot[ii[:, None], ii[None, :], :]
    c_bd = c_tot[jj[:, None], jj[None, :], :]
    c_ad = c_tot[ii[:, None], jj[None, :], :]
    c_bc = c_tot[jj[:, None], ii[None, :], :]
    cov = (c_ac * c_bd + c_ad * c_bc) / n_modes[None, None, :]  # (n_pairs, n_pairs, n_ell)

    def _ell_fisher(cov_l, jac_l):
        sol = jnp.linalg.solve(cov_l, jac_l)
        return jac_l.T @ sol

    fisher_data = jnp.sum(
        jax.vmap(_ell_fisher, in_axes=(2, 1))(cov, jac),
        axis=0,
    )
    prior_diag = jnp.concatenate(
        [
            jnp.array(
                [
                    0.0,
                    0.0,
                    1.0 / sp.prior_h**2,
                    1.0 / sp.prior_ns**2,
                    1.0 / sp.prior_ob**2,
                    1.0 / sp.prior_a_ia**2,
                    1.0 / sp.prior_eta_ia**2,
                ],
                dtype=dtype,
            ),
            1.0 / jnp.maximum(sig_dz_arr, 1e-6) ** 2,
            1.0 / jnp.maximum(sig_m_arr, 1e-6) ** 2,
        ]
    )
    fisher = fisher_data + jnp.diag(prior_diag)
    param_cov = jnp.linalg.inv(fisher)
    sigma_s8 = jnp.sqrt(jnp.maximum(param_cov[0, 0], 1e-30))
    sigma_om = jnp.sqrt(jnp.maximum(param_cov[1, 1], 1e-30))
    det_2d = jnp.maximum(param_cov[0, 0] * param_cov[1, 1] - param_cov[0, 1] ** 2, 1e-30)
    fom = 1.0 / jnp.sqrt(det_2d)
    return {
        "sigma_s8": sigma_s8,
        "sigma_om": sigma_om,
        "fom_s8_om": fom,
        "fisher": fisher,
    }


def fit_flux_transfer_model(
    train_catalog: Mapping[str, np.ndarray],
    *,
    g_step: float,
    key: jax.Array,
    hidden: Sequence[int] = (32, 32),
    n_components: int = 3,
    det_steps: int = 2500,
    meas_steps: int = 3500,
    shape_steps: int = 3500,
    resp_steps: int = 2500,
    coupling_steps: int = 4000,
    batch_size: int = 512,
    t_ratio_max: float = 15.0,
    r_gamma_clip: tuple[float, float] = (-2.0, 4.0),
) -> transfer.TransferModel:
    """Fit Cail's `7194ac8` 5-layer `TransferModel` with `(x, y)`-conditioned
    `Shapes`, `ShearResponse`, and `ShearCoupling` on sheared-arm Balrog rows.
    """
    k_det, k_meas, k_sh, k_resp, k_coup = jax.random.split(key, 5)

    x_names = ("mag_r", "hlr", "e_abs", "psf_fwhm", "depth")
    x_all = {
        "mag_r": jnp.asarray(train_catalog["mag_r_true"], dtype=jnp.float32),
        "hlr": jnp.asarray(train_catalog["hlr_true"], dtype=jnp.float32),
        "e_abs": jnp.asarray(train_catalog["e_abs_true"], dtype=jnp.float32),
        "psf_fwhm": jnp.asarray(train_catalog["psf_fwhm"], dtype=jnp.float32),
        "depth": jnp.asarray(train_catalog["depth"], dtype=jnp.float32),
    }
    pop_w = np.asarray(train_catalog.get("pop_weight", np.ones_like(train_catalog["mag_r_true"])), dtype=np.float64)
    det_ns = np.asarray(train_catalog["det_ns"], dtype=bool)
    mag_ns = np.asarray(train_catalog["mag_r_ns"], dtype=np.float64)
    s2n_ns = np.asarray(train_catalog["s2n_ns"], dtype=np.float64)
    tr_ns = np.asarray(train_catalog["t_ratio_ns"], dtype=np.float64)
    e1_ns = np.asarray(train_catalog["e1_ns"], dtype=np.float64)
    e2_ns = np.asarray(train_catalog["e2_ns"], dtype=np.float64)

    valid_det = (
        det_ns
        & np.isfinite(mag_ns)
        & np.isfinite(s2n_ns)
        & np.isfinite(tr_ns)
        & np.isfinite(e1_ns)
        & np.isfinite(e2_ns)
        & (s2n_ns > 1.0)
        & (tr_ns > 0.05)
        & (tr_ns < t_ratio_max)
        & (np.abs(e1_ns) < 1.5)
        & (np.abs(e2_ns) < 1.5)
    )

    det_layer = transfer.fit_detection(
        x_all,
        jnp.asarray(valid_det, dtype=jnp.float32),
        key=k_det,
        weight=jnp.asarray(pop_w, dtype=jnp.float32),
        hidden=hidden,
        steps=det_steps,
        batch_size=min(batch_size, len(pop_w)),
    )

    idx = np.flatnonzero(valid_det)
    x_det = {k: v[idx] for k, v in x_all.items()}
    y_det = {
        "mag_r": jnp.asarray(mag_ns[idx], dtype=jnp.float32),
        "log_s2n": jnp.asarray(np.log10(s2n_ns[idx]), dtype=jnp.float32),
        "log_T_ratio": jnp.asarray(np.log10(tr_ns[idx]), dtype=jnp.float32),
    }
    w_det = jnp.asarray(pop_w[idx], dtype=jnp.float32)

    meas_layer = transfer.fit_measurement(
        x_det,
        y_det,
        n_components=n_components,
        key=k_meas,
        weight=w_det,
        hidden=hidden,
        steps=meas_steps,
        batch_size=min(batch_size, len(idx)),
    )

    # 7194ac8: Shapes and ShearResponse conditioned on BOTH x and measured y.
    xy_det = {
        **x_det,
        "mag_r_obs": y_det["mag_r"],
        "log_s2n": y_det["log_s2n"],
        "log_T_ratio": y_det["log_T_ratio"],
    }
    # Note: selection._measured_inputs matches output names of model.measurement!
    # So the measured keys in xy_det MUST match meas_layer.output_names exactly.
    # For mag_r, x already has "mag_r" (true), so use "log_s2n" and "log_T_ratio"
    # as measured inputs alongside x (avoiding key collision with true "mag_r").
    xy_shape_inputs = {
        **x_det,
        "log_s2n": y_det["log_s2n"],
        "log_T_ratio": y_det["log_T_ratio"],
    }

    e_int_det = jnp.asarray(
        np.stack([train_catalog["e1_true"][idx], train_catalog["e2_true"][idx]], axis=-1),
        dtype=jnp.float32,
    )
    e_psf_det = jnp.asarray(
        np.stack(
            [
                train_catalog.get("e1_psf", np.zeros_like(mag_ns))[idx],
                train_catalog.get("e2_psf", np.zeros_like(mag_ns))[idx],
            ],
            axis=-1,
        ),
        dtype=jnp.float32,
    )
    e_obs_det = jnp.asarray(np.stack([e1_ns[idx], e2_ns[idx]], axis=-1), dtype=jnp.float32)

    shapes_layer = transfer.fit_shapes(
        xy_shape_inputs,
        e_int_det,
        e_psf_det,
        e_obs_det,
        key=k_sh,
        weight=w_det,
        hidden=hidden,
        steps=shape_steps,
        batch_size=min(batch_size, len(idx)),
    )

    # 7194ac8: Collect paired sheared arms (1p/1m and optional 2p/2m) for both
    # ShearResponse(x, y) and ShearCoupling(x, y).
    has_arm2 = "det_2p" in train_catalog and "det_2m" in train_catalog
    n_det = len(idx)
    e_plus = np.full((n_det, 2), np.nan, dtype=np.float64)
    e_minus = np.full((n_det, 2), np.nan, dtype=np.float64)
    yp_mag = np.full((n_det, 2), np.nan, dtype=np.float64)
    ym_mag = np.full((n_det, 2), np.nan, dtype=np.float64)
    yp_s2n = np.full((n_det, 2), np.nan, dtype=np.float64)
    ym_s2n = np.full((n_det, 2), np.nan, dtype=np.float64)
    yp_tr = np.full((n_det, 2), np.nan, dtype=np.float64)
    ym_tr = np.full((n_det, 2), np.nan, dtype=np.float64)

    def _fill_arm(col: int, arm_p: str, arm_m: str, e_col: str) -> None:
        ok_a = (
            np.asarray(train_catalog[f"det_{arm_p}"], dtype=bool)[idx]
            & np.asarray(train_catalog[f"det_{arm_m}"], dtype=bool)[idx]
        )
        sp = np.asarray(train_catalog[f"s2n_{arm_p}"], dtype=np.float64)[idx]
        sm = np.asarray(train_catalog[f"s2n_{arm_m}"], dtype=np.float64)[idx]
        tp = np.asarray(train_catalog[f"t_ratio_{arm_p}"], dtype=np.float64)[idx]
        tm = np.asarray(train_catalog[f"t_ratio_{arm_m}"], dtype=np.float64)[idx]
        mp = np.asarray(train_catalog[f"mag_r_{arm_p}"], dtype=np.float64)[idx]
        mm = np.asarray(train_catalog[f"mag_r_{arm_m}"], dtype=np.float64)[idx]
        ep = np.asarray(train_catalog[f"{e_col}_{arm_p}"], dtype=np.float64)[idx]
        em = np.asarray(train_catalog[f"{e_col}_{arm_m}"], dtype=np.float64)[idx]
        ok_a &= (
            np.isfinite(sp)
            & np.isfinite(sm)
            & np.isfinite(tp)
            & np.isfinite(tm)
            & np.isfinite(mp)
            & np.isfinite(mm)
            & np.isfinite(ep)
            & np.isfinite(em)
            & (sp > 1.0)
            & (sm > 1.0)
            & (tp > 0.05)
            & (tm > 0.05)
            & (tp < t_ratio_max)
            & (tm < t_ratio_max)
            & (np.abs(ep) < 1.5)
            & (np.abs(em) < 1.5)
        )
        e_plus[ok_a, col] = ep[ok_a]
        e_minus[ok_a, col] = em[ok_a]
        yp_mag[ok_a, col] = mp[ok_a]
        ym_mag[ok_a, col] = mm[ok_a]
        yp_s2n[ok_a, col] = np.log10(sp[ok_a])
        ym_s2n[ok_a, col] = np.log10(sm[ok_a])
        yp_tr[ok_a, col] = np.log10(tp[ok_a])
        ym_tr[ok_a, col] = np.log10(tm[ok_a])

    _fill_arm(0, "1p", "1m", "e1")
    if has_arm2:
        _fill_arm(1, "2p", "2m", "e2")

    # Fit ShearResponse conditioned on (x, log_s2n, log_T_ratio) directly from sheared arms
    resp_layer = transfer.fit_shear_response(
        xy_shape_inputs,
        jnp.asarray(e_plus, dtype=jnp.float32),
        jnp.asarray(e_minus, dtype=jnp.float32),
        step=float(g_step),
        key=k_resp,
        weight=w_det,
        hidden=hidden,
        steps=resp_steps,
        batch_size=min(batch_size, n_det),
    )

    coupling_layer = transfer.fit_shear_coupling(
        xy_shape_inputs,
        e_plus=jnp.asarray(e_plus, dtype=jnp.float32),
        e_minus=jnp.asarray(e_minus, dtype=jnp.float32),
        y_plus={
            "mag_r": jnp.asarray(yp_mag, dtype=jnp.float32),
            "log_s2n": jnp.asarray(yp_s2n, dtype=jnp.float32),
            "log_T_ratio": jnp.asarray(yp_tr, dtype=jnp.float32),
        },
        y_minus={
            "mag_r": jnp.asarray(ym_mag, dtype=jnp.float32),
            "log_s2n": jnp.asarray(ym_s2n, dtype=jnp.float32),
            "log_T_ratio": jnp.asarray(ym_tr, dtype=jnp.float32),
        },
        step=float(g_step),
        key=k_coup,
        weight=w_det,
        hidden=hidden,
        steps=coupling_steps,
        batch_size=min(batch_size, n_det),
    )

    return transfer.TransferModel(
        detection=det_layer,
        measurement=meas_layer,
        shapes=shapes_layer,
        response=resp_layer,
        coupling=coupling_layer,
    )


def evaluate_flux_rsel_ladder(
    model: transfer.TransferModel,
    population: Mapping[str, ArrayLike],
    cuts: tuple[float, float, float],
    *,
    z_edges: Float[ArrayLike, " m"],
    density_scale: float = 1.0,
    slopes_t: Sequence[float] = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    slopes_snr: Sequence[float] = (-1.0, 1.0, 2.0),
    n_quad: int = 6,
    chunk_size: int = 4096,
) -> list[dict[str, Any]]:
    """Evaluate Cail's `7194ac8` flux-through-the-cuts `R_sel` across the Wave 16 steepness ladder."""
    cuts_arr = jnp.asarray(cuts, dtype=jnp.float64)
    base_cond = {
        "z_edges": jnp.asarray(z_edges, dtype=jnp.float64),
        "outputs": ("mag_r", "log_s2n", "log_T_ratio"),
        "density_scale": float(density_scale),
        "n_quad": int(n_quad),
        "chunk_size": int(chunk_size),
        "cuts_fn": lambda _phi, inp: unions_cuts_bounds(cuts_arr, inp),
        "weight_fn": quadratic_log_weight,
    }
    cache = selection.prepare_sample_cache(model, population, base_cond)
    cond = {**base_cond, "cache": cache}

    rows: list[dict[str, Any]] = []
    specs = [("T_ratio", float(s), 2) for s in slopes_t] + [("S/N", float(s), 1) for s in slopes_snr]
    for axis, slope, idx_p in specs:
        phi = np.zeros(9, dtype=np.float64)
        phi[idx_p] = slope
        out = selection.selected_sample(jnp.asarray(phi), model, population, cond)
        rows.append(
            {
                "axis": axis,
                "slope": slope,
                "phi": phi.tolist(),
                "flux_R_sel": [float(v) for v in np.asarray(out["R_sel"])],
                "flux_R_gamma": [float(v) for v in np.asarray(out["R_gamma"])],
                "flux_R_total": [float(v) for v in np.asarray(out["R_total"])],
                "flux_n_eff": [float(v) for v in np.asarray(out["n_eff"])],
                "flux_sigma_e": [float(v) for v in np.asarray(out["sigma_e"])],
            }
        )
    return rows


def check_flux_weight_gradients(
    model: transfer.TransferModel,
    population: Mapping[str, ArrayLike],
    prior: UnionsCalibrationPrior,
    *,
    z_edges: Float[ArrayLike, " m"],
    density_scale: float = 1.0,
    fisher_spec: UnionsFisherSpec | None = None,
    phi0: Float[ArrayLike, "9"] | None = None,
    n_quad: int = 4,
    chunk_size: int = 1024,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Verify exact `jax.grad` vs central finite-difference parity on `sigma(S_8)`."""
    cuts_arr = jnp.asarray(prior.fiducial_cuts, dtype=jnp.float64)
    cond: dict[str, Any] = {
        "z_edges": jnp.asarray(z_edges, dtype=jnp.float64),
        "outputs": ("mag_r", "log_s2n", "log_T_ratio"),
        "density_scale": float(density_scale),
        "n_quad": int(n_quad),
        "chunk_size": int(chunk_size),
        "cuts_fn": lambda _phi, inp: unions_cuts_bounds(cuts_arr, inp),
        "weight_fn": quadratic_log_weight,
        "summary_fn": unions_summary_moments(prior),
    }
    cond["cache"] = selection.prepare_sample_cache(model, population, cond)

    @jax.jit
    def _loss(phi: Float[Array, "9"]) -> Float[Array, ""]:
        out = selection.selected_sample(phi, model, population, cond)
        sig_dz, sig_m = unions_calibration_sigmas(out["moments"], prior)
        f = unions_fisher_metrics(
            out["z_mid"],
            out["nz"],
            out["n_eff"],
            out["sigma_e"],
            out["R_total"],
            sig_dz,
            sig_m,
            spec=fisher_spec,
        )
        return f["sigma_s8"]

    vg_loss = jax.jit(jax.value_and_grad(_loss))
    p0 = jnp.zeros(9, dtype=jnp.float64) if phi0 is None else jnp.asarray(phi0, dtype=jnp.float64)
    val0, g_auto = vg_loss(p0)
    g_auto_np = np.asarray(g_auto, dtype=np.float64)
    g_fd = np.zeros(9, dtype=np.float64)
    p_np = np.asarray(p0, dtype=np.float64)
    for i in range(9):
        dp = np.zeros(9, dtype=np.float64)
        dp[i] = eps
        g_fd[i] = (float(_loss(jnp.asarray(p_np + dp))) - float(_loss(jnp.asarray(p_np - dp)))) / (2.0 * eps)

    rel_err = float(np.linalg.norm(g_auto_np - g_fd) / max(np.linalg.norm(g_fd), 1e-12))
    max_abs = float(np.max(np.abs(g_auto_np - g_fd)))
    return {
        "sigma_s8_0": float(val0),
        "grad_autodiff": g_auto_np.tolist(),
        "grad_fd": g_fd.tolist(),
        "rel_l2_err": rel_err,
        "max_abs_err": max_abs,
    }


def optimise_flux_smooth_weights(
    model: transfer.TransferModel,
    population: Mapping[str, ArrayLike],
    prior: UnionsCalibrationPrior,
    *,
    z_edges: Float[ArrayLike, " m"],
    density_scale: float = 1.0,
    fisher_spec: UnionsFisherSpec | None = None,
    cuts: tuple[float, float, float] | None = None,
    l2_reg: float = 1e-5,
    bound: float = 2.0,
    n_quad: int = 4,
    chunk_size: int = 1024,
    maxiter: int = 45,
) -> dict[str, Any]:
    """Optimise 9-param smooth weights under Cail's `7194ac8` flux-through-the-cuts `selected_sample`."""
    cuts_use = prior.fiducial_cuts if cuts is None else cuts
    cuts_arr = jnp.asarray(cuts_use, dtype=jnp.float64)
    cond: dict[str, Any] = {
        "z_edges": jnp.asarray(z_edges, dtype=jnp.float64),
        "outputs": ("mag_r", "log_s2n", "log_T_ratio"),
        "density_scale": float(density_scale),
        "n_quad": int(n_quad),
        "chunk_size": int(chunk_size),
        "cuts_fn": lambda _phi, inp: unions_cuts_bounds(cuts_arr, inp),
        "weight_fn": quadratic_log_weight,
        "summary_fn": unions_summary_moments(prior),
    }
    cond["cache"] = selection.prepare_sample_cache(model, population, cond)

    @jax.jit
    def _eval(phi: Float[Array, "9"]):
        out = selection.selected_sample(phi, model, population, cond)
        sig_dz, sig_m = unions_calibration_sigmas(out["moments"], prior)
        f = unions_fisher_metrics(
            out["z_mid"],
            out["nz"],
            out["n_eff"],
            out["sigma_e"],
            out["R_total"],
            sig_dz,
            sig_m,
            spec=fisher_spec,
        )
        obj = f["sigma_s8"] + l2_reg * jnp.sum(phi * phi)
        return obj, (out, f, sig_dz, sig_m)

    vg = jax.jit(jax.value_and_grad(lambda p: _eval(p)[0]))

    def _scipy_fn(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = vg(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(
        _scipy_fn,
        np.zeros(9, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-bound, bound)] * 9,
        options={"maxiter": int(maxiter), "ftol": 1e-10},
    )
    phi_opt = np.asarray(res.x, dtype=np.float64)
    _, (out_opt, f_opt, sdz_opt, sm_opt) = _eval(jnp.asarray(phi_opt))
    _, (out_fid, f_fid, _, _) = _eval(jnp.zeros(9, dtype=jnp.float64))
    return {
        "success": bool(res.success),
        "nit": int(res.nit),
        "message": str(res.message),
        "cuts": list(cuts_use),
        "phi_opt": phi_opt.tolist(),
        "emulator_fid": {
            "sigma_s8": float(f_fid["sigma_s8"]),
            "sigma_om": float(f_fid["sigma_om"]),
            "fom_s8_om": float(f_fid["fom_s8_om"]),
            "n_eff": [float(v) for v in np.asarray(out_fid["n_eff"])],
            "sigma_e": [float(v) for v in np.asarray(out_fid["sigma_e"])],
            "R_gamma": [float(v) for v in np.asarray(out_fid["R_gamma"])],
            "R_sel": [float(v) for v in np.asarray(out_fid["R_sel"])],
            "R_total": [float(v) for v in np.asarray(out_fid["R_total"])],
        },
        "emulator_opt": {
            "sigma_s8": float(f_opt["sigma_s8"]),
            "sigma_om": float(f_opt["sigma_om"]),
            "fom_s8_om": float(f_opt["fom_s8_om"]),
            "n_eff": [float(v) for v in np.asarray(out_opt["n_eff"])],
            "sigma_e": [float(v) for v in np.asarray(out_opt["sigma_e"])],
            "R_gamma": [float(v) for v in np.asarray(out_opt["R_gamma"])],
            "R_sel": [float(v) for v in np.asarray(out_opt["R_sel"])],
            "R_total": [float(v) for v in np.asarray(out_opt["R_total"])],
            "sigma_dz": [float(v) for v in np.asarray(sdz_opt)],
            "sigma_m": [float(v) for v in np.asarray(sm_opt)],
        },
    }


def evaluate_balrog_oracle_sample(
    oracle_catalog: Mapping[str, np.ndarray],
    *,
    cuts: tuple[float, float, float],
    phi_weight: Sequence[float] | None,
    g_step: float,
    prior: UnionsCalibrationPrior,
    z_edges: np.ndarray,
    density_scale: float,
    fisher_spec: UnionsFisherSpec | None = None,
    t_ratio_max: float = 15.0,
) -> dict[str, Any]:
    """Evaluate exact sheared-arm sample statistics and UNIONS Fisher forecast on the disjoint Balrog oracle."""
    r_max, snr_min, t_min = cuts
    bin_id = np.asarray(oracle_catalog["bin_id"], dtype=np.int64)
    pop_w = np.asarray(oracle_catalog["pop_weight"], dtype=np.float64)
    z = np.asarray(oracle_catalog["z"], dtype=np.float64)
    n_bins = int(np.max(bin_id)) + 1
    n_z = len(z_edges) - 1
    dz = np.diff(z_edges)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    pop_w_tot = float(np.sum(pop_w))

    phi_np = np.zeros(9, dtype=np.float64) if phi_weight is None else np.asarray(phi_weight, dtype=np.float64)

    def _weights_for_arm(arm: str) -> np.ndarray:
        det = np.asarray(oracle_catalog[f"det_{arm}"], dtype=bool)
        mag = np.asarray(oracle_catalog[f"mag_r_{arm}"], dtype=np.float64)
        s2n = np.asarray(oracle_catalog[f"s2n_{arm}"], dtype=np.float64)
        tr = np.asarray(oracle_catalog[f"t_ratio_{arm}"], dtype=np.float64)
        ok = (
            det
            & np.isfinite(mag)
            & np.isfinite(s2n)
            & np.isfinite(tr)
            & (mag <= r_max)
            & (s2n >= snr_min)
            & (tr >= t_min)
            & (tr < t_ratio_max)
        )
        w = np.zeros_like(mag)
        if np.any(ok):
            u0 = mag[ok] - 23.0
            u1 = np.log10(s2n[ok]) - math.log10(20.0)
            u2 = np.log10(tr[ok])
            raw = (
                phi_np[0] * u0
                + phi_np[1] * u1
                + phi_np[2] * u2
                + phi_np[3] * u0 * u0
                + phi_np[4] * u1 * u1
                + phi_np[5] * u2 * u2
                + phi_np[6] * u0 * u1
                + phi_np[7] * u0 * u2
                + phi_np[8] * u1 * u2
            )
            w[ok] = np.exp(6.0 * np.tanh(raw / 6.0))
        return w

    w_ns = _weights_for_arm("ns")
    w_1p = _weights_for_arm("1p")
    w_1m = _weights_for_arm("1m")
    has_2 = "det_2p" in oracle_catalog and "det_2m" in oracle_catalog
    w_2p = _weights_for_arm("2p") if has_2 else None
    w_2m = _weights_for_arm("2m") if has_2 else None

    e1_ns = np.asarray(oracle_catalog["e1_ns"], dtype=np.float64)
    e2_ns = np.asarray(oracle_catalog["e2_ns"], dtype=np.float64)
    r_g_ns = np.asarray(oracle_catalog["r_gamma_ns"], dtype=np.float64)
    mag_ns = np.asarray(oracle_catalog["mag_r_ns"], dtype=np.float64)
    s2n_ns = np.asarray(oracle_catalog["s2n_ns"], dtype=np.float64)
    tr_ns = np.asarray(oracle_catalog["t_ratio_ns"], dtype=np.float64)

    # Guard against 0.0 * NaN from undetected rows in IEEE-754 arithmetic
    finite_ns = np.isfinite(e1_ns) & np.isfinite(e2_ns) & np.isfinite(r_g_ns)
    w_ns = np.where(finite_ns, w_ns, 0.0)
    w_1p = np.where(np.isfinite(e1_ns), w_1p, 0.0)
    w_1m = np.where(np.isfinite(e1_ns), w_1m, 0.0)
    if has_2 and w_2p is not None and w_2m is not None:
        w_2p = np.where(np.isfinite(e2_ns), w_2p, 0.0)
        w_2m = np.where(np.isfinite(e2_ns), w_2m, 0.0)
    e1_safe = np.where(np.isfinite(e1_ns), e1_ns, 0.0)
    e2_safe = np.where(np.isfinite(e2_ns), e2_ns, 0.0)
    rg_safe = np.where(np.isfinite(r_g_ns), r_g_ns, 0.0)
    mag_safe = np.where(np.isfinite(mag_ns), mag_ns, 23.0)
    s2n_safe = np.where(np.isfinite(s2n_ns), s2n_ns, 20.0)
    tr_safe = np.where(np.isfinite(tr_ns), tr_ns, 1.0)

    n_eff = np.zeros(n_bins, dtype=np.float64)
    sigma_e = np.zeros(n_bins, dtype=np.float64)
    r_gamma = np.zeros(n_bins, dtype=np.float64)
    r_sel = np.zeros(n_bins, dtype=np.float64)
    nz = np.zeros((n_bins, n_z), dtype=np.float64)
    faint_exp = np.zeros(n_bins, dtype=np.float64)
    inv_t = np.zeros(n_bins, dtype=np.float64)
    inv_s = np.zeros(n_bins, dtype=np.float64)
    weight_p99_over_p50 = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        mb = bin_id == b
        wb = pop_w[mb] * w_ns[mb]
        s1 = float(np.sum(wb))
        s2 = float(np.sum(pop_w[mb] * w_ns[mb] ** 2))
        s1_safe = max(s1, 1e-30)
        s2_safe = max(s2, 1e-30)
        n_eff[b] = density_scale * (s1 * s1) / (max(pop_w_tot, 1e-30) * s2_safe)
        var_e = 0.5 * (e1_safe[mb] ** 2 + e2_safe[mb] ** 2)
        sigma_e[b] = math.sqrt(max(float(np.sum(pop_w[mb] * w_ns[mb] ** 2 * var_e)) / s2_safe, 1e-30))
        r_gamma[b] = float(np.sum(wb * rg_safe[mb])) / s1_safe

        # Sheared-arm selection response (averaging 1 and 2 components when available)
        num_1p = float(np.sum(pop_w[mb] * w_1p[mb] * e1_safe[mb]))
        den_1p = max(float(np.sum(pop_w[mb] * w_1p[mb])), 1e-30)
        num_1m = float(np.sum(pop_w[mb] * w_1m[mb] * e1_safe[mb]))
        den_1m = max(float(np.sum(pop_w[mb] * w_1m[mb])), 1e-30)
        r_s1 = (num_1p / den_1p - num_1m / den_1m) / (2.0 * g_step)
        if has_2 and w_2p is not None and w_2m is not None:
            num_2p = float(np.sum(pop_w[mb] * w_2p[mb] * e2_safe[mb]))
            den_2p = max(float(np.sum(pop_w[mb] * w_2p[mb])), 1e-30)
            num_2m = float(np.sum(pop_w[mb] * w_2m[mb] * e2_safe[mb]))
            den_2m = max(float(np.sum(pop_w[mb] * w_2m[mb])), 1e-30)
            r_s2 = (num_2p / den_2p - num_2m / den_2m) / (2.0 * g_step)
            r_sel[b] = 0.5 * (r_s1 + r_s2)
        else:
            r_sel[b] = r_s1

        hist, _ = np.histogram(z[mb], bins=z_edges, weights=wb * np.maximum(rg_safe[mb], 0.0))
        norm = float(np.sum(hist * dz))
        nz[b] = hist / max(norm, 1e-30)

        faint_exp[b] = float(np.sum(wb * np.exp(np.clip((mag_safe[mb] - prior.r_z0) / prior.dr_z, -10.0, 4.0)))) / s1_safe
        inv_t[b] = float(np.sum(wb * (0.5 / np.maximum(tr_safe[mb], 0.20)))) / s1_safe
        inv_s[b] = float(np.sum(wb * (10.0 / np.maximum(s2n_safe[mb], 5.0)))) / s1_safe

        pos_w = w_ns[mb][w_ns[mb] > 0.0]
        if len(pos_w) >= 10:
            weight_p99_over_p50[b] = float(np.percentile(pos_w, 99.0) / max(np.median(pos_w), 1e-12))

    sig_dz, sig_m = unions_calibration_sigmas(
        {"faint_exp": jnp.asarray(faint_exp), "inv_t_ratio": jnp.asarray(inv_t), "inv_s2n": jnp.asarray(inv_s)},
        prior,
    )
    r_total = r_gamma + r_sel
    f = unions_fisher_metrics(
        jnp.asarray(z_mid),
        jnp.asarray(nz),
        jnp.asarray(n_eff),
        jnp.asarray(sigma_e),
        jnp.asarray(r_total),
        sig_dz,
        sig_m,
        spec=fisher_spec,
    )
    return {
        "sigma_s8": float(f["sigma_s8"]),
        "sigma_om": float(f["sigma_om"]),
        "fom_s8_om": float(f["fom_s8_om"]),
        "n_eff": n_eff.tolist(),
        "sigma_e": sigma_e.tolist(),
        "R_gamma": r_gamma.tolist(),
        "R_sel": r_sel.tolist(),
        "R_total": r_total.tolist(),
        "sigma_dz": [float(v) for v in np.asarray(sig_dz)],
        "sigma_m": [float(v) for v in np.asarray(sig_m)],
        "weight_p99_over_p50": weight_p99_over_p50.tolist(),
    }


# ---------------------------------------------------------------------------
# Component B: MegaCam `images.bright_stars` halo & spike shear-leakage closure
# ---------------------------------------------------------------------------


def gaia_star_body_radius_arcsec(mag_r: np.ndarray | float) -> np.ndarray:
    """UNIONS / ShapePipe Gaia star body mask radius [arcsec] as a function of magnitude.

    Matches the empirical power-law used in UNIONS v1.x/v2.0 bright-star masks
    (cf. `validation/leakage_sims/around_stars.py`).
    """
    m = np.asarray(mag_r, dtype=np.float64)
    # Standard UNIONS/CFIS bright-star body mask approximation (r_arcsec ~ 150 at mag 10, ~12 at mag 16)
    return np.maximum(150.0 * 10.0 ** (-0.18 * (m - 10.0)), 1.0)


def render_bright_star_field_patch(
    dx_px: np.ndarray,
    dy_px: np.ndarray,
    *,
    r_mag: float,
    zp: float = 30.0,
    wing: float | None = None,
    halo: float | None = None,
    field_center_px: tuple[float, float] = (5000.0, 5000.0),
    psf_fwhm_px: float = 3.8,
    apply_bleed: bool = True,
    full_well: float = bright_stars.FULL_WELL,
) -> np.ndarray:
    """Render MegaCam bright-star light [ADU] on a pixel grid ``(dx_px, dy_px)`` from the star.

    Uses `narcissus.images.bright_stars.star_light` outside the PSF core (`JOIN = (22, 32)` px),
    a smooth Moffat-like core inside `JOIN`, and `bright_stars.bleed` (`FULL_WELL = 1.3e5` ADU)
    for saturated columns.
    """
    dx = np.asarray(dx_px, dtype=np.float64)
    dy = np.asarray(dy_px, dtype=np.float64)
    flux = 10.0 ** (-0.4 * (float(r_mag) - float(zp)))

    halo_val = float(np.median(bright_stars.HALOS)) if halo is None else float(halo)
    # Moffat beta=3.5 core surface brightness at 30 px sets wing_of(...) smoothly
    beta = 3.5
    alpha = max(psf_fwhm_px, 1.0) / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    core_norm = (beta - 1.0) / (math.pi * alpha * alpha)
    r = np.hypot(dx, dy)
    core_profile = core_norm * (1.0 + (r / alpha) ** 2) ** (-beta)
    psf_at_30 = core_norm * (1.0 + (30.0 / alpha) ** 2) ** (-beta) / bright_stars.UNIT
    wing_val = bright_stars.wing_of(psf_at_30, halo_val) if wing is None else float(wing)

    w_join = bright_stars._step(r, *bright_stars.JOIN)
    outer = bright_stars.star_light(dx, dy, wing_val, halo_val, field_center_px)
    patch = flux * (core_profile * (1.0 - w_join) + outer)

    if apply_bleed and np.any(patch > full_well):
        patch = bright_stars.bleed(patch, full_well=full_well)
    return patch


def tangential_cross_shear(
    e1: np.ndarray,
    e2: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate Cartesian ellipticities ``(e1, e2)`` to tangential/cross ``(e_t, e_x)`` around ``(dx, dy)``."""
    phi = np.arctan2(dy, dx)
    c2 = np.cos(2.0 * phi)
    s2 = np.sin(2.0 * phi)
    e_t = -e1 * c2 - e2 * s2
    e_x = e1 * s2 - e2 * c2
    return e_t, e_x


def compute_radial_shear_profile(
    r_arcsec: np.ndarray,
    dx_arcsec: np.ndarray,
    dy_arcsec: np.ndarray,
    *,
    e1_p: np.ndarray,
    e2_p: np.ndarray,
    e1_m: np.ndarray,
    e2_m: np.ndarray,
    r_gamma_p: np.ndarray,
    r_gamma_m: np.ndarray,
    det_p: np.ndarray,
    det_m: np.ndarray,
    r_edges_arcsec: Sequence[float],
    g_step: float = 0.02,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute radial ``Δc_t(r)``, ``Δc_x(r)``, ``m(r)``, and completeness from paired ``±g`` arms."""
    r = np.asarray(r_arcsec, dtype=np.float64)
    dx = np.asarray(dx_arcsec, dtype=np.float64)
    dy = np.asarray(dy_arcsec, dtype=np.float64)
    edges = np.asarray(r_edges_arcsec, dtype=np.float64)
    w_all = np.ones_like(r) if weights is None else np.asarray(weights, dtype=np.float64)

    e_t_p, e_x_p = tangential_cross_shear(e1_p, e2_p, dx, dy)
    e_t_m, e_x_m = tangential_cross_shear(e1_m, e2_m, dx, dy)

    ok_p = np.asarray(det_p, dtype=bool) & np.isfinite(e1_p) & np.isfinite(e2_p) & np.isfinite(r_gamma_p)
    ok_m = np.asarray(det_m, dtype=bool) & np.isfinite(e1_m) & np.isfinite(e2_m) & np.isfinite(r_gamma_m)
    ok_both = ok_p & ok_m

    bins: list[dict[str, Any]] = []
    for r_lo, r_hi in zip(edges[:-1], edges[1:]):
        in_bin = (r >= r_lo) & (r < r_hi)
        n_tot = int(np.sum(in_bin))
        m_b = in_bin & ok_both
        n_det = int(np.sum(m_b))
        if n_det < 4:
            bins.append(
                {
                    "r_lo_arcsec": float(r_lo),
                    "r_hi_arcsec": float(r_hi),
                    "r_mid_arcsec": float(math.sqrt(max(r_lo, 1e-3) * r_hi)),
                    "n_total": n_tot,
                    "n_detected": n_det,
                    "completeness": float(n_det / max(n_tot, 1)),
                    "delta_c_t": float("nan"),
                    "delta_c_t_err": float("nan"),
                    "delta_c_x": float("nan"),
                    "delta_c_x_err": float("nan"),
                    "m": float("nan"),
                    "m_err": float("nan"),
                    "mean_R": float("nan"),
                }
            )
            continue

        wb = w_all[m_b]
        w_sum = float(np.sum(wb))
        r_bar = 0.5 * (r_gamma_p[m_b] + r_gamma_m[m_b])
        mean_r = float(np.sum(wb * r_bar) / max(w_sum, 1e-30))
        mean_r_safe = mean_r if abs(mean_r) > 1e-3 else 1e-3

        # Additive shear (90-deg CRN cancels intrinsic e; mean of +g and -g cancels shear signal)
        ct_obj = 0.5 * (e_t_p[m_b] + e_t_m[m_b]) / mean_r_safe
        cx_obj = 0.5 * (e_x_p[m_b] + e_x_m[m_b]) / mean_r_safe
        dc_t = float(np.sum(wb * ct_obj) / max(w_sum, 1e-30))
        dc_x = float(np.sum(wb * cx_obj) / max(w_sum, 1e-30))

        # Multiplicative bias from g1 (+g/-g) response
        g_est_obj = (e1_p[m_b] - e1_m[m_b]) / (2.0 * g_step * mean_r_safe) - 1.0
        m_val = float(np.sum(wb * g_est_obj) / max(w_sum, 1e-30))

        # Standard errors (conservative per-object variance)
        n_eff = (w_sum * w_sum) / max(float(np.sum(wb * wb)), 1e-30)
        ct_err = float(np.sqrt(np.sum(wb * (ct_obj - dc_t) ** 2) / max(w_sum * max(n_eff - 1.0, 1.0), 1e-30)))
        cx_err = float(np.sqrt(np.sum(wb * (cx_obj - dc_x) ** 2) / max(w_sum * max(n_eff - 1.0, 1.0), 1e-30)))
        m_err = float(np.sqrt(np.sum(wb * (g_est_obj - m_val) ** 2) / max(w_sum * max(n_eff - 1.0, 1.0), 1e-30)))

        bins.append(
            {
                "r_lo_arcsec": float(r_lo),
                "r_hi_arcsec": float(r_hi),
                "r_mid_arcsec": float(math.sqrt(max(r_lo, 1e-3) * r_hi)),
                "n_total": n_tot,
                "n_detected": n_det,
                "completeness": float(n_det / max(n_tot, 1)),
                "delta_c_t": dc_t,
                "delta_c_t_err": ct_err,
                "delta_c_x": dc_x,
                "delta_c_x_err": cx_err,
                "m": m_val,
                "m_err": m_err,
                "mean_R": mean_r,
            }
        )
    return {"bins": bins}


def derive_bright_star_mask_radius(
    profiles_by_mag: Mapping[str, Mapping[str, Any]],
    *,
    star_density_deg2: Mapping[str, float] = UNIONS_STAR_DENSITY_DEG2,
    c_budget: float = 1e-4,
    m_budget: float = 1e-3,
    footprint_deg2: float = UNIONS_FOOTPRINT_4800_DEG2,
) -> dict[str, Any]:
    """Derive exact minimum bright-star mask radius ``r_mask(mag)`` and survey area loss.

    For each magnitude bin, computes:
    - ``r_mask_survey_arcsec``: minimum mask radius keeping that bin's survey-wide
      integrated ``|Δc_survey| < c_budget / N_mag`` and ``|Δm_survey| < m_budget / N_mag``
      (so the total sum across all magnitude bins satisfies ``|Δc| < c_budget`` and
      ``|Δm| < m_budget`` across the 4,800 deg^2 UNIONS footprint);
    - ``r_mask_local_arcsec``: minimum radius where the local annulus itself has
      ``|Δc_t(r)| < c_budget`` and ``|m(r)| < m_budget``;
    - Exact unmasked sky fraction via `narcissus.observe.selection.stellar_obscuration`.
    """
    mag_bins = list(profiles_by_mag.keys())
    n_mag = max(len(mag_bins), 1)
    c_per_bin = float(c_budget) / n_mag
    m_per_bin = float(m_budget) / n_mag

    per_bin: dict[str, Any] = {}
    dens_list: list[float] = []
    area_survey_list: list[float] = []
    area_local_list: list[float] = []
    tot_dc_survey = 0.0
    tot_dm_survey = 0.0

    for m_key in mag_bins:
        bins = list(profiles_by_mag[m_key]["bins"])
        n_star = float(star_density_deg2[m_key])
        # Annulus area in deg^2: pi * (r_hi^2 - r_lo^2) / 3600^2
        r_lo = np.array([b["r_lo_arcsec"] for b in bins], dtype=np.float64)
        r_hi = np.array([b["r_hi_arcsec"] for b in bins], dtype=np.float64)
        ann_area_deg2 = math.pi * (r_hi**2 - r_lo**2) / (3600.0**2)
        dc_raw = np.array([b["delta_c_t"] if np.isfinite(b["delta_c_t"]) else 0.0 for b in bins], dtype=np.float64)
        dm_raw = np.array([b["m"] if np.isfinite(b["m"]) else 0.0 for b in bins], dtype=np.float64)
        dc_err = np.array([b.get("delta_c_t_err", 0.0) if np.isfinite(b.get("delta_c_t_err", 0.0)) else 0.0 for b in bins], dtype=np.float64)
        dm_err = np.array([b.get("m_err", 0.0) if np.isfinite(b.get("m_err", 0.0)) else 0.0 for b in bins], dtype=np.float64)
        comp = np.array([b["completeness"] if np.isfinite(b["completeness"]) else 0.0 for b in bins], dtype=np.float64)

        # Keep statistically significant bias signal (|val| >= 1.5 * err; exact for noiseless err=0)
        # so zero-mean Monte Carlo scatter in far-field annuli does not inflate mask radii.
        dc_sig = np.where(np.abs(dc_raw) >= 1.5 * dc_err, dc_raw, 0.0)
        dm_sig = np.where(np.abs(dm_raw) >= 1.5 * dm_err, dm_raw, 0.0)
        dc_abs = np.abs(dc_sig)
        dm_abs = np.abs(dm_sig)

        # Cumulative signed survey-wide residual outside r_lo[i]
        rem_dc_signed = np.zeros(len(bins) + 1, dtype=np.float64)
        rem_dm_signed = np.zeros(len(bins) + 1, dtype=np.float64)
        for i in range(len(bins) - 1, -1, -1):
            frac_sky = n_star * ann_area_deg2[i] * max(comp[i], 0.0)
            rem_dc_signed[i] = rem_dc_signed[i + 1] + frac_sky * dc_sig[i]
            rem_dm_signed[i] = rem_dm_signed[i + 1] + frac_sky * dm_sig[i]
        rem_dc = np.abs(rem_dc_signed)
        rem_dm = np.abs(rem_dm_signed)

        edges_all = np.concatenate([r_lo, [r_hi[-1]]])
        # Find smallest radius edge where both remaining survey-wide |Δc| and |Δm| pass
        idx_s = len(bins)
        for i in range(len(bins) + 1):
            if rem_dc[i] <= c_per_bin and rem_dm[i] <= m_per_bin:
                idx_s = i
                break
        r_mask_survey = float(edges_all[idx_s])
        res_dc = float(rem_dc[idx_s])
        res_dm = float(rem_dm[idx_s])

        # Local mask radius: smallest radius beyond which every outer bin satisfies local budget
        idx_l = len(bins)
        for i in range(len(bins) + 1):
            if i == len(bins) or (np.all(dc_abs[i:] <= c_budget) and np.all(dm_abs[i:] <= m_budget)):
                idx_l = i
                break
        r_mask_local = float(edges_all[idx_l])

        dens_list.append(n_star)
        area_survey_list.append(math.pi * (r_mask_survey / 3600.0) ** 2)
        area_local_list.append(math.pi * (r_mask_local / 3600.0) ** 2)
        tot_dc_survey += res_dc
        tot_dm_survey += res_dm

        per_bin[m_key] = {
            "star_density_deg2": n_star,
            "r_mask_survey_arcsec": r_mask_survey,
            "r_mask_local_arcsec": r_mask_local,
            "residual_survey_abs_dc": res_dc,
            "residual_survey_abs_dm": res_dm,
            "area_loss_frac_survey": float(1.0 - math.exp(-n_star * math.pi * (r_mask_survey / 3600.0) ** 2)),
        }

    # Exact Poisson overlap area loss via narcissus.observe.selection.stellar_obscuration
    unmasked_survey = float(
        selection.stellar_obscuration(
            jnp.asarray(dens_list, dtype=jnp.float64)[:, None],
            jnp.asarray(area_survey_list, dtype=jnp.float64),
        )[0]
    )
    unmasked_local = float(
        selection.stellar_obscuration(
            jnp.asarray(dens_list, dtype=jnp.float64)[:, None],
            jnp.asarray(area_local_list, dtype=jnp.float64),
        )[0]
    )
    return {
        "footprint_deg2": float(footprint_deg2),
        "c_budget": float(c_budget),
        "m_budget": float(m_budget),
        "per_mag_bin": per_bin,
        "total_residual_survey_abs_dc": float(tot_dc_survey),
        "total_residual_survey_abs_dm": float(tot_dm_survey),
        "total_area_loss_frac_survey": float(1.0 - unmasked_survey),
        "total_area_loss_deg2_survey": float((1.0 - unmasked_survey) * footprint_deg2),
        "total_area_loss_frac_local": float(1.0 - unmasked_local),
    }
