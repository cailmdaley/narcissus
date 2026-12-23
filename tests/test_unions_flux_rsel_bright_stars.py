"""Unit tests for `narcissus.observe.unions_flux_rsel_bright_stars` (River 1 Wave 25)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.images import bright_stars
from narcissus.observe import selection
from narcissus.observe import unions_flux_rsel_bright_stars as ufb

jax.config.update("jax_enable_x64", True)


def _synthetic_sheared_catalog(n: int = 320, g_step: float = 0.02, seed: int = 42) -> dict[str, np.ndarray]:
    """Synthetic sheared-arm catalog with known shear coupling kappa on log_T_ratio."""
    rng = np.random.default_rng(seed)
    mag_true = rng.uniform(20.5, 24.3, n)
    hlr_true = rng.uniform(0.25, 0.90, n)
    e1_true = rng.normal(0.0, 0.22, n)
    e2_true = rng.normal(0.0, 0.22, n)
    e_abs = np.hypot(e1_true, e2_true)
    psf_fwhm = rng.uniform(0.55, 0.85, n)
    depth = rng.uniform(24.2, 24.8, n)
    z = rng.uniform(0.15, 1.35, n)
    bin_id = np.digitize(z, [0.40, 0.65, 0.95]).astype(np.int64)
    pop_w = np.ones(n, dtype=np.float64)

    p_det = 1.0 / (1.0 + np.exp((mag_true - 24.4) / 0.35))
    det_ns = rng.uniform(size=n) < p_det
    mag_ns = mag_true + rng.normal(0.0, 0.06, n)
    s2n_ns = np.clip(10.0 ** (0.4 * (depth - mag_ns) + 1.0) * np.exp(rng.normal(0.0, 0.08, n)), 3.0, 500.0)
    t_ratio_ns = np.clip((hlr_true / (0.5 * psf_fwhm)) ** 2 * np.exp(rng.normal(0.0, 0.08, n)), 0.15, 8.0)

    e1_ns = 0.85 * e1_true + rng.normal(0.0, 0.04, n)
    e2_ns = 0.85 * e2_true + rng.normal(0.0, 0.04, n)
    r_gamma = np.full(n, 0.82, dtype=np.float64)

    # Known shear coupling: d(log10 T_ratio)/dg1 = 0.35 * e1_ns, plus small finite
    # coupling on mag_r and log10(s2n) so fit_shear_coupling's target spread is strictly > 0.
    kappa_t = 0.35
    dlt1 = kappa_t * e1_ns * g_step
    dlt2 = kappa_t * e2_ns * g_step
    dls1 = -0.08 * e1_ns * g_step
    dls2 = -0.08 * e2_ns * g_step
    dm1 = 0.05 * e1_ns * g_step
    dm2 = 0.05 * e2_ns * g_step
    return {
        "mag_r_true": mag_true,
        "hlr_true": hlr_true,
        "e_abs_true": e_abs,
        "e1_true": e1_true,
        "e2_true": e2_true,
        "psf_fwhm": psf_fwhm,
        "depth": depth,
        "e1_psf": np.zeros(n),
        "e2_psf": np.zeros(n),
        "z": z,
        "bin_id": bin_id,
        "pop_weight": pop_w,
        "det_ns": det_ns,
        "mag_r_ns": mag_ns,
        "s2n_ns": s2n_ns,
        "t_ratio_ns": t_ratio_ns,
        "e1_ns": e1_ns,
        "e2_ns": e2_ns,
        "r_gamma_ns": r_gamma,
        "det_1p": det_ns,
        "det_1m": det_ns,
        "mag_r_1p": mag_ns + dm1,
        "mag_r_1m": mag_ns - dm1,
        "s2n_1p": s2n_ns * (10.0 ** dls1),
        "s2n_1m": s2n_ns * (10.0 ** (-dls1)),
        "t_ratio_1p": t_ratio_ns * (10.0 ** dlt1),
        "t_ratio_1m": t_ratio_ns * (10.0 ** (-dlt1)),
        "e1_1p": e1_ns + r_gamma * g_step,
        "e1_1m": e1_ns - r_gamma * g_step,
        "det_2p": det_ns,
        "det_2m": det_ns,
        "mag_r_2p": mag_ns + dm2,
        "mag_r_2m": mag_ns - dm2,
        "s2n_2p": s2n_ns * (10.0 ** dls2),
        "s2n_2m": s2n_ns * (10.0 ** (-dls2)),
        "t_ratio_2p": t_ratio_ns * (10.0 ** dlt2),
        "t_ratio_2m": t_ratio_ns * (10.0 ** (-dlt2)),
        "e2_2p": e2_ns + r_gamma * g_step,
        "e2_2m": e2_ns - r_gamma * g_step,
    }


def _population_from_cat(cat: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    bin_prob = np.eye(4, dtype=np.float64)[cat["bin_id"]]
    return {
        "mag_r": jnp.asarray(cat["mag_r_true"]),
        "hlr": jnp.asarray(cat["hlr_true"]),
        "e_abs": jnp.asarray(cat["e_abs_true"]),
        "psf_fwhm": jnp.asarray(cat["psf_fwhm"]),
        "depth": jnp.asarray(cat["depth"]),
        "e_int": jnp.asarray(np.stack([cat["e1_true"], cat["e2_true"]], axis=-1)),
        "e_psf": jnp.asarray(np.stack([cat["e1_psf"], cat["e2_psf"]], axis=-1)),
        "z": jnp.asarray(cat["z"]),
        "bin_prob": jnp.asarray(bin_prob),
        "pop_weight": jnp.asarray(cat["pop_weight"]),
    }


def test_fit_flux_transfer_model_and_grad_parity():
    """7194ac8 5-layer TransferModel fits cleanly, recovers positive R_sel slope, and passes grad check."""
    cat = _synthetic_sheared_catalog(n=240, seed=7)
    model = ufb.fit_flux_transfer_model(
        cat,
        g_step=0.02,
        key=jax.random.key(11),
        hidden=(12,),
        n_components=2,
        det_steps=120,
        meas_steps=150,
        shape_steps=150,
        resp_steps=120,
        coupling_steps=200,
        batch_size=128,
    )
    assert model.coupling is not None
    assert model.coupling.output_names == ("mag_r", "log_s2n", "log_T_ratio")

    pop = _population_from_cat(cat)
    z_edges = np.linspace(0.0, 2.0, 21)
    prior = ufb.unions_prior_for_estimator("gs_0.4_smooth")

    ladder = ufb.evaluate_flux_rsel_ladder(
        model,
        pop,
        prior.fiducial_cuts,
        z_edges=z_edges,
        slopes_t=(-1.0, 0.0, 1.0),
        slopes_snr=(),
        n_quad=4,
    )
    assert len(ladder) == 3
    # Positive kappa_t => positive slope in T_ratio increases R_sel
    assert np.mean(ladder[2]["flux_R_sel"]) > np.mean(ladder[0]["flux_R_sel"])

    spec = ufb.UnionsFisherSpec(n_ell=6)
    gchk = ufb.check_flux_weight_gradients(
        model,
        pop,
        prior,
        z_edges=z_edges,
        density_scale=4.0,
        fisher_spec=spec,
        n_quad=4,
        eps=1e-5,
    )
    assert gchk["rel_l2_err"] < 1e-4


def test_fit_flux_transfer_model_single_arm():
    """fit_flux_transfer_model handles 1p/1m-only catalogs (NaN component 2) like gs_0.4_smooth train."""
    cat = _synthetic_sheared_catalog(n=180, seed=19)
    for k in list(cat):
        if k.endswith("_2p") or k.endswith("_2m"):
            del cat[k]
    model = ufb.fit_flux_transfer_model(
        cat,
        g_step=0.02,
        key=jax.random.key(23),
        hidden=(8,),
        n_components=2,
        det_steps=80,
        meas_steps=80,
        shape_steps=80,
        resp_steps=80,
        coupling_steps=120,
        batch_size=128,
    )
    assert model.coupling is not None


def test_oracle_evaluator_recovers_positive_rsel():
    """Disjoint oracle evaluator returns finite Fisher metrics and positive R_sel for +T_ratio weight."""
    cat = _synthetic_sheared_catalog(n=320, seed=31)
    prior = ufb.unions_prior_for_estimator("gs_0.4_smooth")
    z_edges = np.linspace(0.0, 2.0, 21)
    spec = ufb.UnionsFisherSpec(n_ell=6)
    phi_pos = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    phi_neg = [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    out_p = ufb.evaluate_balrog_oracle_sample(
        cat, cuts=prior.fiducial_cuts, phi_weight=phi_pos, g_step=0.02, prior=prior, z_edges=z_edges, density_scale=4.0, fisher_spec=spec
    )
    out_n = ufb.evaluate_balrog_oracle_sample(
        cat, cuts=prior.fiducial_cuts, phi_weight=phi_neg, g_step=0.02, prior=prior, z_edges=z_edges, density_scale=4.0, fisher_spec=spec
    )
    assert np.isfinite(out_p["sigma_s8"]) and out_p["sigma_s8"] > 0.0
    assert np.mean(out_p["R_sel"]) > np.mean(out_n["R_sel"])


def test_bright_star_patch_spikes_and_bleed():
    """render_bright_star_field_patch reproduces diffraction-spike anisotropy and FULL_WELL bleeding."""
    yy, xx = np.mgrid[-80:81, -80:81].astype(np.float64)
    p11 = ufb.render_bright_star_field_patch(xx, yy, r_mag=11.0, apply_bleed=True)
    p15 = ufb.render_bright_star_field_patch(xx, yy, r_mag=15.0, apply_bleed=True)
    # Full well ceiling respected
    assert np.max(p11) <= bright_stars.FULL_WELL + 1e-6
    # Brighter star has strictly brighter halo at 60 px
    assert p11[80 + 60, 80] > p15[80 + 60, 80] * 30.0
    # Diffraction spike along axis (r=50, theta=0) is brighter than inter-spike diagonal (r=50, theta=45 deg)
    on_spike = p11[80, 80 + 50]
    off_spike = p11[80 + 35, 80 + 35]
    assert on_spike > 2.0 * off_spike


def test_radial_shear_profile_and_mask_radius_derivation():
    """Radial profile recovers injected (m, c_t, c_x) and mask radius obeys survey budget + stellar_obscuration."""
    rng = np.random.default_rng(101)
    n = 1600
    r = rng.uniform(5.0, 200.0, n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    dx = r * np.cos(phi)
    dy = r * np.sin(phi)
    g_step = 0.02
    r_true = 0.85
    m_inj = np.where(r < 40.0, -0.04, 0.0)
    ct_inj = np.where(r < 40.0, -0.006, 0.0)
    cx_inj = np.zeros(n)

    # Convert (ct_inj, cx_inj) back to (e1, e2)
    c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
    e1_add = -ct_inj * c2 + cx_inj * s2
    e2_add = -ct_inj * s2 - cx_inj * c2
    e1_p = r_true * (e1_add + (1.0 + m_inj) * g_step)
    e1_m = r_true * (e1_add - (1.0 + m_inj) * g_step)
    e2_p = r_true * e2_add
    e2_m = r_true * e2_add
    rg = np.full(n, r_true)
    det = np.ones(n, dtype=bool)

    edges = [5.0, 20.0, 40.0, 80.0, 140.0, 200.0]
    prof = ufb.compute_radial_shear_profile(
        r, dx, dy, e1_p=e1_p, e2_p=e2_p, e1_m=e1_m, e2_m=e2_m,
        r_gamma_p=rg, r_gamma_m=rg, det_p=det, det_m=det, r_edges_arcsec=edges, g_step=g_step,
    )
    # Inner bin recovers m = -0.04 and c_t = -0.006
    np.testing.assert_allclose(prof["bins"][0]["m"], -0.04, atol=1e-6)
    np.testing.assert_allclose(prof["bins"][0]["delta_c_t"], -0.006, atol=1e-6)
    np.testing.assert_allclose(prof["bins"][0]["delta_c_x"], 0.0, atol=1e-6)
    # Outer bin recovers 0
    np.testing.assert_allclose(prof["bins"][-1]["m"], 0.0, atol=1e-6)

    mask_res = ufb.derive_bright_star_mask_radius(
        {"10-12": prof, "12-14": prof},
        star_density_deg2={"10-12": 1.25, "12-14": 7.80},
        c_budget=1e-4,
        m_budget=1e-3,
    )
    assert mask_res["total_residual_survey_abs_dc"] <= 1e-4 + 1e-12
    assert mask_res["total_residual_survey_abs_dm"] <= 1e-3 + 1e-12
    # Local mask radius should sit at 40 arcsec where bias drops to 0
    assert mask_res["per_mag_bin"]["10-12"]["r_mask_local_arcsec"] == pytest.approx(40.0)
    # Cross-check stellar_obscuration consistency
    r_s = [mask_res["per_mag_bin"][k]["r_mask_survey_arcsec"] for k in ("10-12", "12-14")]
    expected_loss = 1.0 - float(
        selection.stellar_obscuration(
            jnp.array([[1.25], [7.80]]),
            jnp.array([math.pi * (x / 3600.0) ** 2 for x in r_s]),
        )[0]
    )
    np.testing.assert_allclose(mask_res["total_area_loss_frac_survey"], expected_loss, rtol=1e-10)
