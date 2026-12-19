"""Unit tests for UNIONS S1-S4 field-level MCLMC vs pseudo-C_ell vs beyond-2pt Flow SBI closure."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.inference.unions_mclmc_vs_sbi_closure import (
    OM_PRIOR,
    S8_PRIOR,
    build_unions_footprint_mask,
    build_unions_s1_s4_cond,
    calibrate_pseudo_cl_model,
    compute_fom,
    compute_sbc_summary,
    compute_tarp_coverage,
    extract_beyond2pt_summaries,
    fit_nside_scaling_law,
    run_field_level_mclmc,
    run_pseudo_cl_nuts,
    simulate_misspecified_sky,
    train_beyond2pt_flow_sbi,
)
from narcissus.recipes import shear

jax.config.update("jax_enable_x64", True)


def test_unions_footprint_mask_fsky() -> None:
    mask32, pix32 = build_unions_footprint_mask(32)
    f_sky32 = float(mask32.mean())
    assert mask32.shape == (12 * 32 * 32,)
    assert pix32.size == int(mask32.sum())
    assert 0.105 <= f_sky32 <= 0.118

    mask64, _ = build_unions_footprint_mask(64)
    assert abs(float(mask64.mean()) - f_sky32) < 0.003


def test_build_unions_s1_s4_cond_and_summaries() -> None:
    cond, mask, obs_pix = build_unions_s1_s4_cond(nside=16, lmax=16, n_shells=2, n_bins=4, n_ell_bands=3)
    assert cond["nz"].shape[0] == 4
    assert cond["sigma_e"].shape == (4,)
    assert np.all(cond["sigma_e"] > 0.0)
    assert "m" in cond["priors"] and "dz" in cond["priors"]

    th = {
        "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
        "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
        "a_ia": jnp.asarray(0.5, dtype=jnp.float64),
        "m": jnp.zeros(4, dtype=jnp.float64),
        "dz": jnp.zeros(4, dtype=jnp.float64),
    }
    lat = shear.draw_latents(jax.random.key(0), cond)
    tr = shear.simulate(th, lat, cond)
    summ = extract_beyond2pt_summaries(tr["f_hat"], cond, mask, obs_pix)
    assert np.all(np.isfinite(summ["beyond2pt"]))
    assert summ["cell"].size == 10 * (len(cond["ell_edges"]) - 1)
    assert summ["moments"].size == 4 * 2 * 3
    assert summ["peaks"].size == 4 * 2 * 4
    assert summ["beyond2pt"].size == summ["cell"].size + summ["moments"].size + summ["peaks"].size


def test_misspecified_sky_injectors() -> None:
    cond, mask, _ = build_unions_s1_s4_cond(nside=16, lmax=16, n_shells=2, n_bins=2, n_ell_bands=3)
    th = {
        "omega_m": jnp.asarray(0.315, dtype=jnp.float64),
        "sigma_8": jnp.asarray(0.811, dtype=jnp.float64),
        "a_ia": jnp.asarray(0.5, dtype=jnp.float64),
        "m": jnp.zeros(2, dtype=jnp.float64),
        "dz": jnp.zeros(2, dtype=jnp.float64),
    }
    lat = shear.draw_latents(jax.random.key(7), cond)
    base = simulate_misspecified_sky(th, lat, cond, mask)
    bary = simulate_misspecified_sky(th, lat, cond, mask, baryon_suppression_amp=0.25)
    psf = simulate_misspecified_sky(th, lat, cond, mask, psf_alpha=0.05, psf_m31_amp=0.001)

    # Zero outside mask for PSF injection
    diff_psf = np.asarray(psf["f_hat"] - base["f_hat"])
    assert np.allclose(diff_psf[:, :, ~mask], 0.0)
    assert np.sqrt(np.mean(diff_psf[:, :, mask] ** 2)) > 5e-4
    # Baryonic suppression changes the shear field
    diff_bar = np.asarray(bary["f_hat"] - base["f_hat"])
    assert np.sqrt(np.mean(diff_bar[:, :, mask] ** 2)) > 1e-6


def test_end_to_end_three_methods_tiny_grid() -> None:
    """Smoke test all 3 inference methods (C_ell NUTS, Flow SBI, field-level MCLMC) on nside=8."""
    cond, mask, obs_pix = build_unions_s1_s4_cond(
        nside=8, lmax=8, n_shells=2, n_bins=2, n_ell_bands=2, dec_min_deg=0.0, abs_gal_b_min_deg=10.0
    )
    th = {
        "omega_m": jnp.asarray(0.315, dtype=jnp.float64),
        "sigma_8": jnp.asarray(0.811, dtype=jnp.float64),
        "a_ia": jnp.asarray(0.5, dtype=jnp.float64),
        "m": jnp.zeros(2, dtype=jnp.float64),
        "dz": jnp.zeros(2, dtype=jnp.float64),
    }
    lat = shear.draw_latents(jax.random.key(11), cond)
    tr = shear.simulate(th, lat, cond)

    # 1. Calibrated pseudo-C_ell NUTS
    cl_model = calibrate_pseudo_cl_model(cond, jax.random.key(12), n_cov_mocks=24, n_cal_mocks=12, n_cosmo_grid=4)
    assert np.all(np.isfinite(cl_model.prec))
    s_cl, d_cl = run_pseudo_cl_nuts(
        tr["d"], cond, cl_model, jax.random.key(13), num_warmup=20, num_samples=20, num_chains=2
    )
    assert s_cl["S_8"].shape == (40,)
    assert np.all(np.isfinite(s_cl["S_8"]))
    assert np.isfinite(d_cl["rhat_max"])

    # 2. Beyond-2pt Flow SBI
    rng = np.random.default_rng(14)
    n_tr = 36
    th_tr = np.column_stack(
        [
            np.clip(rng.normal(0.315, 0.05, size=n_tr), 0.18, 0.50),
            np.clip(rng.normal(0.811, 0.07, size=n_tr), 0.50, 1.20),
        ]
    )
    summ_obs = extract_beyond2pt_summaries(tr["f_hat"], cond, mask, obs_pix)["beyond2pt"]
    # Synthesize correlated training summaries for fast unit-test flow fit
    x_tr = summ_obs[None, :] * (1.0 + 0.1 * (th_tr[:, 1:2] - 0.811)) + rng.normal(0.0, 1e-4, size=(n_tr, summ_obs.size))
    sbi = train_beyond2pt_flow_sbi(
        th_tr, x_tr, jax.random.key(15), n_components=4, n_ensemble=2, max_epochs=8, batch_size=16
    )
    s_sbi = sbi.sample_posterior(jax.random.key(16), summ_obs, num_samples=64)
    assert s_sbi["S_8"].shape == (64,)
    assert np.all(np.isfinite(s_sbi["S_8"]))

    # 3. Exact field-level MCLMC with m & dz nuisance marginalization
    s_mc, d_mc = run_field_level_mclmc(
        tr["f_hat"],
        cond,
        jax.random.key(17),
        num_warmup=25,
        num_samples=25,
        num_chains=2,
        desired_energy_var=2e-7,
        diagonal_preconditioning=False,
        marginalize_nuisances=True,
    )
    assert s_mc["S_8"].shape == (50,)
    assert s_mc["m"].shape == (50, 2)
    assert s_mc["dz"].shape == (50, 2)
    assert np.all(np.isfinite(s_mc["S_8"]))
    assert d_mc["n_dim"] == 2 * (8 + 1) ** 2 + 2 + 4


def test_metrics_fom_tarp_sbc_scaling() -> None:
    rng = np.random.default_rng(123)
    # Exact Gaussian posterior -> known FoM and well-calibrated TARP/SBC
    s8_d = rng.normal(0.8, 0.02, size=4000)
    om_d = rng.normal(0.3, 0.03, size=4000)
    fom = compute_fom(s8_d, om_d)
    assert abs(fom - 1.0 / (0.02 * 0.03)) / (1.0 / (0.02 * 0.03)) < 0.08

    n_trials = 60
    truths = rng.normal(0.0, 1.0, size=(n_trials, 2))
    # Posterior samples centered at truth + N(0, 0.2^2) with exact posterior std 0.2
    post_means = truths + rng.normal(0.0, 0.2, size=(n_trials, 2))
    post_samps = post_means[:, None, :] + rng.normal(0.0, 0.2, size=(n_trials, 300, 2))
    tarp = compute_tarp_coverage(post_samps, truths, seed=99)
    assert tarp["ks_pte"] > 0.05
    assert 0.50 <= tarp["cov68"] <= 0.85

    sbc = compute_sbc_summary([post_samps[i, :, 0] for i in range(n_trials)], truths[:, 0])
    assert sbc["ks_pte"] > 0.05

    scaling = fit_nside_scaling_law([32, 64, 128], [0.01, 0.08, 0.64], [10.0, 1.25, 0.15625], target_nsides=(128, 256))
    assert abs(scaling["step_time_exponent_alpha"] - 3.0) < 1e-6
    assert abs(scaling["ess_rate_exponent_beta"] - 3.0) < 1e-6
    assert abs(scaling["extrapolations"]["nside_128"]["pred_sec_per_step"] - 0.64) < 1e-6
