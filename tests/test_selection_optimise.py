"""Toy-size shape, expectation, and gradient tests for `selected_sample` and MDN expectations."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from narcissus.cosmology import spectra, theory
from narcissus.observe import selection, transfer

jax.config.update("jax_enable_x64", True)


def _toy_model(seed: int = 0) -> transfer.TransferModel:
    """Small deterministic TransferModel with all four layers."""
    k = jax.random.split(jax.random.key(seed), 6)
    in_names = ("mag", "hlr", "depth")
    out_names = ("mag", "snr", "hlr")
    d, k_out, n_comp = len(in_names), len(out_names), 2
    n_head = n_comp * (1 + k_out + k_out * (k_out + 1) // 2)

    det = transfer.Detection(
        params=transfer._init_mlp(k[0], (d, 16, 1)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        calibration=jnp.array([1.2, 0.3], dtype=jnp.float64),
        input_names=in_names,
    )
    meas = transfer.Measurement(
        params=transfer._init_mlp(k[1], (d, 16, n_head)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        out_mean=jnp.array([22.5, 20.0, 0.6], dtype=jnp.float64),
        out_scale=jnp.array([1.2, 12.0, 0.25], dtype=jnp.float64),
        out_min=jnp.array([15.0, 0.5, 0.05], dtype=jnp.float64),
        out_max=jnp.array([30.0, 5000.0, 5.0], dtype=jnp.float64),
        n_components=n_comp,
        input_names=in_names,
        output_names=out_names,
    )
    shapes = transfer.Shapes(
        params=transfer._init_mlp(k[2], (d, 16, 3)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        additive=jnp.array([0.0, 0.0], dtype=jnp.float64),
        input_names=in_names,
    )
    resp_params = transfer._init_mlp(k[3], (d, 16, 1))
    w_last, b_last = resp_params[-1]
    resp = transfer.ShearResponse(
        params=[*resp_params[:-1], (w_last * 0.1, b_last + 0.85)],
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        selection=jnp.asarray(0.0, dtype=jnp.float64),
        input_names=in_names,
    )
    return transfer.TransferModel(detection=det, measurement=meas, shapes=shapes, response=resp)


def _toy_population(n: int = 64, n_bins: int = 2, seed: int = 11) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.15, 1.4, n)
    p0 = 1.0 / (1.0 + np.exp(4.0 * (z - 0.7)))
    bin_prob = np.stack([p0, 1.0 - p0], axis=-1) if n_bins == 2 else np.ones((n, n_bins)) / n_bins
    return {
        "mag": jnp.asarray(rng.uniform(20.5, 24.2, n), dtype=jnp.float64),
        "hlr": jnp.asarray(rng.uniform(0.3, 0.9, n), dtype=jnp.float64),
        "z": jnp.asarray(z, dtype=jnp.float64),
        "bin_prob": jnp.asarray(bin_prob, dtype=jnp.float64),
        "pop_weight": jnp.asarray(rng.uniform(0.5, 1.5, n), dtype=jnp.float64),
        "e_int": jnp.asarray(rng.normal(0.0, 0.25, (n, 2)), dtype=jnp.float64),
    }


def test_measurement_expectation_matches_mc_and_grads():
    """`measurement_expectation` of 1 inside a box (1D/2D/3D) and of a weight match Monte Carlo and pass `check_grads`."""
    model = _toy_model(seed=1)
    pop = _toy_population(n=12, seed=2)
    inp = {"mag": pop["mag"], "hlr": pop["hlr"], "depth": jnp.full(12, 24.5, dtype=jnp.float64)}

    # Draw 4096 samples per object from the MDN to check 1D, 2D, and 3D box probabilities.
    keys = jax.random.split(jax.random.key(7), 4096)

    def draw_one(k):
        ku, kz = jax.random.split(k)
        return transfer.sample_measurement(
            model.measurement,
            inp,
            jax.random.uniform(ku, (12,), dtype=jnp.float64),
            jax.random.normal(kz, (12, 3), dtype=jnp.float64),
        )

    draws = jax.vmap(draw_one)(keys)
    m_hi, s_lo, h_lo = 23.0, 15.0, 0.45

    def box_prob(bounds):
        return transfer.measurement_expectation(
            model.measurement, inp, lambda y: jnp.ones_like(y["mag"]), outputs=tuple(bounds), bounds=bounds, n_quad=5)

    p1 = box_prob({"mag": (None, m_hi)})
    p2 = box_prob({"mag": (None, m_hi), "snr": (s_lo, None)})
    p3 = box_prob({"mag": (None, m_hi), "snr": (s_lo, None), "hlr": (h_lo, None)})

    mc1 = jnp.mean(draws["mag"] <= m_hi, axis=0)
    mc2 = jnp.mean((draws["mag"] <= m_hi) & (draws["snr"] >= s_lo), axis=0)
    mc3 = jnp.mean((draws["mag"] <= m_hi) & (draws["snr"] >= s_lo) & (draws["hlr"] >= h_lo), axis=0)

    np.testing.assert_allclose(p1, mc1, atol=0.03)
    np.testing.assert_allclose(p2, mc2, atol=0.03)
    np.testing.assert_allclose(p3, mc3, atol=0.03)

    # Check bounded and unbounded expectations against MC.
    def weight_fn(y):
        return jax.nn.sigmoid((y["snr"] - 18.0) / 8.0) * jax.nn.sigmoid((23.5 - y["mag"]) / 0.8)

    ew_unb = transfer.measurement_expectation(
        model.measurement, inp, weight_fn, outputs=("mag", "snr"), n_quad=5
    )
    ew_bnd = transfer.measurement_expectation(
        model.measurement,
        inp,
        weight_fn,
        outputs=("mag", "snr"),
        bounds={"mag": (None, m_hi), "snr": (s_lo, None)},
        n_quad=5,
    )
    mc_unb = jnp.mean(weight_fn(draws), axis=0)
    mc_bnd = jnp.mean(weight_fn(draws) * ((draws["mag"] <= m_hi) & (draws["snr"] >= s_lo)), axis=0)
    np.testing.assert_allclose(ew_unb, mc_unb, atol=0.03)
    np.testing.assert_allclose(ew_bnd, mc_bnd, atol=0.03)

    # Gradient checks in both forward and reverse mode.
    def loss_3d(mh, sl, hl):
        return jnp.sum(box_prob({"mag": (None, mh), "snr": (sl, None), "hlr": (hl, None)}))

    check_grads(
        loss_3d,
        (jnp.asarray(23.0), jnp.asarray(15.0), jnp.asarray(0.45)),
        order=1,
        modes=("fwd", "rev"),
        eps=1e-5,
        rtol=1e-4,
    )


def test_selected_sample_shapes_and_gradients_cuts_and_weights():
    """`selected_sample` passes `jax.eval_shape` and `check_grads` for 3D cuts and per-object weights."""
    model = _toy_model(seed=3)
    pop = _toy_population(n=40, n_bins=2, seed=4)
    z_edges = jnp.linspace(0.0, 1.6, 17, dtype=jnp.float64)
    cond_base = {
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.array([0.01, -0.01], dtype=jnp.float64),
        "z_edges": z_edges,
        "density_scale": jnp.asarray(10.0, dtype=jnp.float64),
        "chunk_size": 16,
        "summary_fn": lambda y, inp: {"mean_mag": y["mag"], "inv_snr": 10.0 / jnp.maximum(y["snr"], 1.0)},
    }

    phi_cut = {
        "mag": (None, jnp.asarray(23.2, dtype=jnp.float64)),
        "snr": (jnp.asarray(14.0, dtype=jnp.float64), None),
        "hlr": (jnp.asarray(0.42, dtype=jnp.float64), None),
    }

    shapes = jax.eval_shape(lambda p: selection.selected_sample(p, model, pop, cond_base), phi_cut)
    assert shapes["n_eff"].shape == (2,)
    assert shapes["sigma_e"].shape == (2,)
    assert shapes["nz"].shape == (2, 16)
    assert shapes["R_gamma"].shape == (2,)
    assert "R_sel" not in shapes and "R_total" not in shapes  # these need a shear-coupling layer
    assert shapes["magnification_slope"].shape == (2,)
    assert shapes["moments"]["mean_mag"].shape == (2,)

    out = selection.selected_sample(phi_cut, model, pop, cond_base)
    np.testing.assert_allclose(jnp.sum(out["nz"] * jnp.diff(z_edges)[None, :], axis=-1), 1.0, atol=1e-6)
    assert bool(jnp.all(out["n_eff"] > 0.0)) and bool(jnp.all(out["sigma_e"] > 0.0))

    # The answer does not depend on how objects are split into blocks.
    whole = selection.selected_sample(phi_cut, model, pop, {**cond_base, "chunk_size": 40})
    for k in ("n_eff", "sigma_e", "nz", "R_gamma", "magnification_slope"):
        np.testing.assert_allclose(whole[k], out[k], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(whole["moments"]["mean_mag"], out["moments"]["mean_mag"], rtol=1e-11, atol=1e-12)

    # Every output smoothly differentiates wrt all three cut parameters.
    def cut_scalar(m_hi, s_lo, h_lo):
        phi = {"mag": (None, m_hi), "snr": (s_lo, None), "hlr": (h_lo, None)}
        s = selection.selected_sample(phi, model, pop, cond_base)
        return (
            jnp.sum(s["n_eff"])
            + jnp.sum(s["sigma_e"])
            + jnp.sum(s["R_gamma"])
            + jnp.sum(s["magnification_slope"])
            + jnp.sum(s["nz"] * s["z_mid"][None, :])
            + jnp.sum(s["moments"]["mean_mag"])
        )

    check_grads(
        cut_scalar,
        (jnp.asarray(23.2), jnp.asarray(14.0), jnp.asarray(0.42)),
        order=1,
        modes=("fwd", "rev"),
        eps=1e-5,
        rtol=1e-4,
    )

    # Per-object weight mode: smooth positive weight function of (mag, snr, hlr).
    def weight_fn(y, phi, inp):
        logit = phi[0] * (y["mag"] - 22.5) + phi[1] * (y["snr"] - 20.0) / 10.0 + phi[2] * (y["hlr"] - 0.6)
        return jax.nn.softplus(logit + 1.0)

    cond_w = {
        **cond_base,
        "outputs": ("mag", "snr", "hlr"),
        "weight_fn": weight_fn,
        "n_quad": 3,
    }
    phi_w = jnp.array([-0.5, 0.3, 0.4], dtype=jnp.float64)

    def weight_scalar(pw):
        s = selection.selected_sample(pw, model, pop, cond_w)
        return jnp.sum(s["n_eff"]) + jnp.sum(s["sigma_e"]) + jnp.sum(s["R_gamma"]) + jnp.sum(s["moments"]["inv_snr"])

    check_grads(weight_scalar, (phi_w,), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-4)


def test_fisher_sigma_s8_gradient_through_selected_sample():
    """End-to-end gradient of marginalised Fisher `sigma(S8)` wrt selection cut passes `check_grads`."""
    model = _toy_model(seed=5)
    pop = _toy_population(n=36, n_bins=2, seed=6)
    z_edges = jnp.linspace(0.05, 1.55, 16, dtype=jnp.float64)
    cond = {
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.array([0.01, -0.01], dtype=jnp.float64),
        "z_edges": z_edges,
        "density_scale": jnp.asarray(12.0, dtype=jnp.float64),
        "chunk_size": 36,
        "summary_fn": lambda y, inp: {"faint": jnp.exp((y["mag"] - 22.5) / 1.0)},
    }
    ell = np.array([50, 150, 400, 900], dtype=np.int64)
    n_modes = jnp.asarray(0.1 * (2.0 * ell + 1.0) * np.array([50.0, 150.0, 300.0, 600.0]), dtype=jnp.float64)
    ii, jj = np.triu_indices(2)
    arcmin2_per_sr = (180.0 * 60.0 / np.pi) ** 2

    def objective(m_hi):
        s = selection.selected_sample({"mag": (None, m_hi), "snr": (jnp.asarray(12.0), None)}, model, pop, cond)
        z_mid = s["z_mid"]
        nz = s["nz"]
        noise = (s["sigma_e"] / s["R_gamma"]) ** 2 / (s["n_eff"] * arcmin2_per_sr)
        sig_dz = jnp.sqrt(0.008**2 + (0.01 * s["moments"]["faint"]) ** 2)
        sig_m = jnp.full(2, 0.01, dtype=jnp.float64)

        def data_vec(theta):
            s8, om = theta[0], theta[1]
            dz, m = theta[2:4], theta[4:6]
            cosmo = theory.Cosmology(omega_m=om, sigma_8=s8 / jnp.sqrt(om / 0.3), A_s=None)
            nz_s = spectra.shift_stretch_nz(z_mid, nz, shift=dz)
            cl = spectra.angular_cls(
                cosmo, [spectra.WeakLensing(z_mid, nz_s)], ell, theory.nonlinear_matter_power, ell_limber=-1
            )
            cl = cl * ((1.0 + m)[:, None] * (1.0 + m)[None, :])[:, :, None]
            return cl[ii, jj, :]

        theta0 = jnp.array([0.8, 0.3, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        cl0 = data_vec(theta0)
        J = jax.jacfwd(data_vec)(theta0)
        c_tot = jnp.zeros((2, 2, len(ell)), dtype=jnp.float64).at[ii, jj, :].set(cl0).at[jj, ii, :].set(cl0)
        c_tot = c_tot + jnp.diag(noise)[:, :, None]
        cov = (
            c_tot[ii[:, None], ii[None, :]] * c_tot[jj[:, None], jj[None, :]]
            + c_tot[ii[:, None], jj[None, :]] * c_tot[jj[:, None], ii[None, :]]
        ) / n_modes[None, None, :]
        F = jnp.sum(jax.vmap(lambda j_l, c_l: j_l.T @ jnp.linalg.solve(c_l, j_l), in_axes=(1, 2))(J, cov), axis=0)
        prior_sig = jnp.concatenate([jnp.array([1e3, 1e3]), sig_dz, sig_m])
        F = F + jnp.diag(1.0 / prior_sig**2)
        return jnp.sqrt(jnp.linalg.inv(F)[0, 0])

    val = float(objective(jnp.asarray(23.2)))
    assert np.isfinite(val) and val > 0.0
    check_grads(objective, (jnp.asarray(23.2),), order=1, modes=("rev",), eps=1e-4, rtol=1e-3)


def test_selected_sample_with_shear_coupling_shifts_selection_response_and_passes_grads():
    """`ShearCoupling` shifts `R_sel` smoothly, with gradients through a cache that pass `check_grads`."""
    base = _toy_model(seed=9)
    pop = _toy_population(n=32, n_bins=2, seed=10)
    kappa_p = transfer._init_mlp(jax.random.key(19), (3, 8, 2))
    coup = transfer.ShearCoupling(
        params=[*kappa_p[:-1], (kappa_p[-1][0] * 0.05, jnp.array([0.8, 1.2], dtype=jnp.float64))],
        mean=base.response.mean,
        scale=base.response.scale,
        input_names=base.response.input_names,
        output_names=("snr", "hlr"),
        lowest=jnp.full(2, -jnp.inf),
        limits=(None, None),
    )
    model = transfer.TransferModel(base.detection, base.measurement, base.shapes, base.response, coup)
    z_edges = jnp.linspace(0.0, 1.6, 17, dtype=jnp.float64)
    cond = {
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.array([0.01, -0.01], dtype=jnp.float64),
        "z_edges": z_edges,
        "density_scale": jnp.asarray(10.0, dtype=jnp.float64),
        "outputs": ("mag", "snr", "hlr"),
        "chunk_size": 16,
    }
    phi = {
        "mag": (None, jnp.asarray(23.2, dtype=jnp.float64)),
        "snr": (jnp.asarray(16.0, dtype=jnp.float64), None),
        "hlr": (jnp.asarray(0.45, dtype=jnp.float64), None),
    }
    still = dataclasses.replace(coup, params=[*coup.params[:-1], jax.tree_util.tree_map(jnp.zeros_like, coup.params[-1])])
    out_base = selection.selected_sample(phi, dataclasses.replace(model, coupling=still), pop, cond)
    np.testing.assert_allclose(out_base["R_sel"], 0.0, atol=1e-12)
    out_coup = selection.selected_sample(phi, model, pop, cond)
    # A positive shift under lower bounds lifts R_sel and leaves R_gamma alone.
    assert bool(jnp.all(out_coup["R_sel"] > out_base["R_sel"]))
    np.testing.assert_allclose(out_coup["R_gamma"], out_base["R_gamma"], rtol=1e-12)

    cond_c = {**cond, "cache": selection.prepare_sample_cache(model, pop, cond)}

    def scalar(s_lo, h_lo):
        p = {"mag": (None, jnp.asarray(23.2, dtype=jnp.float64)), "snr": (s_lo, None), "hlr": (h_lo, None)}
        s = selection.selected_sample(p, model, pop, cond_c)
        return jnp.sum(s["R_gamma"]) + jnp.sum(s["R_sel"]) + jnp.sum(s["nz"] * s["z_mid"][None, :])

    check_grads(scalar, (jnp.asarray(16.0), jnp.asarray(0.45)), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", ["size", "hlr"])
def test_emulator_inputs_magnify_as_the_selection_does(name):
    """A half-light radius grows by `sqrt(mu)` under either column name, as in `selection.magnification_response`."""
    r, kappa = jnp.array([0.2, 0.5, 2.0]), 0.02
    out = transfer._lensing_inputs({name: r, "mag": r}, jnp.asarray(kappa))
    np.testing.assert_allclose(out[name], r / (1 - kappa), rtol=1e-14)
    response = selection.magnification_response(lambda m: m[name], lambda c, cond, latents: c, {name: r}, {})
    np.testing.assert_allclose(response.dlnN_dkappa, 1.0, rtol=1e-12)
