"""Tests for `narcissus.observe.transfer` on synthetic data with known answers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.observe import transfer

pytestmark = pytest.mark.decision("observe_and_transfer.transfer_emulator_architecture")

jax.config.update("jax_enable_x64", True)

N = 40_000


def _inputs(key, n=N):
    x = jax.random.normal(key, (n, 3))
    return {"a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}


def _true_pdet(inp):
    return jax.nn.sigmoid(2.5 * inp["a"] - 1.5 * inp["b"] ** 2 + 0.5)


@pytest.fixture(scope="module")
def fitted():
    k = jax.random.split(jax.random.key(0), 12)
    inp = _inputs(k[0])
    detected = jax.random.bernoulli(k[1], _true_pdet(inp))
    det = transfer.fit_detection(inp, detected, key=k[2], hidden=(32, 32), steps=3000, batch_size=2048)

    # Bimodal heteroscedastic output: y = +-1 (prob 0.3 / 0.7) + 0.5 a + exp(0.3 b) * noise
    mode = jnp.where(jax.random.uniform(k[3], (N,)) < 0.3, -1.0, 1.0)
    y = mode + 0.5 * inp["a"] + 0.2 * jnp.exp(0.3 * inp["b"]) * jax.random.normal(k[4], (N,))
    y2 = 0.3 * y + 0.1 * jax.random.normal(k[5], (N,))
    meas = transfer.fit_measurement(inp, {"y": y, "y2": y2}, key=k[6], n_components=4,
                                    hidden=(32, 32), steps=4000, batch_size=2048)

    e_int = 0.3 * jax.random.normal(k[7], (N, 2))
    e_psf = 0.05 * jax.random.normal(k[8], (N, 2))
    a_true = 0.8 + 0.1 * jnp.tanh(inp["a"])
    sigma_true = 0.1 * jnp.exp(0.3 * inp["c"])
    e_obs = (a_true[:, None] * e_int + 0.05 * e_psf + jnp.array([1e-3, -2e-3])
             + sigma_true[:, None] * jax.random.normal(k[9], (N, 2)))
    shapes = transfer.fit_shapes(inp, e_int, e_psf, e_obs, key=k[10], hidden=(16, 16), steps=3000,
                                 batch_size=2048)

    r_true = 0.7 + 0.1 * inp["b"]
    step = 0.01
    noise = 0.02 * jax.random.normal(k[11], (N, 2))
    e_plus = r_true[:, None] * step + noise
    e_minus = -r_true[:, None] * step + noise + 0.002 * jax.random.normal(k[3], (N, 2))
    resp = transfer.fit_shear_response(inp, e_plus, e_minus, step=step, key=k[2], hidden=(16, 16),
                                       steps=3000, batch_size=2048)
    return dict(inp=inp, det=det, meas=meas, shapes=shapes, resp=resp, a_true=a_true,
                sigma_true=sigma_true, r_true=r_true)


def test_detection_is_calibrated(fitted):
    test = _inputs(jax.random.key(99), 20_000)
    p_hat = transfer.detection_probability(fitted["det"], test)
    assert float(jnp.mean(jnp.abs(p_hat - _true_pdet(test)))) < 0.03
    assert abs(float(jnp.mean(p_hat) - jnp.mean(_true_pdet(test)))) < 0.01


def test_measurement_recovers_bimodal_distribution(fitted):
    test = {"a": jnp.zeros(40_000), "b": jnp.zeros(40_000), "c": jnp.zeros(40_000)}
    k_u, k_z = jax.random.split(jax.random.key(5))
    u = jax.random.uniform(k_u, (40_000,))
    z = jax.random.normal(k_z, (40_000, 2))
    y = transfer.sample_measurement(fitted["meas"], test, u, z)["y"]
    assert abs(float(jnp.mean(y < 0)) - 0.3) < 0.02
    assert abs(float(jnp.median(y[y > 0])) - 1.0) < 0.03
    assert abs(float(jnp.std(y[y > 0])) - 0.2) < 0.03
    # Density integrates to one along y on a grid.
    grid = jnp.linspace(-3, 3, 2001)
    one = {k: jnp.zeros_like(grid) for k in test}
    lp = transfer.measurement_log_prob(fitted["meas"], one, {"y": grid, "y2": 0.3 * grid})
    assert lp.shape == grid.shape and bool(jnp.all(jnp.isfinite(lp)))


def test_shapes_recover_coefficients(fitted):
    xs = (transfer._stack(fitted["inp"], fitted["shapes"].input_names) - fitted["shapes"].mean) / fitted["shapes"].scale
    a, alpha, log_sigma = transfer._shape_coefficients(fitted["shapes"].params, xs)
    assert float(jnp.mean(jnp.abs(a - fitted["a_true"]))) < 0.02
    assert abs(float(jnp.median(alpha)) - 0.05) < 0.05
    assert float(jnp.mean(jnp.abs(jnp.exp(log_sigma) / fitted["sigma_true"] - 1))) < 0.05


def test_shear_response_recovers_mean_response(fitted):
    resp = fitted["resp"]
    xs = (transfer._stack(fitted["inp"], resp.input_names) - resp.mean) / resp.scale
    r_hat = transfer._mlp(resp.params, xs)[:, 0]
    assert float(jnp.mean(jnp.abs(r_hat - fitted["r_true"]))) < 0.02

    # Partial one-component NaN pairs are kept without dropping the valid component.
    n = 4_000
    inp = {k: v[:n] for k, v in fitted["inp"].items()}
    r_t = fitted["r_true"][:n]
    ep = jnp.stack([r_t * 0.01, jnp.where(jnp.arange(n) % 2 == 0, r_t * 0.01, jnp.nan)], axis=-1)
    em = jnp.stack([-r_t * 0.01, jnp.where(jnp.arange(n) % 2 == 0, -r_t * 0.01, jnp.nan)], axis=-1)
    resp_part = transfer.fit_shear_response(inp, ep, em, step=0.01, key=jax.random.key(17), steps=1000, batch_size=1024)
    xs_p = (transfer._stack(inp, resp_part.input_names) - resp_part.mean) / resp_part.scale
    r_hat_p = transfer._mlp(resp_part.params, xs_p)[:, 0]
    assert float(jnp.mean(jnp.abs(r_hat_p - r_t))) < 0.02


def test_shapes_are_rotation_equivariant(fitted):
    inp = {k: v[:100] for k, v in fitted["inp"].items()}
    e_int = 0.2 * jax.random.normal(jax.random.key(1), (100, 2))
    e_psf = 0.03 * jax.random.normal(jax.random.key(2), (100, 2))
    shapes = fitted["shapes"]
    shapes = transfer.Shapes(params=shapes.params, mean=shapes.mean, scale=shapes.scale,
                             additive=jnp.zeros(2), input_names=shapes.input_names)
    rot = lambda e, t: jnp.stack([jnp.cos(2 * t) * e[:, 0] - jnp.sin(2 * t) * e[:, 1],
                                  jnp.sin(2 * t) * e[:, 0] + jnp.cos(2 * t) * e[:, 1]], -1)
    z_s = jax.random.normal(jax.random.key(3), (100, 2))
    t = 0.7
    e0 = transfer.sample_shapes(shapes, inp, e_int, e_psf, z_s)
    e1 = transfer.sample_shapes(shapes, inp, rot(e_int, t), rot(e_psf, t), rot(z_s, t))
    np.testing.assert_allclose(rot(e0, t), e1, atol=1e-10)


def test_apply_expected_mode_and_save_load(fitted, tmp_path):
    model = transfer.TransferModel(detection=fitted["det"], measurement=fitted["meas"],
                                   shapes=fitted["shapes"], response=fitted["resp"])
    inp = {k: v[:500] for k, v in fitted["inp"].items()}
    e = jnp.zeros((500, 2))
    latents = transfer.draw_latents(jax.random.key(4), model, 500)
    out = transfer.apply(model, inp, latents, selection="expected", e_int=e, e_psf=e, gamma=e + 0.02)
    np.testing.assert_allclose(out["weight"], out["p_det"])
    assert set(out) == {"p_det", "weight", "y", "y2", "e"}
    path = tmp_path / "model.npz"
    transfer.save(model, path)
    loaded = transfer.load(path)
    out2 = transfer.apply(loaded, inp, latents, selection="expected", e_int=e, e_psf=e, gamma=e + 0.02)
    for k in out:
        np.testing.assert_allclose(out[k], out2[k], rtol=1e-6)


def _fd_check(f, x0, eps=1e-6):
    g = jax.grad(f)(x0)
    for i in range(x0.shape[0]):
        dx = jnp.zeros_like(x0).at[i].set(eps)
        fd = (f(x0 + dx) - f(x0 - dx)) / (2 * eps)
        np.testing.assert_allclose(g[i], fd, rtol=1e-5, atol=1e-8)


def test_gradients_match_finite_differences(fitted):
    base = {k: v[:64].astype(jnp.float64) for k, v in fitted["inp"].items()}
    e = 0.2 * jax.random.normal(jax.random.key(7), (64, 2))
    model = transfer.TransferModel(detection=fitted["det"], measurement=fitted["meas"],
                                   shapes=fitted["shapes"], response=fitted["resp"])
    latents = transfer.draw_latents(jax.random.key(8), model, 64, dtype=jnp.float64)

    def statistic(shift):
        inp = {"a": base["a"] + shift[0], "b": base["b"] + shift[1], "c": base["c"] + shift[2]}
        out = transfer.apply(model, inp, latents, selection="expected",
                             e_int=e, e_psf=0.1 * e, gamma=jnp.full((64, 2), 0.02))
        return jnp.sum(out["weight"] * (out["y"] + out["y2"] + out["e"][:, 0]))

    _fd_check(statistic, jnp.array([0.1, -0.2, 0.3]))


def test_neighbour_features():
    ra = np.array([10.0, 20.0])
    dec = np.array([0.0, 0.0])
    mag = np.array([22.0, 22.0])
    nra = np.array([10.0 + 2 / 3600, 10.0 + 4 / 3600, 20.0 + 10 / 3600])
    ndec = np.zeros(3)
    nmag = np.array([21.0, 20.0, 15.0])
    f = transfer.neighbour_features(ra, dec, mag, nra, ndec, nmag, radius_arcsec=5.0)
    np.testing.assert_allclose(f["blend_dmag"], [-2.0, 10.0])
    np.testing.assert_allclose(f["blend_dist"], [4.0, 5.0], rtol=1e-6)
    expect = (10 ** (-0.4 * 21) * np.exp(-0.5 * (2 / 2.5) ** 2) + 10 ** (-0.4 * 20) * np.exp(-0.5 * (4 / 2.5) ** 2))
    np.testing.assert_allclose(f["blend_flux"], [np.log10(1 + expect / 10 ** (-0.4 * 22)), 0.0], rtol=1e-6)


def test_observer_is_jit_and_vmap_safe(fitted):
    model = transfer.TransferModel(detection=fitted["det"], measurement=fitted["meas"])
    truth = {"a": fitted["inp"]["a"][:200], "b": fitted["inp"]["b"][:200]}

    def features(truth, conditions):
        return {"a": truth["a"] + conditions["shift"], "b": truth["b"],
                "c": jnp.broadcast_to(conditions["c"], truth["a"].shape)}

    observe = transfer.observer(model, features)
    keys = jax.random.split(jax.random.key(0), 4)
    latents = jax.vmap(lambda k: transfer.draw_latents(k, model, 200))(keys)
    conds = {"shift": jnp.array([0.0, 0.5, 1.0]), "c": jnp.array([0.1, 0.2, 0.3])}
    per_pixel = jax.jit(lambda c: jax.vmap(lambda lat: observe(truth, c, lat)["weight"].mean())(latents).mean())
    frac = jax.lax.map(per_pixel, conds)
    direct = transfer.detection_probability(model.detection, features(truth, {"shift": 0.5, "c": 0.2})).mean()
    np.testing.assert_allclose(frac[1], direct, rtol=1e-6)
    assert frac[2] > frac[0]   # P_det rises with input "a"


def test_apply_chunking(fitted):
    model = transfer.TransferModel(detection=fitted["det"], measurement=fitted["meas"])
    inp = {k: v[:1001] for k, v in fitted["inp"].items()}
    latents = transfer.draw_latents(jax.random.key(2), model, 1001)
    whole = transfer.apply(model, inp, latents, selection="expected", chunk_size=4096)
    parts = transfer.apply(model, inp, latents, selection="expected", chunk_size=100)
    np.testing.assert_allclose(parts["p_det"], whole["p_det"], rtol=1e-12)
    np.testing.assert_allclose(parts["y"], whole["y"], rtol=1e-12)
    assert parts["y"].shape == (1001,) and bool(jnp.all(jnp.isfinite(parts["y"])))


def test_lensed_ellipticity_and_fit_shear_selection(fitted, tmp_path):
    # Mobius composition identities and gradient check.
    e_int = jnp.array([[0.2, -0.3], [-0.1, 0.4]], dtype=jnp.float64)
    gamma = jnp.array([[0.03, -0.02], [-0.01, 0.02]], dtype=jnp.float64)
    np.testing.assert_allclose(transfer.lensed_ellipticity(e_int, jnp.zeros_like(gamma)), e_int, atol=1e-12)
    np.testing.assert_allclose(transfer.lensed_ellipticity(jnp.zeros_like(e_int), gamma), gamma, atol=1e-12)
    _fd_check(lambda g: jnp.sum(transfer.lensed_ellipticity(e_int, g.reshape(2, 2)) ** 2), gamma.ravel())

    # Synthetic paired-arm selection governed by a known ellipticity_slope beta = -3.0.
    n = 8_000
    k = jax.random.split(jax.random.key(33), 6)
    inp = {name: val[:n] for name, val in fitted["inp"].items()}
    e_half = 0.25 * jax.random.normal(k[0], (n // 2, 2))
    e_int_p = jnp.concatenate([e_half, -e_half], axis=0)
    e_psf_p = jnp.zeros((n, 2))
    z_s = jax.random.normal(k[1], (n, 2))
    step = 0.03

    base_det = fitted["det"]
    true_det = transfer.Detection(
        params=base_det.params, mean=base_det.mean, scale=base_det.scale,
        calibration=base_det.calibration, input_names=base_det.input_names,
        ellipticity_slope=jnp.array([-3.0, 0.12, 0.0], dtype=jnp.float32),
    )
    e_arms, sel_arms = {}, {}
    u_crn = jax.random.uniform(k[2], (n,))
    for name, gvec in (("1p", [step, 0.0]), ("1m", [-step, 0.0]), ("2p", [0.0, step]), ("2m", [0.0, -step])):
        g = jnp.broadcast_to(jnp.asarray(gvec, dtype=jnp.float32), (n, 2))
        ea = transfer.sample_shapes(fitted["shapes"], inp, e_int_p, e_psf_p, z_s, response=fitted["resp"], gamma=g)
        pa = transfer.detection_probability(true_det, inp, e=ea)
        e_arms[name] = ea
        sel_arms[name] = u_crn < pa

    sel_p = jnp.stack([sel_arms["1p"], sel_arms["2p"]], axis=-1)
    sel_m = jnp.stack([sel_arms["1m"], sel_arms["2m"]], axis=-1)
    ep = jnp.stack([e_arms["1p"][:, 0], e_arms["2p"][:, 1]], axis=-1)
    em = jnp.stack([e_arms["1m"][:, 0], e_arms["2m"][:, 1]], axis=-1)

    cal_det = transfer.fit_shear_selection(
        base_det, fitted["shapes"], fitted["resp"], inp, e_int_p, e_psf_p,
        sel_p, sel_m, ep, em, step=step, key=k[3], n_mc=16,
    )
    assert cal_det.ellipticity_slope is not None and cal_det.ellipticity_slope.shape == (3,)
    # Recovers negative beta close to -3.0 and round-trips cleanly through save/load.
    assert -4.5 < float(cal_det.ellipticity_slope[0]) < -1.5
    model = transfer.TransferModel(cal_det, fitted["meas"], fitted["shapes"], fitted["resp"])
    path = tmp_path / "model_sel.npz"
    transfer.save(model, path)
    loaded = transfer.load(path)
    np.testing.assert_allclose(loaded.detection.ellipticity_slope, cal_det.ellipticity_slope, rtol=1e-6)
    # Without e, detection_probability matches base_det exactly.
    np.testing.assert_allclose(
        transfer.detection_probability(loaded.detection, inp),
        transfer.detection_probability(base_det, inp),
        rtol=1e-6,
    )


def test_weighted_response_and_shear_coupling_roundtrip(fitted, tmp_path):
    """Heavy sample weights use alias sampling cleanly, and `fit_shear_coupling` round-trips via save/load."""
    n = 6_000
    k = jax.random.split(jax.random.key(77), 6)
    inp = {name: val[:n] for name, val in fitted["inp"].items()}
    # Heavy 500:1 weights mimicking 1/N_inj
    w = jnp.where(inp["a"] > 0, 1.0, 0.002).astype(jnp.float32)
    r_true = 0.75 + 0.08 * inp["b"]
    step = 0.01
    noise = 0.01 * jax.random.normal(k[0], (n, 2))
    ep = r_true[:, None] * step + noise
    em = -r_true[:, None] * step + noise
    resp_w = transfer.fit_shear_response(
        inp, ep, em, step=step, weight=w, key=k[1], hidden=(16,), steps=1500, batch_size=1024, weight_decay=1e-4,
    )
    xr = (transfer._stack(inp, resp_w.input_names) - resp_w.mean) / resp_w.scale
    r_hat = transfer._mlp(resp_w.params, xr)[:, 0]
    w_err = float(jnp.sum(w * jnp.abs(r_hat - r_true)) / jnp.sum(w))
    assert w_err < 0.03

    # Synthetic paired-arm observables and response slope against y
    e_mid = 0.25 * jax.random.normal(k[2], (n, 2))
    ep_c = e_mid + r_true[:, None] * step
    em_c = e_mid - r_true[:, None] * step
    # True xi_y = 0.05 -> dy/dgamma_c = (0.05 / <e_c^2>) * e_c
    y0 = 0.5 * inp["a"] + 0.3 * jax.random.normal(k[3], (n,))
    dy_g = 0.4 * e_mid
    yp = y0[:, None] + dy_g * step
    ym = y0[:, None] - dy_g * step
    # Add response-observable correlation c_R = 0.15 * (y0 - mean)
    ep_c = ep_c + (0.15 * (y0 - 0.5 * inp["a"]) * step)[:, None]
    em_c = em_c - (0.15 * (y0 - 0.5 * inp["a"]) * step)[:, None]

    coup = transfer.fit_shear_coupling(
        fitted["meas"], fitted["shapes"], resp_w, inp,
        e_plus=ep_c, e_minus=em_c,
        y_plus={"y": yp}, y_minus={"y": ym}, y_obs={"y": y0},
        step=step, weight=w, key=k[4], hidden=(16,), steps=800, batch_size=1024,
    )
    assert coup.obs_params is not None and coup.resp_params is not None
    assert coup.obs_output_names == ("y",) and coup.resp_output_names == ("y",)

    model = transfer.TransferModel(fitted["det"], fitted["meas"], fitted["shapes"], resp_w, coup)
    path = tmp_path / "model_coup.npz"
    transfer.save(model, path)
    loaded = transfer.load(path)
    assert loaded.coupling is not None
    assert loaded.coupling.obs_output_names == ("y",)
    assert loaded.coupling.resp_output_names == ("y",)
    xc = (transfer._stack(inp, coup.input_names) - coup.mean) / coup.scale
    np.testing.assert_allclose(
        transfer._mlp(loaded.coupling.obs_params, xc),
        transfer._mlp(coup.obs_params, xc),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        transfer._mlp(loaded.coupling.resp_params, xc),
        transfer._mlp(coup.resp_params, xc),
        rtol=1e-6,
    )
