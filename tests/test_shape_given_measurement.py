"""Shape noise, shear response and selection response when shape depends on the measured quantities.

A made-up survey with known answers. At true property ``x`` a galaxy is measured at
``y = m(x) + d`` with ``d ~ N(0, S^2)``; its shape noise then has ``sigma^2 = V0 exp(B d)``,
its shear response is ``R = R0 + R1 d``, and shear moves ``y`` by ``(K0 + K1 d) (e . gamma)``.
One-layer networks represent the survey exactly, and the statistics of any sample are
one-dimensional integrals over ``d``, so any disagreement is an error in how the model is
integrated or drawn.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.observe import emulated, selection, transfer

pytestmark = pytest.mark.decision("observe_and_transfer.transfer_emulator_architecture")

jax.config.update("jax_enable_x64", True)

SLOPE, S = 0.4, 0.5  # m(x) = SLOPE x
V0, B = 0.04, 0.9
R0, R1 = 0.8, 0.1
K0, K1 = 0.6, 0.3
T = 0.7  # weight exp(T y)


def _linear(rows, bias):
    return [(jnp.asarray(rows, dtype=jnp.float64), jnp.asarray(bias, dtype=jnp.float64))]


def _survey(*, shapes_see_y: bool) -> transfer.TransferModel:
    def std(d):
        return dict(mean=jnp.zeros(d), scale=jnp.ones(d))

    diag = 1.0 / S
    measurement = transfer.Measurement(
        params=_linear([[0.0, SLOPE, 0.0]], [0.0, 0.0, math.log(math.expm1(diag - 1e-3))]), **std(1),
        out_mean=jnp.zeros(1), out_scale=jnp.ones(1), out_min=jnp.full(1, -50.0), out_max=jnp.full(1, 50.0),
        n_components=1, input_names=("x",), output_names=("y",),
    )
    detection = transfer.Detection(params=_linear([[0.0]], [40.0]), **std(1), calibration=jnp.array([1.0, 0.0]),
                                   input_names=("x",))
    log_sigma0 = 0.5 * math.log(V0)
    v_mean = _average(_variance)
    if shapes_see_y:
        shapes = transfer.Shapes(
            params=_linear([[0.0, 0.0, -0.5 * B * SLOPE], [0.0, 0.0, 0.5 * B]], [0.0, 0.0, log_sigma0]), **std(2),
            additive=jnp.zeros(2), input_names=("x", "y"))
        response = transfer.ShearResponse(params=_linear([[-R1 * SLOPE], [R1]], [R0]), **std(2),
                                          selection=jnp.zeros(()), input_names=("x", "y"))
    else:  # the same survey with v and R averaged over y at fixed x
        shapes = transfer.Shapes(params=_linear([[0.0, 0.0, 0.0]], [0.0, 0.0, 0.5 * math.log(v_mean / (1 - 2 * v_mean))]),
                                 **std(1), additive=jnp.zeros(2), input_names=("x",))
        response = transfer.ShearResponse(params=_linear([[0.0]], [R0]), **std(1), selection=jnp.zeros(()),
                                          input_names=("x",))
    coupling = transfer.ShearCoupling(params=_linear([[-K1 * SLOPE], [K1]], [K0]), **std(2), input_names=("x", "y"),
                                      lowest=jnp.full(1, -jnp.inf), output_names=("y",), limits=(None,))
    return transfer.TransferModel(detection, measurement, shapes, response, coupling)


def _variance(d):
    """Shape variance per component at ``y = m(x) + d``."""
    sigma_sq = V0 * np.exp(B * d)
    return sigma_sq / (1 + 2 * sigma_sq)


def _average(f, t: float = 0.0, lo: float = -math.inf) -> float:
    """Mean of ``f(d)`` over ``d ~ N(0, S^2)`` above ``lo``, weighted by ``exp(t d)``."""
    d = np.linspace(max(lo, -10 * S), 10 * S, 40_001)
    w = np.exp(-0.5 * (d / S) ** 2 + t * d)
    return float(np.trapezoid(w * f(d), d) / np.trapezoid(w, d))


def _exact(t: float = T) -> dict[str, float]:
    """Statistics of the sample weighted by ``exp(t y)``."""
    return {
        "sigma_e": math.sqrt(_average(_variance, 2 * t)),
        "R_gamma": R0 + R1 * t * S**2,
        "R_sel": t * _average(lambda d: (K0 + K1 * d) * _variance(d), t),
    }


def _population(n: int = 64) -> dict[str, jax.Array]:
    return {"x": jnp.linspace(-1.0, 1.0, n), "z": jnp.full(n, 0.5)}


def _cond(**extra):
    return {"z_edges": jnp.array([0.0, 1.0]), "outputs": ("y",), "n_quad": 12, **extra}


def test_expected_statistics_of_a_weighted_sample():
    cond = _cond(weight_fn=lambda y, t, inp: jnp.exp(t * y["y"]))
    exact = _exact()
    out = selection.selected_sample(T, _survey(shapes_see_y=True), _population(), cond)
    for name, value in exact.items():
        np.testing.assert_allclose(out[name][0], value, rtol=1e-6, err_msg=name)

    # A shape layer that sees only x puts the same total shape variance in the wrong galaxies.
    blind = selection.selected_sample(T, _survey(shapes_see_y=False), _population(), cond)
    assert float(blind["sigma_e"][0]) < 0.9 * exact["sigma_e"]


def test_expected_statistics_of_a_cut_sample():
    """A lower cut's selection response is the flux of ``v`` across the cut edge."""
    cut = 0.2
    pop = _population()
    edge = cut - SLOPE * np.asarray(pop["x"])
    passing = np.array([0.5 * math.erfc(d / S / math.sqrt(2)) for d in edge])
    var = np.sum(passing * [_average(_variance, lo=d) for d in edge]) / passing.sum()
    density = np.exp(-0.5 * (edge / S) ** 2) / (S * math.sqrt(2 * math.pi))
    r_sel = np.sum((K0 + K1 * edge) * density * _variance(edge)) / passing.sum()
    out = selection.selected_sample({"y": (cut, None)}, _survey(shapes_see_y=True), pop, _cond())
    np.testing.assert_allclose(out["sigma_e"][0], math.sqrt(var), rtol=1e-3)
    np.testing.assert_allclose(out["R_sel"][0], r_sel, rtol=5e-3)


def test_32_bit_populations_far_below_a_cut_are_finite():
    pop = {k: v.astype(jnp.float32) for k, v in _population().items()}
    cut = {"y": (2.6, None)}  # 4.4 to 6 standard deviations above the galaxies
    single, double = (selection.selected_sample(cut, _survey(shapes_see_y=True), p, _cond()) for p in (pop, _population()))
    for name in ("sigma_e", "R_gamma", "R_sel"):
        np.testing.assert_allclose(single[name], double[name], rtol=0.02, err_msg=name)


def test_shear_acts_only_through_the_shift_of_measured_quantities():
    """A detection probability that grows with true size adds no selection response to a cut on ``y``.

    Objects that shear brings into a sample arrive at the edge of the cut, and the shift
    already carries them there.
    """
    survey = _survey(shapes_see_y=True)
    w, b = survey.shapes.params[0]
    round_ = dataclasses.replace(survey, shapes=dataclasses.replace(survey.shapes, params=[(w, b.at[0].set(0.5))]))
    sized = dataclasses.replace(round_, detection=transfer.Detection(
        params=_linear([[0.0], [2.0]], [0.0]), mean=jnp.zeros(2), scale=jnp.ones(2), calibration=jnp.array([1.0, 0.0]),
        input_names=("x", "size")))
    pop = {**_population(), "size": jnp.ones(64), "e_abs": jnp.full(64, 0.3)}
    out = [selection.selected_sample({"y": (0.2, None)}, m, pop, _cond())["R_sel"][0] for m in (round_, sized)]
    assert float(out[0]) > 0.01
    np.testing.assert_allclose(out[1], out[0], rtol=1e-10)


def test_shift_of_a_quantity_stored_relative_to_its_limit():
    """For ``y = log10(q - limit)`` the shift of ``ln q`` is recovered from sheared arms and crosses a cut on ``q`` whole."""
    limit, k0, n, h = 0.5, 1.5, 200_000, 0.01
    k = jax.random.split(jax.random.key(8), 4)
    model = _survey(shapes_see_y=True)
    x = jnp.tile(_population()["x"], n // 64)
    y = SLOPE * x + S * jax.random.normal(k[0], x.shape)
    e = 0.2 * jax.random.normal(k[1], (len(x), 2))

    def arm(sign):
        return {"y": jnp.log10((limit + 10 ** y[:, None]) * jnp.exp(sign * h * k0 * e) - limit)}

    fitted = transfer.fit_shear_coupling({"x": x, "y": y}, e_plus=e, e_minus=e, y_plus=arm(1), y_minus=arm(-1), step=h,
                                         weight=y > -1.0, limits={"y": limit}, key=k[2], hidden=(16,), steps=1000)
    model = dataclasses.replace(model, coupling=fitted)
    cut = 0.75
    edge = math.log10(cut - limit)
    out = selection.selected_sample({"y": (edge, None)}, model, _population(), _cond())
    d = edge - SLOPE * np.asarray(_population()["x"])
    density = np.exp(-0.5 * (d / S) ** 2) / (S * math.sqrt(2 * math.pi)) / ((cut - limit) * math.log(10))
    passing = np.mean([0.5 * math.erfc(v / S / math.sqrt(2)) for v in d])
    r_sel = np.mean(density * cut * k0 * _variance(d)) / passing
    np.testing.assert_allclose(out["R_sel"][0], r_sel, rtol=0.02)

    zeros = jnp.zeros((len(x), 2))
    latents = transfer.draw_latents(k[3], model, len(x), dtype=jnp.float64)
    mean_e = []
    for g in (0.02, -0.02):
        cat = transfer.apply(model, {"x": x}, latents, e_int=zeros, e_psf=zeros, gamma=zeros.at[:, 0].set(g))
        w = cat["weight"] * (cat["y"] > edge)
        mean_e.append(float(jnp.sum(w * cat["e"][:, 0]) / jnp.sum(w)))
    np.testing.assert_allclose((mean_e[0] - mean_e[1]) / 0.04, out["R_total"][0], rtol=0.02)


@pytest.mark.parametrize("cut", [0.505, 0.55, 0.75, None])
@pytest.mark.parametrize("power", [0.0, 0.5, -3.0])
def test_selection_response_converges_next_to_a_limit(cut, power):
    """For ``y = log10(q - limit)`` shear moves ``y`` without bound at the limit; the response still needs few nodes."""
    limit, k0 = 0.5, 1.5
    model = _survey(shapes_see_y=True)
    coupling = transfer.ShearCoupling(params=_linear([[0.0], [0.0]], [k0]), mean=jnp.zeros(2), scale=jnp.ones(2),
                                      input_names=("x", "y"), lowest=jnp.full(1, -jnp.inf), output_names=("y",), limits=(limit,))
    edge = -math.inf if cut is None else math.log10(cut - limit)
    d = np.linspace(max(edge, -10 * S), 10 * S, 400_001)  # y at x = 0
    q = limit + 10.0**d
    p = np.exp(-0.5 * (d / S) ** 2) / (S * math.sqrt(2 * math.pi))
    inside = np.trapezoid(p * _variance(d) * k0 * power * q**power, d)  # v kappa dw / d ln q
    face = 0.0 if cut is None else p[0] * q[0] ** power * _variance(d[0]) * k0 * q[0] / ((q[0] - limit) * math.log(10))
    exact = (face + inside) / np.trapezoid(p * q**power, d)
    out = selection.selected_sample(
        power, dataclasses.replace(model, coupling=coupling), {"x": jnp.zeros(1), "z": jnp.full(1, 0.5)},
        _cond(weight_fn=lambda y, a, inp: (limit + 10.0 ** y["y"]) ** a, n_quad=4,
              cuts_fn=lambda a, inp: {} if cut is None else {"y": (edge, None)}))
    np.testing.assert_allclose(out["R_sel"][0], exact, atol=2e-3)


def test_drawn_catalogue_carries_shape_noise_and_selection_response():
    n, h = 400_000, 0.02
    model = _survey(shapes_see_y=True)
    x = jnp.tile(_population()["x"], n // 64)
    n = x.shape[0]
    zeros = jnp.zeros((n, 2))
    latents = transfer.draw_latents(jax.random.key(0), model, n, dtype=jnp.float64)
    mean_e = []
    for g in (h, -h):
        cat = transfer.apply(model, {"x": x}, latents, e_int=zeros, e_psf=zeros,
                             gamma=jnp.broadcast_to(jnp.array([g, 0.0]), (n, 2)))
        w = jnp.exp(T * cat["y"]) * cat["weight"]
        mean_e.append(float(jnp.sum(w * cat["e"][:, 0]) / jnp.sum(w)))
    exact = _exact()
    sigma_e = float(jnp.sqrt(jnp.sum(w**2 * jnp.sum(cat["e"] ** 2, axis=1) / 2) / jnp.sum(w**2)))
    np.testing.assert_allclose(sigma_e, exact["sigma_e"], rtol=0.02)
    np.testing.assert_allclose((mean_e[0] - mean_e[1]) / (2 * h), exact["R_gamma"] + exact["R_sel"], rtol=0.01)


def test_smooth_cut_on_a_drawn_catalogue_selects_on_shape():
    """`emulated.observe` with one measured cut keeps the correlation between that quantity and shape."""
    n = 200_000
    model = _survey(shapes_see_y=True)
    c = {"x": jnp.zeros(n), "mag": jnp.zeros(n), "hlr": jnp.ones(n), "e_int": jnp.zeros((n, 2)),
         "gamma": jnp.zeros((n, 2))}
    cond = {"transfer": model, "e_psf": jnp.zeros(2), "selection": {"y": (0.5, None, 1e-3)}}
    cat = emulated.observe(c, cond, transfer.draw_latents(jax.random.key(1), model, n, dtype=jnp.float64))
    var = jnp.sum(cat["weight"] * jnp.sum(cat["e"] ** 2, axis=1) / 2) / jnp.sum(cat["weight"])
    np.testing.assert_allclose(var, _average(_variance, lo=0.5), rtol=0.03)


def test_shear_counts_once_when_a_layer_takes_the_ellipticity():
    """With a shift layer, a measured quantity that follows ``|e_int|^2`` is not moved again by the lensed ellipticity."""
    n = 1000
    model = _survey(shapes_see_y=True)
    coupling = transfer.ShearCoupling(params=_linear([[0.0], [0.0]], [K0]), mean=jnp.zeros(2), scale=jnp.ones(2),
                                      input_names=("y", "airmass"), lowest=jnp.full(1, -jnp.inf), output_names=("y",),
                                      limits=(None,))
    model = dataclasses.replace(
        model, measurement=dataclasses.replace(model.measurement, input_names=("e_sq",)), response=None, coupling=coupling,
        shapes=dataclasses.replace(model.shapes, params=_linear([[0.0, 0.0, 0.0]], [1.0, 0.0, -20.0]), mean=jnp.zeros(1),
                                   scale=jnp.ones(1), input_names=("x",)))
    c = {"x": jnp.zeros(n), "e_int": jnp.tile(jnp.array([[0.3, 0.0]]), (n, 1)), "airmass": jnp.ones(n)}
    latents = transfer.draw_latents(jax.random.key(1), model, n, dtype=jnp.float64)
    y = [emulated.observe({**c, "gamma": jnp.tile(jnp.array([[g, 0.0]]), (n, 1))},
                          {"transfer": model, "e_psf": jnp.zeros(2)}, latents)["y"] for g in (0.01, -0.01)]
    np.testing.assert_allclose((y[0] - y[1]) / 0.02, K0 * 0.3, rtol=1e-6)


def test_layers_fitted_on_sheared_arms_recover_the_survey(tmp_path):
    n, h = 60_000, 0.01
    truth = _survey(shapes_see_y=True)
    k = jax.random.split(jax.random.key(3), 7)
    x = jax.random.normal(k[0], (n,))
    y = SLOPE * x + S * jax.random.normal(k[1], (n,))
    dy = y - SLOPE * x
    e = transfer._disc_noise(0.5 * jnp.log(V0 * jnp.exp(B * dy))[:, None], jax.random.normal(k[2], (n, 2)))
    r = (R0 + R1 * dy)[:, None]
    fit = dict(hidden=(16,), steps=3000, batch_size=2048)
    shapes = transfer.fit_shapes({"x": x, "y": y}, jnp.zeros((n, 2)), jnp.zeros((n, 2)), e, key=k[3], **fit)
    response = transfer.fit_shear_response({"x": x, "y": y}, e + r * h, e - r * h, step=h, key=k[4],
                                           weight_decay=1e-6, **fit)
    coupling = transfer.fit_shear_coupling(
        {"x": x, "y": y}, e_plus=e + r * h, e_minus=e - r * h,
        y_plus={"y": y[:, None] + (K0 + K1 * dy)[:, None] * e * h},
        y_minus={"y": y[:, None] - (K0 + K1 * dy)[:, None] * e * h},
        step=h, key=k[5], **fit)
    path = tmp_path / "model.npz"
    transfer.save(transfer.TransferModel(truth.detection, truth.measurement, shapes, response, coupling), path)
    out = selection.selected_sample(T, transfer.load(path), _population(),
                                    _cond(weight_fn=lambda y, t, inp: jnp.exp(t * y["y"])))
    for name, value in _exact().items():
        np.testing.assert_allclose(out[name][0], value, rtol=0.02, err_msg=name)


def test_ellipticity_dependent_detection_is_calibrated_with_drawn_measurements():
    """`fit_shear_selection` recovers a known ``|e|^2`` slope when the shape layer takes measured quantities."""
    n, h, beta = 60_000, 0.03, -3.0
    truth = _survey(shapes_see_y=True)
    detection = transfer.Detection(params=_linear([[0.0]], [0.0]), mean=jnp.zeros(1), scale=jnp.ones(1),
                                   calibration=jnp.array([1.0, 0.0]), input_names=("x",),
                                   ellipticity_slope=jnp.array([beta, 0.1, 0.0]))
    model = transfer.TransferModel(detection, truth.measurement, truth.shapes, truth.response)
    inputs, zeros = {"x": jnp.linspace(-1, 1, n)}, jnp.zeros((n, 2))
    latents = transfer.draw_latents(jax.random.key(4), model, n, dtype=jnp.float64)
    # Pairing each draw with its mirror image removes the shape noise from the arms' mean ellipticity.
    e, sel = {}, {}
    for sign in (1, -1):
        for c in (0, 1):
            g = jnp.zeros((n, 2)).at[:, c].set(sign * h)
            cat = transfer.apply(model, inputs, latents, e_int=zeros, e_psf=zeros, gamma=g)
            e[sign, c], sel[sign, c] = cat["e"][:, c], cat["weight"] > 0

    def column(d, sign):
        return jnp.stack([d[sign, 0], d[sign, 1]], axis=-1)

    fitted = transfer.fit_shear_selection(
        detection, truth.shapes, truth.response, inputs, zeros, zeros, column(sel, 1), column(sel, -1),
        column(e, 1), column(e, -1), step=h, key=jax.random.key(5), measurement=truth.measurement)
    np.testing.assert_allclose(fitted.ellipticity_slope[0], beta, rtol=0.15)


def test_drawn_noise_stays_in_the_unit_disc_with_the_modeled_variance():
    z = jax.random.normal(jax.random.key(6), (400_000, 2), dtype=jnp.float64)
    for log_sigma in map(jnp.asarray, (-3.0, -1.0, 0.5)):
        n = transfer._disc_noise(log_sigma, z)
        assert float(jnp.max(jnp.sum(n**2, axis=1))) <= 1.0 + 1e-12
        np.testing.assert_allclose(jnp.mean(n**2), transfer._noise_variance(log_sigma), rtol=0.01)


def test_more_than_three_measured_quantities_is_an_error():
    model = _survey(shapes_see_y=True)
    with pytest.raises(ValueError, match="at most 3"):
        selection.selected_sample(T, model, _population(), _cond(outputs=("a", "b", "c")))
