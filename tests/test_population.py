"""Unit tests for narcissus.galaxies.population."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from narcissus.contracts.truth import ObjectType, Spin2Convention, TruthCatalog
from narcissus.galaxies import population as pop

pytestmark = [
    pytest.mark.decision("galaxies_and_survey.galaxy_population_morphology"),
    pytest.mark.decision("spin2_convention"),
]

jax.config.update("jax_enable_x64", True)

BANDS = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z", "bessell-B")


@pytest.fixture(scope="module")
def tables():
    return pop.sed_tables(BANDS, z_max=4.0, dz=0.004)


@pytest.fixture(scope="module")
def params():
    return pop.default_params()


def test_distances_match_quadrature(tables):
    z = 1.2
    dc = 2997.92458 / 0.7 * integrate.quad(lambda x: 1.0 / np.sqrt(0.3 * (1 + x) ** 3 + 0.7), 0.0, z)[0]
    iz = int(round(z / 0.004)) - 1
    assert np.isclose(float(tables.distance_modulus[iz]), 5 * np.log10((1 + z) * dc * 1e5), atol=1e-4)
    assert np.isclose(float(tables.angular_diameter_distance[iz]), dc / (1 + z), rtol=1e-5)


def test_rest_frame_reference_band_is_unity(tables):
    # At z -> 0 the B-band flux per unit B-band luminosity is 1 for every template.
    g0 = np.asarray(tables.galaxy[:, 0, -1])
    g1 = np.asarray(tables.galaxy[:, 1, -1])
    assert np.allclose(g0, 1.0, atol=0.025)
    assert np.allclose(2.0 * g0 - g1, 1.0, atol=2e-3)


def test_stellar_sequence_reddens(tables):
    g_r = np.asarray(tables.star[:, 1] - tables.star[:, 2])
    assert g_r[0] < 0.0 < g_r[-1]
    assert np.all(np.diff(g_r) > -0.02)


def test_lyman_break_dims_u_band_at_high_redshift(tables):
    iz = int(round(3.5 / 0.004)) - 1
    u_over_r = np.asarray(tables.galaxy[:, iz, 0] / tables.galaxy[:, iz, 2])
    assert np.all(u_over_r < 0.05)


def test_sampled_counts_match_galaxy_nz(tables, params):
    nz = pop.galaxy_nz(params.galaxies, tables, mag_limit=22.0, band="cfht_megacam-r")
    expected = np.trapezoid(np.asarray(nz), np.asarray(tables.z), axis=1) * 3600.0 * 0.5
    p = pop.sample_population(params, tables, 0.5, jax.random.key(1), mag_limit=22.0, band="cfht_megacam-r")
    for k in range(2):
        n = np.sum(p.population == k)
        assert abs(n - expected[k]) < 5 * np.sqrt(expected[k])
    galaxies = p.object_type == int(ObjectType.GALAXY)
    r = 22.5 - 2.5 * np.log10(p.flux[galaxies, 2])
    assert np.mean(r < 22.0) > 0.2


def test_absolute_magnitudes_follow_schechter(tables, params):
    z = jnp.full(200_000, 0.5)
    props = pop.sample_galaxy_properties(
        params.galaxies, tables, z, jnp.zeros(200_000, dtype=int), jax.random.key(2), mag_limit=40.0, band="cfht_megacam-r"
    )
    m = np.linspace(-26.0, -12.0, 4001)
    log_phi = np.asarray(pop._schechter_log_phi(params.galaxies, jnp.full_like(jnp.asarray(m), 0.5), jnp.asarray(m))[0])
    pdf = np.exp(log_phi) / np.trapezoid(np.exp(log_phi), m)
    mean = np.trapezoid(m * pdf, m)
    sample = np.asarray(props.abs_mag)
    assert abs(sample.mean() - mean) < 5 * sample.std() / np.sqrt(sample.size)


def test_importance_weights_reproduce_direct_sampling(tables, params):
    # Reweighting draws at one parameter set must reproduce counts at another.
    shifted = params._replace(galaxies=params.galaxies._replace(m_star=params.galaxies.m_star + 0.2))
    kw = dict(mag_limit=21.0, band="cfht_megacam-r")
    q = pop.sample_population(params, tables, 4.0, jax.random.key(3), **kw)
    p = pop.sample_population(shifted, tables, 4.0, jax.random.key(4), **kw)
    gq, gp = q.object_type == 0, p.object_type == 0

    def logd(prm, s, sel):
        return np.asarray(pop.galaxy_log_density(
            prm.galaxies, tables, jnp.asarray(s.z[sel]), jnp.asarray(s.abs_mag[sel]),
            jnp.asarray(s.log_sed[sel]), jnp.asarray(s.log_r50[sel]), jnp.asarray(s.population[sel].astype(int))))

    w = np.exp(logd(shifted, q, gq) - logd(params, q, gq))
    edges = np.linspace(16.0, 21.0, 11)
    r_q = 22.5 - 2.5 * np.log10(q.flux[gq, 2])
    r_p = 22.5 - 2.5 * np.log10(p.flux[gp, 2])
    reweighted = np.histogram(r_q, edges, weights=w)[0]
    direct = np.histogram(r_p, edges)[0]
    sigma = np.sqrt(direct + np.histogram(r_q, edges, weights=w**2)[0])
    assert np.all(np.abs(reweighted - direct) < 5 * sigma + 3)


def _with_knots(g, slope):
    """``g`` with its SED mix re-expressed on four redshift knots, plus a luminosity slope."""
    knots = jnp.array([0.0, 0.5, 1.2, 3.0])
    w = (knots / 3.0)[None, :]
    mix = lambda a: a[:, :1] * (1.0 - w.reshape(w.shape + (1,) * (a.ndim - 2))) + a[:, 1:] * w.reshape(w.shape + (1,) * (a.ndim - 2))  # noqa: E731
    return g._replace(sed_redshifts=knots, sed_logits=mix(g.sed_logits),
                      log_sed_concentration=mix(g.log_sed_concentration), sed_logits_slope=slope)


def test_sed_knots_on_the_line_change_nothing(tables, params):
    z, m = jnp.linspace(0.01, 3.9, 500), jnp.linspace(-24.0, -14.0, 500)
    two = pop._log_dirichlet_alpha(params.galaxies, z, m)
    four = pop._log_dirichlet_alpha(_with_knots(params.galaxies, 0.0), z, m)
    assert np.allclose(two, four, atol=1e-10)


def test_luminosity_dependent_mix_is_sampled_as_its_density_says(tables, params):
    slope = jnp.zeros((2, 5)).at[0, 3].set(-0.3)
    shifted = params._replace(galaxies=_with_knots(params.galaxies, slope))
    kw = dict(mag_limit=21.0, band="cfht_megacam-r")
    q = pop.sample_population(params, tables, 4.0, jax.random.key(6), **kw)
    p = pop.sample_population(shifted, tables, 4.0, jax.random.key(7), **kw)
    gq, gp = (q.object_type == 0) & (q.population == 0), (p.object_type == 0) & (p.population == 0)
    args = [jnp.asarray(a[gq]) for a in (q.z, q.abs_mag, q.log_sed, q.log_r50, q.population.astype(int))]
    w = np.exp(np.asarray(pop.galaxy_log_density(shifted.galaxies, tables, *args)
                          - pop.galaxy_log_density(params.galaxies, tables, *args)))
    edges = np.linspace(0.0, 1.0, 11)
    direct = np.histogram(np.exp(p.log_sed[gp, 3]), edges)[0]
    reweighted = np.histogram(np.exp(q.log_sed[gq, 3]), edges, weights=w)[0]
    unweighted = np.histogram(np.exp(q.log_sed[gq, 3]), edges)[0]
    sigma = np.sqrt(direct + np.histogram(np.exp(q.log_sed[gq, 3]), edges, weights=w**2)[0])
    assert np.all(np.abs(reweighted - direct) < 5 * sigma + 3)
    assert np.any(np.abs(unweighted - direct) > 5 * sigma)


def test_galaxy_log_density_gradient_matches_finite_differences(tables, params):
    p = pop.sample_population(params, tables, 0.02, jax.random.key(5), mag_limit=22.0, band="cfht_megacam-r")
    g = p.object_type == 0
    args = (jnp.asarray(p.z[g]), jnp.asarray(p.abs_mag[g]), jnp.asarray(p.log_sed[g]), jnp.asarray(p.log_r50[g]),
            jnp.asarray(p.population[g].astype(int)))

    def total(x):
        prm = params.galaxies._replace(m_star=x[0:2], alpha=x[2:4], log_sed_concentration=x[4:8].reshape(2, 2))
        return jnp.sum(pop.galaxy_log_density(prm, tables, *args))

    x0 = jnp.concatenate([params.galaxies.m_star, params.galaxies.alpha, params.galaxies.log_sed_concentration.ravel()])
    grad = np.asarray(jax.grad(total)(x0))
    h = 1e-5
    fd = np.array([(total(x0.at[i].add(h)) - total(x0.at[i].add(-h))) / (2 * h) for i in range(x0.size)])
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-6)


def test_galaxy_nz_and_star_log_density_gradients(tables, params):
    def total_nz(m_star):
        prm = params.galaxies._replace(m_star=m_star)
        return jnp.sum(pop.galaxy_nz(prm, tables, mag_limit=22.0, band="cfht_megacam-r"))

    x0 = params.galaxies.m_star
    grad = np.asarray(jax.grad(total_nz)(x0))
    h = 1e-5
    fd = np.array([(total_nz(x0.at[i].add(h)) - total_nz(x0.at[i].add(-h))) / (2 * h) for i in range(2)])
    assert np.allclose(grad, fd, rtol=1e-4)

    v = jnp.linspace(17.0, 23.0, 32)
    u = jnp.linspace(-2.0, 3.0, 32)

    def total_star(x):
        s = pop.StarParams(log10_density=x[0:2], count_slope=x[2:4], type_mean=x[4:6], type_scatter=x[6:8])
        return jnp.sum(pop.star_log_density(s, v, u))

    xs = jnp.concatenate([params.stars.log10_density, params.stars.count_slope, params.stars.type_mean, params.stars.type_scatter])
    grad_s = np.asarray(jax.grad(total_star)(xs))
    fd_s = np.array([(total_star(xs.at[i].add(h)) - total_star(xs.at[i].add(-h))) / (2 * h) for i in range(xs.size)])
    assert np.allclose(grad_s, fd_s, rtol=1e-5, atol=1e-6)


def test_pathwise_flux_gradient_matches_finite_differences(tables, params):
    z = jnp.linspace(0.1, 2.0, 64)
    population = jnp.arange(64) % 2

    def total_r_flux(m_star):
        prm = params.galaxies._replace(m_star=m_star)
        props = pop.sample_galaxy_properties(prm, tables, z, population, jax.random.key(6), mag_limit=24.0, band="cfht_megacam-r")
        return jnp.sum(props.flux[:, 2]) + jnp.sum(props.hlr)

    x0 = params.galaxies.m_star
    grad = np.asarray(jax.grad(total_r_flux)(x0))
    h = 1e-5
    fd = np.array([(total_r_flux(x0.at[i].add(h)) - total_r_flux(x0.at[i].add(-h))) / (2 * h) for i in range(2)])
    assert np.allclose(grad, fd, rtol=1e-4)


def test_observe_noise_and_gradient():
    flux = jnp.full((200_000, 2), 10.0)
    hlr = jnp.zeros(200_000)
    noise = pop.NoiseModel(
        sky_noise=jnp.array([0.5, 1.0]), aperture=jnp.array([1.0, 1.0]), poisson_scale=jnp.array([0.0, 0.1]),
        depth_scatter=jnp.zeros(2), psf_hlr=jnp.array(0.35), psf_scatter=jnp.array(0.0),
        radius_scale=jnp.array(1.0), radius_noise=jnp.array(0.0),
    )
    obs = pop.observe(flux, hlr, jax.random.key(7), noise, detection_band=0)
    assert np.allclose(np.std(np.asarray(obs.flux), axis=0), [0.5, np.sqrt(2.0)], rtol=0.01)
    assert np.allclose(np.asarray(obs.radius), 0.35)

    def mean_sq(sky):
        o = pop.observe(flux[:1000], hlr[:1000], jax.random.key(8), noise._replace(sky_noise=sky), detection_band=0)
        return jnp.mean(o.flux**2)

    s0 = noise.sky_noise
    grad = np.asarray(jax.grad(mean_sq)(s0))
    fd = np.array([(mean_sq(s0.at[i].add(1e-6)) - mean_sq(s0.at[i].add(-1e-6))) / 2e-6 for i in range(2)])
    assert np.allclose(grad, fd, rtol=1e-5)


def test_extended_aperture_flux_fraction():
    noise = pop.NoiseModel(
        sky_noise=jnp.zeros(1) + 1e-12, aperture=jnp.ones(1), poisson_scale=jnp.zeros(1), depth_scatter=jnp.zeros(1),
        psf_hlr=jnp.array(0.3), psf_scatter=jnp.array(0.0), radius_scale=jnp.array(1.0), radius_noise=jnp.array(0.0),
    )
    hlr = jnp.array([0.0, 1.1774, 100.0])
    obs = pop.observe(jnp.ones((3, 1)), hlr, jax.random.key(9), noise, detection_band=0)
    assert np.allclose(np.asarray(obs.flux[:, 0]), [1.0, 2.0 / 3.0, 0.5], atol=1e-4)


def test_spectroscopic_selection_limits_and_gradient():
    sel = pop.SpectroscopicSelection(
        mag_limit=jnp.array([20.0]), colour_weight=jnp.zeros((1, 2)), colour_threshold=jnp.array([-10.0]),
        logit_rate=jnp.array([10.0]), z_max=jnp.array(1.5), softness=jnp.array(0.05), z_softness=jnp.array(0.05),
    )
    mag = jnp.array([[19.0, 19.0, 19.0], [21.0, 21.0, 21.0], [19.0, 19.0, 19.0]])
    z = jnp.array([0.5, 0.5, 2.0])
    p = np.asarray(pop.spectroscopic_selection(mag, z, sel, programme_bands=(1,)))
    assert p[0] > 0.99 and p[1] < 0.01 and p[2] < 0.01

    def f(limit):
        return jnp.sum(pop.spectroscopic_selection(mag + 0.98, z, sel._replace(mag_limit=limit), programme_bands=(1,)))

    g = float(jax.grad(f)(sel.mag_limit)[0])
    fd = float((f(sel.mag_limit + 1e-6) - f(sel.mag_limit - 1e-6))[()] / 2e-6)
    assert np.isclose(g, fd, rtol=1e-5)


def test_truth_catalog_roundtrip(tmp_path, tables, params):
    p = pop.sample_population(params, tables, 0.01, jax.random.key(10), mag_limit=22.0, band="cfht_megacam-r")
    n = len(p.z)
    cat = pop.truth_catalog(p, np.zeros(n), np.zeros(n), bands=("u", "g", "r", "i", "z", "B"))
    assert cat.metadata.spin2 is Spin2Convention.IAU
    cat.write_parquet(tmp_path / "t.parquet")
    back = TruthCatalog.read_parquet(tmp_path / "t.parquet")
    assert len(back) == n
    assert back.metadata.spin2 is Spin2Convention.IAU
    assert np.allclose(back["flux_r"], p.flux[:, 2].astype(np.float32))

    cat_hp = pop.truth_catalog(p, np.zeros(n), np.zeros(n), bands=("u", "g", "r", "i", "z", "B"), spin2="HEALPix")
    assert cat_hp.metadata.spin2 is Spin2Convention.HEALPIX
    with pytest.raises(ValueError, match="spin2"):
        pop.truth_catalog(p, np.zeros(n), np.zeros(n), bands=("u", "g", "r", "i", "z", "B"), spin2="iau")


def test_sersic_morphology():
    from narcissus.contracts.truth import Spin2Convention

    r_maj = np.array([0.5, 0.8, 0.4, -99.0, 0.6, 0.5])
    q = np.array([0.64, 0.25, 1.0, 0.5, 0.01, 0.5])
    n_ser = np.array([1.0, 4.0, 2.0, 1.0, 1.5, 9.5])
    pa_deg = np.array([0.0, 45.0, 30.0, 0.0, 0.0, 10.0])
    r_flux = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    r_kron = np.array([12.0, 20.0, 16.0, 10.0, 10.0, 10.0])

    # General converter has no arbitrary survey bounds: only negative r_maj fails
    m_gen = pop.sersic_morphology(r_maj, q, n_ser, pa_deg=pa_deg)
    assert np.array_equal(m_gen.valid, np.array([True, True, True, False, True, True]))
    assert np.isclose(m_gen.hlr[0], 0.5 * 0.8)
    assert np.isclose(m_gen.hlr[1], 0.8 * 0.5)
    assert np.isclose(m_gen.e_abs[0], 0.36 / 1.64)
    assert np.isclose(m_gen.e_abs[1], 0.75 / 1.25)
    assert np.isclose(m_gen.e_abs[2], 0.0)
    # ccw_from_x IAU: pa=0 -> (+|e|, 0); pa=45 deg -> (0, +|e|)
    assert np.isclose(m_gen.e1[0], m_gen.e_abs[0]) and np.isclose(m_gen.e2[0], 0.0, atol=1e-15)
    assert np.isclose(m_gen.e1[1], 0.0, atol=1e-15) and np.isclose(m_gen.e2[1], m_gen.e_abs[1])
    # Sersic index is preserved unclipped
    assert np.isclose(m_gen.sersic_n[5], 9.5)
    assert m_gen.hlr_flux is None and m_gen.concentration is None

    # HEALPix spin-2 flips e2 relative to IAU; raw string "IAU" matches Spin2Convention.IAU.
    m_iau_str = pop.sersic_morphology(r_maj, q, n_ser, pa_deg=pa_deg, spin2="IAU")
    assert np.allclose(m_iau_str.e2[m_iau_str.valid], m_gen.e2[m_gen.valid])
    m_hp = pop.sersic_morphology(r_maj, q, n_ser, pa_deg=pa_deg, spin2=Spin2Convention.HEALPIX)
    assert np.allclose(m_hp.e1[m_hp.valid], m_gen.e1[m_gen.valid])
    assert np.allclose(m_hp.e2[m_hp.valid], -m_gen.e2[m_gen.valid])
    with pytest.raises(ValueError, match="spin2"):
        pop.sersic_morphology(r_maj, q, n_ser, pa_deg=pa_deg, spin2="iau")

    # east_of_north in IAU (West, North): PA=0 (North-South) -> e1=-|e|, PA=45 (NE-SW) -> e2=-|e|
    m_eon = pop.sersic_morphology(r_maj, q, n_ser, pa_deg=pa_deg, pa_convention="east_of_north")
    assert np.isclose(m_eon.e1[0], -m_eon.e_abs[0]) and np.isclose(m_eon.e2[0], 0.0, atol=1e-15)
    assert np.isclose(m_eon.e1[1], 0.0, atol=1e-15) and np.isclose(m_eon.e2[1], -m_eon.e_abs[1])

    # pixel_scale is required when flux_radius_pix is given to the general converter
    with pytest.raises(ValueError, match="pixel_scale"):
        pop.sersic_morphology(r_maj, q, n_ser, flux_radius_pix=r_flux)

    # Bounds, aperture radius and concentration
    m_cut = pop.sersic_morphology(
        r_maj, q, n_ser, flux_radius_pix=r_flux, kron_radius_pix=r_kron, pixel_scale=0.1, q_min=0.05,
        sersic_range=(0.3, 8.0),
    )
    assert np.array_equal(m_cut.valid, np.array([True, True, True, False, False, False]))
    assert np.isclose(m_cut.hlr_flux[0], 0.4)
    assert np.isclose(m_cut.concentration[0], 3.0)
    assert np.isnan(m_cut.hlr[3]) and np.isnan(m_cut.sersic_n[5])



def test_custom_galaxy_templates():
    lib = pop._library()
    shipped = lib["galaxy_wavelength"], lib["galaxy_templates"]
    bands = ("cfht_megacam-u", "cfht_megacam-r")
    default = pop.sed_tables(bands, z_max=3.0, dz=0.05)
    same = pop.sed_tables(bands, z_max=3.0, dz=0.05, galaxy_templates=shipped)
    assert np.array_equal(default.galaxy, same.galaxy)

    results = Path(__file__).parents[1] / "validation" / "results"
    t = np.load(results / "population_uv_templates.npz")
    tables = pop.sed_tables(bands, z_max=3.0, dz=0.05, galaxy_templates=(t["wavelength"], t["f_lambda"]))
    assert tables.galaxy.shape == (6, 60, 2)
    unchanged = np.array([0, 2, 3, 4])
    assert np.allclose(tables.galaxy[unchanged], default.galaxy[unchanged], rtol=1e-3)

    refit = json.loads((results / "population_uv_refit.json").read_text())
    params = pop.default_params()._replace(galaxies=pop.GalaxyParams(**{k: jnp.asarray(v) for k, v in refit.items()}))
    drawn = pop.sample_population(params, tables, 0.02, jax.random.key(0), mag_limit=23.0, band="cfht_megacam-r")
    assert drawn.z.size > 0 and np.all(np.isfinite(drawn.flux))


def test_red_refit_uses_mixes_of_the_ultraviolet_corrected_spectra():
    results = Path(__file__).parents[1] / "validation" / "results"
    six = np.load(results / "population_uv_templates.npz")
    t = np.load(results / "population_red_templates.npz")
    assert np.array_equal(t["f_lambda"][:6], six["f_lambda"])

    refit = json.loads((results / "population_red_refit.json").read_text())
    galaxies = pop.GalaxyParams(**{k: jnp.asarray(v) for k, v in refit.items()})
    assert galaxies.sed_logits.shape == (2, 9, 11)
    band = "cfht_megacam-r"
    tables = pop.sed_tables((band,), z_max=3.0, dz=0.05, galaxy_templates=(t["wavelength"], t["f_lambda"]))
    params = pop.default_params()._replace(galaxies=galaxies)
    drawn = pop.sample_population(params, tables, 0.02, jax.random.key(0), mag_limit=23.0, band=band)
    assert drawn.z.size > 0 and np.all(np.isfinite(drawn.flux))


def test_deep_count_refit_has_the_density_of_the_deep_fields():
    results = Path(__file__).parents[1] / "validation" / "results"
    t = np.load(results / "population_red_templates.npz")
    refit = json.loads((results / "population_red_refit_deep_counts.json").read_text())
    galaxies = pop.GalaxyParams(**{k: jnp.asarray(v) for k, v in refit.items()})
    band, area = "hsc2017-r", 0.04
    tables = pop.sed_tables((band,), z_max=6.0, dz=0.02, galaxy_templates=(t["wavelength"], t["f_lambda"]))
    params = pop.default_params()._replace(galaxies=galaxies)
    drawn = pop.sample_population(params, tables, area, jax.random.key(3), mag_limit=24.5, band=band)
    bright = np.asarray(drawn.flux)[:, 0] > 10 ** (0.4 * (22.5 - 24.5))
    density = np.sum(bright & (np.asarray(drawn.object_type) == 0)) / (area * 3600)
    assert 21.0 < density < 25.0  # 21.9 to 24.3 in COSMOS, DEEP2-3, ELAIS-N1 and XMM-LSS
    r = 22.5 - 2.5 * np.log10(np.asarray(drawn.flux)[:, 0])
    for lo, hi, median, small in ((22.0, 23.0, 0.424, 0.158), (23.5, 24.0, 0.300, 0.351), (24.0, 24.5, 0.249, 0.474)):
        hlr = np.asarray(drawn.hlr)[(np.asarray(drawn.object_type) == 0) & (r > lo) & (r < hi)]
        assert abs(np.median(hlr) / median - 1) < 0.12  # Euclid DR1 in COSMOS: median radius, and share below 0.24 arcsec
        assert abs(np.mean(hlr < 0.24) - small) < 0.06
