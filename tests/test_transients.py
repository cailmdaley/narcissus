"""Transients against GalSim, sncosmo, and closed forms."""

import os
from dataclasses import replace

import numpy as np
import pytest

galsim = pytest.importorskip("galsim")

from narcissus.images import transients as tr
from narcissus.images.psf.chromatic import sed_photon_weights, sed_weighted_psf

WAVE = np.linspace(300.0, 1100.0, 801)
BAND = (np.linspace(400.0, 550.0, 151), np.ones(151))
SCALE = 0.263
VISIT = tr.Visit(shape=(301, 301), jacobian=np.array([[-SCALE, 0.0], [0.0, SCALE]]), fwhm=1.0, zero_point=25.0, noise=1.0, gain=4.0,
                 lam_ref_nm=480.0, zenith_deg=45.0, parallactic_deg=30.0, g1=0.03, g2=-0.02)
NODES = sed_photon_weights(WAVE, tr.blackbody(WAVE, 6000.0), BAND, n_lam=5)


def test_point_source_keeps_its_flux():
    half = 150
    _, _, light = tr.point_source(replace(VISIT, beta=4.5, g1=0.0, g2=0.0), 150.0, 150.0, *NODES, half)
    alpha = 1.0 / (2 * np.sqrt(2 ** (1 / 4.5) - 1))
    outside = (1 + ((half + 0.5) * SCALE / alpha) ** 2) ** -3.5
    assert abs(light.sum() - 1) < 1e-4 + outside


def test_point_source_matches_galsim():
    """East is minus x here, while sed_weighted_psf uses west, so its first axis is +x."""
    x, y = 150.3, 149.8
    _, _, light = tr.point_source(replace(VISIT, g1=0.0, g2=0.0), x, y, *NODES, 40)
    psf = sed_weighted_psf(*NODES, fwhm_ref_arcsec=1.0, lam_ref_nm=480.0, psf_beta=3.0, zenith_deg=45.0,
                           parallactic_angles_rad=np.radians(30.0), pressure_kpa=VISIT.pressure_kpa,
                           temp_k=VISIT.temp_k, h2o_pressure_kpa=VISIT.h2o_pressure_kpa)
    psf = psf.withGSParams(folding_threshold=1e-4, maxk_threshold=1e-5, maximum_fft_size=16384)
    ref = psf.drawImage(nx=81, ny=81, scale=SCALE, offset=(x - 150, y - 150)).array
    assert np.abs(light - ref).max() < 5e-4 * ref.max()


def test_shear_matches_galsim():
    lam, v = np.array([480.0]), replace(VISIT, zenith_deg=0.0)
    _, _, light = tr.point_source(v, 150.0, 150.0, lam, np.ones(1), 40)
    params = galsim.GSParams(folding_threshold=1e-4, maxk_threshold=1e-5, maximum_fft_size=16384)
    # A shear along (east, north) has the opposite g2 along (west, north).
    ref = galsim.Moffat(beta=3.0, fwhm=1.0, gsparams=params).shear(g1=0.03, g2=0.02).drawImage(nx=81, ny=81, scale=SCALE).array
    assert np.abs(light - ref).max() < 5e-4 * ref.max()


def test_refraction_moves_blue_light_toward_the_zenith():
    v = replace(VISIT, parallactic_deg=0.0, g1=0.0, g2=0.0)
    lam = np.array([420.0])
    shift = tr.refraction_arcsec(lam, v)[0]
    air = dict(pressure=v.pressure_kpa, temperature=v.temp_k, H2O_pressure=v.h2o_pressure_kpa)
    z = 45 * galsim.degrees
    expect = (galsim.dcr.get_refraction(420.0, z, **air) - galsim.dcr.get_refraction(480.0, z, **air)) * (galsim.radians / galsim.arcsec)
    assert shift > 0 and abs(shift - expect) < 1e-6
    _, _, light = tr.point_source(replace(v, beta=6.0), 150.0, 150.0, lam, np.ones(1), 100)
    grid = np.arange(201) - 100
    assert abs((light.sum(1) @ grid) / light.sum() * SCALE - shift) < 1e-3
    assert abs((light.sum(0) @ grid) / light.sum() * SCALE) < 1e-3


def test_width_follows_wavelength():
    v = replace(VISIT, zenith_deg=0.0, g1=0.0, g2=0.0, beta=6.0, jacobian=np.diag([-0.05, 0.05]))
    peak = [tr.point_source(v, 150.0, 150.0, np.array([lam]), np.ones(1), 3)[2][3, 3] for lam in (400.0, 550.0)]
    assert abs((peak[1] / peak[0]) ** 0.5 / (550 / 400) ** 0.2 - 1) < 1e-3


def test_galaxy_flux_and_place():
    g = {k: np.array([v]) for k, v in dict(x=150.0, y=150.0, mag=20.0, sed=0, hlr=0.8, n=1.0, g1=0.0, g2=0.0).items()}
    v = replace(VISIT, beta=4.5, g1=0.0, g2=0.0, zenith_deg=0.0)
    image = tr.draw_visit(v, BAND, [(WAVE, tr.blackbody(WAVE, 6000.0))], galaxies=g, limit=1e-6)
    assert abs(image.sum() / 100.0 - 1) < 2e-3
    assert np.unravel_index(image.argmax(), image.shape) == (150, 150)


def test_tiny_galaxy_is_a_point_source():
    one = dict(x=np.array([150.2]), y=np.array([149.6]), mag=np.array([18.0]), sed=np.array([0]))
    g = one | dict(hlr=np.array([1e-3]), n=np.array([1.0]), g1=np.zeros(1), g2=np.zeros(1))
    sed = [(WAVE, tr.blackbody(WAVE, 6000.0))]
    a, b = tr.draw_visit(VISIT, BAND, sed, points=one), tr.draw_visit(VISIT, BAND, sed, galaxies=g)
    box = np.s_[130:171, 130:171]
    assert np.abs(a - b)[box].max() < 2e-3 * a.max()


def test_half_the_places_are_inside_the_half_light_radius():
    e, n = tr.place_in_host(np.random.default_rng(1).random((40000, 2)), hlr=1.5, sersic_n=2.5)
    assert abs((np.hypot(e, n) < 1.5).mean() - 0.5) < 0.01


def test_sensor_conserves_charge_and_widens_bright_stars():
    _, _, s = tr.point_source(VISIT, 150.0, 150.0, *NODES, 40)
    out = tr.brighter_fatter(1e5 * s, 1e-6)
    assert abs(out.sum() / (1e5 * s).sum() - 1) < 1e-12 and out.max() < 1e5 * s.max()
    assert tr.nonlinearity(np.array([100.0]), 0.01, 100.0)[0] == pytest.approx(101.0)


def test_shared_noise_cancels():
    normal = np.random.default_rng(2).standard_normal(VISIT.shape)
    zero = np.zeros(VISIT.shape)
    assert np.allclose(tr.record(zero, VISIT, normal, sky=5.0) - tr.record(zero, VISIT, normal), 5.0)


@pytest.mark.skipif("SNCOSMO_DATA_DIR" not in os.environ, reason="needs a local copy of SALT3")
def test_salt_magnitudes_match_sncosmo():
    sncosmo = pytest.importorskip("sncosmo")
    wave = np.linspace(300.0, 1000.0, 7001)
    lam = np.linspace(400.0, 550.0, 301)
    band = (lam, np.exp(-0.5 * ((lam - 475.0) / 30.0) ** 2))
    model = sncosmo.Model(source="salt3")
    model.set(z=0.05, t0=0.0, x0=1e-3, x1=0.5, c=0.05)
    for phase in (-5.0, 0.0, 20.0):
        ours = tr.band_magnitude(wave, tr.salt_spectrum(phase, wave, z=0.05, x0=1e-3, x1=0.5, c=0.05), band)
        assert abs(ours - model.bandmag(sncosmo.Bandpass(lam * 10, band[1]), "ab", phase)) < 5e-4
