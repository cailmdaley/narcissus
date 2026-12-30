import numpy as np

from narcissus.images.delivered import (
    CEILING,
    as_delivered,
    cosmic_rays,
    paired_sky_noise,
    sky_level,
    sky_photon_noise,
)
from narcissus.survey.surveys.unions_conditions import GAIN, READ_NOISE


def chip(light=0.0, rays=0.0, rms=13.0, shape=(1000, 2048)):
    normal = np.random.default_rng(1).standard_normal(shape)
    return as_delivered(np.full(shape, light), rms, sky_level(rms), normal, rays)


def test_noise_has_the_asked_rms_and_grows_with_light():
    blank = chip()
    assert blank.dtype == np.int16
    assert abs(blank.std() / 13 - 1) < 3e-3
    np.testing.assert_allclose(blank.mean() / GAIN + (READ_NOISE / GAIN) ** 2, 13**2, rtol=1e-3)
    assert abs(chip(light=1000.0).var() - blank.var() - 1000 / GAIN) < 8


def test_sky_photon_noise_has_physical_rms_skewness_and_source_variance():
    rms = 13.0
    shape = (1000, 2048)
    rng = np.random.default_rng(7)
    sn = sky_photon_noise(rms, rng, shape)
    assert sn.dtype == np.float32
    assert abs(sn.mean()) < 0.05
    assert abs(sn.std() / rms - 1.0) < 3e-3
    lam = GAIN * sky_level(rms)
    expected_skew = lam / (lam + READ_NOISE**2) ** 1.5
    measured_skew = float(((sn.astype(float) - sn.mean()) ** 3).mean() / sn.std() ** 3)
    assert abs(measured_skew - expected_skew) < 4e-3
    # 2.5 median - 1.5 mean sees the Poisson skewness offset (~ -0.4 to -0.5 e-)
    est_e = GAIN * (2.5 * float(np.median(sn)) - 1.5 * float(sn.mean()))
    assert -0.7 < est_e < -0.2
    # Delivered chip reusing sky_noise + normal preserves blank rms, source variance, and ray diff
    normal = rng.standard_normal(shape, dtype=np.float32)
    blank = as_delivered(np.zeros(shape, np.float32), rms, sky_level(rms), normal, sky_noise=sn)
    lit = as_delivered(np.full(shape, 1000.0, np.float32), rms, sky_level(rms), normal, sky_noise=sn)
    assert abs(blank.std() / rms - 1.0) < 3e-3
    assert abs(lit.var() - blank.var() - 1000.0 / GAIN) < 10.0
    # Anti-correlated partner preserves positive skewness and cancels linear noise in the pair
    partner = paired_sky_noise(sn, rms)
    assert abs(partner.mean()) < 0.05
    assert abs(partner.std() / rms - 1.0) < 4e-3
    partner_skew = float(((partner.astype(float) - partner.mean()) ** 3).mean() / partner.std() ** 3)
    assert abs(partner_skew - expected_skew) < 5e-3
    assert np.std(0.5 * (sn + partner)) < 0.05 * rms
    # Low-rms fallback when sky_level(rms) <= 0
    low = sky_photon_noise(2.0, np.random.default_rng(3), (500, 500))
    assert abs(low.std() / 2.0 - 1.0) < 0.02


def test_ceiling():
    assert (chip(light=1e5) == CEILING).all()


def test_same_noise_under_another_image():
    # A ray adds its own light and leaves the noise.
    rays = np.zeros((1000, 2048))
    rays[10, 20] = 500
    difference = chip(rays=rays).astype(int) - chip()
    assert difference[10, 20] == 500
    assert np.count_nonzero(difference) == 1


def test_cosmic_rays_follow_the_real_counts_and_sizes():
    shape = np.array([[3, 3], [3, 4]])
    core = np.zeros(21, bool)
    core[4] = core[14:16] = True  # one pixel in the first patch, two in the second
    library = {
        "light": np.where(core, 50.0, 0.0),
        "core": core,
        "shape": shape,
        "size_all": np.array([1, 2, 2, 2]),
        "n_per_ccd": np.array([4000]),
        "good": np.array([1000 * 2048 // 2]),
    }
    out = cosmic_rays(library, np.random.default_rng(2), (1000, 2048))
    assert abs(out.sum() / 50 / (8000 * 1.75) - 1) < 0.02
    scaled = cosmic_rays(library, np.random.default_rng(2), (1000, 2048), scale=0.5)
    assert abs(scaled.sum() / 50 / (4000 * 1.75) - 1) < 0.03
