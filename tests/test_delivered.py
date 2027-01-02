from astropy.io import fits
import numpy as np

from narcissus.images.delivered import (
    BRIGHTER_FATTER_SLOPE,
    CEILING,
    COSMIC_RAY_DEAD_TIME,
    COSMIC_RAY_REF_EXPTIME,
    MEGACAM_UNTRIMMED_SHAPE,
    SKY_SLOPE_MEDIAN,
    apply_serial_cti,
    as_delivered,
    brighter_fatter_dt,
    cosmic_rays,
    pad_megacam_untrimmed,
    paired_sky_noise,
    satellite_trails,
    sky_gradient,
    sky_level,
    SLOW_SKY,
    sky_photon_noise,
    slow_sky,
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
    # Legacy library without `rms` ignores `rms` and scales linearly without dead time.
    np.testing.assert_array_equal(out, cosmic_rays(library, np.random.default_rng(2), (1000, 2048), rms=15.0))
    np.testing.assert_array_equal(out, cosmic_rays(library, np.random.default_rng(2), (1000, 2048), rms=30.0))
    scaled = cosmic_rays(library, np.random.default_rng(2), (1000, 2048), scale=0.5)
    assert abs(scaled.sum() / 50 / (4000 * 1.75) - 1) < 0.03


def test_long_tracks_cross_the_edges_and_keep_their_charge():
    # Tracks of 200 pixels along x: as many per pixel at the edges of the chip as in its middle.
    library = {
        "light": np.ones(200, np.float32),
        "core": np.ones(200, bool),
        "shape": np.array([[1, 200]]),
        "size_all": np.array([200]),
        "n_per_ccd": np.array([20000]),
        "good": np.array([1000 * 2048]),
        "rms": 15.0,
    }
    out = cosmic_rays(library, np.random.default_rng(3), (1000, 2048), rms=15.0)
    columns = out.sum(0) / (20000 * 200 / 2048)
    for edge in (columns[:100], columns[-100:]):
        assert abs(edge.mean() - 1) < 0.05
    # The same rays on a chip with twice the library's noise: half as many sigma, the same charge.
    noisy = cosmic_rays(library, np.random.default_rng(3), (1000, 2048), rms=30.0)
    np.testing.assert_allclose(30.0 * noisy, 15.0 * out)


def test_physical_cosmic_rays_dead_time_and_edge_clipping():
    # Dead-time scaling: counts follow (t + COSMIC_RAY_DEAD_TIME) / (COSMIC_RAY_REF_EXPTIME + COSMIC_RAY_DEAD_TIME).
    point_lib = {
        "light": np.array([10.0], np.float32),
        "core": np.array([True]),
        "shape": np.array([[1, 1]]),
        "size_all": np.array([1]),
        "n_per_ccd": np.array([10000]),
        "good": np.array([1000 * 1000]),
        "rms": 15.0,
    }
    ref = cosmic_rays(point_lib, np.random.default_rng(4), (1000, 1000), scale=1.0, rms=15.0)
    for exptime in (0.0, 100.0, 300.0):
        scale = exptime / COSMIC_RAY_REF_EXPTIME
        got = cosmic_rays(point_lib, np.random.default_rng(4), (1000, 1000), scale=scale, rms=15.0)
        expected_ratio = (exptime + COSMIC_RAY_DEAD_TIME) / (COSMIC_RAY_REF_EXPTIME + COSMIC_RAY_DEAD_TIME)
        assert abs(got.sum() / ref.sum() - expected_ratio) < 0.02

    # Tall tracks (>50 px) cross top/bottom edges uniformly and clip cleanly on chips smaller than the track.
    tall_lib = {
        "light": np.ones(160, np.float32),
        "core": np.ones(160, bool),
        "shape": np.array([[160, 1]]),
        "size_all": np.array([160]),
        "n_per_ccd": np.array([16000]),
        "good": np.array([1000 * 1000]),
        "rms": 15.0,
    }
    tall = cosmic_rays(tall_lib, np.random.default_rng(5), (1000, 1000), rms=15.0)
    rows = tall.sum(1) / (16000 * 160 / 1000)
    for edge in (rows[:100], rows[-100:]):
        assert abs(edge.mean() - 1) < 0.05
    tiny = cosmic_rays(tall_lib, np.random.default_rng(6), (40, 40), rms=15.0)
    assert tiny.shape == (40, 40) and tiny.dtype == np.float32 and tiny.sum() > 0


def test_brighter_fatter_dt_is_flux_linear_and_vanishes_faint():
    mags = np.array([18.0, 20.0, 22.0, 26.0])
    dt = brighter_fatter_dt(mags, BRIGHTER_FATTER_SLOPE)
    assert np.all(dt > 0)
    assert np.isclose(dt[0] / dt[1], 10.0 ** 0.8, rtol=1e-12)
    assert dt[3] < 1e-5
    # Derivative wrt x_bf equals BRIGHTER_FATTER_SLOPE
    bf_norm = 0.4 * np.log(10.0)
    x_bf = (1.0 - 10.0 ** (-0.4 * (mags[:3] - 20.0))) / bf_norm
    np.testing.assert_allclose(np.diff(dt[:3]) / np.diff(x_bf), BRIGHTER_FATTER_SLOPE, rtol=1e-12)


def test_sky_gradient_has_zero_mean_and_matches_prescribed_or_random_slope():
    grad = sky_gradient(500.0, np.random.default_rng(1), shape=(200, 100), slope=(0.06, -0.04))
    assert abs(float(grad.mean())) < 1e-4
    np.testing.assert_allclose(float(grad[0, -1] - grad[0, 0]), 500.0 * 0.06, rtol=1e-5)
    np.testing.assert_allclose(float(grad[-1, 0] - grad[0, 0]), -500.0 * 0.04, rtol=1e-5)
    rng = np.random.default_rng(42)
    amps = [float(np.hypot(g[0, -1] - g[0, 0], g[-1, 0] - g[0, 0]) / 500.0) for g in (sky_gradient(500.0, rng, (20, 20)) for _ in range(400))]
    assert abs(np.median(amps) - SKY_SLOPE_MEDIAN) < 0.006


def test_satellite_trails_rate_and_profile():
    assert satellite_trails(13.0, np.random.default_rng(0), (200, 200), rate=0.0) == 0.0
    hits = [satellite_trails(13.0, np.random.default_rng(s), (200, 200), rate=1.0) for s in range(30)]
    nonempty = [h for h in hits if isinstance(h, np.ndarray) and h.max() > 0]
    assert len(nonempty) >= 12
    assert all(h.dtype == np.float32 and h.min() >= 0.0 for h in nonempty)


def test_apply_serial_cti_trails_away_from_amplifier_and_preserves_flags():
    img = np.full((4612, 2048), 400.0, dtype=np.float32)
    img[100, 500] = 5000.0  # left half: trails to higher x (501, 502)
    img[100, 1500] = 5000.0  # right half: trails to lower x (1499, 1498)
    img[200, 100] = 0.0  # dead pixel
    img[200, 200] = CEILING  # saturated pixel
    out = apply_serial_cti(img, ccd=0, sky=400.0, rms=12.0, rhos=(0.15, 0.15))
    assert out[100, 500] < 5000.0 and out[100, 501] > 400.0 and out[100, 499] == 400.0
    assert out[100, 1500] < 5000.0 and out[100, 1499] > 400.0 and out[100, 1501] == 400.0
    assert out[200, 100] == 0.0 and out[200, 200] == CEILING
    # Zero trap density is a no-op
    noop = apply_serial_cti(img, ccd=0, sky=400.0, rms=12.0, rhos=(0.0, 0.0))
    np.testing.assert_array_equal(noop, img)


def test_pad_megacam_untrimmed_geometry_and_header():
    sci = np.full((4612, 2048), 350, dtype=np.int16)
    sci[10, 20] = 1234
    hdr = fits.Header({"NAXIS": 2, "NAXIS1": 2048, "NAXIS2": 4612, "CRPIX1": 1000.0, "CRPIX2": 2000.0})
    full, h_out = pad_megacam_untrimmed(sci, hdr, rng=np.random.default_rng(3))
    assert full.shape == MEGACAM_UNTRIMMED_SHAPE
    assert full[10, 20 + 32] == 1234
    assert h_out["NAXIS1"] == 2112 and h_out["NAXIS2"] == 4644
    assert np.isclose(h_out["CRPIX1"], 1032.0)
    assert h_out["DATASEC"] == "[33:2080,1:4612]"


def test_slow_sky_has_its_correlations_and_scales_with_the_noise():
    fields = [slow_sky(20.0, np.random.default_rng(k), (1000, 900)) for k in range(12)]
    for lag in (0, 2, 5, 10, 20, 30):
        want = 400 * sum(a * np.exp(-0.5 * (lag / s) ** 2) for s, a in SLOW_SKY)
        got = np.mean([np.mean(f[lag:] * f[: len(f) - lag]) for f in fields])
        assert abs(got / want - 1) < 0.12, lag
    assert np.allclose(slow_sky(40.0, np.random.default_rng(0), (1000, 900)), 2 * fields[0], rtol=1e-4)
