"""What a simulated coadd takes from its donor: noise, zero point, and the years its stars moved."""

from __future__ import annotations

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter

from narcissus.images.five_band import draw_coadd


def _block5_ratio(img: np.ndarray) -> float:
    n = (img.shape[0] // 5) * 5
    sub = img[:n, :n]
    sig1 = 1.4826 * np.median(np.abs(sub - np.median(sub)))
    blk = sub.reshape(n // 5, 5, n // 5, 5).sum(axis=(1, 3))
    sig5 = 1.4826 * np.median(np.abs(blk - np.median(blk)))
    return float(sig5 / (5.0 * sig1))


def test_coadd_noise_covariance_recovers_2d_and_5x5_without_double_counting_galaxies(monkeypatch):
    n = 1000
    monkeypatch.setattr(draw_coadd, "N", n)
    rng = np.random.default_rng(11)
    # Real-like noise: negative on-axis Lanczos ringing + positive 2D smooth sky ripple
    along = {1: -0.05, 2: 0.04, 3: -0.02}
    true_1d = {(0, 0): 1.0} | {q: v for k, v in along.items() for q in ((k, 0), (-k, 0), (0, k), (0, -k))}
    ring_noise = draw_coadd.correlated_noise(rng, true_1d)
    ripple = gaussian_filter(rng.standard_normal((n, n), dtype=np.float32), 2.5)
    ripple = ripple / ripple.std() * np.float32(0.20)
    real_noise = ring_noise + ripple
    galaxies = (20.0 * gaussian_filter(rng.poisson(0.003, (n, n)) - 0.003, 2.0)).astype(np.float32)
    donor = (real_noise + galaxies).astype(np.float32)
    sky = rng.random((n, n)) > 0.15

    real = draw_coadd.sky_covariance(donor, sky)
    unseen = draw_coadd.sky_covariance(galaxies, sky)
    var_n, corr_n = draw_coadd.noise_correlation(real - unseen)

    sim_noise = draw_coadd.correlated_noise(np.random.default_rng(22), corr_n) * np.float32(np.sqrt(var_n))
    sim = (sim_noise + galaxies).astype(np.float32)

    mad_real = 1.4826 * np.median(np.abs(donor - np.median(donor)))
    mad_sim = 1.4826 * np.median(np.abs(sim - np.median(sim)))
    assert abs(mad_sim / mad_real - 1.0) < 0.02
    assert abs(_block5_ratio(sim) / _block5_ratio(donor) - 1.0) < 0.025
    mf_real = np.std(gaussian_filter(donor, 2.5))
    mf_sim = np.std(gaussian_filter(sim, 2.5))
    assert abs(mf_sim / mf_real - 1.0) < 0.035


def test_blank_sky_keeps_clear_of_sources():
    rng = np.random.default_rng(1)
    image = rng.standard_normal((400, 400), dtype="f4")
    image[200, 200] += 1000
    sky = draw_coadd.blank_sky(image)
    assert not sky[193:208, 193:208].any()
    assert sky.mean() > 0.3


def test_donor_zero_point_recovers_a_known_offset_under_dust():
    yy, xx = np.mgrid[-12:13, -12:13]
    gauss = lambda dx, dy: np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / 2.2**2) / (2 * np.pi * 2.2**2)

    class Psf:
        def evaluate(self, x, y):
            return gauss(0, 0)

    offset, dust, zp = 0.112, 0.14, 30.0
    x, y = np.linspace(40, 260, 12) + 0.23, np.linspace(45, 255, 12) - 0.17
    mag = np.linspace(18.5, 20.0, 12)
    image = np.zeros((300, 300))
    for a, b, m in zip(x, y, mag):
        i, j = round(a), round(b)
        image[j - 12 : j + 13, i - 12 : i + 13] += 10 ** (-0.4 * (m + offset - zp)) * gauss(a - i, b - j)
    cat = {"STAR_FLAG": np.ones(12), "FLAGS": np.zeros(12), "MAG_AUTO": mag, "OK_u": np.ones(12),
           "EXTINCTION_u": np.full(12, dust), "FLUX_u": 10 ** (-0.4 * (mag - dust - 23.9))}
    got = draw_coadd.donor_zero_point(image, np.zeros(image.shape, bool), Psf(), None, {"x": x, "y": y, "cat": cat}, "u", zp)
    assert abs(got - offset) < 1e-3


def test_epochs_weight_visits_and_read_exposure_headers(tmp_path):
    ns = 1e9 * 86400 * 365.25
    chips = fits.BinTableHDU.from_columns([
        fits.Column("id", "K", array=[201, 202, 401]), fits.Column("visit", "J", array=[1, 1, 2]), fits.Column("ccd", "J", array=[1, 2, 1]),
        fits.Column("goodpix", "J", array=[100, 100, 100]), fits.Column("weight", "D", array=[1.0, 1.0, 2.0]),
    ])
    visits = fits.BinTableHDU.from_columns([
        fits.Column("exposureid", "K", array=[401, 202, 201]), fits.Column("tai", "K", array=np.array([54.0, 50.0, 50.0]) * ns),
    ])
    fits.HDUList([fits.PrimaryHDU(), chips, visits]).writeto(tmp_path / "coadd.fits")
    assert abs(draw_coadd.subaru_epoch(tmp_path / "coadd.fits") - 2022.0) < 1e-6

    (tmp_path / "kit/exp").mkdir(parents=True)
    for exp, mjd in (("1", 58849.0), ("2", 59580.0)):  # 1 January 2020 and 2022
        heads = [fits.Header().tostring(), fits.Header([("MJD-OBS", mjd)]).tostring()]
        np.savez(tmp_path / f"kit/exp/{exp}.npz", heads=np.array(heads))
    assert abs(draw_coadd.megacam_epoch(["1", "2"], tmp_path) - 2021.0) < 0.01


def test_red_stars_move_faster_and_no_star_moves_in_a_preferred_direction():
    blue, red = (draw_coadd.star_proper_motion(np.full(20000, gr), [42, 8]) for gr in (0.4, 1.6))
    assert np.median(np.hypot(*red)) > 1.8 * np.median(np.hypot(*blue))
    assert np.all(np.abs(red.mean(1)) < 4 * red.std(1) / np.sqrt(red.shape[1]))
