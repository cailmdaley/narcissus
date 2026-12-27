"""The noise of a real Subaru coadd is read without the light of its faint galaxies."""
import numpy as np
from scipy.ndimage import gaussian_filter

from narcissus.images.five_band import draw_coadd


def test_subaru_correlation_ignores_faint_galaxies(monkeypatch):
    n = 1024
    monkeypatch.setattr(draw_coadd, "N", n)
    along = {1: -0.06, 2: 0.045, 3: -0.027, 4: 0.011}
    true = {(0, 0): 1.0} | {q: v for k, v in along.items() for q in ((k, 0), (-k, 0), (0, k), (0, -k))}
    rng = np.random.default_rng(0)
    noise = 2 * draw_coadd.correlated_noise(rng, true)
    galaxies = 30 * gaussian_filter(rng.poisson(0.004, (n, n)) - 0.004, 2.0)  # 0.13 of the noise's rms, as wide as the PSF
    sky = rng.random((n, n)) > 0.2
    variance, got = draw_coadd.subaru_correlation((noise + galaxies).astype("f4"), sky)
    assert abs(variance / 4 - 1) < 0.01
    for q, v in got.items():
        assert abs(v - true.get(q, 0.0)) < 0.006, q
