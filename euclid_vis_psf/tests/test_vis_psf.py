"""Run from the folder above: PYTHONPATH=.:../src pytest tests"""
from pathlib import Path
import sys

from astropy.wcs import WCS
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from archive import exposure, quadrant
from vis_psf import Camera, fit_strengths, on_pixels, projective, through


@pytest.fixture(scope="module")
def camera():
    return Camera()


def area(p, sigma=2.0):
    h = p.shape[-1] // 2
    y, x = np.mgrid[-h : h + 1, -h : h + 1]
    w = p * np.exp(-0.5 * (x**2 + y**2) / sigma**2)
    q = np.array([[(w * a * b).sum((1, 2)) for a in (x, y)] for b in (x, y)]).transpose(2, 0, 1) / w.sum((1, 2))[:, None, None]
    return np.trace(np.linalg.inv(np.linalg.inv(q) - np.eye(2) / sigma**2), axis1=1, axis2=2)


def one_quadrant(turn=0.0):
    """A mosaic header, and one exposure whose quadrant 80 covers its middle, turned by ``turn`` degrees."""
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cd = ["RA---TAN", "DEC--TAN"], [150.0, 70.0], [9600, 9600], np.diag([-1, 1]) / 36000
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = np.array([[-0.5, -0.5], [2047.5, -0.5], [2047.5, 2065.5], [-0.5, 2065.5]]).T - [[1023.5], [1032.5]]
    corners = np.column_stack(w.all_pix2world(9599 + c * x - s * y, 9599 + s * x + c * y, 0))[None]
    return w.to_header(), corners


def layers_of(camera, corners, n=1):
    names = [k for k in camera.planes if k.endswith("1")][:n]
    return dict(exposure=np.array(names), quadrant=np.full(n, 80), seconds=np.full(n, 560.0), corners=np.repeat(corners, n, 0))


def test_names():
    assert exposure("EUC_VIS_SWL-DET-004319-00-1-0000000__2025.fits") == "004319-00-1"
    assert [quadrant(k) for k in ("1-1.E.SCI", "1-5.H.SCI", "2-1.G.SCI", "4-3.F.SCI", "6-6.H.SCI")] == [0, 19, 26, 81, 143]


def test_projective_takes_corners_to_corners_and_the_middle_inside():
    to = np.array([[-0.5, -0.5], [2047.5, -0.5], [2047.5, 2065.5], [-0.5, 2065.5]])
    x, y = np.array([5000.0, 7040, 7030, 4990]), np.array([3000.0, 3020, 5090, 5070])
    H = projective(x, y, to)
    assert np.allclose(np.column_stack(through(H, x, y)), to, atol=1e-6)
    assert np.allclose(np.ravel(through(H, x[:1] / 2 + x[2:3] / 2, y[:1] / 2 + y[2:3] / 2)), [1023.5, 1032.5], atol=12)


def test_mosaic_counts_exposures_and_keeps_the_light(camera):
    header, corners = one_quadrant()
    im, n = camera.mosaic(layers_of(camera, corners, 3), header, [150.0, 151.0], [70.0, 70.0], [1.05, 1.05])
    assert n.tolist() == [3, 0]
    assert 0.9 < im[0].sum() < 1.01
    full = camera.with_wings(im[:1])
    r = np.hypot(*np.mgrid[-40:41, -40:41])
    assert full.sum() == pytest.approx(1)
    assert 0.02 < full[0, r > 10].sum() < 0.08  # beyond 1 arcsec


def test_red_light_makes_the_psf_larger(camera):
    header, corners = one_quadrant()
    im, _ = camera.mosaic(layers_of(camera, corners), header, [150.0] * 2, [70.0] * 2, [1.0, 1.1])
    assert 0.06 < np.log(np.divide(*area(im)[::-1])) < 0.10  # 0.8 per unit of wavelength / 700 nm


def test_a_turned_exposure_gives_a_turned_psf(camera):
    out = []
    for turn in (0, 90):
        header, corners = one_quadrant(turn)
        out.append(camera.mosaic(layers_of(camera, corners), header, [150.0], [70.0], [1.05])[0][0])
    assert np.abs(np.rot90(out[0], -1) - out[1]).max() < 3e-3 * out[0].max()
    assert np.abs(out[0] - out[1]).max() > 0.02 * out[0].max()


def test_an_exposure_nobody_measured_is_refused(camera):
    header, corners = one_quadrant()
    with pytest.raises(KeyError):
        camera.mosaic({**layers_of(camera, corners), "exposure": np.array(["999999-00-1"])}, header, [150.0], [70.0], [1.05])


def test_measure_returns_the_offset_put_in(camera):
    rng = np.random.default_rng(1)
    n, k = 60, len(camera.charge)
    put = np.zeros((3, k))
    known = np.array([p[0] for e, p in camera.planes.items() if e.endswith("1")])
    put[0] = known[np.argmax(((known - known.mean(0)) ** 2 / known.var(0)).sum(1))]  # the most unusual long exposure
    s = dict(star=np.arange(n), quadrant=rng.integers(0, 144, n), x=rng.uniform(30, 2010, n), y=rng.uniform(30, 2030, n), gain=np.full(n, 3.5), noise=np.full(n, 1.2), seconds=560.0)
    wavelength, magnitude = rng.uniform(1, 1.1, n), rng.uniform(18.8, 20, n)
    electrons = 10 ** (0.4 * (24.5 - magnitude)) * 560 * 3.48
    a = np.column_stack([np.ones(n), camera.strengths(s["quadrant"], s["x"], s["y"], wavelength, electrons, put)])
    dx, dy = (v - np.round(v) for v in (s["x"], s["y"]))
    light = np.einsum("nk,nkij->nij", a, on_pixels(camera.patterns, dx, dy, 20)) * (electrons / 3.48)[:, None, None]
    var = np.maximum(light + 40, 1) / 3.5 + 1.2**2
    s["sci"], s["bad"] = light + 40 + rng.normal(size=light.shape) * np.sqrt(var), np.zeros(light.shape, bool)
    found, used = camera.measure(s, wavelength, magnitude)
    _, error, left = fit_strengths(camera.patterns, s["sci"], s["bad"], s["gain"], s["noise"], dx, dy)
    assert used > 40 and np.median(left) < 0.02
    assert np.linalg.norm(found[0] - put[0]) < 0.15 * np.linalg.norm(put[0] - known.mean(0))  # it leans to the usual offset
