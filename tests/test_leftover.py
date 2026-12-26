"""`measure.leftover`, `star_psf` and `shared_error` against GalSim and against errors put in on purpose."""

import galsim
import numpy as np
import pytest

from narcissus.measure.leftover import CUT, DISC, FIT, distort, no_edge, shift_only, solve, templates, transform
from narcissus.measure.shared_error import Field, compare_slopes, neighborhood
from narcissus.measure.star_psf import StarPSF

draw = lambda o, n, **k: o.drawImage(nx=n, ny=n, scale=0.1, method="no_pixel", dtype=float, **k).array
VIS = galsim.Convolve(galsim.Moffat(beta=2.5, fwhm=0.17), galsim.Pixel(0.1))
GROUND = galsim.Convolve(galsim.Moffat(beta=3.5, fwhm=0.66).shear(g1=0.02, g2=-0.01), galsim.Pixel(0.187))
GALAXY = galsim.Sersic(n=1.2, half_light_radius=0.35, flux=10).shear(g1=0.2, g2=0.1)


@pytest.mark.parametrize(
    "object_, galaxy, psf, fit, want",
    [
        (GALAXY, GALAXY, GROUND, "psf", (0, 0, 0)),
        (GALAXY, GALAXY, GROUND.shear(g1=0.01, g2=-0.005), "psf", (0.01, -0.005, 0)),
        (GALAXY, GALAXY, GROUND.dilate(1.02**0.5), "psf", (0, 0, 0.02)),
        (galsim.DeltaFunction(flux=10), galsim.DeltaFunction(flux=10), GROUND.shear(g1=0.01), "psf", (0.01, 0, 0)),
        (GALAXY, GALAXY.shear(g1=0.02), GROUND, "shape", (0.02, 0, 0)),
        (GALAXY, GALAXY.shift(0.08, -0.05), GROUND, "psf", (0, 0, 0)),
    ],
)
def test_the_fit_returns_a_known_change(object_, galaxy, psf, fit, want):
    V, P = transform(draw(VIS, 81)), transform(draw(GROUND, 49))
    V, P = V / V[0, 0, 0], P / P[0, 0, 0]
    cut = draw(galsim.Convolve(object_, VIS), CUT)[None]
    noise = np.random.default_rng(0).normal(size=(DISC.sum(), 50)) * 1e-6
    d = draw(galsim.Convolve(galaxy, psf), FIT)
    moved = shift_only(templates(cut, 0 * cut, V, P[None])[0], d)
    f = solve(templates(cut, 0 * cut, V, P[None], moved[None])[0].reshape(14, -1)[:, DISC].T.astype(float), d.ravel()[DISC], noise, noise)
    assert np.allclose(f[fit][0], want, atol=1e-3)


def test_a_psf_from_stars_follows_its_variation_and_skips_empty_places():
    rng = np.random.default_rng(1)
    xy = rng.uniform(40, 1960, (60, 2))
    e = lambda x: 0.02 * (x / 1000 - 1)

    def cut(x, y, side):
        if x < 120:
            return np.zeros((side, side)), (0.0, 0.0)
        return draw(GROUND.shear(g1=e(x)), side, offset=(x - np.rint(x), y - np.rint(y))), (0.0, 0.0)

    model = StarPSF(cut, xy, np.arange(60), order=2)
    assert set(model.row) == set(np.flatnonzero(xy[:, 0] >= 120))
    base = draw(GROUND, 49)
    for x in (400.0, 1600.0):
        want = distort(base[None] / base.sum(), e(x), 0, 0)[0]
        assert np.abs(model.at([[x, 1000.0]])[0] - want).max() < 5e-3 * want.max()


def test_slopes_find_galaxies_that_hold_more_of_the_error_than_stars():
    rng = np.random.default_rng(2)
    n = 6000
    x, y, star = rng.uniform(0, 32, n), rng.uniform(0, 32, n), rng.random(n) < 0.1
    p = 0.01 * np.column_stack([np.sin(x / 4), np.cos(y / 5)])
    asks = np.where(star, 1.0, 1.3)[:, None] * p + 0.01 * rng.normal(size=(n, 2))
    part = (x // 6).astype(int) * 6 + (y // 6).astype(int)
    v, C, m = compare_slopes(asks, p, np.ones(n), part, [np.flatnonzero(star), np.flatnonzero(~star)], 36)
    assert m == 36 and abs(v[0] - 1) < 4 * C[0, 0] ** 0.5 and abs(v[1] - 1.3) < 4 * C[1, 1] ** 0.5 and C[1, 1] ** 0.5 < 0.05
    near = neighborhood(x, y, p[star], x[star], y[star], 1.0)
    assert np.corrcoef(near[:, 0], p[:, 0])[0, 1] > 0.95


def test_galaxies_only_is_zero_for_a_shared_error_and_not_otherwise():
    pytest.importorskip("treecorr")
    rng = np.random.default_rng(3)
    ng, ns = 1500, 250
    gx, gy, sx, sy = (rng.uniform(0, 32, k) for k in (ng, ng, ns, ns))
    wave = lambda x, y: 0.02 * np.exp(1j * (x / 3 + y / 4))
    noise = lambda k: 0.03 * (rng.normal(size=(k, 2)) @ [1, 1j])
    z = wave(sx, sy) + 0.1 * noise(ns)
    fields = [Field(gx, gy, 0.8 * wave(gx, gy) * b + noise(ng), np.ones(ng), 0.8, sx, sy, z, np.ones(ns, bool)) for b in (1.0, 2.0)]
    one, two = (f.galaxies_only(f.g, f.z)[0] for f in fields)
    assert abs(one) < 0.15 * 0.8**2 * 4e-4 and two > 0.6 * 0.8**2 * 4e-4


def test_the_stars_prediction_keeps_their_mean():
    """Galaxies keep their mean shear, so the stars' prediction must keep theirs."""
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 32, (2, 200))
    z = 0.02 + 0.01j + 1e-3 * (rng.normal(size=(200, 2)) @ [1, 1j])
    f = Field(x, y, 0.8 * z, np.ones(200), 0.8, x, y, z, np.ones(200, bool))
    galaxies, _, stars, _ = f.against_stars(f.g, f.z)
    np.testing.assert_allclose(stars, 0.64 * abs(z.mean()) ** 2, rtol=0.05)
    np.testing.assert_allclose(galaxies, stars, rtol=1e-6)


def test_a_pedestal_under_the_psf_does_not_hide_an_error():
    psf = galsim.Moffat(beta=3, fwhm=0.7).drawImage(nx=49, ny=49, scale=0.1).array
    psf = psf / psf.sum()
    raised = no_edge((psf + 0.15 / psf.size)[None])
    clean = no_edge(psf[None])
    np.testing.assert_allclose(raised, clean, atol=1e-7)
    assert np.abs(raised[0, 0]).max() < 1e-5 and abs(clean.sum() - 1) < 0.1
