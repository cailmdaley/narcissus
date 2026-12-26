"""Tests for the light of a neighbor in point-source photometry (`narcissus.observe.neighbor_light`)."""

from __future__ import annotations

import numpy as np
import pytest

galsim = pytest.importorskip("galsim")
from narcissus.observe import neighbor_light as nl  # noqa: E402

BANDS = ("g", "r", "z")
FWHM, DEPTH = dict(g=1.3, r=1.2, z=1.1), dict(g=24.7, r=24.1, z=23.2)
QUASAR = dict(g=1.0, r=1.2, z=1.4)


def galaxy(flux, bulge=0.4, n=1.0):
    return nl.Neighbor({b: flux * bulge for b in BANDS}, {b: flux * (1 - bulge) for b in BANDS}, 0.8, 0.8, n, n, (0.1, 0.05), (0.1, 0.05))


def test_undetected_light_integrates_to_the_effective_psf_area():
    """Summed over all positions, a faint galaxy adds its flux times 1 / int PSF^2, whatever its profile."""
    phot = nl.Photometry("model_fit", FWHM, DEPTH)
    g, step = galaxy(1e-3), 0.8
    x = np.arange(-8, 8.01, step)
    total = sum(nl.neighbor_flux(QUASAR, g, (a, b), phot)[0]["r"] - QUASAR["r"] for a in x for b in x) * step**2
    psf = galsim.Moffat(beta=3.0, fwhm=FWHM["r"]).drawImage(nx=81, ny=81, scale=0.4, dtype=float).array
    np.testing.assert_allclose(total, 1e-3 * 0.4**2 / (psf**2).sum(), rtol=0.05)


def test_window_light_integrates_to_the_window_area():
    phot = nl.Photometry("window", dict(r=0.4), dict(r=21.0))
    g, step = galaxy(1.0), 0.6
    x = np.arange(-9, 9.01, step)
    total = sum(nl.window(dict(r=1.0), g, (a, b), phot)["r"] - 1.0 for a in x for b in x) * step**2
    np.testing.assert_allclose(total, 3.54 * 2.12, rtol=0.05)


def test_model_fit_removes_a_galaxy_it_can_describe():
    phot = nl.Photometry("model_fit", FWHM, DEPTH)
    out = nl.model_fit(QUASAR, galaxy(20.0), (3.0, 0.4), phot)
    for b in BANDS:
        np.testing.assert_allclose(out[b], QUASAR[b], atol=2e-3)  # 0.01% of the galaxy


@pytest.mark.parametrize("method", ["model_fit", "deblended", "window"])
def test_distant_galaxy_leaves_the_quasar_alone(method):
    out, point = nl.neighbor_flux(QUASAR, galaxy(20.0), (15.0, 0.3), nl.Photometry(method, FWHM, DEPTH))
    assert point
    for b in BANDS:
        np.testing.assert_allclose(out[b], QUASAR[b], rtol=2e-3)


def test_bright_unresolved_neighbor_makes_the_source_extended():
    phot = nl.Photometry("model_fit", FWHM, DEPTH)
    assert not nl.neighbor_flux(QUASAR, galaxy(20.0), (0.8, 0.0), phot)[1]
    assert nl.neighbor_flux(QUASAR, galaxy(1e-3), (0.8, 0.0), phot)[1]
