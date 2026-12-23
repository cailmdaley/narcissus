"""Tests for `narcissus.measure.neighbours`."""

from __future__ import annotations

import numpy as np
from test_slice1_measure import BAND_R, _make_measured, _make_truth

from narcissus.measure import neighbours
from narcissus.measure.match import match

ARCSEC = 1.0 / 3600.0


def _scene():
    """Isolated; undeblended pair; deblended pair; faint neighbour; pair that was never detected."""
    ra = 10.0 + np.array([0.0, 60.0, 60.8, 120.0, 121.5, 180.0, 180.6, 240.0, 240.5]) * ARCSEC
    flux = np.array([100.0, 100.0, 30.0, 100.0, 50.0, 100.0, 1.0, 100.0, 100.0])
    truth = _make_truth(ra, np.zeros(9), flux)
    seen = [0, 1, 3, 4, 5]
    return truth, match(truth, _make_measured(ra[seen], np.zeros(5), flux[seen]))


def test_companion_census_separates_deblended_from_undeblended():
    truth, matched = _scene()
    census = neighbours.companion_census(truth, matched, band=BAND_R, max_sep_arcsec=2.0, min_flux_ratio=0.05)
    order = np.argsort(census.primary)
    np.testing.assert_array_equal(census.primary[order], [1, 3, 4])
    np.testing.assert_array_equal(census.companion[order], [2, 4, 3])
    np.testing.assert_allclose(census.separation[order], [0.8, 1.5, 1.5], rtol=1e-6)
    np.testing.assert_allclose(census.flux_ratio[order], [0.3, 0.5, 2.0], rtol=1e-6)
    np.testing.assert_array_equal(census.deblended[order], [False, True, True])


def test_companion_census_uses_lensed_flux_and_injected_rows():
    ra = 10.0 + np.array([0.0, 0.8]) * ARCSEC
    truth = _make_truth(ra, np.zeros(2), [100.0, 30.0], kappa=[0.0, 0.1])
    measured = _make_measured(ra[:1], np.zeros(1), [100.0])
    kw = dict(band=BAND_R, max_sep_arcsec=2.0, min_flux_ratio=0.05)
    census = neighbours.companion_census(truth, match(truth, measured), **kw)
    np.testing.assert_allclose(census.flux_ratio, 0.3 / 0.9**2, rtol=1e-6)
    skipped = match(truth, measured, injected=np.array([True, False]))
    assert len(neighbours.companion_census(truth, skipped, **kw).primary) == 0


def test_expected_companions_counts_sources_above_the_ratio():
    flux_all = np.array([1.0, 2.0, 3.0, 4.0])
    lam = neighbours.expected_companions([4.0, 10.0], flux_all, 100.0, max_sep_arcsec=2.0, min_flux_ratio=0.5)
    np.testing.assert_allclose(lam, np.pi * 4.0 / 100.0 * np.array([3, 0]))
