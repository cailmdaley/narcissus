"""Merging galaxies the ground cannot separate: what each detection holds, and how merging follows separation and seeing."""

import numpy as np

from narcissus.observe.blends import merge_unresolved, merged_mean, merged_sum, split_probability

ARCSEC = 1 / 3600


def test_close_pairs_merge_and_distant_ones_do_not():
    ra = np.array([10.0, 10.0, 10.0, 10.0])
    dec = np.array([0.0, 0.3, 30.0, 33.5]) * ARCSEC
    host = merge_unresolved(ra, dec, [21.0, 22.0, 21.0, 22.0], np.full(4, 0.3), 0.7, np.random.default_rng(0))
    np.testing.assert_array_equal(host, [0, 0, 2, 3])


def test_separation_is_on_the_sky_at_high_declination_and_across_zero():
    dec = np.full(4, 70.0)
    ra = np.array([0.1 * ARCSEC, 360 - 0.5 * ARCSEC, 40.0, 40.0 + 3.0 * ARCSEC])  # 0.2 and 1.0 arcsec apart
    host = merge_unresolved(ra, dec, [22.0, 21.0, 21.0, 21.5], np.full(4, 0.2), 0.7, np.random.default_rng(0))
    np.testing.assert_array_equal(host, [1, 1, 2, 2])


def test_faint_galaxies_do_not_chain_bright_ones():
    """A bright galaxy takes the middle one, which then can take nothing: the third, 3.4 arcsec from the first, stays alone."""
    dec = np.array([0.0, 0.5, 3.4]) * ARCSEC
    host = merge_unresolved(np.zeros(3), dec, [21.0, 22.0, 23.0], np.full(3, 0.2), 0.7, np.random.default_rng(0))
    np.testing.assert_array_equal(host, [0, 0, 2])


def test_merging_conserves_light_and_weighs_by_it():
    rng = np.random.default_rng(1)
    n = 3000
    ra, dec, mag = rng.uniform(0, 0.03, n), rng.uniform(0, 0.03, n), rng.uniform(20, 24, n)
    flux = 10 ** (-0.4 * (mag[:, None] - 23.9 + rng.normal(0, 0.3, (n, 5))))
    host = merge_unresolved(ra, dec, mag, np.full(n, 0.3), 0.8, rng)
    own = host == np.arange(n)
    assert 0.05 < 1 - own.mean() < 0.9
    assert own[host].all()
    assert (mag[host] <= mag).all()
    np.testing.assert_allclose(merged_sum(host, flux).sum(0), flux.sum(0))
    assert (merged_sum(host, flux)[~own] == 0).all()
    z = rng.uniform(0, 2, n)
    mean = merged_mean(host, flux[:, 2], z)
    assert np.isnan(mean[~own]).all()
    np.testing.assert_allclose(np.nansum(mean * merged_sum(host, flux[:, 2])), (z * flux[:, 2]).sum())


def test_worse_seeing_and_a_fainter_companion_merge_more():
    p = lambda s=1.6, dmag=0.5, seeing=0.7: float(split_probability(s, 23.0, dmag, 0.3, seeing))
    assert p(1.0) < p(1.6) < p(2.5)
    assert p(seeing=0.9) < p(seeing=0.6)
    assert p(dmag=2.0) < p(dmag=0.0)


def test_seeing_may_differ_from_galaxy_to_galaxy():
    n = 4000
    ra, mag = np.tile(np.arange(n) * 20 * ARCSEC, 2), np.repeat([22.0, 22.5], n)
    dec = np.repeat([0.0, 1.6 * ARCSEC], n)
    seeing = np.tile(np.where(np.arange(n) < n // 2, 0.6, 1.0), 2)
    merged = merge_unresolved(ra, dec, mag, np.full(2 * n, 0.3), seeing, np.random.default_rng(2))[n:] < n
    for half, fwhm in ((slice(0, n // 2), 0.6), (slice(n // 2, n), 1.0)):
        p = 1 - split_probability(1.6, 22.5, 0.5, 0.3, fwhm)
        assert abs(merged[half].mean() - p) < 4 * (p * (1 - p) / (n // 2)) ** 0.5
