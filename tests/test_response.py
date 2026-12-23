"""Tests for `narcissus.measure.response`."""

from __future__ import annotations

import numpy as np

from narcissus.measure.response import mean_response, response_split
import pytest

pytestmark = pytest.mark.decision("images_and_psf.measurement_matching_and_response")

DG = 0.02


def _arms(rng, n, response=1.0):
    e = rng.normal(0.0, 0.3, (2, n))
    e1 = np.stack([e[0] + s * response * DG / 2 for s in (-1, 0, 1)])
    return e1, np.hypot(e1, e[1])


def test_shape_response_without_selection():
    e1, _ = _arms(np.random.default_rng(0), 2000, response=0.8)
    split = response_split(e1, np.ones_like(e1), DG, patch=np.arange(2000) % 20)
    np.testing.assert_allclose(split[:4], [0.8, 0.8, 0.0, 0.0], atol=1e-12)
    assert np.all(np.sqrt(np.diag(split.cov)) < 1e-12)


def test_cut_on_ellipticity_matches_gaussian_integral():
    e1, modulus = _arms(np.random.default_rng(1), 1_000_000)
    split = response_split(e1, modulus < 0.45, DG, patch=np.arange(1_000_000) % 100)
    t = 0.45**2 / (2 * 0.3**2)
    expected = -t / np.expm1(t)
    err = np.sqrt(np.diag(split.cov))
    assert err[2] < 0.05 * abs(expected)
    assert abs(split.selection - expected) < 4 * err[2]
    assert abs(split.total - 1 - expected) < 4 * err[0]
    np.testing.assert_allclose(split.shear, 1.0, atol=1e-12)


def test_jackknife_matches_explicit_deletion_with_weights_and_missing_shapes():
    rng = np.random.default_rng(2)
    e1, _ = _arms(rng, 300)
    weight = rng.uniform(0.0, 1.0, e1.shape)
    e1[0, 5] = e1[1, 17] = np.nan
    patch = rng.integers(10, 16, 300)
    split = response_split(e1, weight, DG, patch=patch)
    for i, p in enumerate(np.unique(patch)):
        keep = patch != p
        explicit = response_split(e1[:, keep], weight[:, keep], DG, patch=patch[keep])[:4]
        np.testing.assert_allclose(split.samples[i], explicit, atol=1e-12)
    n = len(split.samples)
    np.testing.assert_allclose(split.cov, (n - 1) ** 2 / n * np.cov(split.samples.T), rtol=1e-10)


def test_objects_measured_in_one_arm_only_go_to_the_residual():
    e1 = np.zeros((3, 100))
    e1[:2, 0] = np.nan
    e1[2, 0] = 0.5
    split = response_split(e1, np.ones_like(e1), DG, patch=np.arange(100) % 10)
    np.testing.assert_allclose([split.shear, split.selection], 0.0)
    np.testing.assert_allclose([split.total, split.residual], 0.5 / 100 / DG)


def test_mean_response_skips_failed_fits_and_keeps_empty_patches():
    """A row without a shape changes nothing, and a cut that empties a patch keeps the samples aligned."""
    rng = np.random.default_rng(3)
    n, steps = 200, ("noshear", "1p", "1m", "2p", "2m")
    push = {"noshear": (0, 0), "1p": (0.01, 0), "1m": (-0.01, 0), "2p": (0, 0.01), "2m": (0, -0.01)}
    shape = rng.normal(0.0, 0.2, (2, n))
    e = np.concatenate([shape + 0.7 * np.array(push[s])[:, None] + 0.02 for s in steps], axis=1)
    step, patch, weight = np.repeat(steps, n), np.tile(np.arange(n) % 4, 5), np.ones(5 * n)
    clean = mean_response(e, weight, step, patch=patch)
    np.testing.assert_allclose(clean.response, 0.7 * np.eye(2), atol=1e-12)

    failed = np.append(e, [[np.nan], [0.5]], axis=1)
    again = mean_response(failed, np.append(weight, 1.0), np.append(step, "1p"), patch=np.append(patch, 2))
    np.testing.assert_array_equal(again.shear, clean.shear)

    cut = mean_response(e, weight * (patch != 1), step, patch=patch)
    assert cut.samples.shape == clean.samples.shape
    np.testing.assert_allclose(cut.samples[1], cut.shear, rtol=1e-12)
