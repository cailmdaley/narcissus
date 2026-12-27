"""The simulations' input galaxies, shifted in magnitude to a deep field's counts (`validation/leakage_sims`)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "validation/leakage_sims"))
from deep_counts import COSMOS_BANDS, MAG, UNIONS_I, UNIONS_R, shifts, unions_r_and_i

from narcissus.images.five_band.truth import like_deep_counts, resolve_counts_path


def test_resolve_counts_path_defaults_to_kit_table(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    table = kit / "cosmos2020_candels_colors.npz"
    table.write_bytes(b"")
    monkeypatch.setenv("K", str(tmp_path))

    assert resolve_counts_path({}) == str(table)
    assert resolve_counts_path({}, no_counts=True) is None
    assert resolve_counts_path({}, counts="/custom/t.npz") == "/custom/t.npz"
    assert resolve_counts_path({"counts": "other.npz"}) == str(kit / "other.npz")


def test_input_takes_the_deep_fields_counts():
    """A deep field with other counts and redshifts is matched per slice, at the input's own positions and sizes."""
    rng = np.random.default_rng(1)
    slope = lambda n, lo, hi: 28 + np.log10(rng.uniform(10 ** (0.35 * (lo - 28)), 10 ** (0.35 * (hi - 28)), n)) / 0.35
    n = 400_000
    x, y = rng.uniform(-1, 1, (2, n))
    mag = slope(n, 20, 27)
    g = {"MAG": mag, "Z": rng.uniform(0, 2.5, n), "RE": 10 ** (-0.1 * mag), "PA": rng.uniform(0, 180, n)}
    m = slope(2 * n, 20, 27)
    z = rng.uniform(0, 3, 2 * n)
    deep = (z > 0.75) | (rng.uniform(size=2 * n) < 0.4)
    shift, far = shifts(mag, g["Z"], 1.0, m[deep], z[deep], np.ones(deep.sum()))
    table = dict(mag=MAG, z=np.array([0, 0.38, 0.55, 0.75, 1.2, 2.5]), shift=shift, far=far, far_z=np.array([2.7, 2.9]))
    out, x2, y2 = like_deep_counts(g, x, y, table, rng)
    for lo, hi in ((0, 0.38), (0.55, 0.75), (0.75, 1.2), (1.2, 2.5), (2.5, 3)):
        a, b = (np.histogram(q[(w >= lo) & (w < hi)], np.arange(23, 26.1, 0.5))[0] for q, w in ((out["MAG"], out["Z"]), (m[deep], z[deep])))
        np.testing.assert_allclose(a.sum(), b.sum(), rtol=0.02)
        np.testing.assert_allclose(a, b, rtol=0.06)
    np.testing.assert_allclose(out["RE"], 10 ** (-0.1 * out["MAG"]))
    near = out["Z"] < 2.5
    np.testing.assert_array_equal(np.isin(x2[near], x), True)
    np.testing.assert_array_equal(np.isin(-x2[~near], x), True)


def test_unions_r_and_i_are_exact_for_sums_of_the_templates():
    from narcissus.galaxies.population import sed_tables

    rng = np.random.default_rng(3)
    tables = sed_tables((*COSMOS_BANDS, UNIONS_R, UNIONS_I), dz=0.01, z_max=1.5)
    k = rng.integers(10, 150, 200)
    flux = np.einsum("nt,tnb->nb", rng.dirichlet(np.ones(5), 200), np.asarray(tables.galaxy)[:, k])
    mags = -2.5 * np.log10(flux)
    r, i, left = unions_r_and_i(mags[:, :5], np.asarray(tables.z)[k])
    np.testing.assert_allclose(np.stack([r, i], 1), mags[:, 5:], atol=2e-3)
    np.testing.assert_allclose(left, 0, atol=2e-3)
