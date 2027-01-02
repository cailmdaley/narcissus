"""Unit tests for physical close companions and five-band companion wiring."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from narcissus.images.companions import DEFAULT_COMPANION_MODEL, CompanionModel, companion_excess, place_companions
from narcissus.images.five_band.companions import apply_five_band_companions, resolve_companion_model
from narcissus.images.pairing import friends_of_friends


def _synthetic_patch(n_gal: int = 8000, side_deg: float = 0.25, seed: int = 17):
    rng = np.random.default_rng(seed)
    x_deg = rng.uniform(-0.5 * side_deg, 0.5 * side_deg, n_gal)
    y_deg = rng.uniform(-0.5 * side_deg, 0.5 * side_deg, n_gal)
    u = rng.uniform(0.0, 1.0, n_gal)
    mag = (20.0 + 6.0 * (u**0.35)).astype(np.float32)
    z = rng.gamma(2.5, 0.35, n_gal).astype(np.float32)
    gal = {"MAG": mag, "Z": z, "RE": np.full(n_gal, 0.3, dtype=np.float32)}
    return gal, x_deg, y_deg


def test_resolve_companion_model():
    assert resolve_companion_model() == DEFAULT_COMPANION_MODEL
    assert resolve_companion_model(False) is None
    assert resolve_companion_model(True) == DEFAULT_COMPANION_MODEL
    custom = CompanionModel(placement_scale=1.0)
    assert resolve_companion_model(custom) == custom
    assert resolve_companion_model({"placement_scale": 0.5}) == CompanionModel(placement_scale=0.5)
    with pytest.raises(TypeError):
        resolve_companion_model("invalid")  # type: ignore[arg-type]


def test_five_band_defaults_enable_companions():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "narcissus" / "images" / "five_band"
    for fname, fn_name in (("truth.py", "build_truth"), ("pipeline.py", "draw_five_band_block")):
        tree = ast.parse((root / fname).read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        kw = {a.arg: d for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)}
        assert isinstance(kw["companions"], ast.Constant) and kw["companions"].value is True


def test_apply_five_band_companions_preserves_counts_and_groups_coherently():
    gal, x_deg, y_deg = _synthetic_patch()
    gal_out, x_out, y_out, moved, hosts = apply_five_band_companions(
        gal, x_deg, y_deg, np.random.default_rng(99), model=DEFAULT_COMPANION_MODEL
    )
    assert len(moved) > 50
    assert len(moved) == len(hosts)
    # Input dict and arrays are not mutated; magnitudes and dtypes are preserved identically.
    assert np.array_equal(gal_out["MAG"], gal["MAG"])
    assert gal_out["Z"].dtype == gal["Z"].dtype
    assert not np.array_equal(x_out, x_deg)
    # Every placed companion sits within [theta_min, theta_max] of its host in arcsec
    sep_arcsec = np.hypot((x_out[moved] - x_deg[hosts]) * 3600.0, (y_out[moved] - y_deg[hosts]) * 3600.0)
    assert np.all(sep_arcsec >= DEFAULT_COMPANION_MODEL.theta_min * 0.99)
    assert np.all(sep_arcsec <= DEFAULT_COMPANION_MODEL.theta_max * 1.01)
    # Placed companions share redshift closely enough to join the same redshift-linked FOF shear group
    grp = friends_of_friends(
        x_out * 3600.0, y_out * 3600.0, 4.0, anchor=gal_out["MAG"] < 26.0, z=gal_out["Z"], dz=0.01
    )
    same_group = np.mean(grp[moved] == grp[hosts])
    assert same_group > 0.98


def test_placement_scale_monotonically_controls_close_pairs():
    gal, x_deg, y_deg = _synthetic_patch(n_gal=6000, seed=23)
    counts = []
    for scale in (0.0, 0.5, 1.0):
        _, x2, y2, moved, _ = apply_five_band_companions(
            gal, x_deg, y_deg, np.random.default_rng(7), model=CompanionModel(placement_scale=scale)
        )
        pairs = cKDTree(np.c_[x2 * 3600.0, y2 * 3600.0]).query_pairs(2.0, output_type="ndarray")
        counts.append((len(moved), len(pairs)))
    assert counts[0][0] == 0
    assert counts[0][1] < counts[1][1] < counts[2][1]


def test_companion_excess_scales_with_magnitude_and_separation():
    # Brighter hosts and smaller separations produce strictly larger excess.
    assert companion_excess(22.0, 0.5, 1.5) > companion_excess(23.5, 0.5, 1.5) > companion_excess(25.0, 0.5, 1.5)
    assert companion_excess(23.5, 0.25, 1.0) > companion_excess(23.5, 0.25, 2.0) > companion_excess(23.5, 0.25, 3.5)
    # Equal-brightness pairs exceed unequal-brightness pairs at fixed host mag and separation.
    assert companion_excess(23.5, 0.25, 2.0) > companion_excess(23.5, 1.4, 2.0) > companion_excess(23.5, 2.1, 2.0)
    # Empty/tiny catalog returns unchanged arrays without crashing.
    x = np.array([0.0])
    y = np.array([0.0])
    mag = np.array([22.0])
    z = np.array([0.5])
    xo, yo, zo, m, h = place_companions(x, y, mag, z, np.random.default_rng(0))
    assert len(m) == 0 and len(h) == 0 and np.array_equal(xo, x)
