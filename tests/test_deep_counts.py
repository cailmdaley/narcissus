"""The simulations' input galaxies, shifted in magnitude to a deep field's counts (`validation/leakage_sims`)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "validation/leakage_sims"))
from deep_counts import COSMOS_BANDS, MAG, UNIONS_I, UNIONS_R, shifts, unions_r_and_i

from narcissus.images.five_band.truth import (
    STAR_COLOR_EXT_TIE,
    bulge_disk_chromatic_moments,
    like_deep_colors,
    like_deep_counts,
    like_real_profiles_and_shapes,
    like_real_stars,
    resolve_counts_path,
)


def test_resolve_counts_path_defaults_to_kit_table(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    table = kit / "deep_counts_and_colors.npz"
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


def test_like_deep_colors_tracks_redshift_inside_coarse_cells():
    """Templates matched inside a coarse z cell (0.20..0.35) track z continuously while preserving n vs g-i correlation."""
    rng = np.random.default_rng(9)
    n_t = 40_000
    cz = rng.uniform(0.05, 1.50, n_t)
    cr = rng.uniform(20.0, 25.0, n_t)
    # Synthetic color strongly correlated with z plus intrinsic spread
    gi_t = 1.5 * cz + rng.normal(0.0, 0.25, n_t)
    table = {
        "col_r": cr.astype("f4"),
        "col_z": cz.astype("f4"),
        "col_ur": (gi_t + 0.5).astype("f4"),
        "col_gr": (0.6 * gi_t).astype("f4"),
        "col_ri": (0.4 * gi_t).astype("f4"),
        "col_rz": (0.7 * gi_t).astype("f4"),
        "col_bln": np.zeros(n_t, dtype="f4"),
        "col_vdcr": np.zeros(n_t, dtype="f4"),
    }
    n_g = 4000
    z = rng.uniform(0.20, 0.65, n_g)
    mag_r = rng.uniform(21.0, 24.0, n_g)
    sersic_n = rng.uniform(0.5, 4.0, n_g)
    hlr = rng.uniform(0.15, 0.8, n_g)
    got = like_deep_colors(mag_r, z, sersic_n, table, rng, hlr=hlr)
    gi = got["MAG_g"] - got["MAG_i"]
    # Inside coarse cell 0.35..0.50, slope of g-i vs z must match the input slope (1.5), not 0.
    in_cell = (z >= 0.35) & (z < 0.50)
    slope = np.polyfit(z[in_cell], gi[in_cell], 1)[0]
    assert 1.1 < slope < 1.9
    # Residual g-i after removing redshift trend stays positively correlated with Sersic n (~0.5).
    resid = gi[in_cell] - 1.5 * z[in_cell]
    corr = np.corrcoef(sersic_n[in_cell], resid)[0, 1]
    assert 0.35 < corr < 0.65


def test_bulge_disk_chromatic_moments_conserve_flux_weighted_mean():
    from narcissus.images.morphology import band_bulge_fraction

    rng = np.random.default_rng(13)
    n_t = 4000
    cz = rng.uniform(0.1, 1.5, n_t)
    cgr = rng.uniform(0.2, 1.8, n_t)
    table = {
        "col_z": cz.astype("f4"),
        "col_gr": cgr.astype("f4"),
        "col_bln": (-0.015 * cgr + rng.normal(0, 0.002, n_t)).astype("f4"),
        "col_vdcr": (-2e-4 * cgr + rng.normal(0, 2e-5, n_t)).astype("f4"),
        "col_bln_hsc_g": (-0.020 * cgr + rng.normal(0, 0.002, n_t)).astype("f4"),
        "col_bln_hsc_z": (-0.006 * cgr + rng.normal(0, 0.001, n_t)).astype("f4"),
    }
    z = rng.uniform(0.15, 1.4, 300)
    bf_r = rng.uniform(0.0, 0.85, 300)
    gal = {
        "B_LN": rng.normal(0.0, 0.01, 300).astype("f4"),
        "V_DCR": rng.uniform(3e-4, 7e-4, 300).astype("f4"),
        "B_LN_HSC_G": rng.normal(0.0, 0.01, 300).astype("f4"),
        "B_LN_HSC_Z": rng.normal(0.0, 0.005, 300).astype("f4"),
    }
    split = bulge_disk_chromatic_moments(z, bf_r, gal, table)
    for key, band in (("B_LN", "r"), ("V_DCR", "r"), ("B_LN_HSC_G", "g"), ("B_LN_HSC_Z", "z")):
        fb = bf_r if band == "r" else band_bulge_fraction(bf_r, band)
        recombined = fb * split[f"{key}_BULGE"] + (1.0 - fb) * split[f"{key}_DISK"]
        np.testing.assert_allclose(recombined, gal[key], atol=1e-6)
        # Redder bulge has more negative b_ln and smaller V_DCR than bluer disk
        assert np.all(split[f"{key}_BULGE"] < split[f"{key}_DISK"])


def test_like_real_profiles_and_shapes_trends_and_bounds():
    hlr = np.array([0.15, 0.25, 0.45, 0.75])
    n_in = np.full(4, 1.3)
    q_in = np.full(4, 0.6)
    n_out, q_out = like_real_profiles_and_shapes(hlr, n_in, q_in)
    e_in = (1.0 - q_in) / (1.0 + q_in)
    e_out = (1.0 - q_out) / (1.0 + q_out)
    # Compact galaxies get higher n and rounder e; resolved galaxies get lower n and higher e (at default mag=23).
    assert n_out[0] > n_in[0] and n_out[-1] < n_in[-1]
    assert e_out[0] < e_in[0] and e_out[-1] > e_in[-1]
    assert np.all((n_out >= 0.3) & (n_out <= 6.2))
    assert np.all((q_out >= 0.05) & (q_out <= 1.0))
    # Bright compact galaxies (r=21) are more concentrated and rounder than faint compact galaxies (r=24).
    n_b, q_b = like_real_profiles_and_shapes(hlr, n_in, q_in, np.full(4, 21.0))
    n_f, q_f = like_real_profiles_and_shapes(hlr, n_in, q_in, np.full(4, 24.0))
    assert n_b[0] > n_f[0] and q_b[0] > q_f[0]
    # Preserves rank order of Sersic n at fixed (mag_r, hlr).
    n_sorted = np.linspace(0.5, 4.0, 20)
    n_mapped, _ = like_real_profiles_and_shapes(np.full(20, 0.4), n_sorted, np.full(20, 0.7), np.full(20, 22.5))
    assert np.all(np.diff(n_mapped) > 0)


def test_like_real_stars_applies_external_tie_once():
    n = 1500
    base = {
        "star_r": np.linspace(17.5, 22.0, n),
        "star_ur": np.full(n, 2.0),
        "star_gr": np.full(n, 0.6),
        "star_ri": np.full(n, 0.2),
        "star_rz": np.full(n, 0.3),
    }
    mag_r = np.array([18.5, 20.0, 23.0])
    got = like_real_stars(mag_r, base, np.random.default_rng(0))
    np.testing.assert_allclose(got["u"] - mag_r, 2.0 + STAR_COLOR_EXT_TIE["u"])
    np.testing.assert_allclose(got["g"] - mag_r, 0.6 + STAR_COLOR_EXT_TIE["g"])
    np.testing.assert_allclose(got["i"] - mag_r, -0.2 + STAR_COLOR_EXT_TIE["i"])
    np.testing.assert_allclose(got["z"] - mag_r, -0.3 + STAR_COLOR_EXT_TIE["z"])
    # A table already tied skips the shift so it is never applied twice.
    tied = dict(base, star_locus_external_tie=np.array(True))
    got_tied = like_real_stars(mag_r, tied, np.random.default_rng(0))
    np.testing.assert_allclose(got_tied["i"] - mag_r, -0.2)
