"""The simulations' input galaxies, shifted in magnitude to a deep field's counts (`validation/leakage_sims`)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "validation/leakage_sims"))
from deep_counts import COSMOS_BANDS, MAG, UNIONS_I, UNIONS_R, shifts, unions_r_and_i

from narcissus.images.five_band.truth import (
    STAR_COLOR_EXT_TIE,
    STAR_COLOR_REF_EBV,
    STAR_DUST_SCALE_HEIGHT_PC,
    _STAR_EXT_COEFF,
    _abs_galactic_lat_deg,
    _apply_star_dust_and_bprp,
    _star_dust_fraction,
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
    hlr_out, n_out, q_out = like_real_profiles_and_shapes(hlr, n_in, q_in)
    e_in = (1.0 - q_in) / (1.0 + q_in)
    e_out = (1.0 - q_out) / (1.0 + q_out)
    # Compact galaxies get higher n and rounder e; resolved galaxies get lower n and higher e (at default mag=23).
    assert n_out[0] > n_in[0] and n_out[-1] < n_in[-1]
    assert e_out[0] < e_in[0] and e_out[-1] > e_in[-1]
    assert np.all((hlr_out >= 0.04) & (hlr_out <= 10.0))
    assert np.all((n_out >= 0.3) & (n_out <= 6.2))
    assert np.all((q_out >= 0.04) & (q_out <= 1.0))
    # Bright compact galaxies (r=20.5) are smaller, more concentrated, and rounder than faint compact galaxies (r=24).
    h_b, n_b, q_b = like_real_profiles_and_shapes(hlr, n_in, q_in, np.full(4, 20.5))
    h_f, n_f, q_f = like_real_profiles_and_shapes(hlr, n_in, q_in, np.full(4, 24.0))
    assert h_b[2] < h_f[2] and n_b[0] > n_f[0] and q_b[0] > q_f[0]
    # Preserves strict monotonicity in HLR, Sersic n, and ellipticity at every magnitude, with e=0 -> e=0.
    hlr_grid = np.linspace(0.06, 2.0, 100)
    for mag_val in (19.5, 21.0, 22.5, 23.5, 24.5):
        h_m, _, _ = like_real_profiles_and_shapes(
            hlr_grid, np.full_like(hlr_grid, 1.5), np.full_like(hlr_grid, 0.6), np.full_like(hlr_grid, mag_val)
        )
        assert np.all(np.diff(h_m) > 0)
    n_sorted = np.linspace(0.5, 4.0, 20)
    _, n_mapped, _ = like_real_profiles_and_shapes(np.full(20, 0.4), n_sorted, np.full(20, 0.7), np.full(20, 22.5))
    assert np.all(np.diff(n_mapped) > 0)
    e_grid = np.linspace(0.0, 0.80, 100)
    q_grid = (1.0 - e_grid) / (1.0 + e_grid)
    for mag_val in (20.0, 22.5, 24.25):
        for h_val in (0.16, 0.32, 0.62, 0.90):
            _, _, q_mapped = like_real_profiles_and_shapes(
                np.full_like(q_grid, h_val), np.full_like(q_grid, 1.2), q_grid, np.full_like(q_grid, mag_val)
            )
            e_mapped = (1.0 - q_mapped) / (1.0 + q_mapped)
            assert e_mapped[0] == 0.0
            assert np.all(np.diff(e_mapped) >= 0) and e_mapped[-1] <= 0.84 + 1e-12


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


def test_abs_galactic_lat_deg_cardinal_directions():
    np.testing.assert_allclose(_abs_galactic_lat_deg(192.85948, 27.12825), 90.0, atol=1e-5)
    np.testing.assert_allclose(_abs_galactic_lat_deg(12.85948, -27.12825), 90.0, atol=1e-5)
    assert _abs_galactic_lat_deg(266.405, -28.936) < 0.1
    for ra, dec in ((40.0, 35.0), (150.0, 42.0), (310.0, 12.0)):
        np.testing.assert_allclose(_abs_galactic_lat_deg(ra, dec), _abs_galactic_lat_deg((ra + 180.0) % 360.0, -dec), atol=1e-12)


def test_star_dust_fraction_blue_and_mdwarf_monotonicity():
    assert STAR_DUST_SCALE_HEIGHT_PC > 0.0
    # Blue and FGK stars (r - i <= 0.5) are far behind the dust disk and receive full SFD reddening.
    np.testing.assert_array_equal(_star_dust_fraction(np.array([17.0, 19.0, 21.0]), np.array([0.0, 0.3, 0.5]), 25.0), 1.0)
    # Nearby M-dwarfs see a partial dust column that rises monotonically with magnitude r0 and |b|,
    # and falls with redder (r - i)0 (lower luminosity -> nearer at fixed apparent r0).
    f_r = _star_dust_fraction(np.array([17.0, 18.5, 20.0, 22.5]), np.full(4, 1.4), 25.0)
    assert np.all((f_r > 0.0) & (f_r <= 1.0))
    assert np.all(np.diff(f_r) > 0.0)
    assert f_r[0] < 0.95 and f_r[-1] > 0.99
    f_hi_b = _star_dust_fraction(np.array([17.5]), np.array([1.4]), 70.0)[0]
    f_lo_b = _star_dust_fraction(np.array([17.5]), np.array([1.4]), 25.0)[0]
    assert f_hi_b > f_lo_b
    f_red = _star_dust_fraction(np.full(3, 18.0), np.array([0.8, 1.3, 1.8]), 25.0)
    assert np.all(np.diff(f_red) < 0.0)


def test_apply_star_dust_and_bprp_aligns_locus_galb_and_3d_dust(monkeypatch):
    import types

    knots = np.linspace(0.5, 2.8, 24)
    g_edges = np.array([17.0, 17.8, 18.4, 19.0, 19.8])
    # Smooth synthetic stellar locus curves per G_0 bin: (b - r)_0 vs (BP - RP)_0.
    base_locus = {
        "u": 0.4 + 1.3 * knots,
        "g": 0.1 + 0.55 * knots,
        "i": -0.05 - 0.50 * knots,
        "z": -0.10 - 0.70 * knots,
    }
    locus_tables = {b: np.vstack([base_locus[b] + 0.002 * q for q in range(4)]) for b in "ugiz"}
    u_galb_poly = np.array([-0.0014, 0.071])  # +0.036 at |b|=25 deg, -0.020 at |b|=65 deg

    gaia_zp_mod = types.ModuleType("shapepipe.modules.tractor_package.gaia_zp")
    gaia_zp_mod.BPRP_KNOTS = knots
    gaia_zp_mod.G_EDGES = g_edges
    gaia_zp_mod.LOCUS_TABLES = locus_tables
    gaia_zp_mod.U_GALB_POLY = u_galb_poly
    gaia_zp_mod.GAIA_E_BPRP = 1.339
    gaia_zp_mod.R_MAG_MIN = 17.5
    gaia_zp_mod.R_MAG_MAX = 21.0
    gaia_zp_mod.BPRP_MIN = 0.5
    gaia_zp_mod.BPRP_MAX = 2.8

    colour_term_mod = types.ModuleType("tael.colour_term")

    def _fake_gaia_moments(bp_rp, mag_r=None):
        bp = np.asarray(bp_rp, dtype=np.float64)
        b_ln = 0.015 - 0.009 * bp
        v_dcr = 5e-4 - 4e-5 * bp
        return b_ln, v_dcr, np.isfinite(bp)

    colour_term_mod.gaia_star_spectral_moments = _fake_gaia_moments

    for name, mod in (
        ("shapepipe", types.ModuleType("shapepipe")),
        ("shapepipe.modules", types.ModuleType("shapepipe.modules")),
        ("shapepipe.modules.tractor_package", types.ModuleType("shapepipe.modules.tractor_package")),
        ("shapepipe.modules.tractor_package.gaia_zp", gaia_zp_mod),
        ("tael", types.ModuleType("tael")),
        ("tael.colour_term", colour_term_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # Synthetic untied star table with a bright-star brighter-fatter color ramp (+0.035 at bright end -> 0 faint)
    # plus a constant i-band residual (+0.012) beyond STAR_COLOR_EXT_TIE.
    from narcissus.survey.surveys.stars import gaia_g_from_r

    rng = np.random.default_rng(7)
    n_tab = 8000
    r_tab = np.sort(rng.uniform(17.2, 21.5, n_tab))
    bp_tab = rng.uniform(0.7, 2.5, n_tab)
    g0_tab = gaia_g_from_r(r_tab - _STAR_EXT_COEFF["r"] * STAR_COLOR_REF_EBV, bp_tab)
    bf_ramp = np.clip(0.035 * (20.5 - g0_tab) / 3.1, 0.0, 0.035)
    scatter = rng.normal(0.0, 0.01, (4, n_tab))
    ext_ref = {b: (_STAR_EXT_COEFF[b] - _STAR_EXT_COEFF["r"]) * STAR_COLOR_REF_EBV for b in "ugiz"}
    g_bin_tab = np.clip(np.digitize(g0_tab, g_edges) - 1, 0, 3)
    c_true = {b: np.array([np.interp(bp_tab[k], knots, locus_tables[b][g_bin_tab[k]]) for k in range(n_tab)]) for b in "ugiz"}
    star_table = {
        "star_r": r_tab,
        "star_ur": c_true["u"] - STAR_COLOR_EXT_TIE["u"] + ext_ref["u"] + bf_ramp + scatter[0],
        "star_gr": c_true["g"] - STAR_COLOR_EXT_TIE["g"] + ext_ref["g"] + bf_ramp + scatter[1],
        "star_ri": -(c_true["i"] - STAR_COLOR_EXT_TIE["i"] + ext_ref["i"] + bf_ramp + 0.012 + scatter[2]),
        "star_rz": -(c_true["z"] - STAR_COLOR_EXT_TIE["z"] + ext_ref["z"] + bf_ramp + scatter[3]),
    }

    # Calibration stars across the bright and faint edges of gaia_zp.G_EDGES land on the locus
    # to within a few mmag, while individual-star scatter is preserved.
    r_test = np.concatenate([np.full(400, 17.7), np.full(400, 19.6)])
    drawn = like_real_stars(r_test, star_table, np.random.default_rng(11))
    cols_in = {"MAG": r_test.astype("f4"), **{f"MAG_{b}": drawn[b].astype("f4") for b in "ugiz"}}
    aligned = _apply_star_dust_and_bprp(cols_in, np.zeros_like(r_test), abs_b_deg=None, star_table=star_table)

    g_bin_out = np.clip(np.digitize(gaia_g_from_r(r_test, aligned["BP_RP"]), g_edges) - 1, 0, 3)
    for sl in (slice(0, 400), slice(400, 800)):
        bp_out = aligned["BP_RP"][sl]
        gb_sl = g_bin_out[sl]
        for b in "ugiz":
            pred = np.array([np.interp(bp_out[k], knots, locus_tables[b][gb_sl[k]]) for k in range(len(bp_out))])
            resid = (aligned[f"MAG_{b}"][sl] - aligned["MAG"][sl]) - pred
            assert abs(float(np.median(resid))) < 0.006
    assert float(np.std((aligned["MAG_g"][:400] - aligned["MAG"][:400]) - np.interp(aligned["BP_RP"][:400], knots, locus_tables["g"][0]))) > 0.004

    # Tied tables skip pre-tie alignment.
    tied_table = dict(star_table, star_locus_external_tie=np.array(True))
    aligned_tied = _apply_star_dust_and_bprp(cols_in, np.zeros_like(r_test), abs_b_deg=None, star_table=tied_table)
    bright_shift_g = float(np.median(aligned_tied["MAG_g"][:400] - aligned["MAG_g"][:400]))
    assert bright_shift_g > 0.02

    # Galactic latitude shifts MAG_u by exact U_GALB_POLY while leaving g, i, z unchanged at ebv = 0.
    lo_b = _apply_star_dust_and_bprp(cols_in, np.zeros_like(r_test), abs_b_deg=25.0, star_table=star_table)
    hi_b = _apply_star_dust_and_bprp(cols_in, np.zeros_like(r_test), abs_b_deg=65.0, star_table=star_table)
    expected_du = float(np.polyval(u_galb_poly, 25.0) - np.polyval(u_galb_poly, 65.0))
    np.testing.assert_allclose(lo_b["MAG_u"] - hi_b["MAG_u"], expected_du, atol=1e-5)
    for b in "giz":
        np.testing.assert_allclose(lo_b[f"MAG_{b}"], hi_b[f"MAG_{b}"], atol=1e-6)

    # 3D dust disk at ebv = 0.08, |b| = 25 deg: nearby bright M-dwarf receives strictly less reddening
    # than a distant faint M-dwarf or a bright blue star, and B_LN matches colour_term(BP_RP, mag_r=None).
    r_3d = np.array([17.5, 21.0, 17.5], dtype="f4")
    c_3d = {
        "MAG": r_3d,
        "MAG_u": r_3d + np.array([3.6, 3.6, 1.5], dtype="f4"),
        "MAG_g": r_3d + np.array([1.45, 1.45, 0.55], dtype="f4"),
        "MAG_i": r_3d - np.array([1.4, 1.4, 0.2], dtype="f4"),
        "MAG_z": r_3d - np.array([2.0, 2.0, 0.3], dtype="f4"),
    }
    ebv_3d = np.full(3, 0.08)
    out0 = _apply_star_dust_and_bprp(c_3d, np.zeros(3), abs_b_deg=25.0, star_table=tied_table)
    outd = _apply_star_dust_and_bprp(c_3d, ebv_3d, abs_b_deg=25.0, star_table=tied_table)
    dgr = (outd["MAG_g"] - outd["MAG"]) - (out0["MAG_g"] - out0["MAG"])
    dbp = outd["BP_RP"] - out0["BP_RP"]
    assert dgr[0] < dgr[1] and dgr[0] < dgr[2]
    assert dbp[0] < dbp[1] and dbp[0] < dbp[2]
    expected_bln, expected_vdcr, _ = _fake_gaia_moments(outd["BP_RP"], mag_r=None)
    np.testing.assert_allclose(outd["B_LN"], expected_bln, atol=1e-6)
    np.testing.assert_allclose(outd["V_DCR"], expected_vdcr, atol=1e-6)
