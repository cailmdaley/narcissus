"""Unit tests for validation/default_shear_bias/score.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

VAL_DIR = Path(__file__).resolve().parents[1] / "validation" / "default_shear_bias"
if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))

sp_validation = pytest.importorskip("sp_validation")
from sp_validation import response  # noqa: E402
import score as S  # noqa: E402


def _make_sums(g_vals, R_diag_by_sim, n_cells_per_pair=4, n_pairs=5):
    """Build synthetic 4-sim Sums with known per-pair ellipticities and responses.

    g_vals: array (n_pairs, 4, 2) of mean no-shear shapes per (pair, sim, comp)
    R_diag_by_sim: array (4, 2) of diagonal response R_11, R_22 per sim
    """
    edges = (np.array([7.0, 500.0]), np.array([0.2, 9.0]))
    step = 0.01
    n_groups = n_pairs * n_cells_per_pair
    labels = np.arange(n_groups)
    sims = {}
    for si, sh in enumerate(S.SHEARS):
        arrays = response._empty(n_groups, 1)
        arrays["count"][:, :, 0] = 100
        arrays["weight"][:, :, 0] = 100.0
        for p in range(n_pairs):
            sl = slice(p * n_cells_per_pair, (p + 1) * n_cells_per_pair)
            for comp in range(2):
                e0 = g_vals[p, si, comp]
                arrays["ns_e"][:, comp, sl, 0] = 100.0 * e0
                arrays["own_e"][0, comp, sl, 0] = 100.0 * e0
            # Set sheared branch own_e to match R_diag_by_sim[si]
            r11, r22 = R_diag_by_sim[si]
            arrays["own_e"][1, 0, sl, 0] = 100.0 * (g_vals[p, si, 0] + step * r11)
            arrays["own_e"][2, 0, sl, 0] = 100.0 * (g_vals[p, si, 0] - step * r11)
            arrays["own_e"][1, 1, sl, 0] = 100.0 * g_vals[p, si, 1]
            arrays["own_e"][2, 1, sl, 0] = 100.0 * g_vals[p, si, 1]
            arrays["own_e"][3, 1, sl, 0] = 100.0 * (g_vals[p, si, 1] + step * r22)
            arrays["own_e"][4, 1, sl, 0] = 100.0 * (g_vals[p, si, 1] - step * r22)
            arrays["own_e"][3, 0, sl, 0] = 100.0 * g_vals[p, si, 0]
            arrays["own_e"][4, 0, sl, 0] = 100.0 * g_vals[p, si, 0]
        sims[sh] = response.Sums(arrays, edges, labels=labels, step=step)
    return sims, response.unit_table(edges)


def test_in_tile_borders_and_wrap():
    # High-Dec neighboring tiles (pair 02: Dec = 58.5)
    dec0 = 58.5
    cosd = np.cos(np.radians(dec0))
    c0 = (151.0 / (2 * cosd), dec0)
    c1 = (152.0 / (2 * cosd), dec0)
    mid_ra = 0.5 * (c0[0] + c1[0])

    # Outer West strip (31" = 0.0086 deg outside -0.25 deg) must be cut
    ra_west_out = c0[0] - (0.25 + 31.0 / 3600.0) / cosd
    ra_east_out = c1[0] + (0.25 + 31.0 / 3600.0) / cosd
    assert not S.in_tile(ra_west_out, dec0, c0)
    assert not S.in_tile(ra_east_out, dec0, c1)

    # Seam between neighbors: zero overlap, zero gap across the full Dec range
    decs = np.linspace(dec0 - 0.249, dec0 + 0.249, 50)
    eps = 1e-6 / cosd
    assert np.all(S.in_tile(np.full_like(decs, mid_ra - eps), decs, c0))
    assert not np.any(S.in_tile(np.full_like(decs, mid_ra - eps), decs, c1))
    assert not np.any(S.in_tile(np.full_like(decs, mid_ra + eps), decs, c0))
    assert np.all(S.in_tile(np.full_like(decs, mid_ra + eps), decs, c1))

    # Dateline wrap around RA = 0 / 360
    c_zero = (0.0, 45.0)
    assert S.in_tile(359.9, 45.0, c_zero)
    assert S.in_tile(0.1, 45.0, c_zero)
    assert not S.in_tile(359.0, 45.0, c_zero)
    assert not S.in_tile(1.0, 45.0, c_zero)


def test_snr_r_prefers_r_band_and_keeps_above_500():
    rows_rz = {
        "NGMIX_SNR_NOSHEAR": np.array([12.0, 620.0]),
        "NGMIX_SNR_R_NOSHEAR": np.array([8.5, 410.0]),
    }
    np.testing.assert_array_equal(S.snr_r(rows_rz, "NOSHEAR"), [8.5, 410.0])

    rows_r = {"NGMIX_SNR_NOSHEAR": np.array([8.5, 410.0])}
    np.testing.assert_array_equal(S.snr_r(rows_r, "NOSHEAR"), [8.5, 410.0])


def test_numbers_prints_both_responses_and_matches_m():
    # Along-shear response smaller than across-shear response, mimicking score weights
    R_along, R_ac_raw = 0.950, 0.980
    R_diag = np.array([
        [R_along, R_ac_raw],   # 1p2z
        [R_along, R_ac_raw],   # 1m2z
        [R_ac_raw, R_along],   # 1z2p
        [R_ac_raw, R_along],   # 1z2m
    ])
    R_ac = R_ac_raw / (1 + S.G**2)
    m_true = 0.004
    g_vals = np.zeros((4, 4, 2))
    g_vals[:, 0, 0] = +(1 + m_true) * S.G * R_ac
    g_vals[:, 1, 0] = -(1 + m_true) * S.G * R_ac
    g_vals[:, 2, 1] = +(1 + m_true) * S.G * R_ac
    g_vals[:, 3, 1] = -(1 + m_true) * S.G * R_ac

    sums, table = _make_sums(g_vals, R_diag, n_cells_per_pair=2, n_pairs=4)
    out = S.numbers([sums[s].total() for s in S.SHEARS], None, table)

    assert np.isclose(out["m"], m_true, atol=1e-12)
    assert np.isclose(out["response, across"], R_ac, atol=1e-12)
    assert np.isclose(out["response, 4-sim mean"], 0.5 * (R_along + R_ac_raw), atol=1e-12)
    assert out["m, one response"] > out["m"]


def test_pair_jackknife_recovers_pair_scatter_and_handles_single_pair():
    n_pairs, n_cells = 10, 6
    R_diag = np.full((4, 2), 1.0 + S.G**2)  # so R_across == 1.0
    m_pairs = np.array([-10, -4, +2, +8, -6, +12, +1, -3, +7, +5], dtype=float) * 1e-3
    g_vals = np.zeros((n_pairs, 4, 2))
    for p, mp in enumerate(m_pairs):
        g_vals[p, 0, 0] = +(1 + mp) * S.G
        g_vals[p, 1, 0] = -(1 + mp) * S.G
        g_vals[p, 2, 1] = +(1 + mp) * S.G
        g_vals[p, 3, 1] = -(1 + mp) * S.G

    sums, table = _make_sums(g_vals, R_diag, n_cells_per_pair=n_cells, n_pairs=n_pairs)
    pair_cells = [np.arange(p * n_cells, (p + 1) * n_cells) for p in range(n_pairs)]
    (full_c, dc, uc), (full_p, dp, up) = S.score_with_pairs(sums, None, table, pair_cells)

    assert np.isclose(full_c["m"], m_pairs.mean(), atol=1e-12)
    assert np.isclose(full_p["m"], m_pairs.mean(), atol=1e-12)
    expected_sem = m_pairs.std(ddof=1) / np.sqrt(n_pairs)
    pair_err = S.error(dp, up)[0]
    cell_err = S.error(dc, uc)[0]
    assert np.isclose(pair_err, expected_sem, rtol=1e-10)
    # Within each pair all cells are identical, so cell JK understates pair scatter by sqrt(n_cells)
    assert cell_err < pair_err * 0.6

    # Relative uncertainty on 10-pair scatter is ~23.6%
    assert np.isclose(S.pair_error_uncertainty(10), 1 / np.sqrt(18), rtol=1e-12)
    assert np.isnan(S.pair_error_uncertainty(1))

    # Single-pair scoring must return NaN pair error cleanly without raising
    sums1, table1 = _make_sums(g_vals[:1], R_diag, n_cells_per_pair=4, n_pairs=1)
    (_, dc1, uc1), (_, dp1, up1) = S.score_with_pairs(sums1, None, table1, [np.arange(4)])
    assert np.isfinite(S.error(dc1, uc1)[0])
    assert np.isnan(S.error(dp1, up1)[0])


def test_snr_cut_weightings_and_average_m_cuts():
    assert len(S.SNR_CUT_FACTORS) == 13
    assert S.SNR_CUT_FACTORS[0] == 0.94
    assert 1.0 in S.SNR_CUT_FACTORS
    assert S.SNR_CUT_FACTORS[-1] == 1.06

    wts = S.snr_cut_weightings(z=True)
    assert len(wts) == 36  # 12 off-center factors x 3 weightings (survey r, plain S/N>10, survey r+z)
    assert (S.SURVEY, 1.0) not in wts
    assert (S.PLAIN_NAME, 1.0) not in wts
    base_min = S.SELECTION["metacal"]["gal_snr_min"]
    assert np.isclose(wts[S.SURVEY, 0.94][0].cuts.snr_min, base_min * 0.94)
    assert np.isclose(wts[S.BOTH, 1.06][0].cuts.snr_min, base_min * 1.06)
    plain_w, plain_t = wts[S.PLAIN_NAME, 0.94]
    assert np.isclose(plain_w.cuts.snr_min, 9.4)
    assert np.all(plain_t.w == 1.0)
    assert plain_t.snr == plain_w.cuts.snr

    # Synthetic 13-cut jackknife replicates: run A and run B differ by a constant +2e-3 plus zero-mean cut jitter
    n_pairs, n_cells = 5, 10
    rng = np.random.default_rng(7)
    base_dp = rng.normal(0.0, 2e-3, n_pairs)
    base_dc = rng.normal(0.0, 3e-3, n_cells)
    cut_offsets_a = np.linspace(-3e-3, +3e-3, 13)
    cut_offsets_b = -cut_offsets_a
    by_run = [{}, {}]
    for idx, f in enumerate(S.SNR_CUT_FACTORS):
        ma = 1e-3 + cut_offsets_a[idx]
        mb = -1e-3 + cut_offsets_b[idx]
        dp_a = np.column_stack([base_dp + ma, np.zeros(n_pairs)])
        dc_a = np.column_stack([base_dc + ma, np.zeros(n_cells)])
        dp_b = np.column_stack([base_dp + mb, np.zeros(n_pairs)])
        dc_b = np.column_stack([base_dc + mb, np.zeros(n_cells)])
        by_run[0][f] = (({"m": ma, "c1": 0.0}, dc_a, np.ones(n_cells, bool)), ({"m": ma, "c1": 0.0}, dp_a, np.ones(n_pairs, bool)))
        by_run[1][f] = (({"m": mb, "c1": 0.0}, dc_b, np.ones(n_cells, bool)), ({"m": mb, "c1": 0.0}, dp_b, np.ones(n_pairs, bool)))

    cols = S.average_m_cuts(by_run)
    assert len(cols) == 3
    (va, epa, eca), (vb, epb, ecb), (vd, epd, ecd) = cols
    assert np.isclose(va, +1e-3, atol=1e-12)
    assert np.isclose(vb, -1e-3, atol=1e-12)
    assert np.isclose(vd, +2e-3, atol=1e-12)
    # Identical per-pair / per-cell baseline cancels exactly in paired difference
    assert np.isclose(epd, 0.0, atol=1e-12)
    assert np.isclose(ecd, 0.0, atol=1e-12)
    assert np.isclose(epa, S._error_1d(base_dp, np.ones(n_pairs, bool)), rtol=1e-12)
    assert np.isclose(eca, S._error_1d(base_dc, np.ones(n_cells, bool)), rtol=1e-12)
    assert np.isclose(epb, epa, rtol=1e-12)
    assert np.isclose(ecb, eca, rtol=1e-12)
