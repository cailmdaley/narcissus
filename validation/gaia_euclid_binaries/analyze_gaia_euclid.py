"""Cross-match Gaia DR3 with Euclid Q1 EDF-N (0.16" VIS) to measure real-sky binary stars vs star-galaxy blends.

Directly tests:
1. Real-sky close binary star separation & flux-ratio distribution in EDF-N (|b| ~ +30 deg)
   against Narcissus 726e67d (`split_into_pairs`: 3.9% in 0.15-3.0", slope -0.4, dmag <= 3).
2. Gaia DR3 binary veto efficiency (UNIONS Cut A, Cut C, Riello+21 C* excess, Gaia <1.5" pair)
   on four real-sky star populations: clean singles, sub-MER VIS-elongated binaries (0.15-0.38"),
   VIS-resolved close double stars (0.3-1.5"), and <2" star-galaxy blends, across G = 16-21 and
   VIS = 21-22 (beyond Gaia).
3. Proper-motion-confirmed star control (|pm| > 3 mas/yr) and Dec+60" shifted-sky null check.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

GAIA_PATH = Path("/Users/cm280186/data/public/gaia/dr3/edfn_gaia_dr3.parquet")
VIS22_PATH = Path("/Users/cm280186/data/public/euclid/q1/q1_edfn_vis22_morph.parquet")
VIS245_PATH = Path("/Users/cm280186/data/public/euclid/q1/q1_edfn_vis245_pos.parquet")
MER_PATH = Path("/Users/cm280186/data/public/euclid/q1/edfn_mer_morph.parquet")

# Narcissus 726e67d parameters (src/narcissus/images/five_band/truth.py & stars.py)
PAIR_RATE = 0.0035
PAIR_SLOPE = -0.4
PAIR_SEPARATIONS = (0.15, 3.0)
PAIR_MAX_DMAG = 3.0


def narcissus_pair_frac(d_lo: float, d_hi: float, dmag_max: float = PAIR_MAX_DMAG) -> float:
    near, far = np.power((d_lo, d_hi), PAIR_SLOPE)
    return float(PAIR_RATE * dmag_max * (far - near) / PAIR_SLOPE)


def riello_c_star(bp_rp: np.ndarray, excess: np.ndarray) -> np.ndarray:
    """Riello et al. (2021) corrected BP/RP flux excess factor C*."""
    c = np.asarray(bp_rp, dtype=np.float64)
    ex = np.asarray(excess, dtype=np.float64)
    poly = np.full_like(c, np.nan)
    m1 = np.isfinite(c) & (c < 0.5)
    m2 = np.isfinite(c) & (c >= 0.5) & (c < 4.0)
    m3 = np.isfinite(c) & (c >= 4.0)
    poly[m1] = 1.154360 + 0.033772 * c[m1] + 0.032277 * c[m1] ** 2
    poly[m2] = 1.162004 + 0.011464 * c[m2] + 0.049255 * c[m2] ** 2 - 0.005879 * c[m2] ** 3
    poly[m3] = 1.057572 + 0.140537 * c[m3]
    return ex - poly


def riello_sigma_c_star(g_mag: np.ndarray) -> np.ndarray:
    """Riello et al. (2021) 1-sigma scatter of C*(G)."""
    return 0.0059898 + 8.817481e-12 * np.asarray(g_mag, dtype=np.float64) ** 7.618399


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def chord_from_arcsec(arcsec: float) -> float:
    return 2.0 * np.sin(np.radians(arcsec / 3600.0) / 2.0)


def arcsec_from_chord(chord: np.ndarray) -> np.ndarray:
    return np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))) * 3600.0


def flux_to_mag(flux_ujy: np.ndarray) -> np.ndarray:
    f = np.asarray(flux_ujy, dtype=np.float64)
    out = np.full_like(f, np.nan)
    ok = np.isfinite(f) & (f > 0)
    out[ok] = 23.9 - 2.5 * np.log10(f[ok])
    return out


def main() -> None:
    print("Loading catalogues...")
    g_tbl = pq.read_table(GAIA_PATH)
    v22 = pq.read_table(
        VIS22_PATH,
        columns=[
            "object_id", "right_ascension", "declination",
            "flux_detection_total", "flux_vis_sersic", "flux_vis_psf",
            "fwhm", "semimajor_axis", "ellipticity", "position_angle",
            "point_like_prob", "point_like_flag", "extended_prob",
            "blended_prob", "deblended_flag", "det_quality_flag",
        ],
    )
    v245 = pq.read_table(VIS245_PATH)

    # Convert to numpy
    g_ra = g_tbl["ra"].to_numpy().astype(np.float64)
    g_dec = g_tbl["dec"].to_numpy().astype(np.float64)
    g_pmra = np.nan_to_num(g_tbl["pmra"].to_numpy().astype(np.float64))
    g_pmdec = np.nan_to_num(g_tbl["pmdec"].to_numpy().astype(np.float64))
    # Propagate Gaia J2016.0 -> Euclid Q1 epoch ~2024.3 (dt = 8.3 yr)
    dt_yr = 8.3
    g_dec_ep = g_dec + g_pmdec * dt_yr / 3.6e6
    g_ra_ep = g_ra + g_pmra * dt_yr / 3.6e6 / np.cos(np.radians(g_dec))
    g_pm = np.hypot(g_pmra, g_pmdec)

    g_mag = g_tbl["phot_g_mean_mag"].to_numpy().astype(np.float64)
    g_bprp = g_tbl["bp_rp"].to_numpy().astype(np.float64)
    g_ex = g_tbl["phot_bp_rp_excess_factor"].to_numpy().astype(np.float64)
    g_ruwe = g_tbl["ruwe"].to_numpy().astype(np.float64)
    g_fmp = np.nan_to_num(g_tbl["ipd_frac_multi_peak"].to_numpy().astype(np.float64))
    g_amp = np.nan_to_num(g_tbl["ipd_gof_harmonic_amplitude"].to_numpy().astype(np.float64))
    g_aen_sig = np.nan_to_num(g_tbl["astrometric_excess_noise_sig"].to_numpy().astype(np.float64))
    g_nss = np.nan_to_num(g_tbl["non_single_star"].to_numpy().astype(np.float64))
    g_dup = g_tbl["duplicated_source"].to_numpy().astype(bool)
    g_pstar = np.nan_to_num(g_tbl["classprob_dsc_combmod_star"].to_numpy().astype(np.float64))
    g_cstar = riello_c_star(g_bprp, g_ex)
    g_cstar_sig = g_cstar / riello_sigma_c_star(g_mag)

    # Gaia internal nearest neighbor (within 1.5" and 4.0")
    g_xyz = radec_to_xyz(g_ra_ep, g_dec_ep)
    g_tree = cKDTree(g_xyz)
    dists_g2, _ = g_tree.query(g_xyz, k=2)
    g_nn_sep = arcsec_from_chord(dists_g2[:, 1])

    # UNIONS Gaia cuts
    cut_a = (np.nan_to_num(g_ruwe) > 1.4) | (g_fmp > 2) | (g_nss > 0) | g_dup
    cut_c = (np.nan_to_num(g_ruwe) > 1.2) | (g_fmp > 2) | (g_amp > 0.10) | (g_nss > 0) | g_dup
    cut_cstar = np.isfinite(g_cstar_sig) & (g_cstar_sig > 3.0)
    cut_gaia_pair15 = g_nn_sep < 1.5

    v22_ra = v22["right_ascension"].to_numpy().astype(np.float64)
    v22_dec = v22["declination"].to_numpy().astype(np.float64)
    v22_pl = v22["point_like_prob"].to_numpy().astype(np.float64)
    v22_fwhm = v22["fwhm"].to_numpy().astype(np.float64)
    v22_a = v22["semimajor_axis"].to_numpy().astype(np.float64)
    v22_e = v22["ellipticity"].to_numpy().astype(np.float64)
    v22_bl = v22["blended_prob"].to_numpy().astype(np.float64)
    v22_deb = v22["deblended_flag"].to_numpy().astype(int)
    v22_dq = v22["det_quality_flag"].to_numpy().astype(int)
    v22_fdet = v22["flux_detection_total"].to_numpy().astype(np.float64)
    v22_fpsf = v22["flux_vis_psf"].to_numpy().astype(np.float64)
    v22_fser = v22["flux_vis_sersic"].to_numpy().astype(np.float64)
    v22_mag = flux_to_mag(v22_fdet)
    # Check units of fwhm and semimajor_axis!
    print(
        f"VIS22 star (pl>0.9) median fwhm={np.nanmedian(v22_fwhm[v22_pl > 0.9]):.4f}, "
        f"semimajor_axis={np.nanmedian(v22_a[v22_pl > 0.9]):.4f}, "
        f"ellipticity={np.nanmedian(v22_e[v22_pl > 0.9]):.4f}, "
        f"mag range={np.nanpercentile(v22_mag[v22_pl > 0.9], [1, 50, 99])}"
    )

    v245_ra = v245["right_ascension"].to_numpy().astype(np.float64)
    v245_dec = v245["declination"].to_numpy().astype(np.float64)
    v245_pl = v245["point_like_prob"].to_numpy().astype(np.float64)
    v245_fdet = v245["flux_detection_total"].to_numpy().astype(np.float64)
    v245_mag = flux_to_mag(v245_fdet)

    # Build KDTree on VIS22 and VIS245
    v22_xyz = radec_to_xyz(v22_ra, v22_dec)
    v22_tree = cKDTree(v22_xyz)
    v245_xyz = radec_to_xyz(v245_ra, v245_dec)
    v245_tree = cKDTree(v245_xyz)

    # Restrict to stars well inside EDF-N footprint (use VIS22 star-like sources matched to Gaia within 0.5")
    d_gv22, idx_v22 = v22_tree.query(g_xyz, k=1)
    sep_gv22 = arcsec_from_chord(d_gv22)
    # Also check how many Gaia sources are inside the Euclid footprint (any VIS245 source within 20")
    d_gv245_foot, _ = v245_tree.query(g_xyz, k=1)
    in_foot = arcsec_from_chord(d_gv245_foot) < 20.0
    matched = in_foot & (sep_gv22 < 0.5)
    print(f"Gaia rows: {len(g_ra)}, in EDF-N footprint: {in_foot.sum()}, matched to VIS22 (<0.5\"): {matched.sum()}")
    print(f"Match sep percentiles (arcsec): {np.percentile(sep_gv22[matched], [50, 90, 99])}")

    # Inspect VIS22 morphology of Gaia-matched clean stars (RUWE < 1.1, fmp=0, amp<0.02, G 17-19, |pm|>3)
    m_idx = np.where(matched)[0]
    v_idx = idx_v22[m_idx]
    clean_bright = (
        (g_mag[m_idx] >= 17.0) & (g_mag[m_idx] < 19.0)
        & (np.nan_to_num(g_ruwe[m_idx], nan=99) < 1.1)
        & (g_fmp[m_idx] == 0)
        & (g_amp[m_idx] < 0.02)
        & (g_pm[m_idx] > 3.0)
        & (v22_pl[v_idx] > 0.8)
    )
    fwhm_med = np.nanmedian(v22_fwhm[v_idx[clean_bright]])
    fwhm_p95 = np.nanpercentile(v22_fwhm[v_idx[clean_bright]], 95)
    fwhm_p99 = np.nanpercentile(v22_fwhm[v_idx[clean_bright]], 99)
    e_med = np.nanmedian(v22_e[v_idx[clean_bright]])
    e_p95 = np.nanpercentile(v22_e[v_idx[clean_bright]], 95)
    e_p99 = np.nanpercentile(v22_e[v_idx[clean_bright]], 99)
    print(
        f"Clean PM-confirmed bright Gaia stars (N={clean_bright.sum()}): "
        f"VIS fwhm med={fwhm_med:.4f} p95={fwhm_p95:.4f} p99={fwhm_p99:.4f}; "
        f"VIS e med={e_med:.4f} p95={e_p95:.4f} p99={e_p99:.4f}"
    )

    # For EVERY VIS22 star (point_like_prob > 0.5, plus all Gaia-matched sources), find ALL neighbors in VIS245 within 3.5"
    # First, query VIS245 around Gaia-matched VIS22 positions
    r35 = chord_from_arcsec(3.5)
    # Also do a shifted-sky null (+60" Dec) for chance-alignment rate
    g_xyz_null = radec_to_xyz(g_ra_ep[m_idx], g_dec_ep[m_idx] + 60.0 / 3600.0)

    def summarize_neighbors(query_xyz: np.ndarray, primary_mag: np.ndarray, primary_id: np.ndarray | None = None):
        nb_lists = v245_tree.query_ball_point(query_xyz, r=r35)
        n = len(query_xyz)
        min_star_sep = np.full(n, np.nan)
        min_star_dmag = np.full(n, np.nan)
        min_star_sep_d3 = np.full(n, np.nan)  # dmag <= 3.0 (Narcissus PAIR_MAX_DMAG)
        min_gal_sep = np.full(n, np.nan)
        min_gal_dmag = np.full(n, np.nan)
        min_any_sep = np.full(n, np.nan)
        for i, nbs in enumerate(nb_lists):
            if not nbs:
                continue
            nbs = np.asarray(nbs, dtype=np.int64)
            # Exclude self (sep < 0.08" or same object_id)
            chords = np.linalg.norm(v245_xyz[nbs] - query_xyz[i], axis=1)
            seps = arcsec_from_chord(chords)
            keep = seps > 0.08
            if primary_id is not None:
                keep &= v245["object_id"].to_numpy()[nbs] != primary_id[i]
            nbs = nbs[keep]
            seps = seps[keep]
            if len(nbs) == 0:
                continue
            dmags = v245_mag[nbs] - primary_mag[i]
            is_star = v245_pl[nbs] > 0.5
            min_any_sep[i] = seps.min()
            if np.any(is_star):
                s_seps = seps[is_star]
                s_dmags = dmags[is_star]
                j = int(np.argmin(s_seps))
                min_star_sep[i] = s_seps[j]
                min_star_dmag[i] = s_dmags[j]
                ok3 = np.isfinite(s_dmags) & (s_dmags <= 3.0) & (s_dmags >= -1.0)
                if np.any(ok3):
                    min_star_sep_d3[i] = s_seps[ok3].min()
            if np.any(~is_star):
                g_seps = seps[~is_star]
                g_dmags = dmags[~is_star]
                j = int(np.argmin(g_seps))
                min_gal_sep[i] = g_seps[j]
                min_gal_dmag[i] = g_dmags[j]
        return dict(
            min_star_sep=min_star_sep,
            min_star_dmag=min_star_dmag,
            min_star_sep_d3=min_star_sep_d3,
            min_gal_sep=min_gal_sep,
            min_gal_dmag=min_gal_dmag,
            min_any_sep=min_any_sep,
        )

    print("Querying VIS245 neighbors for Gaia-matched sources (and +60\" null)...")
    nb_real = summarize_neighbors(v22_xyz[v_idx], v22_mag[v_idx], v22["object_id"].to_numpy()[v_idx])
    nb_null = summarize_neighbors(g_xyz_null, v22_mag[v_idx], None)

    # Filter to genuine stars: either VIS point_like_prob > 0.5 OR Gaia PM-confirmed (|pm|>3 mas/yr) OR Gaia p_star > 0.5
    # Wait: let's check both (a) Gaia G 16-20.5 with p_star > 0.5 (all Gaia stars) and (b) PM-confirmed |pm| > 3 mas/yr!
    for label, sel in [
        ("All Gaia G<20.5 (p_star>0.5)", (g_mag[m_idx] >= 16.0) & (g_mag[m_idx] < 20.5) & (g_pstar[m_idx] > 0.5)),
        ("PM-confirmed G<20.5 (|pm|>3)", (g_mag[m_idx] >= 16.0) & (g_mag[m_idx] < 20.5) & (g_pm[m_idx] > 3.0)),
    ]:
        N = int(sel.sum())
        print(f"\n=== {label} (N={N}) ===")
        # Sub-MER VIS-elongated (no VIS245 neighbor < 1.5", but VIS fwhm > fwhm_p99 or e > e_p99)
        no_nb15 = ~(nb_real["min_any_sep"] < 1.5)
        sub_mer_bin = sel & no_nb15 & ((v22_fwhm[v_idx] > fwhm_p99) | (v22_e[v_idx] > e_p99))
        # Check tighter threshold: fwhm > 1.25 * fwhm_med or e > 0.20 (clear binary!)
        sub_mer_strong = sel & no_nb15 & ((v22_fwhm[v_idx] > 1.25 * fwhm_med) | (v22_e[v_idx] > 0.20))
        print(
            f"  Sub-MER VIS-extended (no nb<1.5\", fwhm>p99 or e>p99): {sub_mer_bin.sum()} ({100*sub_mer_bin.mean()/sel.mean():.2f}%), "
            f"Cut A={100*cut_a[m_idx[sub_mer_bin]].mean():.1f}%, Cut C={100*cut_c[m_idx[sub_mer_bin]].mean():.1f}%, "
            f"C*>3={100*cut_cstar[m_idx[sub_mer_bin]].mean():.1f}%"
        )
        print(
            f"  Sub-MER VIS-strong   (no nb<1.5\", fwhm>1.25x or e>0.20): {sub_mer_strong.sum()} ({100*sub_mer_strong.mean()/sel.mean():.2f}%), "
            f"Cut A={100*cut_a[m_idx[sub_mer_strong]].mean():.1f}%, Cut C={100*cut_c[m_idx[sub_mer_strong]].mean():.1f}%, "
            f"C*>3={100*cut_cstar[m_idx[sub_mer_strong]].mean():.1f}%"
        )
        # Resolved VIS star-star pairs in separation bins (dmag <= 3.0 vs Narcissus!)
        bins = [(0.15, 0.40), (0.40, 0.60), (0.60, 1.00), (1.00, 1.50), (1.50, 3.00)]
        print("  Sep bin     | Real(d<=3) | Null(d<=3) | Excess% | Narc726% | CutA% | CutC% | C*>3% | Gaia<1.5\"%")
        tot_exc = 0.0
        for lo, hi in bins:
            in_b = sel & (nb_real["min_star_sep_d3"] >= lo) & (nb_real["min_star_sep_d3"] < hi)
            in_n = sel & (nb_null["min_star_sep_d3"] >= lo) & (nb_null["min_star_sep_d3"] < hi)
            r_pct = 100.0 * in_b.sum() / N
            n_pct = 100.0 * in_n.sum() / N
            exc = r_pct - n_pct
            tot_exc += exc
            narc = 100.0 * narcissus_pair_frac(lo, hi)
            ca = 100.0 * cut_a[m_idx[in_b]].mean() if in_b.sum() else np.nan
            cc = 100.0 * cut_c[m_idx[in_b]].mean() if in_b.sum() else np.nan
            cs = 100.0 * cut_cstar[m_idx[in_b]].mean() if in_b.sum() else np.nan
            gp = 100.0 * cut_gaia_pair15[m_idx[in_b]].mean() if in_b.sum() else np.nan
            print(f"  {lo:4.2f}-{hi:4.2f}\"  | {r_pct:9.3f}% | {n_pct:9.3f}% | {exc:6.3f}% | {narc:7.3f}% | {ca:5.1f} | {cc:5.1f} | {cs:5.1f} | {gp:8.1f}")
        print(f"  Total VIS-resolved excess 0.15-3.0\" (dmag<=3): {tot_exc:.3f}% (Narcissus 726e67d: {100*narcissus_pair_frac(0.15, 3.0):.3f}%)")

        # Star-galaxy blends (<2.0")
        sg_blend = sel & (nb_real["min_gal_sep"] < 2.0) & ~(nb_real["min_star_sep"] < 1.5)
        sg_null = sel & (nb_null["min_gal_sep"] < 2.0)
        print(
            f"  <2\" star-galaxy blends: {sg_blend.sum()} ({100*sg_blend.sum()/N:.2f}%, null {100*sg_null.sum()/N:.2f}%), "
            f"Cut A={100*cut_a[m_idx[sg_blend]].mean():.1f}%, Cut C={100*cut_c[m_idx[sg_blend]].mean():.1f}%, "
            f"C*>3={100*cut_cstar[m_idx[sg_blend]].mean():.1f}%"
        )
        # Clean singles (no nb < 2.0", fwhm <= p95, e <= p95)
        sing = sel & ~(nb_real["min_any_sep"] < 2.0) & (v22_fwhm[v_idx] <= fwhm_p95) & (v22_e[v_idx] <= e_p95)
        print(
            f"  Clean singles: {sing.sum()} ({100*sing.sum()/N:.2f}%), "
            f"Cut A={100*cut_a[m_idx[sing]].mean():.1f}%, Cut C={100*cut_c[m_idx[sing]].mean():.1f}%, "
            f"C*>3={100*cut_cstar[m_idx[sing]].mean():.1f}%"
        )

    # Magnitude dependence of Gaia veto efficiency on VIS-confirmed close binaries (sub-MER strong + 0.15-0.60" pairs)!
    print("\n=== Magnitude dependence of Gaia veto on VIS-confirmed binaries (0.15-0.60\" + sub-MER strong) ===")
    mag_bins = [(16.0, 18.0), (18.0, 19.0), (19.0, 20.0), (20.0, 20.5), (20.5, 21.0)]
    base_star = g_pstar[m_idx] > 0.5
    is_vis_bin_close = (
        ((nb_real["min_star_sep_d3"] >= 0.15) & (nb_real["min_star_sep_d3"] < 0.60))
        | (~(nb_real["min_any_sep"] < 1.5) & ((v22_fwhm[v_idx] > 1.25 * fwhm_med) | (v22_e[v_idx] > 0.20)))
    )
    print("  G bin      | N_stars | N_bin | Bin%  | AllCutA% | BinCutA% | BinCutC% | Bin(A|G<1.5)% | BinC*>3%")
    for mlo, mhi in mag_bins:
        in_m = base_star & (g_mag[m_idx] >= mlo) & (g_mag[m_idx] < mhi)
        in_b = in_m & is_vis_bin_close
        n_s, n_b = int(in_m.sum()), int(in_b.sum())
        all_ca = 100.0 * cut_a[m_idx[in_m]].mean() if n_s else np.nan
        b_ca = 100.0 * cut_a[m_idx[in_b]].mean() if n_b else np.nan
        b_cc = 100.0 * cut_c[m_idx[in_b]].mean() if n_b else np.nan
        b_ag = 100.0 * (cut_a[m_idx[in_b]] | cut_gaia_pair15[m_idx[in_b]]).mean() if n_b else np.nan
        b_cs = 100.0 * cut_cstar[m_idx[in_b]].mean() if n_b else np.nan
        print(f"  {mlo:4.1f}-{mhi:4.1f}  | {n_s:7d} | {n_b:5d} | {100*n_b/max(n_s,1):5.2f} | {all_ca:8.2f} | {b_ca:8.1f} | {b_cc:8.1f} | {b_ag:13.1f} | {b_cs:8.1f}")


if __name__ == "__main__":
    main()
