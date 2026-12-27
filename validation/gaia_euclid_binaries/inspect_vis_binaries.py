"""Detailed diagnostic of unsaturated Euclid Q1 VIS binaries (18.5 <= G < 21.0) vs Gaia DR3 flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from analyze_gaia_euclid import (
    GAIA_PATH,
    VIS22_PATH,
    VIS245_PATH,
    arcsec_from_chord,
    chord_from_arcsec,
    flux_to_mag,
    narcissus_pair_frac,
    radec_to_xyz,
    riello_c_star,
    riello_sigma_c_star,
)


def main() -> None:
    g_tbl = pq.read_table(GAIA_PATH)
    v22 = pq.read_table(
        VIS22_PATH,
        columns=[
            "object_id", "right_ascension", "declination",
            "flux_detection_total", "flux_vis_sersic", "flux_vis_psf",
            "fwhm", "semimajor_axis", "ellipticity", "position_angle",
            "point_like_prob", "extended_prob", "blended_prob",
            "deblended_flag", "det_quality_flag",
        ],
    )
    v245 = pq.read_table(VIS245_PATH)

    g_ra = g_tbl["ra"].to_numpy().astype(np.float64)
    g_dec = g_tbl["dec"].to_numpy().astype(np.float64)
    g_pmra = np.nan_to_num(g_tbl["pmra"].to_numpy().astype(np.float64))
    g_pmdec = np.nan_to_num(g_tbl["pmdec"].to_numpy().astype(np.float64))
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
    g_nss = np.nan_to_num(g_tbl["non_single_star"].to_numpy().astype(np.float64))
    g_dup = g_tbl["duplicated_source"].to_numpy().astype(bool)
    g_pstar = np.nan_to_num(g_tbl["classprob_dsc_combmod_star"].to_numpy().astype(np.float64))
    g_cstar_sig = riello_c_star(g_bprp, g_ex) / riello_sigma_c_star(g_mag)

    g_xyz = radec_to_xyz(g_ra_ep, g_dec_ep)
    g_tree = cKDTree(g_xyz)
    d_g2, _ = g_tree.query(g_xyz, k=2)
    g_nn_sep = arcsec_from_chord(d_g2[:, 1])

    cut_a = (np.nan_to_num(g_ruwe) > 1.4) | (g_fmp > 2) | (g_nss > 0) | g_dup
    cut_c = (np.nan_to_num(g_ruwe) > 1.2) | (g_fmp > 2) | (g_amp > 0.10) | (g_nss > 0) | g_dup
    cut_fmp = g_fmp > 2
    cut_ruwe = np.nan_to_num(g_ruwe) > 1.4
    cut_cstar = np.isfinite(g_cstar_sig) & (g_cstar_sig > 3.0)
    cut_gpair = g_nn_sep < 1.5

    v22_ra = v22["right_ascension"].to_numpy().astype(np.float64)
    v22_dec = v22["declination"].to_numpy().astype(np.float64)
    v22_pl = v22["point_like_prob"].to_numpy().astype(np.float64)
    v22_fwhm = v22["fwhm"].to_numpy().astype(np.float64)
    v22_e = v22["ellipticity"].to_numpy().astype(np.float64)
    v22_dq = v22["det_quality_flag"].to_numpy().astype(int)
    v22_mag = flux_to_mag(v22["flux_detection_total"].to_numpy())
    v22_xyz = radec_to_xyz(v22_ra, v22_dec)
    v22_tree = cKDTree(v22_xyz)

    v245_ra = v245["right_ascension"].to_numpy().astype(np.float64)
    v245_dec = v245["declination"].to_numpy().astype(np.float64)
    v245_pl = v245["point_like_prob"].to_numpy().astype(np.float64)
    v245_mag = flux_to_mag(v245["flux_detection_total"].to_numpy())
    v245_xyz = radec_to_xyz(v245_ra, v245_dec)
    v245_tree = cKDTree(v245_xyz)

    d_gv22, idx_v22 = v22_tree.query(g_xyz, k=1)
    sep_gv22 = arcsec_from_chord(d_gv22)
    matched = sep_gv22 < 0.5
    m_idx = np.where(matched)[0]
    v_idx = idx_v22[m_idx]

    # 1. Check VIS fwhm & ellipticity vs G mag for clean Gaia stars (RUWE<1.1, fmp=0, amp<0.02, |pm|>3)
    print("=== 1. VIS fwhm & ellipticity vs G mag (clean PM-confirmed Gaia singles) ===")
    clean = (
        (np.nan_to_num(g_ruwe[m_idx], nan=99) < 1.1)
        & (g_fmp[m_idx] == 0)
        & (g_amp[m_idx] < 0.02)
        & (g_pm[m_idx] > 3.0)
        & (v22_dq[v_idx] == 0)
    )
    for mlo, mhi in [(15, 17), (17, 18), (18, 18.5), (18.5, 19), (19, 19.5), (19.5, 20), (20, 20.5), (20.5, 21)]:
        s = clean & (g_mag[m_idx] >= mlo) & (g_mag[m_idx] < mhi)
        if s.sum() < 10:
            continue
        fw = v22_fwhm[v_idx[s]]
        el = v22_e[v_idx[s]]
        print(
            f"  G {mlo:4.1f}-{mhi:4.1f} (N={s.sum():4d}): "
            f"fwhm p50={np.nanmedian(fw):.3f} p95={np.nanpercentile(fw,95):.3f} p99={np.nanpercentile(fw,99):.3f} | "
            f"e p50={np.nanmedian(el):.3f} p95={np.nanpercentile(el,95):.3f} p99={np.nanpercentile(el,99):.3f}"
        )

    # 2. Check VIS fwhm & e for unsaturated stars (18.5 <= G < 20.5, dq==0) split by Gaia flags!
    print("\n=== 2. Unsaturated 18.5 <= G < 20.5 (dq==0, |pm|>3): VIS morphology by Gaia flag ===")
    unsat = (g_mag[m_idx] >= 18.5) & (g_mag[m_idx] < 20.5) & (v22_dq[v_idx] == 0) & (g_pm[m_idx] > 3.0)
    groups = [
        ("Clean (RUWE<1.1, fmp=0, amp<0.02)", unsat & (np.nan_to_num(g_ruwe[m_idx], nan=99) < 1.1) & (g_fmp[m_idx] == 0) & (g_amp[m_idx] < 0.02)),
        ("RUWE>1.4 & fmp==0 (tight orbit)", unsat & cut_ruwe[m_idx] & (g_fmp[m_idx] == 0)),
        ("fmp > 2 (IPD multi-peak)", unsat & cut_fmp[m_idx]),
        ("ipd_amp > 0.10 & fmp<=2", unsat & (g_amp[m_idx] > 0.10) & (g_fmp[m_idx] <= 2)),
        ("Gaia Cut A (all)", unsat & cut_a[m_idx]),
        ("Gaia Cut C (all)", unsat & cut_c[m_idx]),
        ("C* > 3 & not Cut C", unsat & cut_cstar[m_idx] & ~cut_c[m_idx]),
    ]
    for name, mask in groups:
        fw = v22_fwhm[v_idx[mask]]
        el = v22_e[v_idx[mask]]
        pl = v22_pl[v_idx[mask]]
        ext = (fw > 1.50) | (el > 0.25)
        print(
            f"  {name:36s} (N={mask.sum():5d}): "
            f"fwhm p50={np.nanmedian(fw):.3f} p90={np.nanpercentile(fw,90):.3f} | "
            f"e p50={np.nanmedian(el):.3f} p90={np.nanpercentile(el,90):.3f} | "
            f"VIS_ext(fw>1.5|e>0.25)={100*ext.mean():5.1f}% | pl>0.5={100*(pl>0.5).mean():5.1f}%"
        )

    # 3. Reverse direction! Take VIS-extended PM-confirmed stars (18.5 <= G < 21.0, dq==0, |pm|>3)
    #    where VIS fwhm > 1.50 pix (0.15"?) OR e > 0.25 -> how many are caught by Gaia Cut A / Cut C / C* / Gaia<1.5"?
    #    First check neighbors in VIS245 within 2.0" to separate sub-MER binaries from MER-resolved pairs and star-gal blends!
    r20 = chord_from_arcsec(2.0)
    u_all = (g_mag[m_idx] >= 18.5) & (g_mag[m_idx] < 21.0) & (v22_dq[v_idx] == 0) & (g_pm[m_idx] > 3.0)
    u_pos = np.where(u_all)[0]
    nb_lists = v245_tree.query_ball_point(v22_xyz[v_idx[u_pos]], r=r20)
    v245_ids = v245["object_id"].to_numpy()
    v22_ids = v22["object_id"].to_numpy()
    has_star_nb = np.zeros(len(u_pos), dtype=bool)
    has_gal_nb = np.zeros(len(u_pos), dtype=bool)
    min_s_sep = np.full(len(u_pos), np.nan)
    for k, (ui, nbs) in enumerate(zip(u_pos, nb_lists)):
        nbs = np.asarray(nbs, dtype=np.int64)
        if len(nbs) == 0:
            continue
        seps = arcsec_from_chord(np.linalg.norm(v245_xyz[nbs] - v22_xyz[v_idx[ui]], axis=1))
        keep = (seps > 0.08) & (v245_ids[nbs] != v22_ids[v_idx[ui]])
        nbs, seps = nbs[keep], seps[keep]
        if len(nbs) == 0:
            continue
        is_s = v245_pl[nbs] > 0.5
        if np.any(is_s):
            has_star_nb[k] = True
            min_s_sep[k] = seps[is_s].min()
        if np.any(~is_s):
            has_gal_nb[k] = True

    fw_u = v22_fwhm[v_idx[u_pos]]
    el_u = v22_e[v_idx[u_pos]]
    g_u = g_mag[m_idx[u_pos]]
    ca_u = cut_a[m_idx[u_pos]]
    cc_u = cut_c[m_idx[u_pos]]
    fmp_u = cut_fmp[m_idx[u_pos]]
    cs_u = cut_cstar[m_idx[u_pos]]
    gp_u = cut_gpair[m_idx[u_pos]]

    print("\n=== 3. Sub-MER VIS-elongated PM-confirmed stars (18.5<=G<21.0, no VIS245 nb<2\", dq==0, |pm|>3) ===")
    iso = ~has_star_nb & ~has_gal_nb
    for thresh_name, cond in [
        ("fwhm > 1.50 pix (moderate)", iso & (fw_u > 1.50)),
        ("fwhm > 1.70 pix (strong ~0.2-0.4\")", iso & (fw_u > 1.70)),
        ("fwhm > 2.00 pix (very strong ~0.3-0.45\")", iso & (fw_u > 2.00)),
        ("e > 0.25 & fwhm > 1.45 (elongated binary)", iso & (el_u > 0.25) & (fw_u > 1.45)),
        ("e > 0.35 & fwhm > 1.50 (clear 0.25-0.45\" bin)", iso & (el_u > 0.35) & (fw_u > 1.50)),
    ]:
        n_c = int(cond.sum())
        pct = 100.0 * n_c / len(u_pos)
        print(
            f"  {thresh_name:44s}: N={n_c:4d} ({pct:5.2f}%) | "
            f"CutA={100*ca_u[cond].mean():5.1f}% | fmp>2={100*fmp_u[cond].mean():5.1f}% | "
            f"CutC={100*cc_u[cond].mean():5.1f}% | C*>3={100*cs_u[cond].mean():5.1f}% | "
            f"A|G<1.5={100*(ca_u[cond]|gp_u[cond]).mean():5.1f}%"
        )

    print("\n=== 4. By G magnitude: clear sub-MER binaries (iso & fwhm>1.70 or (e>0.35 & fwhm>1.50)) ===")
    clear_sub = iso & ((fw_u > 1.70) | ((el_u > 0.35) & (fw_u > 1.50)))
    for mlo, mhi in [(18.5, 19.5), (19.5, 20.0), (20.0, 20.5), (20.5, 21.0)]:
        in_m = (g_u >= mlo) & (g_u < mhi)
        in_b = in_m & clear_sub
        print(
            f"  G {mlo:4.1f}-{mhi:4.1f}: N_stars={in_m.sum():5d}, N_subbin={in_b.sum():3d} ({100*in_b.sum()/max(in_m.sum(),1):4.2f}%) | "
            f"AllCutA={100*ca_u[in_m].mean():4.2f}% | SubBin CutA={100*ca_u[in_b].mean():5.1f}% | "
            f"CutC={100*cc_u[in_b].mean():5.1f}% | C*>3={100*cs_u[in_b].mean():5.1f}%"
        )


if __name__ == "__main__":
    main()
