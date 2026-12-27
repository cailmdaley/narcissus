"""Measure real-sky binary star rates, separation distribution, and Gaia DR3 veto efficiency in Euclid Q1 EDF-N."""

from __future__ import annotations

import json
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

OUT_JSON = Path("/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/validation/results/gaia_euclid_binaries_catalog.json")


def main() -> None:
    g_tbl = pq.read_table(GAIA_PATH)
    v22 = pq.read_table(
        VIS22_PATH,
        columns=[
            "object_id", "right_ascension", "declination",
            "flux_detection_total", "flux_vis_sersic", "flux_vis_psf",
            "fwhm", "semimajor_axis", "ellipticity", "position_angle",
            "point_like_prob", "deblended_flag", "det_quality_flag",
            "sersic_sersic_vis_radius", "sersic_sersic_vis_axis_ratio",
            "sersic_sersic_vis_index", "sersic_angle",
        ],
    )
    v245 = pq.read_table(VIS245_PATH)

    # Gaia arrays (propagated to Euclid Q1 ~2024.3)
    g_ra = g_tbl["ra"].to_numpy().astype(np.float64)
    g_dec = g_tbl["dec"].to_numpy().astype(np.float64)
    g_pmra = np.nan_to_num(g_tbl["pmra"].to_numpy().astype(np.float64))
    g_pmdec = np.nan_to_num(g_tbl["pmdec"].to_numpy().astype(np.float64))
    g_dec_ep = g_dec + g_pmdec * 8.3 / 3.6e6
    g_ra_ep = g_ra + g_pmra * 8.3 / 3.6e6 / np.cos(np.radians(g_dec))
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

    # VIS22 arrays
    v22_id = v22["object_id"].to_numpy()
    v22_ra = v22["right_ascension"].to_numpy().astype(np.float64)
    v22_dec = v22["declination"].to_numpy().astype(np.float64)
    v22_pl = v22["point_like_prob"].to_numpy().astype(np.float64)
    v22_e = v22["ellipticity"].to_numpy().astype(np.float64)
    v22_re = v22["sersic_sersic_vis_radius"].to_numpy().astype(np.float64)
    v22_q = v22["sersic_sersic_vis_axis_ratio"].to_numpy().astype(np.float64)
    v22_n = v22["sersic_sersic_vis_index"].to_numpy().astype(np.float64)
    v22_mag = flux_to_mag(v22["flux_detection_total"].to_numpy())
    v22_xyz = radec_to_xyz(v22_ra, v22_dec)
    v22_tree = cKDTree(v22_xyz)

    # VIS245 arrays
    v245_id = v245["object_id"].to_numpy()
    v245_ra = v245["right_ascension"].to_numpy().astype(np.float64)
    v245_dec = v245["declination"].to_numpy().astype(np.float64)
    v245_pl = v245["point_like_prob"].to_numpy().astype(np.float64)
    v245_mag = flux_to_mag(v245["flux_detection_total"].to_numpy())
    v245_xyz = radec_to_xyz(v245_ra, v245_dec)
    v245_tree = cKDTree(v245_xyz)

    # Match Gaia -> VIS22 (<0.5")
    d_gv22, idx_v22 = v22_tree.query(g_xyz, k=1)
    sep_gv22 = arcsec_from_chord(d_gv22)
    matched = sep_gv22 < 0.5
    m_idx = np.where(matched)[0]
    v_idx = idx_v22[m_idx]

    # 1. Check clean single-star re & e vs G mag (to verify NO saturation bias in re!)
    print("=== 1. Clean PM-confirmed single stars (RUWE<1.1, fmp=0, amp<0.02, |pm|>3): VIS re & e vs G ===")
    clean = (
        (np.nan_to_num(g_ruwe[m_idx], nan=99) < 1.1)
        & (g_fmp[m_idx] == 0)
        & (g_amp[m_idx] < 0.02)
        & (g_pm[m_idx] > 3.0)
    )
    for mlo, mhi in [(15, 17), (17, 18), (18, 19), (19, 20), (20, 20.5), (20.5, 21)]:
        s = clean & (g_mag[m_idx] >= mlo) & (g_mag[m_idx] < mhi)
        re = v22_re[v_idx[s]]
        el = v22_e[v_idx[s]]
        print(
            f"  G {mlo:4.1f}-{mhi:4.1f} (N={s.sum():5d}): "
            f"re p50={np.nanmedian(re):.4f}\" p95={np.nanpercentile(re,95):.4f}\" p99={np.nanpercentile(re,99):.4f}\" | "
            f"re>0.08\"={100*np.nanmean(re>0.08):.2f}% | e p95={np.nanpercentile(el,95):.3f}"
        )

    # 2. Query VIS245 neighbors within 3.5" for all Gaia-matched stars (plus +60" Dec null)
    r35 = chord_from_arcsec(3.5)
    g_xyz_null = radec_to_xyz(g_ra_ep[m_idx], g_dec_ep[m_idx] + 60.0 / 3600.0)

    def get_neighbors(q_xyz: np.ndarray, p_mag: np.ndarray, p_id: np.ndarray | None):
        nb_lists = v245_tree.query_ball_point(q_xyz, r=r35)
        n = len(q_xyz)
        min_s_sep = np.full(n, np.nan)
        min_s_sep_d3 = np.full(n, np.nan)
        min_s_dmag = np.full(n, np.nan)
        min_g_sep = np.full(n, np.nan)
        min_g_dmag = np.full(n, np.nan)
        min_any = np.full(n, np.nan)
        for i, nbs in enumerate(nb_lists):
            if not nbs:
                continue
            nbs = np.asarray(nbs, dtype=np.int64)
            seps = arcsec_from_chord(np.linalg.norm(v245_xyz[nbs] - q_xyz[i], axis=1))
            keep = seps > 0.08
            if p_id is not None:
                keep &= v245_id[nbs] != p_id[i]
            nbs, seps = nbs[keep], seps[keep]
            if len(nbs) == 0:
                continue
            dm = v245_mag[nbs] - p_mag[i]
            is_s = v245_pl[nbs] > 0.5
            min_any[i] = seps.min()
            if np.any(is_s):
                ss, sdm = seps[is_s], dm[is_s]
                j = int(np.argmin(ss))
                min_s_sep[i], min_s_dmag[i] = ss[j], sdm[j]
                ok3 = np.isfinite(sdm) & (sdm <= 3.0) & (sdm >= -1.0)
                if np.any(ok3):
                    min_s_sep_d3[i] = ss[ok3].min()
            if np.any(~is_s):
                gs, gdm = seps[~is_s], dm[~is_s]
                j = int(np.argmin(gs))
                min_g_sep[i], min_g_dmag[i] = gs[j], gdm[j]
        return dict(
            min_s_sep=min_s_sep, min_s_sep_d3=min_s_sep_d3, min_s_dmag=min_s_dmag,
            min_g_sep=min_g_sep, min_g_dmag=min_g_dmag, min_any=min_any,
        )

    nb = get_neighbors(v22_xyz[v_idx], v22_mag[v_idx], v22_id[v_idx])
    nb_null = get_neighbors(g_xyz_null, v22_mag[v_idx], None)

    # 3. For unsaturated PM-confirmed stars (17.5 <= G < 21.0, |pm| > 3 mas/yr) AND all Gaia stars (p_star > 0.5):
    #    Decompose into mutually exclusive real-sky populations!
    #    Note: use re > 0.08" (for isolated stars, no VIS245 nb < 1.5") as sub-MER binary indicator!
    #    Wait: check re bins: 0.08-0.12", 0.12-0.18", >0.18"
    re_m = v22_re[v_idx]
    e_m = v22_e[v_idx]
    pl_m = v22_pl[v_idx]
    g_m = g_mag[m_idx]

    results = {}
    for sample_name, base_sel in [
        ("pm_confirmed_17.5_21.0", (g_m >= 17.5) & (g_m < 21.0) & (g_pm[m_idx] > 3.0)),
        ("all_gaia_pstar_17.5_21.0", (g_m >= 17.5) & (g_m < 21.0) & (g_pstar[m_idx] > 0.5)),
    ]:
        N = int(base_sel.sum())
        print(f"\n=== 2. Population breakdown: {sample_name} (N={N}) ===")
        no_nb15 = ~(nb["min_any"] < 1.5)
        pops = [
            ("Sub-MER bin: re 0.08-0.12\" (d~0.16-0.25\")", base_sel & no_nb15 & (re_m >= 0.08) & (re_m < 0.12)),
            ("Sub-MER bin: re 0.12-0.18\" (d~0.25-0.36\")", base_sel & no_nb15 & (re_m >= 0.12) & (re_m < 0.18)),
            ("Sub-MER bin: re >= 0.18\"   (d~0.36-0.55\")", base_sel & no_nb15 & (re_m >= 0.18)),
            ("Sub-MER bin: ALL re>=0.08\" (d~0.16-0.55\")", base_sel & no_nb15 & (re_m >= 0.08)),
            ("VIS-res pair: 0.40-0.60\" (dmag<=3)", base_sel & (nb["min_s_sep_d3"] >= 0.40) & (nb["min_s_sep_d3"] < 0.60)),
            ("VIS-res pair: 0.60-1.00\" (dmag<=3)", base_sel & (nb["min_s_sep_d3"] >= 0.60) & (nb["min_s_sep_d3"] < 1.00)),
            ("VIS-res pair: 1.00-1.50\" (dmag<=3)", base_sel & (nb["min_s_sep_d3"] >= 1.00) & (nb["min_s_sep_d3"] < 1.50)),
            ("VIS-res pair: 1.50-3.00\" (dmag<=3)", base_sel & (nb["min_s_sep_d3"] >= 1.50) & (nb["min_s_sep_d3"] < 3.00)),
            ("<2\" star-galaxy blend (no star<1.5\")", base_sel & (nb["min_g_sep"] < 2.0) & ~(nb["min_s_sep"] < 1.5)),
            ("Clean single (re<0.05\", no nb<2\")", base_sel & ~(nb["min_any"] < 2.0) & (re_m < 0.05)),
        ]
        print("  Population                                  |    N  | Frac% | CutA% | fmp>2 | RUWE>1.4 | CutC% | C*>3% | G<1.5\" | A|G<1.5 | VIS_e50 | pl>0.5")
        pop_rows = []
        for pname, m in pops:
            n_p = int(m.sum())
            if n_p == 0:
                continue
            ii = m_idx[m]
            row = dict(
                name=pname,
                n=n_p,
                frac_pct=round(100.0 * n_p / N, 3),
                cut_a_pct=round(100.0 * cut_a[ii].mean(), 2),
                fmp_pct=round(100.0 * cut_fmp[ii].mean(), 2),
                ruwe_pct=round(100.0 * cut_ruwe[ii].mean(), 2),
                cut_c_pct=round(100.0 * cut_c[ii].mean(), 2),
                cstar_pct=round(100.0 * cut_cstar[ii].mean(), 2),
                gpair_pct=round(100.0 * cut_gpair[ii].mean(), 2),
                a_or_gpair_pct=round(100.0 * (cut_a[ii] | cut_gpair[ii]).mean(), 2),
                vis_e_med=round(float(np.nanmedian(e_m[m])), 3),
                vis_pl_gt05_pct=round(100.0 * (pl_m[m] > 0.5).mean(), 1),
            )
            pop_rows.append(row)
            print(
                f"  {pname:43s} | {n_p:5d} | {row['frac_pct']:5.2f} | {row['cut_a_pct']:5.1f} | "
                f"{row['fmp_pct']:5.1f} | {row['ruwe_pct']:8.1f} | {row['cut_c_pct']:5.1f} | "
                f"{row['cstar_pct']:5.1f} | {row['gpair_pct']:6.1f} | {row['a_or_gpair_pct']:7.1f} | "
                f"{row['vis_e_med']:7.3f} | {row['vis_pl_gt05_pct']:5.1f}%"
            )
        results[sample_name] = dict(N=N, populations=pop_rows)

    # 4. Magnitude dependence of Gaia Cut A / Cut C / C* efficiency on ALL dangerous 0.16-0.60" binaries!
    #    (Sub-MER re>=0.08" + VIS-resolved 0.40-0.60" pairs) for PM-confirmed stars!
    print("\n=== 3. Magnitude dependence of Gaia veto on REAL 0.16-0.60\" binaries (PM-confirmed |pm|>3) ===")
    pm_sel = g_pm[m_idx] > 3.0
    no_nb15 = ~(nb["min_any"] < 1.5)
    is_close_bin = (no_nb15 & (re_m >= 0.08)) | ((nb["min_s_sep_d3"] >= 0.40) & (nb["min_s_sep_d3"] < 0.60))
    is_strong_bin = (no_nb15 & (re_m >= 0.12)) | ((nb["min_s_sep_d3"] >= 0.40) & (nb["min_s_sep_d3"] < 0.60))
    mag_rows = []
    print("  G bin     | N_pm  | N_bin | Bin% | AllCutA% | BinCutA% | BinCutC% | Bin(A|G<1.5) | BinC*>3% | StrongBinCutA% | StrongN")
    for mlo, mhi in [(16.0, 18.0), (18.0, 19.0), (19.0, 20.0), (20.0, 20.5), (20.5, 21.0)]:
        in_m = pm_sel & (g_m >= mlo) & (g_m < mhi)
        in_b = in_m & is_close_bin
        in_sb = in_m & is_strong_bin
        ns, nb_n, nsb = int(in_m.sum()), int(in_b.sum()), int(in_sb.sum())
        r = dict(
            g_bin=f"{mlo:.1f}-{mhi:.1f}",
            n_stars=ns,
            n_close_bin=nb_n,
            close_bin_pct=round(100.0 * nb_n / max(ns, 1), 2),
            all_cut_a_pct=round(100.0 * cut_a[m_idx[in_m]].mean(), 2),
            bin_cut_a_pct=round(100.0 * cut_a[m_idx[in_b]].mean(), 1) if nb_n else None,
            bin_cut_c_pct=round(100.0 * cut_c[m_idx[in_b]].mean(), 1) if nb_n else None,
            bin_a_or_g_pct=round(100.0 * (cut_a[m_idx[in_b]] | cut_gpair[m_idx[in_b]]).mean(), 1) if nb_n else None,
            bin_cstar_pct=round(100.0 * cut_cstar[m_idx[in_b]].mean(), 1) if nb_n else None,
            strong_bin_cut_a_pct=round(100.0 * cut_a[m_idx[in_sb]].mean(), 1) if nsb else None,
            n_strong_bin=nsb,
        )
        mag_rows.append(r)
        print(
            f"  {r['g_bin']:9s} | {ns:5d} | {nb_n:5d} | {r['close_bin_pct']:4.2f} | {r['all_cut_a_pct']:8.2f} | "
            f"{r['bin_cut_a_pct']:8.1f} | {r['bin_cut_c_pct']:8.1f} | {r['bin_a_or_g_pct']:12.1f} | "
            f"{r['bin_cstar_pct']:8.1f} | {r['strong_bin_cut_a_pct']:14.1f} | {nsb:7d}"
        )
    results["mag_dependence_pm_confirmed"] = mag_rows

    # 5. Also check FAINT VIS stars beyond Gaia (21.0 <= VIS < 22.0) — what is the Gaia match rate & VIS binary rate?
    print("\n=== 4. Faint VIS stars (19.0 <= VIS < 22.0): Gaia match rate & VIS close-binary rate ===")
    # Match VIS22 -> Gaia (<0.5")
    d_v22g, idx_g = g_tree.query(v22_xyz, k=1)
    has_gaia = arcsec_from_chord(d_v22g) < 0.5
    v22_gaia_cut_a = np.zeros(len(v22_ra), dtype=bool)
    v22_gaia_cut_a[has_gaia] = cut_a[idx_g[has_gaia]]
    for mlo, mhi in [(19.0, 20.0), (20.0, 20.5), (20.5, 21.0), (21.0, 21.5), (21.5, 22.0)]:
        s = (v22_mag >= mlo) & (v22_mag < mhi) & (v22_pl > 0.5)
        n_s = int(s.sum())
        g_frac = 100.0 * has_gaia[s].mean()
        re_gt08 = 100.0 * np.nanmean(v22_re[s] >= 0.08)
        ca_frac = 100.0 * v22_gaia_cut_a[s].mean()
        print(f"  VIS {mlo:4.1f}-{mhi:4.1f} (pl>0.5, N={n_s:5d}): Gaia_match={g_frac:5.1f}% | CutA_of_all={ca_frac:4.2f}% | VIS_re>=0.08\"={re_gt08:4.2f}%")

    # 6. Null comparison for VIS-resolved star-star pairs (0.40-3.0") in 17.5 <= G < 21.0 PM-confirmed
    pm175 = (g_m >= 17.5) & (g_m < 21.0) & (g_pm[m_idx] > 3.0)
    N_pm = int(pm175.sum())
    print(f"\n=== 5. Real vs +60\" Null vs Narcissus 726e67d (PM-confirmed 17.5<=G<21.0, N={N_pm}) ===")
    # Sub-MER excess: re >= 0.08" is 1.4-2.x%? Wait, subtract clean-single tail? No, clean singles include real unflagged binaries!
    # Check re >= 0.08" & e >= 0.15 vs re >= 0.08" all!
    sub_all = pm175 & ~(nb["min_any"] < 1.5) & (re_m >= 0.08)
    sub_el = sub_all & (e_m >= 0.12)
    print(f"  Sub-MER (0.15-0.45\" proxy): re>=0.08\" = {100*sub_all.sum()/N_pm:.3f}% (e>=0.12: {100*sub_el.sum()/N_pm:.3f}%) vs Narcissus 0.15-0.40\" = {100*narcissus_pair_frac(0.15, 0.40):.3f}%")
    tot_res_exc = 0.0
    sep_rows = []
    for lo, hi in [(0.40, 0.60), (0.60, 1.00), (1.00, 1.50), (1.50, 3.00)]:
        r_pct = 100.0 * (pm175 & (nb["min_s_sep_d3"] >= lo) & (nb["min_s_sep_d3"] < hi)).sum() / N_pm
        n_pct = 100.0 * (pm175 & (nb_null["min_s_sep_d3"] >= lo) & (nb_null["min_s_sep_d3"] < hi)).sum() / N_pm
        exc = r_pct - n_pct
        narc = 100.0 * narcissus_pair_frac(lo, hi)
        tot_res_exc += exc
        sep_rows.append(dict(bin=f"{lo:.2f}-{hi:.2f}", real_pct=round(r_pct, 3), null_pct=round(n_pct, 3), excess_pct=round(exc, 3), narcissus_pct=round(narc, 3)))
        print(f"  {lo:4.2f}-{hi:4.2f}\": real={r_pct:.3f}%, null={n_pct:.3f}%, excess={exc:.3f}% vs Narcissus={narc:.3f}%")
    print(f"  TOTAL (Sub-MER re>=0.08\" + VIS-res excess 0.40-3.0\"): {100*sub_all.sum()/N_pm + tot_res_exc:.3f}% vs Narcissus 0.15-3.0\" = {100*narcissus_pair_frac(0.15, 3.0):.3f}%")
    results["sep_comparison"] = dict(
        sub_mer_re08_pct=round(100.0 * sub_all.sum() / N_pm, 3),
        sub_mer_re08_e12_pct=round(100.0 * sub_el.sum() / N_pm, 3),
        narcissus_015_040_pct=round(100.0 * narcissus_pair_frac(0.15, 0.40), 3),
        resolved_bins=sep_rows,
        total_real_pct=round(100.0 * sub_all.sum() / N_pm + tot_res_exc, 3),
        total_narcissus_pct=round(100.0 * narcissus_pair_frac(0.15, 3.0), 3),
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
