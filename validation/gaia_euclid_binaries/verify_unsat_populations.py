"""Clean unsaturated (19.0 <= G < 21.0) real-sky binary vs star-galaxy blend statistics + MegaCam r mapping."""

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

OUT_JSON = Path("/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/validation/results/gaia_euclid_unsat_stats.json")
# Riello et al. 2021 G - r_SDSS polynomial (matching Narcissus stars.py)
G_MINUS_R = (-0.09837, 0.08592, 0.1907, -0.1701, 0.02263)


def gaia_r_from_g(g: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    x = np.where(np.isfinite(bp_rp), np.clip(bp_rp, 0.0, 4.0), 1.0)
    return g - sum(c * x**i for i, c in enumerate(G_MINUS_R))


def main() -> None:
    g_tbl = pq.read_table(GAIA_PATH)
    v22 = pq.read_table(
        VIS22_PATH,
        columns=[
            "object_id", "right_ascension", "declination",
            "flux_detection_total", "ellipticity", "position_angle",
            "point_like_prob", "sersic_sersic_vis_radius",
            "sersic_sersic_vis_axis_ratio", "sersic_sersic_vis_index",
        ],
    )
    v245 = pq.read_table(VIS245_PATH)

    g_ra = g_tbl["ra"].to_numpy().astype(np.float64)
    g_dec = g_tbl["dec"].to_numpy().astype(np.float64)
    g_pmra = np.nan_to_num(g_tbl["pmra"].to_numpy().astype(np.float64))
    g_pmdec = np.nan_to_num(g_tbl["pmdec"].to_numpy().astype(np.float64))
    g_dec_ep = g_dec + g_pmdec * 8.3 / 3.6e6
    g_ra_ep = g_ra + g_pmra * 8.3 / 3.6e6 / np.cos(np.radians(g_dec))
    g_pm = np.hypot(g_pmra, g_pmdec)

    g_mag = g_tbl["phot_g_mean_mag"].to_numpy().astype(np.float64)
    g_bprp = g_tbl["bp_rp"].to_numpy().astype(np.float64)
    g_rmag = gaia_r_from_g(g_mag, g_bprp)
    g_ex = g_tbl["phot_bp_rp_excess_factor"].to_numpy().astype(np.float64)
    g_ruwe = g_tbl["ruwe"].to_numpy().astype(np.float64)
    g_fmp = np.nan_to_num(g_tbl["ipd_frac_multi_peak"].to_numpy().astype(np.float64))
    g_amp = np.nan_to_num(g_tbl["ipd_gof_harmonic_amplitude"].to_numpy().astype(np.float64))
    g_nss = np.nan_to_num(g_tbl["non_single_star"].to_numpy().astype(np.float64))
    g_dup = g_tbl["duplicated_source"].to_numpy().astype(bool)
    g_pstar = np.nan_to_num(g_tbl["classprob_dsc_combmod_star"].to_numpy().astype(np.float64))
    g_cstar = riello_c_star(g_bprp, g_ex)
    g_cstar_sig = g_cstar / riello_sigma_c_star(g_mag)

    g_xyz = radec_to_xyz(g_ra_ep, g_dec_ep)
    g_tree = cKDTree(g_xyz)
    d_g2, _ = g_tree.query(g_xyz, k=2)
    g_nn_sep = arcsec_from_chord(d_g2[:, 1])

    cut_a = (np.nan_to_num(g_ruwe) > 1.4) | (g_fmp > 2) | (g_nss > 0) | g_dup
    cut_c = (np.nan_to_num(g_ruwe) > 1.2) | (g_fmp > 2) | (g_amp > 0.10) | (g_nss > 0) | g_dup
    cut_fmp = g_fmp > 2
    cut_ruwe = np.nan_to_num(g_ruwe) > 1.4
    cut_cstar3 = np.isfinite(g_cstar_sig) & (g_cstar_sig > 3.0)
    cut_cstar5 = np.isfinite(g_cstar_sig) & (g_cstar_sig > 5.0)
    cut_gpair = g_nn_sep < 1.5

    v22_id = v22["object_id"].to_numpy()
    v22_ra = v22["right_ascension"].to_numpy().astype(np.float64)
    v22_dec = v22["declination"].to_numpy().astype(np.float64)
    v22_pl = v22["point_like_prob"].to_numpy().astype(np.float64)
    v22_e = v22["ellipticity"].to_numpy().astype(np.float64)
    v22_re = v22["sersic_sersic_vis_radius"].to_numpy().astype(np.float64)
    v22_mag = flux_to_mag(v22["flux_detection_total"].to_numpy())
    v22_xyz = radec_to_xyz(v22_ra, v22_dec)
    v22_tree = cKDTree(v22_xyz)

    v245_id = v245["object_id"].to_numpy()
    v245_pl = v245["point_like_prob"].to_numpy().astype(np.float64)
    v245_mag = flux_to_mag(v245["flux_detection_total"].to_numpy())
    v245_xyz = radec_to_xyz(v245["right_ascension"].to_numpy(), v245["declination"].to_numpy())
    v245_tree = cKDTree(v245_xyz)

    d_gv22, idx_v22 = v22_tree.query(g_xyz, k=1)
    matched = arcsec_from_chord(d_gv22) < 0.5
    m_idx = np.where(matched)[0]
    v_idx = idx_v22[m_idx]

    # Query VIS245 neighbors within 3.5" (real and +60" Dec null)
    r35 = chord_from_arcsec(3.5)
    g_xyz_null = radec_to_xyz(g_ra_ep[m_idx], g_dec_ep[m_idx] + 60.0 / 3600.0)

    def get_nb(q_xyz, p_mag, p_id):
        nb_lists = v245_tree.query_ball_point(q_xyz, r=r35)
        n = len(q_xyz)
        ms = np.full(n, np.nan)
        ms3 = np.full(n, np.nan)
        mg = np.full(n, np.nan)
        ma = np.full(n, np.nan)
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
            ma[i] = seps.min()
            if np.any(is_s):
                ss, sdm = seps[is_s], dm[is_s]
                ms[i] = ss.min()
                ok3 = np.isfinite(sdm) & (sdm <= 3.0) & (sdm >= -1.0)
                if np.any(ok3):
                    ms3[i] = ss[ok3].min()
            if np.any(~is_s):
                mg[i] = seps[~is_s].min()
        return dict(ms=ms, ms3=ms3, mg=mg, ma=ma)

    nb = get_nb(v22_xyz[v_idx], v22_mag[v_idx], v22_id[v_idx])
    nb_null = get_nb(g_xyz_null, v22_mag[v_idx], None)

    re_m = v22_re[v_idx]
    e_m = v22_e[v_idx]
    pl_m = v22_pl[v_idx]
    g_m = g_mag[m_idx]
    r_m = g_rmag[m_idx]
    pm_m = g_pm[m_idx]

    # Strictly UNSATURATED PM-confirmed stars: 19.0 <= G < 21.0, |pm| > 3 mas/yr
    base = (g_m >= 19.0) & (g_m < 21.0) & (pm_m > 3.0)
    N = int(base.sum())
    no_nb15 = ~(nb["ma"] < 1.5)
    print(f"=== UNSATURATED PM-confirmed stars (19.0 <= G < 21.0, |pm| > 3 mas/yr): N = {N} ===")

    pops = [
        ("Sub-MER: re 0.08-0.12\" (d~0.16-0.25\")", base & no_nb15 & (re_m >= 0.08) & (re_m < 0.12)),
        ("Sub-MER: re 0.12-0.18\" (d~0.25-0.36\")", base & no_nb15 & (re_m >= 0.12) & (re_m < 0.18)),
        ("Sub-MER: re >= 0.18\"   (d~0.36-0.55\")", base & no_nb15 & (re_m >= 0.18)),
        ("Sub-MER: ALL re>=0.08\" (d~0.16-0.55\")", base & no_nb15 & (re_m >= 0.08)),
        ("VIS pair: 0.40-0.60\" (dmag<=3)", base & (nb["ms3"] >= 0.40) & (nb["ms3"] < 0.60)),
        ("VIS pair: 0.60-1.00\" (dmag<=3)", base & (nb["ms3"] >= 0.60) & (nb["ms3"] < 1.00)),
        ("VIS pair: 1.00-1.50\" (dmag<=3)", base & (nb["ms3"] >= 1.00) & (nb["ms3"] < 1.50)),
        ("VIS pair: 1.50-3.00\" (dmag<=3)", base & (nb["ms3"] >= 1.50) & (nb["ms3"] < 3.00)),
        ("<2\" star-galaxy blend", base & (nb["mg"] < 2.0) & ~(nb["ms"] < 1.5)),
        ("Clean single (re<0.05\", no nb<2\")", base & ~(nb["ma"] < 2.0) & (re_m < 0.05)),
    ]
    print("  Population                                |    N  | Frac% | CutA% | fmp>2 | RUWE>1.4 | CutC% | C*>3% | C*>5% | A|G<1.5 | VIS_e50 | pl>0.5")
    pop_out = []
    for pname, m in pops:
        n_p = int(m.sum())
        if n_p == 0:
            continue
        ii = m_idx[m]
        row = dict(
            name=pname, n=n_p, frac_pct=round(100.0 * n_p / N, 3),
            cut_a=round(100.0 * cut_a[ii].mean(), 2),
            fmp=round(100.0 * cut_fmp[ii].mean(), 2),
            ruwe=round(100.0 * cut_ruwe[ii].mean(), 2),
            cut_c=round(100.0 * cut_c[ii].mean(), 2),
            cstar3=round(100.0 * cut_cstar3[ii].mean(), 2),
            cstar5=round(100.0 * cut_cstar5[ii].mean(), 2),
            a_or_g=round(100.0 * (cut_a[ii] | cut_gpair[ii]).mean(), 2),
            vis_e50=round(float(np.nanmedian(e_m[m])), 3),
            pl_gt05=round(100.0 * (pl_m[m] > 0.5).mean(), 1),
        )
        pop_out.append(row)
        print(
            f"  {pname:41s} | {n_p:5d} | {row['frac_pct']:5.2f} | {row['cut_a']:5.1f} | "
            f"{row['fmp']:5.1f} | {row['ruwe']:8.1f} | {row['cut_c']:5.1f} | "
            f"{row['cstar3']:5.1f} | {row['cstar5']:5.1f} | {row['a_or_g']:7.1f} | "
            f"{row['vis_e50']:7.3f} | {row['pl_gt05']:5.1f}%"
        )

    # Real vs Null vs Narcissus 726e67d in UNSATURATED 19.0 <= G < 21.0
    print(f"\n=== Real vs +60\" Null vs Narcissus 726e67d (UNSATURATED 19.0<=G<21.0, |pm|>3, N={N}) ===")
    sub_all = base & no_nb15 & (re_m >= 0.08)
    sub_pct = 100.0 * sub_all.sum() / N
    sep_out = []
    tot_exc = 0.0
    for lo, hi in [(0.40, 0.60), (0.60, 1.00), (1.00, 1.50), (1.50, 3.00)]:
        rp = 100.0 * (base & (nb["ms3"] >= lo) & (nb["ms3"] < hi)).sum() / N
        npct = 100.0 * (base & (nb_null["ms3"] >= lo) & (nb_null["ms3"] < hi)).sum() / N
        exc = rp - npct
        narc = 100.0 * narcissus_pair_frac(lo, hi)
        tot_exc += exc
        sep_out.append(dict(bin=f"{lo:.2f}-{hi:.2f}", real=round(rp, 3), null=round(npct, 3), excess=round(exc, 3), narcissus=round(narc, 3)))
        print(f"  {lo:4.2f}-{hi:4.2f}\": real={rp:.3f}%, null={npct:.3f}%, excess={exc:.3f}% vs Narcissus={narc:.3f}%")
    print(f"  Sub-MER (re>=0.08\", ~0.16-0.55\"): {sub_pct:.3f}% vs Narcissus 0.15-0.40\" = {100*narcissus_pair_frac(0.15, 0.40):.3f}% (0.15-0.60\" = {100*narcissus_pair_frac(0.15, 0.60):.3f}%)")
    print(f"  TOTAL (Sub-MER + VIS-res excess 0.40-3.0\"): {sub_pct + tot_exc:.3f}% vs Narcissus 0.15-3.0\" = {100*narcissus_pair_frac(0.15, 3.0):.3f}%")

    # Clean-single false-positive rate vs binary completeness across G bins (19.0-21.0)
    print("\n=== Clean-single FP rate vs Close-binary Completeness by G bin (PM-confirmed) ===")
    is_bin = (no_nb15 & (re_m >= 0.08)) | ((nb["ms3"] >= 0.40) & (nb["ms3"] < 0.60))
    is_sing = ~(nb["ma"] < 2.0) & (re_m < 0.05)
    by_g = []
    print("  G bin     | CutA(Bin/Sing) | CutC(Bin/Sing) | C*>3(Bin/Sing) | C*>5(Bin/Sing) | N_bin | N_sing")
    for mlo, mhi in [(19.0, 20.0), (20.0, 20.5), (20.5, 21.0)]:
        in_m = (pm_m > 3.0) & (g_m >= mlo) & (g_m < mhi)
        ib, isg = m_idx[in_m & is_bin], m_idx[in_m & is_sing]
        r = dict(
            g_bin=f"{mlo:.1f}-{mhi:.1f}",
            n_bin=len(ib), n_sing=len(isg),
            cut_a_bin=round(100*cut_a[ib].mean(), 1), cut_a_sing=round(100*cut_a[isg].mean(), 1),
            cut_c_bin=round(100*cut_c[ib].mean(), 1), cut_c_sing=round(100*cut_c[isg].mean(), 1),
            cstar3_bin=round(100*cut_cstar3[ib].mean(), 1), cstar3_sing=round(100*cut_cstar3[isg].mean(), 1),
            cstar5_bin=round(100*cut_cstar5[ib].mean(), 1), cstar5_sing=round(100*cut_cstar5[isg].mean(), 1),
        )
        by_g.append(r)
        print(
            f"  {r['g_bin']:9s} | {r['cut_a_bin']:5.1f}% / {r['cut_a_sing']:4.1f}% | "
            f"{r['cut_c_bin']:5.1f}% / {r['cut_c_sing']:4.1f}% | "
            f"{r['cstar3_bin']:5.1f}% / {r['cstar3_sing']:4.1f}% | "
            f"{r['cstar5_bin']:5.1f}% / {r['cstar5_sing']:4.1f}% | {len(ib):5d} | {len(isg):6d}"
        )

    # Also check by MegaCam r magnitude (Narcissus SINGLE_STAR_EDGES: 19, 20, 20.5, 21, 21.5, 22)
    print("\n=== By MegaCam r magnitude (comparing against Narcissus 726e67d BINARY_VETO_RATE) ===")
    narc_veto = [(19.0, 20.0, 1.8), (20.0, 20.5, 0.8), (20.5, 21.0, 0.5), (21.0, 21.5, 0.3)]
    by_r = []
    for rlo, rhi, nv in narc_veto:
        in_r = (pm_m > 3.0) & (r_m >= rlo) & (r_m < rhi)
        if in_r.sum() < 50:
            continue
        ib = m_idx[in_r & is_bin]
        # Narcissus 726e67d assumes p_veto(unresolved) = min(veto / share, 1.0)
        share_pct = 100.0 * len(ib) / in_r.sum()
        narc_pred = min(nv / max(share_pct, 1e-6), 1.0) * 100.0
        obs_ca = 100.0 * cut_a[ib].mean() if len(ib) else np.nan
        obs_cc = 100.0 * cut_c[ib].mean() if len(ib) else np.nan
        all_ca = 100.0 * cut_a[m_idx[in_r]].mean()
        by_r.append(dict(
            r_bin=f"{rlo:.1f}-{rhi:.1f}", n=int(in_r.sum()), n_bin=len(ib),
            bin_pct=round(share_pct, 2), all_cut_a_pct=round(all_ca, 2),
            narc_veto_rate_pct=nv, narc_pred_bin_catch_pct=round(narc_pred, 1),
            obs_bin_cut_a_pct=round(obs_ca, 1), obs_bin_cut_c_pct=round(obs_cc, 1),
        ))
        print(
            f"  r {rlo:4.1f}-{rhi:4.1f} (N={in_r.sum():5d}, bin={share_pct:4.2f}%): "
            f"Obs CutA(all)={all_ca:4.2f}% | Obs CutA(bin)={obs_ca:5.1f}% | Obs CutC(bin)={obs_cc:5.1f}% | "
            f"Narc726 pred(bin)={narc_pred:5.1f}%"
        )

    out = dict(
        N_unsat_pm=N,
        populations=pop_out,
        sep_comparison=dict(
            sub_mer_re08_pct=round(sub_pct, 3),
            narcissus_015_040_pct=round(100.0 * narcissus_pair_frac(0.15, 0.40), 3),
            resolved_bins=sep_out,
            total_real_pct=round(sub_pct + tot_exc, 3),
            total_narcissus_pct=round(100.0 * narcissus_pair_frac(0.15, 3.0), 3),
        ),
        by_g=by_g,
        by_r=by_r,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
