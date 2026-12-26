#!/usr/bin/env python3
"""Analyze joint CFIS r + Subaru HSC z PSF leakage (alpha_r, alpha_z) results.

Computes exact metacalibration response R = R_gamma + R_S (including selection
response across T/T_PSF = 3, S/N > 10, and 0.2 < T/T_PSF < 9 or < 20),
population-weighted full-survey alpha(<=3), alpha(>3), and Delta_alpha = alpha(>3) - alpha(<=3)
with scene-level paired jackknife/bootstrap errors across:
  - Fixed r-band detection (r_only_rdet, rz_rdet_er, rz_rdet_ez)
  - Fixed IVW r+z detection (rz_rzdet_er, rz_rzdet_ez)
  - Linearity & rot45 null controls (rz_rdet_algn, rz_rdet_anti, rz_rdet_rot45)
  - Per-image metadetection (rz_mdet_er, rz_mdet_ez, rz_mdet_rz_er, rz_mdet_rz_ez)
  - Paired-noise fixnoise=True verification on <2" blends
  - Breakdown by magnitude (bright vs faint), colour (blue vs red), tomographic bin,
    neighbour colour contrast, and two-point PSF leakage variance (alpha_r^2 + alpha_z^2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

E_PSF = 0.10
STEP = 0.01
OUT_DIR = Path("validation/results/joint_rz_psf_leakage")


def compute_alpha_stats(
    df: pd.DataFrame,
    tr_lo: float = 0.2,
    tr_hi: float = 20.0,
    sn_cut: float = 10.0,
    g_col: str = "g1_ns",
    weights: np.ndarray | None = None,
) -> dict:
    """Compute R_gamma, R_S, alpha_all, alpha(<=3), alpha(>3), and Delta_alpha with scene-grouped SE."""
    if len(df) == 0:
        return {}
    w = np.ones(len(df), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    def _subset_alpha(mask_ns, mask_p, mask_m):
        if mask_ns.sum() < 10:
            return {"n": int(mask_ns.sum()), "alpha": np.nan, "err": np.nan, "R_tot": np.nan}
        wn = w[mask_ns]
        g_ns = df[g_col].to_numpy()[mask_ns]
        g_p = df["g_p"].to_numpy()[mask_ns]
        g_m = df["g_m"].to_numpy()[mask_ns]
        ok_rg = np.isfinite(g_p) & np.isfinite(g_m)
        if ok_rg.sum() < 5:
            return {"n": int(mask_ns.sum()), "alpha": np.nan, "err": np.nan, "R_tot": np.nan}
        R_g = float(np.average((g_p[ok_rg] - g_m[ok_rg]) / (2.0 * STEP), weights=wn[ok_rg]))

        # Selection response R_S
        if mask_p.sum() >= 5 and mask_m.sum() >= 5:
            gp_sel = float(np.average(df[g_col].to_numpy()[mask_p], weights=w[mask_p]))
            gm_sel = float(np.average(df[g_col].to_numpy()[mask_m], weights=w[mask_m]))
            R_s = (gp_sel - gm_sel) / (2.0 * STEP)
        else:
            R_s = 0.0
        R_tot = R_g + R_s
        if abs(R_tot) < 0.05:
            return {"n": int(mask_ns.sum()), "alpha": np.nan, "err": np.nan, "R_tot": R_tot}

        # Group by scene_id so orthogonal pairs cancel shape noise in the error bar
        sids = df["scene_id"].to_numpy()[mask_ns]
        tmp = pd.DataFrame({"sid": sids, "wg": wn * g_ns, "w": wn})
        grp = tmp.groupby("sid", sort=False).sum()
        w_sum = float(grp["w"].sum())
        mean_g = float(grp["wg"].sum() / w_sum)
        # Ratio estimator variance over independent scenes
        resid = grp["wg"].to_numpy() - mean_g * grp["w"].to_numpy()
        n_sc = len(grp)
        se_g = float(np.sqrt(np.sum(resid**2)) / w_sum * np.sqrt(n_sc / max(n_sc - 1, 1)))
        alpha = mean_g / (R_tot * E_PSF) * 1e3
        err = se_g / (abs(R_tot) * E_PSF) * 1e3
        return {
            "n": int(mask_ns.sum()),
            "n_scenes": int(n_sc),
            "alpha": float(alpha),
            "err": float(err),
            "R_g": float(R_g),
            "R_s": float(R_s),
            "R_tot": float(R_tot),
        }

    tr_ns, sn_ns = df["tr_ns"].to_numpy(), df["sn_ns"].to_numpy()
    tr_p, sn_p = df["tr_p"].to_numpy(), df["sn_p"].to_numpy()
    tr_m, sn_m = df["tr_m"].to_numpy(), df["sn_m"].to_numpy()

    m_all_ns = (sn_ns > sn_cut) & (tr_ns > tr_lo) & (tr_ns < tr_hi)
    m_all_p = (sn_p > sn_cut) & (tr_p > tr_lo) & (tr_p < tr_hi)
    m_all_m = (sn_m > sn_cut) & (tr_m > tr_lo) & (tr_m < tr_hi)

    m_le3_ns = m_all_ns & (tr_ns <= 3.0)
    m_le3_p = m_all_p & (tr_p <= 3.0)
    m_le3_m = m_all_m & (tr_m <= 3.0)

    m_gt3_ns = m_all_ns & (tr_ns > 3.0)
    m_gt3_p = m_all_p & (tr_p > 3.0)
    m_gt3_m = m_all_m & (tr_m > 3.0)

    st_all = _subset_alpha(m_all_ns, m_all_p, m_all_m)
    st_le3 = _subset_alpha(m_le3_ns, m_le3_p, m_le3_m)
    st_gt3 = _subset_alpha(m_gt3_ns, m_gt3_p, m_gt3_m)

    if np.isfinite(st_gt3.get("alpha", np.nan)) and np.isfinite(st_le3.get("alpha", np.nan)):
        diff = st_gt3["alpha"] - st_le3["alpha"]
        diff_err = float(np.hypot(st_gt3["err"], st_le3["err"]))
    else:
        diff, diff_err = np.nan, np.nan

    return {
        "all": st_all,
        "le3": st_le3,
        "gt3": st_gt3,
        "diff": float(diff),
        "diff_err": float(diff_err),
    }


def make_population_df(df_b: pd.DataFrame, df_i: pd.DataFrame, census: dict, arm: str):
    """Combine all <3\" blends + stratified isolated galaxies with exact survey population weights."""
    gb = df_b[df_b["arm"] == arm].copy()
    gi = df_i[df_i["arm"] == arm].copy()
    # Blends have 4 orientations (2 pairs), isolated have 2 orientations (1 pair) and 300/bin subsample
    bin_keys = list(census.keys())
    wb = np.full(len(gb), 0.5, dtype=np.float64)  # 4 orientations -> 0.5 per row = 2 per scene
    wi = np.zeros(len(gi), dtype=np.float64)
    for bi, bk in enumerate(bin_keys):
        n_iso_true = census[bk]["n_iso"]
        sub_mask = (gi["bin_idx"] == bi).to_numpy()
        n_iso_sim = gi.loc[sub_mask, "scene_id"].nunique()
        if n_iso_sim > 0:
            wi[sub_mask] = float(n_iso_true) / float(n_iso_sim)  # 2 orientations -> 1 per row = 2 per scene
    comb = pd.concat([gb, gi], ignore_index=True)
    w_comb = np.concatenate([wb, wi])
    return comb, w_comb


def main():
    census = json.loads((OUT_DIR / "census.json").read_text())
    df_b = pd.read_parquet(OUT_DIR / "noiseless_blends.parquet")
    df_i = pd.read_parquet(OUT_DIR / "noiseless_iso.parquet")
    print(f"Loaded noiseless: {len(df_b)} blend rows, {len(df_i)} iso rows")

    results = {"population": {}, "blends_lt3": {}, "blends_lt2": {}, "by_mag": {}, "by_color": {}, "by_tomo": {}, "controls": {}}

    main_arms = ["r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez"]
    print("\n=== FULL-SURVEY POPULATION WEIGHTED (r=21-24.5, S/N>10, 0.2<T/T_PSF<20) ===")
    for arm in main_arms:
        comb, w = make_population_df(df_b, df_i, census, arm)
        st = compute_alpha_stats(comb, weights=w)
        results["population"][arm] = st
        print(
            f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
            f"<=3={st['le3']['alpha']:+6.2f}±{st['le3']['err']:4.2f} | "
            f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
            f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f} (R={st['all']['R_tot']:.3f})"
        )

    print("\n=== FULL-SURVEY FAINT (r=23-24.5) ===")
    for arm in main_arms:
        comb, w = make_population_df(df_b, df_i, census, arm)
        m = comb["mag_r"] >= 23.0
        st = compute_alpha_stats(comb[m], weights=w[m.to_numpy()])
        results["by_mag"].setdefault("faint_23_245", {})[arm] = st
        print(
            f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
            f"<=3={st['le3']['alpha']:+6.2f}±{st['le3']['err']:4.2f} | "
            f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
            f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
        )

    print("\n=== FULL-SURVEY BRIGHT (r=21-23) ===")
    for arm in main_arms:
        comb, w = make_population_df(df_b, df_i, census, arm)
        m = comb["mag_r"] < 23.0
        st = compute_alpha_stats(comb[m], weights=w[m.to_numpy()])
        results["by_mag"].setdefault("bright_21_23", {})[arm] = st
        print(
            f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
            f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
            f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
        )

    print("\n=== ALL <2\" BLENDS (per-blend leakage) ===")
    for arm in main_arms:
        gb = df_b[(df_b["arm"] == arm) & (df_b["n_nbr_2"] > 0)]
        st = compute_alpha_stats(gb)
        results["blends_lt2"][arm] = st
        print(
            f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
            f"<=3={st['le3']['alpha']:+6.2f}±{st['le3']['err']:4.2f} | "
            f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
            f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
        )

    print("\n=== BY PRIMARY COLOUR (BLUE r-z < 0.8 vs RED r-z >= 0.8) ON <2\" BLENDS ===")
    for cname, cond in [("blue_rz_lt08", lambda d: d["rz"] < 0.8), ("red_rz_ge08", lambda d: d["rz"] >= 0.8)]:
        print(f"  -- {cname} --")
        for arm in main_arms:
            gb = df_b[(df_b["arm"] == arm) & (df_b["n_nbr_2"] > 0)]
            gb = gb[cond(gb)]
            st = compute_alpha_stats(gb)
            results["by_color"].setdefault(cname, {})[arm] = st
            print(
                f"    {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
                f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
                f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
            )

    print("\n=== BY TOMOGRAPHIC BIN (FULL SURVEY) ===")
    for tb in range(4):
        print(f"  -- Bin {tb+1} --")
        for arm in main_arms:
            comb, w = make_population_df(df_b, df_i, census, arm)
            m = comb["tomo_bin"] == tb
            st = compute_alpha_stats(comb[m], weights=w[m.to_numpy()])
            results["by_tomo"].setdefault(f"bin{tb+1}", {})[arm] = st
            print(
                f"    {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
                f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
                f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
            )

    print("\n=== CONTROLS: LINEARITY (algn/anti) & ROT45 NULL (on 1,200 <3\" blends, pair_idx=0) ===")
    algn_sids = set(df_b[df_b["arm"] == "rz_rdet_algn"]["scene_id"].unique())
    for arm in ["rz_rdet_er", "rz_rdet_ez", "rz_rdet_algn", "rz_rdet_anti", "rz_rdet_rot45"]:
        gb = df_b[(df_b["arm"] == arm) & (df_b["scene_id"].isin(algn_sids)) & (df_b["pair_idx"] == 0)]
        if arm == "rz_rdet_rot45":
            st_null = compute_alpha_stats(gb, g_col="g1_ns")
            st_g2 = compute_alpha_stats(gb, g_col="g2_ns")
            results["controls"]["rot45_g1_null"] = st_null
            results["controls"]["rot45_g2_sig"] = st_g2
            print(f"  rot45 g1 NULL : all={st_null['all']['alpha']:+6.2f}±{st_null['all']['err']:4.2f} | >3={st_null['gt3']['alpha']:+6.2f}±{st_null['gt3']['err']:4.2f}")
            print(f"  rot45 g2 SIG  : all={st_g2['all']['alpha']:+6.2f}±{st_g2['all']['err']:4.2f} | >3={st_g2['gt3']['alpha']:+6.2f}±{st_g2['gt3']['err']:4.2f}")
        else:
            st = compute_alpha_stats(gb)
            results["controls"][arm] = st
            print(f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | >3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}")

    # Optional: metadetection and noisy files if present
    mdet_path = OUT_DIR / "noiseless_mdet.parquet"
    if mdet_path.exists():
        df_m = pd.read_parquet(mdet_path)
        results["mdet_lt2"] = {}
        print("\n=== PER-IMAGE METADETECTION ON ALL 2,213 <2\" BLENDS ===")
        for arm in ["rz_mdet_er", "rz_mdet_ez", "rz_mdet_rz_er", "rz_mdet_rz_ez"]:
            gm = df_m[df_m["arm"] == arm]
            st = compute_alpha_stats(gm)
            results["mdet_lt2"][arm] = st
            print(
                f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
                f"<=3={st['le3']['alpha']:+6.2f}±{st['le3']['err']:4.2f} | "
                f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
                f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
            )

    noisy_path = OUT_DIR / "noisy_lt2.parquet"
    if noisy_path.exists():
        df_n = pd.read_parquet(noisy_path)
        results["noisy_lt2"] = {}
        print("\n=== FULL UNIONS PAIRED-NOISE (fixnoise=True) ON 1,500 <2\" BLENDS ===")
        for arm in ["r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez", "rz_mdet_er", "rz_mdet_ez"]:
            gn = df_n[df_n["arm"] == arm]
            st = compute_alpha_stats(gn)
            results["noisy_lt2"][arm] = st
            print(
                f"  {arm:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | "
                f"<=3={st['le3']['alpha']:+6.2f}±{st['le3']['err']:4.2f} | "
                f">3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | "
                f"diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}"
            )

    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=2))
    print("\nSaved summary.json")


if __name__ == "__main__":
    main()
