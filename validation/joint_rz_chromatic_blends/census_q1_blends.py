"""Census of chromatic (<2" and 2-5") galaxy-galaxy blends in Euclid Q1 EDF-N.

Quantifies color contrast Delta(r-z) = (r-z)_nbr - (r-z)_pri, r-faint/z-bright
neighbours undetected in CFIS r (r >= 24.5, z < 24.0), and same-z vs cross-z
fractions across UNIONS's 4 tomographic bins.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ZP = 23.9
TOMO_BINS = [
    ("bin1 (0.10-0.38)", 0.10, 0.38),
    ("bin2 (0.38-0.55)", 0.38, 0.55),
    ("bin3 (0.55-0.75)", 0.55, 0.75),
    ("bin4 (0.75-1.20)", 0.75, 1.20),
]


def main():
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    u = pq.read_table(
        base / "edfn_mer_ugrizYJH.parquet",
        columns=["object_id", "ra", "dec", "point_like_prob", "fr", "er", "fz", "ez"],
    ).to_pandas()
    z = pq.read_table(base / "edfn_phz.parquet").to_pandas()

    # Check overlap
    print(f"Total morph: {len(m)}, ugriz: {len(u)}, phz: {len(z)}")
    print(f"ugriz RA range: [{u['ra'].min():.3f}, {u['ra'].max():.3f}], Dec: [{u['dec'].min():.3f}, {u['dec'].max():.3f}]")
    print(f"morph RA range: [{m['ra'].min():.3f}, {m['ra'].max():.3f}], Dec: [{m['dec'].min():.3f}, {m['dec'].max():.3f}]")

    # Merge morph + ugriz + phz on object_id (keeping all morph sources)
    df = m.merge(u[["object_id", "fr", "er", "fz", "ez"]], on="object_id", how="inner")
    df = df.merge(z[["object_id", "phz_median"]], on="object_id", how="left")
    print(f"Joined morph+ugriz: {len(df)}")

    # Compute mags safely
    fr = np.asarray(df["fr"], dtype=np.float64)
    fz = np.asarray(df["fz"], dtype=np.float64)
    mag_r = np.where(fr > 0, ZP - 2.5 * np.log10(np.maximum(fr, 1e-12)), 99.0)
    mag_z = np.where(fz > 0, ZP - 2.5 * np.log10(np.maximum(fz, 1e-12)), 99.0)
    df["mag_r"] = mag_r
    df["mag_z"] = mag_z
    df["rz"] = mag_r - mag_z

    # Exclude stars for primaries, keep all galaxies (and check stars separately)
    is_gal = (df["point_like_prob"] < 0.1) & np.isfinite(df["ra"]) & np.isfinite(df["dec"])
    gals = df[is_gal].reset_index(drop=True)
    print(f"Galaxies (point_like_prob < 0.1): {len(gals)}")
    print(f"  r < 24.5: {(gals['mag_r'] < 24.5).sum()}")
    print(f"  r >= 24.5 & z < 24.0 (r-dropout / z-bright!): {((gals['mag_r'] >= 24.5) & (gals['mag_z'] < 24.0)).sum()}")
    print(f"  r >= 24.5 & z < 24.5: {((gals['mag_r'] >= 24.5) & (gals['mag_z'] < 24.5)).sum()}")

    # Tangent-plane projection in arcsec
    ra0 = np.median(gals["ra"])
    dec0 = np.median(gals["dec"])
    cosd = np.cos(np.deg2rad(dec0))
    x = (gals["ra"].to_numpy() - ra0) * cosd * 3600.0
    y = (gals["dec"].to_numpy() - dec0) * 3600.0
    coords = np.column_stack([x, y])
    tree = cKDTree(coords)

    # UNIONS primary selection
    pri_mask = (
        (gals["mag_r"] >= 19.0)
        & (gals["mag_r"] <= 24.5)
        & (gals["fz"] > 0)
        & np.isfinite(gals["sersic_re"])
        & (gals["sersic_re"] >= 0.08)
        & (gals["sersic_re"] <= 1.8)
        & np.isfinite(gals["phz_median"])
        & (gals["phz_median"] >= 0.10)
        & (gals["phz_median"] < 1.20)
    )
    pri_idx = np.where(pri_mask)[0]
    print(f"\nUNIONS-like primaries (19<=r<=24.5, 0.1<=z<1.2): {len(pri_idx)}")

    # Find neighbours within 5 arcsec
    nbr_lists = tree.query_ball_point(coords[pri_idx], r=5.0)

    n_has_lt2 = 0
    n_has_2_5 = 0
    n_has_rdrop_lt2 = 0
    n_has_rdrop_2_5 = 0
    pairs_lt2 = []
    pairs_2_5 = []

    phz = gals["phz_median"].to_numpy()
    mr = gals["mag_r"].to_numpy()
    mz = gals["mag_z"].to_numpy()
    fr_arr = gals["fr"].to_numpy()
    fz_arr = gals["fz"].to_numpy()

    for k, i in enumerate(pri_idx):
        has_lt2 = False
        has_2_5 = False
        has_rdrop_lt2 = False
        has_rdrop_2_5 = False
        for j in nbr_lists[k]:
            if j == i:
                continue
            d = float(np.hypot(x[j] - x[i], y[j] - y[i]))
            if d < 0.05:
                continue
            dz = abs(phz[j] - phz[i]) if (np.isfinite(phz[j]) and np.isfinite(phz[i])) else np.nan
            same_z = (dz < 0.10) if np.isfinite(dz) else False
            r_drop = (mr[j] >= 24.5) and (mz[j] < 24.0)
            drz = (mr[j] - mz[j]) - (mr[i] - mz[i]) if (mr[j] < 50 and mz[j] < 50) else np.nan
            rec = (i, j, d, phz[i], phz[j], same_z, mr[i], mr[j], mz[i], mz[j], drz, r_drop,
                   fz_arr[j] / max(fz_arr[i], 1e-12), fr_arr[j] / max(fr_arr[i], 1e-12))
            if d < 2.0:
                has_lt2 = True
                if r_drop:
                    has_rdrop_lt2 = True
                pairs_lt2.append(rec)
            else:
                has_2_5 = True
                if r_drop:
                    has_rdrop_2_5 = True
                pairs_2_5.append(rec)
        n_has_lt2 += int(has_lt2)
        n_has_2_5 += int(has_2_5)
        n_has_rdrop_lt2 += int(has_rdrop_lt2)
        n_has_rdrop_2_5 += int(has_rdrop_2_5)

    n_pri = len(pri_idx)
    print(f"Primaries with <2\" neighbour: {n_has_lt2}/{n_pri} ({100*n_has_lt2/n_pri:.1f}%)")
    print(f"Primaries with 2-5\" neighbour: {n_has_2_5}/{n_pri} ({100*n_has_2_5/n_pri:.1f}%)")
    print(f"Primaries with <2\" r-dropout (r>=24.5, z<24.0): {n_has_rdrop_lt2}/{n_pri} ({100*n_has_rdrop_lt2/n_pri:.2f}%)")
    print(f"Primaries with 2-5\" r-dropout (r>=24.5, z<24.0): {n_has_rdrop_2_5}/{n_pri} ({100*n_has_rdrop_2_5/n_pri:.2f}%)")

    cols = ["i", "j", "d", "zi", "zj", "same_z", "mri", "mrj", "mzi", "mzj", "drz", "r_drop", "fz_rat", "fr_rat"]
    p2 = pd.DataFrame(pairs_lt2, columns=cols)
    p5 = pd.DataFrame(pairs_2_5, columns=cols)

    for label, sub in [("<2\" ALL", p2), ("<2\" r<24.5", p2[p2["mrj"] < 24.5]), ("<2\" r>=24.5", p2[p2["mrj"] >= 24.5]), ("2-5\" ALL", p5)]:
        drz_v = sub["drz"].dropna()
        print(
            f"\n{label}: N={len(sub)}, same_z={100*sub['same_z'].mean():.1f}%, "
            f"r_drop(z<24)={100*sub['r_drop'].mean():.1f}%, "
            f"Delta(r-z) med={drz_v.median():+.2f}, p10/p90=({drz_v.quantile(0.1):+.2f}, {drz_v.quantile(0.9):+.2f}), "
            f"frac(Delta(r-z)>+0.5)={100*(drz_v>0.5).mean():.1f}%, "
            f"med fz_rat/fr_rat={np.median(sub['fz_rat']/np.maximum(sub['fr_rat'],1e-6)):.2f}"
        )

    print("\nBy primary tomographic bin (<2\" cross-z neighbours):")
    for bname, zlo, zhi in TOMO_BINS:
        sub = p2[(p2["zi"] >= zlo) & (p2["zi"] < zhi) & (~p2["same_z"])]
        drz_v = sub["drz"].dropna()
        print(
            f"  {bname}: N={len(sub)}, r_drop={100*sub['r_drop'].mean():.1f}%, "
            f"med Delta(r-z)={drz_v.median():+.2f}, "
            f"frac(> +0.5)={100*(drz_v>0.5).mean():.1f}%, "
            f"frac(< -0.5)={100*(drz_v<-0.5).mean():.1f}%, "
            f"med (fz/fr)_nbr/(fz/fr)_pri={np.median(sub['fz_rat']/np.maximum(sub['fr_rat'],1e-6)):.2f}"
        )


if __name__ == "__main__":
    main()
