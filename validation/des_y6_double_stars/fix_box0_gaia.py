#!/usr/bin/env python3
"""Re-query Box 0 (low_b_west) in Gaia DR4 & DR3 with recursive subdivision so zero tiles hit the 50k TAP cap."""
import io
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUTDIR = os.path.expanduser("~/data/public/des/y6-psf-sample")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def query_gaia_tile(query, tries=10):
    params = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query})
    url = GAIA_TAP + "?" + params
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                txt = r.read().decode("utf-8")
            return pd.read_csv(io.StringIO(txt))
        except Exception as e:
            log("TAP retry", k, repr(e))
            time.sleep(min(30, 1.8 ** k))
    raise RuntimeError("TAP query failed")


def fetch_box_recursive(release, ra0, ra1, dec0, dec1, depth=0):
    if release == "dr4":
        q = (
            "SELECT s.source_id, s.ra, s.dec, s.phot_g_mean_mag, s.bp_rp, "
            "s.ruwe, s.astrometric_excess_noise, s.ipd_frac_multi_peak, "
            "s.ipd_gof_harmonic_amplitude, s.ipd_gof_harmonic_phase, s.blended, "
            "f.non_single_star, f.in_galaxy_candidates, f.in_qso_candidates "
            "FROM gaiadr4.gaia_source AS s "
            "LEFT OUTER JOIN gaiadr4.all_source_flags AS f ON s.source_id = f.source_id "
            f"WHERE s.ra >= {ra0:.5f} AND s.ra < {ra1:.5f} "
            f"AND s.dec >= {dec0:.5f} AND s.dec < {dec1:.5f}"
        )
    else:
        q = (
            "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, "
            "ruwe, astrometric_excess_noise, astrometric_excess_noise_sig, "
            "ipd_frac_multi_peak, ipd_gof_harmonic_amplitude, ipd_gof_harmonic_phase, "
            "non_single_star, duplicated_source "
            "FROM gaiadr3.gaia_source "
            f"WHERE ra >= {ra0:.5f} AND ra < {ra1:.5f} "
            f"AND dec >= {dec0:.5f} AND dec < {dec1:.5f}"
        )
    df = query_gaia_tile(q)
    if len(df) >= 48000:
        log(f"  subdividing {release} [{ra0:.2f},{ra1:.2f}]x[{dec0:.2f},{dec1:.2f}] (hit {len(df)})")
        rm = 0.5 * (ra0 + ra1)
        dm = 0.5 * (dec0 + dec1)
        return pd.concat([
            fetch_box_recursive(release, ra0, rm, dec0, dm, depth + 1),
            fetch_box_recursive(release, rm, ra1, dec0, dm, depth + 1),
            fetch_box_recursive(release, ra0, rm, dm, dec1, depth + 1),
            fetch_box_recursive(release, rm, ra1, dm, dec1, depth + 1),
        ], ignore_index=True)
    return df


def fix_release(release):
    path = os.path.join(OUTDIR, f"gaia_{release}_3boxes.parquet")
    old = pd.read_parquet(path)
    keep = old[old["box_id"] != 0].copy()
    log(f"Re-fetching Box 0 for Gaia {release} (keeping {len(keep):,} rows from Box 1+2)...")

    r_edges = np.linspace(308.0 - 0.02, 320.0 + 0.02, 7)  # 2 deg RA
    d_edges = np.linspace(-56.0 - 0.02, -48.0 + 0.02, 5)  # 2 deg Dec -> 24 sub-tiles (~25-30k each)
    dfs = []
    tot = (len(r_edges) - 1) * (len(d_edges) - 1)
    k = 0
    for i in range(len(r_edges) - 1):
        for j in range(len(d_edges) - 1):
            k += 1
            df = fetch_box_recursive(release, r_edges[i], r_edges[i + 1], d_edges[j], d_edges[j + 1])
            df["box_id"] = np.int8(0)
            dfs.append(df)
            if k % 6 == 0 or k == tot:
                log(f"  {release} Box 0: {k}/{tot} sub-tiles done (last={len(df):,})")

    b0 = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["source_id"])
    log(f"  {release} Box 0 complete: {len(b0):,} unique sources (was 400,000 truncated)")
    full = pd.concat([b0, keep], ignore_index=True).drop_duplicates(subset=["source_id"])
    full.to_parquet(path, compression="zstd", index=False)
    log(f"Updated {path}: {len(full):,} total unique sources ({os.path.getsize(path)/1e6:.1f} MB)")


if __name__ == "__main__":
    fix_release("dr4")
    fix_release("dr3")
    log("DONE.")
