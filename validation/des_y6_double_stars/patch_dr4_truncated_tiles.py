#!/usr/bin/env python3
"""Patch ESA TAP 8192-row chunk truncations in gaia_dr4_3boxes.parquet by comparing
against complete Gaia DR3 on a 1x1 deg grid across all 3 boxes, re-fetching only
deficient tiles (< 0.99 * DR3 count) with automatic verification & retry.
"""
import io
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUTDIR = os.path.expanduser("~/data/public/des/y6-psf-sample")

BOXES = [
    (0, 308.0, 320.0, -56.0, -48.0),
    (1, 30.0, 40.0, -6.0, 0.0),
    (2, 10.0, 22.0, -32.0, -24.0),
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def query_dr4_tile(ra0, ra1, dec0, dec1, min_expected, tries=12):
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
    params = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q})
    url = GAIA_TAP + "?" + params
    best = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                txt = r.read().decode("utf-8")
            df = pd.read_csv(io.StringIO(txt))
            if best is None or len(df) > len(best):
                best = df
            if len(df) >= min_expected:
                return df
            log(f"  short read [{ra0:.1f},{ra1:.1f}]x[{dec0:.1f},{dec1:.1f}]: got {len(df)} < {min_expected}, retrying ({k})")
            time.sleep(min(20, 1.5 ** (k + 1)))
        except Exception as e:
            log(f"  TAP retry {k} [{ra0:.1f},{ra1:.1f}]x[{dec0:.1f},{dec1:.1f}]: {e!r}")
            time.sleep(min(30, 1.8 ** k))
    # If still short (e.g. >8000 rows in 1x1 deg), split into 0.5x0.5 deg!
    if best is None or len(best) < min_expected:
        if (ra1 - ra0) > 0.6:
            log(f"  splitting [{ra0:.1f},{ra1:.1f}]x[{dec0:.1f},{dec1:.1f}] into 0.5x0.5 deg")
            rm = 0.5 * (ra0 + ra1)
            dm = 0.5 * (dec0 + dec1)
            sub_min = int(min_expected * 0.20)
            parts = [
                query_dr4_tile(ra0, rm, dec0, dm, sub_min),
                query_dr4_tile(rm, ra1, dec0, dm, sub_min),
                query_dr4_tile(ra0, rm, dm, dec1, sub_min),
                query_dr4_tile(rm, ra1, dm, dec1, sub_min),
            ]
            return pd.concat(parts, ignore_index=True)
    return best


def main():
    p4 = os.path.join(OUTDIR, "gaia_dr4_3boxes.parquet")
    p3 = os.path.join(OUTDIR, "gaia_dr3_3boxes.parquet")
    g4 = pd.read_parquet(p4)
    g3 = pd.read_parquet(p3, columns=["ra", "dec", "box_id"])

    # Identify deficient 1x1 deg tiles across all 3 boxes
    todo = []
    for bid, r0, r1, d0, d1 in BOXES:
        b4 = g4[g4["box_id"] == bid]
        b3 = g3[g3["box_id"] == bid]
        re = np.arange(r0, r1 + 0.01, 1.0)
        de = np.arange(d0, d1 + 0.01, 1.0)
        for i in range(len(re) - 1):
            for j in range(len(de) - 1):
                n4 = int(((b4.ra >= re[i]) & (b4.ra < re[i + 1]) & (b4.dec >= de[j]) & (b4.dec < de[j + 1])).sum())
                n3 = int(((b3.ra >= re[i]) & (b3.ra < re[i + 1]) & (b3.dec >= de[j]) & (b3.dec < de[j + 1])).sum())
                if n3 > 100 and n4 < int(0.98 * n3):
                    todo.append((bid, re[i], re[i + 1], de[j], de[j + 1], n4, n3))

    log(f"Found {len(todo)} deficient 1x1 deg DR4 tiles across all 3 boxes.")
    if not todo:
        log("Nothing to patch!")
        return

    new_dfs = []
    for k, (bid, ra0, ra1, dec0, dec1, n4, n3) in enumerate(todo, 1):
        df = query_dr4_tile(ra0, ra1, dec0, dec1, min_expected=int(0.98 * n3))
        df["box_id"] = np.int8(bid)
        new_dfs.append(df)
        if k % 5 == 0 or k == len(todo):
            log(f"  patched {k}/{len(todo)} tiles (last box={bid} [{ra0:.0f},{ra1:.0f}]x[{dec0:.0f},{dec1:.0f}]: {n4} -> {len(df)} vs DR3 {n3})")

    patched = pd.concat([g4] + new_dfs, ignore_index=True).drop_duplicates(subset=["source_id"])
    patched.to_parquet(p4, compression="zstd", index=False)
    log(f"Updated {p4}: {len(g4):,} -> {len(patched):,} unique sources ({os.path.getsize(p4)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
