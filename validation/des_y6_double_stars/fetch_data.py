#!/usr/bin/env python3
"""Fetch DES Y6 reserve PSF stars (first 10M rows filtered to 3 sky boxes) + Gaia DR4 & DR3.

Stays well under epona's 2 GB download limit (~1.15 GB total HTTP transfer, <100 MB on disk).
"""
import concurrent.futures as cf
import io
import json
import os
import time
import urllib.parse
import urllib.request

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DES_URL = (
    "https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/"
    "y6_psf/piff_y6a2_v3_public_final.h5"
)
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUTDIR = os.path.expanduser("~/data/public/des/y6-psf-sample")

NROWS = 10_000_000  # 9.1% of 109.8M reserve rows (~1.13 GB HTTP transfer for 25 cols)
BOXES = [
    ("low_b_west", 308.0, 320.0, -56.0, -48.0),
    ("high_b_stripe82", 30.0, 40.0, -6.0, 0.0),
    ("sgp_high_b", 10.0, 22.0, -32.0, -24.0),
]

DES_COLS = [
    "RA", "DEC", "EXPNUM", "CCDNUM", "BAND",
    "T_DATA", "T_MODEL", "G1_DATA", "G1_MODEL", "G2_DATA", "G2_MODEL",
    "T4_DATA", "T4_MODEL", "G41_DATA", "G41_MODEL", "G42_DATA", "G42_MODEL",
    "G_MAG", "R_MAG", "I_MAG", "Z_MAG",
    "FLAG_COLOR", "COADD_OBJECT_ID", "GAIA_STAR", "GAIA_SOURCE_ID",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class HTTPFile(io.RawIOBase):
    def __init__(self, url, block=256 * 1024, maxblocks=256):
        self.url = url
        self.block = block
        self.cache = {}
        self.order = []
        self.maxblocks = maxblocks
        self.pos = 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["content-length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, a, b, tries=12):
        for k in range(tries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    d = r.read()
                if len(d) == b - a:
                    return d
            except Exception as e:
                log("retry", k, a, b, repr(e))
            time.sleep(min(30, 1.5 ** k))
        raise IOError(f"failed range {a}-{b}")

    def _blk(self, i):
        if i in self.cache:
            return self.cache[i]
        a = i * self.block
        b = min(self.size, a + self.block)
        d = self._get(a, b)
        self.cache[i] = d
        self.order.append(i)
        if len(self.order) > self.maxblocks:
            self.cache.pop(self.order.pop(0), None)
        return d

    def readinto(self, buf):
        n = len(buf)
        end = min(self.size, self.pos + n)
        out = memoryview(buf)
        p = self.pos
        w = 0
        while p < end:
            i = p // self.block
            d = self._blk(i)
            o = p - i * self.block
            k = min(len(d) - o, end - p)
            out[w : w + k] = d[o : o + k]
            w += k
            p += k
        self.pos = p
        return w


def get_range(url, a, b, tries=15):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = r.read()
            if len(d) == b - a:
                return d
        except Exception as e:
            log("range retry", k, a, b, repr(e))
        time.sleep(min(30, 1.5 ** k))
    raise IOError(f"failed range {a}-{b}")


def read_slice(url, ds, nrows, pool):
    off = ds.id.get_offset()
    dt = ds.dtype
    nbytes = nrows * dt.itemsize
    assert ds.chunks is None and ds.compression is None, ds.name
    step = 16 << 20  # 16 MB chunks
    parts = [(off + s, off + min(nbytes, s + step)) for s in range(0, nbytes, step)]
    buf = bytearray(nbytes)
    for (a, b), data in zip(parts, pool.map(lambda p: get_range(url, *p), parts)):
        buf[a - off : b - off] = data
    return np.frombuffer(buf, dtype=dt, count=nrows), nbytes


def fetch_des():
    out_3box = os.path.join(OUTDIR, "des_y6_piff_reserve_3boxes.parquet")
    out_fp = os.path.join(OUTDIR, "des_y6_piff_reserve_footprint100k.parquet")
    if os.path.exists(out_3box) and os.path.exists(out_fp):
        log("DES Y6 parquet already exists, skipping.")
        return

    log("Opening DES Y6 piff_y6a2_v3_public_final.h5 metadata...")
    hf = HTTPFile(DES_URL)
    f = h5py.File(hf, "r")
    g = f["reserve"]

    total_bytes = 0
    with cf.ThreadPoolExecutor(6) as pool:
        ra, nb = read_slice(DES_URL, g["RA"], NROWS, pool)
        total_bytes += nb
        dec, nb = read_slice(DES_URL, g["DEC"], NROWS, pool)
        total_bytes += nb
        ra_wrap = ra % 360.0

        box_id = np.full(NROWS, -1, dtype=np.int8)
        for bi, (name, r0, r1, d0, d1) in enumerate(BOXES):
            m = (ra_wrap >= r0) & (ra_wrap < r1) & (dec >= d0) & (dec < d1)
            box_id[m] = bi
            log(f"Box {bi} ({name}): {int(m.sum()):,} rows")

        sel = box_id >= 0
        # 100k uniform footprint subsample (every 100th row)
        fp_idx = np.arange(0, NROWS, 100)

        arrs_box = {"RA": ra_wrap[sel].astype(np.float64), "DEC": dec[sel].astype(np.float64), "BOX_ID": box_id[sel]}
        arrs_fp = {"RA": ra_wrap[fp_idx].astype(np.float64), "DEC": dec[fp_idx].astype(np.float64)}
        del ra, ra_wrap, dec, box_id

        for col in DES_COLS:
            if col in ("RA", "DEC"):
                continue
            t0 = time.time()
            x, nb = read_slice(DES_URL, g[col], NROWS, pool)
            total_bytes += nb
            if col == "BAND":
                xb = np.array([b.decode("ascii") for b in x[sel]])
                xf = np.array([b.decode("ascii") for b in x[fp_idx]])
            else:
                dt_nat = x.dtype.newbyteorder("=")
                xb = x[sel].astype(dt_nat)
                xf = x[fp_idx].astype(dt_nat)
            arrs_box[col] = xb
            arrs_fp[col] = xf
            del x
            log(f"  {col:16s} ({nb / 1e6:5.1f} MB) in {time.time() - t0:.1f}s")

    f.close()
    pq.write_table(pa.table(arrs_box), out_3box, compression="zstd")
    pq.write_table(pa.table(arrs_fp), out_fp, compression="zstd")
    log(f"Saved DES Y6 3boxes ({int(sel.sum()):,} rows) & fp100k. Total HTTP read: {total_bytes / 1e9:.3f} GB")


def query_gaia_tile(query, tries=8):
    params = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query})
    url = GAIA_TAP + "?" + params
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                txt = r.read().decode("utf-8")
            return pd.read_csv(io.StringIO(txt))
        except Exception as e:
            log("TAP retry", k, repr(e))
            time.sleep(min(30, 2 ** k))
    raise RuntimeError("TAP query failed: " + query[:120])


def fetch_gaia(release):
    out_path = os.path.join(OUTDIR, f"gaia_{release}_3boxes.parquet")
    if os.path.exists(out_path):
        log(f"Gaia {release} parquet already exists, skipping.")
        return

    pad = 0.02
    tiles = []
    for bi, (name, r0, r1, d0, d1) in enumerate(BOXES):
        # 3x4 deg sub-tiles
        r_edges = np.linspace(r0 - pad, r1 + pad, 5)
        d_edges = np.linspace(d0 - pad, d1 + pad, 3)
        for i in range(len(r_edges) - 1):
            for j in range(len(d_edges) - 1):
                tiles.append((bi, name, r_edges[i], r_edges[i + 1], d_edges[j], d_edges[j + 1]))

    log(f"Querying Gaia {release} over {len(tiles)} sub-tiles...")
    dfs = []
    for idx, (bi, name, ra0, ra1, dec0, dec1) in enumerate(tiles):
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
        df["box_id"] = np.int8(bi)
        dfs.append(df)
        if (idx + 1) % 6 == 0 or idx + 1 == len(tiles):
            log(f"  Gaia {release}: {idx + 1}/{len(tiles)} tiles done (last tile {len(df):,} rows)")

    full = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["source_id"])
    full.to_parquet(out_path, compression="zstd", index=False)
    log(f"Saved {out_path}: {len(full):,} unique sources ({os.path.getsize(out_path)/1e6:.1f} MB)")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    fetch_des()
    fetch_gaia("dr4")
    fetch_gaia("dr3")
    log("ALL FETCHES COMPLETE.")


if __name__ == "__main__":
    main()
