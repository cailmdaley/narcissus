"""Fetch DES Y6 nepoch_i (full catalogue) and stratified 6% sheared-arm response sums
at nside=1024 RING via HTTP range reads from OSN.

Total network transfer: ~0.56 GB (nepoch_i) + ~1.07 GB (6% stratified 1p/1m/2p/2m) = ~1.63 GB.
Peak memory: < 1 GB (processes one tomographic bin at a time).
"""
import concurrent.futures as cf
import json
import os
import time
import urllib.request

import healpy as hp
import numpy as np
import pyarrow.parquet as pq

SP_DIR = os.path.expanduser("~/data/public/des/y6-sp-maps")
DES_DIR = os.path.expanduser(
    "~/nibi_mirror/project/6001537/cmurray/epona_holiday_kit_dec2026/04_desy6_and_hydrosims"
)
LAYOUT_PATH = os.path.join(SP_DIR, "hdf5_layout.json")
RESP_JSON = os.path.join(DES_DIR, "des_y6_response.json")
NSIDE = 1024
NPIX = hp.nside2npix(NSIDE)
N_BLOCKS = 40
STRAT_FRAC = 0.06


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def get_range(url, start, end, tries=12):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) == end - start:
                return data
            err = f"short read {len(data)} != {end - start}"
        except Exception as e:
            err = repr(e)
        log("retry", k, start, end, err)
        time.sleep(min(30, 1.5 ** k))
    raise IOError(f"range {start}-{end} failed after {tries} tries")


def read_full_dataset(url, meta, pool, chunk_mb=32):
    off, nbytes = meta["offset"], meta["nbytes"]
    dt = np.dtype(meta["dtype"])
    n = meta["n"]
    step = chunk_mb << 20
    parts = [(off + s, off + min(nbytes, s + step)) for s in range(0, nbytes, step)]
    raw = b"".join(pool.map(lambda p: get_range(url, *p), parts))
    return np.frombuffer(raw, dtype=dt, count=n).astype(dt.newbyteorder("="))


def read_stratified_dataset(url, meta, slices, pool):
    off = meta["offset"]
    dt = np.dtype(meta["dtype"])
    itemsize = dt.itemsize
    parts = [(off + a * itemsize, off + b * itemsize) for a, b in slices]
    chunks = list(pool.map(lambda p: get_range(url, *p), parts))
    raw = b"".join(chunks)
    total_n = sum(b - a for a, b in slices)
    return np.frombuffer(raw, dtype=dt, count=total_n).astype(dt.newbyteorder("="))


def make_stratified_slices(n, n_blocks=N_BLOCKS, frac=STRAT_FRAC):
    step = n // n_blocks
    blen = max(1, int(round(step * frac)))
    return [(i * step, min(n, i * step + blen)) for i in range(n_blocks)]


def fetch_nepoch(layout, pool):
    out_path = os.path.join(SP_DIR, "y6_nepoch_i_1024_RING.npz")
    if os.path.exists(out_path):
        log("nepoch map already exists:", out_path)
        return
    url = layout["url"]
    w_tot = np.zeros(NPIX, dtype=np.float64)
    wnep_tot = np.zeros(NPIX, dtype=np.float64)
    cnt_tot = np.zeros(NPIX, dtype=np.int64)
    for b in range(4):
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        t = pq.read_table(pq_path, columns=["ra", "dec", "w"])
        ra = t["ra"].to_numpy().astype(np.float64)
        dec = t["dec"].to_numpy().astype(np.float64)
        w = t["w"].to_numpy().astype(np.float64)
        del t
        pix = hp.ang2pix(NSIDE, ra, dec, lonlat=True)
        del ra, dec
        nep = read_full_dataset(url, layout["datasets"][f"noshear/tomo_bin_{b}/nepoch_i"], pool)
        assert nep.size == w.size, f"bin {b} size mismatch {nep.size} != {w.size}"
        w_tot += np.bincount(pix, weights=w, minlength=NPIX)
        wnep_tot += np.bincount(pix, weights=w * nep.astype(np.float64), minlength=NPIX)
        cnt_tot += np.bincount(pix, minlength=NPIX)
        log(f"nepoch_i bin {b}: n={nep.size}, mean={np.average(nep, weights=w):.3f}")
        del pix, w, nep
    fp = np.flatnonzero(cnt_tot > 0)
    nepoch_wmean = wnep_tot[fp] / w_tot[fp]
    np.savez(
        out_path,
        pix=fp.astype(np.int32),
        nside=np.int32(NSIDE),
        w=w_tot[fp],
        w_nepoch=wnep_tot[fp],
        count=cnt_tot[fp],
        nepoch_wmean=nepoch_wmean,
    )
    log(
        f"Saved {out_path}: {fp.size} pixels, "
        f"median nepoch_i={np.median(nepoch_wmean):.2f}, "
        f"min/max={nepoch_wmean.min():.2f}/{nepoch_wmean.max():.2f}"
    )


def fetch_sheared_arms(layout, pool):
    out_path = os.path.join(SP_DIR, "y6_sheared_arms_strat6pct_1024_RING.npz")
    if os.path.exists(out_path):
        log("sheared arms map already exists:", out_path)
        return
    url = layout["url"]
    ref = json.load(open(RESP_JSON))
    # Accumulate per-bin per-arm pixel sums on a unified active pixel set
    bin_maps = {}
    used = np.zeros(NPIX, dtype=bool)
    bytes_read = 0
    for b in range(4):
        bin_maps[b] = {}
        glob = {}
        for arm in ("1p", "1m", "2p", "2m"):
            gcol = "gauss_g_1" if arm[0] == "1" else "gauss_g_2"
            m_ra = layout["datasets"][f"{arm}/tomo_bin_{b}/ra"]
            slices = make_stratified_slices(m_ra["n"])
            ra = read_stratified_dataset(url, m_ra, slices, pool)
            dec = read_stratified_dataset(url, layout["datasets"][f"{arm}/tomo_bin_{b}/dec"], slices, pool)
            w = read_stratified_dataset(url, layout["datasets"][f"{arm}/tomo_bin_{b}/w"], slices, pool)
            g = read_stratified_dataset(url, layout["datasets"][f"{arm}/tomo_bin_{b}/{gcol}"], slices, pool)
            bytes_read += ra.nbytes * 4
            pix = hp.ang2pix(NSIDE, ra, dec, lonlat=True)
            del ra, dec
            w_pix = np.bincount(pix, weights=w, minlength=NPIX)
            we_pix = np.bincount(pix, weights=w * g, minlength=NPIX)
            used |= w_pix > 0
            bin_maps[b][f"{arm}_w"] = w_pix
            bin_maps[b][f"{arm}_we"] = we_pix
            glob[f"{arm}_sw"] = float(w.sum())
            glob[f"{arm}_swe"] = float((w * g).sum())
            log(f"  bin {b} arm {arm}: n={w.size}, mean_g={glob[f'{arm}_swe']/glob[f'{arm}_sw']:+.6f}")
            del pix, w, g
        R11 = (glob["1p_swe"] / glob["1p_sw"] - glob["1m_swe"] / glob["1m_sw"]) / 0.02
        R22 = (glob["2p_swe"] / glob["2p_sw"] - glob["2m_swe"] / glob["2m_sw"]) / 0.02
        R = 0.5 * (R11 + R22)
        R_ref = ref["bins"][str(b)]["R"]
        log(
            f"sheared bin {b}: R11={R11:.5f} R22={R22:.5f} R={R:.5f} "
            f"(ref={R_ref:.5f}, diff={R - R_ref:+.5f})"
        )
    fp = np.flatnonzero(used)
    save_dict = {"pix": fp.astype(np.int32), "nside": np.int32(NSIDE), "strat_frac": np.float64(STRAT_FRAC)}
    for b in range(4):
        for k, arr in bin_maps[b].items():
            save_dict[f"b{b}_{k}"] = arr[fp].astype(np.float64)
    np.savez(out_path, **save_dict)
    log(f"Saved {out_path}: {fp.size} pixels, total sheared-arm transfer={bytes_read / 1e9:.3f} GB")


def main():
    layout = json.load(open(LAYOUT_PATH))
    with cf.ThreadPoolExecutor(8) as pool:
        fetch_nepoch(layout, pool)
        fetch_sheared_arms(layout, pool)


if __name__ == "__main__":
    main()
