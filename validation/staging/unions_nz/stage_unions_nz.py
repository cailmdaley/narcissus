#!/usr/bin/env python3
"""Stage a contiguous ~203 deg^2 UNIONS DR6 + CANFAR HATS zensus/20261122 subset.

Patch: RA in [200.0, 233.0] deg, Dec in [47.0, 57.0] deg (202.9 deg^2, zero
missing UNIONS DR6 ugriz tiles, containing EGS DEEP2/DEEP3 plus full DESI DR1
and SDSS DR17/BOSS/eBOSS overlap).

Downloads sequentially from CANFAR using ~/.ssl/cadcproxy.pem, records exact
URIs, byte sizes, row counts, and SHA-256 checksums, and writes compact Parquet
files under $SCRATCH/unions-nz/staged/ so downstream JAX/TreeCorr compute jobs
need only numpy + pyarrow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import ssl
import time
import urllib.request
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits

RA_MIN, RA_MAX = 202.0, 226.0
DEC_MIN, DEC_MAX = 42.0, 54.5

CANFAR_BASE = "https://ws-uv.canfar.net/arc/files/projects"
ZENSUS_VER = "20261122"
ZENSUS_PREFIX = f"hats/zensus/{ZENSUS_VER}/zensus_{ZENSUS_VER}/dataset/Norder=5"
UNIONS_PREFIX = "unions/catalogues/unions/GAaP_photometry/UNIONS_DR6"

SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "unions-nz"
CERT = str(Path.home() / ".ssl" / "cadcproxy.pem")

UNIONS_COLS = [
    "SeqNr",
    "ALPHA_J2000",
    "DELTA_J2000",
    "MAG_AUTO",
    "MAGERR_AUTO",
    "FLUX_RADIUS",
    "MU_MAX",
    "A_WORLD",
    "B_WORLD",
    "Flag",
    "MAG_GAAP_u",
    "MAG_GAAP_g",
    "MAG_GAAP_r",
    "MAG_GAAP_i",
    "MAG_GAAP_z",
    "MAG_GAAP_z2",
    "MAGERR_GAAP_u",
    "MAGERR_GAAP_g",
    "MAGERR_GAAP_r",
    "MAGERR_GAAP_i",
    "MAGERR_GAAP_z",
    "MAGERR_GAAP_z2",
    "FLUX_GAAP_u",
    "FLUX_GAAP_g",
    "FLUX_GAAP_r",
    "FLUX_GAAP_i",
    "FLUX_GAAP_z",
    "FLUX_GAAP_z2",
    "FLUXERR_GAAP_u",
    "FLUXERR_GAAP_g",
    "FLUXERR_GAAP_r",
    "FLUXERR_GAAP_i",
    "FLUXERR_GAAP_z",
    "FLUXERR_GAAP_z2",
    "FLAG_GAAP_u",
    "FLAG_GAAP_g",
    "FLAG_GAAP_r",
    "FLAG_GAAP_i",
    "FLAG_GAAP_z",
    "FLAG_GAAP_z2",
    "Z_B",
    "Z_B_MIN",
    "Z_B_MAX",
    "ODDS",
    "CHI_SQUARED_BPZ",
]

ZENSUS_COLS = [
    "cluster_id",
    "ra",
    "dec",
    "pos_err",
    "zspec",
    "zspec_err",
    "wspec",
    "_wspec_calibrated",
    "ref",
    "spec_refs",
    "zphot",
    "prob_gal",
    "prob_str",
    "prob_agn",
    "conflict_zspec",
    "spec_count",
    "spec_family_count",
    "healpix",
]


def make_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.load_cert_chain(certfile=CERT)
    return ctx


def download_sequential(ctx: ssl.SSLContext, url: str, dest: Path, retries: int = 6) -> tuple[int, str]:
    """Download url to dest atomically, returning (n_bytes, sha256_hex)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            h = hashlib.sha256()
            nbytes = 0
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, context=ctx, timeout=300) as r:
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        h.update(chunk)
                        nbytes += len(chunk)
            tmp.replace(dest)
            return nbytes, h.hexdigest()
        except Exception as exc:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise
            wait = min(30, 2**attempt)
            print(f"  retry {attempt}/{retries} for {url} after {exc!r} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
            n += len(buf)
    return n, h.hexdigest()


def patch_zensus_pixels(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float) -> list[int]:
    ra_g = np.linspace(ra_lo - 0.3, ra_hi + 0.3, 400)
    dec_g = np.linspace(dec_lo - 0.3, dec_hi + 0.3, 200)
    rr, dd = np.meshgrid(ra_g, dec_g)
    pix = np.unique(hp.ang2pix(32, rr.ravel(), dd.ravel(), nest=True, lonlat=True))
    return [int(p) for p in sorted(pix)]


def patch_unions_tiles(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float) -> list[tuple[int, int]]:
    tiles = []
    iy_lo = int(math.floor(dec_lo * 2.0 + 180.0 + 0.5))
    iy_hi = int(math.ceil(dec_hi * 2.0 + 180.0 - 0.5))
    for iy in range(iy_lo, iy_hi + 1):
        dec_c = (iy - 180) * 0.5
        d_ra = 0.5 / math.cos(math.radians(dec_c))
        ix_lo = math.floor(ra_lo / d_ra + 0.5)
        ix_hi = math.ceil(ra_hi / d_ra - 0.5)
        for ix in range(ix_lo, ix_hi + 1):
            tiles.append((ix, iy))
    return tiles


def stage_zensus(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float) -> None:
    pixels = patch_zensus_pixels(ra_lo, ra_hi, dec_lo, dec_hi)
    raw_dir = SCRATCH / "raw" / "zensus_20261122"
    staged_dir = SCRATCH / "staged"
    raw_dir.mkdir(parents=True, exist_ok=True)
    staged_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = staged_dir / "zensus_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}

    session = make_ssl_context()
    t0 = time.perf_counter()
    print(f"Staging {len(pixels)} zensus/{ZENSUS_VER} Norder=5 partitions for RA=[{ra_lo},{ra_hi}], Dec=[{dec_lo},{dec_hi}]", flush=True)

    tables = []
    total_raw_rows = 0
    total_raw_bytes = 0
    for idx, pix in enumerate(pixels, 1):
        dir_id = (pix // 10000) * 10000
        rel = f"{ZENSUS_PREFIX}/Dir={dir_id}/Npix={pix}/catalog.parquet"
        url = f"{CANFAR_BASE}/{rel}"
        dest = raw_dir / f"Npix={pix}.parquet"
        key = str(pix)
        if dest.exists() and key in manifest["files"] and manifest["files"][key].get("bytes") == dest.stat().st_size:
            nbytes = manifest["files"][key]["bytes"]
            digest = manifest["files"][key]["sha256"]
        else:
            if dest.exists():
                nbytes, digest = sha256_file(dest)
            else:
                nbytes, digest = download_sequential(session, url, dest)
            manifest["files"][key] = {
                "uri": f"vos://cadc.nrc.ca~arc/projects/{rel}",
                "url": url,
                "local": str(dest),
                "bytes": nbytes,
                "sha256": digest,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2))

        total_raw_bytes += nbytes
        t = pq.read_table(dest, columns=ZENSUS_COLS)
        n_raw = t.num_rows
        total_raw_rows += n_raw
        manifest["files"][key]["raw_rows"] = n_raw

        ra = t["ra"].to_numpy()
        dec = t["dec"].to_numpy()
        zspec = t["zspec"].to_numpy()
        in_box = (
            (ra >= ra_lo) & (ra <= ra_hi)
            & (dec >= dec_lo) & (dec <= dec_hi)
            & np.isfinite(zspec) & (zspec > 0.002)
        )
        n_sel = int(np.count_nonzero(in_box))
        manifest["files"][key]["spec_rows_in_box"] = n_sel
        if n_sel > 0:
            tables.append(t.filter(pa.array(in_box)))
        if idx % 10 == 0 or idx == len(pixels):
            el = time.perf_counter() - t0
            print(f"  [{idx:2d}/{len(pixels)}] Npix={pix} raw={n_raw} spec_in_box={n_sel} cum_MB={total_raw_bytes/1e6:.1f} ({el:.1f}s)", flush=True)

    combined = pa.concat_tables(tables)
    out_path = staged_dir / "zensus_20261122_specz_patch.parquet"
    pq.write_table(combined, out_path, compression="zstd", compression_level=3)
    out_bytes, out_sha = sha256_file(out_path)

    # Summary stats
    ra = combined["ra"].to_numpy()
    dec = combined["dec"].to_numpy()
    zs = combined["zspec"].to_numpy()
    ws = combined["wspec"].to_numpy()
    pg = combined["prob_gal"].to_numpy()
    cf = combined["conflict_zspec"].to_numpy()
    sref = np.array(combined["spec_refs"].to_pylist(), dtype=object)

    clean = (ws >= 0.95) & (~cf) & (pg >= 0.5)
    desi = clean & np.array(["desi_dr1" in str(x) for x in sref])
    sdss = clean & np.array(["sdss_specobj_dr17-legacy" in str(x) for x in sref])
    deep23 = clean & np.array([("deep2_final" in str(x)) or ("deep3_final" in str(x)) for x in sref])

    manifest["summary"] = {
        "version": ZENSUS_VER,
        "ra_range": [ra_lo, ra_hi],
        "dec_range": [dec_lo, dec_hi],
        "n_pixels": len(pixels),
        "total_raw_bytes": total_raw_bytes,
        "total_raw_rows": total_raw_rows,
        "staged_file": str(out_path),
        "staged_bytes": out_bytes,
        "staged_sha256": out_sha,
        "staged_spec_rows": combined.num_rows,
        "clean_gal_rows": int(clean.sum()),
        "clean_desi_dr1_rows": int(desi.sum()),
        "clean_sdss_dr17_rows": int(sdss.sum()),
        "clean_deep23_rows": int(deep23.sum()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("\n=== Zensus staging complete ===", flush=True)
    print(json.dumps(manifest["summary"], indent=2), flush=True)


def stage_unions(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float, keep_raw: bool = False) -> None:
    tiles = patch_unions_tiles(ra_lo, ra_hi, dec_lo, dec_hi)
    raw_dir = SCRATCH / "raw" / "unions_dr6_tmp"
    tile_pq_dir = SCRATCH / "staged" / "unions_tiles"
    staged_dir = SCRATCH / "staged"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tile_pq_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = staged_dir / "unions_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}

    session = make_ssl_context()
    t0 = time.perf_counter()
    print(f"Staging {len(tiles)} UNIONS DR6 tiles for RA=[{ra_lo},{ra_hi}], Dec=[{dec_lo},{dec_hi}]", flush=True)

    total_raw_bytes = 0
    total_raw_rows = 0
    total_kept_rows = 0
    for idx, (ix, iy) in enumerate(tiles, 1):
        tile_name = f"UNIONS.{ix:03d}.{iy:03d}"
        rel = f"{UNIONS_PREFIX}/{tile_name}/{tile_name}_ugriz_photoz_ext.cat"
        url = f"{CANFAR_BASE}/{rel}"
        pq_dest = tile_pq_dir / f"{tile_name}.parquet"

        if pq_dest.exists() and tile_name in manifest["files"]:
            rec = manifest["files"][tile_name]
            total_raw_bytes += rec["raw_bytes"]
            total_raw_rows += rec["raw_rows"]
            total_kept_rows += rec["kept_rows"]
            continue

        raw_dest = raw_dir / f"{tile_name}_ugriz_photoz_ext.cat"
        nbytes, digest = download_sequential(session, url, raw_dest)
        total_raw_bytes += nbytes

        # Extract compact columns + deduplicate to unique tile territory
        dec_c = (iy - 180) * 0.5
        d_ra = 0.5 / math.cos(math.radians(dec_c))
        ra_c = ix * d_ra
        ra_t_lo = max(ra_lo, ra_c - 0.5 * d_ra)
        ra_t_hi = min(ra_hi, ra_c + 0.5 * d_ra)
        dec_t_lo = max(dec_lo, dec_c - 0.25)
        dec_t_hi = min(dec_hi, dec_c + 0.25)

        with fits.open(raw_dest, memmap=False) as hdul:
            d = hdul[1].data
            n_raw = len(d)
            ra = np.asarray(d["ALPHA_J2000"], dtype=np.float64)
            dec = np.asarray(d["DELTA_J2000"], dtype=np.float64)
            own = (ra >= ra_t_lo) & (ra < ra_t_hi) & (dec >= dec_t_lo) & (dec < dec_t_hi)
            # Keep objects with at least r-band detected and finite position
            mag_r = np.asarray(d["MAG_GAAP_r"], dtype=np.float32)
            own &= np.isfinite(mag_r) & (mag_r > 0.0) & (mag_r < 50.0)
            rows_idx = np.flatnonzero(own)

            cols = {}
            for c in UNIONS_COLS:
                if c in d.names:
                    arr = np.asarray(d[c][rows_idx])
                    cols[c] = pa.array(arr.astype(arr.dtype.newbyteorder("=")))
            cols["tile_ix"] = pa.array(np.full(len(rows_idx), ix, dtype=np.int16))
            cols["tile_iy"] = pa.array(np.full(len(rows_idx), iy, dtype=np.int16))
            tab = pa.table(cols)

        pq_tmp = pq_dest.with_suffix(".parquet.tmp")
        pq.write_table(tab, pq_tmp, compression="zstd", compression_level=3)
        pq_tmp.replace(pq_dest)
        if not keep_raw and raw_dest.exists():
            raw_dest.unlink()

        total_raw_rows += n_raw
        total_kept_rows += len(rows_idx)
        manifest["files"][tile_name] = {
            "uri": f"vos://cadc.nrc.ca~arc/projects/{rel}",
            "url": url,
            "raw_bytes": nbytes,
            "raw_sha256": digest,
            "raw_rows": n_raw,
            "kept_rows": int(len(rows_idx)),
            "parquet_bytes": pq_dest.stat().st_size,
        }
        if idx % 10 == 0 or idx == len(tiles):
            tmp_m = manifest_path.with_suffix(".json.tmp")
            tmp_m.write_text(json.dumps(manifest, indent=2))
            tmp_m.replace(manifest_path)
            el = time.perf_counter() - t0
            rate = (total_raw_bytes / 1e6) / max(el, 1e-3)
            print(
                f"  [{idx:3d}/{len(tiles)}] {tile_name} raw={n_raw} kept={len(rows_idx)} "
                f"cum_raw={total_raw_bytes/1e9:.2f}GB ({rate:.2f} MB/s, {el/60:.1f} min)",
                flush=True,
            )

    manifest_path.write_text(json.dumps(manifest, indent=2))

    # Concatenate into one clean Parquet file for fast Slurm loading
    print("Merging per-tile Parquet files into single staged table...", flush=True)
    out_path = staged_dir / "unions_dr6_patch.parquet"
    writer = None
    merged_rows = 0
    for ix, iy in tiles:
        p = tile_pq_dir / f"UNIONS.{ix:03d}.{iy:03d}.parquet"
        tab = pq.read_table(p)
        if writer is None:
            writer = pq.ParquetWriter(out_path, tab.schema, compression="zstd", compression_level=3)
        writer.write_table(tab)
        merged_rows += tab.num_rows
    if writer is not None:
        writer.close()

    out_bytes, out_sha = sha256_file(out_path)
    area_deg2 = (ra_hi - ra_lo) * (math.sin(math.radians(dec_hi)) - math.sin(math.radians(dec_lo))) * (180.0 / math.pi)
    manifest["summary"] = {
        "ra_range": [ra_lo, ra_hi],
        "dec_range": [dec_lo, dec_hi],
        "area_deg2": area_deg2,
        "n_tiles": len(tiles),
        "total_raw_bytes": total_raw_bytes,
        "total_raw_rows": total_raw_rows,
        "merged_rows": merged_rows,
        "staged_file": str(out_path),
        "staged_bytes": out_bytes,
        "staged_sha256": out_sha,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("\n=== UNIONS DR6 staging complete ===", flush=True)
    print(json.dumps(manifest["summary"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["zensus", "unions", "all"], required=True)
    parser.add_argument("--ra-min", type=float, default=RA_MIN)
    parser.add_argument("--ra-max", type=float, default=RA_MAX)
    parser.add_argument("--dec-min", type=float, default=DEC_MIN)
    parser.add_argument("--dec-max", type=float, default=DEC_MAX)
    args = parser.parse_args()

    if args.stage in ("zensus", "all"):
        stage_zensus(args.ra_min, args.ra_max, args.dec_min, args.dec_max)
    if args.stage in ("unions", "all"):
        stage_unions(args.ra_min, args.ra_max, args.dec_min, args.dec_max)


if __name__ == "__main__":
    main()
