"""Streaming cache builder and strict observable/truth loaders.

Writes one tile at a time (never holding more than one tile in memory) under
``/mnt/cail/unions-emu/cache/`` with ``obs/`` and ``truth/`` physically
separated into disjoint directory trees.

Observable files contain ONLY columns in ``schema.OBSERVABLES``.
Truth files contain ``TILE_UNIQUE_ID`` (for row-join verification) plus the
simulation columns in ``schema.TRUTH_COLUMNS``; rows align 1-to-1 with ``obs/``.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from .schema import (
    ALL_DATASETS,
    ARMS,
    BALROG_DATASETS,
    BALROG_INJECTION_DATASETS,
    BALROG_RESULTS_DIR,
    BALROG_TRUTH_COLUMNS,
    CACHE_DIR,
    DARK_RC2_TARS_DIR,
    DARK_RC2_TRUTH_COLUMNS,
    FLOAT64_OBSERVABLES,
    FWHM_FROM_SIGMA,
    INT_LIKE_NGMIX_COLS,
    OBSERVABLES,
    PIX_SCALE,
    REDUNDANT_T_PSF_RECONV,
    TRUTH_COLUMNS,
)
from .split import block_split, write_split

_OBSERVABLES_SET = frozenset(OBSERVABLES)
_TRUTH_SET = frozenset(TRUTH_COLUMNS)


def _compute_neighbour_features(
    ra_deg: np.ndarray, dec_deg: np.ndarray, mag_auto: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest detected neighbour distance/dmag and 2"/5" neighbour counts (same arm)."""
    n = len(ra_deg)
    dist = np.full(n, np.nan, dtype=np.float32)
    dmag = np.full(n, np.nan, dtype=np.float32)
    cnt2 = np.zeros(n, dtype=np.int16)
    cnt5 = np.zeros(n, dtype=np.int16)
    valid = np.isfinite(ra_deg) & np.isfinite(dec_deg)
    idx_valid = np.flatnonzero(valid)
    if len(idx_valid) < 2:
        return dist, dmag, cnt2, cnt5

    dec0 = float(np.median(dec_deg[idx_valid]))
    ra0 = float(np.median(ra_deg[idx_valid]))
    cos_dec = float(np.cos(np.deg2rad(dec0)))
    xy = np.column_stack(
        [
            (ra_deg[idx_valid] - ra0) * cos_dec * 3600.0,
            (dec_deg[idx_valid] - dec0) * 3600.0,
        ]
    )
    tree = cKDTree(xy)
    # k=2 returns self (d=0) and nearest other detection.
    dd, ii = tree.query(xy, k=2, workers=1)
    nn_dist = dd[:, 1].astype(np.float32)
    nn_orig = idx_valid[ii[:, 1]]
    dist[idx_valid] = nn_dist
    mag_self = mag_auto[idx_valid].astype(np.float32)
    mag_nn = mag_auto[nn_orig].astype(np.float32)
    dmag[idx_valid] = np.where(
        np.isfinite(mag_self) & np.isfinite(mag_nn), mag_nn - mag_self, np.nan
    ).astype(np.float32)

    # Counts within 2" and 5" excluding self.
    c2 = tree.query_ball_point(xy, r=2.0, return_length=True) - 1
    c5 = tree.query_ball_point(xy, r=5.0, return_length=True) - 1
    cnt2[idx_valid] = np.clip(c2, 0, 32767).astype(np.int16)
    cnt5[idx_valid] = np.clip(c5, 0, 32767).astype(np.int16)
    return dist, dmag, cnt2, cnt5


def _compute_tile_observables(
    raw: pa.Table, psf_table: pa.Table, arm: str
) -> tuple[float, float, float]:
    """Compute observable per-tile seeing FWHM (arcsec), 10-sigma depth mag, and density (deg^-2)."""
    # 1. Seeing FWHM from observable fitted PSF model T (pixel^2) in psf.parquet.
    psf_arm = psf_table.filter(pc.equal(psf_table["ARM"], arm))
    if psf_arm.num_rows == 0:
        psf_arm = psf_table.filter(pc.equal(psf_table["ARM"], ARMS[0]))
    t_psf = psf_arm["T"].to_numpy(zero_copy_only=False).astype(np.float64)
    seeing_fwhm = float(
        np.nanmedian(
            PIX_SCALE * FWHM_FROM_SIGMA * np.sqrt(np.maximum(t_psf, 0.0) / 2.0)
        )
    )

    # 2. 10-sigma depth proxy: median MAG_AUTO of primary detections with 8 <= SNR_WIN <= 12.
    prim = raw["PRIMARY"].to_numpy(zero_copy_only=False).astype(bool)
    mag = raw["MAG_AUTO"].to_numpy(zero_copy_only=False).astype(np.float64)
    snr_win = raw["SNR_WIN"].to_numpy(zero_copy_only=False).astype(np.float64)
    depth_mask = prim & np.isfinite(mag) & (snr_win >= 8.0) & (snr_win <= 12.0)
    if depth_mask.sum() >= 10:
        depth_mag = float(np.median(mag[depth_mask]))
    else:
        valid_mag = prim & np.isfinite(mag) & (mag > 15.0) & (mag < 30.0)
        depth_mag = (
            float(np.percentile(mag[valid_mag], 80))
            if valid_mag.any()
            else float("nan")
        )

    # 3. Detected primary density in deg^-2.
    ra = raw["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec = raw["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    pos_ok = prim & np.isfinite(ra) & np.isfinite(dec)
    if pos_ok.sum() >= 10:
        ra_p, dec_p = ra[pos_ok], dec[pos_ok]
        dra = (float(ra_p.max()) - float(ra_p.min())) * float(
            np.cos(np.deg2rad(np.median(dec_p)))
        )
        ddec = float(dec_p.max()) - float(dec_p.min())
        area_deg2 = max(dra * ddec, 1e-4)
        det_density = float(pos_ok.sum() / area_deg2)
    else:
        det_density = float("nan")

    return seeing_fwhm, depth_mag, det_density


def _write_compact_parquet(table: pa.Table, path: Path) -> int:
    """Write a Parquet table with zstd(3) + byte_stream_split on continuous floats."""
    path.parent.mkdir(parents=True, exist_ok=True)
    const_or_id = {
        "TILE_ID",
        "TILE_SEEING_FWHM",
        "TILE_DEPTH_MAG",
        "TILE_DET_DENSITY",
        "G1_TRUE",
        "G2_TRUE",
    }
    float_cols = [
        f.name
        for f in table.schema
        if pa.types.is_floating(f.type) and f.name not in const_or_id
    ]
    dict_cols = [f.name for f in table.schema if f.name not in float_cols]
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=3,
        use_dictionary=dict_cols,
        use_byte_stream_split=float_cols,
    )
    return path.stat().st_size


def _split_and_write_arm(
    raw: pa.Table,
    psf_table: pa.Table,
    arm: str,
    is_balrog: bool,
    obs_path: Path,
    truth_path: Path,
) -> tuple[int, int, float, float, float]:
    """Split one raw arm table into obs/ and truth/ Parquet files."""
    n = raw.num_rows
    names = set(raw.column_names)

    # Verify T_PSF_RECONV deduplication invariant: only skip storing 1P/1M/2P/2M when bit-equal.
    t_reconv_ns = raw["NGMIX_T_PSF_RECONV_NOSHEAR"].to_numpy(zero_copy_only=False)
    dedup_t_reconv = all(
        np.array_equal(
            raw[col].to_numpy(zero_copy_only=False), t_reconv_ns, equal_nan=True
        )
        for col in REDUNDANT_T_PSF_RECONV
    )

    ra = raw["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec = raw["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    mag_auto = raw["MAG_AUTO"].to_numpy(zero_copy_only=False).astype(np.float32)
    nn_dist, nn_dmag, cnt2, cnt5 = _compute_neighbour_features(ra, dec, mag_auto)
    seeing_fwhm, depth_mag, det_density = _compute_tile_observables(raw, psf_table, arm)

    derived: dict[str, pa.Array] = {
        "NEIGH_DIST_ARCSEC": pa.array(nn_dist, type=pa.float32()),
        "NEIGH_DMAG": pa.array(nn_dmag, type=pa.float32()),
        "NEIGH_COUNT_2ARCSEC": pa.array(cnt2, type=pa.int16()),
        "NEIGH_COUNT_5ARCSEC": pa.array(cnt5, type=pa.int16()),
        "TILE_SEEING_FWHM": pa.array(np.full(n, seeing_fwhm, dtype=np.float32)),
        "TILE_DEPTH_MAG": pa.array(np.full(n, depth_mag, dtype=np.float32)),
        "TILE_DET_DENSITY": pa.array(np.full(n, det_density, dtype=np.float32)),
    }

    obs_cols: dict[str, pa.Array] = {}
    for col in OBSERVABLES:
        if dedup_t_reconv and col in REDUNDANT_T_PSF_RECONV:
            continue
        if col in derived:
            obs_cols[col] = derived[col]
        elif col == "MASK_4_Stars":
            src = "MASK_4_Stars" if "MASK_4_Stars" in names else "STAR_MASK4"
            obs_cols[col] = pa.array(
                raw[src].to_numpy(zero_copy_only=False).astype(bool)
            )
        elif col in ("MASK_8_Manual", "MASK_64_r", "MASK_1024_Maximask"):
            if col in names:
                obs_cols[col] = pa.array(
                    raw[col].to_numpy(zero_copy_only=False).astype(bool)
                )
            else:
                obs_cols[col] = pa.array(np.zeros(n, dtype=bool))
        elif col in names:
            arr = raw[col]
            if col in INT_LIKE_NGMIX_COLS:
                obs_cols[col] = pa.array(
                    arr.to_numpy(zero_copy_only=False).astype(np.int32)
                )
            elif pa.types.is_floating(arr.type) and col not in FLOAT64_OBSERVABLES:
                obs_cols[col] = pa.array(
                    arr.to_numpy(zero_copy_only=False).astype(np.float32)
                )
            else:
                obs_cols[col] = arr
        else:
            raise KeyError(
                f"Expected observable column {col!r} missing from raw arm {arm}"
            )

    # Strict physical separation check before writing obs/.
    bad_obs = set(obs_cols) - _OBSERVABLES_SET
    leak_obs = set(obs_cols) & _TRUTH_SET
    if bad_obs or leak_obs:
        raise RuntimeError(
            f"Observable schema violation: bad={bad_obs}, leak={leak_obs}"
        )

    obs_table = pa.table(obs_cols)
    obs_bytes = _write_compact_parquet(obs_table, obs_path)

    # Truth table: TILE_UNIQUE_ID join key + all truth columns present.
    truth_spec = BALROG_TRUTH_COLUMNS if is_balrog else DARK_RC2_TRUTH_COLUMNS
    truth_cols: dict[str, pa.Array] = {"TILE_UNIQUE_ID": raw["TILE_UNIQUE_ID"]}
    for col in truth_spec:
        if col in names:
            arr = raw[col]
            if pa.types.is_floating(arr.type):
                truth_cols[col] = pa.array(
                    arr.to_numpy(zero_copy_only=False).astype(np.float32)
                )
            else:
                truth_cols[col] = arr
    truth_table = pa.table(truth_cols)
    truth_bytes = _write_compact_parquet(truth_table, truth_path)

    return obs_bytes, truth_bytes, seeing_fwhm, depth_mag, det_density


def build_cache(
    cache_dir: Path = CACHE_DIR,
    datasets: Iterable[str] = ALL_DATASETS,
    overwrite: bool = False,
) -> dict:
    """Stream dark-rc2 and Balrog tile tars into ``cache_dir/{obs,truth}/``.

    Holds at most one tile in memory at a time. Updates ``split.json`` when
    ``dark_rc2`` is built and writes ``manifest.json`` plus tile metadata tables.
    """
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    datasets_list = list(datasets)

    total_obs_bytes = 0
    total_truth_bytes = 0
    dataset_stats: dict[str, dict] = {}
    dark_tile_to_block: dict[str, int] = {}
    dark_meta_rows: list[dict] = []
    balrog_meta_rows: list[dict] = []

    for ds in datasets_list:
        if ds == "dark_rc2":
            tar_paths = sorted(DARK_RC2_TARS_DIR.glob("*.tar"))
            is_balrog = False
        elif ds in BALROG_DATASETS:
            tar_paths = sorted((BALROG_RESULTS_DIR / ds / "tiles").glob("*.tar"))
            is_balrog = ds in BALROG_INJECTION_DATASETS
        else:
            raise ValueError(f"Unknown dataset {ds!r}")

        ds_obs_bytes = 0
        ds_truth_bytes = 0
        ds_rows = 0

        for idx, tar_path in enumerate(tar_paths):
            tile = tar_path.stem
            obs_tile_dir = cache_dir / "obs" / ds / tile
            truth_tile_dir = cache_dir / "truth" / ds / tile
            done_marker = obs_tile_dir / ".done"

            with tarfile.open(tar_path) as tf:
                info = json.loads(tf.extractfile("info.json").read())
                block = int(info["block"])
                if ds == "dark_rc2":
                    dark_tile_to_block[tile] = block

                psf_table = pq.read_table(
                    io.BytesIO(tf.extractfile("psf.parquet").read())
                )
                psf_arm0 = psf_table.filter(pc.equal(psf_table["ARM"], ARMS[0]))
                t_psf0 = psf_arm0["T"].to_numpy(zero_copy_only=False).astype(np.float64)
                tile_fwhm = float(
                    np.nanmedian(
                        PIX_SCALE
                        * FWHM_FROM_SIGMA
                        * np.sqrt(np.maximum(t_psf0, 0.0) / 2.0)
                    )
                )

                n_rows_arms = {}
                depth_vals = []
                dens_vals = []

                for arm in ARMS:
                    obs_path = obs_tile_dir / f"{arm}.parquet"
                    truth_path = truth_tile_dir / f"{arm}.parquet"
                    if (
                        not overwrite
                        and done_marker.exists()
                        and obs_path.exists()
                        and truth_path.exists()
                    ):
                        meta = pq.read_metadata(obs_path)
                        n_rows_arms[arm] = meta.num_rows
                        ds_obs_bytes += obs_path.stat().st_size
                        ds_truth_bytes += truth_path.stat().st_size
                        t_small = pq.read_table(
                            obs_path, columns=["TILE_DEPTH_MAG", "TILE_DET_DENSITY"]
                        )
                        if t_small.num_rows > 0:
                            depth_vals.append(
                                float(t_small["TILE_DEPTH_MAG"][0].as_py())
                            )
                            dens_vals.append(
                                float(t_small["TILE_DET_DENSITY"][0].as_py())
                            )
                        continue

                    raw = pq.read_table(
                        io.BytesIO(tf.extractfile(f"{arm}.parquet").read())
                    )
                    n_rows_arms[arm] = raw.num_rows
                    ob, tb, _, dmag, dens = _split_and_write_arm(
                        raw, psf_table, arm, is_balrog, obs_path, truth_path
                    )
                    ds_obs_bytes += ob
                    ds_truth_bytes += tb
                    depth_vals.append(dmag)
                    dens_vals.append(dens)

                    # Also cache Balrog full injection truth_match tables under truth/.
                    if is_balrog:
                        tm_name = f"{arm}_truth_match.parquet"
                        if tm_name in tf.getnames():
                            tm_path = truth_tile_dir / tm_name
                            tm_raw = pq.read_table(
                                io.BytesIO(tf.extractfile(tm_name).read())
                            )
                            ds_truth_bytes += _write_compact_parquet(tm_raw, tm_path)

                done_marker.parent.mkdir(parents=True, exist_ok=True)
                done_marker.write_text("ok\n")

            mean_rows = float(np.mean(list(n_rows_arms.values())))
            ds_rows += int(sum(n_rows_arms.values()))
            meta_row = {
                "dataset": ds,
                "tile": tile,
                "block": block,
                "split": block_split(block) if ds == "dark_rc2" else "crosscheck",
                "seeing_fwhm": tile_fwhm,
                "depth_mag": float(np.nanmean(depth_vals))
                if depth_vals
                else float("nan"),
                "det_density": float(np.nanmean(dens_vals))
                if dens_vals
                else float("nan"),
                "mean_arm_rows": mean_rows,
            }
            if ds == "dark_rc2":
                dark_meta_rows.append(meta_row)
            else:
                balrog_meta_rows.append(meta_row)

            if (idx + 1) % 50 == 0 or (idx + 1) == len(tar_paths):
                elapsed = time.perf_counter() - t0
                print(
                    f"[cache] {ds}: {idx + 1}/{len(tar_paths)} tiles | "
                    f"obs={ds_obs_bytes / 1e9:.2f} GB, truth={ds_truth_bytes / 1e9:.2f} GB | "
                    f"{elapsed:.1f}s",
                    flush=True,
                )

        total_obs_bytes += ds_obs_bytes
        total_truth_bytes += ds_truth_bytes
        dataset_stats[ds] = {
            "n_tiles": len(tar_paths),
            "total_arm_rows": ds_rows,
            "obs_bytes": ds_obs_bytes,
            "truth_bytes": ds_truth_bytes,
        }

    if dark_tile_to_block and len(dark_tile_to_block) == 400:
        write_split(dark_tile_to_block)

    if dark_meta_rows:
        pq.write_table(
            pa.Table.from_pylist(dark_meta_rows), cache_dir / "tiles_dark_rc2.parquet"
        )
    if balrog_meta_rows:
        pq.write_table(
            pa.Table.from_pylist(balrog_meta_rows), cache_dir / "tiles_balrog.parquet"
        )

    total_bytes = total_obs_bytes + total_truth_bytes
    manifest = {
        "schema_version": 1,
        "cache_dir": str(cache_dir),
        "observables_count": len(OBSERVABLES),
        "truth_columns_count": len(TRUTH_COLUMNS),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 3),
        "obs_bytes": total_obs_bytes,
        "truth_bytes": total_truth_bytes,
        "datasets": dataset_stats,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_obs(
    dataset: str,
    tile: str,
    arm: str,
    columns: Iterable[str] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, np.ndarray]:
    """Load observable columns for one ``(dataset, tile, arm)`` strictly from ``obs/``.

    Raises ``ValueError`` if any requested or loaded column is outside
    ``schema.OBSERVABLES``. Expands deduplicated ``NGMIX_T_PSF_RECONV_{1P,1M,2P,2M}``
    from ``NGMIX_T_PSF_RECONV_NOSHEAR`` when requested.
    """
    if columns is not None:
        req = list(columns)
        illegal = [c for c in req if c not in _OBSERVABLES_SET]
        if illegal:
            raise ValueError(f"Columns not in OBSERVABLES allowlist: {illegal}")
    else:
        req = list(OBSERVABLES)

    path = Path(cache_dir) / "obs" / dataset / tile / f"{arm}.parquet"
    file_cols = set(pq.read_schema(path).names)
    unexpected_on_disk = file_cols - _OBSERVABLES_SET
    if unexpected_on_disk:
        raise RuntimeError(
            f"Cache file {path} contains non-observable columns: {sorted(unexpected_on_disk)}"
        )

    # Handle deduplicated NGMIX_T_PSF_RECONV_{1P,1M,2P,2M}.
    read_cols: list[str] = []
    aliases: dict[str, str] = {}
    for c in req:
        if c in file_cols:
            if c not in read_cols:
                read_cols.append(c)
        elif c in REDUNDANT_T_PSF_RECONV and "NGMIX_T_PSF_RECONV_NOSHEAR" in file_cols:
            if "NGMIX_T_PSF_RECONV_NOSHEAR" not in read_cols:
                read_cols.append("NGMIX_T_PSF_RECONV_NOSHEAR")
            aliases[c] = "NGMIX_T_PSF_RECONV_NOSHEAR"
        else:
            raise KeyError(f"Observable column {c!r} missing from {path}")

    tbl = pq.read_table(path, columns=read_cols, use_threads=False)
    out = {c: tbl[c].to_numpy(zero_copy_only=False) for c in read_cols}
    for alias, src in aliases.items():
        out[alias] = out[src]
    # Return only requested columns in requested order.
    return {c: out[c] for c in req}


def load_truth(
    dataset: str,
    tile: str,
    arm: str,
    columns: Iterable[str] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, np.ndarray]:
    """Load simulation truth columns for one ``(dataset, tile, arm)`` from ``truth/``."""
    path = Path(cache_dir) / "truth" / dataset / tile / f"{arm}.parquet"
    cols = list(columns) if columns is not None else None
    tbl = pq.read_table(path, columns=cols, use_threads=False)
    return {c: tbl[c].to_numpy(zero_copy_only=False) for c in tbl.column_names}


def load_balrog_truth_match(
    dataset: str,
    tile: str,
    arm: str,
    columns: Iterable[str] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, np.ndarray]:
    """Load the full Balrog injection table (including DETECTED==False) from ``truth/``."""
    path = Path(cache_dir) / "truth" / dataset / tile / f"{arm}_truth_match.parquet"
    cols = list(columns) if columns is not None else None
    tbl = pq.read_table(path, columns=cols, use_threads=False)
    return {c: tbl[c].to_numpy(zero_copy_only=False) for c in tbl.column_names}


def load_tile_metadata(
    dataset: str = "dark_rc2", cache_dir: Path = CACHE_DIR
) -> list[dict]:
    """Load per-tile observable metadata rows (seeing, depth, density, block, split)."""
    fname = (
        "tiles_dark_rc2.parquet" if dataset == "dark_rc2" else "tiles_balrog.parquet"
    )
    tbl = pq.read_table(Path(cache_dir) / fname)
    rows = tbl.to_pylist()
    if dataset != "dark_rc2":
        rows = [r for r in rows if r["dataset"] == dataset]
    return rows


if __name__ == "__main__":
    manifest = build_cache()
    print(json.dumps(manifest, indent=2))
