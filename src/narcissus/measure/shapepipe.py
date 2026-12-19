"""Narrow ShapePipe container adapter returning `narcissus.contracts.MeasuredCatalog`.

Invokes the UNIONS v2 / `pos0p7` ShapePipe Snakemake workflow staged on Nibi inside
node-local `$SLURM_TMPDIR` without forking ShapePipe internals, and converts the
resulting `final_cat-<tile>.hdf5` (or FITS) catalogue into `MeasuredCatalog`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Literal

import numpy as np

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MeasuredCatalog,
    Reddening,
    Spin2Convention,
)

from .sextractor import (
    _clean_subprocess_env,
    _pixel_scale_from_header,
    default_staging_root,
    resolve_container,
)


# ShapePipe metacal shear step (ngmix_package/ngmix.py: metacal_pars['step'] = 0.01).
# @sc [decision:images_and_psf.measurement_matching_and_response]
SHAPEPIPE_METACAL_STEP = 0.01
# Standard UNIONS intrinsic shape-noise dispersion per component for inverse-variance weights.
# @sc [decision:images_and_psf.measurement_matching_and_response]
DEFAULT_SHAPE_NOISE_SIGMA = 0.26


@dataclass(frozen=True)
class ShapePipeConfig:
    """Configuration for a single-tile ShapePipe measurement run."""

    tile_id: str
    tiles_dir: Path
    exposures_dir: Path
    shapepipe_repo: Path
    snakemake_env: Path
    masks_dir: Path | None = None
    container: Path | str | None = None
    input_type: Literal["data", "image_sims"] = "data"
    tile_detection: Literal["sextractor", "unions_catalogue"] = "sextractor"
    psf_model: Literal["psfex", "fake"] = "psfex"
    psfex_config: str = "default_0p7.psfex"
    blend_handling: Literal["uberseg", "noisefill"] = "uberseg"
    defect_fill: str | None = None
    defect_weighting: str | None = None
    psf_dict: Path | None = None
    ngmix_chunks: int = 8
    cores: int = 8
    mem_mb: int = 64000
    band: str = "cfis_megacam_r"
    detection_bands: tuple[str, ...] | None = None
    zeropoint: float = 30.0
    pixel_scale_arcsec: float | None = None
    workdir: Path | None = None
    keep_workdir: bool = False
    seed_manifest: Mapping[str, int] | None = None
    adapter_version: str = "shapepipe-unions-v2-pos0p7"


def _read_shapepipe_final_cat(cat_path: Path, *, hdu: int = 1) -> dict[str, np.ndarray]:
    """Read a ShapePipe per-tile `final_cat` HDF5 or FITS file into a dict of 1D/ND arrays."""
    path = Path(cat_path)
    if not path.is_file():
        raise FileNotFoundError(f"ShapePipe final catalogue not found: {path}")

    with open(path, "rb") as fh:
        magic = fh.read(8)

    if magic == b"\x89HDF\r\n\x1a\n":
        import h5py

        with h5py.File(path, "r") as f:
            if "patches" in f:
                # Campaign-merged HDF5: pick the single tile dataset if present.
                datasets = []
                for patch in f["patches"]:
                    for tid in f["patches"][patch]:
                        datasets.append(f["patches"][patch][tid][()])
                if len(datasets) != 1:
                    raise ValueError(
                        f"Expected 1 tile dataset in merged HDF5 {path}, found {len(datasets)}"
                    )
                arr = datasets[0]
                return {name: np.asarray(arr[name]) for name in arr.dtype.names}
            return {key: np.asarray(f[key][()]) for key in f.keys()}

    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        data = hdul[hdu].data
        return {name: np.asarray(data[name]) for name in data.columns.names}


def shapepipe_cat_to_measured_catalog(
    cat_path: str | Path,
    *,
    band: str = "cfis_megacam_r",
    detection_bands: tuple[str, ...] | None = None,
    zeropoint: float = 30.0,
    pixel_scale_arcsec: float = 0.1857,
    shape_noise_sigma: float = DEFAULT_SHAPE_NOISE_SIGMA,
    spin2: Spin2Convention = Spin2Convention.IAU,
    reddening: Reddening = Reddening.EXTINCTED,
    adapter_version: str = "shapepipe-unions-v2-pos0p7",
    seed_manifest: Mapping[str, int] | None = None,
) -> MeasuredCatalog:
    """Convert a ShapePipe `final_cat` HDF5/FITS file into a `MeasuredCatalog`."""
    raw = _read_shapepipe_final_cat(Path(cat_path))
    if not raw:
        raise ValueError(f"Empty ShapePipe catalogue: {cat_path}")

    n = len(next(iter(raw.values())))
    det_bands = (band,) if detection_bands is None else tuple(detection_bands)
    flux_scale = float(10.0 ** (0.4 * (22.5 - float(zeropoint))))

    if "TILE_UNIQUE_ID" in raw:
        meas_id = np.asarray(raw["TILE_UNIQUE_ID"], dtype=np.int64)
    elif "NUMBER" in raw:
        meas_id = np.asarray(raw["NUMBER"], dtype=np.int64)
    else:
        meas_id = np.arange(1, n + 1, dtype=np.int64)

    ra = np.asarray(raw["XWIN_WORLD"], dtype=np.float64)
    dec = np.asarray(raw["YWIN_WORLD"], dtype=np.float64)

    e1 = np.asarray(raw["NGMIX_G1_NOSHEAR"], dtype=np.float32)
    e2 = np.asarray(raw["NGMIX_G2_NOSHEAR"], dtype=np.float32)

    mcal_flags = (
        np.asarray(raw["NGMIX_MCAL_FLAGS"], dtype=np.int32)
        if "NGMIX_MCAL_FLAGS" in raw
        else np.asarray(raw.get("NGMIX_FLAGS_NOSHEAR", np.zeros(n)), dtype=np.int32)
    )

    g1_err = np.asarray(raw.get("NGMIX_G1_ERR_NOSHEAR", np.full(n, np.nan)), dtype=np.float64)
    g2_err = np.asarray(raw.get("NGMIX_G2_ERR_NOSHEAR", np.full(n, np.nan)), dtype=np.float64)
    e_err = np.sqrt(0.5 * (g1_err * g1_err + g2_err * g2_err)).astype(np.float32)

    good_shape = (
        (mcal_flags == 0)
        & np.isfinite(e1)
        & np.isfinite(e2)
        & np.isfinite(e_err)
        & (e_err >= 0.0)
    )
    weight = np.where(
        good_shape,
        1.0 / (float(shape_noise_sigma) ** 2 + e_err.astype(np.float64) ** 2),
        0.0,
    ).astype(np.float32)

    if "FLUX_AUTO" in raw:
        flux = (np.asarray(raw["FLUX_AUTO"], dtype=np.float64) * flux_scale).astype(np.float32)
        flux_err = (
            np.asarray(raw.get("FLUXERR_AUTO", np.full(n, np.nan)), dtype=np.float64) * flux_scale
        ).astype(np.float32)
    else:
        flux = (
            np.asarray(raw["NGMIX_FLUX_NOSHEAR"], dtype=np.float64) * flux_scale
        ).astype(np.float32)
        flux_err = (
            np.asarray(raw.get("NGMIX_FLUX_ERR_NOSHEAR", np.full(n, np.nan)), dtype=np.float64)
            * flux_scale
        ).astype(np.float32)

    t_noshear = np.asarray(raw.get("NGMIX_T_NOSHEAR", np.full(n, np.nan)), dtype=np.float64)
    # Circularized Gaussian HLR from T = 2 * sigma^2 -> r_1/2 = sqrt(T * ln(2)).
    valid_t = (mcal_flags == 0) & np.isfinite(t_noshear) & (t_noshear > 0.0)
    hlr_from_t = np.where(valid_t, np.sqrt(np.maximum(t_noshear, 0.0) * np.log(2.0)), np.nan)
    if "FLUX_RADIUS" in raw:
        fr_px = np.asarray(raw["FLUX_RADIUS"], dtype=np.float64)
        if fr_px.ndim == 2:
            fr_px = fr_px[:, 0]
        hlr_fallback = np.where(np.isfinite(fr_px) & (fr_px > 0.0), fr_px * pixel_scale_arcsec, np.nan)
        hlr_obs = np.where(np.isfinite(hlr_from_t), hlr_from_t, hlr_fallback).astype(np.float32)
    else:
        hlr_obs = hlr_from_t.astype(np.float32)

    if "SNR_WIN" in raw:
        snr = np.asarray(raw["SNR_WIN"], dtype=np.float32)
    else:
        ng_f = np.asarray(raw.get("NGMIX_FLUX_NOSHEAR", np.full(n, np.nan)), dtype=np.float64)
        ng_fe = np.asarray(raw.get("NGMIX_FLUX_ERR_NOSHEAR", np.full(n, np.nan)), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(ng_fe > 0.0, ng_f / ng_fe, np.nan).astype(np.float32)

    cols: dict[str, np.ndarray] = {
        "meas_id": meas_id,
        "ra": ra,
        "dec": dec,
        "e1": e1,
        "e2": e2,
        "weight": weight,
        "hlr_obs": hlr_obs,
        "snr": snr,
        "flags": mcal_flags,
        f"flux_{band}": flux,
        f"flux_err_{band}": flux_err,
        "e_err": e_err,
        "T": t_noshear.astype(np.float32),
    }

    # Metacal shear responses R11, R22 (dg = 2 * step = 0.02).
    dg = 2.0 * SHAPEPIPE_METACAL_STEP
    if "NGMIX_G1_1P" in raw and "NGMIX_G1_1M" in raw:
        g1_1p = np.asarray(raw["NGMIX_G1_1P"], dtype=np.float64)
        g1_1m = np.asarray(raw["NGMIX_G1_1M"], dtype=np.float64)
        cols["r11"] = np.where(good_shape, (g1_1p - g1_1m) / dg, np.nan).astype(np.float32)
    if "NGMIX_G2_2P" in raw and "NGMIX_G2_2M" in raw:
        g2_2p = np.asarray(raw["NGMIX_G2_2P"], dtype=np.float64)
        g2_2m = np.asarray(raw["NGMIX_G2_2M"], dtype=np.float64)
        cols["r22"] = np.where(good_shape, (g2_2p - g2_2m) / dg, np.nan).astype(np.float32)

    if "NGMIX_G1_PSF_ORIG_NOSHEAR" in raw:
        cols["psf_e1"] = np.asarray(raw["NGMIX_G1_PSF_ORIG_NOSHEAR"], dtype=np.float32)
    if "NGMIX_G2_PSF_ORIG_NOSHEAR" in raw:
        cols["psf_e2"] = np.asarray(raw["NGMIX_G2_PSF_ORIG_NOSHEAR"], dtype=np.float32)
    if "NGMIX_T_PSF_ORIG_NOSHEAR" in raw:
        cols["psf_T"] = np.asarray(raw["NGMIX_T_PSF_ORIG_NOSHEAR"], dtype=np.float32)

    # Aperture photometry in nanomaggies (NaN for invalid/failed apertures, used by Balrog match).
    if "FLUX_APER" in raw:
        f_aper = np.asarray(raw["FLUX_APER"], dtype=np.float64)
        if f_aper.ndim == 2:
            f_aper = f_aper[:, 0]
        f_aper_nmgy = f_aper * flux_scale
        if "FLUXERR_APER" in raw:
            fe_aper = np.asarray(raw["FLUXERR_APER"], dtype=np.float64)
            if fe_aper.ndim == 2:
                fe_aper = fe_aper[:, 0]
            fe_aper_nmgy = fe_aper * flux_scale
            bad_aper = (~np.isfinite(f_aper_nmgy)) | (~np.isfinite(fe_aper_nmgy)) | (fe_aper_nmgy <= 0.0)
            f_aper_nmgy = np.where(bad_aper, np.nan, f_aper_nmgy)
            cols[f"flux_err_aper_{band}"] = fe_aper_nmgy.astype(np.float32)
        cols[f"flux_aper_{band}"] = f_aper_nmgy.astype(np.float32)

    # Carry flat survey/ShapePipe extras needed by downstream science and diagnostics.
    extra_map: tuple[tuple[str, str, Any], ...] = (
        ("TILE_ID", "tile_id", np.float64),
        ("NUMBER", "number", np.int64),
        ("TILE_UNIQUE_ID", "tile_unique_id", np.int64),
        ("FLAGS", "sex_flags", np.int32),
        ("NGMIX_MCAL_FLAGS", "ngmix_mcal_flags", np.int32),
        ("NGMIX_FLAGS_NOSHEAR", "ngmix_flags_noshear", np.int32),
        ("NGMIX_MCAL_TYPES_FAIL", "ngmix_mcal_types_fail", np.int32),
        ("NGMIX_NEIGHBOUR_FLAG", "ngmix_neighbour_flag", np.int32),
        ("N_EPOCH", "n_epoch", np.int32),
        ("NGMIX_N_EPOCH", "ngmix_n_epoch", np.int32),
        ("NGMIX_N_EPOCH_FAILED", "ngmix_n_epoch_failed", np.int32),
        ("NGMIX_G1_1P", "ngmix_g1_1p", np.float32),
        ("NGMIX_G2_1P", "ngmix_g2_1p", np.float32),
        ("NGMIX_G1_1M", "ngmix_g1_1m", np.float32),
        ("NGMIX_G2_1M", "ngmix_g2_1m", np.float32),
        ("NGMIX_G1_2P", "ngmix_g1_2p", np.float32),
        ("NGMIX_G2_2P", "ngmix_g2_2p", np.float32),
        ("NGMIX_G1_2M", "ngmix_g1_2m", np.float32),
        ("NGMIX_G2_2M", "ngmix_g2_2m", np.float32),
        ("NGMIX_T_1P", "ngmix_t_1p", np.float32),
        ("NGMIX_T_1M", "ngmix_t_1m", np.float32),
        ("NGMIX_T_2P", "ngmix_t_2p", np.float32),
        ("NGMIX_T_2M", "ngmix_t_2m", np.float32),
        ("NGMIX_T_PSF_RECONV_NOSHEAR", "ngmix_t_psf_reconv_noshear", np.float32),
        ("NGMIX_FLUX_NOSHEAR", "ngmix_flux_noshear", np.float32),
        ("NGMIX_FLUX_ERR_NOSHEAR", "ngmix_flux_err_noshear", np.float32),
        ("MAG_AUTO", "mag_auto", np.float32),
        ("MAGERR_AUTO", "magerr_auto", np.float32),
        ("MAG_WIN", "mag_win", np.float32),
        ("MAGERR_WIN", "magerr_win", np.float32),
        ("FLUX_RADIUS", "flux_radius_px", np.float32),
        ("FWHM_IMAGE", "fwhm_image", np.float32),
        ("FWHM_WORLD", "fwhm_world", np.float32),
    )
    for src_name, dst_name, dtype in extra_map:
        if src_name in raw:
            arr = np.asarray(raw[src_name])
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            if arr.ndim == 1:
                cols[dst_name] = arr.astype(dtype, copy=False)

    # Preserve UNIONS sky-fixed MASK_* boolean columns verbatim.
    for key, arr in raw.items():
        if key.startswith("MASK_") and np.asarray(arr).ndim == 1:
            cols[key.lower()] = np.asarray(arr, dtype=np.bool_)

    metadata = CatalogMetadata(
        spin2=spin2,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=reddening,
        bands=(band,),
        detection_bands=det_bands,
        adapter_version=adapter_version,
        seed_manifest=seed_manifest,
    )
    return MeasuredCatalog.from_arrays(cols, metadata=metadata)


def _format_sp_run_yaml(
    cfg: ShapePipeConfig,
    *,
    run_name: str,
    tile_list_path: Path,
    run_dir: Path,
    products_dir: Path,
    index_db: Path,
    tile_store_root: Path | None,
    container_path: Path,
) -> str:
    """Render a minimal ShapePipe `sp_run.yaml` matching `workflow/config.yaml`."""
    lines = [
        f"run: {run_name}",
        f"input_type: {cfg.input_type}",
        "machine: nibi",
        f"tile_detection: {cfg.tile_detection}",
        f"psf_model: {cfg.psf_model}",
        f"blend_handling: {cfg.blend_handling}",
        f"tile_list: {tile_list_path}",
        "retrieve: symlink",
        f"ngmix_chunks: {int(cfg.ngmix_chunks)}",
        "clean: false",
        "clean_tiles: false",
        f"container: {container_path}",
    ]
    if tile_store_root is not None:
        lines.append(f"tile_store_root: {tile_store_root}")
    if cfg.psf_model == "psfex" and cfg.psfex_config:
        lines.append(f"psfex_config: {cfg.psfex_config}")
    if cfg.psf_model == "fake" and cfg.psf_dict is not None:
        lines.append(f"psf_dict: {cfg.psf_dict}")
    if cfg.defect_fill:
        lines.append(f"defect_fill: {cfg.defect_fill}")
    if cfg.defect_weighting:
        lines.append(f"defect_weighting: {cfg.defect_weighting}")

    lines.extend(
        [
            "inputs:",
            f"  tiles: {Path(cfg.tiles_dir).resolve()}",
            f"  exposures: {Path(cfg.exposures_dir).resolve()}",
        ]
    )
    if cfg.input_type == "data":
        if cfg.masks_dir is None:
            raise ValueError("masks_dir is required for ShapePipe input_type='data'.")
        lines.append(f"  masks: {Path(cfg.masks_dir).resolve()}")

    lines.extend(
        [
            "outputs:",
            f"  run_dir: {run_dir}",
            f"  products_dir: {products_dir}",
            f"  index_db: {index_db}",
        ]
    )
    return "\n".join(lines) + "\n"


def _resolve_shapepipe_staging_root(workdir: Path | None) -> Path:
    """Select node-local NVMe staging root visible to Apptainer."""
    if workdir is not None:
        root = Path(workdir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root
    # On Nibi compute nodes, `$SLURM_TMPDIR` is node-local NVMe (and `/local/scratch`
    # is the container bind target in ShapePipe's Nibi profile).
    return default_staging_root(None).resolve()


def run_shapepipe(
    config: ShapePipeConfig,
    *,
    copy_final_cat_to: str | Path | None = None,
) -> MeasuredCatalog:
    """Run ShapePipe on a single tile inside `$SLURM_TMPDIR` and return `MeasuredCatalog`."""
    container_path = resolve_container(config.container)
    if container_path is None:
        raise FileNotFoundError(
            "ShapePipe requires an Apptainer container image; set config.container or SP_CONTAINER."
        )
    sp_bin = Path(config.shapepipe_repo) / "workflow" / "bin" / "sp"
    if not sp_bin.is_file():
        raise FileNotFoundError(f"ShapePipe launcher not found: {sp_bin}")

    staging_root = _resolve_shapepipe_staging_root(config.workdir)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f"narcissus-sp-{config.tile_id}-", dir=staging_root)
    ).resolve()
    run_dir = stage_dir / "sp_run"
    products_dir = stage_dir / "sp_products"
    state_dir = stage_dir / "sp_state"
    tile_store_root = stage_dir / "tilestore"
    cache_dir = stage_dir / "sp-cache"
    for d in (run_dir, products_dir, state_dir, tile_store_root, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    # On Nibi, $SLURM_TMPDIR resolves inside /local/scratch; mounting tile_store_root
    # onto /local/scratch would shadow stage_dir inside Apptainer. Only override
    # /local/scratch when stage_dir lives outside /local/scratch.
    stage_under_local_scratch = str(stage_dir).startswith("/local/scratch/")
    sp_tile_store = None if stage_under_local_scratch else tile_store_root

    tile_list_path = stage_dir / "tiles.txt"
    tile_list_path.write_text(f"{config.tile_id}\n")

    run_name = f"narcissus_{config.tile_id.replace('.', '_')}"
    sp_cfg_path = stage_dir / "sp_run.yaml"
    sp_cfg_path.write_text(
        _format_sp_run_yaml(
            config,
            run_name=run_name,
            tile_list_path=tile_list_path,
            run_dir=run_dir,
            products_dir=products_dir,
            index_db=products_dir / "index" / "run_index.sqlite",
            tile_store_root=sp_tile_store,
            container_path=container_path,
        )
    )

    env = _clean_subprocess_env(cache_dir)
    env["SP_PROFILE"] = "nibi"
    env["SP_CONTAINER"] = str(container_path)
    env["SP_STATE_DIR"] = str(state_dir)
    env["SP_SNAKEMAKE_ENV"] = str(config.snakemake_env)

    # Ensure both /local/scratch and stage_dir are visible inside Apptainer.
    if stage_under_local_scratch:
        local_binds = "--bind /local"
    else:
        local_binds = f"--bind {tile_store_root}:/local/scratch --bind {stage_dir}"
    apptainer_args = (
        f"--cleanenv --env OMP_NUM_THREADS=1 --env MALLOC_ARENA_MAX=2 "
        f"--env SP_CACHE_DIR={cache_dir} "
        f"--env PYTHONPATH={state_dir / 'code' / 'src'} "
        f"--home {Path.home()} "
        f"--bind /project --bind /scratch {local_binds}"
    )

    cmd = [
        str(sp_bin),
        "run",
        "-c",
        str(sp_cfg_path),
        "--executor",
        "local",
        "--cores",
        str(int(config.cores)),
        "--jobs",
        str(int(config.cores)),
        "--resources",
        f"mem_mb={int(config.mem_mb)}",
        "--rerun-triggers",
        "mtime",
        "--apptainer-args",
        apptainer_args,
    ]

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ShapePipe failed for tile {config.tile_id} (rc={proc.returncode}):\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDERR (tail):\n{proc.stderr[-4000:]}\n"
                f"STDOUT (tail):\n{proc.stdout[-4000:]}"
            )

        shard = config.tile_id[:2]
        final_cat = products_dir / "tiles" / shard / config.tile_id / f"final_cat-{config.tile_id}.hdf5"
        if not final_cat.is_file():
            raise FileNotFoundError(f"Expected ShapePipe output missing: {final_cat}")

        if copy_final_cat_to is not None:
            dst = Path(copy_final_cat_to)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final_cat, dst)

        pix_scale = config.pixel_scale_arcsec
        if pix_scale is None:
            tile_fits = Path(config.tiles_dir) / f"CFIS.{config.tile_id}.r.fits"
            if tile_fits.is_file():
                from astropy.io import fits

                with fits.open(tile_fits, memmap=False) as hdul:
                    pix_scale = _pixel_scale_from_header(hdul[0].header)
        if pix_scale is None:
            pix_scale = 0.185768

        return shapepipe_cat_to_measured_catalog(
            final_cat,
            band=config.band,
            detection_bands=config.detection_bands,
            zeropoint=config.zeropoint,
            pixel_scale_arcsec=pix_scale,
            adapter_version=config.adapter_version,
            seed_manifest=config.seed_manifest,
        )
    finally:
        if not config.keep_workdir:
            shutil.rmtree(stage_dir, ignore_errors=True)
