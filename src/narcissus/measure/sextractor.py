"""Fast SExtractor-only measurement adapter returning `narcissus.contracts.MeasuredCatalog`.

Wraps `source-extractor` inside the pinned Apptainer container (or a host binary),
stages all temporary FITS intermediates in node-local `$SLURM_TMPDIR`, optionally
emits a `SEGMENTATION` checkimage, and converts the `FITS_LDAC` output into a
contract-compliant Arrow/Parquet `MeasuredCatalog`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MeasuredCatalog,
    Reddening,
    Spin2Convention,
)


# UNIONS tile SExtractor defaults aligned with ShapePipe's config/cfis/default_tile.sex.
DEFAULT_SEX_PARAMS: dict[str, str] = {
    "CATALOG_TYPE": "FITS_LDAC",
    "DETECT_TYPE": "CCD",
    "DETECT_MINAREA": "3",
    "DETECT_MAXAREA": "0",
    "THRESH_TYPE": "RELATIVE",
    "DETECT_THRESH": "1.0",
    "ANALYSIS_THRESH": "1.0",
    "FILTER": "Y",
    "DEBLEND_NTHRESH": "32",
    "DEBLEND_MINCONT": "0.002",
    "CLEAN": "Y",
    "CLEAN_PARAM": "1.0",
    "MASK_TYPE": "CORRECT",
    "WEIGHT_TYPE": "MAP_WEIGHT",
    "RESCALE_WEIGHTS": "Y",
    "WEIGHT_GAIN": "Y",
    "PHOT_APERTURES": "5",
    "PHOT_AUTOPARAMS": "2.5, 3.5",
    "PHOT_PETROPARAMS": "2.0, 3.5",
    "PHOT_AUTOAPERS": "0.0, 0.0",
    "PHOT_FLUXFRAC": "0.5",
    "SATUR_KEY": "SATURATE",
    "MAG_ZEROPOINT": "30.0",
    "MAG_GAMMA": "4.0",
    "GAIN_KEY": "GAIN",
    "PIXEL_SCALE": "0.0",
    "SEEING_FWHM": "0.6",
    "BACK_TYPE": "AUTO",
    "BACK_VALUE": "0.0",
    "BACK_SIZE": "512",
    "BACK_FILTERSIZE": "9",
    "BACKPHOTO_TYPE": "LOCAL",
    "BACKPHOTO_THICK": "30",
    "BACK_FILTTHRESH": "0.0",
    "MEMORY_OBJSTACK": "3000",
    "MEMORY_PIXSTACK": "3000000",
    "MEMORY_BUFSIZE": "1024",
    "VERBOSE_TYPE": "QUIET",
    "WRITE_XML": "N",
    "NTHREADS": "1",
    "FITS_UNSIGNED": "N",
    "INTERP_MAXXLAG": "16",
    "INTERP_MAXYLAG": "16",
    "INTERP_TYPE": "ALL",
}

DEFAULT_SEX_COLUMNS: tuple[str, ...] = (
    "NUMBER",
    "FLUX_AUTO",
    "FLUXERR_AUTO",
    "MAG_AUTO",
    "MAGERR_AUTO",
    "FLUX_WIN",
    "FLUXERR_WIN",
    "MAG_WIN",
    "MAGERR_WIN",
    "FLUX_APER(1)",
    "FLUXERR_APER(1)",
    "FLUX_RADIUS",
    "SNR_WIN",
    "BACKGROUND",
    "THRESHOLD",
    "X_IMAGE",
    "Y_IMAGE",
    "X_WORLD",
    "Y_WORLD",
    "XWIN_IMAGE",
    "YWIN_IMAGE",
    "XWIN_WORLD",
    "YWIN_WORLD",
    "X2WIN_IMAGE",
    "Y2WIN_IMAGE",
    "XYWIN_IMAGE",
    "MU_THRESHOLD",
    "MU_MAX",
    "FLAGS",
    "FLAGS_WIN",
    "FWHM_IMAGE",
    "FWHM_WORLD",
    "ELONGATION",
    "ELLIPTICITY",
    "A_WORLD",
    "B_WORLD",
    "THETA_J2000",
    "KRON_RADIUS",
)

# UNIONS 7x7 Gaussian FWHM=3.0 px detection filter (ShapePipe gauss_3.0_7x7.conv).
DEFAULT_GAUSS_3_7X7_CONV = """\
CONV NORM
# 7x7 convolution mask of a gaussian PSF with FWHM = 3.0 pixels.
0.004963 0.021388 0.051328 0.068707 0.051328 0.021388 0.004963
0.021388 0.092163 0.221178 0.296069 0.221178 0.092163 0.021388
0.051328 0.221178 0.530797 0.710525 0.530797 0.221178 0.051328
0.068707 0.296069 0.710525 0.951108 0.710525 0.296069 0.068707
0.051328 0.221178 0.530797 0.710525 0.530797 0.221178 0.051328
0.021388 0.092163 0.221178 0.296069 0.221178 0.092163 0.021388
0.004963 0.021388 0.051328 0.068707 0.051328 0.021388 0.004963
"""


def resolve_container(container: str | Path | bool | None = None) -> Path | None:
    """Resolve the Apptainer SIF path: `container`, else `$SP_CONTAINER`, else `None` (run a host binary)."""
    if container is False or container == "none":
        return None
    if isinstance(container, (str, Path)):
        path = Path(container)
        if not path.is_file():
            raise FileNotFoundError(f"Container image not found: {path}")
        return path
    env_container = os.environ.get("SP_CONTAINER")
    if env_container:
        path = Path(env_container)
        if path.is_file():
            return path
    return None


def default_staging_root(workdir: str | Path | None = None) -> Path:
    """Return canonical node-local staging root (`$SLURM_TMPDIR` when available)."""
    if workdir is not None:
        root = Path(workdir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root
    for env_key in ("SLURM_TMPDIR", "TMPDIR"):
        val = os.environ.get(env_key)
        if val and os.path.isdir(val):
            return Path(val).resolve()
    return Path(tempfile.gettempdir()).resolve()


def _clean_subprocess_env(cache_dir: Path) -> dict[str, str]:
    """Return host env with inherited thread caps unset and job-local `SP_CACHE_DIR`."""
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.pop(key, None)
    env["SP_CACHE_DIR"] = str(cache_dir)
    return env


def _collect_bind_mounts(paths: Sequence[Path]) -> list[str]:
    """Build deduplicated `--bind` paths covering cluster mounts and staging dirs."""
    binds: list[str] = []
    for base in ("/project", "/scratch", "/local"):
        if os.path.exists(base):
            binds.append(base)
    seen = set(binds)
    for p in paths:
        rp = str(p.resolve())
        if any(rp == b or rp.startswith(b + "/") for b in seen):
            continue
        bind_target = rp if p.is_dir() else str(p.resolve().parent)
        if bind_target not in seen:
            binds.append(bind_target)
            seen.add(bind_target)
    return binds


def _pixel_scale_from_header(header: Any) -> float | None:
    """Compute pixel scale in arcsec from a FITS header's WCS matrix."""
    if header is None:
        return None
    if all(k in header for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")):
        det = abs(
            float(header["CD1_1"]) * float(header["CD2_2"])
            - float(header["CD1_2"]) * float(header["CD2_1"])
        )
        if det > 0.0:
            return float(np.sqrt(det) * 3600.0)
    if "CDELT1" in header and "CDELT2" in header:
        det = abs(float(header["CDELT1"]) * float(header["CDELT2"]))
        if det > 0.0:
            return float(np.sqrt(det) * 3600.0)
    return None


def _decompress_fz_if_needed(path: Path, stage_dir: Path, label: str) -> Path:
    """Decompress tile-compressed `.fits.fz` image into `stage_dir` for SExtractor."""
    if not str(path).endswith(".fz"):
        return path
    from astropy.io import fits

    out_path = stage_dir / f"{label}.fits"
    with fits.open(path, memmap=False) as hdul:
        data_hdu = None
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                data_hdu = hdu
                break
        if data_hdu is None:
            raise ValueError(f"No 2D image HDU found in compressed FITS file: {path}")
        hdr = data_hdu.header.copy()
        for key in ("ZTENSION", "ZBITPIX", "ZNAXIS", "ZNAXIS1", "ZNAXIS2", "ZCMPTYPE", "ZIMAGE"):
            hdr.remove(key, ignore_missing=True)
        fits.PrimaryHDU(data=data_hdu.data, header=hdr).writeto(out_path, overwrite=True)
    return out_path


@dataclass(frozen=True)
class SExtractorConfig:
    """Configuration for the fast SExtractor-only measurement adapter."""

    band: str = "cfis_megacam_r"
    detection_bands: tuple[str, ...] | None = None
    zeropoint: float = 30.0
    container: Path | str | bool | None = None
    executable: str = "source-extractor"
    sex_file: Path | None = None
    param_file: Path | None = None
    conv_file: Path | None = None
    sex_params: Mapping[str, Any] = field(default_factory=dict)
    spin2: Spin2Convention = Spin2Convention.IAU
    reddening: Reddening = Reddening.EXTINCTED
    workdir: Path | None = None
    keep_workdir: bool = False
    seed_manifest: Mapping[str, int] | None = None
    adapter_version: str = "sextractor-unions-v2"


def _read_sextractor_table(cat_path: Path) -> Any:
    """Read the object table from a SExtractor FITS_LDAC or FITS binary catalogue."""
    from astropy.io import fits

    with fits.open(cat_path, memmap=False) as hdul:
        if "LDAC_OBJECTS" in hdul:
            hdu = hdul["LDAC_OBJECTS"]
            if hdu.data is None or len(hdu.data) == 0:
                return np.empty(0, dtype=[(c.name, np.float64) for c in hdu.columns])
            return np.array(hdu.data)
        for hdu in hdul:
            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)) and len(hdu.columns) > 2:
                if hdu.data is None or len(hdu.data) == 0:
                    return np.empty(0, dtype=[(c.name, np.float64) for c in hdu.columns])
                return np.array(hdu.data)
    raise ValueError(f"No SExtractor object table HDU found in {cat_path}")


def sextractor_fits_to_measured_catalog(
    cat_path: str | Path,
    *,
    band: str = "cfis_megacam_r",
    detection_bands: tuple[str, ...] | None = None,
    zeropoint: float = 30.0,
    pixel_scale_arcsec: float | None = None,
    image_header: Any = None,
    spin2: Spin2Convention = Spin2Convention.IAU,
    reddening: Reddening = Reddening.EXTINCTED,
    adapter_version: str = "sextractor-unions-v2",
    seed_manifest: Mapping[str, int] | None = None,
) -> MeasuredCatalog:
    """Convert a SExtractor FITS catalogue to a contract-compliant `MeasuredCatalog`."""
    data = _read_sextractor_table(Path(cat_path))
    names = set(data.dtype.names or ())
    n = len(data)

    det_bands = (band,) if detection_bands is None else tuple(detection_bands)
    # AB nanomaggies conversion: m = 22.5 - 2.5 log10(F_nmgy) = ZP - 2.5 log10(F_ADU).
    flux_scale = float(10.0 ** (0.4 * (22.5 - float(zeropoint))))

    ra_col = "XWIN_WORLD" if "XWIN_WORLD" in names else "X_WORLD"
    dec_col = "YWIN_WORLD" if "YWIN_WORLD" in names else "Y_WORLD"
    ra = np.asarray(data[ra_col], dtype=np.float64)
    dec = np.asarray(data[dec_col], dtype=np.float64)

    flux_auto = np.asarray(data["FLUX_AUTO"], dtype=np.float64) * flux_scale
    flux_err_auto = np.asarray(data["FLUXERR_AUTO"], dtype=np.float64) * flux_scale

    if pixel_scale_arcsec is None:
        pixel_scale_arcsec = _pixel_scale_from_header(image_header)
    if pixel_scale_arcsec is None and "FWHM_WORLD" in names and "FWHM_IMAGE" in names:
        f_im = np.asarray(data["FWHM_IMAGE"], dtype=np.float64)
        f_w = np.asarray(data["FWHM_WORLD"], dtype=np.float64)
        good = (f_im > 0.5) & (f_w > 0.0) & np.isfinite(f_im) & np.isfinite(f_w)
        if np.any(good):
            pixel_scale_arcsec = float(np.median(f_w[good] * 3600.0 / f_im[good]))
    if pixel_scale_arcsec is None:
        pixel_scale_arcsec = 0.1857

    if "FLUX_RADIUS" in names:
        flux_radius_px = np.asarray(data["FLUX_RADIUS"], dtype=np.float32)
        if flux_radius_px.ndim == 2:
            flux_radius_px = flux_radius_px[:, 0]
        hlr_obs = (flux_radius_px * np.float32(pixel_scale_arcsec)).astype(np.float32)
    else:
        flux_radius_px = np.full(n, np.nan, dtype=np.float32)
        hlr_obs = np.full(n, np.nan, dtype=np.float32)

    if "SNR_WIN" in names:
        snr = np.asarray(data["SNR_WIN"], dtype=np.float32)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(flux_err_auto > 0.0, flux_auto / flux_err_auto, np.nan).astype(
                np.float32
            )

    flags = (
        np.asarray(data["FLAGS"], dtype=np.int32)
        if "FLAGS" in names
        else np.zeros(n, dtype=np.int32)
    )
    meas_id = (
        np.asarray(data["NUMBER"], dtype=np.int64)
        if "NUMBER" in names
        else np.arange(1, n + 1, dtype=np.int64)
    )

    cols: dict[str, np.ndarray] = {
        "meas_id": meas_id,
        "ra": ra,
        "dec": dec,
        "e1": np.full(n, np.nan, dtype=np.float32),
        "e2": np.full(n, np.nan, dtype=np.float32),
        "weight": np.ones(n, dtype=np.float32),
        "hlr_obs": hlr_obs,
        "snr": snr,
        "flags": flags,
        f"flux_{band}": flux_auto.astype(np.float32),
        f"flux_err_{band}": flux_err_auto.astype(np.float32),
        "flux_radius_px": flux_radius_px,
    }

    if "FLUX_APER" in names:
        f_aper = np.asarray(data["FLUX_APER"], dtype=np.float64)
        if f_aper.ndim == 2:
            f_aper = f_aper[:, 0]
        f_aper_nmgy = f_aper * flux_scale
        if "FLUXERR_APER" in names:
            fe_aper = np.asarray(data["FLUXERR_APER"], dtype=np.float64)
            if fe_aper.ndim == 2:
                fe_aper = fe_aper[:, 0]
            fe_aper_nmgy = fe_aper * flux_scale
            # Mark failed/invalid aperture photometry as NaN for downstream Balrog matching.
            bad_aper = (~np.isfinite(f_aper_nmgy)) | (~np.isfinite(fe_aper_nmgy)) | (fe_aper_nmgy <= 0.0)
            f_aper_nmgy = np.where(bad_aper, np.nan, f_aper_nmgy)
            cols[f"flux_err_aper_{band}"] = fe_aper_nmgy.astype(np.float32)
        cols[f"flux_aper_{band}"] = f_aper_nmgy.astype(np.float32)

    extra_float_cols = (
        ("MAG_AUTO", "mag_auto"),
        ("MAGERR_AUTO", "magerr_auto"),
        ("MAG_WIN", "mag_win"),
        ("MAGERR_WIN", "magerr_win"),
        ("FWHM_IMAGE", "fwhm_image"),
        ("FWHM_WORLD", "fwhm_world"),
        ("X_IMAGE", "x_image"),
        ("Y_IMAGE", "y_image"),
        ("XWIN_IMAGE", "xwin_image"),
        ("YWIN_IMAGE", "ywin_image"),
        ("X2WIN_IMAGE", "x2win_image"),
        ("Y2WIN_IMAGE", "y2win_image"),
        ("XYWIN_IMAGE", "xywin_image"),
        ("A_WORLD", "a_world"),
        ("B_WORLD", "b_world"),
        ("THETA_J2000", "theta_j2000"),
        ("ELONGATION", "elongation"),
        ("ELLIPTICITY", "ellipticity"),
        ("BACKGROUND", "background"),
        ("MU_MAX", "mu_max"),
        ("KRON_RADIUS", "kron_radius"),
    )
    for src_name, dst_name in extra_float_cols:
        if src_name in names:
            arr = np.asarray(data[src_name], dtype=np.float32)
            if arr.ndim == 1:
                cols[dst_name] = arr
    if "FLAGS_WIN" in names:
        cols["flags_win"] = np.asarray(data["FLAGS_WIN"], dtype=np.int32)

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


def run_sextractor(
    image_path: str | Path,
    weight_path: str | Path | None = None,
    *,
    config: SExtractorConfig | None = None,
    psf_stamp: np.ndarray | None = None,
    measure_shapes: bool = True,
    stamp_size: int = 33,
    segmap_path: str | Path | None = None,
    background_path: str | Path | None = None,
    return_paths: bool = False,
) -> MeasuredCatalog | tuple[MeasuredCatalog, dict[str, Path]]:
    """Run SExtractor on a coadd image and return a `MeasuredCatalog`.

    All intermediate files are staged inside `$SLURM_TMPDIR` (or `config.workdir`).
    When `segmap_path` is provided, SExtractor writes a `SEGMENTATION` checkimage
    to that destination. When `psf_stamp` is provided and `measure_shapes=True`,
    GalSim HSM `REGAUSS` PSF-corrected ellipticities are measured at SExtractor's
    windowed centroids and stored in `e1` and `e2`.
    """
    cfg = SExtractorConfig() if config is None else config
    img_path = Path(image_path).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Science image not found: {img_path}")
    wt_path = Path(weight_path).resolve() if weight_path is not None else None
    if wt_path is not None and not wt_path.is_file():
        raise FileNotFoundError(f"Weight image not found: {wt_path}")

    container_path = resolve_container(cfg.container)
    staging_root = default_staging_root(cfg.workdir)
    stage_dir = Path(tempfile.mkdtemp(prefix="narcissus-sex-", dir=staging_root)).resolve()
    cache_dir = stage_dir / "sp-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        staged_img = _decompress_fz_if_needed(img_path, stage_dir, "science")
        staged_wt = (
            _decompress_fz_if_needed(wt_path, stage_dir, "weight")
            if wt_path is not None
            else None
        )

        # Read header once for pixel scale.
        from astropy.io import fits

        with fits.open(staged_img, memmap=False) as hdul:
            img_header = hdul[0].header.copy()

        # Prepare .param, .conv, and .sex files in stage_dir.
        param_path = stage_dir / "narcissus.param"
        if cfg.param_file is not None:
            shutil.copy2(cfg.param_file, param_path)
        else:
            param_path.write_text("\n".join(DEFAULT_SEX_COLUMNS) + "\n")

        conv_path = stage_dir / "gauss_3.0_7x7.conv"
        if cfg.conv_file is not None:
            shutil.copy2(cfg.conv_file, conv_path)
        else:
            conv_path.write_text(DEFAULT_GAUSS_3_7X7_CONV)

        sex_cfg_path = stage_dir / "narcissus.sex"
        if cfg.sex_file is not None:
            shutil.copy2(cfg.sex_file, sex_cfg_path)
        else:
            lines = [f"{k:<18s} {v}" for k, v in DEFAULT_SEX_PARAMS.items()]
            sex_cfg_path.write_text("\n".join(lines) + "\n")

        cat_path = stage_dir / "sexcat.fits"
        exe = cfg.executable
        if container_path is None and exe == "source-extractor" and shutil.which(exe) is None and shutil.which("sex") is not None:
            exe = "sex"
        cli_args: list[str] = [
            exe,
            str(staged_img),
            "-c",
            str(sex_cfg_path),
            "-CATALOG_NAME",
            str(cat_path),
            "-CATALOG_TYPE",
            "FITS_LDAC",
            "-PARAMETERS_NAME",
            str(param_path),
            "-FILTER_NAME",
            str(conv_path),
            "-MAG_ZEROPOINT",
            str(cfg.zeropoint),
            "-NTHREADS",
            "1",
        ]

        if staged_wt is not None:
            cli_args.extend(["-WEIGHT_TYPE", "MAP_WEIGHT", "-WEIGHT_IMAGE", str(staged_wt)])
        else:
            cli_args.extend(["-WEIGHT_TYPE", "NONE"])

        check_types: list[str] = []
        check_names: list[str] = []
        staged_seg = stage_dir / "segmentation.fits"
        staged_bkg = stage_dir / "background.fits"
        if segmap_path is not None:
            check_types.append("SEGMENTATION")
            check_names.append(str(staged_seg))
        if background_path is not None:
            check_types.append("BACKGROUND")
            check_names.append(str(staged_bkg))
        if check_types:
            cli_args.extend(
                [
                    "-CHECKIMAGE_TYPE",
                    ",".join(check_types),
                    "-CHECKIMAGE_NAME",
                    ",".join(check_names),
                ]
            )
        else:
            cli_args.extend(["-CHECKIMAGE_TYPE", "NONE"])

        for key, value in cfg.sex_params.items():
            cli_args.extend([f"-{key}", str(value)])

        if container_path is not None:
            apptainer_bin = shutil.which("apptainer") or shutil.which("singularity")
            if apptainer_bin is None:
                raise RuntimeError("Apptainer/Singularity not found on PATH; load apptainer module.")
            bind_paths = _collect_bind_mounts(
                [p for p in (stage_dir, staged_img, staged_wt, container_path) if p is not None]
            )
            cmd = [
                apptainer_bin,
                "exec",
                "--cleanenv",
                "--env",
                "OMP_NUM_THREADS=1",
                "--env",
                "MALLOC_ARENA_MAX=2",
                "--env",
                f"SP_CACHE_DIR={cache_dir}",
            ]
            for b in bind_paths:
                cmd.extend(["--bind", b])
            cmd.append(str(container_path))
            cmd.extend(cli_args)
        else:
            cmd = cli_args

        proc = subprocess.run(
            cmd,
            env=_clean_subprocess_env(cache_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"SExtractor failed (rc={proc.returncode}):\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )

        outputs: dict[str, Path] = {}
        if segmap_path is not None:
            dst_seg = Path(segmap_path)
            dst_seg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged_seg, dst_seg)
            outputs["segmap"] = dst_seg
        if background_path is not None:
            dst_bkg = Path(background_path)
            dst_bkg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged_bkg, dst_bkg)
            outputs["background"] = dst_bkg

        meas = sextractor_fits_to_measured_catalog(
            cat_path,
            band=cfg.band,
            detection_bands=cfg.detection_bands,
            zeropoint=cfg.zeropoint,
            image_header=img_header,
            spin2=cfg.spin2,
            reddening=cfg.reddening,
            adapter_version=cfg.adapter_version,
            seed_manifest=cfg.seed_manifest,
        )
        if psf_stamp is not None and measure_shapes and len(meas) > 0:
            from .sep import _measure_hsm_shapes

            sci_data = np.ascontiguousarray(fits.getdata(staged_img, 0), dtype=np.float64)
            col_names = set(meas.column_names)
            if "xwin_image" in col_names and "ywin_image" in col_names:
                x0 = np.asarray(meas["xwin_image"], dtype=np.float64) - 1.0
                y0 = np.asarray(meas["ywin_image"], dtype=np.float64) - 1.0
                if "x_image" in col_names and "y_image" in col_names:
                    bad = (~np.isfinite(x0)) | (~np.isfinite(y0))
                    x0 = np.where(bad, np.asarray(meas["x_image"], dtype=np.float64) - 1.0, x0)
                    y0 = np.where(bad, np.asarray(meas["y_image"], dtype=np.float64) - 1.0, y0)
            else:
                x0 = np.asarray(meas["x_image"], dtype=np.float64) - 1.0
                y0 = np.asarray(meas["y_image"], dtype=np.float64) - 1.0
            pix_scale = _pixel_scale_from_header(img_header) or 0.187
            cd_det = float(img_header.get("CD1_1", -1.0)) * float(img_header.get("CD2_2", 1.0)) - float(
                img_header.get("CD1_2", 0.0)
            ) * float(img_header.get("CD2_1", 0.0))
            e1, e2 = _measure_hsm_shapes(
                sci_data,
                x0,
                y0,
                psf_stamp,
                pixel_scale=pix_scale,
                flip_e2=(cd_det > 0.0),
                stamp_size=stamp_size,
            )
            cols = {name: np.asarray(meas[name]) for name in meas.column_names}
            cols["e1"] = e1
            cols["e2"] = e2
            meas = MeasuredCatalog.from_arrays(cols, metadata=meas.metadata)
        if return_paths:
            return meas, outputs
        return meas
    finally:
        if not cfg.keep_workdir:
            shutil.rmtree(stage_dir, ignore_errors=True)
