"""Coaddition tools: SWarp single-exposure coaddition and coadd PSF stamp combining.

- `coadd`: stages per-exposure multi-extension FITS files and SWarp resample
  intermediates inside node-local `$SLURM_TMPDIR` (or an explicit `workdir`),
  runs `SWarp` directly when on `PATH` or inside an Apptainer image passed as
  `container`, and produces coadd science + weight FITS matching a tile geometry.
- `coadd_psf_stamps`: the coadd's PSF at one position, as the weighted mean of the
  exposures' PSF stamps, optionally resampled as SWarp does (Lanczos-3).

Not differentiable: SWarp subprocess and GalSim stamp resampling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
from scipy.ndimage import map_coordinates

from narcissus.contracts import BackgroundMode, SurveyConditions
from narcissus.images.injection import ImageSet, InjectedExposure
from narcissus.survey.surveys.unions_conditions import GAIN, unwrap_ra

__all__ = ["CoaddSet", "coadd", "coadd_psf_stamps", "resolve_swarp_launcher"]

_SWARP_GEOMETRY_KEYS: tuple[str, ...] = (
    "NAXIS",
    "NAXIS1",
    "NAXIS2",
    "EQUINOX",
    "RADESYS",
    "CTYPE1",
    "CUNIT1",
    "CRVAL1",
    "CRPIX1",
    "CD1_1",
    "CD1_2",
    "CTYPE2",
    "CUNIT2",
    "CRVAL2",
    "CRPIX2",
    "CD2_1",
    "CD2_2",
)


@dataclass(frozen=True)
class CoaddSet:
    """Coadd science and weight FITS outputs produced by `images.coadd`."""

    tile_id: str
    band: str
    science_path: Path
    weight_path: Path
    backend: str
    exposure_ids: tuple[int, ...]
    workdir: Path
    swarp_cmd: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def read_science(self) -> np.ndarray:
        """Read the coadd science image as a 2D NumPy array."""
        return fits.getdata(self.science_path, 0)

    def read_weight(self) -> np.ndarray:
        """Read the coadd weight map as a 2D NumPy array."""
        return fits.getdata(self.weight_path, 0)

    def read_header(self) -> fits.Header:
        """Read the coadd primary FITS header."""
        return fits.getheader(self.science_path, 0)


def resolve_swarp_launcher(
    *,
    swarp_bin: str | None = None,
    container: str | Path | None = None,
    bind_paths: tuple[Path, ...] = (),
) -> list[str]:
    """Build the command prefix to run `SWarp` directly or via Apptainer."""
    if swarp_bin is not None:
        return [str(swarp_bin)]
    if container is None:
        direct = shutil.which("swarp") or shutil.which("SWarp")
        if direct is not None:
            return [direct]

    if container is None:
        raise FileNotFoundError("SWarp is not on PATH; pass container= (an Apptainer image with swarp) or swarp_bin=.")
    sif = Path(container)
    if not sif.exists():
        raise FileNotFoundError(f"Container image not found: {sif}")
    apptainer = shutil.which("apptainer") or shutil.which("singularity") or "apptainer"
    binds: list[str] = []
    for base in (Path("/project"), Path("/scratch"), Path("/home"), *bind_paths):
        if base.exists():
            s = str(base)
            if s not in binds:
                binds.append(s)
    cmd = [apptainer, "exec"]
    if binds:
        cmd.extend(["--bind", ",".join(binds)])
    cmd.extend([str(sif), "swarp"])
    return cmd


def _resolve_workdir(workdir: str | Path | None) -> Path:
    if workdir is not None:
        p = Path(workdir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    slurm_tmp = os.environ.get("SLURM_TMPDIR")
    base = Path(slurm_tmp) if slurm_tmp and Path(slurm_tmp).exists() else Path(tempfile.gettempdir())
    return Path(tempfile.mkdtemp(prefix="narcissus_swarp_", dir=str(base)))


_STRUCTURAL_CARDS: tuple[str, ...] = (
    "SIMPLE",
    "BITPIX",
    "NAXIS",
    "NAXIS1",
    "NAXIS2",
    "EXTEND",
    "XTENSION",
    "PCOUNT",
    "GCOUNT",
    "BZERO",
    "BSCALE",
)


def _strip_structural_cards(hdr: fits.Header) -> fits.Header:
    out = hdr.copy()
    for key in _STRUCTURAL_CARDS:
        out.remove(key, ignore_missing=True, remove_all=True)
    return out


def _exposure_phot_meta(cond: SurveyConditions) -> dict[tuple[int, int], tuple[float, float, float]]:
    """Map `(exp_id, ccd_id)` to `(zeropoint, gain, saturation_adu)` from `cond.exposures`."""
    meta: dict[tuple[int, int], tuple[float, float, float]] = {}
    if cond.exposures is None:
        return meta
    t = cond.exposures.table
    names = set(t.column_names)
    for i in range(len(cond.exposures)):
        eid = int(t["exp_id"][i].as_py())
        cid = int(t["ccd_id"][i].as_py())
        zp = float(t["zeropoint"][i].as_py()) if "zeropoint" in names else 30.0
        gain = float(t["gain"][i].as_py())
        sat = float(t["saturation_adu"][i].as_py()) if "saturation_adu" in names else 50000.0
        meta[(eid, cid)] = (zp, gain, sat)
    return meta


def _infer_output_zeropoint(
    items: list[InjectedExposure], phot_meta: dict[tuple[int, int], tuple[float, float, float]]
) -> float:
    """Determine the common coadd zeropoint consistent with `PHOTZP` and `FSCALE`."""
    first = items[0]
    hdr0 = _parse_header(first.header)
    zp0 = float(hdr0["PHOTZP"]) if "PHOTZP" in hdr0 else phot_meta.get((first.exp_id, first.ccd_id), (30.0, GAIN, 50000.0))[0]
    if "FSCALE" in hdr0 and float(hdr0["FSCALE"]) > 0.0:
        return float(zp0 + 2.5 * np.log10(float(hdr0["FSCALE"])))
    return float(zp0)


def _write_exposure_mefs(
    image_set: ImageSet,
    cond: SurveyConditions,
    exp_dir: Path,
    *,
    band: str,
    zp_out: float = 30.0,
    prefix: str = "inj",
    write_flags: bool = False,
) -> tuple[list[int], list[Path], list[Path]]:
    """Assemble per-exposure multi-extension science, weight, and optional flag FITS inside `exp_dir`."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    by_exp: dict[int, list[InjectedExposure]] = {}
    for (_, _, b), item in image_set.exposures.items():
        if b != band:
            continue
        by_exp.setdefault(item.exp_id, []).append(item)

    if not by_exp:
        raise ValueError(f"ImageSet contains no exposures for band {band!r}.")

    # Lookup raw primary headers and photometric metadata from cond.exposures.
    exp_image_paths: dict[int, str] = {}
    if cond.exposures is not None:
        for i in range(len(cond.exposures)):
            eid = int(cond.exposures.table["exp_id"][i].as_py())
            ip = str(cond.exposures.table["image_path"][i].as_py())
            if ip and eid not in exp_image_paths:
                exp_image_paths[eid] = ip
    phot_meta = _exposure_phot_meta(cond)

    ordered_exps = sorted(by_exp.keys())
    sci_paths: list[Path] = []
    wht_paths: list[Path] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for exp_id in ordered_exps:
            ccds = sorted(by_exp[exp_id], key=lambda item: item.ccd_id)
            primary_hdr = fits.Header()
            src_path = exp_image_paths.get(exp_id, "")
            if src_path and Path(src_path).exists():
                primary_hdr = _strip_structural_cards(fits.getheader(src_path, 0))

            sci_hdus: list[fits.hdu.base.ExtensionHDU | fits.PrimaryHDU] = [
                fits.PrimaryHDU(header=primary_hdr)
            ]
            wht_hdus: list[fits.hdu.base.ExtensionHDU | fits.PrimaryHDU] = [
                fits.PrimaryHDU(header=primary_hdr)
            ]
            flg_hdus: list[fits.hdu.base.ExtensionHDU | fits.PrimaryHDU] = [
                fits.PrimaryHDU(header=primary_hdr)
            ]
            for ccd in ccds:
                hdr = _strip_structural_cards(_parse_header(ccd.header))
                zp_e, gain_e, sat_e = phot_meta.get((ccd.exp_id, ccd.ccd_id), (zp_out, GAIN, 50000.0))
                if "PHOTZP" not in hdr:
                    hdr["PHOTZP"] = float(zp_e)
                if "FSCALE" not in hdr:
                    hdr["FSCALE"] = float(10.0 ** (-0.4 * (float(hdr["PHOTZP"]) - zp_out)))
                if "GAIN" not in hdr:
                    hdr["GAIN"] = float(gain_e)
                if "SATURATE" not in hdr:
                    hdr["SATURATE"] = float(sat_e)
                if "CUNIT1" not in hdr:
                    hdr["CUNIT1"] = "deg"
                if "CUNIT2" not in hdr:
                    hdr["CUNIT2"] = "deg"
                sci_hdus.append(
                    fits.ImageHDU(data=np.ascontiguousarray(ccd.science, dtype=np.float32), header=hdr)
                )
                wht_hdus.append(
                    fits.ImageHDU(data=np.ascontiguousarray(ccd.weight, dtype=np.float32), header=hdr)
                )
                if write_flags:
                    flg_arr = (
                        np.ascontiguousarray(ccd.flag, dtype=np.int16)
                        if ccd.flag is not None
                        else np.zeros(ccd.science.shape, dtype=np.int16)
                    )
                    flg_hdus.append(fits.ImageHDU(data=flg_arr, header=hdr))

            sci_file = exp_dir / f"{prefix}_image-{exp_id}.fits"
            wht_file = exp_dir / f"{prefix}_weight-{exp_id}.fits"
            fits.HDUList(sci_hdus).writeto(sci_file, overwrite=True, output_verify="silentfix")
            fits.HDUList(wht_hdus).writeto(wht_file, overwrite=True, output_verify="silentfix")
            if write_flags:
                flg_file = exp_dir / f"{prefix}_flag-{exp_id}.fits"
                fits.HDUList(flg_hdus).writeto(flg_file, overwrite=True, output_verify="silentfix")
            sci_paths.append(sci_file)
            wht_paths.append(wht_file)

    return ordered_exps, sci_paths, wht_paths


def _build_tile_swarp_head(tile_header: str | fits.Header) -> str:
    """Extract the UNIONS SWarp `.head` geometry cards from a tile FITS header."""
    hdr = (
        tile_header
        if isinstance(tile_header, fits.Header)
        else fits.Header.fromstring(str(tile_header), sep="\n")
    )
    cards = [(k, hdr[k]) for k in _SWARP_GEOMETRY_KEYS if k in hdr]
    if "NAXIS" not in hdr and "NAXIS1" in hdr and "NAXIS2" in hdr:
        cards.insert(0, ("NAXIS", 2))
    out_hdr = fits.Header(cards)
    return out_hdr.tostring(sep="\n", endcard=True, padding=False) + "\n"


def _parse_header(hdr: str | fits.Header) -> fits.Header:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hdr.copy() if isinstance(hdr, fits.Header) else fits.Header.fromstring(str(hdr), sep="\n")


def _same_wcs(h1: fits.Header, h2: fits.Header) -> bool:
    for k in ("NAXIS1", "NAXIS2"):
        if int(h1.get(k, -1)) != int(h2.get(k, -2)):
            return False
    for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        if not np.isclose(float(h1.get(k, 0.0)), float(h2.get(k, 0.0)), rtol=1e-9, atol=1e-12):
            return False
    return True


def _union_tan_header(items: list[InjectedExposure], zp_out: float) -> fits.Header:
    if len(items) == 1:
        hdr = _parse_header(items[0].header)
        hdr["PHOTZP"] = float(zp_out)
        return hdr
    hdr0 = _parse_header(items[0].header)
    det = abs(
        float(hdr0["CD1_1"]) * float(hdr0["CD2_2"]) - float(hdr0["CD1_2"]) * float(hdr0["CD2_1"])
    )
    scale_deg = float(np.sqrt(det)) if det > 0.0 else (0.187 / 3600.0)
    ra_all, dec_all = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for item in items:
            w = WCS(_parse_header(item.header))
            ny, nx = item.science.shape
            c = w.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
            ra_all.append(c[:, 0])
            dec_all.append(c[:, 1])
    ra_cat, dec_cat = unwrap_ra(np.concatenate(ra_all)), np.concatenate(dec_all)
    ra0 = 0.5 * float(ra_cat.min() + ra_cat.max())
    dec0 = 0.5 * float(dec_cat.min() + dec_cat.max())
    cos_d = max(float(np.cos(np.deg2rad(dec0))), 1e-6)
    nx_out = int(np.ceil((float(ra_cat.max() - ra_cat.min()) * cos_d) / scale_deg)) + 4
    ny_out = int(np.ceil(float(dec_cat.max() - dec_cat.min()) / scale_deg)) + 4
    return fits.Header([
        ("NAXIS", 2), ("NAXIS1", nx_out), ("NAXIS2", ny_out),
        ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", ra0 % 360.0), ("CRPIX1", 0.5 * (nx_out + 1)),
        ("CD1_1", -scale_deg), ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", dec0), ("CRPIX2", 0.5 * (ny_out + 1)),
        ("CD2_1", 0.0), ("CD2_2", scale_deg), ("PHOTZP", float(zp_out)),
    ])


def _coadd_python(
    image_set: ImageSet,
    cond: SurveyConditions,
    band: str,
    resolved_tile_id: str,
    resolved_tile_hdr: str | fits.Header | None,
    work_path: Path,
    dest_dir: Path,
) -> CoaddSet:
    items = [v for (_, _, b), v in image_set.exposures.items() if b == band]
    if not items:
        raise ValueError(f"ImageSet contains no exposures for band {band!r}.")
    ordered_exps = sorted({item.exp_id for item in items})
    phot_meta = _exposure_phot_meta(cond)
    zp_out = _infer_output_zeropoint(items, phot_meta)
    parsed = _parse_header(resolved_tile_hdr) if resolved_tile_hdr else None
    out_hdr = parsed if (parsed is not None and "NAXIS1" in parsed and "NAXIS2" in parsed) else _union_tan_header(items, zp_out)
    out_hdr["PHOTZP"] = zp_out
    nx_out, ny_out = int(out_hdr["NAXIS1"]), int(out_hdr["NAXIS2"])
    num = np.zeros((ny_out, nx_out), dtype=np.float64)
    den = np.zeros((ny_out, nx_out), dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs_out = WCS(out_hdr)
        for item in items:
            ehdr = _parse_header(item.header)
            zp_e = float(ehdr["PHOTZP"]) if "PHOTZP" in ehdr else phot_meta.get((item.exp_id, item.ccd_id), (zp_out, GAIN, 50000.0))[0]
            fscale = float(ehdr["FSCALE"]) if "FSCALE" in ehdr else 10.0 ** (-0.4 * (zp_e - zp_out))
            sci_e = np.asarray(item.science, dtype=np.float64) * fscale
            wht_e = np.asarray(item.weight, dtype=np.float64) / (fscale * fscale)
            if _same_wcs(ehdr, out_hdr):
                num += wht_e * sci_e
                den += wht_e
                continue
            wcs_e = WCS(ehdr)
            ny_e, nx_e = sci_e.shape
            c_out = wcs_out.all_world2pix(
                wcs_e.all_pix2world([[0, 0], [nx_e - 1, 0], [0, ny_e - 1], [nx_e - 1, ny_e - 1]], 0), 0
            )
            x0, x1 = max(0, int(np.floor(c_out[:, 0].min())) - 1), min(nx_out, int(np.ceil(c_out[:, 0].max())) + 2)
            y0, y1 = max(0, int(np.floor(c_out[:, 1].min())) - 1), min(ny_out, int(np.ceil(c_out[:, 1].max())) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            xc, yc = 0.5 * (x0 + x1 - 1), 0.5 * (y0 + y1 - 1)
            pts_e = wcs_e.all_world2pix(
                wcs_out.all_pix2world([[xc, yc], [xc + 1.0, yc], [xc, yc + 1.0]], 0), 0
            )
            yy, xx = np.mgrid[y0:y1, x0:x1]
            ex = pts_e[0, 0] + (pts_e[1, 0] - pts_e[0, 0]) * (xx - xc) + (pts_e[2, 0] - pts_e[0, 0]) * (yy - yc)
            ey = pts_e[0, 1] + (pts_e[1, 1] - pts_e[0, 1]) * (xx - xc) + (pts_e[2, 1] - pts_e[0, 1]) * (yy - yc)
            inside = (ex >= 0.0) & (ex <= nx_e - 1) & (ey >= 0.0) & (ey <= ny_e - 1)
            sci_r = map_coordinates(sci_e, [ey, ex], order=1, mode="constant", cval=0.0)
            wht_r = np.where(inside, np.maximum(map_coordinates(wht_e, [ey, ex], order=1, mode="constant", cval=0.0), 0.0), 0.0)
            num[y0:y1, x0:x1] += wht_r * sci_r
            den[y0:y1, x0:x1] += wht_r

    sci_out = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0).astype(np.float32)
    tile_tag = str(resolved_tile_id).replace(".", "-")
    arm_tag = f"-{image_set.arm_name}" if image_set.arm_name and image_set.arm_name != "default" else ""
    sci_out_path = dest_dir / f"coadd_image-{tile_tag}{arm_tag}.fits"
    wht_out_path = dest_dir / f"coadd_weight-{tile_tag}{arm_tag}.fits"
    fits.PrimaryHDU(data=sci_out, header=out_hdr).writeto(sci_out_path, overwrite=True, output_verify="silentfix")
    fits.PrimaryHDU(data=den.astype(np.float32), header=out_hdr).writeto(wht_out_path, overwrite=True, output_verify="silentfix")
    return CoaddSet(
        tile_id=str(resolved_tile_id),
        band=band,
        science_path=sci_out_path,
        weight_path=wht_out_path,
        backend="python",
        exposure_ids=tuple(ordered_exps),
        workdir=work_path,
        metadata={"arm_name": image_set.arm_name, "n_exposures": len(ordered_exps), "n_ccds": len(items)},
    )


# @sc [decision:images_and_psf.coadd_resampling]
def coadd(
    image_set: ImageSet,
    cond: SurveyConditions,
    *,
    backend: str = "swarp",
    workdir: str | Path | None = None,
    outdir: str | Path | None = None,
    band: str | None = None,
    tile_header: str | fits.Header | None = None,
    tile_id: str | None = None,
    container: str | Path | None = None,
    swarp_bin: str | None = None,
    nthreads: int = 4,
    subtract_back: bool | None = None,
    keep_intermediates: bool = False,
    shapepipe_naming: bool = False,
    exp_outdir: str | Path | None = None,
) -> CoaddSet:
    """Coadd single-exposure injected CCDs onto a tile grid via `SWarp` or a Python inverse-variance stack.

    Parameters
    ----------
    image_set : ImageSet
        Output of `images.inject` or `images.inject_arms`.
    cond : SurveyConditions
        Observing conditions carrying the target tile geometry (`tile_header`, `tile_id`).
    backend : {"swarp", "python"}
        Coaddition backend: `"swarp"` runs external `SWarp`; `"python"` performs a bilinear
        inverse-variance stack in NumPy/SciPy.
    workdir : path-like or None
        Node-local staging directory for MEF exposures and intermediates.
        Defaults to a unique directory inside `$SLURM_TMPDIR`.
    outdir : path-like or None
        Destination directory for final coadd science and weight FITS. Defaults to `workdir`.
    band : str or None
        Bandpass to coadd. Inferred from `image_set` when unambiguous.
    tile_header : str or fits.Header or None
        Explicit target coadd FITS header; defaults to `cond.tile_header`.
    tile_id : str or None
        Tile identifier used for output filenames; defaults to `cond.tile_id`.
    container : path-like or None
        Container SIF path when `swarp` is not directly on `PATH`.
    swarp_bin : str or None
        Explicit `swarp` binary path overriding auto-detection.
    nthreads : int
        Number of SWarp worker threads (`-NTHREADS`).
    subtract_back : bool or None
        Whether SWarp performs mesh background subtraction (`-SUBTRACT_BACK Y/N`).
        Defaults to `True` for `bg="real"` (real MegaCam exposures carry sky pedestals)
        and `False` for `bg="synthetic"`.
    keep_intermediates : bool
        Keep staged single-epoch MEF FITS and SWarp resample files inside `workdir`.
    """
    backend_norm = backend.lower()
    if backend_norm not in ("swarp", "python"):
        raise ValueError(f"coadd backend must be 'swarp' or 'python', got {backend!r}.")

    if band is None:
        bands = sorted({b for (_, _, b) in image_set.exposures.keys()})
        if len(bands) != 1:
            raise ValueError(f"Specify band explicitly; ImageSet has bands {bands}.")
        band = bands[0]

    resolved_tile_id = tile_id or getattr(cond, "tile_id", "tile")
    resolved_tile_hdr = tile_header if tile_header is not None else getattr(cond, "tile_header", None)
    work_path = _resolve_workdir(workdir)
    dest_dir = Path(outdir) if outdir is not None else work_path
    dest_dir.mkdir(parents=True, exist_ok=True)

    if backend_norm == "python":
        return _coadd_python(image_set, cond, band, resolved_tile_id, resolved_tile_hdr, work_path, dest_dir)

    items = [v for (_, _, b), v in image_set.exposures.items() if b == band]
    if not items:
        raise ValueError(f"ImageSet contains no exposures for band {band!r}.")
    phot_meta = _exposure_phot_meta(cond)
    zp_out = _infer_output_zeropoint(items, phot_meta)
    if resolved_tile_hdr is None:
        resolved_tile_hdr = _union_tan_header(items, zp_out)

    stage_dir = work_path / "swarp_stage"
    exp_dir = stage_dir / "exp"
    resamp_dir = stage_dir / "resample"
    sp_cache_dir = stage_dir / "sp_cache"
    resamp_dir.mkdir(parents=True, exist_ok=True)
    sp_cache_dir.mkdir(parents=True, exist_ok=True)

    mef_prefix = "simu" if shapepipe_naming else "inj"
    mef_dir = Path(exp_outdir) if exp_outdir is not None else exp_dir
    ordered_exps, sci_mefs, wht_mefs = _write_exposure_mefs(
        image_set,
        cond,
        mef_dir,
        band=band,
        zp_out=zp_out,
        prefix=mef_prefix,
        write_flags=bool(shapepipe_naming or exp_outdir is not None),
    )

    tile_tag = str(resolved_tile_id).replace(".", "-")
    if shapepipe_naming:
        sci_tmp = stage_dir / f"CFIS_simu_image-{tile_tag}.fits"
        wht_tmp = stage_dir / f"CFIS_simu_weight-{tile_tag}.fits"
    else:
        arm_tag = f"-{image_set.arm_name}" if image_set.arm_name and image_set.arm_name != "default" else ""
        sci_tmp = stage_dir / f"CFIS_inj_image-{tile_tag}{arm_tag}.fits"
        wht_tmp = stage_dir / f"CFIS_inj_weight-{tile_tag}{arm_tag}.fits"
    head_path = sci_tmp.with_suffix(".head")
    head_path.write_text(_build_tile_swarp_head(resolved_tile_hdr), encoding="utf-8")

    do_sub_back = (
        (image_set.noise_metadata.background_mode is BackgroundMode.REAL)
        if subtract_back is None
        else bool(subtract_back)
    )

    launcher = resolve_swarp_launcher(
        swarp_bin=swarp_bin,
        container=container,
        bind_paths=(work_path, dest_dir),
    )
    cmd = [
        *launcher,
        ",".join(str(p) for p in sci_mefs),
        "-IMAGEOUT_NAME",
        str(sci_tmp),
        "-WEIGHTOUT_NAME",
        str(wht_tmp),
        "-WEIGHT_TYPE",
        "MAP_WEIGHT",
        "-WEIGHT_IMAGE",
        ",".join(str(p) for p in wht_mefs),
        "-COMBINE_TYPE",
        "WEIGHTED",
        "-RESAMPLING_TYPE",
        "LANCZOS3",
        "-SUBTRACT_BACK",
        "Y" if do_sub_back else "N",
        "-FSCALE_KEYWORD",
        "FSCALE",
        "-GAIN_KEYWORD",
        "GAIN",
        "-COPY_KEYWORDS",
        "OBJECT,FILTER",
        "-RESAMPLE_DIR",
        str(resamp_dir),
        "-VMEM_DIR",
        str(resamp_dir),
        "-MEM_MAX",
        "4096",
        "-COMBINE_BUFSIZE",
        "4096",
        "-NTHREADS",
        str(int(nthreads)),
        "-WRITE_XML",
        "N",
        "-VERBOSE_TYPE",
        "QUIET",
    ]

    env = os.environ.copy()
    env.pop("OMP_NUM_THREADS", None)
    env["SP_CACHE_DIR"] = str(sp_cache_dir)

    proc = subprocess.run(cmd, cwd=str(stage_dir), env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"SWarp failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )

    # Record coadd zeropoint and exposure provenance in the coadd primary header.
    with fits.open(sci_tmp, mode="update") as hdul:
        h = hdul[0].header
        h["PHOTZP"] = float(zp_out)
        h.remove("HISTORY", ignore_missing=True, remove_all=True)
        for eid in ordered_exps:
            n_ext = sum(1 for (e, _, b) in image_set.exposures if e == eid and b == band)
            h.add_history(f"input image {mef_prefix}_image-{eid}.fits {n_ext} extension(s)")

    sci_out = dest_dir / sci_tmp.name
    wht_out = dest_dir / wht_tmp.name
    shutil.move(str(sci_tmp), str(sci_out))
    shutil.move(str(wht_tmp), str(wht_out))

    if not keep_intermediates:
        shutil.rmtree(stage_dir, ignore_errors=True)

    return CoaddSet(
        tile_id=str(resolved_tile_id),
        band=band,
        science_path=sci_out,
        weight_path=wht_out,
        backend="swarp",
        exposure_ids=tuple(ordered_exps),
        workdir=work_path,
        swarp_cmd=tuple(cmd),
        metadata={
            "arm_name": image_set.arm_name,
            "subtract_back": do_sub_back,
            "n_exposures": len(ordered_exps),
            "n_ccds": len(image_set.exposures),
        },
    )


# @sc [decision:images_and_psf.coadd_resampling]
def coadd_psf_stamps(
    stamps: Sequence[np.ndarray] | np.ndarray,
    weights: np.ndarray,
    *,
    shifts_px: np.ndarray | None = None,
    interpolant: str = "lanczos3",
) -> np.ndarray:
    """PSF of a coadd at one sky position: the weighted mean of its exposures' PSFs.

    Parameters
    ----------
    stamps : sequence of np.ndarray or np.ndarray
        One pixel-convolved PSF stamp per exposure, shape ``(n_exp, ny, nx)``, oriented and
        scaled like the coadd's pixel grid. Each is normalised to unit sum first.
    weights : np.ndarray
        Coadd weight of each exposure at this position, shape ``(n_exp,)``, for example the
        inverse sky variance; 0 for an exposure that does not cover it (chip gap, mask).
    shifts_px : np.ndarray or None, optional
        Shift ``(dx, dy)`` in pixels applied to each stamp by resampling, shape
        ``(n_exp, 2)``. A stamp drawn at sub-pixel offset ``(ox, oy)``, as the star falls in
        that exposure, returns to the stamp centre with ``(-ox, -oy)``; the result then
        includes the size and shape change that the coadd's resampling causes.
    interpolant : str, optional
        GalSim interpolant for the shifts. The default matches SWarp's ``LANCZOS3``.

    Returns
    -------
    np.ndarray
        Unit-sum PSF stamp, shape ``(ny, nx)``.
    """
    stamps = np.asarray(stamps, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != stamps.shape[:1] or not weights.sum() > 0.0:
        raise ValueError("weights must have one entry per stamp and a positive sum")
    stamps = stamps / stamps.sum(axis=(1, 2), keepdims=True)
    if shifts_px is not None:
        import galsim

        ny, nx = stamps.shape[1:]
        stamps = np.stack(
            [
                galsim.InterpolatedImage(
                    galsim.Image(stamp, scale=1.0), x_interpolant=interpolant
                )
                .shift(dx, dy)
                .drawImage(nx=nx, ny=ny, scale=1.0, method="no_pixel", dtype=np.float64)
                .array
                for stamp, (dx, dy) in zip(stamps, np.asarray(shifts_px, dtype=np.float64), strict=True)
            ]
        )
    psf = np.einsum("e,eyx->yx", weights, stamps)
    return psf / psf.sum()
