"""Quick stand-in for a measurement: `sep` (Source Extractor in Python) and GalSim HSM shapes.

Detection with the UNIONS 7x7 Gaussian kernel, Kron photometry, half-light radii, and optional
`REGAUSS` shapes, in process and in seconds. It is for quick tests of the machinery only: it does not
mask neighbours, so it is biased on blends, and nothing about photometry, blending or shear follows from
it. Those need the survey's own pipeline, `narcissus.measure.run_shapepipe`.

Not differentiable: discrete source detection and C++ HSM shape estimation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MeasuredCatalog,
    Reddening,
    Spin2Convention,
)

__all__ = ["SepConfig", "run_sep"]

# Detection filter: a Gaussian of FWHM 3 pixels (ShapePipe's gauss_3.0_7x7.conv).
DETECTION_KERNEL = np.array(
    [
        [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
        [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
        [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
        [0.068707, 0.296069, 0.710525, 0.951108, 0.710525, 0.296069, 0.068707],
        [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
        [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
        [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
    ]
)

# Largest distortion (a^2 - b^2) / (a^2 + b^2) that a measured shape can have; |g| = 0.905.
MAX_DISTORTION = 0.995


@dataclass(frozen=True)
class SepConfig:
    """Configuration for `run_sep`."""

    band: str = "cfis_megacam_r"
    zeropoint: float = 30.0
    detect_thresh: float = 1.0
    detect_minarea: int = 3
    filter_type: str = "conv"
    subtract_back: bool = False
    measure_shapes: bool = True
    stamp_size: int = 33
    spin2: Spin2Convention = Spin2Convention.IAU
    reddening: Reddening = Reddening.EXTINCTED
    seed_manifest: Mapping[str, int] | None = None
    adapter_version: str = "sep-hsm-v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "spin2", Spin2Convention.parse(self.spin2))


def _pixel_scale(header: fits.Header) -> float:
    """Pixel scale [arcsec] from a FITS header's `CD` matrix, or from `CDELT` without one."""
    if "CD1_1" in header:
        det = header["CD1_1"] * header["CD2_2"] - header.get("CD1_2", 0.0) * header.get("CD2_1", 0.0)
    else:
        det = header["CDELT1"] * header["CDELT2"]
    return float(np.sqrt(abs(det)) * 3600.0)


def _measure_hsm_shapes(
    data: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    psf_stamp: np.ndarray,
    *,
    pixel_scale: float,
    flip_e2: bool,
    stamp_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    import galsim

    n = len(xs)
    e1 = np.full(n, np.nan, dtype=np.float32)
    e2 = np.full(n, np.nan, dtype=np.float32)
    ny, nx = data.shape
    half = stamp_size // 2
    psf_img = galsim.Image(np.ascontiguousarray(psf_stamp, dtype=np.float64), scale=pixel_scale)

    for i in range(n):
        ix, iy = int(round(float(xs[i]))), int(round(float(ys[i])))
        if ix - half < 0 or ix + half + 1 > nx or iy - half < 0 or iy + half + 1 > ny:
            continue
        cutout = np.ascontiguousarray(
            data[iy - half : iy + half + 1, ix - half : ix + half + 1], dtype=np.float64
        )
        res = galsim.hsm.EstimateShear(
            galsim.Image(cutout, scale=pixel_scale), psf_img, shear_est="REGAUSS", strict=False
        )
        if res.error_message != "":
            continue
        ce1, ce2 = float(res.corrected_e1), float(res.corrected_e2)
        if not (np.isfinite(ce1) and np.isfinite(ce2)):
            continue
        # Noise takes some small galaxies past the unit disc. Dropping them would select on measured shape,
        # which alone gives a selection response of -0.05, so they keep their direction at the disc's edge.
        shrink = min(1.0, MAX_DISTORTION / max(float(np.hypot(ce1, ce2)), 1e-30))
        sh = galsim.Shear(e1=ce1 * shrink, e2=ce2 * shrink)
        e1[i] = np.float32(sh.g1)
        e2[i] = np.float32(-sh.g2 if flip_e2 else sh.g2)
    return e1, e2


def run_sep(
    image_path: str | Path,
    weight_path: str | Path | None = None,
    *,
    config: SepConfig = SepConfig(),
    psf_stamp: np.ndarray | None = None,
) -> MeasuredCatalog:
    """Detect and measure sources on a coadd FITS image with `sep` and optional GalSim HSM shapes."""
    import sep

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        science = fits.getdata(image_path, 0)
        header = fits.getheader(image_path, 0)
        weight = fits.getdata(weight_path, 0) if weight_path is not None else np.ones_like(science)

    data = np.ascontiguousarray(science, dtype=np.float64)
    wht = np.asarray(weight, dtype=np.float64)
    good_w = np.isfinite(wht) & (wht > 0.0)
    mask = ~good_w
    err = np.where(good_w, 1.0 / np.sqrt(np.where(good_w, wht, 1.0)), 1e10)

    if config.subtract_back:
        data = data - sep.Background(data, mask=mask).back()

    sep.set_extract_pixstack(max(3_000_000, data.size // 2))
    objs = sep.extract(
        data,
        thresh=config.detect_thresh,
        err=err,
        mask=mask,
        minarea=config.detect_minarea,
        filter_kernel=DETECTION_KERNEL / DETECTION_KERNEL.sum(),
        filter_type=config.filter_type,
        deblend_nthresh=32,
        deblend_cont=0.002,
    )

    n = len(objs)
    band = config.band
    zp = float(header.get("PHOTZP", config.zeropoint))
    pixel_scale = _pixel_scale(header)
    flux_scale = float(10.0 ** (0.4 * (22.5 - zp)))
    meta = CatalogMetadata(
        spin2=config.spin2,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=config.reddening,
        bands=(band,),
        detection_bands=(band,),
        adapter_version=config.adapter_version,
        seed_manifest=config.seed_manifest,
    )

    if n == 0:
        return MeasuredCatalog.from_arrays(
            {
                "meas_id": np.empty(0, dtype=np.int64),
                "ra": np.empty(0, dtype=np.float64),
                "dec": np.empty(0, dtype=np.float64),
                "e1": np.empty(0, dtype=np.float32),
                "e2": np.empty(0, dtype=np.float32),
                "weight": np.empty(0, dtype=np.float32),
                "hlr_obs": np.empty(0, dtype=np.float32),
                "snr": np.empty(0, dtype=np.float32),
                "flags": np.empty(0, dtype=np.int32),
                f"flux_{band}": np.empty(0, dtype=np.float32),
                f"flux_err_{band}": np.empty(0, dtype=np.float32),
            },
            metadata=meta,
        )

    x = np.asarray(objs["x"], dtype=np.float64)
    y = np.asarray(objs["y"], dtype=np.float64)
    a_raw, b_raw, t_raw = (np.asarray(objs[k], dtype=np.float64) for k in ("a", "b", "theta"))
    a = np.where(np.isfinite(a_raw) & (a_raw > 0.5), a_raw, 0.5)
    b = np.minimum(np.where(np.isfinite(b_raw) & (b_raw > 0.5), b_raw, 0.5), a)
    theta = np.clip(np.where(np.isfinite(t_raw), t_raw, 0.0), -0.5 * np.pi + 1e-6, 0.5 * np.pi - 1e-6)

    kronrad, krflag = sep.kron_radius(data, x, y, a, b, theta, 6.0, mask=mask)
    kronrad = np.where(np.isfinite(kronrad) & (kronrad > 0.0), np.clip(kronrad, 1.0, 10.0), 2.5)
    use_circle = (np.maximum(2.5 * kronrad * np.sqrt(a * b), 3.5) <= 3.5) | (krflag != 0)

    flux_e, fluxerr_e, eflag = sep.sum_ellipse(
        data, x, y, a, b, theta, 2.5 * kronrad, err=err, mask=mask, subpix=5
    )
    flux_c, fluxerr_c, cflag = sep.sum_circle(data, x, y, 3.5, err=err, mask=mask, subpix=5)
    flux_adu = np.where(use_circle, flux_c, flux_e)
    fluxerr_adu = np.where(use_circle, fluxerr_c, fluxerr_e)
    flags = np.asarray(objs["flag"], dtype=np.int32) | np.where(use_circle, cflag, eflag).astype(np.int32)

    r_half, _ = sep.flux_radius(
        data, x, y, np.maximum(6.0 * a, 10.0), 0.5, normflux=np.maximum(flux_adu, 1e-12), subpix=5
    )
    hlr_obs = np.where(np.isfinite(r_half) & (r_half > 0.0), r_half * pixel_scale, np.nan).astype(np.float32)

    flux_nmgy = (flux_adu * flux_scale).astype(np.float32)
    flux_err_nmgy = (fluxerr_adu * flux_scale).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(flux_err_nmgy > 0.0, flux_nmgy / flux_err_nmgy, np.nan).astype(np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        ra, dec = WCS(header).all_pix2world(x, y, 0)

    e1 = np.full(n, np.nan, dtype=np.float32)
    e2 = np.full(n, np.nan, dtype=np.float32)
    if config.measure_shapes and psf_stamp is not None:
        cd_det = float(header.get("CD1_1", -1.0)) * float(header.get("CD2_2", 1.0)) - float(
            header.get("CD1_2", 0.0)
        ) * float(header.get("CD2_1", 0.0))
        flip_e2 = (cd_det > 0.0) ^ (config.spin2 is Spin2Convention.HEALPIX)
        e1, e2 = _measure_hsm_shapes(
            data, x, y, psf_stamp, pixel_scale=pixel_scale, flip_e2=flip_e2, stamp_size=config.stamp_size
        )

    return MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(1, n + 1, dtype=np.int64),
            "ra": np.asarray(ra, dtype=np.float64),
            "dec": np.asarray(dec, dtype=np.float64),
            "e1": e1,
            "e2": e2,
            "weight": np.ones(n, dtype=np.float32),
            "hlr_obs": hlr_obs,
            "snr": snr,
            "flags": flags,
            f"flux_{band}": flux_nmgy,
            f"flux_err_{band}": flux_err_nmgy,
        },
        metadata=meta,
    )
