"""Source injection into real or synthetic single-exposure CCDs.

Implements the `images.inject` stage of `narcissus` (`architecture.md` §1, §4, §5.4, §6):
- Single-exposure injection only (no coadd-level injection).
- Strict noise ordering for `bg="real"`: render onto zero buffer, add Poisson shot noise
  using per-amplifier/empirical gain with exposure+CCD CRN seeds, add real CCD science
  image last, update variance/weight planes, and clip saturation on injected pixels.

A `Renderer` draws the light; what follows is the same for both. ``"galsim"`` draws one object at a time
with C++ GalSim, for any profile and any PSF. ``"batched"`` draws point sources and untruncated Sérsic
galaxies with PSFEx models through `images.chip`, about 600 times faster. With GalSim:
- `GSParams(folding_threshold=1e-4, maximum_fft_size=32768)`, `Lanczos(15)` PSF stamp
  interpolation, `method="no_pixel"` when `psf.includes_pixel`, and explicit stamp bounds with a sub-pixel offset.
- Shear-branch deduplication across paired arms (`noshear`/`1p`/`1m`/`mag_p`) with fixed
  unsheared stamp sizes and zero silent skips (`InjectionFlag` bitmask).
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
import dataclasses
from dataclasses import dataclass, field
from enum import IntFlag, StrEnum
import functools
import hashlib
import multiprocessing
from pathlib import Path
from typing import Any
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import galsim
import numpy as np

from narcissus.contracts import (
    BackgroundMode,
    EllipticityType,
    ExposureTable,
    InjectionFlag,
    MorphType,
    ObjectType,
    PsfField,
    PsfStamp,
    RenderMode,
    Spin2Convention,
    SurveyConditions,
    TruthCatalog,
)


class NoiseCancellation(StrEnum):
    """Paired-arm background/shot noise control mode for `images.inject`."""

    NONE = "none"
    COMMON = "common"
    INVERT = "invert"


class NoiseOrder(StrEnum):
    """Strict noise-addition order enforced by `images.inject`."""

    RENDER_POISSON_THEN_ADD_BACKGROUND = "render_poisson_then_add_background"
    RENDER_THEN_ADD_SYNTHETIC_NOISE = "render_then_add_synthetic_noise"


class Renderer(StrEnum):
    """What draws the light of the sources in `images.inject`."""

    GALSIM = "galsim"
    BATCHED = "batched"


class InjectionMask(IntFlag):
    """Pixel-plane mask bits written by `images.inject`."""

    NONE = 0
    INJECTED = 1 << 0
    INJECTED_CORE = 1 << 1
    SATURATED = 1 << 2
    EDGE_BUFFER = 1 << 3


@dataclass(frozen=True)
class NoiseMetadata:
    """Noise ordering, variance-update, and correlation metadata for single-exposure injection."""

    background_mode: BackgroundMode
    noise_order: NoiseOrder
    noise_cancellation: NoiseCancellation = NoiseCancellation.COMMON
    update_variance_plane: bool = True
    blank_sky_var_ratio: float = 1.0
    noise_corr: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.background_mode, BackgroundMode):
            raise ValueError(
                f"background_mode must be a BackgroundMode, got {self.background_mode!r}"
            )
        if not isinstance(self.noise_order, NoiseOrder):
            raise ValueError(f"noise_order must be a NoiseOrder, got {self.noise_order!r}")
        if not isinstance(self.noise_cancellation, NoiseCancellation):
            raise ValueError(
                f"noise_cancellation must be a NoiseCancellation, got {self.noise_cancellation!r}"
            )
        if self.background_mode is BackgroundMode.REAL:
            if self.noise_order is not NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND:
                raise ValueError(
                    "Real-background injection must use "
                    "NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND."
                )
            if self.noise_cancellation is NoiseCancellation.INVERT:
                raise ValueError(
                    "NoiseCancellation.INVERT is only valid for synthetic-background injection."
                )
        if not np.isfinite(self.blank_sky_var_ratio) or self.blank_sky_var_ratio <= 0.0:
            raise ValueError(
                f"blank_sky_var_ratio must be finite and > 0, got {self.blank_sky_var_ratio!r}"
            )
        if self.noise_corr is not None:
            corr = np.asarray(self.noise_corr)
            if corr.ndim != 2:
                raise ValueError(f"noise_corr must be a 2D lag array, got shape {corr.shape}")
from narcissus.survey.surveys.unions_conditions import (
    CCD_NX,
    CCD_NY,
    OVERSCAN_X,
    PsfExField,
    _resample_psfex_to_native,
    trim_megacam_array,
)

DEFAULT_FOLDING_THRESHOLD = 1e-4
DEFAULT_MAX_FFT_SIZE = 32768
DEFAULT_STAMP_MAX = 256
PSF_EVAL_CHUNK = 256
# @sc [label:units] nanomaggy-ab-zeropoint
# AB nanomaggy flux zeropoint (ZP = 22.5; flux = 10**((22.5 - mag) / 2.5)).
NANOMAGGY_ZP = 22.5

_FFT_SIZE_EXCEPTIONS = (galsim.GalSimFFTSizeError, galsim.GalSimFFTSizeWarning)


def default_gsparams(
    *,
    folding_threshold: float = DEFAULT_FOLDING_THRESHOLD,
    maximum_fft_size: int = DEFAULT_MAX_FFT_SIZE,
) -> galsim.GSParams:
    """Return the canonical C++ GalSim `GSParams` for single-exposure injection."""
    return galsim.GSParams(
        folding_threshold=float(folding_threshold),
        maximum_fft_size=int(maximum_fft_size),
    )


def _make_galsim_interpolant(name: str) -> galsim.Interpolant:
    key = name.lower().strip()
    if key.startswith("lanczos"):
        order = int(key[len("lanczos") :])
        return galsim.Lanczos(order)
    if key == "quintic":
        return galsim.Quintic()
    if key == "cubic":
        return galsim.Cubic()
    if key == "linear":
        return galsim.Linear()
    raise ValueError(f"Unsupported GalSim interpolant {name!r}.")


def _stable_arm_salt(arm_name: str) -> int:
    digest = hashlib.blake2b(arm_name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _draw_poisson_residual(lam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw zero-mean source shot-noise fluctuations with per-pixel common random numbers.

    Draws one unit-normal deviate per pixel independent of ``lam`` so paired
    sheared arms sharing a seed share the exact pixel noise grid, then scales
    by ``sqrt(lam)`` where ``lam > 0``.
    """
    z = rng.standard_normal(size=lam.shape)
    return np.where(lam > 0.0, z * np.sqrt(np.maximum(lam, 0.0)), 0.0)


def _build_gain_map(
    ny: int,
    nx: int,
    gain: float,
    amp_gains: list[float] | np.ndarray | None,
    amp_split_x: int | None,
) -> np.ndarray:
    """Build per-pixel gain map [e-/ADU] supporting 1-amp and 2-amp MegaCam CCDs."""
    g_map = np.full((ny, nx), float(gain), dtype=np.float64)
    if amp_gains is not None and len(amp_gains) >= 2:
        ga, gb = float(amp_gains[0]), float(amp_gains[1])
        if ga > 0.0 and gb > 0.0:
            split = int(amp_split_x) if (amp_split_x is not None and 0 < int(amp_split_x) < nx) else (nx // 2)
            g_map[:, :split] = ga
            g_map[:, split:] = gb
    return g_map


def _to_galsim_shear(
    e1: float,
    e2: float,
    spin2: Spin2Convention,
    ellipticity_type: EllipticityType,
) -> galsim.Shear:
    s1 = float(e1)
    s2 = float(e2) if spin2 is Spin2Convention.IAU else -float(e2)
    if ellipticity_type is EllipticityType.SHEAR:
        return galsim.Shear(g1=s1, g2=s2)
    return galsim.Shear(e1=s1, e2=s2)


def _batched_columns(c: Mapping[str, Any], flux_scale: float, apply_lensing_mu: bool) -> dict[str, np.ndarray]:
    """Flux [ADU], half-light radius, Sérsic index, and shape of one arm's objects as they are drawn: sheared and magnified."""
    star, point = c["object_type"] == ObjectType.STAR, c["morph_type"] == MorphType.POINT
    sign = 1.0 if c["spin2"] is Spin2Convention.IAU else -1.0
    e, gamma = (np.where(star, 0.0, c[f"{k}1{s}"] + 1j * sign * c[f"{k}2{s}"]) for k, s in (("e", "_int"), ("gamma", "")))
    if c["ellipticity_type"] is EllipticityType.DISTORTION:
        e = e / (1.0 + np.sqrt(1.0 - np.abs(e) ** 2))
    kappa = np.where(star, 0.0, c["kappa"].astype(float))
    mu = 1.0 / ((1.0 - kappa) ** 2 - np.abs(gamma) ** 2) if apply_lensing_mu else np.ones(len(e))
    g = gamma / (1.0 - kappa)
    shape = (e + g) / (1.0 + np.conj(g) * e)
    return dict(
        flux=c["flux"] * flux_scale * mu, hlr=c["hlr"] * np.sqrt(mu), n=np.clip(c["sersic_n"], 0.3, 6.2),
        g1=shape.real, g2=shape.imag, point=star | point,
    )


def _build_base_profile(
    *,
    object_type: int,
    morph_type: int,
    flux_adu: float,
    hlr: float,
    sersic_n: float,
    bulge_frac: float,
    bulge_hlr: float,
    e1_int: float,
    e2_int: float,
    spin2: Spin2Convention,
    ellipticity_type: EllipticityType,
    gsparams: galsim.GSParams,
    trunc_hlr: float | None = None,
    flux_untruncated: bool = False,
) -> galsim.GSObject:
    """Construct the unlensed (intrinsic) GalSim profile in sky coordinates."""
    if object_type == int(ObjectType.STAR) or morph_type == int(MorphType.POINT):
        return galsim.DeltaFunction(flux=float(flux_adu), gsparams=gsparams)

    if morph_type == int(MorphType.SERSIC):
        n_val = float(np.clip(sersic_n, 0.3, 6.2))
        hlr_val = float(hlr)
        trunc = float(trunc_hlr * hlr_val) if trunc_hlr is not None else 0.0
        if trunc == 0.0 and abs(n_val - 1.0) < 1e-6:
            gal: galsim.GSObject = galsim.Exponential(
                half_light_radius=hlr_val, flux=float(flux_adu), gsparams=gsparams
            )
        elif trunc == 0.0 and abs(n_val - 0.5) < 1e-6:
            gal = galsim.Gaussian(
                half_light_radius=hlr_val, flux=float(flux_adu), gsparams=gsparams
            )
        elif trunc == 0.0 and abs(n_val - 4.0) < 1e-6:
            gal = galsim.DeVaucouleurs(
                half_light_radius=hlr_val, flux=float(flux_adu), gsparams=gsparams
            )
        else:
            gal = galsim.Sersic(
                n=n_val,
                half_light_radius=hlr_val,
                flux=float(flux_adu),
                trunc=trunc,
                flux_untruncated=bool(flux_untruncated),
                gsparams=gsparams,
            )
    elif morph_type == int(MorphType.BDF):
        bf = float(np.clip(bulge_frac, 0.0, 1.0))
        disc_hlr = float(hlr)
        b_hlr = float(bulge_hlr) if np.isfinite(bulge_hlr) and bulge_hlr > 0.0 else disc_hlr
        comps: list[galsim.GSObject] = []
        if bf > 0.0:
            comps.append(
                galsim.DeVaucouleurs(
                    half_light_radius=b_hlr,
                    flux=float(flux_adu) * bf,
                    gsparams=gsparams,
                )
            )
        if bf < 1.0:
            comps.append(
                galsim.Exponential(
                    half_light_radius=disc_hlr,
                    flux=float(flux_adu) * (1.0 - bf),
                    gsparams=gsparams,
                )
            )
        gal = comps[0] if len(comps) == 1 else galsim.Add(comps, gsparams=gsparams)
    else:
        raise NotImplementedError(
            f"MorphType {morph_type!r} is not implemented in Slice 1 images.inject."
        )

    if e1_int != 0.0 or e2_int != 0.0:
        gal = gal.shear(_to_galsim_shear(e1_int, e2_int, spin2, ellipticity_type))
    return gal


def _apply_lensing(
    gal: galsim.GSObject,
    *,
    object_type: int,
    morph_type: int,
    gamma1: float,
    gamma2: float,
    kappa: float,
    spin2: Spin2Convention,
    apply_lensing_mu: bool = True,
) -> galsim.GSObject:
    """Apply cosmic reduced shear and optional magnification to extragalactic profiles."""
    if object_type == int(ObjectType.STAR):
        return gal
    g1_gs = float(gamma1)
    g2_gs = float(gamma2) if spin2 is Spin2Convention.IAU else -float(gamma2)
    k = float(kappa)
    if g1_gs == 0.0 and g2_gs == 0.0 and k == 0.0:
        return gal
    denom = (1.0 - k) ** 2 - g1_gs * g1_gs - g2_gs * g2_gs
    if denom <= 0.0:
        raise ValueError(f"Non-positive inverse magnification denominator {denom}.")
    mu = (1.0 / denom) if apply_lensing_mu else 1.0
    if morph_type == int(MorphType.POINT):
        return gal.withFlux(gal.flux * mu)
    g1_red = g1_gs / (1.0 - k)
    g2_red = g2_gs / (1.0 - k)
    if apply_lensing_mu:
        return gal.lens(g1=g1_red, g2=g2_red, mu=mu)
    return gal.shear(g1=g1_red, g2=g2_red)


def _psf_to_gsobject(
    psf_val: PsfStamp | galsim.GSObject,
    local_wcs: galsim.LocalWCS,
    *,
    pixel_frame: bool,
    gsparams: galsim.GSParams,
) -> tuple[galsim.GSObject, str]:
    """Convert a `PsfStamp` or `GSObject` to a sky-frame `GSObject` and draw method."""
    if isinstance(psf_val, galsim.GSObject):
        return psf_val, "auto"
    if not isinstance(psf_val, PsfStamp):
        raise TypeError(f"Expected PsfStamp or galsim.GSObject, got {type(psf_val).__name__}.")
    interp = _make_galsim_interpolant(psf_val.interpolant)
    arr = np.ascontiguousarray(psf_val.image, dtype=np.float64)
    if pixel_frame:
        pix_obj = galsim.InterpolatedImage(
            galsim.Image(arr, scale=1.0),
            normalization="flux",
            x_interpolant=interp,
            gsparams=gsparams,
        )
        sky_obj = local_wcs.toWorld(pix_obj)
    else:
        sky_obj = galsim.InterpolatedImage(
            galsim.Image(arr, scale=float(psf_val.pixel_scale)),
            normalization="flux",
            x_interpolant=interp,
            gsparams=gsparams,
        )
    return sky_obj, psf_val.draw_method


def _load_real_ccd_masks(
    row: Mapping[str, Any],
    background_images: Mapping[tuple[int, int], Any] | None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Load trimmed `(weight, flag, has_real_weight)` planes when available for synthetic mode."""
    exp_id = int(row["exp_id"])
    ccd_id = int(row["ccd_id"])
    nx = int(row["naxis1"])
    ny = int(row["naxis2"])
    overscan = int(round(-float(row["trim_offset_x"])))
    ext_hdu = int(row.get("ext_hdu", ccd_id + 1))

    if background_images is not None and (exp_id, ccd_id) in background_images:
        entry = background_images[(exp_id, ccd_id)]
        if isinstance(entry, tuple):
            has_w = len(entry) > 1 and entry[1] is not None
            wht = np.asarray(entry[1]) if has_w else np.ones((ny, nx), dtype=np.float32)
            flg = np.asarray(entry[2]) if len(entry) > 2 and entry[2] is not None else None
            return wht, flg, has_w
        return np.ones((ny, nx), dtype=np.float32), None, False

    wht_path = str(row.get("weight_path", ""))
    has_w = bool(wht_path and Path(wht_path).exists())
    if has_w:
        with fits.open(wht_path) as hdul:
            hdu_idx = ext_hdu if len(hdul) > ext_hdu else 0
            wht = trim_megacam_array(hdul[hdu_idx].data, overscan_x=overscan, nx=nx, ny=ny).copy()
    else:
        wht = np.ones((ny, nx), dtype=np.float32)

    flg_path = str(row.get("mask_path", ""))
    flg: np.ndarray | None = None
    if flg_path and Path(flg_path).exists():
        with fits.open(flg_path) as hdul:
            hdu_idx = ext_hdu if len(hdul) > ext_hdu else 0
            flg = trim_megacam_array(hdul[hdu_idx].data, overscan_x=overscan, nx=nx, ny=ny).copy()

    return wht, flg, has_w


def _load_real_ccd_planes(
    row: Mapping[str, Any],
    background_images: Mapping[tuple[int, int], Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load trimmed `(science, weight, flag)` planes for one real exposure CCD."""
    exp_id = int(row["exp_id"])
    ccd_id = int(row["ccd_id"])
    nx = int(row["naxis1"])
    ny = int(row["naxis2"])
    overscan = int(round(-float(row["trim_offset_x"])))
    ext_hdu = int(row.get("ext_hdu", ccd_id + 1))

    if background_images is not None and (exp_id, ccd_id) in background_images:
        entry = background_images[(exp_id, ccd_id)]
        if isinstance(entry, tuple):
            sci = np.asarray(entry[0])
            wht = np.asarray(entry[1]) if len(entry) > 1 and entry[1] is not None else np.ones((ny, nx), dtype=np.float32)
            flg = np.asarray(entry[2]) if len(entry) > 2 and entry[2] is not None else None
        else:
            sci = np.asarray(entry)
            wht = np.ones((ny, nx), dtype=np.float32)
            flg = None
        return sci, wht, flg

    img_path = str(row["image_path"])
    if not img_path:
        raise FileNotFoundError(
            f"bg='real' requires image_path or background_images for (exp_id={exp_id}, ccd_id={ccd_id})."
        )
    with fits.open(img_path) as hdul:
        hdu_idx = ext_hdu if len(hdul) > ext_hdu else 0
        raw_sci = hdul[hdu_idx].data
        sci = trim_megacam_array(raw_sci, overscan_x=overscan, nx=nx, ny=ny).copy()

    wht_path = str(row["weight_path"])
    if wht_path and Path(wht_path).exists():
        with fits.open(wht_path) as hdul:
            hdu_idx = ext_hdu if len(hdul) > ext_hdu else 0
            wht = trim_megacam_array(hdul[hdu_idx].data, overscan_x=overscan, nx=nx, ny=ny).copy()
    else:
        wht = np.ones((ny, nx), dtype=np.float32)

    flg_path = str(row["mask_path"])
    flg: np.ndarray | None = None
    if flg_path and Path(flg_path).exists():
        with fits.open(flg_path) as hdul:
            hdu_idx = ext_hdu if len(hdul) > ext_hdu else 0
            flg = trim_megacam_array(hdul[hdu_idx].data, overscan_x=overscan, nx=nx, ny=ny).copy()

    return sci, wht, flg


@dataclass
class InjectedExposure:
    """Injected single-exposure CCD image planes, variance, mask bits, and WCS header."""

    exp_id: int
    ccd_id: int
    band: str
    science: np.ndarray
    weight: np.ndarray
    variance: np.ndarray
    injection_mask: np.ndarray
    header: str
    flag: np.ndarray | None = None
    n_rendered: int = 0
    n_saturated_pixels: int = 0


@dataclass
class ImageSet:
    """Collection of injected single-exposure CCDs and per-object injection bookkeeping."""

    exposures: dict[tuple[int, int, str], InjectedExposure]
    object_ids: np.ndarray
    injected: np.ndarray
    injection_flags: np.ndarray
    n_exposures_hit: np.ndarray
    noise_metadata: NoiseMetadata
    seed_manifest: dict[str, int]
    dark: bool = False
    arm_name: str = "default"
    stats: dict[str, Any] = field(default_factory=dict)

    def get_ccd(self, exp_id: int, ccd_id: int, band: str = "cfis_megacam_r") -> InjectedExposure:
        return self.exposures[(int(exp_id), int(ccd_id), str(band))]


def _exposure_row_dict(exposures: ExposureTable, idx: int) -> dict[str, Any]:
    return {col: exposures.table[col][idx].as_py() for col in exposures.column_names}


def _evaluate_ccd_psfs(
    psf_field: PsfField,
    exp_id: int,
    ccd_id: int,
    band: str,
    ra: np.ndarray,
    dec: np.ndarray,
    x_1based: np.ndarray,
    y_1based: np.ndarray,
    locals_: list[galsim.LocalWCS],
    gsparams: galsim.GSParams,
) -> tuple[list[galsim.GSObject], str]:
    """Evaluate sky-frame GalSim PSF objects for all candidate objects on one CCD."""
    n = len(locals_)
    if n == 0:
        draw_method = "no_pixel" if psf_field.includes_pixel else "auto"
        return [], draw_method

    if hasattr(psf_field, "eval_at_pixels"):
        out: list[galsim.GSObject] = []
        interp = _make_galsim_interpolant(psf_field.interpolant)
        for k in range(0, n, PSF_EVAL_CHUNK):
            sl = slice(k, k + PSF_EVAL_CHUNK)
            stamps = psf_field.eval_at_pixels(x_1based[sl], y_1based[sl], exp_id=exp_id, ccd_id=ccd_id)
            for st, lw in zip(stamps, locals_[sl]):
                pix_obj = galsim.InterpolatedImage(
                    galsim.Image(np.ascontiguousarray(st, dtype=np.float64), scale=1.0),
                    normalization="flux",
                    x_interpolant=interp,
                    gsparams=gsparams,
                )
                out.append(lw.toWorld(pix_obj))
        return out, "no_pixel"

    out = []
    draw_method = "no_pixel" if psf_field.includes_pixel else "auto"
    for r, d, lw in zip(ra, dec, locals_):
        val = psf_field.eval(
            float(r),
            float(d),
            exp_id=exp_id,
            ccd_id=ccd_id,
            band=band,
            render_mode=RenderMode.POSITION,
        )
        obj, dm = _psf_to_gsobject(val, lw, pixel_frame=False, gsparams=gsparams)
        out.append(obj)
        draw_method = dm
    return out, draw_method


# @sc [decision:images_and_psf.injection_domain_and_noise,label:ordering] single-exposure-real-bg-noise-order
# Render synthetic flux to zero buffer -> add CRN Poisson residual -> add real CCD image last -> clip saturation; reuse unsheared stamp_n across all paired arms.
def inject_arms(
    arms: Mapping[str, TruthCatalog],
    cond: SurveyConditions,
    *,
    bg: str | BackgroundMode = BackgroundMode.REAL,
    noise_cancellation: str | NoiseCancellation = NoiseCancellation.COMMON,
    dark: bool = False,
    band: str | None = None,
    stamp_max: int = DEFAULT_STAMP_MAX,
    gsparams: galsim.GSParams | None = None,
    trunc_hlr: float | None = None,
    flux_untruncated: bool = False,
    add_noise: bool | None = None,
    background_images: Mapping[tuple[int, int], Any] | None = None,
    use_real_masks: bool = False,
    include_shot_noise: bool = True,
    update_variance_plane: bool = False,
    clip_saturation: bool = True,
    apply_lensing_mu: bool = True,
    renderer: str | Renderer = Renderer.GALSIM,
) -> dict[str, ImageSet]:
    """Inject one or more paired `TruthCatalog` arms into single exposures with deduplication.

    All arms must share the same `object_id` ordering (e.g. `noshear`, `1p`, `1m`, `mag_p`).
    Stars and any objects whose sky position, flux, shear, and convergence are identical
    across arms are rendered once per CCD and accumulated onto every matching arm, using
    a fixed unsheared stamp size per object.

    ``renderer="batched"`` needs a `PsfExField`, and draws only point sources and Sérsic galaxies without truncation.
    """
    if not arms:
        raise ValueError("arms must be a non-empty mapping of arm_name -> TruthCatalog.")
    if cond.exposures is None:
        raise ValueError("SurveyConditions.exposures is required for single-exposure images.inject.")
    if cond.psf_true is None:
        raise ValueError("SurveyConditions.psf_true is required for single-exposure images.inject.")

    bg_mode = BackgroundMode(bg) if not isinstance(bg, BackgroundMode) else bg
    nc_mode = (
        NoiseCancellation(noise_cancellation)
        if not isinstance(noise_cancellation, NoiseCancellation)
        else noise_cancellation
    )
    noise_order = (
        NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND
        if bg_mode is BackgroundMode.REAL
        else NoiseOrder.RENDER_THEN_ADD_SYNTHETIC_NOISE
    )
    noise_meta = NoiseMetadata(
        background_mode=bg_mode,
        noise_order=noise_order,
        noise_cancellation=nc_mode,
        update_variance_plane=bool(update_variance_plane),
    )

    arm_names = list(arms.keys())
    ref_truth = arms[arm_names[0]]
    ref_ids = ref_truth["object_id"]
    n_obj = len(ref_truth)
    for name in arm_names[1:]:
        if len(arms[name]) != n_obj or not np.array_equal(arms[name]["object_id"], ref_ids):
            raise ValueError(
                f"Paired arm {name!r} must have identical object_id ordering to {arm_names[0]!r}."
            )

    if band is None:
        if len(ref_truth.metadata.bands) != 1:
            raise ValueError(
                f"Specify band explicitly when TruthCatalog has multiple bands: {ref_truth.metadata.bands}"
            )
        band = ref_truth.metadata.bands[0]
    flux_col = f"flux_{band}"

    seed_manifest: dict[str, int] = dict(cond.exposures.metadata.seed_manifest or {})
    if ref_truth.metadata.seed_manifest:
        for k, v in ref_truth.metadata.seed_manifest.items():
            seed_manifest.setdefault(k, int(v))
    shot_seed = int(seed_manifest.get("shot_noise", 1001))
    bg_seed = int(seed_manifest.get("background", 2002))

    gs_params = default_gsparams() if gsparams is None else gsparams
    exposures = cond.exposures
    psf_field = cond.psf_true
    renderer = Renderer(renderer)
    if renderer is Renderer.BATCHED:
        drawable = all(np.isin(t["morph_type"], (MorphType.POINT, MorphType.SERSIC)).all() for t in arms.values())
        if type(psf_field) is not PsfExField or trunc_hlr is not None or not drawable:
            raise ValueError(
                "renderer='batched' draws point sources and untruncated Sersic galaxies with a PsfExField; use renderer='galsim'."
            )

    # Precompute tile edge-buffer flags if tile geometry is available on cond.
    tile_edge_mask: dict[str, np.ndarray] = {name: np.zeros(n_obj, dtype=bool) for name in arm_names}
    edge_buf_px = cond.instrument.edge_buffer_px if cond.instrument is not None else 0
    tile_header_str = getattr(cond, "tile_header", None)
    if tile_header_str and edge_buf_px > 0 and n_obj > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            t_hdr = fits.Header.fromstring(str(tile_header_str), sep="\n")
            t_wcs = WCS(t_hdr)
            t_nx = int(t_hdr["NAXIS1"])
            t_ny = int(t_hdr["NAXIS2"])
        for name, truth in arms.items():
            tx, ty = t_wcs.all_world2pix(truth["ra"], truth["dec"], 1)
            in_tile = (tx >= 0.5) & (tx <= t_nx + 0.5) & (ty >= 0.5) & (ty <= t_ny + 0.5)
            in_buf = in_tile & (
                (tx < edge_buf_px + 0.5)
                | (tx > t_nx - edge_buf_px + 0.5)
                | (ty < edge_buf_px + 0.5)
                | (ty > t_ny - edge_buf_px + 0.5)
            )
            tile_edge_mask[name] = in_buf

    arm_exposures: dict[str, dict[tuple[int, int, str], InjectedExposure]] = {
        name: {} for name in arm_names
    }
    arm_flags: dict[str, np.ndarray] = {
        name: np.zeros(n_obj, dtype=np.uint32) for name in arm_names
    }
    arm_hits: dict[str, np.ndarray] = {
        name: np.zeros(n_obj, dtype=np.int32) for name in arm_names
    }
    for name in arm_names:
        arm_flags[name][tile_edge_mask[name]] |= np.uint32(InjectionFlag.EDGE_BUFFER)
        if dark:
            arm_flags[name][:] |= np.uint32(InjectionFlag.ZERO_FLUX)
        else:
            zero_mask = arms[name][flux_col] <= 0.0
            arm_flags[name][zero_mask] |= np.uint32(InjectionFlag.ZERO_FLUX)

    dedup_total_requests = 0
    dedup_unique_renders = 0

    # Pre-extract per-arm NumPy views once.
    arm_cols = {
        name: {
            "ra": truth["ra"],
            "dec": truth["dec"],
            "flux": truth[flux_col],
            "object_type": truth["object_type"],
            "morph_type": truth["morph_type"],
            "hlr": truth["hlr"],
            "sersic_n": truth["sersic_n"],
            "bulge_frac": truth["bulge_frac"],
            "bulge_hlr": truth["bulge_hlr"],
            "e1_int": truth["e1_int"],
            "e2_int": truth["e2_int"],
            "gamma1": truth["gamma1"],
            "gamma2": truth["gamma2"],
            "kappa": truth["kappa"],
            "spin2": truth.metadata.spin2,
            "ellipticity_type": truth.metadata.ellipticity_type,
        }
        for name, truth in arms.items()
    }

    margin = 0.5 * float(stamp_max)

    for row_idx in range(len(exposures)):
        row = _exposure_row_dict(exposures, row_idx)
        if str(row["band"]) != band:
            continue
        exp_id = int(row["exp_id"])
        ccd_id = int(row["ccd_id"])
        nx = int(row["naxis1"])
        ny = int(row["naxis2"])
        zp = float(row["zeropoint"])
        noise_var = float(row["noise_var"])
        blank_var_ratio = float(row.get("blank_sky_var_ratio", 1.0))
        gain = float(row["gain"])
        amp_gains = row.get("amp_gains")
        amp_split_x = row.get("amp_split_x")
        sat_adu = float(row["saturation_adu"])
        if cond.instrument is not None and np.isfinite(cond.instrument.saturation_adu):
            sat_adu = min(sat_adu, float(cond.instrument.saturation_adu))
        hdr_str = str(row["wcs_header"])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            hdr = fits.Header.fromstring(hdr_str, sep="\n")
            wcs = WCS(hdr)
            gwcs = galsim.GSFitsWCS(header=hdr)

        if bg_mode is BackgroundMode.REAL:
            real_sci, wht_orig, flg_orig = _load_real_ccd_planes(row, background_images)
            has_real_wht = True
        else:
            real_sci = np.zeros((ny, nx), dtype=np.float32)
            if use_real_masks:
                wht_orig, flg_orig, has_real_wht = _load_real_ccd_masks(row, background_images)
            else:
                wht_orig = np.ones((ny, nx), dtype=np.float32)
                flg_orig = None
                has_real_wht = False

        gain_map = _build_gain_map(ny, nx, gain, amp_gains, amp_split_x)
        flux_scale = 10.0 ** (0.4 * (zp - NANOMAGGY_ZP))

        # Project all arms to CCD pixel coordinates (pre-filtering to CCD sky bbox + 0.3 deg
        # margin so far-away objects never hit cubic TAN+PV polynomial fold-over outside the CCD).
        ra_min = float(row["ra_min"])
        ra_max = float(row["ra_max"])
        dec_min = float(row["dec_min"])
        dec_max = float(row["dec_max"])
        dec_mid = 0.5 * (dec_min + dec_max)
        cos_dec = max(float(np.cos(np.deg2rad(dec_mid))), 0.05)
        pad_dec = 0.3
        pad_ra = pad_dec / cos_dec

        arm_xy: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        candidate_mask = np.zeros(n_obj, dtype=bool)
        for name in arm_names:
            cols = arm_cols[name]
            if n_obj == 0:
                arm_xy[name] = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
                continue
            ra_arr = cols["ra"]
            dec_arr = cols["dec"]
            bad_coord = ~(np.isfinite(ra_arr) & np.isfinite(dec_arr))
            if np.any(bad_coord):
                arm_flags[name][bad_coord] |= np.uint32(InjectionFlag.WCS_FOLD_ERROR)

            x = np.full(n_obj, np.nan, dtype=np.float64)
            y = np.full(n_obj, np.nan, dtype=np.float64)
            if ra_min <= ra_max:
                ra_near = (ra_arr >= ra_min - pad_ra) & (ra_arr <= ra_max + pad_ra)
            else:
                ra_near = (ra_arr >= ra_min - pad_ra) | (ra_arr <= ra_max + pad_ra)
            near = (~bad_coord) & ra_near & (dec_arr >= dec_min - pad_dec) & (dec_arr <= dec_max + pad_dec)
            near_idx = np.flatnonzero(near)
            if near_idx.size > 0:
                try:
                    xn, yn = wcs.all_world2pix(ra_arr[near_idx], dec_arr[near_idx], 1)
                    xn = np.asarray(xn, dtype=np.float64)
                    yn = np.asarray(yn, dtype=np.float64)
                except Exception:
                    arm_flags[name][near_idx] |= np.uint32(InjectionFlag.WCS_FOLD_ERROR)
                    arm_xy[name] = (x, y)
                    continue
                bad_wcs = ~(np.isfinite(xn) & np.isfinite(yn))
                if np.any(bad_wcs):
                    arm_flags[name][near_idx[bad_wcs]] |= np.uint32(InjectionFlag.WCS_FOLD_ERROR)
                x[near_idx] = xn
                y[near_idx] = yn
                on_near = (~bad_wcs) & (xn > 1.0 - margin) & (xn < nx + margin) & (yn > 1.0 - margin) & (yn < ny + margin)
                candidate_mask[near_idx[on_near]] = True
            arm_xy[name] = (x, y)

        cand_indices = np.flatnonzero(candidate_mask)
        syn_bufs = {name: np.zeros((ny, nx), dtype=np.float64) for name in arm_names}
        inj_masks = {name: np.zeros((ny, nx), dtype=np.uint8) for name in arm_names}
        n_rendered = {name: 0 for name in arm_names}
        rendered_pixels: dict[str, list[tuple[int, tuple[slice, slice]]]] = {name: [] for name in arm_names}

        def deposit(names: list[str], oi: int, pixels: tuple[slice, slice], light: np.ndarray, xi: float, yi: float) -> None:
            """Add one object's light to the buffers of these arms and record where it fell."""
            peak = float(np.max(light))
            inj_pix = light > (1e-5 * peak) if peak > 0.0 else np.zeros(light.shape, dtype=bool)
            core_pix = light >= (0.05 * peak) if peak > 0.0 else np.zeros(light.shape, dtype=bool)

            ix = int(round(xi)) - 1
            iy = int(round(yi)) - 1
            center_masked = False
            if 0 <= ix < nx and 0 <= iy < ny:
                if wht_orig[iy, ix] <= 0 or (flg_orig is not None and flg_orig[iy, ix] != 0):
                    center_masked = True

            for name in names:
                syn_bufs[name][pixels] += light
                inj_masks[name][pixels][inj_pix] |= np.uint8(InjectionMask.INJECTED)
                inj_masks[name][pixels][core_pix] |= np.uint8(InjectionMask.INJECTED_CORE)
                arm_hits[name][oi] += 1
                n_rendered[name] += 1
                rendered_pixels[name].append((oi, pixels))
                if center_masked:
                    arm_flags[name][oi] |= np.uint32(InjectionFlag.MASKED)

        if dark or cand_indices.size == 0:
            pass
        elif renderer is Renderer.BATCHED:
            from narcissus.images.chip import ChipDrawer, stamp_index

            model = psf_field.get_model(exp_id, ccd_id)
            basis = _resample_psfex_to_native(model.basis, model.psf_samp) if psf_field.vary else psf_field.center_stamp(exp_id, ccd_id)[None]
            drawer = ChipDrawer(hdr, basis, model.frame)
            drawn = {name: _batched_columns(arm_cols[name], flux_scale, apply_lensing_mu) for name in arm_names}
            for name in arm_names:
                x, y = arm_xy[name]
                drawn[name] |= {"x": x, "y": y, "on": (
                    (arm_cols[name]["flux"] > 0.0) & (x > 1.0 - margin) & (x < nx + margin) & (y > 1.0 - margin) & (y < ny + margin)
                )}
            first = drawn[arm_names[0]]
            # What is the same in every arm is drawn once. Every arm keeps the first one's stamp sizes.
            same = np.all([np.equal(c[k], first[k]) for c in drawn.values() for k in first], axis=0)
            with np.errstate(divide="ignore"):
                size = stamp_index(NANOMAGGY_ZP - 2.5 * np.log10(arm_cols[arm_names[0]]["flux"]), arm_cols[arm_names[0]]["hlr"])
            size[first["point"]] = 0
            for names, mine in [(arm_names, same), *(([name], ~same) for name in arm_names)]:
                c = drawn[names[0]]
                for point in (True, False):
                    i = np.flatnonzero(mine & c["on"] & (c["point"] == point))
                    dedup_total_requests += len(names) * len(i)
                    dedup_unique_renders += len(i)
                    sersic = None if point else tuple(c[k][i] for k in ("hlr", "n", "g1", "g2"))
                    for k, pixels, light in drawer.stamps(c["x"][i], c["y"][i], c["flux"][i], size[i], sersic):
                        deposit(names, int(i[k]), pixels, light, c["x"][i[k]], c["y"][i[k]])
        else:
            # Stream candidate objects in chunks of PSF_EVAL_CHUNK so per-object
            # `galsim.InterpolatedImage` PSF objects (and their cached k-space FFTs)
            # are built on demand and freed after each object rather than held for
            # the entire CCD.
            img_bounds = galsim.BoundsI(1, nx, 1, ny)
            is_psfex = isinstance(psf_field, PsfExField)
            psfex_interp = _make_galsim_interpolant(psf_field.interpolant) if is_psfex else None
            const_psfex_pix = (
                galsim.InterpolatedImage(
                    galsim.Image(
                        np.ascontiguousarray(psf_field.center_stamp(exp_id, ccd_id), dtype=np.float64),
                        scale=1.0,
                    ),
                    normalization="flux",
                    x_interpolant=psfex_interp,
                    gsparams=gs_params,
                )
                if (type(psf_field) is PsfExField and not psf_field.vary)
                else None
            )
            draw_method = "no_pixel" if psf_field.includes_pixel else "auto"

            for chunk_start in range(0, cand_indices.size, PSF_EVAL_CHUNK):
                chunk_cands = cand_indices[chunk_start : chunk_start + PSF_EVAL_CHUNK]
                eval_keys: list[tuple[int, float, float]] = []
                eval_key_to_idx: dict[tuple[int, float, float], int] = {}
                eval_ra: list[float] = []
                eval_dec: list[float] = []
                eval_x: list[float] = []
                eval_y: list[float] = []
                eval_locals: list[galsim.LocalWCS] = []
                eval_bad_wcs: set[int] = set()
                arm_obj_eval: dict[tuple[int, str], int] = {}

                for obj_idx in chunk_cands:
                    for name in arm_names:
                        cols = arm_cols[name]
                        if cols["flux"][obj_idx] <= 0.0:
                            continue
                        xi = float(arm_xy[name][0][obj_idx])
                        yi = float(arm_xy[name][1][obj_idx])
                        if not (
                            np.isfinite(xi)
                            and np.isfinite(yi)
                            and (1.0 - margin < xi < nx + margin)
                            and (1.0 - margin < yi < ny + margin)
                        ):
                            continue
                        pos_key = (int(obj_idx), round(xi, 7), round(yi, 7))
                        eidx = eval_key_to_idx.get(pos_key)
                        if eidx is None:
                            eidx = len(eval_keys)
                            eval_key_to_idx[pos_key] = eidx
                            eval_keys.append(pos_key)
                            eval_ra.append(float(cols["ra"][obj_idx]))
                            eval_dec.append(float(cols["dec"][obj_idx]))
                            eval_x.append(xi)
                            eval_y.append(yi)
                            try:
                                lw = gwcs.local(galsim.PositionD(xi, yi))
                                min_scale = float(lw.minLinearScale())
                                if not np.isfinite(min_scale) or min_scale <= 0.0:
                                    raise ValueError("degenerate local WCS")
                                eval_locals.append(lw)
                            except Exception:
                                eval_bad_wcs.add(eidx)
                                eval_locals.append(galsim.PixelScale(float(row["pixel_scale"])))
                        arm_obj_eval[(int(obj_idx), name)] = eidx

                valid_eval_indices = [i for i in range(len(eval_keys)) if i not in eval_bad_wcs]
                psf_stamp_by_eval: dict[int, np.ndarray] = {}
                psf_obj_by_eval: dict[int, galsim.GSObject] = {}
                if valid_eval_indices:
                    if const_psfex_pix is not None:
                        draw_method = "no_pixel"
                    elif is_psfex:
                        v_x = np.array([eval_x[i] for i in valid_eval_indices], dtype=np.float64)
                        v_y = np.array([eval_y[i] for i in valid_eval_indices], dtype=np.float64)
                        stamps = psf_field.eval_at_pixels(v_x, v_y, exp_id=exp_id, ccd_id=ccd_id)
                        for eidx, st in zip(valid_eval_indices, stamps):
                            psf_stamp_by_eval[eidx] = st
                        draw_method = "no_pixel"
                    else:
                        v_ra = np.array([eval_ra[i] for i in valid_eval_indices], dtype=np.float64)
                        v_dec = np.array([eval_dec[i] for i in valid_eval_indices], dtype=np.float64)
                        v_x = np.array([eval_x[i] for i in valid_eval_indices], dtype=np.float64)
                        v_y = np.array([eval_y[i] for i in valid_eval_indices], dtype=np.float64)
                        v_lw = [eval_locals[i] for i in valid_eval_indices]
                        psfs, draw_method = _evaluate_ccd_psfs(
                            psf_field, exp_id, ccd_id, band, v_ra, v_dec, v_x, v_y, v_lw, gs_params
                        )
                        for eidx, psf_obj in zip(valid_eval_indices, psfs):
                            psf_obj_by_eval[eidx] = psf_obj

                def _get_psf_obj(eidx: int, obj_psf_cache: dict[int, galsim.GSObject]) -> galsim.GSObject:
                    cached = obj_psf_cache.get(eidx)
                    if cached is not None:
                        return cached
                    if const_psfex_pix is not None:
                        obj = eval_locals[eidx].toWorld(const_psfex_pix)
                    elif is_psfex:
                        pix_obj = galsim.InterpolatedImage(
                            galsim.Image(np.ascontiguousarray(psf_stamp_by_eval[eidx], dtype=np.float64), scale=1.0),
                            normalization="flux",
                            x_interpolant=psfex_interp,
                            gsparams=gs_params,
                        )
                        obj = eval_locals[eidx].toWorld(pix_obj)
                    else:
                        obj = psf_obj_by_eval[eidx]
                    obj_psf_cache[eidx] = obj
                    return obj

                for obj_idx in chunk_cands:
                    oi = int(obj_idx)
                    active_arms = [name for name in arm_names if (oi, name) in arm_obj_eval]
                    if not active_arms:
                        continue

                    ok_arms: list[str] = []
                    for name in active_arms:
                        eidx = arm_obj_eval[(oi, name)]
                        if eidx in eval_bad_wcs:
                            arm_flags[name][oi] |= np.uint32(InjectionFlag.WCS_FOLD_ERROR)
                        else:
                            ok_arms.append(name)
                    if not ok_arms:
                        continue

                    obj_psf_cache: dict[int, galsim.GSObject] = {}
                    ref_arm = ok_arms[0]
                    rc = arm_cols[ref_arm]
                    ref_eidx = arm_obj_eval[(oi, ref_arm)]
                    ref_lw = eval_locals[ref_eidx]
                    ref_psf = _get_psf_obj(ref_eidx, obj_psf_cache)
                    ref_flux_adu = float(rc["flux"][oi]) * flux_scale

                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", galsim.GalSimFFTSizeWarning)
                            base_prof = _build_base_profile(
                                object_type=int(rc["object_type"][oi]),
                                morph_type=int(rc["morph_type"][oi]),
                                flux_adu=ref_flux_adu,
                                hlr=float(rc["hlr"][oi]),
                                sersic_n=float(rc["sersic_n"][oi]),
                                bulge_frac=float(rc["bulge_frac"][oi]),
                                bulge_hlr=float(rc["bulge_hlr"][oi]),
                                e1_int=float(rc["e1_int"][oi]),
                                e2_int=float(rc["e2_int"][oi]),
                                spin2=rc["spin2"],
                                ellipticity_type=rc["ellipticity_type"],
                                gsparams=gs_params,
                                trunc_hlr=trunc_hlr,
                                flux_untruncated=flux_untruncated,
                            )
                            unsheared_conv = galsim.Convolve([base_prof, ref_psf], gsparams=gs_params)
                            stamp_n = min(
                                max(int(unsheared_conv.getGoodImageSize(ref_lw.minLinearScale())), 16),
                                int(stamp_max),
                            )
                    except _FFT_SIZE_EXCEPTIONS:
                        for name in ok_arms:
                            arm_flags[name][oi] |= np.uint32(InjectionFlag.FFT_SIZE_ERROR)
                        continue
                    except galsim.GalSimError:
                        for name in ok_arms:
                            arm_flags[name][oi] |= np.uint32(InjectionFlag.RENDER_ERROR)
                        continue

                    groups: dict[tuple[Any, ...], list[str]] = {}
                    for name in ok_arms:
                        c = arm_cols[name]
                        eidx = arm_obj_eval[(oi, name)]
                        is_star = int(c["object_type"][oi]) == int(ObjectType.STAR)
                        sig = (
                            eidx,
                            float(c["flux"][oi]),
                            0.0 if is_star else float(c["gamma1"][oi]),
                            0.0 if is_star else float(c["gamma2"][oi]),
                            0.0 if is_star else float(c["kappa"][oi]),
                        )
                        groups.setdefault(sig, []).append(name)

                    for sig, group_arms in groups.items():
                        dedup_total_requests += len(group_arms)
                        dedup_unique_renders += 1
                        eidx, flux_nmgy, g1, g2, kappa = sig
                        rep_arm = group_arms[0]
                        c = arm_cols[rep_arm]
                        lw = eval_locals[eidx]
                        psf_here = _get_psf_obj(eidx, obj_psf_cache)
                        pos = galsim.PositionD(eval_x[eidx], eval_y[eidx])
                        flux_adu = flux_nmgy * flux_scale

                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("error", galsim.GalSimFFTSizeWarning)
                                if flux_adu == ref_flux_adu:
                                    prof = base_prof
                                else:
                                    prof = base_prof.withFlux(flux_adu)
                                lensed = _apply_lensing(
                                    prof,
                                    object_type=int(c["object_type"][oi]),
                                    morph_type=int(c["morph_type"][oi]),
                                    gamma1=g1,
                                    gamma2=g2,
                                    kappa=kappa,
                                    spin2=c["spin2"],
                                    apply_lensing_mu=apply_lensing_mu,
                                )
                                conv = (
                                    unsheared_conv
                                    if (
                                        eidx == ref_eidx
                                        and flux_adu == ref_flux_adu
                                        and g1 == 0.0
                                        and g2 == 0.0
                                        and kappa == 0.0
                                    )
                                    else galsim.Convolve([lensed, psf_here], gsparams=gs_params)
                                )
                                stamp_im = conv.drawImage(
                                    nx=stamp_n,
                                    ny=stamp_n,
                                    wcs=lw,
                                    center=pos,
                                    method=draw_method,
                                    dtype=np.float64,
                                )
                        except _FFT_SIZE_EXCEPTIONS:
                            for name in group_arms:
                                arm_flags[name][oi] |= np.uint32(InjectionFlag.FFT_SIZE_ERROR)
                            continue
                        except galsim.GalSimError:
                            for name in group_arms:
                                arm_flags[name][oi] |= np.uint32(InjectionFlag.RENDER_ERROR)
                            continue

                        overlap = stamp_im.bounds & img_bounds
                        if not overlap.isDefined():
                            continue

                        pixels = (slice(overlap.ymin - 1, overlap.ymax), slice(overlap.xmin - 1, overlap.xmax))
                        deposit(group_arms, oi, pixels, stamp_im[overlap].array, eval_x[eidx], eval_y[eidx])

        # Finalize each arm's CCD planes in strict noise order.
        var_0 = float(max(noise_var * blank_var_ratio, 0.0))
        apply_noise = (
            (bg_mode is BackgroundMode.REAL)
            if add_noise is None and bg_mode is BackgroundMode.REAL
            else (var_0 > 0.0 if add_noise is None else bool(add_noise))
        )

        for arm_idx, name in enumerate(arm_names):
            syn = syn_bufs[name]
            imask = inj_masks[name]
            if edge_buf_px > 0 and tile_header_str is None:
                # Single-CCD edge buffer mask when no tile header is present.
                eb = min(edge_buf_px, nx // 2, ny // 2)
                if eb > 0:
                    imask[:eb, :] |= np.uint8(InjectionMask.EDGE_BUFFER)
                    imask[-eb:, :] |= np.uint8(InjectionMask.EDGE_BUFFER)
                    imask[:, :eb] |= np.uint8(InjectionMask.EDGE_BUFFER)
                    imask[:, -eb:] |= np.uint8(InjectionMask.EDGE_BUFFER)

            if bg_mode is BackgroundMode.REAL:
                if n_rendered[name] == 0:
                    # Bit-identical reproduction of the real exposure (Rung 2 Gate 1 & dark mode).
                    sci_out = real_sci.copy()
                    wht_out = wht_orig.copy()
                    var_out = np.where(wht_orig > 0, var_0, np.inf).astype(np.float32)
                    n_sat_px = 0
                else:
                    if nc_mode is NoiseCancellation.COMMON:
                        rng_shot = np.random.default_rng([shot_seed, exp_id, ccd_id])
                    else:
                        rng_shot = np.random.default_rng(
                            [shot_seed, exp_id, ccd_id, _stable_arm_salt(name), arm_idx + 1]
                        )
                    lam = np.maximum(syn, 0.0) * gain_map
                    shot_delta = (
                        _draw_poisson_residual(lam, rng_shot) / gain_map
                        if (apply_noise and include_shot_noise)
                        else 0.0
                    )
                    syn_noisy = syn + shot_delta
                    # Strict order: add real CCD science image LAST.
                    total = real_sci.astype(np.float64) + syn_noisy

                    touched = syn != 0.0
                    do_sat = clip_saturation and np.isfinite(sat_adu)
                    newly_sat = touched & (total >= sat_adu) if do_sat else np.zeros((ny, nx), dtype=bool)
                    sci_out = np.where(
                        touched,
                        np.minimum(total, sat_adu) if do_sat else total,
                        real_sci.astype(np.float64),
                    ).astype(np.float32)

                    delta_var = (
                        np.maximum(syn, 0.0) / gain_map
                        if (update_variance_plane and include_shot_noise)
                        else np.zeros((ny, nx), dtype=np.float64)
                    )
                    var_total = var_0 + delta_var
                    var_out = np.where((wht_orig > 0) & (~newly_sat), var_total, np.inf).astype(np.float32)
                    if update_variance_plane:
                        denom = np.where(var_total > 0.0, var_total, 1.0)
                        w_scale = np.where(var_0 > 0.0, var_0 / denom, 1.0)
                        wht_out = np.where(
                            (wht_orig > 0) & (~newly_sat),
                            wht_orig.astype(np.float64) * w_scale,
                            0.0,
                        ).astype(np.float32)
                    else:
                        wht_out = np.where(
                            (wht_orig > 0) & (~newly_sat),
                            wht_orig.astype(np.float64),
                            0.0,
                        ).astype(np.float32)

                    n_sat_px = int(np.count_nonzero(newly_sat))
                    if n_sat_px > 0:
                        imask[newly_sat] |= np.uint8(InjectionMask.SATURATED)
                        for oi, pixels in rendered_pixels[name]:
                            if np.any(newly_sat[pixels]):
                                arm_flags[name][oi] |= np.uint32(InjectionFlag.SATURATED)
            else:
                # Synthetic background mode.
                if apply_noise:
                    if nc_mode in (NoiseCancellation.COMMON, NoiseCancellation.INVERT):
                        rng_shot = np.random.default_rng([shot_seed, exp_id, ccd_id])
                        rng_bg = np.random.default_rng([bg_seed, exp_id, ccd_id])
                    else:
                        salt = _stable_arm_salt(name)
                        rng_shot = np.random.default_rng([shot_seed, exp_id, ccd_id, salt, arm_idx + 1])
                        rng_bg = np.random.default_rng([bg_seed, exp_id, ccd_id, salt, arm_idx + 1])
                    sign = -1.0 if nc_mode is NoiseCancellation.INVERT else 1.0
                    if include_shot_noise:
                        lam = np.maximum(syn, 0.0) * gain_map
                        shot_delta = sign * (_draw_poisson_residual(lam, rng_shot) / gain_map)
                    else:
                        shot_delta = 0.0
                    sky_noise = (
                        sign * rng_bg.normal(0.0, np.sqrt(var_0), size=(ny, nx))
                        if var_0 > 0.0
                        else 0.0
                    )
                    total = syn + shot_delta + sky_noise
                else:
                    total = syn

                do_sat = clip_saturation and np.isfinite(sat_adu)
                newly_sat = (total >= sat_adu) if do_sat else np.zeros((ny, nx), dtype=bool)
                sci_out = (np.minimum(total, sat_adu) if do_sat else total).astype(np.float32)
                delta_var = (
                    (np.maximum(syn, 0.0) / gain_map)
                    if (apply_noise and include_shot_noise and update_variance_plane)
                    else np.zeros((ny, nx), dtype=np.float64)
                )
                var_total = var_0 + delta_var
                good_px = (wht_orig > 0) & (~newly_sat)
                var_out = np.where(good_px, var_total, np.inf).astype(np.float32)
                if has_real_wht:
                    if update_variance_plane:
                        denom = np.where(var_total > 0.0, var_total, 1.0)
                        w_scale = np.where(var_0 > 0.0, var_0 / denom, 1.0)
                        wht_out = np.where(good_px, wht_orig.astype(np.float64) * w_scale, 0.0).astype(
                            np.float32
                        )
                    else:
                        wht_out = np.where(good_px, wht_orig.astype(np.float64), 0.0).astype(
                            np.float32
                        )
                else:
                    wht_out = np.where(
                        good_px,
                        1.0 / np.maximum(var_total, 1e-30) if var_0 > 0.0 else 1.0,
                        0.0,
                    ).astype(np.float32)

                n_sat_px = int(np.count_nonzero(newly_sat))
                if n_sat_px > 0:
                    imask[newly_sat] |= np.uint8(InjectionMask.SATURATED)
                    for oi, pixels in rendered_pixels[name]:
                        if np.any(newly_sat[pixels]):
                            arm_flags[name][oi] |= np.uint32(InjectionFlag.SATURATED)

            arm_exposures[name][(exp_id, ccd_id, band)] = InjectedExposure(
                exp_id=exp_id,
                ccd_id=ccd_id,
                band=band,
                science=sci_out,
                weight=wht_out,
                variance=var_out,
                injection_mask=imask,
                header=hdr_str,
                flag=flg_orig.copy() if flg_orig is not None else None,
                n_rendered=n_rendered[name],
                n_saturated_pixels=n_sat_px,
            )

    # Finalize per-object OUT_OF_BOUNDS flags and build ImageSet per arm.
    results: dict[str, ImageSet] = {}
    fatal_mask = np.uint32(
        InjectionFlag.FFT_SIZE_ERROR
        | InjectionFlag.WCS_FOLD_ERROR
        | InjectionFlag.RENDER_ERROR
        | InjectionFlag.ZERO_FLUX
    )
    for name in arm_names:
        hits = arm_hits[name]
        flags = arm_flags[name]
        missed = (hits == 0) & ((flags & fatal_mask) == 0)
        flags[missed] |= np.uint32(InjectionFlag.OUT_OF_BOUNDS)
        injected = hits > 0

        stats = _injection_stats(flags, injected, arm_exposures[name], dedup_total_requests, dedup_unique_renders)
        results[name] = ImageSet(
            exposures=arm_exposures[name],
            object_ids=ref_ids.copy(),
            injected=injected,
            injection_flags=flags,
            n_exposures_hit=hits,
            noise_metadata=noise_meta,
            seed_manifest=dict(seed_manifest),
            dark=bool(dark),
            arm_name=name,
            stats=stats,
        )
    return results


def _injection_stats(
    flags: np.ndarray, injected: np.ndarray, exposures: Mapping[Any, InjectedExposure], requests: int, renders: int
) -> dict[str, int]:
    def flagged(bit: InjectionFlag) -> int:
        return int(np.count_nonzero(flags & np.uint32(bit)))

    return {
        "n_total": len(flags),
        "n_injected": int(np.count_nonzero(injected)),
        "n_zero_flux": flagged(InjectionFlag.ZERO_FLUX),
        "n_out_of_bounds": flagged(InjectionFlag.OUT_OF_BOUNDS),
        "n_fft_size_error": flagged(InjectionFlag.FFT_SIZE_ERROR),
        "n_wcs_fold_error": flagged(InjectionFlag.WCS_FOLD_ERROR),
        "n_render_error": flagged(InjectionFlag.RENDER_ERROR),
        "n_saturated_objects": flagged(InjectionFlag.SATURATED),
        "n_masked_objects": flagged(InjectionFlag.MASKED),
        "n_edge_buffer": flagged(InjectionFlag.EDGE_BUFFER),
        "n_ccds": len(exposures),
        "n_saturated_pixels": int(sum(e.n_saturated_pixels for e in exposures.values())),
        "dedup_total_requests": int(requests),
        "dedup_unique_renders": int(renders),
    }


def _merge_ccds(parts: list[ImageSet]) -> ImageSet:
    """One `ImageSet` from the sets of single CCDs drawn from the same truth."""
    exposures = {key: exp for part in parts for key, exp in part.exposures.items()}
    all_flags = np.stack([part.injection_flags for part in parts])
    # An object is out of bounds when no CCD holds it; every other flag stands if any CCD raised it.
    outside = np.uint32(InjectionFlag.OUT_OF_BOUNDS)
    hits = np.sum([part.n_exposures_hit for part in parts], axis=0, dtype=np.int32)
    flags = np.bitwise_or.reduce(all_flags & ~outside) | (np.bitwise_and.reduce(all_flags) & outside)
    dedup = (sum(part.stats[k] for part in parts) for k in ("dedup_total_requests", "dedup_unique_renders"))
    return dataclasses.replace(
        parts[0],
        exposures=exposures,
        injected=hits > 0,
        injection_flags=flags,
        n_exposures_hit=hits,
        stats=_injection_stats(flags, hits > 0, exposures, *dedup),
    )


def inject(
    truth: TruthCatalog,
    cond: SurveyConditions,
    *,
    bg: str | BackgroundMode = BackgroundMode.REAL,
    noise_cancellation: str | NoiseCancellation = NoiseCancellation.COMMON,
    dark: bool = False,
    band: str | None = None,
    stamp_max: int = DEFAULT_STAMP_MAX,
    gsparams: galsim.GSParams | None = None,
    trunc_hlr: float | None = None,
    flux_untruncated: bool = False,
    add_noise: bool | None = None,
    background_images: Mapping[tuple[int, int], Any] | None = None,
    use_real_masks: bool = False,
    include_shot_noise: bool = True,
    update_variance_plane: bool = False,
    clip_saturation: bool = True,
    apply_lensing_mu: bool = True,
    arm_name: str = "default",
    nproc: int = 1,
    renderer: str | Renderer = Renderer.GALSIM,
) -> ImageSet:
    """Inject one `TruthCatalog` into single exposures; see `inject_arms`.

    `nproc` processes draw one CCD each. Noise is seeded per CCD, so the pixels do not depend on it.
    """
    draw = functools.partial(
        inject_arms,
        {arm_name: truth},
        bg=bg,
        noise_cancellation=noise_cancellation,
        dark=dark,
        band=band,
        stamp_max=stamp_max,
        gsparams=gsparams,
        trunc_hlr=trunc_hlr,
        flux_untruncated=flux_untruncated,
        add_noise=add_noise,
        background_images=background_images,
        use_real_masks=use_real_masks,
        include_shot_noise=include_shot_noise,
        update_variance_plane=update_variance_plane,
        clip_saturation=clip_saturation,
        apply_lensing_mu=apply_lensing_mu,
        renderer=renderer,
    )
    if nproc == 1:
        return draw(cond)[arm_name]
    exps = cond.exposures
    ccds = [
        dataclasses.replace(cond, exposures=ExposureTable(exps.table.slice(i, 1), exps.metadata)) for i in range(len(exps))
    ]
    pin = None
    if Renderer(renderer) is Renderer.BATCHED:
        from narcissus.images.chip import pin_worker as pin
    with ProcessPoolExecutor(nproc, mp_context=multiprocessing.get_context("spawn"), initializer=pin) as pool:
        return _merge_ccds([arms[arm_name] for arms in pool.map(draw, ccds)])
