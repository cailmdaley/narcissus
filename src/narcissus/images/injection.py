"""Source injection into real or synthetic single-exposure CCDs.

Implements the `images.inject` stage of `narcissus` (`architecture.md` §1, §4, §5.4, §6):
- Single-exposure injection only (no coadd-level injection).
- Strict noise ordering for `bg="real"`: render onto zero buffer, add Poisson shot noise
  at the chip's gain with exposure+CCD CRN seeds, add real CCD science image last,
  update variance/weight planes, and clip saturation on injected pixels.

A `Renderer` draws the light; what follows is the same for both. ``"galsim"`` draws one object at a time
with C++ GalSim, for any profile and any PSF. ``"batched"`` draws point sources and untruncated Sérsic
galaxies with PSFEx models through `images.chip`, about 100 times faster. With GalSim:
- `GSParams(folding_threshold=1e-4, maximum_fft_size=32768)`, PSF stamps interpolated with their field's own
  kernel (`Lanczos(3)` for PSFEx models), `method="no_pixel"` when `psf.includes_pixel`, and explicit stamp
  bounds with a sub-pixel offset.
- One stamp size per object, from the unsheared galaxy, in all paired arms (`noshear`/`1p`/`1m`/`mag_p`), and
  zero silent skips (`InjectionFlag` bitmask).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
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
    """How the noise of one `images.inject_arms` call relates to that of others with the same exposures.

    `COMMON` gives every arm the same noise, `INVERT` gives every arm the negative of it, and `NONE` seeds
    each arm by its name. The noise of an arm never depends on the arms beside it, so noise cancels in the mean
    of a `COMMON` call and an `INVERT` call, not between two arms of one `INVERT` call.
    """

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
from narcissus.survey.surveys.stars import gaia_r_mag
from narcissus.survey.surveys.unions_conditions import (
    PsfExField,
    trim_megacam_array,
)

DEFAULT_FOLDING_THRESHOLD = 1e-4
DEFAULT_MAX_FFT_SIZE = 32768
DEFAULT_STAMP_MAX = 256
PSF_EVAL_CHUNK = 256
BRIGHT_STAR_MAG_CUT = 17.5
BRIGHT_MARGIN = 3000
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


def _to_galsim_shear(
    e1: float,
    e2: float,
    spin2: Spin2Convention | str,
    ellipticity_type: EllipticityType,
) -> galsim.Shear:
    conv = Spin2Convention.parse(spin2)
    s1 = float(e1)
    s2 = float(e2) if conv is Spin2Convention.IAU else -float(e2)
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
    spin2: Spin2Convention | str,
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
    spin2: Spin2Convention | str,
    apply_lensing_mu: bool = True,
) -> galsim.GSObject:
    """Apply cosmic reduced shear and optional magnification to extragalactic profiles."""
    if object_type == int(ObjectType.STAR):
        return gal
    conv = Spin2Convention.parse(spin2)
    g1_gs = float(gamma1)
    g2_gs = float(gamma2) if conv is Spin2Convention.IAU else -float(gamma2)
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


def _ccd_psfs(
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
) -> Iterator[tuple[galsim.GSObject, str]]:
    """Yield each object's sky-frame PSF and GalSim draw method, one at a time: a PSF caches its transform."""
    if hasattr(psf_field, "eval_at_pixels"):
        interp = _make_galsim_interpolant(psf_field.interpolant)
        for k in range(0, len(locals_), PSF_EVAL_CHUNK):
            sl = slice(k, k + PSF_EVAL_CHUNK)
            stamps = psf_field.eval_at_pixels(x_1based[sl], y_1based[sl], exp_id=exp_id, ccd_id=ccd_id)
            for st, lw in zip(stamps, locals_[sl]):
                pix_obj = galsim.InterpolatedImage(
                    galsim.Image(np.ascontiguousarray(st, dtype=np.float64), scale=1.0),
                    normalization="flux",
                    x_interpolant=interp,
                    gsparams=gsparams,
                )
                yield lw.toWorld(pix_obj), "no_pixel"
        return
    for r, d, lw in zip(ra, dec, locals_):
        val = psf_field.eval(float(r), float(d), exp_id=exp_id, ccd_id=ccd_id, band=band, render_mode=RenderMode.POSITION)
        yield _psf_to_gsobject(val, lw, pixel_frame=False, gsparams=gsparams)


def _bright_star_wing_halo(
    exp_id: int,
    basis_smooth: np.ndarray,
    bright_stars: Mapping[str, Any] | bool,
    seed: int,
) -> tuple[float, float]:
    """Per-exposure ``(wing, halo)`` for `bright_stars.add_stars`, from metadata or drawn from `HALOS`."""
    from narcissus.images.bright_stars import HALOS, wing_of

    if isinstance(bright_stars, Mapping) and "exposure" in bright_stars and "light" in bright_stars:
        exps = [str(e) for e in bright_stars["exposure"]]
        if str(exp_id) in exps:
            w, h = bright_stars["light"][exps.index(str(exp_id))]
            return float(w), float(h)
    img = basis_smooth[0]
    side = img.shape[-1]
    if side >= 63:
        c = side // 2
        yy, xx = np.mgrid[:side, :side] - c
        ring = np.abs(np.hypot(xx, yy) - 30.0) < 1.0
        psf_light = float(img[ring].mean() / max(float(img.sum()), 1e-30) * 1e8)
    else:
        psf_light = 150.0
    halo = float(np.random.default_rng([seed, exp_id, 3]).choice(HALOS))
    return wing_of(psf_light, halo), halo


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
    bright_stars: Mapping[str, Any] | bool = False,
) -> dict[str, ImageSet]:
    """Inject one or more paired `TruthCatalog` arms into single exposures.

    All arms must share the same `object_id` ordering (e.g. `noshear`, `1p`, `1m`, `mag_p`).
    An object keeps one stamp size in all of them, set by its unsheared profile in the first.

    ``renderer="batched"`` needs a `PsfExField`, and draws only point sources and Sérsic galaxies without
    truncation. It has its own stamp sizes: it ignores ``gsparams``, and
    ``stamp_max`` only sets how far off the chip an object may lie.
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
    elif bright_stars:
        raise ValueError("bright_stars requires renderer='batched' (with a PsfExField).")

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
            ra_near = (ra_arr - ra_min + pad_ra) % 360.0 <= (ra_max - ra_min) % 360.0 + 2 * pad_ra  # also across RA = 0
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
            arm_xy[name] = (x, y)

        syn_bufs = {name: np.zeros((ny, nx), dtype=np.float64) for name in arm_names}
        inj_masks = {name: np.zeros((ny, nx), dtype=np.uint8) for name in arm_names}
        n_rendered = {name: 0 for name in arm_names}
        rendered_pixels: dict[str, list[tuple[int, tuple[slice, slice]]]] = {name: [] for name in arm_names}

        def deposit(name: str, oi: int, pixels: tuple[slice, slice], light: np.ndarray) -> None:
            """Add one object's light to an arm's buffer and record where it fell."""
            peak = float(np.max(light))
            inj_pix = light > (1e-5 * peak) if peak > 0.0 else np.zeros(light.shape, dtype=bool)
            core_pix = light >= (0.05 * peak) if peak > 0.0 else np.zeros(light.shape, dtype=bool)

            syn_bufs[name][pixels] += light
            inj_masks[name][pixels][inj_pix] |= np.uint8(InjectionMask.INJECTED)
            inj_masks[name][pixels][core_pix] |= np.uint8(InjectionMask.INJECTED_CORE)
            arm_hits[name][oi] += 1
            n_rendered[name] += 1
            rendered_pixels[name].append((oi, pixels))
            ix, iy = (int(round(float(v[oi]))) - 1 for v in arm_xy[name])
            if 0 <= ix < nx and 0 <= iy < ny and (wht_orig[iy, ix] <= 0 or (flg_orig is not None and flg_orig[iy, ix] != 0)):
                arm_flags[name][oi] |= np.uint32(InjectionFlag.MASKED)

        # Objects to draw in each arm.
        drawn = {}
        for name in arm_names:
            x, y = arm_xy[name]
            inside = (x > 1.0 - margin) & (x < nx + margin) & (y > 1.0 - margin) & (y < ny + margin)
            drawn[name] = np.flatnonzero(inside & (arm_cols[name]["flux"] > 0.0) & (not dark))

        has_bright = bool(bright_stars) and (not dark)
        if renderer is Renderer.BATCHED and (any(len(i) for i in drawn.values()) or has_bright):
            from narcissus.images.bright_stars import JOIN, add_stars
            from narcissus.images.chip import ChipDrawer, stamp_index
            from narcissus.images.psf.wings import smooth_wings

            model = psf_field.get_model(exp_id, ccd_id)
            if psf_field.vary:
                if np.isclose(model.psf_samp, 1.0):
                    basis = model.basis
                else:
                    from shapepipe.modules.psfex_interp_package.psfex_interp import native_psf_stamps

                    basis = native_psf_stamps(model.basis, model.psf_samp)
            else:
                basis = psf_field.center_stamp(exp_id, ccd_id)[None]
            if has_bright:
                basis = smooth_wings(basis)
            drawer = ChipDrawer(hdr, basis, model.frame)
            first = arm_cols[arm_names[0]]  # its flux and size fix the stamp in every arm
            with np.errstate(divide="ignore"):
                first_mag = NANOMAGGY_ZP - 2.5 * np.log10(first["flux"])
                size = stamp_index(first_mag, first["hlr"])

            if has_bright:
                wing, halo = _bright_star_wing_halo(exp_id, basis, bright_stars, shot_seed)
                center = wcs.all_world2pix([[float(hdr["CRVAL1"]), float(hdr["CRVAL2"])]], 1)[0]
                if isinstance(bright_stars, Mapping):
                    bra = np.asarray(bright_stars["ra"] if "ra" in bright_stars else bright_stars["star_ra"], dtype=np.float64)
                    bdec = np.asarray(bright_stars["dec"] if "dec" in bright_stars else bright_stars["star_dec"], dtype=np.float64)
                    if "star_r" in bright_stars:
                        bmag = np.asarray(bright_stars["star_r"], dtype=np.float64)
                    else:  # a Gaia table
                        bmag = gaia_r_mag(bright_stars["phot_g_mean_mag"], bright_stars["bp_rp"])
                    b_near_sky = (bra - ra_min + pad_ra) % 360.0 <= (ra_max - ra_min) % 360.0 + 2 * pad_ra  # also across RA = 0
                    b_near_sky &= (bdec >= dec_min - pad_dec) & (bdec <= dec_max + pad_dec) & np.isfinite(bmag)
                    if np.any(b_near_sky):
                        bx, by = wcs.all_world2pix(bra[b_near_sky], bdec[b_near_sky], 1)
                        in_b = (bx > -BRIGHT_MARGIN) & (bx < nx + BRIGHT_MARGIN) & (by > -BRIGHT_MARGIN) & (by < ny + BRIGHT_MARGIN)
                        if np.any(in_b):
                            bflux = 10.0 ** (-0.4 * (bmag[b_near_sky][in_b] - zp))
                            bright_plane = np.zeros((ny, nx), dtype=np.float64)
                            add_stars(bright_plane, drawer, bx[in_b], by[in_b], bflux, wing, halo, (float(center[0]), float(center[1])))
                            for name in arm_names:
                                syn_bufs[name] += bright_plane

            for name in arm_names:
                x, y = arm_xy[name]
                c = _batched_columns(arm_cols[name], flux_scale, apply_lensing_mu)
                stars, galaxies = (drawn[name][c["point"][drawn[name]] == point] for point in (True, False))
                if bright_stars is True and not dark:
                    with np.errstate(divide="ignore"):
                        star_mags = NANOMAGGY_ZP - 2.5 * np.log10(arm_cols[name]["flux"])
                    is_bright_truth = (
                        c["point"]
                        & (arm_cols[name]["flux"] > 0.0)
                        & (star_mags < BRIGHT_STAR_MAG_CUT)
                        & (x > -BRIGHT_MARGIN)
                        & (x < nx + BRIGHT_MARGIN)
                        & (y > -BRIGHT_MARGIN)
                        & (y < ny + BRIGHT_MARGIN)
                    )
                    for oi in np.flatnonzero(is_bright_truth):
                        light = np.zeros((ny, nx))
                        add_stars(light, drawer, x[[oi]], y[[oi]], c["flux"][[oi]], wing, halo, (float(center[0]), float(center[1])))
                        ix, iy = int(round(x[oi])) - 1, int(round(y[oi])) - 1
                        reach = int(JOIN[1])  # the PSF's part of the star; its wide light goes beyond
                        core = (slice(max(iy - reach, 0), max(iy + reach + 1, 0)), slice(max(ix - reach, 0), max(ix + reach + 1, 0)))
                        if light[core].size:
                            deposit(name, int(oi), core, light[core])
                            light[core] = 0.0
                        syn_bufs[name] += light
                    stars = stars[star_mags[stars] >= BRIGHT_STAR_MAG_CUT]
                for i, stamp, sersic in (
                    (stars, np.zeros(len(stars), int), None),
                    (galaxies, size[galaxies], tuple(c[k][galaxies] for k in ("hlr", "n", "g1", "g2"))),
                ):
                    for k, pixels, light in drawer.stamps(x[i], y[i], c["flux"][i], stamp, sersic):
                        deposit(name, int(i[k]), pixels, light)
        elif renderer is Renderer.GALSIM:
            stamp_sizes: dict[int, int] = {}  # from the unsheared galaxy of the first arm that draws it
            for name in arm_names:
                c = arm_cols[name]
                x, y = arm_xy[name]
                locals_ = [gwcs.local(galsim.PositionD(x[oi], y[oi])) for oi in drawn[name]]
                psfs = _ccd_psfs(psf_field, exp_id, ccd_id, band, c["ra"][drawn[name]], c["dec"][drawn[name]],
                                 x[drawn[name]], y[drawn[name]], locals_, gs_params)
                for oi, lw, (psf, draw_method) in zip(drawn[name].tolist(), locals_, psfs):
                    kind = dict(object_type=int(c["object_type"][oi]), morph_type=int(c["morph_type"][oi]), spin2=c["spin2"])
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", galsim.GalSimFFTSizeWarning)
                            prof = _build_base_profile(
                                **kind,
                                flux_adu=float(c["flux"][oi]) * flux_scale,
                                **{k: float(c[k][oi]) for k in ("hlr", "sersic_n", "bulge_frac", "bulge_hlr", "e1_int", "e2_int")},
                                ellipticity_type=c["ellipticity_type"],
                                gsparams=gs_params,
                                trunc_hlr=trunc_hlr,
                                flux_untruncated=flux_untruncated,
                            )
                            if oi not in stamp_sizes:
                                good = galsim.Convolve([prof, psf], gsparams=gs_params).getGoodImageSize(lw.minLinearScale())
                                stamp_sizes[oi] = min(max(int(good), 16), int(stamp_max))
                            lensed = _apply_lensing(
                                prof, **kind, **{k: float(c[k][oi]) for k in ("gamma1", "gamma2", "kappa")}, apply_lensing_mu=apply_lensing_mu,
                            )
                            # A point source is its PSF. A convolution would cut the light beyond the PSF's maxk.
                            point = isinstance(lensed, galsim.DeltaFunction)
                            seen = psf * lensed.flux if point else galsim.Convolve([lensed, psf], gsparams=gs_params)
                            stamp_im = seen.drawImage(
                                nx=stamp_sizes[oi], ny=stamp_sizes[oi], wcs=lw, center=galsim.PositionD(x[oi], y[oi]),
                                method=draw_method, dtype=np.float64,
                            )
                    except _FFT_SIZE_EXCEPTIONS:
                        arm_flags[name][oi] |= np.uint32(InjectionFlag.FFT_SIZE_ERROR)
                        continue
                    except galsim.GalSimError:
                        arm_flags[name][oi] |= np.uint32(InjectionFlag.RENDER_ERROR)
                        continue
                    overlap = stamp_im.bounds & galsim.BoundsI(1, nx, 1, ny)
                    if overlap.isDefined():
                        pixels = (slice(overlap.ymin - 1, overlap.ymax), slice(overlap.xmin - 1, overlap.xmax))
                        deposit(name, oi, pixels, stamp_im[overlap].array)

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
                if n_rendered[name] == 0 and not np.any(syn):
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
                    lam = np.maximum(syn, 0.0) * gain
                    shot_delta = (
                        _draw_poisson_residual(lam, rng_shot) / gain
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
                        np.maximum(syn, 0.0) / gain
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
                if has_bright:
                    from narcissus.images.bright_stars import bleed
                    from narcissus.images.delivered import sky_level

                    sky = sky_level(np.sqrt(var_0), gain) if var_0 > 0.0 else 0.0
                    syn = bleed(syn + sky) - sky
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
                        lam = np.maximum(syn, 0.0) * gain
                        shot_delta = sign * (_draw_poisson_residual(lam, rng_shot) / gain)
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
                    (np.maximum(syn, 0.0) / gain)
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

        stats = _injection_stats(flags, injected, arm_exposures[name])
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
    flags: np.ndarray, injected: np.ndarray, exposures: Mapping[Any, InjectedExposure]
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
    }


def _merge_ccds(parts: list[ImageSet]) -> ImageSet:
    """One `ImageSet` from the sets of single CCDs drawn from the same truth."""
    exposures = {key: exp for part in parts for key, exp in part.exposures.items()}
    all_flags = np.stack([part.injection_flags for part in parts])
    # An object is out of bounds when no CCD holds it; every other flag stands if any CCD raised it.
    outside = np.uint32(InjectionFlag.OUT_OF_BOUNDS)
    hits = np.sum([part.n_exposures_hit for part in parts], axis=0, dtype=np.int32)
    flags = np.bitwise_or.reduce(all_flags & ~outside) | (np.bitwise_and.reduce(all_flags) & outside)
    return dataclasses.replace(
        parts[0],
        exposures=exposures,
        injected=hits > 0,
        injection_flags=flags,
        n_exposures_hit=hits,
        stats=_injection_stats(flags, hits > 0, exposures),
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
    bright_stars: Mapping[str, Any] | bool = False,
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
        bright_stars=bright_stars,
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
