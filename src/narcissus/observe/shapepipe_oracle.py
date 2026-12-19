"""5-stage Self-Contained ShapePipe GPU pixel oracle for `narcissus.observe`.

Implements the zero-external-catalogue ShapePipe pipeline following
``interface-contract`` v1 (19 Dec 2026) directly on 6-band UNIONS (`u, g, r, i, z, z2`)
pixel images (`MultibandTileImage`), with continuous/toggleable hooks for all six
UNIONS systematic + mitigation pairs:

1. **Chromatic PSF + Maunakea DCR** <-> ``rung2_nonaffine`` + ``frostz (B_LN, V_DCR)``
   (``mit_chromatic_psf`` in ``[0, 1]``).
2. **Finite-star PSF-fit noise** <-> 50/50 KD-tree star-split + ``rung2_nonaffine``
   (``mit_star_split`` in ``[0, 1]``).
3. **Close-pair ``T/T_PSF > 3`` leakage & ``r < 1.5"`` blends** <-> Option A PSF-matched
   detection + counter-stretched segmentation (``counter_psf_strength`` in ``[0, 1]``,
   default ``0.60`` at ``FWHM = 3.0 px`` matching the Exp3C zero-crossing).
4. **Noisy-S/N ``S/N < 13`` selection bias (``sqrt(chi2/dof)`` inflation)** <-> true
   matched-filter ``NGMIX_SNR_{NOSHEAR,1P,1M,2P,2M}`` + ``e_score`` / ``w_score``
   (``mit_matched_snr`` in ``[0, 1]``; emits both ``snr_flux_err`` and ``s2n``).
5. **Faint undetected background & cross-CCD ``s2nR 2-5`` leakage** <-> ``fixnoise`` /
   ``FusionFilter`` (``mit_fixnoise`` in ``[0, 1]``), homogenized reconvolution PSF
   (``mit_homog_psf`` in ``[0, 1]``), ``niter < 100``, and matched-PSF Balrog injection.
6. **Multi-band blend colour pull, stray light / ``i``-band spikes, Galactic cirrus &
   shear-through-flux tomographic migration** <-> 6-band GPU JAX Tractor with
   ``SKYSIG_b``-gated local sky refit (``mit_tractor_sky`` in ``[0, 1]``) + native
   GPU JAX ``frostz``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import sep
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.ndimage import label as cc_label
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from narcissus.images.multiband import (
    MultibandTileConditions,
    MultibandTileImage,
    _stamp_second_moments,
    apply_chromatic_psf_shift,
    compute_chromatic_psf_shifts,
    crn_sky_noise,
    default_unions_band_conditions,
    psf_stamp_to_rfft,
    render_fft_batched,
)
from narcissus.images.sampling import (
    CHROM_V_DCR_REF_ARCSEC2,
    UNIONS_BANDS,
    UNIONS_EXTINCTION_RATIOS,
    UNIONS_TOMO_BIN_EDGES,
    UNIONS_ZEROPOINTS,
    MultibandTruthCatalog,
    _load_unions_sed_tables_np,
    adu_to_ujy,
    compute_galaxy_chromatic_moments,
    native_object_id,
)
from narcissus.redshift.frostz import (
    FrostzGrid,
    FrostzParams,
    GeometricVolumePrior,
    log_likelihood_zk,
    log_prior_zk,
    make_zgrid,
    posterior_summaries,
    prepare_photometry,
    reference_magnitude,
    trap_weights,
)

__all__ = [
    "SelfContainedConfig",
    "Stage2Detection",
    "Stage3Tractor",
    "Stage4Frostz",
    "Stage5Shapes",
    "FiveStageResult",
    "run_stage2_detection",
    "run_stage3_tractor",
    "run_stage4_frostz",
    "run_stage5_shapes",
    "run_five_stage_oracle",
    "run_paired_arms_oracle",
    "stream_paired_arms_oracle",
    "PairedTileJob",
    "match_oracle_to_truth",
]

# Lanczos-15 interpolant k-range in pixel units (exact GalSim 2.8.5 lanczos15 maxk)
_LANCZOS15_KRANGE_PIX = 12.683997213225977


@dataclass(frozen=True)
class SelfContainedConfig:
    """Configuration and 6-pair mitigation knobs for the 5-stage ShapePipe GPU oracle."""

    # Stage 2 detection & Option A counter-stretch (Pair 3)
    detection_mode: Literal["option_a", "baseline"] = "option_a"
    detect_thresh_sigma: float = 4.0
    sep_thresh_sigma: float = 1.5
    sep_minarea: int = 5
    counter_psf_strength: float = 0.60   # Exp3C zero-crossing at FWHM = 3.0 px
    counter_target_fwhm_px: float = 3.0

    # Stage 3 multi-band Tractor + SKYSIG-gated sky mitigation (Pair 6)
    tractor_stamp_size: int = 36
    tractor_fft_size: int = 64
    tractor_max_neighbours: int = 6
    tractor_scene_radius_arcsec: float = 3.5
    tractor_lm_iters: int = 7
    tractor_batch_size: int = 256
    mit_tractor_sky: float = 0.0         # [0, 1]: SKYSIG-gated local sky refit when |skysig| > 3

    # Stage 4 native frostz
    gaap_scale_tractor: bool = True
    tomo_bin_edges: tuple[float, ...] = UNIONS_TOMO_BIN_EDGES

    # Stage 5 chromatic Metacalibration + Pairs 1, 2, 4, 5
    apply_chromatic_stage5: bool = True
    mit_chromatic_psf: float = 1.0       # Pair 1: [0, 1] scaling of Stage-4 chromatic PSF shift
    mit_star_split: float = 1.0          # Pair 2: [0, 1] 50/50 star-split PSF-fit noise cancellation
    mit_matched_snr: float = 1.0         # Pair 4: [0, 1] recorded knob (both snr_flux_err & s2n emitted)
    mit_fixnoise: float = 1.0            # Pair 5: 0.0=nosym, 0.5=fusion (FusionFilter), 1.0=fixnoise
    mit_homog_psf: float = 0.0           # Pair 5: [0, 1] homogenized reconvolution PSF target
    mcal_stamp_size: int = 48
    mcal_npad: int = 192
    mcal_fft_size: int = 128
    mcal_step: float = 0.01
    mcal_max_iter: int = 100
    mcal_batch_size: int = 256
    use_uberseg: bool = True
    match_radius_arcsec: float = 0.5


@dataclass
class Stage2Detection:
    """Contract v1 Stage 2 output (`det_cat` columns + `segmap`)."""

    object_id: np.ndarray       # int64: 10**12 + TILE_ID * 10**6 + NUMBER
    number: np.ndarray          # int32: 1-based label in segmap
    x0: np.ndarray              # float64: 0-based x pixel
    y0: np.ndarray              # float64: 0-based y pixel
    psf_det: np.ndarray         # int32: 1..4 (Option A) or 0 (baseline)
    blend_id: np.ndarray        # int32: smallest NUMBER in touching island
    n_blend: np.ndarray         # int32: objects in touching island
    mask_native: np.ndarray     # int32: bitmask (1 halo, 2 body, 4 defect, 8 no r)
    star_flag: np.ndarray       # bool: on tile stellar locus
    mag_auto: np.ndarray        # float32
    flux_radius: np.ndarray     # float32 [pixels]
    flags: np.ndarray           # int32
    snr_det: np.ndarray         # float32: peak PSF-matched S/N (correlated-noise calibrated)
    segmap: np.ndarray          # (ny, nx) int32: 0 on sky, NUMBER on footprint
    detection_mode: str


@dataclass
class Stage3Tractor:
    """Contract v1 Stage 3 output (`tractor_phot-XXX-YYY.parquet` schema)."""

    object_id: np.ndarray       # (M,) int64
    flux: np.ndarray            # (M, 6) float32 dereddened uJy (Sersic for all objects)
    fluxerr: np.ndarray         # (M, 6) float32 fixed-shape error [uJy] (for frostz)
    fluxerr_tot: np.ndarray     # (M, 6) float32 total error incl. shape covariance [uJy]
    fluxerr_iso: np.ndarray     # (M, 6) float32 isolated error ignoring neighbours [uJy]
    flux_gaap: np.ndarray       # (M, 6) float32 pixel-PSF-homogenized GAaP flux [uJy]
    fluxerr_gaap: np.ndarray    # (M, 6) float32 GAaP error [uJy]
    rchisq: np.ndarray          # (M, 6) float32
    fracflux: np.ndarray        # (M, 6) float32 neighbour light fraction
    fracmasked: np.ndarray      # (M, 6) float32
    ok: np.ndarray              # (M, 6) bool
    skysig: np.ndarray          # (M, 6) float32 1-DOF sky significance at final shape
    extinction: np.ndarray      # (M, 6) float32 [mag]
    tractor_re: np.ndarray      # (M,) float32 [arcsec]
    tractor_n: np.ndarray       # (M,) float32
    tractor_g1: np.ndarray      # (M,) float32
    tractor_g2: np.ndarray      # (M,) float32
    tractor_dchi2_psf: np.ndarray  # (M,) float32
    tractor_flags: np.ndarray   # (M,) int32


@dataclass
class Stage4Frostz:
    """Contract v1 Stage 4 output (`frostz_sed-XXX-YYY.parquet` schema)."""

    object_id: np.ndarray       # (M,) int64
    z_phot: np.ndarray          # (M,) float32 posterior median z50
    z_mc: np.ndarray            # (M,) float32 single draw from p(z)
    z_sigma: np.ndarray         # (M,) float32 0.5 * (z84 - z16)
    odds: np.ndarray            # (M,) float32
    chi2_min: np.ndarray        # (M,) float32
    nband: np.ndarray           # (M,) int8
    b_ln: np.ndarray            # (M,) float32 posterior mean -<ln(lam/644.20)>
    v_dcr: np.ndarray           # (M,) float32 posterior mean DCR variance [arcsec^2]
    chrom_valid: np.ndarray     # (M,) bool
    tomo_bin: np.ndarray        # (M,) int16: 0..3 or -1
    z_phot_gaap: np.ndarray     # (M,) float32 baseline GAaP-only photo-z for comparison
    tomo_bin_gaap: np.ndarray   # (M,) int16


@dataclass
class Stage5Shapes:
    """Stage 5 chromatic GPU Metacalibration + `e_score` / `w_score` shape outputs."""

    object_id: np.ndarray       # (M,) int64
    g: np.ndarray               # (M, 5, 2) float32 [noshear, 1p, 1m, 2p, 2m]
    T: np.ndarray               # (M, 5) float32 [arcsec^2]
    s2n: np.ndarray             # (M, 5) float32 true matched-filter NGMIX_SNR
    snr_flux_err: np.ndarray    # (M, 5) float32 FLUX / FLUX_ERR (incl. sqrt(chi2/dof) inflation)
    T_psf_reconv: np.ndarray    # (M,) float32 [arcsec^2]
    T_psf_orig: np.ndarray      # (M,) float32 [arcsec^2]
    g_psf_orig: np.ndarray      # (M, 2) float32
    R11: np.ndarray             # (M,) float32
    R22: np.ndarray             # (M,) float32
    R12: np.ndarray             # (M,) float32
    R21: np.ndarray             # (M,) float32
    mcal_flags: np.ndarray      # (M,) int32
    niter: np.ndarray           # (M,) int16 noshear LM iteration count
    e_score: np.ndarray         # (M,) float32 shape quality score in [0, 1]
    w_score: np.ndarray         # (M,) float32 continuous lensing weight
    weight_des: np.ndarray      # (M,) float32 inverse-variance lensing weight


@dataclass
class FiveStageResult:
    """Full row-aligned output of all 5 self-contained ShapePipe stages on one tile arm."""

    tile_id: str
    arm_name: str
    stage2: Stage2Detection
    stage3: Stage3Tractor
    stage4: Stage4Frostz
    stage5: Stage5Shapes
    timings_sec: dict[str, float]


# ---------------------------------------------------------------------------
# Stage 2: Native PSF-Aware Option A (Exp3C counter-stretch) & Baseline Det
# ---------------------------------------------------------------------------


def _robust_clipped_sky_med_rms(arr: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """3-sigma clipped MAD median and RMS on valid sky pixels (handles correlated noise)."""
    vals = arr[valid]
    if vals.size < 64:
        return 0.0, 1.0
    med = float(np.median(vals))
    sig = max(1.4826 * float(np.median(np.abs(vals - med))), 1e-12)
    core = vals[np.abs(vals - med) < 3.0 * sig]
    if core.size >= 64:
        med = float(np.median(core))
        sig = max(1.4826 * float(np.median(np.abs(core - med))), 1e-12)
    return med, sig


def _build_counter_stretched_kernel(
    psf_stamp: np.ndarray,
    pixel_scale: float,
    *,
    counter_psf_strength: float = 0.60,
    target_fwhm_px: float = 3.0,
    kernel_size: int = 11,
) -> np.ndarray:
    """Build compact ``counter.conv`` Gaussian kernel with Exp3C strength ``lambda in [0, 1]``.

    Covariance ``Sigma_K(lambda) = sigma_0^2 I - lambda * (Sigma_P - (T_P/2) I)`` where
    ``sigma_0 = target_fwhm_px / 2.35482``. ``lambda = 0.0`` is pure isotropic smoothing,
    ``lambda = 1.0`` makes ``conv(PSF, K)`` strictly round, and ``lambda = 0.60`` at
    ``FWHM = 3.0 px`` sits at the UNIONS Exp3C close-pair PSF-leakage zero-crossing.
    """
    T_arc2, g1, g2 = _stamp_second_moments(psf_stamp, pixel_scale)
    T_px2 = T_arc2 / (pixel_scale * pixel_scale)
    g2_sq = g1 * g1 + g2 * g2
    e1 = 2.0 * g1 / (1.0 + g2_sq)
    e2 = 2.0 * g2 / (1.0 + g2_sq)
    # Traceless anisotropic part of PSF covariance in px^2
    dxx = 0.5 * T_px2 * e1
    dyy = -dxx
    dxy = 0.5 * T_px2 * e2

    lam = float(np.clip(counter_psf_strength, 0.0, 1.0))
    sig0_sq = (float(target_fwhm_px) / 2.354820045) ** 2
    kxx = sig0_sq - lam * dxx
    kyy = sig0_sq - lam * dyy
    kxy = -lam * dxy

    # Guarantee strict positive-definiteness without altering traceless anisotropy
    tr = kxx + kyy
    diff = math.hypot(kxx - kyy, 2.0 * kxy)
    lam_min = 0.5 * (tr - diff)
    if lam_min < 0.15:
        bump = 0.15 - lam_min
        kxx += bump
        kyy += bump
    det = max(kxx * kyy - kxy * kxy, 1e-4)

    half = kernel_size // 2
    oy, ox = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    q = (kyy * ox * ox + kxx * oy * oy - 2.0 * kxy * ox * oy) / det
    kern = np.exp(-0.5 * q)
    kern /= float(np.sum(kern))
    return kern.astype(np.float64)


def _refine_peak_subpixel(snr_map: np.ndarray, y: int, x: int) -> tuple[float, float]:
    """3x3 quadratic peak refinement around integer maximum ``(x, y)``."""
    ny, nx = snr_map.shape
    if x <= 0 or x >= nx - 1 or y <= 0 or y >= ny - 1:
        return float(x), float(y)
    xm, x0, xp = float(snr_map[y, x - 1]), float(snr_map[y, x]), float(snr_map[y, x + 1])
    ym, y0, yp = float(snr_map[y - 1, x]), x0, float(snr_map[y + 1, x])
    dx_den = xm - 2.0 * x0 + xp
    dy_den = ym - 2.0 * y0 + yp
    dx = 0.5 * (xm - xp) / dx_den if abs(dx_den) > 1e-9 else 0.0
    dy = 0.5 * (ym - yp) / dy_den if abs(dy_den) > 1e-9 else 0.0
    return float(x + np.clip(dx, -0.5, 0.5)), float(y + np.clip(dy, -0.5, 0.5))


def run_stage2_detection(
    tile_img: MultibandTileImage,
    cfg: SelfContainedConfig = SelfContainedConfig(),
) -> Stage2Detection:
    """Run Stage 2 self-contained detection & segmentation (`option_a` or `baseline`)."""
    r_img = np.ascontiguousarray(tile_img.images["r"], dtype=np.float32)
    r_wht = np.ascontiguousarray(tile_img.weights["r"], dtype=np.float32)
    r_psf = np.asarray(tile_img.psf_stamps["r"], dtype=np.float64)
    r_sig = float(tile_img.sky_rms["r"])
    zp_r = float(tile_img.zeropoints["r"])
    ny, nx = r_img.shape
    valid_r = (r_wht > 0.0) & np.isfinite(r_img)
    r_clean = np.where(valid_r, r_img, 0.0).astype(np.float64)
    r_var = np.where(valid_r, 1.0 / np.where(valid_r, r_wht.astype(np.float64), 1.0), 1e12)

    # Optimal PSF-matched S/N map on 2D-mesh background-subtracted r image (SExtractor BACK_SIZE=128)
    sep.set_extract_pixstack(max(2_000_000, ny * nx))
    sep.set_sub_object_limit(65536)
    bkg_r = sep.Background(
        np.ascontiguousarray(r_clean, dtype=np.float32),
        mask=(~valid_r),
        bw=128,
        bh=128,
        fw=3,
        fh=3,
    )
    r_sub = np.where(valid_r, r_clean - bkg_r.back().astype(np.float64), 0.0)
    p_rev = r_psf[::-1, ::-1]
    num_mf = fftconvolve(r_sub, p_rev, mode="same")
    den_mf = np.sqrt(np.maximum(fftconvolve(r_var, p_rev * p_rev, mode="same"), 1e-30))
    snr_raw = np.where(valid_r, num_mf / den_mf, 0.0)
    med_snr, corr_scale = _robust_clipped_sky_med_rms(snr_raw, valid_r)
    corr_scale = max(corr_scale, 0.85)
    snr_map = np.where(valid_r, (snr_raw - med_snr) / corr_scale, 0.0)

    if cfg.detection_mode == "option_a":
        k_cs = _build_counter_stretched_kernel(
            r_psf,
            tile_img.pixel_scale,
            counter_psf_strength=float(cfg.counter_psf_strength),
            target_fwhm_px=float(cfg.counter_target_fwhm_px),
        )
        img_cs = np.ascontiguousarray(fftconvolve(r_sub, k_cs, mode="same"), dtype=np.float32)
        med_cs, sig_cs = _robust_clipped_sky_med_rms(img_cs, valid_r)
        img_cs = np.ascontiguousarray(np.where(valid_r, img_cs - med_cs, 0.0), dtype=np.float32)
        objs, segmap = sep.extract(
            img_cs,
            thresh=float(cfg.sep_thresh_sigma),
            err=float(sig_cs),
            mask=(~valid_r),
            minarea=int(cfg.sep_minarea),
            filter_kernel=None,
            deblend_nthresh=32,
            deblend_cont=0.005,
            segmentation_map=True,
        )
        segmap = segmap.astype(np.int32)

        loc_max = snr_map == maximum_filter(snr_map, size=7, mode="constant", cval=-np.inf)
        peak_mask = loc_max & (snr_map >= float(cfg.detect_thresh_sigma))
        border = 16
        peak_mask[:border, :] = False
        peak_mask[-border:, :] = False
        peak_mask[:, :border] = False
        peak_mask[:, -border:] = False
        py_arr, px_arr = np.nonzero(peak_mask)
        p_order = np.argsort(-snr_map[py_arr, px_arr])
        py_arr, px_arr = py_arr[p_order], px_arr[p_order]

        island_map, _ = cc_label(segmap > 0)
        n_sep = len(objs)

        peak_islands = island_map[py_arr, px_arr]
        peaks_per_island: dict[int, int] = {}
        for isl in peak_islands:
            if isl > 0:
                peaks_per_island[int(isl)] = peaks_per_island.get(int(isl), 0) + 1

        keep_labels: list[int] = []
        keep_x0: list[float] = []
        keep_y0: list[float] = []
        keep_psf_det: list[int] = []
        keep_mag: list[float] = []
        keep_fr: list[float] = []
        keep_flags: list[int] = []
        keep_snr: list[float] = []

        matched_sep_labels: set[int] = set()
        if n_sep > 0:
            nz_y, nz_x = np.nonzero(segmap > 0)
            nz_lbl = segmap[nz_y, nz_x]
            max_snr_by_lbl = np.full(n_sep + 1, -1e9, dtype=np.float64)
            np.maximum.at(max_snr_by_lbl, nz_lbl, snr_map[nz_y, nz_x])

            for i in range(n_sep):
                lbl = i + 1
                ox = float(objs["x"][i])
                oy = float(objs["y"][i])
                if ox < border or ox >= nx - border or oy < border or oy >= ny - border:
                    continue
                if max_snr_by_lbl[lbl] < float(cfg.detect_thresh_sigma):
                    continue
                matched_sep_labels.add(lbl)
                ix_c = int(np.clip(round(ox), 0, nx - 1))
                iy_c = int(np.clip(round(oy), 0, ny - 1))
                isl = int(island_map[iy_c, ix_c])
                p_det = 2 if peaks_per_island.get(isl, 1) > 1 else 1
                flux_raw = max(float(objs["flux"][i]), 1e-6)
                mag_a = zp_r - 2.5 * math.log10(flux_raw)
                a_px = max(float(objs["a"][i]), 0.5)
                b_px = max(float(objs["b"][i]), 0.5)
                fr_px = math.sqrt(a_px * b_px) * 1.1774
                keep_labels.append(lbl)
                keep_x0.append(ox)
                keep_y0.append(oy)
                keep_psf_det.append(p_det)
                keep_mag.append(mag_a)
                keep_fr.append(fr_px)
                keep_flags.append(int(objs["flag"][i]))
                keep_snr.append(float(max_snr_by_lbl[lbl]))

        kept_xy = np.column_stack([keep_x0, keep_y0]) if keep_x0 else np.empty((0, 2))
        tree_kept = cKDTree(kept_xy) if len(kept_xy) > 0 else None
        next_lbl = n_sep + 1
        p2_sum = float(np.sum(r_psf * r_psf))
        oy_d, ox_d = np.mgrid[-3:4, -3:4]
        disk3 = (ox_d * ox_d + oy_d * oy_d) <= 9

        for yp, xp in zip(py_arr, px_arr):
            lbl_here = int(segmap[yp, xp])
            if lbl_here in matched_sep_labels:
                continue
            rx, ry = _refine_peak_subpixel(snr_map, int(yp), int(xp))
            if tree_kept is not None:
                d_near, _ = tree_kept.query([rx, ry], k=1)
                if d_near < 3.0:
                    continue
            sub_isl = island_map[max(0, yp - 3) : min(ny, yp + 4), max(0, xp - 3) : min(nx, xp + 4)]
            p_det = 3 if np.any(sub_isl > 0) else 4
            flux_mf = max(float(num_mf[yp, xp]) / p2_sum, 1e-6)
            mag_mf = zp_r - 2.5 * math.log10(flux_mf)
            sl_y = slice(max(0, yp - 3), min(ny, yp + 4))
            sl_x = slice(max(0, xp - 3), min(nx, xp + 4))
            patch = segmap[sl_y, sl_x]
            d_patch = disk3[: patch.shape[0], : patch.shape[1]]
            patch[(patch == 0) & d_patch] = next_lbl

            keep_labels.append(next_lbl)
            keep_x0.append(rx)
            keep_y0.append(ry)
            keep_psf_det.append(p_det)
            keep_mag.append(mag_mf)
            keep_fr.append(math.sqrt(max(tile_img.psf_T_arcsec2["r"], 0.05) / 2.0) * 1.1774 / tile_img.pixel_scale)
            keep_flags.append(0)
            keep_snr.append(float(snr_map[yp, xp]))
            next_lbl += 1
    else:
        k_iso = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
        img_iso = np.ascontiguousarray(fftconvolve(r_sub, k_iso, mode="same"), dtype=np.float32)
        med_iso, sig_iso = _robust_clipped_sky_med_rms(img_iso, valid_r)
        img_iso = np.ascontiguousarray(np.where(valid_r, img_iso - med_iso, 0.0), dtype=np.float32)
        objs, segmap = sep.extract(
            img_iso,
            thresh=float(cfg.sep_thresh_sigma),
            err=float(sig_iso),
            mask=(~valid_r),
            minarea=int(cfg.sep_minarea),
            filter_kernel=None,
            deblend_nthresh=32,
            deblend_cont=0.005,
            segmentation_map=True,
        )
        segmap = segmap.astype(np.int32)
        border = 16
        keep_labels, keep_x0, keep_y0, keep_psf_det = [], [], [], []
        keep_mag, keep_fr, keep_flags, keep_snr = [], [], [], []
        for i in range(len(objs)):
            ox, oy = float(objs["x"][i]), float(objs["y"][i])
            if ox < border or ox >= nx - border or oy < border or oy >= ny - border:
                continue
            ix_c = int(np.clip(round(ox), 0, nx - 1))
            iy_c = int(np.clip(round(oy), 0, ny - 1))
            flux_raw = max(float(objs["flux"][i]), 1e-6)
            a_px = max(float(objs["a"][i]), 0.5)
            b_px = max(float(objs["b"][i]), 0.5)
            keep_labels.append(i + 1)
            keep_x0.append(ox)
            keep_y0.append(oy)
            keep_psf_det.append(0)
            keep_mag.append(zp_r - 2.5 * math.log10(flux_raw))
            keep_fr.append(math.sqrt(a_px * b_px) * 1.1774)
            keep_flags.append(int(objs["flag"][i]))
            keep_snr.append(float(snr_map[iy_c, ix_c]))

    m = len(keep_labels)
    number = np.asarray(keep_labels, dtype=np.int32)
    x0 = np.asarray(keep_x0, dtype=np.float64)
    y0 = np.asarray(keep_y0, dtype=np.float64)
    psf_det = np.asarray(keep_psf_det, dtype=np.int32)
    mag_auto = np.asarray(keep_mag, dtype=np.float32)
    flux_radius = np.asarray(keep_fr, dtype=np.float32)
    flags = np.asarray(keep_flags, dtype=np.int32)
    snr_det = np.asarray(keep_snr, dtype=np.float32)

    island_final, _ = cc_label(segmap > 0)
    blend_id = number.copy()
    n_blend = np.ones(m, dtype=np.int32)
    if m > 0:
        ix_i = np.clip(np.rint(x0).astype(np.int32), 0, nx - 1)
        iy_i = np.clip(np.rint(y0).astype(np.int32), 0, ny - 1)
        obj_isl = island_final[iy_i, ix_i]
        groups: dict[int, list[int]] = {}
        for idx, isl in enumerate(obj_isl):
            if isl > 0:
                groups.setdefault(int(isl), []).append(idx)
        for idxs in groups.values():
            min_num = int(np.min(number[idxs]))
            cnt = len(idxs)
            for idx in idxs:
                blend_id[idx] = min_num
                n_blend[idx] = cnt

    psf_hlr_px = math.sqrt(max(tile_img.psf_T_arcsec2["r"], 0.04) * math.log(2.0)) / tile_img.pixel_scale
    star_flag = (mag_auto < 21.8) & (flux_radius < 1.25 * psf_hlr_px) & (snr_det > 20.0)

    mask_native = np.zeros(m, dtype=np.int32)
    if m > 0:
        ix_i = np.clip(np.rint(x0).astype(np.int32), 0, nx - 1)
        iy_i = np.clip(np.rint(y0).astype(np.int32), 0, ny - 1)
        mask_native[~valid_r[iy_i, ix_i]] |= 8
        mask_native[r_img[iy_i, ix_i] > 32000.0] |= 4
        bright_stars = np.flatnonzero(star_flag & (mag_auto < 17.5))
        if bright_stars.size > 0:
            tree_s = cKDTree(np.column_stack([x0[bright_stars], y0[bright_stars]]) * tile_img.pixel_scale)
            d_s, _ = tree_s.query(np.column_stack([x0, y0]) * tile_img.pixel_scale, k=1)
            mask_native[(d_s < 2.0) & (~star_flag)] |= 2
            mask_native[(d_s >= 2.0) & (d_s < 8.0) & (~star_flag)] |= 1

    object_id = native_object_id(tile_img.tile_id, number)
    return Stage2Detection(
        object_id=object_id,
        number=number,
        x0=x0,
        y0=y0,
        psf_det=psf_det,
        blend_id=blend_id,
        n_blend=n_blend,
        mask_native=mask_native,
        star_flag=star_flag,
        mag_auto=mag_auto,
        flux_radius=flux_radius,
        flags=flags,
        snr_det=snr_det,
        segmap=segmap,
        detection_mode=cfg.detection_mode,
    )


# ---------------------------------------------------------------------------
# Stage 3: GPU-Batched JAX Multi-Band Tractor + Exact Pixel-PSF GAaP
# ---------------------------------------------------------------------------


def _extract_cutouts_6band(
    tile_img: MultibandTileImage,
    x0: np.ndarray,
    y0: np.ndarray,
    stamp_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(M, 6, S, S)` science & weight cutouts with exact sub-pixel offsets `(dx, dy)`."""
    m = len(x0)
    s = int(stamp_size)
    half = 0.5 * (s - 1)
    ix0 = np.rint(x0 - half).astype(np.int32)
    iy0 = np.rint(y0 - half).astype(np.int32)
    dx = (x0 - (ix0 + half)).astype(np.float32)
    dy = (y0 - (iy0 + half)).astype(np.float32)

    ny, nx = tile_img.images["r"].shape
    sci_out = np.zeros((m, 6, s, s), dtype=np.float32)
    wht_out = np.zeros((m, 6, s, s), dtype=np.float32)
    band_avail = np.zeros(6, dtype=bool)

    for ib, b in enumerate(UNIONS_BANDS):
        if b not in tile_img.images:
            continue
        band_avail[ib] = True
        im = tile_img.images[b]
        wt = tile_img.weights[b]
        for i in range(m):
            y_s, x_s = int(iy0[i]), int(ix0[i])
            y_e, x_e = y_s + s, x_s + s
            sy0, sy1 = max(0, y_s), min(ny, y_e)
            sx0, sx1 = max(0, x_s), min(nx, x_e)
            if sy1 <= sy0 or sx1 <= sx0:
                continue
            dy0, dx0 = sy0 - y_s, sx0 - x_s
            sci_out[i, ib, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = im[sy0:sy1, sx0:sx1]
            wht_out[i, ib, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = wt[sy0:sy1, sx0:sx1]
    return sci_out, wht_out, dx, dy, band_avail


@lru_cache(maxsize=4)
def _cached_gaap_homogenize_fn(n_b: int, s: int, fft_s: int):
    @jax.jit
    def _homogenize_batch(sc_b, hk_j):
        pad = jnp.zeros((sc_b.shape[0], n_b, fft_s, fft_s), dtype=jnp.float32).at[:, :, :s, :s].set(sc_b)
        fk = jnp.fft.rfft2(pad, axes=(-2, -1)) * hk_j[None, :, :, :]
        return jnp.fft.irfft2(fk, s=(fft_s, fft_s), axes=(-2, -1))[:, :, :s, :s]

    return _homogenize_batch


def _compute_gaap_6band_jax(
    sci: np.ndarray,
    wht: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    hlr_init_arcsec: np.ndarray,
    psf_stamps: list[np.ndarray],
    pixel_scale: float,
    band_avail: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pixel-PSF-homogenized Gaussian-aperture (GAaP) fluxes & errors across all 6 bands."""
    m, n_b, s, _ = sci.shape
    fft_s = 1
    while fft_s < max(s * 2, psf_stamps[0].shape[0] * 2):
        fft_s *= 2
    ky = 2.0 * np.pi * np.fft.fftfreq(fft_s)
    kx = 2.0 * np.pi * np.fft.rfftfreq(fft_s)
    kxg, kyg = np.meshgrid(kx, ky)
    k2 = kxg * kxg + kyg * kyg

    sig_psfs_px = []
    for ib in range(n_b):
        T_b, _, _ = _stamp_second_moments(psf_stamps[ib], pixel_scale)
        sig_psfs_px.append(math.sqrt(max(T_b, 0.04) / 2.0) / pixel_scale)
    sig_hom_px = max(sig_psfs_px) * 1.15
    g_hom_k = np.exp(-0.5 * (sig_hom_px ** 2) * k2)

    hom_kernels = np.zeros((n_b, fft_s, fft_s // 2 + 1), dtype=np.complex128)
    for ib in range(n_b):
        pk = np.asarray(psf_stamp_to_rfft(psf_stamps[ib], fft_size=fft_s, includes_pixel=True, dtype=jnp.float64))
        p2 = np.abs(pk) ** 2
        hom_kernels[ib] = g_hom_k * np.conj(pk) / (p2 + 1e-4)

    oy, ox = np.mgrid[0:s, 0:s].astype(np.float64)
    c_mid = 0.5 * (s - 1)
    col_mult = np.full(fft_s // 2 + 1, 2.0)
    col_mult[0] = 1.0
    col_mult[-1] = 1.0

    ap_arcsec = np.clip(np.hypot(hlr_init_arcsec / 1.1774, sig_hom_px * pixel_scale), 0.70, 1.50)
    ap_px = ap_arcsec / pixel_scale

    hom_fn = _cached_gaap_homogenize_fn(n_b, s, fft_s)
    hk_j = jnp.asarray(hom_kernels, dtype=jnp.complex64)
    hom_sci = np.empty_like(sci, dtype=np.float32)
    for st in range(0, m, 512):
        en = min(st + 512, m)
        # Fixed 512-row batches (zero padding) so every arm reuses one compiled program
        batch = np.zeros((512, *sci.shape[1:]), dtype=np.float32)
        batch[: en - st] = sci[st:en]
        hom_sci[st:en] = np.asarray(hom_fn(jnp.asarray(batch), hk_j))[: en - st]

    flux_gaap = np.full((m, n_b), np.nan, dtype=np.float32)
    err_gaap = np.full((m, n_b), np.nan, dtype=np.float32)

    for i in range(m):
        sa = float(ap_px[i])
        r2 = (ox - (c_mid + float(dx[i]))) ** 2 + (oy - (c_mid + float(dy[i]))) ** 2
        w_ap = np.exp(-0.5 * r2 / (sa * sa))
        pt_norm = (sa * sa) / (sa * sa + sig_hom_px * sig_hom_px)
        wap_k2 = ((2.0 * math.pi * sa * sa) ** 2) * np.exp(-(sa * sa) * k2)
        for ib in range(n_b):
            if not band_avail[ib]:
                continue
            wi = wht[i, ib]
            pos = wi > 0.0
            if not np.any(pos):
                continue
            var_pix = 1.0 / float(np.median(wi[pos]))
            f_raw = float(np.sum(hom_sci[i, ib] * w_ap)) / pt_norm
            var_f = (
                var_pix
                * float(np.sum((np.abs(hom_kernels[ib]) ** 2) * wap_k2 * col_mult[None, :]))
                / ((fft_s * fft_s) * (pt_norm * pt_norm))
            )
            flux_gaap[i, ib] = np.float32(f_raw)
            err_gaap[i, ib] = np.float32(math.sqrt(max(var_f, 1e-20)))

    return flux_gaap, err_gaap


def _make_tractor_batch_solver(
    stamp_size: int,
    fft_size: int,
    k_max: int,
    pixel_scale: float,
    lm_iters: int,
):
    """Build a single JIT-compiled GPU 6-band Kaufman Variable-Projection Tractor LM solver."""
    s = int(stamp_size)

    def _unpack_shape(theta):
        hlr = 0.05 + 2.45 * jax.nn.sigmoid(theta[0])
        sersic_n = 0.40 + 5.10 * jax.nn.sigmoid(theta[1])
        g1 = 0.85 * jnp.tanh(theta[2])
        g2 = 0.85 * jnp.tanh(theta[3])
        return hlr, sersic_n, g1, g2

    def _render_target_6band(theta, dx, dy, psf_rffts):
        from narcissus.images.fast_jax import (
            SERSIC_N_MAX,
            SERSIC_N_MIN,
            sersic_kspace_table,
        )

        hlr, sn, g1, g2 = _unpack_shape(theta)
        tab = jnp.asarray(sersic_kspace_table(), dtype=jnp.float32)
        ky = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(fft_size), dtype=jnp.float32)
        kx = jnp.asarray(2.0 * np.pi * np.fft.rfftfreq(fft_size), dtype=jnp.float32)
        kxg, kyg = jnp.meshgrid(kx, ky)
        inv_s = jnp.float32(1.0 / pixel_scale)
        kxs, kys = kxg * inv_s, kyg * inv_s
        inv_det = jax.lax.rsqrt(jnp.maximum(1.0 - g1 * g1 - g2 * g2, jnp.float32(1e-6)))
        qx = hlr * inv_det * ((1.0 + g1) * kxs + g2 * kys)
        qy = hlr * inv_det * (g2 * kxs + (1.0 - g1) * kys)
        q = jnp.sqrt(qx * qx + qy * qy + jnp.float32(1e-24))
        logq = jnp.log10(jnp.maximum(q, jnp.float32(1e-4)))
        dn = (SERSIC_N_MAX - SERSIC_N_MIN) / (tab.shape[0] - 1)
        dlq = 7.0 / (tab.shape[1] - 1)
        pn = jnp.clip((sn - SERSIC_N_MIN) / dn, 0.0, tab.shape[0] - 1.0001)
        pq = jnp.clip((logq + 4.0) / dlq, 0.0, tab.shape[1] - 1.0001)
        i_n = jnp.floor(pn).astype(jnp.int32)
        i_q = jnp.floor(pq).astype(jnp.int32)
        fn = pn - i_n.astype(jnp.float32)
        fq = pq - i_q.astype(jnp.float32)
        s_hat = (
            (1.0 - fn) * ((1.0 - fq) * tab[i_n, i_q] + fq * tab[i_n, i_q + 1])
            + fn * ((1.0 - fq) * tab[i_n + 1, i_q] + fq * tab[i_n + 1, i_q + 1])
        )
        s_hat = jnp.where(logq > 3.0, jnp.float32(0.0), s_hat)
        xc = jnp.float32(0.5 * (s - 1)) + dx
        yc = jnp.float32(0.5 * (s - 1)) + dy
        phase = jnp.exp(-1j * (xc * kxg + yc * kyg))
        gal_k = (s_hat * phase)[None, :, :] * psf_rffts
        return jnp.fft.irfft2(gal_k, s=(fft_size, fft_size), axes=(-2, -1))[:, :s, :s]

    def _solve_fluxes_per_band(t_targ, t_nbrs, sci, wht, nbr_valid):
        t0_f = t_targ.reshape(6, 1, s * s)
        tn_f = jnp.transpose(t_nbrs, (1, 0, 2, 3)).reshape(6, k_max, s * s)
        tn_f = tn_f * nbr_valid[None, :, None].astype(jnp.float32)
        A = jnp.concatenate([t0_f, tn_f], axis=1)
        d = sci.reshape(6, s * s)
        w = wht.reshape(6, s * s)

        Aw = A * w[:, None, :]
        F = jnp.einsum("bkp,blp->bkl", Aw, A)
        rhs = jnp.einsum("bkp,bp->bk", Aw, d)

        active = jnp.concatenate([jnp.ones((1,), dtype=jnp.float32), nbr_valid.astype(jnp.float32)])
        diag_reg = jnp.where(active > 0.5, 1e-12, 1.0)
        F_reg = F + jnp.diag(diag_reg)[None, :, :]
        fluxes = jnp.linalg.solve(F_reg, rhs[:, :, None])[:, :, 0]
        fluxes = fluxes * active[None, :]
        model = jnp.einsum("bk,bkp->bp", fluxes, A).reshape(6, s, s)
        return fluxes, F_reg, model

    def _fit_one_scene(sci, wht, dx, dy, theta0, t_nbrs, nbr_valid, psf_rffts, psf_point_t, mit_sky):
        ierr = jnp.sqrt(jnp.maximum(wht, 0.0))
        prior_w = jnp.array([0.05, 0.15, 0.05, 0.05], dtype=jnp.float32)

        def _lm_step(carry, _):
            th, lam = carry
            t0 = _render_target_6band(th, dx, dy, psf_rffts)
            fluxes, _, mod = _solve_fluxes_per_band(t0, t_nbrs, sci, wht, nbr_valid)
            r = ((mod - sci) * ierr).reshape(-1)
            cost = 0.5 * jnp.sum(r * r)
            f0 = fluxes[:, 0]

            def _t_weighted(theta_in):
                return (_render_target_6band(theta_in, dx, dy, psf_rffts) * (f0[:, None, None] * ierr)).reshape(-1)

            J = jax.jacfwd(_t_weighted)(th)
            H = J.T @ J + jnp.diag(prior_w)
            g = J.T @ r + prior_w * (th - theta0)
            H_d = H + lam * jnp.diag(jnp.maximum(jnp.diag(H), 1e-3))
            step = jnp.clip(-jnp.linalg.solve(H_d, g), -1.5, 1.5)
            th_try = jnp.clip(th + step, -6.0, 6.0)
            t_try = _render_target_6band(th_try, dx, dy, psf_rffts)
            _, _, mod_try = _solve_fluxes_per_band(t_try, t_nbrs, sci, wht, nbr_valid)
            r_try = ((mod_try - sci) * ierr).reshape(-1)
            cost_try = 0.5 * jnp.sum(r_try * r_try)
            accept = jnp.isfinite(cost_try) & (cost_try < cost)
            th_new = jnp.where(accept, th_try, th)
            lam_new = jnp.where(accept, jnp.maximum(lam * 0.3, 1e-4), jnp.minimum(lam * 5.0, 1e4))
            return (th_new, lam_new), None

        (th_opt, _), _ = jax.lax.scan(_lm_step, (theta0, jnp.float32(1e-2)), None, length=lm_iters)

        t0_opt = _render_target_6band(th_opt, dx, dy, psf_rffts)
        fluxes, F_reg, mod_opt = _solve_fluxes_per_band(t0_opt, t_nbrs, sci, wht, nbr_valid)

        # Contract v1 SKYSIG_b: 1-DOF linear sky significance at final shape (measured before refit)
        sum_w = jnp.maximum(jnp.sum(wht, axis=(1, 2)), 1e-24)
        sky_hat = jnp.sum(wht * (sci - mod_opt), axis=(1, 2)) / sum_w
        skysig = sky_hat * jnp.sqrt(sum_w)

        # Pair 6 mitigation: SKYSIG-gated local sky pedestal refit when mit_sky > 0 and |skysig| > 3
        gate = (jnp.abs(skysig) > 3.0).astype(jnp.float32) * mit_sky
        sci_adj = sci - (gate * sky_hat)[:, None, None]
        fluxes_adj, F_reg_adj, mod_adj = _solve_fluxes_per_band(t0_opt, t_nbrs, sci_adj, wht, nbr_valid)
        use_adj = (mit_sky > 1e-6)
        fluxes = jnp.where(use_adj, fluxes_adj, fluxes)
        F_reg = jnp.where(use_adj, F_reg_adj, F_reg)
        mod_opt = jnp.where(use_adj, mod_adj, mod_opt)
        sci_eval = jnp.where(use_adj, sci_adj, sci)

        f_targ = fluxes[:, 0]
        f_nbrs = fluxes[:, 1:]

        F_inv = jnp.linalg.inv(F_reg)
        var_fixed = jnp.maximum(F_inv[:, 0, 0], 1e-24)
        err_fixed = jnp.sqrt(var_fixed)
        err_iso = jax.lax.rsqrt(jnp.maximum(F_reg[:, 0, 0], 1e-24))

        def _model_at_fixed_flux(th):
            t0 = _render_target_6band(th, dx, dy, psf_rffts)
            return (f_targ[:, None, None] * t0 * ierr).reshape(-1)

        J_s = jax.jacfwd(_model_at_fixed_flux)(th_opt)
        H_ss = J_s.T @ J_s + jnp.diag(prior_w)
        J_s_b = J_s.reshape(6, s * s, 4)
        T0_w = (t0_opt * ierr).reshape(6, s * s)
        H_sf = jnp.einsum("bpq,bp->qb", J_s_b, T0_w)
        prec_f = 1.0 / var_fixed
        S_shape = H_ss - (H_sf * prec_f[None, :]) @ H_sf.T
        S_inv = jnp.linalg.inv(S_shape + 1e-6 * jnp.eye(4, dtype=jnp.float32))
        extra_var = (var_fixed * var_fixed) * jnp.einsum("qb,qr,rb->b", H_sf, S_inv, H_sf)
        err_tot = jnp.sqrt(var_fixed + jnp.maximum(extra_var, 0.0))

        resid = mod_opt - sci_eval
        n_ok_pix = jnp.sum(wht > 0.0, axis=(1, 2))
        chi2_b = jnp.sum(wht * resid * resid, axis=(1, 2))
        rchisq = chi2_b / jnp.maximum(n_ok_pix - 1.0, 1.0)
        fracmasked = 1.0 - n_ok_pix / float(s * s)

        mod_targ = f_targ[:, None, None] * t0_opt
        mod_nbr = jnp.einsum("bk,kbxy->bxy", f_nbrs, t_nbrs)
        num_ff = jnp.sum(wht * t0_opt * jnp.abs(mod_nbr), axis=(1, 2))
        den_ff = jnp.maximum(jnp.sum(wht * t0_opt * jnp.abs(mod_targ), axis=(1, 2)), 1e-12)
        fracflux = num_ff / den_ff

        _, _, mod_psf = _solve_fluxes_per_band(psf_point_t, t_nbrs, sci_eval, wht, nbr_valid)
        chi2_psf = jnp.sum(wht * (mod_psf - sci_eval) ** 2)
        dchi2_psf = chi2_psf - jnp.sum(chi2_b)

        hlr_o, n_o, g1_o, g2_o = _unpack_shape(th_opt)
        at_bound = (hlr_o <= 0.055) | (hlr_o >= 2.45) | (n_o <= 0.42) | (n_o >= 5.45)
        return (
            f_targ, err_fixed, err_tot, err_iso,
            rchisq, fracflux, fracmasked, skysig,
            hlr_o, n_o, g1_o, g2_o, dchi2_psf, at_bound,
        )

    @jax.jit
    def _solve_batch(sci, wht, dx, dy, theta0, t_nbrs, nbr_valid, psf_rffts, psf_point_t, mit_sky):
        return jax.vmap(
            _fit_one_scene,
            in_axes=(0, 0, 0, 0, 0, 0, 0, None, 0, None),
        )(sci, wht, dx, dy, theta0, t_nbrs, nbr_valid, psf_rffts, psf_point_t, mit_sky)

    return _solve_batch


@lru_cache(maxsize=8)
def _cached_tractor_solver(stamp_size: int, fft_size: int, k_max: int, pixel_scale: float, lm_iters: int):
    return _make_tractor_batch_solver(stamp_size, fft_size, k_max, pixel_scale, lm_iters)


@lru_cache(maxsize=8)
def _cached_tractor_prerender(stamp_size: int, fft_size: int, k_max: int, pixel_scale: float):
    s = int(stamp_size)
    fft_s = int(fft_size)
    scale = float(pixel_scale)

    @jax.jit
    def _prerender(ndx, ndy, nhlr, tdx, tdy, psf_rffts):
        B = ndx.shape[0]

        def _band_nbrs(pk):
            st = render_fft_batched(
                profile="exponential",
                flux=jnp.ones((B * k_max,), dtype=jnp.float32),
                hlr=nhlr.reshape(-1),
                g1=jnp.zeros((B * k_max,), dtype=jnp.float32),
                g2=jnp.zeros((B * k_max,), dtype=jnp.float32),
                dx=ndx.reshape(-1),
                dy=ndy.reshape(-1),
                psf_rfft=pk,
                nx=s,
                ny=s,
                scale=scale,
                fft_size=fft_s,
                dtype=jnp.float32,
                validate=False,
            )
            return st.reshape(B, k_max, s, s)

        def _band_pt(pk):
            return render_fft_batched(
                profile="point",
                flux=jnp.ones((B,), dtype=jnp.float32),
                hlr=jnp.ones((B,), dtype=jnp.float32),
                g1=jnp.zeros((B,), dtype=jnp.float32),
                g2=jnp.zeros((B,), dtype=jnp.float32),
                dx=tdx,
                dy=tdy,
                psf_rfft=pk,
                nx=s,
                ny=s,
                scale=scale,
                fft_size=fft_s,
                dtype=jnp.float32,
                validate=False,
            )

        t_nbr = jnp.transpose(jax.vmap(_band_nbrs)(psf_rffts), (1, 2, 0, 3, 4))
        t_pt = jnp.transpose(jax.vmap(_band_pt)(psf_rffts), (1, 0, 2, 3))
        return t_nbr, t_pt

    return _prerender


def run_stage3_tractor(
    tile_img: MultibandTileImage,
    det: Stage2Detection,
    *,
    ebv_per_obj: np.ndarray | float = 0.025,
    cfg: SelfContainedConfig = SelfContainedConfig(),
) -> Stage3Tractor:
    """Run Stage 3 GPU-batched 6-band JAX Tractor + pixel-PSF GAaP forced photometry."""
    m = len(det.object_id)
    s = int(cfg.tractor_stamp_size)
    fft_s = int(cfg.tractor_fft_size)
    k_max = int(cfg.tractor_max_neighbours)
    scale = float(tile_img.pixel_scale)

    if np.ndim(ebv_per_obj) == 0:
        ebv = np.full(m, float(ebv_per_obj), dtype=np.float64)
    else:
        ebv = np.asarray(ebv_per_obj, dtype=np.float64)
    ext_ratios = np.array([UNIONS_EXTINCTION_RATIOS[b] for b in UNIONS_BANDS], dtype=np.float64)
    extinction = (ebv[:, None] * ext_ratios[None, :]).astype(np.float32)

    if m == 0:
        empty6 = np.empty((0, 6), dtype=np.float32)
        empty1 = np.empty((0,), dtype=np.float32)
        return Stage3Tractor(
            object_id=det.object_id,
            flux=empty6, fluxerr=empty6, fluxerr_tot=empty6, fluxerr_iso=empty6,
            flux_gaap=empty6, fluxerr_gaap=empty6, rchisq=empty6, fracflux=empty6,
            fracmasked=empty6, ok=np.empty((0, 6), dtype=bool), skysig=empty6,
            extinction=extinction, tractor_re=empty1, tractor_n=empty1,
            tractor_g1=empty1, tractor_g2=empty1, tractor_dchi2_psf=empty1,
            tractor_flags=np.empty((0,), dtype=np.int32),
        )

    sci, wht, dx, dy, band_avail = _extract_cutouts_6band(tile_img, det.x0, det.y0, s)
    psf_stamps_list = [
        tile_img.psf_stamps[b] if b in tile_img.psf_stamps else tile_img.psf_stamps["r"]
        for b in UNIONS_BANDS
    ]
    psf_rffts = jnp.stack(
        [psf_stamp_to_rfft(p, fft_size=fft_s, includes_pixel=True, dtype=jnp.float32) for p in psf_stamps_list],
        axis=0,
    )

    xy_arcsec = np.column_stack([det.x0, det.y0]) * scale
    tree = cKDTree(xy_arcsec)
    nbr_dx = np.zeros((m, k_max), dtype=np.float32)
    nbr_dy = np.zeros((m, k_max), dtype=np.float32)
    nbr_hlr = np.full((m, k_max), 0.25, dtype=np.float32)
    nbr_valid = np.zeros((m, k_max), dtype=bool)
    flags_out = np.zeros(m, dtype=np.int32)

    half = 0.5 * (s - 1)
    ix0 = np.rint(det.x0 - half)
    iy0 = np.rint(det.y0 - half)
    hlr_init = np.clip(det.flux_radius.astype(np.float64) * scale * 0.75, 0.12, 1.5).astype(np.float32)

    hits = tree.query_ball_point(xy_arcsec, r=float(cfg.tractor_scene_radius_arcsec))
    for i, nb_list in enumerate(hits):
        others = [j for j in nb_list if j != i]
        if not others:
            continue
        others.sort(
            key=lambda j: (
                0 if det.blend_id[j] == det.blend_id[i] else 1,
                math.hypot(det.x0[j] - det.x0[i], det.y0[j] - det.y0[i]),
            )
        )
        if len(others) > k_max:
            flags_out[i] |= 2
        for slot, j in enumerate(others[:k_max]):
            nbr_dx[i, slot] = float(det.x0[j] - (ix0[i] + half))
            nbr_dy[i, slot] = float(det.y0[j] - (iy0[i] + half))
            nbr_hlr[i, slot] = float(hlr_init[j])
            nbr_valid[i, slot] = True

    p_hlr = np.clip((hlr_init - 0.05) / 2.45, 0.02, 0.98)
    u_hlr0 = np.log(p_hlr / (1.0 - p_hlr))
    u_n0 = np.full(m, np.log((1.2 - 0.4) / (5.5 - 1.2)), dtype=np.float32)
    theta0 = np.column_stack([u_hlr0, u_n0, np.zeros(m), np.zeros(m)]).astype(np.float32)

    solver = _cached_tractor_solver(s, fft_s, k_max, scale, int(cfg.tractor_lm_iters))
    prerender = _cached_tractor_prerender(s, fft_s, k_max, scale)
    bs = int(cfg.tractor_batch_size)
    mit_sky_j = jnp.float32(np.clip(cfg.mit_tractor_sky, 0.0, 1.0))

    f_adu = np.zeros((m, 6), dtype=np.float32)
    fe_adu = np.zeros((m, 6), dtype=np.float32)
    fet_adu = np.zeros((m, 6), dtype=np.float32)
    fei_adu = np.zeros((m, 6), dtype=np.float32)
    rchisq = np.zeros((m, 6), dtype=np.float32)
    fracflux = np.zeros((m, 6), dtype=np.float32)
    fracmasked = np.zeros((m, 6), dtype=np.float32)
    skysig = np.zeros((m, 6), dtype=np.float32)
    re_out = np.zeros(m, dtype=np.float32)
    n_out = np.zeros(m, dtype=np.float32)
    g1_out = np.zeros(m, dtype=np.float32)
    g2_out = np.zeros(m, dtype=np.float32)
    dchi2_out = np.zeros(m, dtype=np.float32)

    for start in range(0, m, bs):
        end = min(start + bs, m)
        n_act = end - start
        pad_n = bs - n_act

        def _pad(arr):
            if pad_n == 0:
                return jnp.asarray(arr[start:end])
            return jnp.asarray(np.pad(arr[start:end], [(0, pad_n)] + [(0, 0)] * (arr.ndim - 1), mode="constant"))

        t_nbrs_b, t_pt_b = prerender(
            _pad(nbr_dx), _pad(nbr_dy), _pad(nbr_hlr), _pad(dx), _pad(dy), psf_rffts
        )
        res = solver(
            _pad(sci), _pad(wht), _pad(dx), _pad(dy), _pad(theta0),
            t_nbrs_b, _pad(nbr_valid), psf_rffts, t_pt_b, mit_sky_j,
        )
        (
            fb, feb, fetb, feib, rcb, ffb, fmb, ssb,
            reb, nb, g1b, g2b, dcb, bndb,
        ) = [np.asarray(x)[:n_act] for x in res]
        f_adu[start:end] = fb
        fe_adu[start:end] = feb
        fet_adu[start:end] = fetb
        fei_adu[start:end] = feib
        rchisq[start:end] = rcb
        fracflux[start:end] = ffb
        fracmasked[start:end] = fmb
        skysig[start:end] = ssb
        re_out[start:end] = reb
        n_out[start:end] = nb
        g1_out[start:end] = g1b
        g2_out[start:end] = g2b
        dchi2_out[start:end] = dcb
        flags_out[start:end] |= np.where(bndb, 4, 0).astype(np.int32)

    f_gaap_adu, fe_gaap_adu = _compute_gaap_6band_jax(
        sci, wht, dx, dy, re_out, psf_stamps_list, scale, band_avail
    )

    flux_ujy = np.full((m, 6), np.nan, dtype=np.float32)
    fluxerr_ujy = np.full((m, 6), np.nan, dtype=np.float32)
    fluxerr_tot_ujy = np.full((m, 6), np.nan, dtype=np.float32)
    fluxerr_iso_ujy = np.full((m, 6), np.nan, dtype=np.float32)
    flux_gaap_ujy = np.full((m, 6), np.nan, dtype=np.float32)
    fluxerr_gaap_ujy = np.full((m, 6), np.nan, dtype=np.float32)
    ok_b = np.zeros((m, 6), dtype=bool)

    for ib, b in enumerate(UNIONS_BANDS):
        if not band_avail[ib]:
            continue
        ext_b = extinction[:, ib]
        fu = adu_to_ujy(f_adu[:, ib], b, ext_b).astype(np.float32)
        feu = adu_to_ujy(fe_adu[:, ib], b, ext_b).astype(np.float32)
        fetu = adu_to_ujy(fet_adu[:, ib], b, ext_b).astype(np.float32)
        feiu = adu_to_ujy(fei_adu[:, ib], b, ext_b).astype(np.float32)
        fgu = adu_to_ujy(f_gaap_adu[:, ib], b, ext_b).astype(np.float32)
        fegu = adu_to_ujy(fe_gaap_adu[:, ib], b, ext_b).astype(np.float32)
        good = np.isfinite(fu) & np.isfinite(feu) & (feu > 0.0) & (fracmasked[:, ib] < 0.8)
        flux_ujy[:, ib] = np.where(good, fu, np.nan)
        fluxerr_ujy[:, ib] = np.where(good, feu, np.nan)
        fluxerr_tot_ujy[:, ib] = np.where(good, fetu, np.nan)
        fluxerr_iso_ujy[:, ib] = np.where(good, feiu, np.nan)
        flux_gaap_ujy[:, ib] = np.where(good, fgu, np.nan)
        fluxerr_gaap_ujy[:, ib] = np.where(good, fegu, np.nan)
        ok_b[:, ib] = good

    return Stage3Tractor(
        object_id=det.object_id,
        flux=flux_ujy,
        fluxerr=fluxerr_ujy,
        fluxerr_tot=fluxerr_tot_ujy,
        fluxerr_iso=fluxerr_iso_ujy,
        flux_gaap=flux_gaap_ujy,
        fluxerr_gaap=fluxerr_gaap_ujy,
        rchisq=rchisq,
        fracflux=fracflux,
        fracmasked=fracmasked,
        ok=ok_b,
        skysig=skysig,
        extinction=extinction,
        tractor_re=re_out,
        tractor_n=n_out,
        tractor_g1=g1_out,
        tractor_g2=g2_out,
        tractor_dchi2_psf=dchi2_out,
        tractor_flags=flags_out,
    )


# ---------------------------------------------------------------------------
# Stage 4: Native JAX `frostz` Photo-z + Exact Posterior (B_LN, V_DCR)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _build_unions_frostz_model() -> tuple[FrostzGrid, FrostzParams, np.ndarray, np.ndarray]:
    """Build dense 72-template 6-band UNIONS ``frostz`` grid + exact ``r.MP9602`` chromatic tables."""
    tab = _load_unions_sed_tables_np()
    zg_src = tab["z_grid"]
    gal_flux_src = tab["gal_flux_tab"]  # (5, Z_src, 6)

    # Dense barycentric lattice covering the active UNIONS Blanton+07 blue (1,3,4) & red (0,2,3,4) faces
    pts: list[list[float]] = []
    # 1. Complete 5-simplex lattice on active blue face (templates 1, 3, 4) with step 1/5 (21 templates)
    for a in range(6):
        for b in range(6 - a):
            c = 5 - a - b
            pts.append([0.0, a / 5.0, 0.0, b / 5.0, c / 5.0])
    # 2. Complete 4-simplex lattice on red face (templates 0, 2, 3, 4) with step 1/4 (35 templates)
    for a in range(5):
        for b in range(5 - a):
            for c in range(5 - a - b):
                d = 4 - a - b - c
                pts.append([a / 4.0, 0.0, b / 4.0, c / 4.0, d / 4.0])
    # 3. Intermediate green-valley mixtures bridging blue and red faces (16 templates)
    for w0, w1, w2, w3, w4 in [
        (0.20, 0.20, 0.20, 0.20, 0.20),
        (0.10, 0.30, 0.10, 0.25, 0.25),
        (0.15, 0.15, 0.30, 0.25, 0.15),
        (0.30, 0.15, 0.25, 0.20, 0.10),
        (0.05, 0.25, 0.10, 0.35, 0.25),
        (0.05, 0.15, 0.10, 0.30, 0.40),
        (0.10, 0.10, 0.15, 0.45, 0.20),
        (0.10, 0.10, 0.15, 0.25, 0.40),
        (0.25, 0.10, 0.10, 0.35, 0.20),
        (0.45, 0.10, 0.30, 0.10, 0.05),
        (0.15, 0.35, 0.05, 0.30, 0.15),
        (0.05, 0.45, 0.05, 0.20, 0.25),
        (0.15, 0.05, 0.45, 0.25, 0.10),
        (0.35, 0.05, 0.15, 0.35, 0.10),
        (0.08, 0.22, 0.05, 0.15, 0.50),
        (0.20, 0.05, 0.20, 0.40, 0.15),
    ]:
        pts.append([w0, w1, w2, w3, w4])

    # Deduplicate near-identical simplex vertices cleanly
    w_all = np.asarray(pts, dtype=np.float64)
    w_all /= np.sum(w_all, axis=1, keepdims=True)
    uniq: list[np.ndarray] = []
    for row in w_all:
        if not any(np.max(np.abs(row - u)) < 1e-4 for u in uniq):
            uniq.append(row)
    w_mat = np.asarray(uniq, dtype=np.float64)
    n_k = w_mat.shape[0]

    zg = make_zgrid(zmax=2.5, step=0.012, zmin=0.02)
    n_z = zg.size

    iz = np.clip(np.searchsorted(zg_src, zg) - 1, 0, zg_src.size - 2)
    zf = (zg - zg_src[iz]) / (zg_src[iz + 1] - zg_src[iz])
    gft_z = (
        np.transpose(gal_flux_src[:, iz, :], (1, 0, 2)) * (1.0 - zf[:, None, None])
        + np.transpose(gal_flux_src[:, iz + 1, :], (1, 0, 2)) * zf[:, None, None]
    )
    phi_zkb = np.einsum("kt,ztb->zkb", w_mat, gft_z)

    bln_zk = np.empty((n_z, n_k), dtype=np.float32)
    vdcr_zk = np.empty((n_z, n_k), dtype=np.float32)
    for k in range(n_k):
        wk = np.broadcast_to(w_mat[k : k + 1], (n_z, 5))
        b_k, v_k = compute_galaxy_chromatic_moments(zg, wk)
        bln_zk[:, k] = b_k
        vdcr_zk[:, k] = v_k

    tw = np.asarray(trap_weights(zg), dtype=np.float64)
    u_r_rest = -2.5 * np.log10(np.maximum(phi_zkb[0, :, 0], 1e-30) / np.maximum(phi_zkb[0, :, 2], 1e-30))
    rank = np.argsort(np.argsort(u_r_rest))
    grp = (rank * 4 // n_k).astype(np.int32)

    grid = FrostzGrid(
        zg=jnp.asarray(zg, dtype=jnp.float32),
        lntw=jnp.asarray(np.log(tw), dtype=jnp.float32),
        ln_t0=jnp.zeros((n_k, 1), dtype=jnp.float32),
        H=jnp.zeros((1, 1), dtype=jnp.float32),
        R=jnp.asarray(phi_zkb, dtype=jnp.float32),
        grp=jnp.asarray(grp, dtype=jnp.int32),
        n_groups=4,
        m0=22.5,
    )
    # Calibrated UNIONS magnitude-dependent Schechter z-prior (z_med ~ 0.85 at r=22.5)
    params = FrostzParams(
        a=jnp.zeros((n_k, 1), dtype=jnp.float32),
        a0=jnp.zeros((1,), dtype=jnp.float32),
        g=jnp.zeros((6,), dtype=jnp.float32),
        ln_alpha=jnp.zeros((6,), dtype=jnp.float32),
        ln_sig=jnp.full((6,), float(np.log(0.03)), dtype=jnp.float32),
        ln_w=jnp.zeros((n_k,), dtype=jnp.float32),
        pc=jnp.array([0.55, 0.25, -0.10, -0.60], dtype=jnp.float32),
        pd=jnp.array([0.30, 0.15, -0.10, -0.35], dtype=jnp.float32),
        p_al=jnp.full((4,), float(np.log(1.9)), dtype=jnp.float32),
        p_z0=jnp.array([0.82, 0.74, 0.64, 0.54], dtype=jnp.float32),
        p_zk=jnp.array([0.22, 0.18, 0.15, 0.12], dtype=jnp.float32),
        p_db=jnp.zeros((4,), dtype=jnp.float32),
    )
    return grid, params, bln_zk, vdcr_zk


@lru_cache(maxsize=1)
def _cached_frostz_batch_fn():
    grid, params, bln_zk_np, vdcr_zk_np = _build_unions_frostz_model()
    phi = grid.R
    bln_zk = jnp.asarray(bln_zk_np, dtype=jnp.float32)
    vdcr_zk = jnp.asarray(vdcr_zk_np, dtype=jnp.float32)
    vol_prior = GeometricVolumePrior(z_cap=0.10, gamma=2.0)

    @jax.jit
    def _eval_batch(f_b, e_b, ok_b, ref_m):
        wf, w, q, _ = prepare_photometry(f_b, e_b, ok_b, params)
        lnl = log_likelihood_zk(phi, wf, w, q)
        lnp_zk = lnl + log_prior_zk(grid, params, ref_m, prior="learnt", volume_prior=vol_prior)
        ln_unnorm_z = jax.scipy.special.logsumexp(lnp_zk, axis=2)
        ln_norm = jax.scipy.special.logsumexp(ln_unnorm_z + grid.lntw[None, :], axis=1, keepdims=True)
        ln_pz = ln_unnorm_z - ln_norm

        ln_w_zk = lnp_zk + grid.lntw[None, :, None] - ln_norm[:, :, None]
        w_zk = jnp.exp(jnp.clip(ln_w_zk, -80.0, 0.0))
        w_zk = w_zk / jnp.maximum(jnp.sum(w_zk, axis=(1, 2), keepdims=True), 1e-30)

        b_ln_mean = jnp.einsum("bzk,zk->b", w_zk, bln_zk)
        v_dcr_mean = jnp.einsum("bzk,zk->b", w_zk, vdcr_zk)
        chi2_min = -2.0 * jnp.max(lnl, axis=(1, 2))
        summ = posterior_summaries(ln_pz, grid.zg, jnp.exp(grid.lntw))
        return (
            ln_pz, summ["z50"], summ["z16"], summ["z84"], summ["odds"],
            summ["fail"], chi2_min, b_ln_mean, v_dcr_mean,
        )

    return _eval_batch, np.asarray(grid.zg, dtype=np.float64), np.asarray(jnp.exp(grid.lntw), dtype=np.float64)


def _run_frostz_core(
    flux_ujy: np.ndarray,
    err_ujy: np.ndarray,
    ok: np.ndarray,
    *,
    ref_mag_override: np.ndarray | None = None,
    seed: int = 0,
    tomo_bin_edges: tuple[float, ...] = UNIONS_TOMO_BIN_EDGES,
) -> dict[str, np.ndarray]:
    """Run cached vectorized JAX `frostz` posterior & exact joint-posterior `(B_LN, V_DCR)`."""
    eval_fn, zg_np, tw_np = _cached_frostz_batch_fn()
    m = flux_ujy.shape[0]
    bs = 1024

    if ref_mag_override is not None:
        ref_all = np.asarray(ref_mag_override, dtype=np.float32)
    else:
        # Pure-NumPy equivalent of frostz.reference_magnitude (avoids per-shape JAX recompile!)
        ref_all = np.full(m, 22.5, dtype=np.float32)
        found = np.zeros(m, dtype=bool)
        for b_idx in (2, 3, 1):
            use = (~found) & ok[:, b_idx] & np.isfinite(flux_ujy[:, b_idx]) & (flux_ujy[:, b_idx] > 0.0)
            ref_all[use] = (23.9 - 2.5 * np.log10(flux_ujy[use, b_idx])).astype(np.float32)
            found |= use

    z50 = np.full(m, np.nan, dtype=np.float32)
    z_mc = np.full(m, np.nan, dtype=np.float32)
    z_sig = np.full(m, np.nan, dtype=np.float32)
    odds = np.full(m, np.nan, dtype=np.float32)
    chi2_min = np.full(m, np.nan, dtype=np.float32)
    b_ln = np.full(m, np.nan, dtype=np.float32)
    v_dcr = np.full(m, np.nan, dtype=np.float32)
    chrom_valid = np.zeros(m, dtype=bool)
    nband = np.sum(ok, axis=1).astype(np.int8)
    rng = np.random.default_rng(seed)

    for st in range(0, m, bs):
        en = min(st + bs, m)
        n_act = en - st
        pad_n = bs - n_act

        def _pad(arr, val=0):
            if pad_n == 0:
                return jnp.asarray(arr[st:en])
            return jnp.asarray(np.pad(arr[st:en], [(0, pad_n)] + [(0, 0)] * (arr.ndim - 1), constant_values=val))

        ln_pz_b, z50_b, z16_b, z84_b, odds_b, fail_b, c2_b, bln_b, vdcr_b = [
            np.asarray(x)[:n_act]
            for x in eval_fn(
                _pad(flux_ujy.astype(np.float32), 0.0),
                _pad(err_ujy.astype(np.float32), 1.0),
                _pad(ok, False),
                _pad(ref_all, 22.5),
            )
        ]
        valid = (~fail_b) & (nband[st:en] >= 3) & np.isfinite(z50_b) & np.isfinite(bln_b)
        z50[st:en] = np.where(valid, z50_b, np.nan)
        z_sig[st:en] = np.where(valid, 0.5 * (z84_b - z16_b), np.nan)
        odds[st:en] = np.where(valid, odds_b, np.nan)
        chi2_min[st:en] = np.where(valid, c2_b, np.nan)
        b_ln[st:en] = np.where(valid, bln_b, np.nan)
        v_dcr[st:en] = np.where(valid, vdcr_b, np.nan)
        chrom_valid[st:en] = valid

        p_w = np.exp(ln_pz_b - np.max(ln_pz_b, axis=1, keepdims=True)) * tw_np[None, :]
        p_w /= np.maximum(np.sum(p_w, axis=1, keepdims=True), 1e-30)
        cdf = np.cumsum(p_w, axis=1)
        u_mc = rng.random(n_act)
        j_mc = np.clip(np.sum(cdf < u_mc[:, None], axis=1), 0, zg_np.size - 1)
        z_mc[st:en] = np.where(valid, zg_np[j_mc].astype(np.float32), np.nan)

    edges = np.asarray(tomo_bin_edges, dtype=np.float64)
    tomo_bin = np.full(m, -1, dtype=np.int16)
    in_b = chrom_valid & (z50 >= edges[0]) & (z50 < edges[-1])
    tomo_bin[in_b] = (np.searchsorted(edges, z50[in_b], side="right") - 1).astype(np.int16)
    return {
        "z_phot": z50, "z_mc": z_mc, "z_sigma": z_sig, "odds": odds,
        "chi2_min": chi2_min, "nband": nband, "b_ln": b_ln, "v_dcr": v_dcr,
        "chrom_valid": chrom_valid, "tomo_bin": tomo_bin,
    }


def run_stage4_frostz(
    tractor: Stage3Tractor,
    *,
    seed: int = 0,
    cfg: SelfContainedConfig = SelfContainedConfig(),
) -> Stage4Frostz:
    """Run Stage 4 native `frostz` photo-z & exact posterior chromatic `(B_LN, V_DCR)`."""
    m = len(tractor.object_id)
    if m == 0:
        e1 = np.empty(0, dtype=np.float32)
        return Stage4Frostz(
            object_id=tractor.object_id, z_phot=e1, z_mc=e1, z_sigma=e1, odds=e1,
            chi2_min=e1, nband=np.empty(0, dtype=np.int8), b_ln=e1, v_dcr=e1,
            chrom_valid=np.empty(0, dtype=bool), tomo_bin=np.empty(0, dtype=np.int16),
            z_phot_gaap=e1, tomo_bin_gaap=np.empty(0, dtype=np.int16),
        )

    # Pass unscaled Tractor fluxes & fixed-shape errors with GAaP r magnitude for the prior
    # (exact mathematical equivalent of FLUX_GAAP_r / FLUX_r scaling since likelihood uses ratios)
    ref_mag_gaap = None
    if cfg.gaap_scale_tractor:
        ref_mag_gaap = np.full(m, 22.5, dtype=np.float32)
        found = np.zeros(m, dtype=bool)
        for b_idx in (2, 3, 1):
            fg_b = tractor.flux_gaap[:, b_idx]
            use = (~found) & tractor.ok[:, b_idx] & np.isfinite(fg_b) & (fg_b > 0.0)
            ref_mag_gaap[use] = (23.9 - 2.5 * np.log10(fg_b[use])).astype(np.float32)
            found |= use

    res_t = _run_frostz_core(
        tractor.flux, tractor.fluxerr, tractor.ok,
        ref_mag_override=ref_mag_gaap, seed=seed, tomo_bin_edges=cfg.tomo_bin_edges,
    )
    res_g = _run_frostz_core(
        tractor.flux_gaap, tractor.fluxerr_gaap, tractor.ok,
        seed=seed + 17, tomo_bin_edges=cfg.tomo_bin_edges,
    )

    return Stage4Frostz(
        object_id=tractor.object_id,
        z_phot=res_t["z_phot"],
        z_mc=res_t["z_mc"],
        z_sigma=res_t["z_sigma"],
        odds=res_t["odds"],
        chi2_min=res_t["chi2_min"],
        nband=res_t["nband"],
        b_ln=res_t["b_ln"],
        v_dcr=res_t["v_dcr"],
        chrom_valid=res_t["chrom_valid"],
        tomo_bin=res_t["tomo_bin"],
        z_phot_gaap=res_g["z_phot"],
        tomo_bin_gaap=res_g["tomo_bin"],
    )


# ---------------------------------------------------------------------------
# Stage 5: Exact GalSim/ngmix-Parity Chromatic GPU Metacalibration + Gauss LM
# ---------------------------------------------------------------------------


def _apply_uberseg(
    wht_cut: np.ndarray,
    seg_cut: np.ndarray,
    target_label: int,
) -> np.ndarray:
    """Exact ShapePipe UberSeg weighting: zero pixels closer to any other object footprint."""
    is_target = seg_cut == int(target_label)
    is_other = (seg_cut > 0) & (~is_target)
    if not np.any(is_other):
        return wht_cut
    if not np.any(is_target):
        return np.where(is_other, 0.0, wht_cut)
    d_targ = distance_transform_edt(~is_target)
    d_other = distance_transform_edt(~is_other)
    keep = (~is_other) & (d_targ <= d_other)
    return np.where(keep, wht_cut, 0.0).astype(np.float32)


def _shear_mats_5(step: float) -> np.ndarray:
    shears = [(0.0, 0.0), (+step, 0.0), (-step, 0.0), (0.0, +step), (0.0, -step)]
    mats = np.empty((5, 2, 2), dtype=np.float64)
    for i, (g1, g2) in enumerate(shears):
        fac = 1.0 / math.sqrt(1.0 - g1 * g1 - g2 * g2)
        mats[i] = fac * np.array([[1.0 + g1, g2], [g2, 1.0 - g1]])
    return mats


def _ring_mask_and_index_np(npad: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact GalSim SBInterpolatedImage::calculateMaxK checked-point ring set."""
    no2 = npad // 2
    mask = np.zeros((npad, npad), dtype=bool)
    ring = np.zeros((npad, npad), dtype=np.int32)
    for ix in range(no2 + 1):
        for iy in range(ix + 1):
            pts = [(iy, -ix)]
            if iy != ix and ix != no2:
                pts.append((iy, ix))
            if iy > 0:
                pts.append((ix, -iy))
            if ix > 0 and iy != no2:
                pts.append((ix, iy))
            for kx, ky in pts:
                mask[ky % npad, kx % npad] = True
                ring[ky % npad, kx % npad] = ix
    return mask, ring


def _quintic_weights_6(f: jax.Array):
    """Exact branchless GalSim Quintic degree-5 Horner weights for 6 stencil offsets."""
    u = 1.0 - f
    w0 = f * (1.0 / 12.0 + f * (1.0 / 12.0 + f * (-7.0 / 8.0 + f * (7.0 / 6.0 - (11.0 / 24.0) * f))))
    w1 = f * (-2.0 / 3.0 + f * (1.0 / 24.0 + f * (33.0 / 8.0 + f * (-139.0 / 24.0 + (55.0 / 24.0) * f))))
    w2 = 1.0 + f * f * f * (-95.0 / 12.0 + f * (23.0 / 2.0 - (55.0 / 12.0) * f))
    w3 = 1.0 + u * u * u * (-95.0 / 12.0 + u * (23.0 / 2.0 - (55.0 / 12.0) * u))
    w4 = u * (-2.0 / 3.0 + u * (1.0 / 24.0 + u * (33.0 / 8.0 + u * (-139.0 / 24.0 + (55.0 / 24.0) * u))))
    w5 = u * (1.0 / 12.0 + u * (1.0 / 12.0 + u * (-7.0 / 8.0 + u * (7.0 / 6.0 - (11.0 / 24.0) * u))))
    return (w0, w1, w2, w3, w4, w5)


def _build_ktable_rolled(stamp: jax.Array, npad: int) -> jax.Array:
    """Build smooth strictly 2pi-periodic `(npad, npad)` complex k-table via integer roll(-n//2)."""
    n = stamp.shape[0]
    r = n // 2
    pad = jnp.zeros((npad, npad), dtype=jnp.float64).at[:n, :n].set(stamp.astype(jnp.float64))
    pad = jnp.roll(pad, (-r, -r), axis=(0, 1))
    half = jnp.fft.rfft2(pad)
    neg_y = (-jnp.arange(npad)) % npad
    mirror_x = jnp.arange(npad // 2 - 1, 0, -1)
    right = jnp.conj(half[neg_y[:, None], mirror_x[None, :]])
    return jnp.concatenate([half, right], axis=1)


def _pad_ktable_cyclic6(tab: jax.Array) -> jax.Array:
    p = jnp.concatenate([tab, tab[:6, :]], axis=0)
    return jnp.concatenate([p, p[:, :6]], axis=1)


def _quintic_gather_2d_padded(tab_pad: jax.Array, kx: jax.Array, ky: jax.Array, npad: int) -> jax.Array:
    """Fused 6x6 separable GalSim Quintic k-table gather via register-local `dynamic_slice(6, 6)`."""
    dk = jnp.asarray(2.0 * np.pi / npad, dtype=kx.dtype)

    def _one_pt(x, y):
        fx = x / dk
        fy = y / dk
        j0x = jnp.floor(fx)
        j0y = jnp.floor(fy)
        wx = jnp.stack(_quintic_weights_6(fx - j0x))
        wy = jnp.stack(_quintic_weights_6(fy - j0y))
        jx = (j0x.astype(jnp.int32) - 2) % npad
        jy = (j0y.astype(jnp.int32) - 2) % npad
        patch = jax.lax.dynamic_slice(tab_pad, (jy, jx), (6, 6))
        return jnp.sum((patch @ wx) * wy)

    return jax.vmap(_one_pt)(kx.ravel(), ky.ravel()).reshape(kx.shape)


def _maxk_scan_jax(
    tab: jax.Array,
    flux: jax.Array,
    npad: int,
    ring_mask: jax.Array,
    ring_idx: jax.Array,
) -> jax.Array:
    no2 = npad // 2
    dk = 2.0 * np.pi / npad
    thresh2 = (1.0e-3 * jnp.maximum(jnp.abs(flux), 1e-12)) ** 2
    hits = ((tab.real * tab.real + tab.imag * tab.imag) > thresh2) & ring_mask
    ring_hits = jnp.zeros(no2 + 1, dtype=jnp.int32).at[ring_idx].add(hits.astype(jnp.int32)) > 0

    max_ix = min(int(np.ceil(_LANCZOS15_KRANGE_PIX / dk)), no2)
    h = ring_hits[: max_ix + 1]
    empty = (~h).astype(jnp.int32)
    csum = jnp.concatenate([jnp.zeros(1, dtype=jnp.int32), jnp.cumsum(empty)])
    idx = jnp.arange(max_ix + 1, dtype=jnp.int32)
    win_start = jnp.maximum(idx - 4, 0)
    run5 = (idx >= 4) & ((csum[idx + 1] - csum[win_start]) == 5)
    stopped = jnp.cumsum(run5.astype(jnp.int32)) > 0
    valid_hit = h & (~stopped)
    maxk_ix = jnp.max(jnp.where(valid_hit, idx, 0))
    return (maxk_ix.astype(jnp.float64) + 1.0) * dk


def _trapz_weights_jax(theta: jax.Array, ibin: jax.Array, nb: int) -> jax.Array:
    th = theta.ravel()
    ib = ibin.ravel()
    m = th.size
    two_pi = 2.0 * np.pi
    key = ib.astype(jnp.float64) * 10.0 + (th + np.pi) / two_pi + 0.1
    order = jnp.argsort(key)
    ib_s = ib[order]
    a = th[order]
    idx = jnp.arange(m, dtype=jnp.int32)
    is_start = jnp.concatenate([jnp.array([True]), ib_s[1:] != ib_s[:-1]])
    is_end = jnp.concatenate([ib_s[:-1] != ib_s[1:], jnp.array([True])])
    first_idx = jax.lax.associative_scan(jnp.maximum, jnp.where(is_start, idx, 0))
    last_idx = jax.lax.associative_scan(jnp.minimum, jnp.where(is_end, idx, m - 1), reverse=True)
    a_next = jnp.where(is_end, a[first_idx] + two_pi, jnp.roll(a, -1))
    gap = a_next - a
    gap_prev = jnp.where(is_start, gap[last_idx], jnp.roll(gap, 1))
    cell = 0.5 * (gap + gap_prev)
    bin_sum = jax.ops.segment_sum(cell, ib_s, num_segments=nb)
    bin_cnt = jax.ops.segment_sum(jnp.ones(m, dtype=jnp.int32), ib_s, num_segments=nb)
    cnt_per = bin_cnt[ib_s]
    sum_per = bin_sum[ib_s]
    w_s = jnp.where(
        cnt_per <= 2,
        1.0 / jnp.maximum(cnt_per.astype(jnp.float64), 1.0),
        cell / jnp.maximum(sum_per, 1e-30),
    )
    return jnp.zeros(m, dtype=jnp.float64).at[order].set(w_s).reshape(theta.shape)


def _fusion_filters_jax(
    pts_half: jax.Array,
    pts_rot_half: jax.Array,
    pixel_scale: float,
    npix: int,
    ktol: float = 1.0e-4,
) -> tuple[jax.Array, jax.Array]:
    """Exact Erin Sheldon FusionFilter `H_t (5, npix, npix//2+1)` & `noise_var_factor`."""
    neg_y = (-jnp.arange(npix)) % npix
    mirror_x = jnp.arange(npix // 2 - 1, 0, -1)
    pts = jnp.concatenate([pts_half, pts_half[..., neg_y[:, None], mirror_x[None, :]]], axis=-1)

    k1 = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(npix) / pixel_scale, dtype=jnp.float64)
    kxg, kyg = jnp.meshgrid(k1, k1)
    kmag = jnp.hypot(kxg, kyg)
    theta = jnp.arctan2(kyg, kxg)
    dk = 2.0 * np.pi / (npix * pixel_scale)
    nb = int(np.ceil(npix * np.sqrt(2.0) * 0.65)) + 8
    ibin = jnp.clip(jnp.rint(kmag / dk).astype(jnp.int32), 0, nb - 1)
    kprof = jnp.arange(nb, dtype=jnp.float64) * dk

    wgrid = _trapz_weights_jax(theta, ibin, nb)
    ib_flat = ibin.ravel()
    w_flat = wgrid.ravel()

    def az_avg(x_2d):
        return jax.ops.segment_sum(w_flat * x_2d.ravel(), ib_flat, num_segments=nb)

    cos2, sin2 = jnp.cos(2.0 * theta), jnp.sin(2.0 * theta)
    cos6, sin6 = jnp.cos(6.0 * theta), jnp.sin(6.0 * theta)
    means = jax.vmap(az_avg)(pts)
    c2 = jax.vmap(lambda p: az_avg(p * cos2))(pts)
    s2 = jax.vmap(lambda p: az_avg(p * sin2))(pts)
    c6 = jax.vmap(lambda p: az_avg(p * cos6))(pts)
    s6 = jax.vmap(lambda p: az_avg(p * sin6))(pts)

    common_mean = jnp.max(means, axis=0)
    common_amp2 = jnp.max(2.0 * jnp.hypot(c2, s2), axis=0)
    common_amp6 = jnp.max(2.0 * jnp.hypot(c6, s6), axis=0)

    nhalf = npix // 2 + 1
    kmag_h = kmag[:, :nhalf]
    cos2_h, sin2_h = cos2[:, :nhalf], sin2[:, :nhalf]
    cos6_h, sin6_h = cos6[:, :nhalf], sin6[:, :nhalf]

    def build_one(m_t, c2_t, s2_t, c6_t, s6_t, pt_rot_h):
        eps = ktol * jnp.max(pt_rot_h)
        taper = pt_rot_h / (pt_rot_h + eps)
        padd = jnp.interp(kmag_h, kprof, common_mean - m_t)
        padd = padd + (
            jnp.interp(kmag_h, kprof, common_amp2)
            - 2.0 * jnp.interp(kmag_h, kprof, c2_t) * cos2_h
            - 2.0 * jnp.interp(kmag_h, kprof, s2_t) * sin2_h
        )
        padd = padd + (
            jnp.interp(kmag_h, kprof, common_amp6)
            - 2.0 * jnp.interp(kmag_h, kprof, c6_t) * cos6_h
            - 2.0 * jnp.interp(kmag_h, kprof, s6_t) * sin6_h
        )
        padd = jnp.clip(padd, 0.0, None)
        hraw = jnp.sqrt(jnp.where(pt_rot_h > 0.0, padd / jnp.maximum(pt_rot_h, 1e-300), 0.0))
        return jnp.minimum(hraw, 1.0) * taper

    hfilt_half = jax.vmap(build_one)(means, c2, s2, c6, s6, pts_rot_half)
    col_mult = jnp.full((nhalf,), 2.0, dtype=jnp.float64).at[0].set(1.0).at[-1].set(1.0)
    v_plain = jnp.sum(pts_half[0] * col_mult[None, :]) / (npix * npix)
    v_added = jnp.sum((hfilt_half[0] ** 2) * pts_rot_half[0] * col_mult[None, :]) / (npix * npix)
    nvf = 1.0 + v_added / jnp.maximum(v_plain, 1e-300)
    return hfilt_half, nvf


def _gprior_ba_resid_and_jac(g1: jax.Array, g2: jax.Array, sigma_g: float):
    """Exact C^infinity-smooth ngmix GPriorBA(sigma_g) residual & Jacobian."""
    gsq = g1 * g1 + g2 * g2
    inv_sig2 = 1.0 / (sigma_g * sigma_g)
    small = gsq < 1e-6
    x_safe = jnp.where(small, 0.5, jnp.minimum(gsq, 0.999999))
    ratio = jnp.where(
        small,
        1.0 + gsq * (0.5 + gsq * (1.0 / 3.0 + 0.25 * gsq)),
        -jnp.log1p(-x_safe) / x_safe,
    )
    dratio_dx = jnp.where(
        small,
        0.5 + gsq * (2.0 / 3.0 + gsq * 0.75),
        (1.0 / (1.0 - x_safe) + jnp.log1p(-x_safe) / x_safe) / x_safe,
    )
    alpha = inv_sig2 + 4.0 * ratio
    dalpha = 4.0 * dratio_dx
    s = jnp.sqrt(alpha)
    ds = dalpha / (2.0 * s)
    return (
        s * g1,
        s * g2,
        s + 2.0 * g1 * g1 * ds,
        2.0 * g1 * g2 * ds,
        2.0 * g1 * g2 * ds,
        s + 2.0 * g2 * g2 * ds,
    )


def _make_stage5_mcal_solver(
    stamp_size: int,
    psf_size: int,
    npad: int,
    npix: int,
    pixel_scale: float,
    step: float,
    mcal_mode: Literal["nosym", "fusion", "fixnoise"],
    max_iter: int,
):
    """Build exact GalSim/ngmix-parity 5-view Metacal + active-lane Gauss LM GPU solver."""
    n = int(stamp_size)
    p = int(psf_size)
    lo = (npix - n) // 2
    cen = 0.5 * (n - 1)
    frac_img = cen - (n // 2)
    frac_psf = 0.5 * (p - 1) - (p // 2)

    ring_mask_np, ring_idx_np = _ring_mask_and_index_np(npad)
    ring_mask = jnp.asarray(ring_mask_np)
    ring_idx = jnp.asarray(ring_idx_np)
    shear_mats = jnp.asarray(_shear_mats_5(step), dtype=jnp.float64)

    ky_1d = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(npix), dtype=jnp.float64)
    kx_1d = jnp.asarray(2.0 * np.pi * np.fft.rfftfreq(npix), dtype=jnp.float64)
    kxg, kyg = jnp.meshgrid(kx_1d, ky_1d)
    k_sky2 = (kxg * kxg + kyg * kyg) / (pixel_scale * pixel_scale)

    cen_shift = lo + cen
    ramp = jnp.exp(-1j * (kxg + kyg) * cen_shift)

    # Sky coords on (N, N) stamp: u along col (x), v along row (y)
    grid_1d = (jnp.arange(n, dtype=jnp.float64) - cen) * pixel_scale
    vg, ug = jnp.meshgrid(grid_1d, grid_1d, indexing="ij")
    area = float(pixel_scale * pixel_scale)
    cen_sigma = float(pixel_scale)
    g_sigma = 0.4

    # Precompute sheared k-grids for all 5 views (J = scale * I -> J^T S J^{-T} = S)
    def _coords_for_mat(A):
        return A[0, 0] * kxg + A[0, 1] * kyg, A[1, 0] * kxg + A[1, 1] * kyg

    kx_A, ky_A = jax.vmap(_coords_for_mat)(shear_mats)  # (5, npix, nhalf)
    arg2_A = kx_A * kx_A + ky_A * ky_A
    # Exact sub-pixel centering phase difference between (N, N) image and (P, P) PSF
    ph_A = jnp.exp(1j * (kx_A + ky_A) * (frac_img - frac_psf))

    # Rotated noise pass grids for FusionFilter
    R90 = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    kx_pN, ky_pN = jax.vmap(lambda S: _coords_for_mat(S @ R90))(shear_mats)
    kx_iN, ky_iN = jax.vmap(lambda S: _coords_for_mat(R90.T @ S @ R90))(shear_mats)
    arg2_N = kx_pN * kx_pN + ky_pN * ky_pN
    ph_N = jnp.exp(1j * ((kx_iN + ky_iN) * frac_img - (kx_pN + ky_pN) * frac_psf))

    dk_pad = 2.0 * np.pi / npad
    max_ix_delta = min(int(np.ceil(_LANCZOS15_KRANGE_PIX / dk_pad)), npad // 2)
    delta_kcut_base = (max_ix_delta + 1.0) * dk_pad

    # PSF adaptive moments coordinates
    p_grid = (jnp.arange(p, dtype=jnp.float64) - 0.5 * (p - 1)) * pixel_scale
    vp, up = jnp.meshgrid(p_grid, p_grid, indexing="ij")

    def _admom_psf(psf_st):
        T0 = 4.0 * area
        init_state = (
            jnp.int32(0), jnp.float64(0.0), jnp.float64(0.0),
            jnp.float64(0.5 * T0), jnp.float64(0.0), jnp.float64(0.5 * T0),
            jnp.float64(np.nan), jnp.float64(np.nan), jnp.float64(np.nan),
            jnp.bool_(False), jnp.bool_(False),
        )

        def cond_fn(st):
            return (st[0] < 60) & (~st[9]) & (~st[10])

        def body_fn(st):
            it, v0, u0, irr, irc, icc, e1_o, e2_o, T_o, _, _ = st
            det = irr * icc - irc * irc
            bad_det = det <= 1e-200
            idet = jnp.where(bad_det, 0.0, 1.0 / jnp.maximum(det, 1e-200))
            drr, drc, dcc = irr * idet, irc * idet, icc * idet
            dv, du = vp - v0, up - u0
            chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
            wd = jnp.where((chi2 >= 0.0) & (chi2 < 100.0), jnp.exp(-0.5 * chi2), 0.0) * psf_st
            wsum = jnp.sum(wd)
            bad_f1 = wsum <= 0.0
            vn = jnp.where(bad_f1, v0, jnp.sum(wd * vp) / jnp.maximum(wsum, 1e-300))
            un = jnp.where(bad_f1, u0, jnp.sum(wd * up) / jnp.maximum(wsum, 1e-300))

            dv2, du2 = vp - vn, up - un
            chi2_2 = dcc * dv2 * dv2 + drr * du2 * du2 - 2.0 * drc * dv2 * du2
            wd2 = jnp.where((chi2_2 >= 0.0) & (chi2_2 < 100.0), jnp.exp(-0.5 * chi2_2), 0.0) * psf_st
            fsum = jnp.sum(wd2)
            bad_f2 = fsum <= 0.0
            finv = 1.0 / jnp.maximum(fsum, 1e-300)
            m1 = jnp.sum(wd2 * (du2 * du2 - dv2 * dv2)) * finv
            m2 = jnp.sum(wd2 * (2.0 * dv2 * du2)) * finv
            Tm = jnp.sum(wd2 * (du2 * du2 + dv2 * dv2)) * finv
            Irr, Icc, Irc = 0.5 * (Tm - m1), 0.5 * (Tm + m1), 0.5 * m2
            bad_T = Tm <= 0.0
            e1 = (Icc - Irr) / jnp.maximum(Tm, 1e-300)
            e2 = 2.0 * Irc / jnp.maximum(Tm, 1e-300)
            conv = (
                (jnp.abs(e1 - e1_o) < 1e-5)
                & (jnp.abs(e2 - e2_o) < 1e-5)
                & (jnp.abs(Tm / jnp.where(jnp.isfinite(T_o), T_o, 1.0) - 1.0) < 1e-5)
            )
            detm = Irr * Icc - Irc * Irc
            bad_dm = detm <= 1e-200
            idetm = 1.0 / jnp.maximum(detm, 1e-200)
            Nrr, Ncc, Nrc = Icc * idetm - icc * idet, Irr * idetm - irr * idet, -Irc * idetm + irc * idet
            detn = Nrr * Ncc - Nrc * Nrc
            bad_dn = detn <= 1e-200
            idetn = 1.0 / jnp.maximum(detn, 1e-200)
            irr_n = jnp.where(conv, irr, Ncc * idetn)
            icc_n = jnp.where(conv, icc, Nrr * idetn)
            irc_n = jnp.where(conv, irc, -Nrc * idetn)
            failed = bad_det | bad_f1 | bad_f2 | bad_T | ((~conv) & (bad_dm | bad_dn))
            return (it + 1, vn, un, irr_n, irc_n, icc_n, e1, e2, Tm, conv & (~failed), failed)

        _, _, _, irr, irc, icc, _, _, _, conv, failed = jax.lax.while_loop(cond_fn, body_fn, init_state)
        ok = conv & (~failed)
        T_p = jnp.where(ok & (irr + icc > 0.0), irr + icc, 4.0 * area)
        e1 = jnp.where(ok, (icc - irr) / jnp.maximum(T_p, 1e-300), 0.0)
        e2 = jnp.where(ok, 2.0 * irc / jnp.maximum(T_p, 1e-300), 0.0)
        # Reduced shear g1, g2 from distortion e1, e2
        det_e = jnp.maximum(1.0 - e1 * e1 - e2 * e2, 1e-6)
        fac_g = 1.0 / (1.0 + jnp.sqrt(det_e))
        g1_p, g2_p = e1 * fac_g, e2 * fac_g
        e_mag = jnp.hypot(e1, e2)
        dil = jnp.minimum(1.0 + 2.0 * (jnp.sqrt(1.0 + e_mag) - 1.0), 1.1)
        sig_t = jnp.sqrt(0.5 * T_p * dil) * (1.0 + 2.0 * step)
        return T_p, g1_p, g2_p, sig_t

    def _mcal_5views_one(img, noi, psf_st, sig_t):
        psf_flux = jnp.sum(psf_st)
        that = psf_flux * jnp.exp(-0.5 * (sig_t * sig_t) * k_sky2)
        gauss_kcut2 = 2.0 * np.log(1.0e5) / jnp.maximum(sig_t * sig_t, 1e-30)
        gmask = k_sky2 <= gauss_kcut2
        tr = that * ramp

        t_psf = _build_ktable_rolled(psf_st, npad)
        t_psf_pad = _pad_ktable_cyclic6(t_psf)
        psf_maxk_pix = _maxk_scan_jax(t_psf, psf_flux, npad, ring_mask, ring_idx)
        pk2 = psf_maxk_pix * psf_maxk_pix
        dc2 = jnp.minimum(delta_kcut_base, psf_maxk_pix) ** 2

        def _psf_fac_A(kx_t, ky_t, a2_t, ph_t):
            den = _quintic_gather_2d_padded(t_psf_pad, kx_t, ky_t, npad)
            den_s = jnp.where(jnp.abs(den) > 1e-30, den, 1.0 + 0.0j)
            fA = tr * ph_t * gmask / den_s
            return jnp.where((a2_t <= pk2) & (jnp.abs(den) > 1e-30), fA, 0.0 + 0.0j)

        fA64 = jax.vmap(_psf_fac_A)(kx_A, ky_A, arg2_A, ph_A)

        t_img = _build_ktable_rolled(img, npad)
        t_img_pad = _pad_ktable_cyclic6(t_img)
        kcut_img2 = jnp.minimum(_maxk_scan_jax(t_img, jnp.sum(img), npad, ring_mask, ring_idx), psf_maxk_pix) ** 2
        gA = jax.vmap(lambda kx_t, ky_t: _quintic_gather_2d_padded(t_img_pad, kx_t, ky_t, npad))(kx_A, ky_A)
        khs_gal = gA * fA64 * (arg2_A <= kcut_img2)

        if mcal_mode == "nosym":
            ims = jnp.fft.irfft2(khs_gal, s=(npix, npix), axes=(-2, -1))[:, lo : lo + n, lo : lo + n]
            return ims, jnp.float64(1.0)

        if mcal_mode == "fixnoise":
            noi_rot = jnp.rot90(noi, k=1)
            t_noi = _build_ktable_rolled(noi_rot, npad)
            t_noi_pad = _pad_ktable_cyclic6(t_noi)
            kcut_n2 = jnp.minimum(_maxk_scan_jax(t_noi, jnp.sum(noi_rot), npad, ring_mask, ring_idx), psf_maxk_pix) ** 2
            gN = jax.vmap(lambda kx_t, ky_t: _quintic_gather_2d_padded(t_noi_pad, kx_t, ky_t, npad))(kx_A, ky_A)
            khs_noi = gN * fA64 * (arg2_A <= kcut_n2)
            im_gal = jnp.fft.irfft2(khs_gal, s=(npix, npix), axes=(-2, -1))[:, lo : lo + n, lo : lo + n]
            im_noi = jnp.fft.irfft2(khs_noi, s=(npix, npix), axes=(-2, -1))[:, lo : lo + n, lo : lo + n]
            return im_gal + jnp.rot90(im_noi, k=3, axes=(-2, -1)), jnp.float64(2.0)

        # FusionFilter (exact Erin Sheldon / ShapePipe v2.1.0 noise symmetrization)
        def _psf_fac_N(kx_t, ky_t, a2_t, ph_t):
            den = _quintic_gather_2d_padded(t_psf_pad, kx_t, ky_t, npad)
            den_s = jnp.where(jnp.abs(den) > 1e-30, den, 1.0 + 0.0j)
            fN = tr * ph_t * gmask / den_s
            return jnp.where((a2_t <= pk2) & (jnp.abs(den) > 1e-30), fN, 0.0 + 0.0j)

        fN64 = jax.vmap(_psf_fac_N)(kx_pN, ky_pN, arg2_N, ph_N)
        pts_half = (jnp.abs(fA64) ** 2) * (arg2_A <= dc2)
        pts_rot_half = (jnp.abs(fN64) ** 2) * (arg2_N <= dc2)
        hfilt_half, nvf = _fusion_filters_jax(pts_half, pts_rot_half, pixel_scale, npix)

        t_noi = _build_ktable_rolled(noi, npad)
        t_noi_pad = _pad_ktable_cyclic6(t_noi)
        kcut_n2 = jnp.minimum(_maxk_scan_jax(t_noi, jnp.sum(noi), npad, ring_mask, ring_idx), psf_maxk_pix) ** 2
        gN = jax.vmap(lambda kx_t, ky_t: _quintic_gather_2d_padded(t_noi_pad, kx_t, ky_t, npad))(kx_iN, ky_iN)
        khs_tot = khs_gal + gN * (fN64 * hfilt_half) * (arg2_N <= kcut_n2)
        ims = jnp.fft.irfft2(khs_tot, s=(npix, npix), axes=(-2, -1))[:, lo : lo + n, lo : lo + n]
        return ims, nvf

    def _gauss_normal_eqs(pars, im, ierr, psf_var):
        cv, cu, g1, g2, T, flux = pars[0], pars[1], pars[2], pars[3], pars[4], pars[5]
        gsq = g1 * g1 + g2 * g2
        denom = 1.0 + gsq
        denom2 = denom * denom
        e1 = 2.0 * g1 / denom
        e2 = 2.0 * g2 / denom
        de1_dg1 = 2.0 * (1.0 - g1 * g1 + g2 * g2) / denom2
        de1_dg2 = -4.0 * g1 * g2 / denom2
        de2_dg2 = 2.0 * (1.0 + g1 * g1 - g2 * g2) / denom2

        irr = 0.5 * T * (1.0 - e1) + psf_var
        irc = 0.5 * T * e2
        icc = 0.5 * T * (1.0 + e1) + psf_var
        det = irr * icc - irc * irc
        valid = (det > 1e-12) & (irr + icc > 1e-12) & (gsq < 0.996) & (T >= -1.0) & (T <= 1e3) & (flux >= -100.0)
        det_s = jnp.maximum(det, 1e-12)
        idet = 1.0 / det_s
        drr, drc, dcc = irr * idet, irc * idet, icc * idet
        norm = area / (2.0 * np.pi * jnp.sqrt(det_s))

        dv, du = vg - cv, ug - cu
        chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
        phi = norm * jnp.exp(-0.5 * jnp.clip(chi2, 0.0, 200.0))
        mod = flux * phi
        r = (mod - im) * ierr

        mi = mod * ierr
        qv = dcc * dv - drc * du
        qu = drr * du - drc * dv
        j_cv = mi * qv
        j_cu = mi * qu
        j_irr = 0.5 * mi * (qv * qv - dcc)
        j_icc = 0.5 * mi * (qu * qu - drr)
        j_irc = mi * (qv * qu + drc)
        j_e1 = 0.5 * T * (j_icc - j_irr)
        j_e2 = 0.5 * T * j_irc
        j_g1 = j_e1 * de1_dg1 + j_e2 * de1_dg2
        j_g2 = j_e1 * de1_dg2 + j_e2 * de2_dg2
        j_T = 0.5 * (1.0 - e1) * j_irr + 0.5 * e2 * j_irc + 0.5 * (1.0 + e1) * j_icc
        j_F = phi * ierr

        J = jnp.stack([j_cv, j_cu, j_g1, j_g2, j_T, j_F], axis=0).reshape(6, -1)
        rf = r.reshape(-1)
        H = J @ J.T
        grad = J @ rf
        chi2_d = jnp.sum(rf * rf)
        s2n_num = jnp.sum(im * mod * ierr * ierr)
        s2n_den = jnp.sum(mod * mod * ierr * ierr)
        cost = 0.5 * chi2_d

        # Exact ngmix PriorSimpleSep: CenPrior(0, cen_sigma) + GPriorBA(0.4) (no T shrinkage!)
        ics2 = 1.0 / (cen_sigma * cen_sigma)
        H = H.at[0, 0].add(ics2).at[1, 1].add(ics2)
        grad = grad.at[0].add(cv * ics2).at[1].add(cu * ics2)
        cost = cost + 0.5 * (cv * cv + cu * cu) * ics2

        r1, r2, dr11, dr12, dr21, dr22 = _gprior_ba_resid_and_jac(g1, g2, g_sigma)
        Jg = jnp.array([[dr11, dr12], [dr21, dr22]], dtype=jnp.float64)
        rg = jnp.array([r1, r2], dtype=jnp.float64)
        H = H.at[2:4, 2:4].add(Jg.T @ Jg)
        grad = grad.at[2:4].add(Jg.T @ rg)
        cost = cost + 0.5 * (r1 * r1 + r2 * r2)
        return cost, H, grad, valid, chi2_d, s2n_num, s2n_den

    def _gauss_cost_only(pars, im, ierr, psf_var):
        cv, cu, g1, g2, T, flux = pars[0], pars[1], pars[2], pars[3], pars[4], pars[5]
        gsq = g1 * g1 + g2 * g2
        in_b = (gsq < 0.996) & (T >= -1.0) & (T <= 1e3) & (flux >= -100.0) & (flux <= 1e9) & jnp.all(jnp.isfinite(pars))
        denom = 1.0 + jnp.minimum(gsq, 0.999)
        e1, e2 = 2.0 * g1 / denom, 2.0 * g2 / denom
        irr = 0.5 * T * (1.0 - e1) + psf_var
        irc = 0.5 * T * e2
        icc = 0.5 * T * (1.0 + e1) + psf_var
        det = irr * icc - irc * irc
        valid = in_b & (det > 1e-12) & (irr + icc > 1e-12)
        det_s = jnp.maximum(det, 1e-12)
        idet = 1.0 / det_s
        drr, drc, dcc = irr * idet, irc * idet, icc * idet
        dv, du = vg - cv, ug - cu
        chi2 = dcc * dv * dv + drr * du * du - 2.0 * drc * dv * du
        mod = flux * (area / (2.0 * np.pi * jnp.sqrt(det_s))) * jnp.exp(-0.5 * jnp.clip(chi2, 0.0, 200.0))
        r = (mod - im) * ierr
        cost = 0.5 * jnp.sum(r * r) + 0.5 * (cv * cv + cu * cu) / (cen_sigma * cen_sigma)
        g2_s = jnp.minimum(gsq, 0.9999)
        cost = cost + 0.5 * (g2_s / (g_sigma * g_sigma) - 4.0 * jnp.log1p(-g2_s))
        return jnp.where(valid, cost, jnp.inf), valid

    def _lm_fit_batch(ims_m, wts_m, psf_vars_m, init_pars_m, n_iters_max):
        """Active-lane batched LM matching jax_ngmix/fitter_jax.py."""
        M = ims_m.shape[0]
        ierrs = jnp.sqrt(jnp.maximum(wts_m, 0.0))
        n_pix = jnp.sum(wts_m > 0.0, axis=(1, 2)).astype(jnp.float64)
        eye6 = jnp.eye(6, dtype=jnp.float64)[None, :, :]

        v_norm = jax.vmap(_gauss_normal_eqs)
        v_cost = jax.vmap(_gauss_cost_only)

        c0, H0, g0, v0, _, _, _ = v_norm(init_pars_m, ims_m, ierrs, psf_vars_m)
        lam0 = jnp.full((M,), 1e-3, dtype=jnp.float64)
        act0 = v0 & jnp.isfinite(c0)
        conv0 = jnp.zeros((M,), dtype=jnp.bool_)
        it0 = jnp.zeros((M,), dtype=jnp.int32)

        def cond_fn(st):
            return (st[0] < n_iters_max) & jnp.any(st[6])

        def body_fn(st):
            it, pars, cost, H, grad, lam, active, conv, lane_it = st
            diag_H = jnp.diagonal(H, axis1=-2, axis2=-1)
            A = H + (lam[:, None] * jnp.maximum(diag_H, 1e-6))[:, :, None] * eye6 + 1e-12 * eye6
            dp = jnp.linalg.solve(A, -grad[..., None])[..., 0]
            dp = jnp.where(jnp.all(jnp.isfinite(dp), axis=-1, keepdims=True), dp, 0.0)
            p_try = pars + dp
            c_try, v_try = v_cost(p_try, ims_m, ierrs, psf_vars_m)
            imp = active & v_try & (c_try < cost)
            nc, nH, ng, _, _, _, _ = v_norm(jnp.where(imp[:, None], p_try, pars), ims_m, ierrs, psf_vars_m)

            rel_df = jnp.abs(cost - c_try) / jnp.maximum(cost, 1e-12)
            rel_dx = jnp.linalg.norm(dp, axis=-1) / jnp.maximum(jnp.linalg.norm(pars, axis=-1), 1e-6)
            step_conv = imp & ((rel_df < 1e-8) | (rel_dx < 1e-8))
            lam_ex = active & (~imp) & (lam >= 1e9)

            next_p = jnp.where(imp[:, None], p_try, pars)
            next_c = jnp.where(imp, nc, cost)
            next_H = jnp.where(imp[:, None, None], nH, H)
            next_g = jnp.where(imp[:, None], ng, grad)
            next_lam = jnp.where(
                active,
                jnp.where(imp, jnp.maximum(lam * 0.3, 1e-10), jnp.minimum(lam * 5.0, 1e10)),
                lam,
            )
            next_conv = conv | step_conv | (lam_ex & (jnp.linalg.norm(grad, axis=-1) < 1e-2))
            next_act = active & (~next_conv) & (~lam_ex)
            return (it + 1, next_p, next_c, next_H, next_g, next_lam, next_act, next_conv, lane_it + active.astype(jnp.int32))

        _, pars, _, _, _, _, _, conv, lane_it = jax.lax.while_loop(
            cond_fn, body_fn, (jnp.int32(0), init_pars_m, c0, H0, g0, lam0, act0, conv0, it0)
        )
        _, H_ev, _, v_fin, chi2_d, s_num, s_den = v_norm(pars, ims_m, ierrs, psf_vars_m)
        dof = jnp.maximum(n_pix - 6.0, 1.0)
        s_sq = chi2_d / dof
        pcov = jnp.linalg.inv(H_ev + 1e-15 * eye6) * s_sq[:, None, None]
        diag_cov = jnp.diagonal(pcov, axis1=-2, axis2=-1)
        good_cov = jnp.all(jnp.isfinite(pcov), axis=(1, 2)) & jnp.all(diag_cov > 0.0, axis=1)
        ok = conv & v_fin & good_cov & (n_pix > 6.0)
        flags = jnp.where(ok, jnp.int32(0), jnp.int32(1))
        s2n = jnp.where(s_den > 0.0, s_num / jnp.sqrt(jnp.maximum(s_den, 1e-30)), 0.0)
        flux_err = jnp.sqrt(jnp.maximum(diag_cov[:, 5], 1e-30))
        snr_fe = pars[:, 5] / flux_err
        g_err = jnp.sqrt(jnp.maximum(0.5 * (diag_cov[:, 2] + diag_cov[:, 3]), 1e-12))
        return pars, s2n, snr_fe, g_err, s_sq, flags, lane_it

    @jax.jit
    def _run_batch(imgs, nois, psfs, whts, mit_homog):
        B = imgs.shape[0]
        # 1. Exact admom PSF moments & fitgauss target sigma (+ optional cross-tile homogenization)
        T_po, g1_po, g2_po, sig_loc = jax.vmap(_admom_psf)(psfs)
        sig_hom = jnp.maximum(sig_loc, jnp.float64(0.44))
        sig_t = (1.0 - mit_homog) * sig_loc + mit_homog * sig_hom

        # 2. Exact 5-view Metacal images + exact noise_var_factor
        ims_5, nvf = jax.vmap(_mcal_5views_one)(imgs, nois, psfs, sig_t)  # (B, 5, N, N), (B,)
        wt_mcal = whts / nvf[:, None, None]
        psf_var = sig_t * sig_t

        # 3. Linear PSF-template flux init on noshear
        def _init_flux(im, wt, pv):
            tpl = (area / (2.0 * np.pi * pv)) * jnp.exp(-0.5 * jnp.clip((ug * ug + vg * vg) / pv, 0.0, 200.0))
            return jnp.clip(jnp.sum(tpl * im * wt) / jnp.maximum(jnp.sum(tpl * tpl * wt), 1e-30), 1.0, 1e8)

        f0 = jax.vmap(_init_flux)(ims_5[:, 0], wt_mcal, psf_var)
        p0 = jnp.zeros((B, 6), dtype=jnp.float64).at[:, 4].set(0.30).at[:, 5].set(f0)

        # 4. Fit noshear first, then symmetrically warm-start {1p, 1m, 2p, 2m}
        p_ns, s2n_ns, snrfe_ns, gerr_ns, rc_ns, fl_ns, niter_ns = _lm_fit_batch(
            ims_5[:, 0], wt_mcal, psf_var, p0, max_iter
        )
        p_warm = jnp.where((fl_ns == 0)[:, None], p_ns, p0)
        ims_sh = ims_5[:, 1:].reshape(B * 4, n, n)
        wts_sh = jnp.repeat(wt_mcal, 4, axis=0)
        pvs_sh = jnp.repeat(psf_var, 4, axis=0)
        pw_sh = jnp.repeat(p_warm, 4, axis=0)
        p_sh, s2n_sh, snrfe_sh, _, _, fl_sh, _ = _lm_fit_batch(
            ims_sh, wts_sh, pvs_sh, pw_sh, min(max_iter, 45)
        )
        p_sh = p_sh.reshape(B, 4, 6)
        s2n_sh = s2n_sh.reshape(B, 4)
        snrfe_sh = snrfe_sh.reshape(B, 4)
        fl_sh = fl_sh.reshape(B, 4)

        p_all = jnp.concatenate([p_ns[:, None, :], p_sh], axis=1)
        s2n_all = jnp.concatenate([s2n_ns[:, None], s2n_sh], axis=1)
        snrfe_all = jnp.concatenate([snrfe_ns[:, None], snrfe_sh], axis=1)
        fl_all = jnp.concatenate([fl_ns[:, None], fl_sh], axis=1)
        return (
            p_all[:, :, 2:4],
            p_all[:, :, 4],
            s2n_all,
            snrfe_all,
            fl_all,
            niter_ns,
            gerr_ns,
            rc_ns,
            2.0 * psf_var,
            T_po,
            jnp.stack([g1_po, g2_po], axis=1),
        )

    return _run_batch


@lru_cache(maxsize=12)
def _cached_stage5_solver(
    stamp_size: int,
    psf_size: int,
    npad: int,
    npix: int,
    pixel_scale: float,
    step: float,
    mcal_mode: Literal["nosym", "fusion", "fixnoise"],
    max_iter: int,
):
    return _make_stage5_mcal_solver(
        stamp_size, psf_size, npad, npix, pixel_scale, step, mcal_mode, max_iter
    )


def _psf_fit_noise_field(
    x0: np.ndarray,
    y0: np.ndarray,
    var_g: float,
    seed: int,
    corr_px: float = 300.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spatially correlated finite-star PSF-fit estimation noise ``(dlnT, dg1, dg2)`` at `(x0, y0)`."""
    if var_g <= 0.0 or len(x0) == 0:
        z = np.zeros(len(x0), dtype=np.float64)
        return z, z, z
    rng = np.random.default_rng(seed + 8821)
    # Sum of 24 random Fourier modes at spatial scale ~corr_px (reproduces PSFEx interpolation noise)
    n_modes = 24
    k_mag = rng.uniform(0.5, 2.0, size=n_modes) * (2.0 * math.pi / corr_px)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_modes)
    kx, ky = k_mag * np.cos(ang), k_mag * np.sin(ang)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(3, n_modes))
    amp = rng.standard_normal((3, n_modes))
    arg = x0[:, None] * kx[None, :] + y0[:, None] * ky[None, :]
    fields = []
    for c in range(3):
        f = np.sum(amp[c : c + 1, :] * np.cos(arg + phase[c : c + 1, :]), axis=1)
        f /= max(float(np.std(f)), 1e-6)
        fields.append(f)
    sig_g = math.sqrt(float(var_g))
    return fields[0] * (2.0 * sig_g), fields[1] * sig_g, fields[2] * sig_g


def run_stage5_shapes(
    tile_img: MultibandTileImage,
    det: Stage2Detection,
    frostz: Stage4Frostz,
    *,
    cond: MultibandTileConditions | None = None,
    seed: int = 0,
    cfg: SelfContainedConfig = SelfContainedConfig(),
) -> Stage5Shapes:
    """Run Stage 5 chromatic GPU Metacalibration + UberSeg + `e_score` / `w_score`."""
    m = len(det.object_id)
    if m == 0:
        e1 = np.empty(0, dtype=np.float32)
        return Stage5Shapes(
            object_id=det.object_id, g=np.empty((0, 5, 2), dtype=np.float32),
            T=np.empty((0, 5), dtype=np.float32), s2n=np.empty((0, 5), dtype=np.float32),
            snr_flux_err=np.empty((0, 5), dtype=np.float32),
            T_psf_reconv=e1, T_psf_orig=e1, g_psf_orig=np.empty((0, 2), dtype=np.float32),
            R11=e1, R22=e1, R12=e1, R21=e1, mcal_flags=np.empty(0, dtype=np.int32),
            niter=np.empty(0, dtype=np.int16), e_score=e1, w_score=e1, weight_des=e1,
        )

    s = int(cfg.mcal_stamp_size)
    half = 0.5 * (s - 1)
    ix0 = np.rint(det.x0 - half).astype(np.int32)
    iy0 = np.rint(det.y0 - half).astype(np.int32)
    r_im = tile_img.images["r"]
    r_wt = tile_img.weights["r"]
    seg = det.segmap
    ny, nx = r_im.shape
    r_sig = float(tile_img.sky_rms["r"])

    # Tile-grid CRN Metacal noise plane matching sky correlation rho (locks noise across paired arms!)
    rho_sky = float(
        cond.correlated_noise_rho
        if cond is not None
        else tile_img.metadata.get("correlated_noise_rho", 0.0)
    )
    noise_tile = np.asarray(crn_sky_noise(seed + 505, ny, nx, r_sig, rho_sky), dtype=np.float64)

    imgs = np.zeros((m, s, s), dtype=np.float64)
    nois = np.zeros((m, s, s), dtype=np.float64)
    whts = np.zeros((m, s, s), dtype=np.float64)
    for i in range(m):
        y_s, x_s = int(iy0[i]), int(ix0[i])
        y_e, x_e = y_s + s, x_s + s
        sy0, sy1 = max(0, y_s), min(ny, y_e)
        sx0, sx1 = max(0, x_s), min(nx, x_e)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        dy0, dx0 = sy0 - y_s, sx0 - x_s
        sl_d = (slice(dy0, dy0 + (sy1 - sy0)), slice(dx0, dx0 + (sx1 - sx0)))
        sl_s = (slice(sy0, sy1), slice(sx0, sx1))
        imgs[i][sl_d] = r_im[sl_s]
        nois[i][sl_d] = noise_tile[sl_s]
        wt_c = r_wt[sl_s].copy()
        if cfg.use_uberseg:
            wt_c = _apply_uberseg(wt_c, seg[sl_s], int(det.number[i]))
        whts[i][sl_d] = wt_c

    base_psf = np.asarray(tile_img.psf_stamps["r"], dtype=np.float64)
    base_psf = base_psf / float(np.sum(base_psf))
    p_sz = base_psf.shape[0]

    # Combine Pair 1 (chromatic PSF shift scaled by mit_chromatic_psf) & Pair 2 (finite-star fit noise)
    chrom_scale = float(np.clip(cfg.mit_chromatic_psf, 0.0, 1.0)) if cfg.apply_chromatic_stage5 else 0.0
    dlnT = np.zeros(m, dtype=np.float64)
    dg1 = np.zeros(m, dtype=np.float64)
    dg2 = np.zeros(m, dtype=np.float64)

    if chrom_scale > 0.0:
        b_ln_use = np.where(frostz.chrom_valid, frostz.b_ln, 0.0)
        v_dcr_use = np.where(frostz.chrom_valid, frostz.v_dcr, CHROM_V_DCR_REF_ARCSEC2)
        c_dlnT, c_dg1, c_dg2 = compute_chromatic_psf_shifts(
            b_ln_use,
            v_dcr_use,
            T_psf_arcsec2=tile_img.psf_T_arcsec2["r"],
            zenith_deg=cond.zenith_deg if cond is not None else 28.0,
            parallactic_rad=cond.parallactic_rad if cond is not None else 0.45,
            x_fp_deg=cond.x_fp_deg if cond is not None else 0.15,
            y_fp_deg=cond.y_fp_deg if cond is not None else -0.10,
        )
        dlnT += chrom_scale * c_dlnT
        dg1 += chrom_scale * c_dg1
        dg2 += chrom_scale * c_dg2

    psf_fit_var = float(cond.psf_fit_noise_var) if cond is not None else float(tile_img.metadata.get("psf_fit_noise_var", 0.0))
    split_rem = 1.0 - float(np.clip(cfg.mit_star_split, 0.0, 1.0))
    if psf_fit_var > 0.0 and split_rem > 0.0:
        n_dlnT, n_dg1, n_dg2 = _psf_fit_noise_field(det.x0, det.y0, psf_fit_var, seed=seed)
        dlnT += split_rem * n_dlnT
        dg1 += split_rem * n_dg1
        dg2 += split_rem * n_dg2

    if np.any(dlnT != 0.0) or np.any(dg1 != 0.0) or np.any(dg2 != 0.0):
        psfs_all = np.asarray(apply_chromatic_psf_shift(base_psf, dlnT, dg1, dg2, dtype=jnp.float64))
    else:
        psfs_all = np.broadcast_to(base_psf[None, :, :], (m, p_sz, p_sz)).copy()

    # Map mit_fixnoise in [0, 1] -> exact Metacal noise symmetrization mode
    mf = float(np.clip(cfg.mit_fixnoise, 0.0, 1.0))
    if mf < 0.25:
        mcal_mode: Literal["nosym", "fusion", "fixnoise"] = "nosym"
    elif mf < 0.75:
        mcal_mode = "fusion"
    else:
        mcal_mode = "fixnoise"

    solver = _cached_stage5_solver(
        s, p_sz, int(cfg.mcal_npad), int(cfg.mcal_fft_size),
        float(tile_img.pixel_scale), float(cfg.mcal_step), mcal_mode, int(cfg.mcal_max_iter),
    )
    bs = int(cfg.mcal_batch_size)
    mit_homog_j = jnp.float64(np.clip(cfg.mit_homog_psf, 0.0, 1.0))

    g_out = np.zeros((m, 5, 2), dtype=np.float32)
    T_out = np.zeros((m, 5), dtype=np.float32)
    s2n_out = np.zeros((m, 5), dtype=np.float32)
    snrfe_out = np.zeros((m, 5), dtype=np.float32)
    mcal_fl = np.zeros(m, dtype=np.int32)
    niter_out = np.zeros(m, dtype=np.int16)
    eerr_out = np.full(m, np.nan, dtype=np.float32)
    rc_out = np.full(m, np.nan, dtype=np.float32)
    T_rec_out = np.zeros(m, dtype=np.float32)
    T_ori_out = np.zeros(m, dtype=np.float32)
    g_ori_out = np.zeros((m, 2), dtype=np.float32)

    for st in range(0, m, bs):
        en = min(st + bs, m)
        n_act = en - st
        pad_n = bs - n_act

        def _pad(arr):
            if pad_n == 0:
                return jnp.asarray(arr[st:en])
            return jnp.asarray(np.pad(arr[st:en], [(0, pad_n)] + [(0, 0)] * (arr.ndim - 1), mode="edge"))

        res = solver(_pad(imgs), _pad(nois), _pad(psfs_all), _pad(whts), mit_homog_j)
        gb, Tb, s2nb, snrfeb, flb, nitb, eeb, rcb, Trecb, Torib, gorib = [np.asarray(x)[:n_act] for x in res]
        g_out[st:en] = gb.astype(np.float32)
        T_out[st:en] = Tb.astype(np.float32)
        s2n_out[st:en] = s2nb.astype(np.float32)
        snrfe_out[st:en] = snrfeb.astype(np.float32)
        mcal_fl[st:en] = np.any(flb != 0, axis=1).astype(np.int32)
        niter_out[st:en] = np.clip(nitb, 0, 32767).astype(np.int16)
        eerr_out[st:en] = eeb.astype(np.float32)
        rc_out[st:en] = rcb.astype(np.float32)
        T_rec_out[st:en] = Trecb.astype(np.float32)
        T_ori_out[st:en] = Torib.astype(np.float32)
        g_ori_out[st:en] = gorib.astype(np.float32)

    dg = 2.0 * float(cfg.mcal_step)
    R11 = ((g_out[:, 1, 0] - g_out[:, 2, 0]) / dg).astype(np.float32)
    R21 = ((g_out[:, 1, 1] - g_out[:, 2, 1]) / dg).astype(np.float32)
    R12 = ((g_out[:, 3, 0] - g_out[:, 4, 0]) / dg).astype(np.float32)
    R22 = ((g_out[:, 3, 1] - g_out[:, 4, 1]) / dg).astype(np.float32)

    t_spread = np.std(T_out, axis=1) / np.maximum(np.abs(T_out[:, 0]), 0.05)
    niter_pen = np.clip((niter_out.astype(np.float32) - 50.0) / 50.0, 0.0, 2.0)
    e_score = np.where(
        (mcal_fl == 0) & np.isfinite(rc_out),
        np.exp(-0.5 * np.maximum(rc_out - 1.0, 0.0) ** 2 - 2.0 * t_spread ** 2 - 0.5 * niter_pen ** 2),
        0.0,
    ).astype(np.float32)
    weight_des = np.where(
        (mcal_fl == 0) & np.isfinite(eerr_out),
        1.0 / (0.26 ** 2 + np.maximum(eerr_out, 0.0) ** 2),
        0.0,
    ).astype(np.float32)
    w_score = (weight_des * e_score).astype(np.float32)

    return Stage5Shapes(
        object_id=det.object_id,
        g=g_out,
        T=T_out,
        s2n=s2n_out,
        snr_flux_err=snrfe_out,
        T_psf_reconv=T_rec_out,
        T_psf_orig=T_ori_out,
        g_psf_orig=g_ori_out,
        R11=R11,
        R22=R22,
        R12=R12,
        R21=R21,
        mcal_flags=mcal_fl,
        niter=niter_out,
        e_score=e_score,
        w_score=w_score,
        weight_des=weight_des,
    )


# ---------------------------------------------------------------------------
# End-to-End 5-Stage Runner, Paired Arms & Truth Matching
# ---------------------------------------------------------------------------


def run_five_stage_oracle(
    tile_img: MultibandTileImage,
    *,
    cond: MultibandTileConditions | None = None,
    ebv: float | np.ndarray = 0.025,
    fixed_det: Stage2Detection | None = None,
    seed: int = 0,
    cfg: SelfContainedConfig = SelfContainedConfig(),
) -> FiveStageResult:
    """Run all 5 self-contained ShapePipe stages on one 6-band tile image."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    det = run_stage2_detection(tile_img, cfg=cfg) if fixed_det is None else fixed_det
    timings["stage2_det"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    tr = run_stage3_tractor(tile_img, det, ebv_per_obj=ebv, cfg=cfg)
    timings["stage3_tractor"] = time.perf_counter() - t1
    assert np.array_equal(det.object_id, tr.object_id), "Stage 2 -> Stage 3 OBJECT_ID mismatch!"

    t2 = time.perf_counter()
    fz = run_stage4_frostz(tr, seed=seed, cfg=cfg)
    timings["stage4_frostz"] = time.perf_counter() - t2
    assert np.array_equal(det.object_id, fz.object_id), "Stage 3 -> Stage 4 OBJECT_ID mismatch!"

    t3 = time.perf_counter()
    sh = run_stage5_shapes(tile_img, det, fz, cond=cond, seed=seed, cfg=cfg)
    timings["stage5_shapes"] = time.perf_counter() - t3
    assert np.array_equal(det.object_id, sh.object_id), "Stage 4 -> Stage 5 OBJECT_ID mismatch!"

    timings["total"] = sum(timings.values())
    return FiveStageResult(
        tile_id=tile_img.tile_id,
        arm_name=tile_img.arm_name,
        stage2=det,
        stage3=tr,
        stage4=fz,
        stage5=sh,
        timings_sec=timings,
    )


def _compute_blend_flux_5arcsec(cat: MultibandTruthCatalog, idx_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute narcissus 5\" Gaussian-weighted `blend_flux = log10(1 + F_nb / F)` and `blend_dmag`."""
    r_idx = UNIONS_BANDS.index("r")
    f_all = np.maximum(cat.fluxes_ujy(dereddened=False)[:, r_idx], 1e-12)
    xy_all = np.column_stack([cat.x_px, cat.y_px]) * cat.pixel_scale
    tree = cKDTree(xy_all)
    xy_t = xy_all[idx_t]
    hits = tree.query_ball_point(xy_t, r=5.0)
    blend_flux = np.zeros(len(idx_t), dtype=np.float32)
    blend_dmag = np.full(len(idx_t), 9.9, dtype=np.float32)
    sig2 = 2.0 * (2.0 ** 2)  # sigma = 2.0" Gaussian inside 5" aperture
    for out_i, (ti, h) in enumerate(zip(idx_t, hits)):
        if len(h) <= 1:
            continue
        f_i = f_all[ti]
        f_nb_w = 0.0
        f_nb_max = 0.0
        for j in h:
            if j == ti:
                continue
            d2 = float((xy_all[j, 0] - xy_all[ti, 0]) ** 2 + (xy_all[j, 1] - xy_all[ti, 1]) ** 2)
            fj = float(f_all[j])
            f_nb_w += fj * math.exp(-d2 / sig2)
            if fj > f_nb_max:
                f_nb_max = fj
        blend_flux[out_i] = np.float32(math.log10(1.0 + f_nb_w / f_i))
        if f_nb_max > 0.0:
            blend_dmag[out_i] = np.float32(-2.5 * math.log10(f_nb_max / f_i))
    return blend_flux, blend_dmag


def match_oracle_to_truth(
    cat: MultibandTruthCatalog,
    res: FiveStageResult,
    *,
    match_radius_arcsec: float = 0.5,
    primary_only: bool = True,
) -> dict[str, np.ndarray]:
    """1-to-1 nearest-neighbour match from 5-stage oracle detections back to truth rows."""
    keep = (~cat.is_faint_bg) if primary_only else np.ones(len(cat), dtype=bool)
    idx_t = np.flatnonzero(keep)
    n = idx_t.size

    det = res.stage2
    tr = res.stage3
    fz = res.stage4
    sh = res.stage5

    matched_idx = np.full(n, -1, dtype=np.int64)
    match_sep = np.full(n, np.nan, dtype=np.float32)

    if len(det.object_id) > 0 and n > 0:
        xy_t = np.column_stack([cat.x_px[idx_t], cat.y_px[idx_t]]) * cat.pixel_scale
        xy_d = np.column_stack([det.x0, det.y0]) * cat.pixel_scale
        tree_d = cKDTree(xy_d)
        dists, d_idx = tree_d.query(xy_t, k=1, distance_upper_bound=float(match_radius_arcsec))
        best_for_det: dict[int, tuple[float, int]] = {}
        for ti in range(n):
            di = int(d_idx[ti])
            if di < len(det.object_id) and np.isfinite(dists[ti]):
                prev = best_for_det.get(di)
                if prev is None or dists[ti] < prev[0]:
                    best_for_det[di] = (float(dists[ti]), ti)
        for di, (sep_v, ti) in best_for_det.items():
            matched_idx[ti] = di
            match_sep[ti] = np.float32(sep_v)

    is_det = matched_idx >= 0
    safe_di = np.where(is_det, matched_idx, 0)

    def _gather(arr, fill=np.nan):
        if len(det.object_id) == 0:
            return np.full((n, *arr.shape[1:]), fill, dtype=arr.dtype)
        vals = arr[safe_di]
        mask = is_det.reshape((n,) + (1,) * (arr.ndim - 1))
        return np.where(mask, vals, fill)

    t = cat.truth
    mags_true = cat.mags_ab(dereddened=True)[idx_t]
    flux_true_ujy = cat.fluxes_ujy(dereddened=True)[idx_t].astype(np.float32)
    blend_flux, blend_dmag = _compute_blend_flux_5arcsec(cat, idx_t)

    out: dict[str, np.ndarray] = {
        "truth_object_id": t["object_id"][idx_t],
        "object_type": t["object_type"][idx_t],
        "population_type": cat.population_type[idx_t],
        "ra": t["ra"][idx_t],
        "dec": t["dec"][idx_t],
        "x_px": cat.x_px[idx_t].astype(np.float32),
        "y_px": cat.y_px[idx_t].astype(np.float32),
        "z_true": t["z_true"][idx_t],
        "tomo_bin_true": t["tomo_bin"][idx_t],
        "hlr_true": t["hlr"][idx_t],
        "sersic_n_true": t["sersic_n"][idx_t],
        "e1_int": t["e1_int"][idx_t],
        "e2_int": t["e2_int"][idx_t],
        "gamma1": t["gamma1"][idx_t],
        "gamma2": t["gamma2"][idx_t],
        "b_ln_true": cat.b_ln_true[idx_t],
        "v_dcr_true": cat.v_dcr_true[idx_t],
        "ebv": cat.ebv[idx_t],
        "r_near_arcsec": cat.r_near_arcsec[idx_t],
        "f_near_ratio": cat.f_near_ratio[idx_t],
        "blend_flux": blend_flux,
        "blend_dmag": blend_dmag,
        "n_blend_1p5": cat.n_blend_1p5[idx_t],
        "n_blend_3p0": cat.n_blend_3p0[idx_t],
        "faint_bg_sb_r": cat.faint_bg_sb_r[idx_t],
        "dcolor_near_gr": cat.dcolor_near_gr[idx_t],
        # Stage 2
        "detected": is_det,
        "match_sep_arcsec": match_sep,
        "det_object_id": _gather(det.object_id, -1),
        "psf_det": _gather(det.psf_det, 0),
        "blend_id": _gather(det.blend_id, -1),
        "n_blend": _gather(det.n_blend, 0),
        "mask_native": _gather(det.mask_native, 0),
        "star_flag": _gather(det.star_flag, False),
        "snr_det": _gather(det.snr_det, np.nan),
        "mag_auto_r": _gather(det.mag_auto, np.nan),
        "flux_radius_px": _gather(det.flux_radius, np.nan),
        # Stage 3 scalars
        "tractor_re": _gather(tr.tractor_re, np.nan),
        "tractor_n": _gather(tr.tractor_n, np.nan),
        "tractor_g1": _gather(tr.tractor_g1, np.nan),
        "tractor_g2": _gather(tr.tractor_g2, np.nan),
        "tractor_dchi2_psf": _gather(tr.tractor_dchi2_psf, np.nan),
        "tractor_flags": _gather(tr.tractor_flags, 1),
        # Stage 4 frostz
        "z_phot": _gather(fz.z_phot, np.nan),
        "z_mc": _gather(fz.z_mc, np.nan),
        "z_sigma": _gather(fz.z_sigma, np.nan),
        "odds": _gather(fz.odds, np.nan),
        "chi2_min": _gather(fz.chi2_min, np.nan),
        "nband": _gather(fz.nband, 0),
        "b_ln_hat": _gather(fz.b_ln, np.nan),
        "v_dcr_hat": _gather(fz.v_dcr, np.nan),
        "chrom_valid": _gather(fz.chrom_valid, False),
        "tomo_bin_hat": _gather(fz.tomo_bin, -1),
        "z_phot_gaap": _gather(fz.z_phot_gaap, np.nan),
        "tomo_bin_gaap": _gather(fz.tomo_bin_gaap, -1),
        # Stage 5 shapes & metacal
        "e1_hat": _gather(sh.g[:, 0, 0], np.nan),
        "e2_hat": _gather(sh.g[:, 0, 1], np.nan),
        "g1_1p": _gather(sh.g[:, 1, 0], np.nan),
        "g1_1m": _gather(sh.g[:, 2, 0], np.nan),
        "g2_2p": _gather(sh.g[:, 3, 1], np.nan),
        "g2_2m": _gather(sh.g[:, 4, 1], np.nan),
        "R11": _gather(sh.R11, np.nan),
        "R22": _gather(sh.R22, np.nan),
        "R12": _gather(sh.R12, np.nan),
        "R21": _gather(sh.R21, np.nan),
        "T_hat": _gather(sh.T[:, 0], np.nan),
        "T_1p": _gather(sh.T[:, 1], np.nan),
        "T_1m": _gather(sh.T[:, 2], np.nan),
        "T_2p": _gather(sh.T[:, 3], np.nan),
        "T_2m": _gather(sh.T[:, 4], np.nan),
        "T_psf_reconv": _gather(sh.T_psf_reconv, np.nan),
        "T_psf_orig": _gather(sh.T_psf_orig, np.nan),
        "g1_psf_orig": _gather(sh.g_psf_orig[:, 0], np.nan),
        "g2_psf_orig": _gather(sh.g_psf_orig[:, 1], np.nan),
        "T_ratio": _gather(sh.T[:, 0] / np.maximum(sh.T_psf_reconv, 1e-6), np.nan),
        "s2n_hat": _gather(sh.s2n[:, 0], np.nan),
        "s2n_1p": _gather(sh.s2n[:, 1], np.nan),
        "s2n_1m": _gather(sh.s2n[:, 2], np.nan),
        "s2n_2p": _gather(sh.s2n[:, 3], np.nan),
        "s2n_2m": _gather(sh.s2n[:, 4], np.nan),
        "snr_flux_err_hat": _gather(sh.snr_flux_err[:, 0], np.nan),
        "snr_flux_err_1p": _gather(sh.snr_flux_err[:, 1], np.nan),
        "snr_flux_err_1m": _gather(sh.snr_flux_err[:, 2], np.nan),
        "snr_flux_err_2p": _gather(sh.snr_flux_err[:, 3], np.nan),
        "snr_flux_err_2m": _gather(sh.snr_flux_err[:, 4], np.nan),
        "mcal_flags": _gather(sh.mcal_flags, 1),
        "niter": _gather(sh.niter, 0),
        "e_score": _gather(sh.e_score, 0.0),
        "w_score": _gather(sh.w_score, 0.0),
        "weight_des": _gather(sh.weight_des, 0.0),
    }

    for ib, b in enumerate(UNIONS_BANDS):
        out[f"mag_true_{b}"] = mags_true[:, ib]
        out[f"flux_true_{b}"] = flux_true_ujy[:, ib]
        out[f"extinction_{b}"] = cat.extinction[idx_t, ib]
        out[f"flux_hat_{b}"] = _gather(tr.flux[:, ib], np.nan)
        out[f"fluxerr_hat_{b}"] = _gather(tr.fluxerr[:, ib], np.nan)
        out[f"fluxerr_tot_{b}"] = _gather(tr.fluxerr_tot[:, ib], np.nan)
        out[f"fluxerr_iso_{b}"] = _gather(tr.fluxerr_iso[:, ib], np.nan)
        out[f"flux_gaap_{b}"] = _gather(tr.flux_gaap[:, ib], np.nan)
        out[f"fluxerr_gaap_{b}"] = _gather(tr.fluxerr_gaap[:, ib], np.nan)
        out[f"rchisq_{b}"] = _gather(tr.rchisq[:, ib], np.nan)
        out[f"fracflux_{b}"] = _gather(tr.fracflux[:, ib], np.nan)
        out[f"fracmasked_{b}"] = _gather(tr.fracmasked[:, ib], np.nan)
        out[f"skysig_{b}"] = _gather(tr.skysig[:, ib], np.nan)
        out[f"ok_{b}"] = _gather(tr.ok[:, ib], False)
    return out


def _stage2_timed(tile_img: MultibandTileImage, cfg: SelfContainedConfig) -> tuple[Stage2Detection, float]:
    t0 = time.perf_counter()
    det = run_stage2_detection(tile_img, cfg=cfg)
    return det, time.perf_counter() - t0


@dataclass
class PairedTileJob:
    """One tile's paired shear arms and how to render them, for :func:`stream_paired_arms_oracle`.

    ``render(arm_name, cat)`` produces each arm's image on the device (a synthetic render
    or a real-sky Balrog injection). With ``detect_on_sheared_arms=False``, sheared arms
    reuse the detection of their ``noshear`` twin. ``tag`` is passed back untouched.
    """

    arms: dict[str, MultibandTruthCatalog]
    render: Callable[[str, MultibandTruthCatalog], MultibandTileImage]
    cond: MultibandTileConditions | None = None
    ebv: float = 0.025
    seed: int = 0
    cfg: SelfContainedConfig = SelfContainedConfig()
    detect_on_sheared_arms: bool = True
    tag: Any = None


def _submit_tile(job: PairedTileJob, ex: Executor) -> tuple[list[str], dict[str, MultibandTileImage], dict[str, Future]]:
    order = [k for k in job.arms if k.startswith("noshear")] + [k for k in job.arms if not k.startswith("noshear")]
    images: dict[str, MultibandTileImage] = {}
    futures: dict[str, Future] = {}
    for name in order:
        ti = job.render(name, job.arms[name])
        images[name] = ti
        if job.detect_on_sheared_arms or name.startswith("noshear"):
            r_only = replace(ti, images={"r": ti.images["r"]}, weights={"r": ti.weights["r"]})
            futures[name] = ex.submit(_stage2_timed, r_only, job.cfg)
    return order, images, futures


def _finish_tile(
    job: PairedTileJob, order: list[str], images: dict[str, MultibandTileImage], futures: dict[str, Future]
) -> tuple[dict[str, dict[str, np.ndarray]], MultibandTileImage]:
    matched: dict[str, dict[str, np.ndarray]] = {}
    for name in order:
        ref = name if name in futures else ("noshear_rot90" if name.endswith("_rot90") else "noshear")
        det, t_det = futures[ref].result()
        res = run_five_stage_oracle(images[name], cond=job.cond, ebv=job.ebv, fixed_det=det, seed=job.seed, cfg=job.cfg)
        res.timings_sec["stage2_det"] = t_det if ref == name else 0.0
        res.timings_sec["total"] = sum(v for k, v in res.timings_sec.items() if k != "total")
        matched[name] = match_oracle_to_truth(job.arms[name], res, match_radius_arcsec=job.cfg.match_radius_arcsec)
        matched[name]["timings_sec"] = res.timings_sec  # type: ignore[assignment]
        if name != "noshear":
            images.pop(name)
    return matched, images["noshear"]


def stream_paired_arms_oracle(
    jobs: Iterable[PairedTileJob],
    executor: Executor | None = None,
) -> Iterator[tuple[PairedTileJob, dict[str, dict[str, np.ndarray]], MultibandTileImage]]:
    """Run the 5-stage pixel oracle on every paired shear arm of a stream of tiles.

    The stream is software-pipelined one tile deep: tile ``t+1`` is rendered on the device
    and its arms' CPU Stage 2 detections are submitted to ``executor`` before the GPU
    Stages 3-5 of tile ``t`` run, so detection overlaps the GPU work of the previous tile
    (and whatever the caller does with each yielded result). Pass a ``ProcessPoolExecutor``
    (spawn context) with one worker per spare core to detect arms in parallel; the default
    is one background thread. Yields ``(job, matched_columns_per_arm, noshear_image)``.
    """
    own = executor is None
    ex = ThreadPoolExecutor(max_workers=1) if own else executor
    try:
        pending = None
        for job in jobs:
            nxt = (job, *_submit_tile(job, ex))
            if pending is not None:
                yield pending[0], *_finish_tile(*pending)
            pending = nxt
        if pending is not None:
            yield pending[0], *_finish_tile(*pending)
    finally:
        if own:
            ex.shutdown()


def run_paired_arms_oracle(
    arms: dict[str, MultibandTruthCatalog],
    render: Callable[[str, MultibandTruthCatalog], MultibandTileImage],
    *,
    executor: Executor | None = None,
    **job_kwargs: Any,
) -> tuple[dict[str, dict[str, np.ndarray]], MultibandTileImage]:
    """Run the paired-arm oracle on one tile; see :class:`PairedTileJob` for ``job_kwargs``."""
    _, matched, ns_image = next(stream_paired_arms_oracle([PairedTileJob(arms, render, **job_kwargs)], executor))
    return matched, ns_image
