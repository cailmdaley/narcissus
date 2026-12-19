"""River 1 Wave 23: End-to-end real SWarp + SExtractor ``pixels.observe`` closure
of the unified UNIONS v2.2+ decoupled ``genshear`` stack on ``narcissus``.

Closes the gap between stamp-level Balrog validation (River 1 Waves 8-22) and
the real UNIONS pixel pipeline by running paired 90-deg CRN synthetic Euclid DR1
galaxies (``S1-S4``) through:

1. Real UNIONS MegaCam single-exposure frames and per-exposure PSFEx models
   (tile ``253.246`` plus diverse seeing/depth ``g2-253-246`` tiles, ``n_exp = 3-5``).
2. Real ``SWarp`` Lanczos-3 resampling and inverse-variance coaddition
   (``narcissus.images.coaddition.coadd(backend="swarp")``) with exact
   inverse-variance weight-averaged single-exposure PSF
   (``PSF_coadd = sum_k w_k PSF_k / sum_k w_k``).
3. Real ``Source Extractor`` detection, ``SEGMENTATION`` checkimages, DES-style
   noise-replaced uberseg, and local ``BACKGROUND`` mesh subtraction across the
   ``BACK_SIZE = 64 / 128 / 256`` ladder.
4. Both decoupled ``gs_0.4_smooth`` (with Fix A ``Recipe B`` static-galaxy
   centroid scatter ``1.40 mas``) and ShapePipe-style ``mcal_0.707`` shear
   estimators, plus step-by-step residual waterfall decomposition
   (``Delta m_swarp``, ``Delta m_det_uberseg``, ``Delta m_bg``).
5. Mock UNIONS ``4,582.4 deg^2`` cosmic-shear (``S1-S4``) and 5-bin ``frostz``
   3x2pt (``L1-L5 x S1-S4``) Fisher propagation against UNIONS's ``0.25 sigma`` /
   ``0.30%`` / ``3e-4`` budgets.

Hard Blinding Wall & Euclid DR1-Only: strictly synthetic/injected Euclid DR1
galaxies into real UNIONS MegaCam backgrounds/PSFs + real SWarp/SExtractor +
mock Fisher forecasts. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology,
ZERO Euclid Q1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
from pathlib import Path
from typing import Any
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
from scipy.ndimage import distance_transform_edt

__all__ = [
    "ARMS_ORDERED",
    "BACK_SIZE_LADDER",
    "ESTIMATORS",
    "TOMO_BINS",
    "UNIONS_AREA_DEG2",
    "UNIONS_C_BUDGET",
    "UNIONS_DS8_BUDGET",
    "UNIONS_M_BUDGET",
    "build_des_noise_replaced_uberseg_cutout",
    "build_unions_lens_nz",
    "build_unions_source_nz",
    "compute_exact_coadd_psf_stamp",
    "compute_paired_crn_real_pixel_metrics",
    "decompose_pipeline_residuals",
    "ensure_galsim_compat",
    "extract_subtile_conditions",
    "propagate_real_pixel_to_unions_fisher",
]

# ---------------------------------------------------------------------------
# Campaign budgets & survey constants (consistent with River 1 Waves 18-22)
# ---------------------------------------------------------------------------
TOMO_BINS: tuple[str, ...] = ("S1", "S2", "S3", "S4")
N_TOMO_BINS: int = len(TOMO_BINS)
LENS_BINS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
N_LENS_BINS: int = len(LENS_BINS)

ESTIMATORS: tuple[str, ...] = ("gs_0.4_smooth", "mcal_0.707")

BACK_SIZE_LADDER: tuple[int, ...] = (64, 128, 256)

ARMS_ORDERED: tuple[str, ...] = (
    "ideal_stamp_analytic",
    "real_swarp_oracle",
    "real_swarp_sex_uberseg_manual",
    "real_swarp_sex_back64",
    "real_swarp_sex_back128",
    "real_swarp_sex_back256",
)

ARM_LABELS: dict[str, str] = {
    "ideal_stamp_analytic": "Ideal analytic stamp coadd",
    "real_swarp_oracle": "Real SWarp Lanczos3 + oracle sky/mask",
    "real_swarp_sex_uberseg_manual": "Real SWarp + SExtractor det/uberseg (oracle sky)",
    "real_swarp_sex_back64": "Real SWarp + SExtractor + BACK_SIZE=64",
    "real_swarp_sex_back128": "Real SWarp + SExtractor + BACK_SIZE=128",
    "real_swarp_sex_back256": "Real SWarp + SExtractor + BACK_SIZE=256",
}

UNIONS_AREA_DEG2: float = 4582.4
UNIONS_M_BUDGET: float = 0.003        # |m| < 0.30%
UNIONS_C_BUDGET: float = 3.0e-4       # |Delta c| < 3e-4
UNIONS_DS8_BUDGET: float = 0.25       # |Delta S_8 / sigma| < 0.25

# Wave 18 Fix A Recipe B static-galaxy registration scatter (arcsec)
W18_RECIPE_B_SCATTER_ARCSEC: float = 1.40e-3  # 1.40 mas per axis
W18_RECIPE_B_COH_ARCSEC: float = 0.25e-3      # 0.25 mas coherent floor

# Fiducial UNIONS v2.2+ S1-S4 source bin parameters (Waves 18-22)
UNIONS_N_EFF_FID: tuple[float, ...] = (1.85, 2.05, 1.95, 1.65)
UNIONS_SIGMA_E_FID: tuple[float, ...] = (0.26, 0.27, 0.28, 0.30)
UNIONS_Z_MEAN_FID: tuple[float, ...] = (0.38, 0.56, 0.74, 0.98)
UNIONS_Z_SIGMA_FID: tuple[float, ...] = (0.11, 0.13, 0.15, 0.20)

# Fiducial 5-bin frostz lens parameters (River 2 / River 4 Waves 5-15)
FROSTZ_LENS_Z_MEAN: tuple[float, ...] = (0.18, 0.30, 0.43, 0.57, 0.75)
FROSTZ_LENS_Z_SIGMA: tuple[float, ...] = (0.05, 0.06, 0.07, 0.08, 0.10)
FROSTZ_LENS_BIAS: tuple[float, ...] = (1.25, 1.45, 1.65, 1.85, 2.15)
FROSTZ_LENS_N_EFF: tuple[float, ...] = (0.14, 0.22, 0.26, 0.21, 0.12)

# Additive shear power spectrum proxy at UNIONS footprint scale
UNIONS_XI_PLUS_10ARCMIN_FID: float = 1.8e-5
PIXEL_SCALE_NOMINAL: float = 0.18577


# ---------------------------------------------------------------------------
# Compatibility helper
# ---------------------------------------------------------------------------

def ensure_galsim_compat() -> None:
    """Ensure GalSim < 2.7 compatibility for ``narcissus.images.injection``.

    1. Defines ``galsim.GalSimFFTSizeWarning`` alias when missing (GalSim < 2.7).
    2. Works around the GalSim 2.6.x ``drawImage(nx=even, center=pos)`` sub-pixel
       centroid bug by rounding even ``(nx, ny)`` up to odd when ``center`` is
       passed (immune on GalSim >= 2.7 / 2.8.5).
    """
    import galsim

    if not hasattr(galsim, "GalSimFFTSizeWarning"):
        galsim.GalSimFFTSizeWarning = galsim.GalSimFFTSizeError  # type: ignore[attr-defined]

    ver_parts = tuple(int(p) for p in str(getattr(galsim, "__version__", "2.8.0")).split(".")[:2])
    if ver_parts < (2, 7) and not getattr(galsim.GSObject.drawImage, "_r1w23_odd_center_patched", False):
        _orig_draw = galsim.GSObject.drawImage

        def _patched_draw(self: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("center") is not None and kwargs.get("nx") is not None and kwargs.get("ny") is not None:
                nx = int(kwargs["nx"])
                ny = int(kwargs["ny"])
                if nx % 2 == 0:
                    kwargs["nx"] = nx + 1
                if ny % 2 == 0:
                    kwargs["ny"] = ny + 1
            return _orig_draw(self, *args, **kwargs)

        _patched_draw._r1w23_odd_center_patched = True  # type: ignore[attr-defined]
        galsim.GSObject.drawImage = _patched_draw  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Exact SWarp inverse-variance coadd PSF & DES-style noise-replaced uberseg
# ---------------------------------------------------------------------------

def compute_exact_coadd_psf_stamp(
    psf_stamps: Sequence[np.ndarray],
    weights: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute exact SWarp inverse-variance stacked single-exposure PSF stamp.

    Implements ``PSF_coadd = sum_k w_k PSF_k / sum_k w_k`` with each input stamp
    individually normalized to unit sum and the final coadd PSF normalized to
    unit sum.
    """
    if len(psf_stamps) == 0:
        raise ValueError("psf_stamps must be non-empty.")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(psf_stamps),):
        raise ValueError(f"weights shape {w.shape} does not match {len(psf_stamps)} stamps.")
    if np.any(~np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite, non-negative, and have positive sum.")

    shape0 = np.asarray(psf_stamps[0]).shape
    acc = np.zeros(shape0, dtype=np.float64)
    w_sum = 0.0
    for st, wk in zip(psf_stamps, w):
        if wk <= 0.0:
            continue
        arr = np.asarray(st, dtype=np.float64)
        if arr.shape != shape0:
            raise ValueError(f"PSF stamp shape mismatch: {arr.shape} vs {shape0}.")
        s = float(np.sum(arr))
        if s <= 0.0 or not np.isfinite(s):
            raise ValueError("Each PSF stamp must have finite positive flux sum.")
        acc += float(wk) * (arr / s)
        w_sum += float(wk)
    out = acc / w_sum
    out_sum = float(np.sum(out))
    if out_sum <= 0.0 or not np.isfinite(out_sum):
        raise ValueError("Coadded PSF stamp has non-positive sum.")
    return out / out_sum


def build_des_noise_replaced_uberseg_cutout(
    image: np.ndarray,
    segmap: np.ndarray,
    target_seg_id: int,
    cx: float,
    cy: float,
    stamp_size: int,
    sigma_sky: float,
    rng: np.random.Generator,
    *,
    weight_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract a ``stamp_size x stamp_size`` cutout with DES-style noise-replaced uberseg.

    Uses the real SExtractor ``SEGMENTATION`` map to assign every cutout pixel
    to the nearest segmented object in Euclidean distance:
      - Pixels belonging to ``target_seg_id`` (or sky pixels strictly closer to
        ``target_seg_id`` than to any other segmented object) keep the science
        image flux.
      - Pixels belonging to any other segment (``seg > 0`` and ``seg != target_seg_id``)
        or sky pixels closer to a neighbor segment than to the target are
        replaced by Gaussian sky noise ``N(0, sigma_sky)`` drawn from ``rng``.
      - Out-of-bounds or zero-weight pixels are also noise-replaced and flagged.

    Returns
    -------
    cutout : np.ndarray
        ``(stamp_size, stamp_size)`` float64 noise-replaced cutout.
    replaced_mask : np.ndarray
        ``(stamp_size, stamp_size)`` bool array marking uberseg-replaced pixels.
    replaced_frac : float
        Fraction of cutout pixels replaced by noise (blending/crowding diagnostic).
    """
    img = np.asarray(image, dtype=np.float64)
    seg = np.asarray(segmap, dtype=np.int32)
    if img.shape != seg.shape or img.ndim != 2:
        raise ValueError(f"image {img.shape} and segmap {seg.shape} must be matching 2D arrays.")
    if stamp_size < 5 or stamp_size % 2 != 1:
        raise ValueError(f"stamp_size must be an odd integer >= 5, got {stamp_size}.")

    ny, nx = img.shape
    half = stamp_size // 2
    ix0 = int(round(float(cx)))
    iy0 = int(round(float(cy)))

    cutout = rng.normal(0.0, max(float(sigma_sky), 1e-12), size=(stamp_size, stamp_size))
    seg_cut = np.zeros((stamp_size, stamp_size), dtype=np.int32)
    in_bounds = np.zeros((stamp_size, stamp_size), dtype=bool)

    y_src0 = max(0, iy0 - half)
    y_src1 = min(ny, iy0 + half + 1)
    x_src0 = max(0, ix0 - half)
    x_src1 = min(nx, ix0 + half + 1)

    if y_src1 > y_src0 and x_src1 > x_src0:
        y_dst0 = y_src0 - (iy0 - half)
        y_dst1 = y_dst0 + (y_src1 - y_src0)
        x_dst0 = x_src0 - (ix0 - half)
        x_dst1 = x_dst0 + (x_src1 - x_src0)
        sci_slice = img[y_src0:y_src1, x_src0:x_src1]
        seg_slice = seg[y_src0:y_src1, x_src0:x_src1]
        valid = np.isfinite(sci_slice)
        if weight_map is not None:
            w_slice = np.asarray(weight_map[y_src0:y_src1, x_src0:x_src1], dtype=np.float64)
            valid &= np.isfinite(w_slice) & (w_slice > 0.0)
        cutout_sci = np.where(valid, sci_slice, 0.0)
        seg_cut[y_dst0:y_dst1, x_dst0:x_dst1] = seg_slice
        in_bounds[y_dst0:y_dst1, x_dst0:x_dst1] = valid
    else:
        return cutout, np.ones((stamp_size, stamp_size), dtype=bool), 1.0

    other_mask = (seg_cut > 0) & (seg_cut != int(target_seg_id))
    target_mask = (seg_cut == int(target_seg_id)) if int(target_seg_id) > 0 else np.zeros_like(other_mask)

    if not np.any(other_mask):
        replaced = ~in_bounds
    else:
        dist_other = distance_transform_edt(~other_mask)
        if np.any(target_mask):
            dist_target = distance_transform_edt(~target_mask)
        else:
            # Target center pixel acts as anchor if seg_id was missing inside cutout.
            anchor = np.zeros_like(other_mask)
            anchor[half, half] = True
            dist_target = distance_transform_edt(~anchor)
        replaced = (~in_bounds) | other_mask | (dist_other < dist_target)

    # Preserve science flux on unreplaced pixels; keep CRN Gaussian sky noise on replaced pixels.
    keep_local = ~replaced[y_dst0:y_dst1, x_dst0:x_dst1]
    noise_view = cutout[y_dst0:y_dst1, x_dst0:x_dst1]
    cutout[y_dst0:y_dst1, x_dst0:x_dst1] = np.where(keep_local, cutout_sci, noise_view)

    return cutout, replaced, float(np.mean(replaced))


# ---------------------------------------------------------------------------
# Real UNIONS sub-tile extractor
# ---------------------------------------------------------------------------

def extract_subtile_conditions(
    cond: Any,
    *,
    ra_center: float,
    dec_center: float,
    nx: int = 1280,
    ny: int = 1280,
    pixel_scale_arcsec: float = PIXEL_SCALE_NOMINAL,
    subtile_id: str | None = None,
    max_exposures: int | None = None,
) -> tuple[Any, WCS, dict[str, Any]]:
    """Build a ``UnionsTileConditions`` sub-tile on a real UNIONS multi-exposure tile.

    Filters ``cond.exposures`` to the real MegaCam single-exposure CCDs that
    overlap the ``nx x ny`` tangent-plane patch centered at ``(ra_center, dec_center)``,
    preserving all real single-exposure FITS paths, weights, WCS headers, and
    per-exposure PSFEx models.
    """
    from narcissus.contracts import ExposureTable

    scale_deg = float(pixel_scale_arcsec) / 3600.0
    tile_hdr_obj = fits.Header(
        [
            ("NAXIS", 2),
            ("NAXIS1", int(nx)),
            ("NAXIS2", int(ny)),
            ("EQUINOX", 2000.0),
            ("RADESYS", "ICRS"),
            ("CTYPE1", "RA---TAN"),
            ("CUNIT1", "deg"),
            ("CRVAL1", float(ra_center)),
            ("CRPIX1", 0.5 * (int(nx) + 1)),
            ("CD1_1", -scale_deg),
            ("CD1_2", 0.0),
            ("CTYPE2", "DEC--TAN"),
            ("CUNIT2", "deg"),
            ("CRVAL2", float(dec_center)),
            ("CRPIX2", 0.5 * (int(ny) + 1)),
            ("CD2_1", 0.0),
            ("CD2_2", scale_deg),
            ("PHOTZP", 30.0),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(tile_hdr_obj)

    corners = wcs.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
    ra_lo, ra_hi = float(corners[:, 0].min()), float(corners[:, 0].max())
    dec_lo, dec_hi = float(corners[:, 1].min()), float(corners[:, 1].max())

    table = cond.exposures.table
    n_rows = len(cond.exposures)
    keep_idx: list[int] = []
    for i in range(n_rows):
        r0 = float(table["ra_min"][i].as_py())
        r1 = float(table["ra_max"][i].as_py())
        d0 = float(table["dec_min"][i].as_py())
        d1 = float(table["dec_max"][i].as_py())
        if r1 >= ra_lo and r0 <= ra_hi and d1 >= dec_lo and d0 <= dec_hi:
            keep_idx.append(i)

    if not keep_idx:
        raise ValueError(
            f"No overlapping CCDs found on tile {cond.tile_id} at ({ra_center:.4f}, {dec_center:.4f})."
        )

    if max_exposures is not None:
        seen_exps: list[int] = []
        filtered: list[int] = []
        for i in keep_idx:
            eid = int(table["exp_id"][i].as_py())
            if eid not in seen_exps:
                if len(seen_exps) >= int(max_exposures):
                    continue
                seen_exps.append(eid)
            filtered.append(i)
        keep_idx = filtered

    sub_table = table.take(keep_idx)
    sub_exps = ExposureTable(sub_table, cond.exposures.metadata)
    exp_ids = tuple(sorted({int(sub_table["exp_id"][i].as_py()) for i in range(len(sub_table))}))

    # Rebuild PsfExField bound to the subset exposure table if available.
    sub_psf_true = cond.psf_true
    sub_psf_model = cond.psf_model
    if cond.psf_true is not None and hasattr(cond.psf_true, "models"):
        sub_psf_true = dataclasses.replace(cond.psf_true, exposures=sub_exps)
    if cond.psf_model is not None and hasattr(cond.psf_model, "models"):
        sub_psf_model = dataclasses.replace(cond.psf_model, exposures=sub_exps)

    tid = subtile_id or f"{cond.tile_id}_sub"
    sub_cond = dataclasses.replace(
        cond,
        tile_id=tid,
        tile_header=tile_hdr_obj.tostring(sep="\n", endcard=False, padding=False),
        tile_naxis1=int(nx),
        tile_naxis2=int(ny),
        tile_center=(float(ra_center), float(dec_center)),
        exposure_ids=exp_ids,
        exposures=sub_exps,
        psf_true=sub_psf_true,
        psf_model=sub_psf_model,
    )
    meta = {
        "tile_id": str(cond.tile_id),
        "subtile_id": tid,
        "ra_center": float(ra_center),
        "dec_center": float(dec_center),
        "nx": int(nx),
        "ny": int(ny),
        "n_exposures": len(exp_ids),
        "n_ccds": len(sub_table),
        "exposure_ids": list(exp_ids),
    }
    return sub_cond, wcs, meta


# ---------------------------------------------------------------------------
# Exact 90-deg CRN paired ratio-of-sums shear & selection-response estimator
# ---------------------------------------------------------------------------

def compute_paired_crn_real_pixel_metrics(
    e1_p: np.ndarray,
    r11_p: np.ndarray,
    w_p: np.ndarray,
    det_p: np.ndarray,
    e1_m: np.ndarray,
    r11_m: np.ndarray,
    w_m: np.ndarray,
    det_m: np.ndarray,
    *,
    g_true: float = 0.02,
    patch_ids: np.ndarray | None = None,
    e1_noshear_for_rsel: np.ndarray | None = None,
    w_noshear_for_rsel: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact pooled ratio-of-sums ``(m, c, R_gamma, R_sel, R_total)`` with jackknife SEs.

    Follows the exact UNIONS v2.2+ pooled ratio-of-sums convention:
      - ``num_p = sum_{i in det_p} w_{p,i} e_{1,p,i}``
      - ``den_p = sum_{i in det_p} w_{p,i} R_{11,p,i}`` (or ``sum_{i in det_p} R_{w,11,p,i}`` when
        ``e1`` and ``r11`` are already weight-multiplied as in ``genshear``; pass ``w = 1`` in that case).
      - ``g_hat_p = num_p / den_p``, ``g_hat_m = num_m / den_m``
      - ``m = (g_hat_p - g_hat_m) / (2 * g_true) - 1``
      - ``c = 0.5 * (g_hat_p + g_hat_m)``

    Detection/selection response ``R_sel_det`` is measured directly from the
    asymmetric detection/weight change between ``+g1`` and ``-g1`` arms:
      - If ``e1_noshear_for_rsel`` is provided (e.g., from an oracle/noshear
        reference or matched pair mean), ``R_sel_det = (<e1_ref>_{det_p} - <e1_ref>_{det_m}) / (2 g_true)``.
      - Otherwise, ``R_sel_det`` is computed from the exact difference between the
        unrestricted (arm-dependent detection) and intersection (both-arm detected)
        mean ellipticities divided by ``2 * g_true``.
    """
    ep = np.asarray(e1_p, dtype=np.float64)
    rp = np.asarray(r11_p, dtype=np.float64)
    wp = np.asarray(w_p, dtype=np.float64)
    dp = np.asarray(det_p, dtype=bool) & np.isfinite(ep) & np.isfinite(rp) & np.isfinite(wp) & (wp > 0.0)

    em = np.asarray(e1_m, dtype=np.float64)
    rm = np.asarray(r11_m, dtype=np.float64)
    wm = np.asarray(w_m, dtype=np.float64)
    dm = np.asarray(det_m, dtype=bool) & np.isfinite(em) & np.isfinite(rm) & np.isfinite(wm) & (wm > 0.0)

    n_tot = len(ep)
    if n_tot == 0 or int(np.sum(dp)) == 0 or int(np.sum(dm)) == 0:
        return {
            "n_total": int(n_tot),
            "n_det_p": int(np.sum(dp)),
            "n_det_m": int(np.sum(dm)),
            "n_det_both": int(np.sum(dp & dm)),
            "completeness": 0.0,
            "m": float("nan"),
            "m_err": float("nan"),
            "c": float("nan"),
            "c_err": float("nan"),
            "R_gamma": float("nan"),
            "R_sel_det": float("nan"),
            "R_total": float("nan"),
            "m_both_only": float("nan"),
            "g_hat_p": float("nan"),
            "g_hat_m": float("nan"),
        }

    def _eval(mask: np.ndarray) -> tuple[float, float, float, float, float, float, float, float]:
        mp = dp & mask
        mm = dm & mask
        mb = mp & mm
        sum_wp = float(np.sum(wp[mp]))
        sum_wm = float(np.sum(wm[mm]))
        if sum_wp <= 0.0 or sum_wm <= 0.0:
            return (float("nan"),) * 8

        num_p = float(np.sum(wp[mp] * ep[mp]))
        den_p = float(np.sum(wp[mp] * rp[mp]))
        num_m = float(np.sum(wm[mm] * em[mm]))
        den_m = float(np.sum(wm[mm] * rm[mm]))
        if abs(den_p) < 1e-18 or abs(den_m) < 1e-18:
            return (float("nan"),) * 8

        gp = num_p / den_p
        gm = num_m / den_m
        m_val = (gp - gm) / (2.0 * float(g_true)) - 1.0
        c_val = 0.5 * (gp + gm)

        r_gam = 0.5 * (den_p / sum_wp + den_m / sum_wm)
        r_tot = (num_p / sum_wp - num_m / sum_wm) / (2.0 * float(g_true))

        if e1_noshear_for_rsel is not None:
            e0 = np.asarray(e1_noshear_for_rsel, dtype=np.float64)
            w0 = np.ones_like(e0) if w_noshear_for_rsel is None else np.asarray(w_noshear_for_rsel, dtype=np.float64)
            okp = mp & np.isfinite(e0) & np.isfinite(w0) & (w0 > 0.0)
            okm = mm & np.isfinite(e0) & np.isfinite(w0) & (w0 > 0.0)
            if np.any(okp) and np.any(okm):
                mean_p0 = float(np.sum(w0[okp] * e0[okp]) / np.sum(w0[okp]))
                mean_m0 = float(np.sum(w0[okm] * e0[okm]) / np.sum(w0[okm]))
                r_sel = (mean_p0 - mean_m0) / (2.0 * float(g_true))
            else:
                r_sel = 0.0
        else:
            if np.any(mb):
                w_bp = float(np.sum(wp[mb]))
                w_bm = float(np.sum(wm[mb]))
                r_both = (float(np.sum(wp[mb] * ep[mb])) / w_bp - float(np.sum(wm[mb] * em[mb])) / w_bm) / (
                    2.0 * float(g_true)
                )
                r_sel = r_tot - r_both
            else:
                r_sel = 0.0

        if np.any(mb):
            gp_b = float(np.sum(wp[mb] * ep[mb])) / max(float(np.sum(wp[mb] * rp[mb])), 1e-18)
            gm_b = float(np.sum(wm[mb] * em[mb])) / max(float(np.sum(wm[mb] * rm[mb])), 1e-18)
            m_both = (gp_b - gm_b) / (2.0 * float(g_true)) - 1.0
        else:
            m_both = float("nan")

        return m_val, c_val, r_gam, r_sel, r_tot, m_both, gp, gm

    all_mask = np.ones(n_tot, dtype=bool)
    m_val, c_val, r_gam, r_sel, r_tot, m_both, gp, gm = _eval(all_mask)

    # Patch-jackknife uncertainties (falls back to 20 contiguous blocks if patch_ids omitted)
    if patch_ids is not None:
        pids = np.asarray(patch_ids)
        uniq = np.unique(pids)
    else:
        n_blk = min(20, max(2, n_tot // 20))
        pids = np.arange(n_tot) % n_blk
        uniq = np.arange(n_blk)

    jk_m: list[float] = []
    jk_c: list[float] = []
    jk_rsel: list[float] = []
    if len(uniq) >= 2:
        for u in uniq:
            mu, cu, _, rsu, _, _, _, _ = _eval(pids != u)
            if np.isfinite(mu) and np.isfinite(cu):
                jk_m.append(mu)
                jk_c.append(cu)
                jk_rsel.append(rsu)

    def _jk_se(vals: list[float]) -> float:
        n_jk = len(vals)
        if n_jk < 2:
            return float("nan")
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        return float(math.sqrt((n_jk - 1.0) / n_jk * float(np.sum((arr - mean) ** 2))))

    return {
        "n_total": int(n_tot),
        "n_det_p": int(np.sum(dp)),
        "n_det_m": int(np.sum(dm)),
        "n_det_both": int(np.sum(dp & dm)),
        "completeness": float(0.5 * (np.mean(dp) + np.mean(dm))),
        "m": float(m_val),
        "m_err": _jk_se(jk_m),
        "c": float(c_val),
        "c_err": _jk_se(jk_c),
        "R_gamma": float(r_gam),
        "R_sel_det": float(r_sel),
        "R_sel_det_err": _jk_se(jk_rsel),
        "R_total": float(r_tot),
        "m_both_only": float(m_both),
        "g_hat_p": float(gp),
        "g_hat_m": float(gm),
        "n_jk_patches": len(jk_m),
        "jk_m_samples": jk_m,
        "jk_c_samples": jk_c,
    }


def decompose_pipeline_residuals(
    arm_metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Decompose step-by-step waterfall residuals from ideal stamp to real SWarp+SExtractor.

    Computes paired patch-jackknife differences when ``jk_m_samples`` / ``jk_c_samples``
    of equal length are present, canceling shared patch variance.
    """
    def _diff(a: str, b: str) -> dict[str, float]:
        ma = arm_metrics[a]
        mb = arm_metrics[b]
        dm = float(ma["m"] - mb["m"])
        dc = float(ma["c"] - mb["c"])
        jma = ma.get("jk_m_samples") or []
        jmb = mb.get("jk_m_samples") or []
        jca = ma.get("jk_c_samples") or []
        jcb = mb.get("jk_c_samples") or []
        if len(jma) >= 2 and len(jma) == len(jmb):
            d_arr = np.asarray(jma, dtype=np.float64) - np.asarray(jmb, dtype=np.float64)
            n = len(d_arr)
            dm_err = float(math.sqrt((n - 1.0) / n * float(np.sum((d_arr - np.mean(d_arr)) ** 2))))
        else:
            dm_err = float(math.hypot(float(ma.get("m_err", np.nan)), float(mb.get("m_err", np.nan))))
        if len(jca) >= 2 and len(jca) == len(jcb):
            dc_arr = np.asarray(jca, dtype=np.float64) - np.asarray(jcb, dtype=np.float64)
            n = len(dc_arr)
            dc_err = float(math.sqrt((n - 1.0) / n * float(np.sum((dc_arr - np.mean(dc_arr)) ** 2))))
        else:
            dc_err = float(math.hypot(float(ma.get("c_err", np.nan)), float(mb.get("c_err", np.nan))))
        return {
            "delta_m": dm,
            "delta_m_err": dm_err,
            "delta_c": dc,
            "delta_c_err": dc_err,
        }

    out: dict[str, Any] = {
        "delta_swarp": _diff("real_swarp_oracle", "ideal_stamp_analytic"),
        "delta_det_uberseg": _diff("real_swarp_sex_uberseg_manual", "real_swarp_oracle"),
        "delta_bg_64": _diff("real_swarp_sex_back64", "real_swarp_sex_uberseg_manual"),
        "delta_bg_128": _diff("real_swarp_sex_back128", "real_swarp_sex_uberseg_manual"),
        "delta_bg_256": _diff("real_swarp_sex_back256", "real_swarp_sex_uberseg_manual"),
        "delta_realpix_back128_total": _diff("real_swarp_sex_back128", "ideal_stamp_analytic"),
        "delta_realpix_back64_total": _diff("real_swarp_sex_back64", "ideal_stamp_analytic"),
        "delta_realpix_back256_total": _diff("real_swarp_sex_back256", "ideal_stamp_analytic"),
    }
    return out


# ---------------------------------------------------------------------------
# Mock UNIONS 4,582.4 deg^2 Cosmic-Shear & 5-bin frostz 3x2pt Fisher propagation
# ---------------------------------------------------------------------------

def build_unions_source_nz(
    z_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth mock UNIONS v2.2+ ``S1-S4`` tomographic source ``n(z)``."""
    z = np.linspace(0.01, 2.2, 220) if z_grid is None else np.asarray(z_grid, dtype=np.float64)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    nz = np.zeros((N_TOMO_BINS, len(z)), dtype=np.float64)
    for b, (zm, zs) in enumerate(zip(UNIONS_Z_MEAN_FID, UNIONS_Z_SIGMA_FID)):
        raw = np.exp(-0.5 * ((z - zm) / zs) ** 2) * (z / zm) ** 0.5
        nz[b] = raw / max(float(trapz_fn(raw, z)), 1e-18)
    return z, nz


def build_unions_lens_nz(
    z_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth mock UNIONS 5-bin ``frostz`` lens ``n_L(z)`` (``L1-L5``)."""
    z = np.linspace(0.01, 2.2, 220) if z_grid is None else np.asarray(z_grid, dtype=np.float64)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    nz = np.zeros((N_LENS_BINS, len(z)), dtype=np.float64)
    for b, (zm, zs) in enumerate(zip(FROSTZ_LENS_Z_MEAN, FROSTZ_LENS_Z_SIGMA)):
        raw = np.exp(-0.5 * ((z - zm) / zs) ** 2)
        nz[b] = raw / max(float(trapz_fn(raw, z)), 1e-18)
    return z, nz


def _gaussian_cl_covariance(
    cl_mat: np.ndarray,
    pairs: Sequence[tuple[int, int]],
    n_modes: np.ndarray,
) -> np.ndarray:
    """Block-diagonal Gaussian Knox covariance for a list of tracer pairs."""
    n_pairs = len(pairs)
    n_ell = cl_mat.shape[2]
    cov = np.zeros((n_pairs * n_ell, n_pairs * n_ell), dtype=np.float64)
    inv_modes = 1.0 / np.maximum(n_modes, 1.0)
    for idx_a, (i, j) in enumerate(pairs):
        for idx_b, (k, l) in enumerate(pairs):
            if idx_b < idx_a:
                continue
            val = (cl_mat[i, k] * cl_mat[j, l] + cl_mat[i, l] * cl_mat[j, k]) * inv_modes
            sl_a = slice(idx_a * n_ell, (idx_a + 1) * n_ell)
            sl_b = slice(idx_b * n_ell, (idx_b + 1) * n_ell)
            cov[sl_a, sl_b] = np.diag(val)
            if idx_b != idx_a:
                cov[sl_b, sl_a] = np.diag(val)
    return cov


_FISHER_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def propagate_real_pixel_to_unions_fisher(
    m_by_bin: Sequence[float],
    c_by_bin: Sequence[float],
    *,
    area_deg2: float = UNIONS_AREA_DEG2,
    n_eff_by_bin: Sequence[float] = UNIONS_N_EFF_FID,
    sigma_e_by_bin: Sequence[float] = UNIONS_SIGMA_E_FID,
    ell_min: float = 30.0,
    ell_max: float = 1500.0,
    n_ell: int = 16,
    sigma_m_prior: Sequence[float] = (0.005, 0.005, 0.005, 0.005),
    sigma_dz_prior: Sequence[float] = (0.015, 0.015, 0.015, 0.015),
) -> dict[str, Any]:
    """Propagate per-bin ``(m_b, c_b)`` to strictly mock UNIONS ``4,582.4 deg^2``
    cosmic-shear (``S1-S4``) and 5-bin ``frostz`` 3x2pt (``L1-L5 x S1-S4``)
    ``(S_8, Omega_m)`` shifts via ``narcissus.cosmology.theory`` + ``spectra``.

    Strictly mock Fisher forecasts — ZERO real UNIONS galaxy shear or unblinded
    cosmology.
    """
    m_arr = np.asarray(m_by_bin, dtype=np.float64)
    c_arr = np.asarray(c_by_bin, dtype=np.float64)
    if m_arr.shape != (N_TOMO_BINS,) or c_arr.shape != (N_TOMO_BINS,):
        raise ValueError(f"Expected length-{N_TOMO_BINS} m_by_bin and c_by_bin arrays.")

    cache_key = (
        round(float(area_deg2), 4),
        tuple(round(float(x), 6) for x in n_eff_by_bin),
        tuple(round(float(x), 6) for x in sigma_e_by_bin),
        round(float(ell_min), 4),
        round(float(ell_max), 4),
        int(n_ell),
        tuple(round(float(x), 6) for x in sigma_m_prior),
        tuple(round(float(x), 6) for x in sigma_dz_prior),
    )

    if cache_key not in _FISHER_CACHE:
        import jax.numpy as jnp
        from narcissus.cosmology import spectra as nspec
        from narcissus.cosmology import theory as ntheory

        z_grid, nz_s = build_unions_source_nz()
        _, nz_l = build_unions_lens_nz(z_grid)

        ell_edges = np.geomspace(float(ell_min), float(ell_max), int(n_ell) + 1)
        ell_centers = np.sqrt(ell_edges[:-1] * ell_edges[1:])
        d_ell = ell_edges[1:] - ell_edges[:-1]
        ell_j = np.asarray(ell_centers, dtype=np.float64)

        cosmo_fid = ntheory.Cosmology(
            omega_m=0.30,
            omega_b=0.049,
            h=0.6736,
            n_s=0.9649,
            sigma_8=0.81,
        )
        pk_fn = ntheory.nonlinear_matter_power
        neff_s = np.maximum(np.asarray(n_eff_by_bin, dtype=np.float64), 0.05)
        sige_s = np.maximum(np.asarray(sigma_e_by_bin, dtype=np.float64), 0.05)

        arcmin2_per_sr = (180.0 * 60.0 / math.pi) ** 2
        f_sky = float(area_deg2) / 41252.96125
        n_modes = (2.0 * ell_centers + 1.0) * d_ell * f_sky
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

        def _shift_nz(zg: np.ndarray, nz: np.ndarray, dz: np.ndarray) -> np.ndarray:
            out = np.zeros_like(nz)
            for b in range(nz.shape[0]):
                sh = np.interp(zg - dz[b], zg, nz[b], left=0.0, right=0.0)
                out[b] = sh / max(float(trapz_fn(sh, zg)), 1e-18)
            return out

        cl_unit_c = (ell_centers / 300.0) ** (-1.2) / (ell_centers * ell_centers)
        norm_c = float(np.sum(ell_centers * d_ell * cl_unit_c) / (2.0 * math.pi))
        cl_unit_c = cl_unit_c / max(norm_c, 1e-24)

        def _build_probe(include_3x2pt: bool) -> dict[str, Any]:
            n_l = N_LENS_BINS if include_3x2pt else 0
            n_s = N_TOMO_BINS
            theta0 = np.array(
                [0.81, 0.30, 0.5] + [0.0] * n_s + [0.0] * n_s + (list(FROSTZ_LENS_BIAS) if include_3x2pt else []),
                dtype=np.float64,
            )
            if include_3x2pt:
                pairs = (
                    [(i, i) for i in range(n_l)]
                    + [(i, n_l + j) for i in range(n_l) for j in range(n_s)]
                    + [(n_l + i, n_l + j) for i in range(n_s) for j in range(i, n_s)]
                )
            else:
                pairs = [(i, j) for i in range(n_s) for j in range(i, n_s)]

            def _compute_cls(theta: np.ndarray) -> np.ndarray:
                s8, om, a_ia = float(theta[0]), float(theta[1]), float(theta[2])
                m_vec = theta[3 : 3 + n_s]
                dz_vec = theta[3 + n_s : 3 + 2 * n_s]
                sig8 = s8 / math.sqrt(om / 0.30)
                cosmo = ntheory.Cosmology(
                    omega_m=om,
                    omega_b=cosmo_fid.omega_b,
                    h=cosmo_fid.h,
                    n_s=cosmo_fid.n_s,
                    sigma_8=sig8,
                )
                nz_cur = _shift_nz(z_grid, nz_s, dz_vec) if np.any(dz_vec != 0.0) else nz_s
                wl = nspec.WeakLensing(z=jnp.asarray(z_grid), nz=jnp.asarray(nz_cur), a1=jnp.full(n_s, a_ia))
                if include_3x2pt:
                    b_vec = theta[3 + 2 * n_s : 3 + 2 * n_s + n_l]
                    gc = nspec.NumberCounts(
                        z=jnp.asarray(z_grid), nz=jnp.asarray(nz_l), bias=jnp.asarray(b_vec)
                    )
                    cls = np.asarray(nspec.angular_cls(cosmo, [gc, wl], ell=ell_j, pk_fn=pk_fn), dtype=np.float64)
                    scale = np.concatenate([np.ones(n_l), 1.0 + m_vec])
                else:
                    cls = np.asarray(nspec.angular_cls(cosmo, [wl], ell=ell_j, pk_fn=pk_fn), dtype=np.float64)
                    scale = 1.0 + m_vec
                return cls * scale[:, None, None] * scale[None, :, None]

            cl_fid = _compute_cls(theta0)
            cl_tot = cl_fid.copy()
            if include_3x2pt:
                for i in range(n_l):
                    cl_tot[i, i, :] += 1.0 / (FROSTZ_LENS_N_EFF[i] * arcmin2_per_sr)
                for j in range(n_s):
                    cl_tot[n_l + j, n_l + j, :] += (sige_s[j] ** 2) / (neff_s[j] * arcmin2_per_sr)
            else:
                for j in range(n_s):
                    cl_tot[j, j, :] += (sige_s[j] ** 2) / (neff_s[j] * arcmin2_per_sr)

            cov = _gaussian_cl_covariance(cl_tot, pairs, n_modes)
            cov_inv = np.linalg.inv(cov)

            def _pack(cl_mat: np.ndarray) -> np.ndarray:
                return np.concatenate([cl_mat[i, j] for (i, j) in pairs])

            n_par = len(theta0)
            steps = np.full(n_par, 0.005, dtype=np.float64)
            steps[2] = 0.05
            if include_3x2pt:
                steps[3 + 2 * n_s :] = 0.02
            J = np.zeros((len(pairs) * int(n_ell), n_par), dtype=np.float64)
            for k in range(n_par):
                tp = theta0.copy()
                tm = theta0.copy()
                tp[k] += steps[k]
                tm[k] -= steps[k]
                J[:, k] = (_pack(_compute_cls(tp)) - _pack(_compute_cls(tm))) / (2.0 * steps[k])

            F = J.T @ cov_inv @ J
            P = np.zeros_like(F)
            P[2, 2] = 1.0 / (2.0 ** 2)
            for b in range(n_s):
                P[3 + b, 3 + b] = 1.0 / (float(sigma_m_prior[b]) ** 2)
                P[3 + n_s + b, 3 + n_s + b] = 1.0 / (float(sigma_dz_prior[b]) ** 2)
            if include_3x2pt:
                for i in range(n_l):
                    P[3 + 2 * n_s + i, 3 + 2 * n_s + i] = 1.0 / (1.0 ** 2)

            cov_theta = np.linalg.inv(F + P)
            sig_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
            fom = float(1.0 / math.sqrt(max(float(np.linalg.det(cov_theta[:2, :2])), 1e-30)))
            return {
                "n_l": n_l,
                "pairs": pairs,
                "cl_fid": cl_fid,
                "cov_inv": cov_inv,
                "J": J,
                "cov_theta": cov_theta,
                "sig_theta": sig_theta,
                "fom": fom,
                "cl_unit_c": cl_unit_c,
            }

        _FISHER_CACHE[cache_key] = {
            "cosmic_shear": _build_probe(include_3x2pt=False),
            "three_by_two_pt": _build_probe(include_3x2pt=True),
        }

    def _eval_probe(cache: dict[str, Any], include_3x2pt: bool) -> dict[str, Any]:
        n_l = cache["n_l"]
        cl_fid = cache["cl_fid"]
        dcl = np.zeros_like(cl_fid)
        for a in range(N_TOMO_BINS):
            for b in range(N_TOMO_BINS):
                ia, ib = (n_l + a, n_l + b) if include_3x2pt else (a, b)
                dcl[ia, ib] = ((1.0 + m_arr[a]) * (1.0 + m_arr[b]) - 1.0) * cl_fid[ia, ib] + (
                    c_arr[a] * c_arr[b]
                ) * cache["cl_unit_c"]
        if include_3x2pt:
            for i in range(n_l):
                for b in range(N_TOMO_BINS):
                    dcl[i, n_l + b] = m_arr[b] * cl_fid[i, n_l + b]
                    dcl[n_l + b, i] = dcl[i, n_l + b]

        delta_d = np.concatenate([dcl[i, j] for (i, j) in cache["pairs"]])
        cov_inv = cache["cov_inv"]
        delta_theta = cache["cov_theta"] @ (cache["J"].T @ (cov_inv @ delta_d))
        chi2_sys = float(delta_d @ (cov_inv @ delta_d))
        sig_theta = cache["sig_theta"]
        return {
            "sigma_S8": float(sig_theta[0]),
            "sigma_Omega_m": float(sig_theta[1]),
            "FoM_S8_Om": float(cache["fom"]),
            "delta_S8": float(delta_theta[0]),
            "delta_Omega_m": float(delta_theta[1]),
            "delta_S8_over_sigma": float(delta_theta[0] / sig_theta[0]),
            "delta_Omega_m_over_sigma": float(delta_theta[1] / sig_theta[1]),
            "chi2_sys": chi2_sys,
            "snr_sys": float(math.sqrt(max(chi2_sys, 0.0))),
            "passes_025sigma": bool(abs(delta_theta[0] / sig_theta[0]) < UNIONS_DS8_BUDGET),
        }

    cached = _FISHER_CACHE[cache_key]
    return {
        "area_deg2": float(area_deg2),
        "cosmic_shear": _eval_probe(cached["cosmic_shear"], include_3x2pt=False),
        "three_by_two_pt": _eval_probe(cached["three_by_two_pt"], include_3x2pt=True),
    }
