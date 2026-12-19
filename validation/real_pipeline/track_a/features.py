"""Strict observable-only feature extractors for Track A candidates.

Every feature set consumes a single-branch ``BranchObs`` mapping (or an
equivalent observable-only dict for one metacal branch of one arm) and reads
only keys in ``BRANCH_OBSERVABLE_KEYS``. No simulation truth or redshift column
is ever read.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# 3-feature ngmix subset matched to Rung 4's exact 3D MDN quadrature.
NGMIX_3D_NAMES: tuple[str, ...] = (
    "log_snr",
    "log_size",
    "log_g_err",
)

# All 7 rotationally invariant per-branch ngmix spin-0 observables.
# Every column here varies across the 5 metacal branches (or is the reconvolved PSF size),
# so its selection/weight response is carried completely by metacalibration itself.
NGMIX_BRANCH_NAMES: tuple[str, ...] = (
    "log_snr",
    "log_size",
    "log_g_err",
    "log_T",
    "log_T_err_rel",
    "log_T_psf",
    "log_flux",
)

# Static observables comparable between dark-rc2 and Balrog (excludes NEIGH_* and
# TILE_DET_DENSITY, which on Balrog see matched injections only).
_STATIC_NONEIGH_NAMES: tuple[str, ...] = (
    "e_psf_amp",
    "log_T_psf_orig",
    "flags_nonzero",
    "n_epoch",
    "ngmix_n_epoch",
    "ngmix_n_epoch_failed",
    "ngmix_n_epoch_interp",
    "ngmix_neighbour_flag",
    "has_interp",
    "log_dist_interp",
    "has_noisefill",
    "log_dist_noisefill",
    "mag_auto",
    "log_magerr_auto",
    "mag_diff_auto_win",
    "log_flux_ratio_aper",
    "log_flux_ratio_ngmix",
    "log_flux_radius",
    "log_snr_win",
    "log_fwhm_image",
    "tile_seeing_fwhm",
    "tile_depth_mag",
)

# Neighbour & tile-density observables (dark-rc2 full-arm detection list;
# on Balrog arm parquets these see injection-to-injection neighbours only).
_NEIGH_NAMES: tuple[str, ...] = (
    "log_neigh_dist",
    "neigh_dmag",
    "neigh_count_2",
    "neigh_count_5",
    "log_tile_det_density",
)

ALL_OBS_NONEIGH_NAMES: tuple[str, ...] = NGMIX_BRANCH_NAMES + _STATIC_NONEIGH_NAMES
ALL_OBS_NAMES: tuple[str, ...] = ALL_OBS_NONEIGH_NAMES + _NEIGH_NAMES

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "snr_size": ("log_snr", "log_size"),
    "ngmix_no_err": ("log_snr", "log_size", "log_T", "log_T_psf", "log_flux"),
    "ngmix_3d": NGMIX_3D_NAMES,
    "ngmix_branch": NGMIX_BRANCH_NAMES,
    "all_obs_noneigh": ALL_OBS_NONEIGH_NAMES,
    "all_obs": ALL_OBS_NAMES,
    "neigh_flags": (
        "flags_nonzero",
        "ngmix_neighbour_flag",
        "has_interp",
        "has_noisefill",
        "log_neigh_dist",
        "neigh_dmag",
        "neigh_count_2",
        "neigh_count_5",
    ),
}

# Underlying BranchObs keys needed by each feature set (for fast pre-loading).
_NGMIX_REQ_KEYS: tuple[str, ...] = (
    "g1_err",
    "g2_err",
    "T",
    "T_err",
    "T_psf_reconv",
    "flux",
    "flux_err",
    "snr",
    "size",
)
_STATIC_NONEIGH_REQ_KEYS: tuple[str, ...] = (
    "FLAGS",
    "N_EPOCH",
    "NGMIX_N_EPOCH",
    "NGMIX_N_EPOCH_FAILED",
    "NGMIX_N_EPOCH_INTERP",
    "NGMIX_NEIGHBOUR_FLAG",
    "NGMIX_MIN_DIST_INTERP",
    "NGMIX_MIN_DIST_NOISEFILL",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_ORIG_NOSHEAR",
    "MAG_AUTO",
    "MAGERR_AUTO",
    "MAG_WIN",
    "FLUX_AUTO",
    "FLUX_APER",
    "FLUX_RADIUS",
    "SNR_WIN",
    "FWHM_IMAGE",
    "TILE_SEEING_FWHM",
    "TILE_DEPTH_MAG",
)
_NEIGH_REQ_KEYS: tuple[str, ...] = (
    "NEIGH_DIST_ARCSEC",
    "NEIGH_DMAG",
    "NEIGH_COUNT_2ARCSEC",
    "NEIGH_COUNT_5ARCSEC",
    "TILE_DET_DENSITY",
)


def required_columns_for(feature_set: str) -> tuple[str, ...]:
    """Return BranchObs keys required to compute ``feature_set``."""
    if feature_set in ("snr_size", "ngmix_no_err", "ngmix_3d", "ngmix_branch"):
        return _NGMIX_REQ_KEYS
    if feature_set == "all_obs_noneigh":
        return _NGMIX_REQ_KEYS + _STATIC_NONEIGH_REQ_KEYS
    if feature_set in ("all_obs", "neigh_flags"):
        return _NGMIX_REQ_KEYS + _STATIC_NONEIGH_REQ_KEYS + _NEIGH_REQ_KEYS
    raise ValueError(f"Unknown feature_set {feature_set!r}")


def _clean_log(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, lo)
    return np.log(np.clip(arr, lo, hi)).astype(np.float32)


def _clean_clip(x: np.ndarray, lo: float, hi: float, fill: float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, fill)
    return np.clip(arr, lo, hi).astype(np.float32)


def extract_features(
    obs: Mapping[str, np.ndarray],
    feature_set: str,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract a finite ``(N, D)`` float32 feature matrix from one branch view.

    Parameters
    ----------
    obs : Mapping[str, np.ndarray]
        Single-branch observable view (``BranchObs`` or equivalent dict).
    feature_set : str
        One of ``FEATURE_SETS`` keys.
    mask : np.ndarray of bool, optional
        If provided, only extract rows where ``mask`` is True.
    """
    names = FEATURE_SETS[feature_set]

    def _get(k: str) -> np.ndarray:
        v = obs[k]
        return v[mask] if mask is not None else v

    cols: dict[str, np.ndarray] = {}
    need = set(names)

    # Per-branch ngmix spin-0 features
    if "log_snr" in need:
        cols["log_snr"] = _clean_log(_get("snr"), 1.0, 1e4)
    if "log_size" in need:
        cols["log_size"] = _clean_log(_get("size"), 0.05, 50.0)
    if "log_g_err" in need:
        g1e = np.asarray(_get("g1_err"), dtype=np.float64)
        g2e = np.asarray(_get("g2_err"), dtype=np.float64)
        gerr = np.sqrt(0.5 * (g1e * g1e + g2e * g2e))
        cols["log_g_err"] = _clean_log(gerr, 1e-4, 10.0)
    if "log_T" in need or "log_T_err_rel" in need:
        t_val = np.asarray(_get("T"), dtype=np.float64)
        if "log_T" in need:
            cols["log_T"] = _clean_log(t_val, 1e-3, 100.0)
        if "log_T_err_rel" in need:
            te_val = np.asarray(_get("T_err"), dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = te_val / np.maximum(t_val, 1e-3)
            cols["log_T_err_rel"] = _clean_log(rel, 1e-4, 100.0)
    if "log_T_psf" in need:
        cols["log_T_psf"] = _clean_log(_get("T_psf_reconv"), 1e-2, 10.0)
    if "log_flux" in need or "log_flux_ratio_ngmix" in need:
        flx = np.asarray(_get("flux"), dtype=np.float64)
        if "log_flux" in need:
            cols["log_flux"] = _clean_log(flx, 1.0, 1e8)
        if "log_flux_ratio_ngmix" in need:
            fa = np.asarray(_get("FLUX_AUTO"), dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.clip(fa, 1.0, 1e8) / np.clip(flx, 1.0, 1e8)
            cols["log_flux_ratio_ngmix"] = _clean_log(ratio, 0.05, 20.0)

    # Static observables (Balrog-compatible)
    if "e_psf_amp" in need:
        gp1 = np.asarray(_get("NGMIX_G1_PSF_ORIG_NOSHEAR"), dtype=np.float64)
        gp2 = np.asarray(_get("NGMIX_G2_PSF_ORIG_NOSHEAR"), dtype=np.float64)
        cols["e_psf_amp"] = _clean_clip(np.hypot(gp1, gp2), 0.0, 0.5, 0.0)
    if "log_T_psf_orig" in need:
        cols["log_T_psf_orig"] = _clean_log(_get("NGMIX_T_PSF_ORIG_NOSHEAR"), 1e-2, 10.0)
    if "flags_nonzero" in need:
        fl = np.asarray(_get("FLAGS"), dtype=np.int64) & ~16
        cols["flags_nonzero"] = (fl > 0).astype(np.float32)
    if "n_epoch" in need:
        cols["n_epoch"] = _clean_clip(_get("N_EPOCH"), 0.0, 20.0, 3.0)
    if "ngmix_n_epoch" in need:
        cols["ngmix_n_epoch"] = _clean_clip(_get("NGMIX_N_EPOCH"), 0.0, 20.0, 3.0)
    if "ngmix_n_epoch_failed" in need:
        cols["ngmix_n_epoch_failed"] = _clean_clip(_get("NGMIX_N_EPOCH_FAILED"), 0.0, 10.0, 0.0)
    if "ngmix_n_epoch_interp" in need:
        cols["ngmix_n_epoch_interp"] = _clean_clip(_get("NGMIX_N_EPOCH_INTERP"), 0.0, 10.0, 0.0)
    if "ngmix_neighbour_flag" in need:
        cols["ngmix_neighbour_flag"] = (np.asarray(_get("NGMIX_NEIGHBOUR_FLAG")) > 0).astype(
            np.float32
        )
    if "has_interp" in need or "log_dist_interp" in need:
        di = np.asarray(_get("NGMIX_MIN_DIST_INTERP"), dtype=np.float64)
        valid = np.isfinite(di) & (di >= 0.0)
        if "has_interp" in need:
            cols["has_interp"] = valid.astype(np.float32)
        if "log_dist_interp" in need:
            cols["log_dist_interp"] = np.log(np.where(valid, np.clip(di, 0.5, 50.0), 50.0)).astype(
                np.float32
            )
    if "has_noisefill" in need or "log_dist_noisefill" in need:
        dn = np.asarray(_get("NGMIX_MIN_DIST_NOISEFILL"), dtype=np.float64)
        valid = np.isfinite(dn) & (dn >= 0.0)
        if "has_noisefill" in need:
            cols["has_noisefill"] = valid.astype(np.float32)
        if "log_dist_noisefill" in need:
            cols["log_dist_noisefill"] = np.log(
                np.where(valid, np.clip(dn, 0.5, 50.0), 50.0)
            ).astype(np.float32)
    if "mag_auto" in need or "mag_diff_auto_win" in need:
        ma = np.asarray(_get("MAG_AUTO"), dtype=np.float64)
        if "mag_auto" in need:
            cols["mag_auto"] = _clean_clip(ma, 15.0, 30.0, 23.5)
        if "mag_diff_auto_win" in need:
            mw = np.asarray(_get("MAG_WIN"), dtype=np.float64)
            cols["mag_diff_auto_win"] = _clean_clip(ma - mw, -3.0, 3.0, -0.7)
    if "log_magerr_auto" in need:
        cols["log_magerr_auto"] = _clean_log(_get("MAGERR_AUTO"), 1e-4, 2.0)
    if "log_flux_ratio_aper" in need:
        fa = np.asarray(_get("FLUX_AUTO"), dtype=np.float64)
        fp = np.asarray(_get("FLUX_APER"), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.clip(fa, 1.0, 1e8) / np.clip(fp, 1.0, 1e8)
        cols["log_flux_ratio_aper"] = _clean_log(ratio, 0.2, 50.0)
    if "log_flux_radius" in need:
        cols["log_flux_radius"] = _clean_log(_get("FLUX_RADIUS"), 0.5, 30.0)
    if "log_snr_win" in need:
        cols["log_snr_win"] = _clean_log(_get("SNR_WIN"), 0.5, 1e4)
    if "log_fwhm_image" in need:
        cols["log_fwhm_image"] = _clean_log(_get("FWHM_IMAGE"), 1.0, 50.0)
    if "tile_seeing_fwhm" in need:
        cols["tile_seeing_fwhm"] = _clean_clip(_get("TILE_SEEING_FWHM"), 0.3, 1.5, 0.7)
    if "tile_depth_mag" in need:
        cols["tile_depth_mag"] = _clean_clip(_get("TILE_DEPTH_MAG"), 21.0, 27.0, 24.3)

    # Neighbour & detection-density features (dark-rc2 full-arm; Balrog matched-injections only)
    if "log_neigh_dist" in need:
        cols["log_neigh_dist"] = _clean_log(_get("NEIGH_DIST_ARCSEC"), 0.2, 60.0)
    if "neigh_dmag" in need:
        cols["neigh_dmag"] = _clean_clip(_get("NEIGH_DMAG"), -6.0, 6.0, 0.0)
    if "neigh_count_2" in need:
        cols["neigh_count_2"] = _clean_clip(_get("NEIGH_COUNT_2ARCSEC"), 0.0, 10.0, 0.0)
    if "neigh_count_5" in need:
        cols["neigh_count_5"] = _clean_clip(_get("NEIGH_COUNT_5ARCSEC"), 0.0, 20.0, 0.0)
    if "log_tile_det_density" in need:
        cols["log_tile_det_density"] = _clean_log(_get("TILE_DET_DENSITY"), 1e3, 1e6)

    return np.column_stack([cols[n] for n in names]).astype(np.float32, copy=False)


def build_branch_view(raw_obs: Mapping[str, np.ndarray], branch_suffix: str) -> dict[str, np.ndarray]:
    """Build a single-branch dict matching ``BranchObs`` keys from a raw arm parquet dict."""
    view: dict[str, np.ndarray] = dict(raw_obs)
    view["g1"] = raw_obs[f"NGMIX_G1_{branch_suffix}"]
    view["g2"] = raw_obs[f"NGMIX_G2_{branch_suffix}"]
    view["g1_err"] = raw_obs[f"NGMIX_G1_ERR_{branch_suffix}"]
    view["g2_err"] = raw_obs[f"NGMIX_G2_ERR_{branch_suffix}"]
    view["ngmix_flags"] = raw_obs[f"NGMIX_FLAGS_{branch_suffix}"]
    view["T"] = raw_obs[f"NGMIX_T_{branch_suffix}"]
    view["T_err"] = raw_obs[f"NGMIX_T_ERR_{branch_suffix}"]
    t_psf_key = f"NGMIX_T_PSF_RECONV_{branch_suffix}"
    view["T_psf_reconv"] = raw_obs.get(t_psf_key, raw_obs["NGMIX_T_PSF_RECONV_NOSHEAR"])
    view["flux"] = raw_obs[f"NGMIX_FLUX_{branch_suffix}"]
    view["flux_err"] = raw_obs[f"NGMIX_FLUX_ERR_{branch_suffix}"]
    with np.errstate(divide="ignore", invalid="ignore"):
        view["snr"] = view["flux"].astype(np.float64) / view["flux_err"].astype(np.float64)
        view["size"] = view["T"].astype(np.float64) / view["T_psf_reconv"].astype(np.float64)
    return view
