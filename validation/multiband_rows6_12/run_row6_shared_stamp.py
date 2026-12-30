"""Row 6 of where-we-depart-from-des-and-rubin: shared 51x51 stamp within 0.5" across
the five metadetection images (ShapePipe _group_detections + place) vs per-image recut
51x51 stamps (DES Y6 / Sheldon metadetect).

Tests ShapePipe's exact FusionFilter + fit_gauss (numba_metacal) across three regimes:
  2A. Isolated faint, small galaxies (S/N ~ 10-15, T/T_PSF ~ 0.35-0.65) in r and r+g+z
      (exact regime of same-galaxies-respond-less-on-stamps, plus rot45 axis=2 check).
  2B. Large Euclid Q1 galaxies (T/T_PSF in [3, 9]) in r+g+z with natural noise jitter
      and forced 0.35" (1.9 px) off-center stamp offset (51x51 truncation stress test).
  2C. Real Euclid Q1 close blends (0.6-2.0") in r+g+z with full per-image multi-band
      patch detection, Voronoi uberseg, and exact _group_detections(pts, 0.5) + place().
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path.home() / "Documents/work/shapepipe-frostz/src"))
from shapepipe.modules.ngmix_package import numba_metacal as nm

SCALE = {"r": 0.1870, "g": 0.1858, "z": 0.1858}
NOISE = {"r": 0.0077, "g": 0.0052, "z": 0.0139}
FWHM = {"r": 0.70, "g": 0.84, "z": 0.60}
PSF_E = {"r": (0.025, -0.015), "g": (-0.020, 0.025), "z": (0.015, 0.020)}
BETA_PSF = 3.0
STAMP_SIZE = 51
PATCH_SIZE = 91
REACH = 8
WIDE_PATCH = PATCH_SIZE + 2 * REACH  # 107
ZP_UJY = 23.9
GAMMA_TRUE = 0.02
METACAL_STEP = 0.01
DOUBLE_ARCSEC = 0.5  # Exact ShapePipe ngmix.py DOUBLE

# ShapePipe exact linear multi-band detection weights (ngmix.py:155-161):
# scaled to typical faint galaxy colors g-r = 0.6, r-z = 0.55
# flux_scale: r=1.0, g=10^(-0.6/2.5)=0.5754, z=10^(+0.55/2.5)=1.6596
DET_COLOR_SCALE = {"r": 1.0, "g": 10.0 ** (-0.6 / 2.5), "z": 10.0 ** (0.55 / 2.5)}

COADD_NOISE = {
    "z": np.array([-0.0592, 0.0449, -0.0271, 0.0107, -0.0031, 0.0010]),
    "g": np.array([-0.0519, 0.0398, -0.0229, 0.0097, -0.0022, 0.0010]),
}


def _group_detections(pts: np.ndarray, radius: float = DOUBLE_ARCSEC, max_offset: float = 1.0) -> list[np.ndarray]:
    """Exact copy of ShapePipe ngmix.py:1269 _group_detections."""
    if len(pts) == 0:
        return []
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    links = coo_array((np.ones(len(pairs)), pairs.T), shape=(len(pts), len(pts)))
    n_group, label = connected_components(links, directed=False)
    groups = []
    for k in range(n_group):
        group = np.nonzero(label == k)[0]
        if np.hypot(*(pts[group] - pts[group].mean(axis=0)).T).max() <= max_offset:
            groups.append(group)
            continue
        _, cell = np.unique(np.rint(2 * pts[group]), axis=0, return_inverse=True)
        groups += [group[cell.ravel() == c] for c in range(cell.max() + 1)]
    return groups


def make_noise_filter(kind: str, n: int) -> np.ndarray:
    if kind == "white":
        return np.ones((n, n // 2 + 1), dtype=np.float64)
    if kind in ("hsc_z", "hsc_g"):
        b = kind.split("_")[1]
        c = COADD_NOISE[b]
        c1d = np.zeros(n, dtype=np.float64)
        c1d[0] = 1.0
        for lag, val in enumerate(c, start=1):
            c1d[lag] = val
            c1d[-lag] = val
        acf = np.outer(c1d, c1d)
        psd = np.maximum(np.real(np.fft.rfft2(acf)), 1e-6)
        psd /= np.mean(np.fft.irfft2(psd, s=(n, n))[0, 0])
        return np.sqrt(psd)
    raise ValueError(kind)


def apply_noise_filter(white_wide: np.ndarray, filt: np.ndarray, sigma: float, out_n: int) -> np.ndarray:
    n = white_wide.shape[0]
    out = np.fft.irfft2(np.fft.rfft2(white_wide) * filt, s=(n, n))
    pad = (n - out_n) // 2
    return out[pad:pad + out_n, pad:pad + out_n] * sigma


def shear_matrix(mt_idx: int, step: float = METACAL_STEP) -> np.ndarray:
    """2x2 shear matrix mapping unsheared (u, v) -> sheared (u', v').
    METACAL_TYPES order: 0=noshear, 1=1p, 2=1m, 3=2p, 4=2m.
    """
    if mt_idx == 0:
        return np.eye(2, dtype=np.float64)
    if mt_idx == 1:
        return np.array([[1.0 + step, 0.0], [0.0, 1.0 - step]], dtype=np.float64)
    if mt_idx == 2:
        return np.array([[1.0 - step, 0.0], [0.0, 1.0 + step]], dtype=np.float64)
    if mt_idx == 3:
        return np.array([[1.0, step], [step, 1.0]], dtype=np.float64)
    if mt_idx == 4:
        return np.array([[1.0, -step], [-step, 1.0]], dtype=np.float64)
    raise ValueError(mt_idx)


def load_euclid_q1_catalog() -> dict[str, np.ndarray]:
    """Load real Euclid Q1 EDF-N galaxies with r, g, z fluxes and VIS morphologies."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(
        base / "edfn_mer_morph.parquet",
        columns=["object_id", "ra", "dec", "point_like_prob", "sersic_re", "sersic_n", "sersic_q", "sersic_angle"],
    )
    u = pq.read_table(
        base / "edfn_mer_ugrizYJH.parquet",
        columns=["object_id", "fg", "fr", "fz"],
    )
    # Join on object_id via dict
    u_ids = u["object_id"].to_numpy(zero_copy_only=False)
    fg_u = u["fg"].to_numpy(zero_copy_only=False).astype(np.float64)
    fr_u = u["fr"].to_numpy(zero_copy_only=False).astype(np.float64)
    fz_u = u["fz"].to_numpy(zero_copy_only=False).astype(np.float64)
    uid_map = {int(oid): idx for idx, oid in enumerate(u_ids)}

    m_ids = m["object_id"].to_numpy(zero_copy_only=False)
    plp = m["point_like_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
    ra = m["ra"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec = m["dec"].to_numpy(zero_copy_only=False).astype(np.float64)
    re_raw = m["sersic_re"].to_numpy(zero_copy_only=False).astype(np.float64)
    re_arc = re_raw * 0.1 if np.nanmedian(re_raw[np.isfinite(re_raw) & (re_raw > 0)]) > 1.5 else re_raw
    n_ser = np.where(np.isfinite(m["sersic_n"].to_numpy(zero_copy_only=False)),
                     np.clip(m["sersic_n"].to_numpy(zero_copy_only=False).astype(np.float64), 0.5, 4.0), 1.0)
    q_ser = np.where(np.isfinite(m["sersic_q"].to_numpy(zero_copy_only=False)),
                     np.clip(m["sersic_q"].to_numpy(zero_copy_only=False).astype(np.float64), 0.15, 1.0), 0.7)
    pa_rad = np.where(np.isfinite(m["sersic_angle"].to_numpy(zero_copy_only=False)),
                      np.deg2rad(m["sersic_angle"].to_numpy(zero_copy_only=False).astype(np.float64)), 0.0)

    keep_m, keep_u = [], []
    for i, oid in enumerate(m_ids):
        if plp[i] >= 0.1:
            continue
        j = uid_map.get(int(oid))
        if j is None:
            continue
        if fr_u[j] > 0.3 and fg_u[j] > 0.05 and fz_u[j] > 0.1 and np.isfinite(re_arc[i]) and 0.06 <= re_arc[i] <= 2.5:
            keep_m.append(i)
            keep_u.append(j)
    km = np.array(keep_m, dtype=np.int64)
    ku = np.array(keep_u, dtype=np.int64)
    return {
        "ra": ra[km], "dec": dec[km],
        "re": re_arc[km], "n": n_ser[km], "q": q_ser[km], "pa_rad": pa_rad[km],
        "fr": fr_u[ku], "fg": fg_u[ku], "fz": fz_u[ku],
        "mag_r": ZP_UJY - 2.5 * np.log10(fr_u[ku]),
    }


def extract_real_blends(cat: dict[str, np.ndarray], n_pairs: int = 1000, sep_lo: float = 0.6, sep_hi: float = 2.0, seed: int = 20261231) -> list[dict]:
    """Extract real Euclid Q1 EDF-N 0.6-2.0" galaxy pairs."""
    cosd = np.cos(np.deg2rad(np.median(cat["dec"])))
    xy = np.column_stack([(cat["ra"] - np.median(cat["ra"])) * cosd * 3600.0,
                          (cat["dec"] - np.median(cat["dec"])) * 3600.0])
    tree = cKDTree(xy)
    pairs = tree.query_pairs(sep_hi, output_type="ndarray")
    seps = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T)
    ok = (seps >= sep_lo) & (seps <= sep_hi)
    pairs = pairs[ok]
    seps = seps[ok]

    # Filter to lensing-magnitude primaries (r in [21.5, 24.3], re <= 1.2")
    valid = []
    for (i, j), s in zip(pairs, seps):
        # Put brighter galaxy as primary
        p, n = (i, j) if cat["fr"][i] >= cat["fr"][j] else (j, i)
        if 21.5 <= cat["mag_r"][p] <= 24.3 and cat["re"][p] <= 1.2 and cat["re"][n] <= 1.2:
            valid.append((p, n, float(s)))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(valid), size=min(n_pairs, len(valid)), replace=False)
    scenes = []
    for idx in pick:
        p, n, s = valid[idx]
        du = float(xy[n, 0] - xy[p, 0])
        dv = float(xy[n, 1] - xy[p, 1])
        scenes.append({
            "sep": s,
            "p": {k: float(cat[k][p]) for k in ("re", "n", "q", "pa_rad", "fr", "fg", "fz", "mag_r")},
            "n": {k: float(cat[k][n]) for k in ("re", "n", "q", "pa_rad", "fr", "fg", "fz", "mag_r")},
            "du": du, "dv": dv,
        })
    return scenes


# Worker globals
_G_PSF_GS = {}
_G_PSF_IM_STAMP = {}
_G_PSF_IM_PATCH = {}
_G_JMAT = {}
_G_VS = {}
_G_US = {}
_G_AREA = {}
_G_PRIOR = None
_G_FILTERS = {}


def _init_worker():
    global _G_PSF_GS, _G_PSF_IM_STAMP, _G_PSF_IM_PATCH, _G_JMAT, _G_VS, _G_US, _G_AREA, _G_PRIOR, _G_FILTERS
    half = (STAMP_SIZE - 1) / 2.0
    yy, xx = np.mgrid[0:STAMP_SIZE, 0:STAMP_SIZE]
    for b in ("r", "g", "z"):
        sc = SCALE[b]
        e1, e2 = PSF_E[b]
        psf_gs = galsim.Moffat(beta=BETA_PSF, fwhm=FWHM[b]).shear(g1=e1, g2=e2)
        im_s = psf_gs.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc).array.astype(np.float64)
        im_s /= im_s.sum()
        im_p = psf_gs.drawImage(nx=PATCH_SIZE, ny=PATCH_SIZE, scale=sc).array.astype(np.float64)
        im_p /= im_p.sum()
        _G_PSF_GS[b] = psf_gs
        _G_PSF_IM_STAMP[b] = im_s
        _G_PSF_IM_PATCH[b] = im_p
        _G_JMAT[b] = np.array([[sc, 0.0], [0.0, sc]], dtype=np.float64)
        _G_VS[b] = (yy - half) * sc
        _G_US[b] = (xx - half) * sc
        _G_AREA[b] = sc * sc

    rng = np.random.default_rng(1)
    cen_prior = ngmix.priors.CenPrior(0.0, 0.0, SCALE["r"], SCALE["r"], rng=rng)
    g_prior = ngmix.priors.GPriorBA(0.25, rng=rng)
    T_prior = ngmix.priors.FlatPrior(-10.0, 1.0e6, rng=rng)
    F_prior = ngmix.priors.FlatPrior(-1.0e4, 1.0e9, rng=rng)
    _G_PRIOR = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, F_prior)

    for fk in ("white", "hsc_g", "hsc_z"):
        _G_FILTERS[fk] = make_noise_filter(fk, WIDE_PATCH)


def _render_patch(objects: list[tuple[dict, float, float]], bands: tuple[str, ...], pa_offset: float, g1_true: float, g2_true: float) -> dict[str, np.ndarray]:
    """Render 1 or 2 galaxies onto a PATCH_SIZE x PATCH_SIZE patch with co-sheared positions."""
    out = {}
    S_true = np.array([[1.0 + g1_true, g2_true], [g2_true, 1.0 - g1_true]], dtype=np.float64)
    for b in bands:
        sc = SCALE[b]
        objs_gs = []
        for gal, du0, dv0 in objects:
            e_mag = (1.0 - gal["q"]) / (1.0 + gal["q"])
            pa = gal["pa_rad"] + pa_offset
            prof = galsim.Sersic(n=gal["n"], half_light_radius=gal["re"], flux=gal[f"f{b}"])
            if e_mag > 1e-4:
                prof = prof.shear(g1=e_mag * np.cos(2.0 * pa), g2=e_mag * np.sin(2.0 * pa))
            prof = prof.shear(g1=g1_true, g2=g2_true)
            # Co-sheared offset (rotates with pa_offset too for shape/blend-angle cancellation!)
            c, s = np.cos(pa_offset), np.sin(pa_offset)
            du_r = c * du0 - s * dv0
            dv_r = s * du0 + c * dv0
            du_s, dv_s = S_true @ np.array([du_r, dv_r])
            if abs(du_s) > 1e-9 or abs(dv_s) > 1e-9:
                prof = prof.shift(du_s, dv_s)
            objs_gs.append(prof)
        total = objs_gs[0] if len(objs_gs) == 1 else galsim.Add(objs_gs)
        conv = galsim.Convolve([total, _G_PSF_GS[b]])
        out[b] = conv.drawImage(nx=PATCH_SIZE, ny=PATCH_SIZE, scale=sc).array.astype(np.float64)
    return out


def _detect_centroid_isolated(coadd_im: np.ndarray, scale: float) -> tuple[float, float]:
    """Matched-filter peak + windowed centroid near patch center (returns sheared (u, v) in arcsec)."""
    sm = gaussian_filter(coadd_im, sigma=2.0)
    c0 = PATCH_SIZE // 2
    # Search within +-6 px (~1.1") of center
    win = sm[c0 - 6:c0 + 7, c0 - 6:c0 + 7]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    py, px = c0 - 6 + iy, c0 - 6 + ix
    # Sub-pixel parabolic/Gaussian-weighted centroid in 5x5 box around peak
    sub = np.maximum(coadd_im[py - 2:py + 3, px - 2:px + 3], 0.0)
    w_sum = sub.sum()
    if w_sum > 0:
        yy, xx = np.mgrid[-2:3, -2:3]
        dy = float((sub * yy).sum() / w_sum)
        dx = float((sub * xx).sum() / w_sum)
    else:
        dy, dx = 0.0, 0.0
    u_sh = (px + dx - c0) * scale
    v_sh = (py + dy - c0) * scale
    return u_sh, v_sh


def _detect_peaks_and_uberseg(coadd_im: np.ndarray, sigma_coadd: float, scale: float, max_r_arc: float = 3.0):
    """Detect all peaks > 4.5 sigma in matched-filtered coadd near center; return list of (u_sh, v_sh, peak_nu)."""
    sm = gaussian_filter(coadd_im, sigma=2.0)
    # Noise of 2D Gaussian-filtered white noise with sigma=2 px is sigma_coadd / (2 * sqrt(pi) * 2)
    sig_sm = sigma_coadd / (2.0 * np.sqrt(np.pi) * 2.0)
    nu_map = sm / sig_sm
    c0 = PATCH_SIZE // 2
    loc_max = (nu_map == maximum_filter(nu_map, size=5)) & (nu_map >= 4.5)
    ys, xs = np.nonzero(loc_max)
    peaks = []
    for py, px in zip(ys, xs):
        u_s = (px - c0) * scale
        v_s = (py - c0) * scale
        if np.hypot(u_s, v_s) > max_r_arc:
            continue
        # Sub-pixel centroid in 3x3 around peak
        if 2 <= py < PATCH_SIZE - 2 and 2 <= px < PATCH_SIZE - 2:
            sub = np.maximum(sm[py - 1:py + 2, px - 1:px + 2], 0.0)
            ws = sub.sum()
            if ws > 0:
                yy, xx = np.mgrid[-1:2, -1:2]
                dy = float((sub * yy).sum() / ws)
                dx = float((sub * xx).sum() / ws)
            else:
                dy, dx = 0.0, 0.0
            u_s = (px + dx - c0) * scale
            v_s = (py + dy - c0) * scale
        peaks.append((u_s, v_s, float(nu_map[py, px])))
    return peaks


def _cut_and_fit_stamp(
    obs_patches: dict[str, np.ndarray],
    corr_patches: dict[str, np.ndarray],
    bands: tuple[str, ...],
    stamp_u0: float,
    stamp_v0: float,
    row_du: float,
    row_dv: float,
    mt_idx: int,
    axis: int,
    neighbor_uvs_sh: list[tuple[float, float]] | None = None,
    cached_mc: dict | None = None,
) -> tuple[float, float, float, bool]:
    """Cut 51x51 stamp at (stamp_u0, stamp_v0) [unsheared arcsec], metacal with FusionFilter,
    place Jacobian origin at S_t @ (row_du, row_dv), apply Voronoi uberseg if neighbors present, and fit."""
    n_b = len(bands)
    half_p = PATCH_SIZE // 2
    half_s = STAMP_SIZE // 2
    S_t = shear_matrix(mt_idx)
    # Row origin relative to stamp center on sheared image (exact ShapePipe place(): S_t @ (du, dv))
    ru, rv = S_t @ np.array([row_du, row_dv], dtype=np.float64)

    ims = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    wts = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    vs = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    us = np.empty((n_b, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    areas = np.empty(n_b, dtype=np.float64)
    psf_T = np.empty(n_b, dtype=np.float64)
    band_ids = np.arange(n_b, dtype=np.int64)
    flux_inits = []

    for bi, b in enumerate(bands):
        sc = SCALE[b]
        # Nearest integer pixel of stamp center on patch
        ic = int(np.rint(stamp_u0 / sc)) + half_p
        ir = int(np.rint(stamp_v0 / sc)) + half_p
        ic = int(np.clip(ic, half_s, PATCH_SIZE - half_s - 1))
        ir = int(np.clip(ir, half_s, PATCH_SIZE - half_s - 1))
        # Exact unsheared center of the integer-cropped stamp
        u_pix = (ic - half_p) * sc
        v_pix = (ir - half_p) * sc
        # Exact residual offset of row from actual integer stamp center
        du_eff = (stamp_u0 + row_du) - u_pix
        dv_eff = (stamp_v0 + row_dv) - v_pix
        ru_b, rv_b = S_t @ np.array([du_eff, dv_eff], dtype=np.float64)

        cache_key = (b, ir, ic)
        if cached_mc is not None and cache_key in cached_mc:
            m_ims, sig_rec, nvf = cached_mc[cache_key]
        else:
            obs_s = obs_patches[b][ir - half_s:ir + half_s + 1, ic - half_s:ic + half_s + 1]
            cor_s = corr_patches[b][ir - half_s:ir + half_s + 1, ic - half_s:ic + half_s + 1]
            m_ims, sig_rec, nvf = nm.metacal_epoch(obs_s, cor_s, _G_PSF_IM_STAMP[b], _G_JMAT[b])
            if cached_mc is not None:
                cached_mc[cache_key] = (m_ims, sig_rec, nvf)

        ims[bi] = m_ims[mt_idx]
        w_base = 1.0 / (NOISE[b] * NOISE[b] * nvf)
        wt_b = np.full((STAMP_SIZE, STAMP_SIZE), w_base, dtype=np.float64)

        # Coordinates relative to row's sheared origin (ru_b, rv_b)
        us_b = _G_US[b] - ru_b
        vs_b = _G_VS[b] - rv_b

        # Voronoi uberseg mask if other peaks detected on this sheared image
        if neighbor_uvs_sh:
            # Target is at (0, 0) in (us_b, vs_b); neighbors are at (nu - ru_b_abs, nv - rv_b_abs)
            # where neighbor_uvs_sh are relative to target's sheared position!
            d2_self = us_b * us_b + vs_b * vs_b
            mask_nb = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=bool)
            for ndu, ndv in neighbor_uvs_sh:
                d2_nb = (us_b - ndu) ** 2 + (vs_b - ndv) ** 2
                mask_nb |= (d2_nb < d2_self)
            wt_b[mask_nb] = 0.0

        wts[bi] = wt_b
        vs[bi] = vs_b
        us[bi] = us_b
        areas[bi] = _G_AREA[b]
        psf_T[bi] = 2.0 * sig_rec * sig_rec
        # Rough positive aperture flux init near origin
        r2 = us_b * us_b + vs_b * vs_b
        f_est = float(ims[bi][(r2 < 1.0) & (wt_b > 0)].sum())
        flux_inits.append(max(f_est, 0.1))

    init = np.array([0.0, 0.0, 0.0, 0.0, 0.25] + flux_inits, dtype=np.float64)
    res = nm.fit_gauss(init, ims, wts, vs, us, areas, psf_T, _G_PRIOR, band=band_ids)
    if res["flags"] != 0:
        return np.nan, np.nan, np.nan, False
    g_col = 0 if axis == 1 else 1
    g_val = float(res["g"][g_col])
    s2n_val = float(res["s2n"])
    tr_val = float(res["T"]) / float(psf_T[0])
    if not (np.isfinite(g_val) and np.isfinite(s2n_val) and np.isfinite(tr_val)):
        return np.nan, np.nan, np.nan, False
    return g_val, s2n_val, tr_val, True


def _run_isolated_task(args):
    """Test 2A (faint small) or 2B (large galaxies, optionally with forced 0.35" offset)."""
    gal, bands, axis, seed, forced_offset = args
    rng = np.random.default_rng(seed)
    fk_map = {"r": "white", "g": "hsc_g", "z": "hsc_z"}
    idx_types = (0, 1, 2) if axis == 1 else (0, 3, 4)
    # Multi-band detection weights (exact ShapePipe linear weights)
    det_w = {b: DET_COLOR_SCALE[b] / (NOISE[b] ** 2) for b in bands}

    rot_out = []
    for pa_off in (0.0, 0.5 * np.pi):
        w_img = {b: rng.standard_normal((WIDE_PATCH, WIDE_PATCH)) for b in bands}
        w_corr = {b: rng.standard_normal((WIDE_PATCH, WIDE_PATCH)) for b in bands}
        n_img = {b: apply_noise_filter(w_img[b], _G_FILTERS[fk_map[b]], NOISE[b], PATCH_SIZE) for b in bands}
        n_corr = {b: apply_noise_filter(w_corr[b], _G_FILTERS[fk_map[b]], NOISE[b], PATCH_SIZE) for b in bands}

        pair_res = {}
        for slbl, gval in (("p", +GAMMA_TRUE), ("m", -GAMMA_TRUE)):
            g1t = gval if axis == 1 else 0.0
            g2t = gval if axis == 2 else 0.0
            sig = _render_patch([(gal, 0.0, 0.0)], bands, pa_off, g1t, g2t)
            obs = {b: sig[b] + n_img[b] for b in bands}

            # Patch-level metacal for detection (gives realistic centroid jitter across noshear, p, m)
            coadd_per_t = [np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float64) for _ in range(3)]
            for b in bands:
                m_patch, _, nvf_p = nm.metacal_epoch(obs[b], n_corr[b], _G_PSF_IM_PATCH[b], _G_JMAT[b])
                wb = DET_COLOR_SCALE[b] / (NOISE[b] ** 2 * nvf_p)
                for ti, mt in enumerate(idx_types):
                    coadd_per_t[ti] += wb * m_patch[mt]

            # Detect centroid on each of the 3 sheared images and map to unsheared sky
            sky_pts = []
            for ti, mt in enumerate(idx_types):
                u_sh, v_sh = _detect_centroid_isolated(coadd_per_t[ti], SCALE["r"])
                S_inv = np.linalg.inv(shear_matrix(mt))
                u_un, v_un = S_inv @ np.array([u_sh, v_sh])
                sky_pts.append((float(u_un), float(v_un)))
            pts = np.array(sky_pts, dtype=np.float64)

            # Method 1: DES/Rubin per-image recut (each image gets its own 51x51 stamp centered on sky_t)
            rec_g, rec_sn, rec_tr, rec_ok = np.full(3, np.nan), np.full(3, np.nan), np.full(3, np.nan), np.zeros(3, dtype=bool)
            for ti, mt in enumerate(idx_types):
                g_v, sn_v, tr_v, ok_v = _cut_and_fit_stamp(
                    obs, n_corr, bands, pts[ti, 0], pts[ti, 1], 0.0, 0.0, mt, axis,
                )
                rec_g[ti], rec_sn[ti], rec_tr[ti], rec_ok[ti] = g_v, sn_v, tr_v, ok_v

            # Method 2: ShapePipe Row 6 shared 51x51 stamp (_group_detections(pts, 0.5) + place())
            groups = _group_detections(pts, DOUBLE_ARCSEC)
            sh_g, sh_sn, sh_tr, sh_ok = np.full(3, np.nan), np.full(3, np.nan), np.full(3, np.nan), np.zeros(3, dtype=bool)
            offsets = np.zeros(3, dtype=np.float64)
            for grp in groups:
                mean_uv = pts[grp].mean(axis=0)
                if forced_offset > 0.0:
                    # Force stamp center to be shifted by forced_offset along +u (or rotated) to stress-test 51x51 off-center truncation
                    ang = pa_off + 0.37
                    mean_uv = mean_uv + np.array([forced_offset * np.cos(ang), forced_offset * np.sin(ang)])
                cache = {}
                for ti in grp:
                    mt = idx_types[ti]
                    du = float(pts[ti, 0] - mean_uv[0])
                    dv = float(pts[ti, 1] - mean_uv[1])
                    offsets[ti] = np.hypot(du, dv)
                    g_v, sn_v, tr_v, ok_v = _cut_and_fit_stamp(
                        obs, n_corr, bands, float(mean_uv[0]), float(mean_uv[1]), du, dv, mt, axis,
                        cached_mc=cache,
                    )
                    sh_g[ti], sh_sn[ti], sh_tr[ti], sh_ok[ti] = g_v, sn_v, tr_v, ok_v

            pair_res[slbl] = {
                "rec": (rec_g, rec_sn, rec_tr, rec_ok),
                "sh": (sh_g, sh_sn, sh_tr, sh_ok),
                "offsets": offsets,
                "n_groups": len(groups),
            }
        rot_out.append(pair_res)
    return rot_out


def _run_blend_task(args):
    """Test 2C: real Euclid Q1 0.6-2.0" blends in r+g+z with full per-image detection,
    Voronoi uberseg, and exact ShapePipe _group_detections(pts, 0.5) vs DES per-image recut."""
    scene, bands, axis, seed = args
    rng = np.random.default_rng(seed)
    fk_map = {"r": "white", "g": "hsc_g", "z": "hsc_z"}
    idx_types = (0, 1, 2) if axis == 1 else (0, 3, 4)

    rot_out = []
    for pa_off in (0.0, 0.5 * np.pi):
        w_img = {b: rng.standard_normal((WIDE_PATCH, WIDE_PATCH)) for b in bands}
        w_corr = {b: rng.standard_normal((WIDE_PATCH, WIDE_PATCH)) for b in bands}
        n_img = {b: apply_noise_filter(w_img[b], _G_FILTERS[fk_map[b]], NOISE[b], PATCH_SIZE) for b in bands}
        n_corr = {b: apply_noise_filter(w_corr[b], _G_FILTERS[fk_map[b]], NOISE[b], PATCH_SIZE) for b in bands}

        pair_res = {}
        for slbl, gval in (("p", +GAMMA_TRUE), ("m", -GAMMA_TRUE)):
            g1t = gval if axis == 1 else 0.0
            g2t = gval if axis == 2 else 0.0
            objs = [(scene["p"], 0.0, 0.0), (scene["n"], scene["du"], scene["dv"])]
            sig = _render_patch(objs, bands, pa_off, g1t, g2t)
            obs = {b: sig[b] + n_img[b] for b in bands}

            coadd_per_t = [np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float64) for _ in range(3)]
            var_coadd = 0.0
            for b in bands:
                m_patch, _, nvf_p = nm.metacal_epoch(obs[b], n_corr[b], _G_PSF_IM_PATCH[b], _G_JMAT[b])
                v_b = NOISE[b] ** 2 * nvf_p
                wb = DET_COLOR_SCALE[b] / v_b
                var_coadd += (wb ** 2) * v_b
                for ti, mt in enumerate(idx_types):
                    coadd_per_t[ti] += wb * m_patch[mt]
            sig_coadd = float(np.sqrt(var_coadd))

            # Detect all peaks on each of the 3 sheared images
            all_rows = []  # (ti, mt, u_un, v_un, neighbors_sh)
            for ti, mt in enumerate(idx_types):
                peaks = _detect_peaks_and_uberseg(coadd_per_t[ti], sig_coadd, SCALE["r"], max_r_arc=2.8)
                S_inv = np.linalg.inv(shear_matrix(mt))
                for k, (u_sh, v_sh, nu) in enumerate(peaks):
                    u_un, v_un = S_inv @ np.array([u_sh, v_sh])
                    nbs = [(peaks[m][0] - u_sh, peaks[m][1] - v_sh) for m in range(len(peaks)) if m != k]
                    all_rows.append((ti, mt, float(u_un), float(v_un), nbs))

            if not all_rows:
                pair_res[slbl] = {"rec": [], "sh": [], "offsets": [], "n_cross_group": 0}
                continue

            pts = np.array([[r[2], r[3]] for r in all_rows], dtype=np.float64)
            # Method 1: DES/Rubin per-image recut
            rec_rows = []
            for ti, mt, u_un, v_un, nbs in all_rows:
                g_v, sn_v, tr_v, ok_v = _cut_and_fit_stamp(
                    obs, n_corr, bands, u_un, v_un, 0.0, 0.0, mt, axis, neighbor_uvs_sh=nbs,
                )
                rec_rows.append((ti, g_v, sn_v, tr_v, ok_v))

            # Method 2: ShapePipe Row 6 shared 51x51 stamp
            groups = _group_detections(pts, DOUBLE_ARCSEC)
            sh_rows = [None] * len(all_rows)
            offsets = []
            n_cross_group = 0
            for grp in groups:
                # Check if same ti appears twice in one group (two distinct objects within 0.5" sharing one stamp!)
                tis = [all_rows[idx][0] for idx in grp]
                if len(tis) != len(set(tis)):
                    n_cross_group += 1
                mean_uv = pts[grp].mean(axis=0)
                cache = {}
                for idx in grp:
                    ti, mt, u_un, v_un, nbs = all_rows[idx]
                    du = u_un - float(mean_uv[0])
                    dv = v_un - float(mean_uv[1])
                    offsets.append(float(np.hypot(du, dv)))
                    g_v, sn_v, tr_v, ok_v = _cut_and_fit_stamp(
                        obs, n_corr, bands, float(mean_uv[0]), float(mean_uv[1]), du, dv, mt, axis,
                        neighbor_uvs_sh=nbs, cached_mc=cache,
                    )
                    sh_rows[idx] = (ti, g_v, sn_v, tr_v, ok_v)

            pair_res[slbl] = {
                "rec": rec_rows, "sh": sh_rows, "offsets": offsets, "n_cross_group": n_cross_group,
            }
        rot_out.append(pair_res)
    return rot_out


def score_isolated(res_list: list[list[dict]], sn_cut: float = 10.0, n_boot: int = 400) -> dict:
    """Score isolated Test 2A/2B: paired m_rec, m_sh, and paired Delta m(sh - rec)."""
    n_gal = len(res_list)
    modes = ("rec", "sh")
    pg = {
        m: {
            "dg_p": np.zeros(n_gal), "dg_m": np.zeros(n_gal),
            "n_p": np.zeros(n_gal), "n_m": np.zeros(n_gal),
            "rg_p": np.zeros(n_gal), "rg_m": np.zeros(n_gal),
            "s1p_p": np.zeros(n_gal), "s1m_p": np.zeros(n_gal),
            "s1p_m": np.zeros(n_gal), "s1m_m": np.zeros(n_gal),
            "n1p_p": np.zeros(n_gal), "n1m_p": np.zeros(n_gal),
            "n1p_m": np.zeros(n_gal), "n1m_m": np.zeros(n_gal),
        }
        for m in modes
    }
    all_off = []
    n_split = 0
    n_tot_pairs = 0

    for gi, rot_pairs in enumerate(res_list):
        for pair in rot_pairs:
            for slbl in ("p", "m"):
                d = pair[slbl]
                all_off.extend(d["offsets"].tolist())
                n_tot_pairs += 1
                if d["n_groups"] > 1:
                    n_split += 1
                for m in modes:
                    g, sn, tr, ok = d[m]
                    sel0 = ok[0] and (sn[0] >= sn_cut) and (sn[0] <= 500.0) and (tr[0] > 0.2) and (tr[0] <= 9.0)
                    selp = ok[1] and (sn[1] >= sn_cut) and (sn[1] <= 500.0) and (tr[1] > 0.2) and (tr[1] <= 9.0)
                    selm = ok[2] and (sn[2] >= sn_cut) and (sn[2] <= 500.0) and (tr[2] > 0.2) and (tr[2] <= 9.0)
                    if sel0 and ok[1] and ok[2]:
                        pg[m][f"dg_{slbl}"][gi] += g[0]
                        pg[m][f"n_{slbl}"][gi] += 1.0
                        pg[m][f"rg_{slbl}"][gi] += (g[1] - g[2]) / (2.0 * METACAL_STEP)
                    if ok[0] and selp:
                        pg[m][f"s1p_{slbl}"][gi] += g[0]
                        pg[m][f"n1p_{slbl}"][gi] += 1.0
                    if ok[0] and selm:
                        pg[m][f"s1m_{slbl}"][gi] += g[0]
                        pg[m][f"n1m_{slbl}"][gi] += 1.0

    def calc(m, idx):
        p = pg[m]
        np_, nm_ = p["n_p"][idx].sum(), p["n_m"][idx].sum()
        n1pp, n1mp = p["n1p_p"][idx].sum(), p["n1m_p"][idx].sum()
        n1pm, n1mm = p["n1p_m"][idx].sum(), p["n1m_m"][idx].sum()
        if min(np_, nm_, n1pp, n1mp, n1pm, n1mm) < 10:
            return np.nan, np.nan, np.nan, np.nan
        dg = (p["dg_p"][idx].sum() / np_ - p["dg_m"][idx].sum() / nm_) / (2.0 * GAMMA_TRUE)
        rg = 0.5 * (p["rg_p"][idx].sum() / np_ + p["rg_m"][idx].sum() / nm_)
        rsp = (p["s1p_p"][idx].sum() / n1pp - p["s1m_p"][idx].sum() / n1mp) / (2.0 * METACAL_STEP)
        rsm = (p["s1p_m"][idx].sum() / n1pm - p["s1m_m"][idx].sum() / n1mm) / (2.0 * METACAL_STEP)
        rs = 0.5 * (rsp + rsm)
        rtot = rg + rs
        return (dg / rtot - 1.0) * 1e3, rg, rs, rtot

    all_idx = np.arange(n_gal)
    rng_b = np.random.default_rng(42)
    b_idx = rng_b.integers(0, n_gal, size=(n_boot, n_gal))
    out = {}
    boots = {}
    for m in modes:
        mv, rg, rs, rt = calc(m, all_idx)
        mb = np.array([calc(m, bi)[0] for bi in b_idx])
        boots[m] = mb
        out[m] = {
            "m_1e3": float(mv), "m_err_1e3": float(np.nanstd(mb)),
            "R_gamma": float(rg), "R_S": float(rs), "R_tot": float(rt),
            "n_pass": int(pg[m]["n_p"].sum() + pg[m]["n_m"].sum()),
        }
    dm = out["sh"]["m_1e3"] - out["rec"]["m_1e3"]
    dm_err = float(np.nanstd(boots["sh"] - boots["rec"]))
    arr_off = np.asarray(all_off, dtype=np.float64)
    out["dm_sh_minus_rec"] = {"val_1e3": float(dm), "err_1e3": dm_err}
    out["offset_stats_arcsec"] = {
        "median": float(np.median(arr_off)),
        "p90": float(np.percentile(arr_off, 90)),
        "p99": float(np.percentile(arr_off, 99)),
        "frac_gt_01": float((arr_off > 0.1).mean()),
        "frac_gt_025": float((arr_off > 0.25).mean()),
        "frac_split_gt_05": float(n_split / max(n_tot_pairs, 1)),
    }
    return out


def score_blends(res_list: list[list[dict]], sn_cut: float = 10.0, n_boot: int = 400) -> dict:
    """Score full metadetection blend Test 2C using the exact total metadetection response
    R_tot = (<g>_{1p} - <g>_{1m}) / (2 * step) over all passing detections on each sheared image."""
    n_sc = len(res_list)
    modes = ("rec", "sh")
    pg = {
        m: {
            "s0_p": np.zeros(n_sc), "n0_p": np.zeros(n_sc),
            "s0_m": np.zeros(n_sc), "n0_m": np.zeros(n_sc),
            "sp_p": np.zeros(n_sc), "np_p": np.zeros(n_sc),
            "sm_p": np.zeros(n_sc), "nm_p": np.zeros(n_sc),
            "sp_m": np.zeros(n_sc), "np_m": np.zeros(n_sc),
            "sm_m": np.zeros(n_sc), "nm_m": np.zeros(n_sc),
        }
        for m in modes
    }
    all_off = []
    n_cross = 0
    n_scenes_eval = 0

    for gi, rot_pairs in enumerate(res_list):
        for pair in rot_pairs:
            for slbl in ("p", "m"):
                d = pair[slbl]
                all_off.extend(d["offsets"])
                n_cross += d["n_cross_group"]
                n_scenes_eval += 1
                for m in modes:
                    for ti, g_v, sn_v, tr_v, ok_v in d[m]:
                        if not (ok_v and (sn_v >= sn_cut) and (sn_v <= 500.0) and (tr_v > 0.2) and (tr_v <= 9.0)):
                            continue
                        if ti == 0:
                            pg[m][f"s0_{slbl}"][gi] += g_v
                            pg[m][f"n0_{slbl}"][gi] += 1.0
                        elif ti == 1:
                            pg[m][f"sp_{slbl}"][gi] += g_v
                            pg[m][f"np_{slbl}"][gi] += 1.0
                        elif ti == 2:
                            pg[m][f"sm_{slbl}"][gi] += g_v
                            pg[m][f"nm_{slbl}"][gi] += 1.0

    def calc(m, idx):
        p = pg[m]
        n0p, n0m = p["n0_p"][idx].sum(), p["n0_m"][idx].sum()
        npp, nmp = p["np_p"][idx].sum(), p["nm_p"][idx].sum()
        npm, nmm = p["np_m"][idx].sum(), p["nm_m"][idx].sum()
        if min(n0p, n0m, npp, nmp, npm, nmm) < 10:
            return np.nan, np.nan
        dg = (p["s0_p"][idx].sum() / n0p - p["s0_m"][idx].sum() / n0m) / (2.0 * GAMMA_TRUE)
        rp = (p["sp_p"][idx].sum() / npp - p["sm_p"][idx].sum() / nmp) / (2.0 * METACAL_STEP)
        rm = (p["sp_m"][idx].sum() / npm - p["sm_m"][idx].sum() / nmm) / (2.0 * METACAL_STEP)
        rtot = 0.5 * (rp + rm)
        return (dg / rtot - 1.0) * 1e3, rtot

    all_idx = np.arange(n_sc)
    rng_b = np.random.default_rng(42)
    b_idx = rng_b.integers(0, n_sc, size=(n_boot, n_sc))
    out = {}
    boots = {}
    for m in modes:
        mv, rt = calc(m, all_idx)
        mb = np.array([calc(m, bi)[0] for bi in b_idx])
        boots[m] = mb
        out[m] = {
            "m_1e3": float(mv), "m_err_1e3": float(np.nanstd(mb)),
            "R_tot": float(rt),
            "n_pass_noshear": int(pg[m]["n0_p"].sum() + pg[m]["n0_m"].sum()),
        }
    dm = out["sh"]["m_1e3"] - out["rec"]["m_1e3"]
    dm_err = float(np.nanstd(boots["sh"] - boots["rec"]))
    arr_off = np.asarray(all_off, dtype=np.float64) if all_off else np.zeros(1)
    out["dm_sh_minus_rec"] = {"val_1e3": float(dm), "err_1e3": dm_err}
    out["offset_stats_arcsec"] = {
        "median": float(np.median(arr_off)),
        "p90": float(np.percentile(arr_off, 90)),
        "p99": float(np.percentile(arr_off, 99)),
        "frac_gt_01": float((arr_off > 0.1).mean()),
        "frac_gt_025": float((arr_off > 0.25).mean()),
        "frac_cross_object_shared": float(n_cross / max(n_scenes_eval, 1)),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["2A", "2B", "2C", "all"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "row6_shared_stamp.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {"tests": {}}

    cat = load_euclid_q1_catalog()
    rng = np.random.default_rng(20261231)
    n_workers = 2

    with Pool(processes=n_workers, initializer=_init_worker) as pool:
        if args.part in ("2A", "all"):
            # Faint small galaxies: r in [23.3, 24.4], re in [0.15, 0.35]" (S/N ~ 10-16, T/T_PSF ~ 0.35-0.7)
            sel = (cat["mag_r"] >= 23.3) & (cat["mag_r"] <= 24.4) & (cat["re"] >= 0.15) & (cat["re"] <= 0.35)
            idx = rng.choice(np.flatnonzero(sel), size=800, replace=False)
            gals = [{k: float(cat[k][i]) for k in ("re", "n", "q", "pa_rad", "fr", "fg", "fz", "mag_r")} for i in idx]

            for name, bands, axis, seed in [
                ("iso_faint_r", ("r",), 1, 2001),
                ("iso_faint_rgz", ("r", "g", "z"), 1, 2002),
                ("iso_faint_rgz_rot45", ("r", "g", "z"), 2, 2002),
            ]:
                ts = time.time()
                tasks = [(gals[i], bands, axis, seed * 10000 + i, 0.0) for i in range(len(gals))]
                res = pool.map(_run_isolated_task, tasks, chunksize=20)
                sc7 = score_isolated(res, sn_cut=7.0)
                sc10 = score_isolated(res, sn_cut=10.0)
                results["tests"][name] = {"sn7": sc7, "sn10": sc10}
                print(
                    f"  [{name}] ({time.time()-ts:.1f}s) SN>10: "
                    f"m_rec={sc10['rec']['m_1e3']:+.2f}+/-{sc10['rec']['m_err_1e3']:.2f}, "
                    f"m_sh={sc10['sh']['m_1e3']:+.2f}+/-{sc10['sh']['m_err_1e3']:.2f}, "
                    f"dm(sh-rec)={sc10['dm_sh_minus_rec']['val_1e3']:+.3f}+/-{sc10['dm_sh_minus_rec']['err_1e3']:.3f}, "
                    f"off_p90={sc10['offset_stats_arcsec']['p90']:.3f}\"",
                    flush=True,
                )

        if args.part in ("2B", "all"):
            # Large galaxies: re in [0.75, 1.35]" (T/T_PSF ~ 3-9), r in [21.5, 23.6]
            sel = (cat["mag_r"] >= 21.5) & (cat["mag_r"] <= 23.6) & (cat["re"] >= 0.75) & (cat["re"] <= 1.35)
            idx = rng.choice(np.flatnonzero(sel), size=min(600, sel.sum()), replace=False)
            gals = [{k: float(cat[k][i]) for k in ("re", "n", "q", "pa_rad", "fr", "fg", "fz", "mag_r")} for i in idx]

            for name, forced_off, seed in [
                ("large_rgz_natural", 0.0, 2101),
                ("large_rgz_off035", 0.35, 2102),
            ]:
                ts = time.time()
                tasks = [(gals[i], ("r", "g", "z"), 1, seed * 10000 + i, forced_off) for i in range(len(gals))]
                res = pool.map(_run_isolated_task, tasks, chunksize=20)
                sc10 = score_isolated(res, sn_cut=10.0)
                results["tests"][name] = {"sn10": sc10}
                print(
                    f"  [{name}] ({time.time()-ts:.1f}s) SN>10: "
                    f"m_rec={sc10['rec']['m_1e3']:+.2f}+/-{sc10['rec']['m_err_1e3']:.2f}, "
                    f"m_sh={sc10['sh']['m_1e3']:+.2f}+/-{sc10['sh']['m_err_1e3']:.2f}, "
                    f"dm(sh-rec)={sc10['dm_sh_minus_rec']['val_1e3']:+.3f}+/-{sc10['dm_sh_minus_rec']['err_1e3']:.3f}",
                    flush=True,
                )

        if args.part in ("2C", "all"):
            scenes = extract_real_blends(cat, n_pairs=700, sep_lo=0.6, sep_hi=2.0, seed=20261231)
            for name, bands, axis, seed in [
                ("blends_06_20_rgz", ("r", "g", "z"), 1, 2201),
                ("blends_06_20_rgz_rot45", ("r", "g", "z"), 2, 2201),
            ]:
                ts = time.time()
                tasks = [(scenes[i], bands, axis, seed * 10000 + i) for i in range(len(scenes))]
                res = pool.map(_run_blend_task, tasks, chunksize=15)
                sc7 = score_blends(res, sn_cut=7.0)
                sc10 = score_blends(res, sn_cut=10.0)
                results["tests"][name] = {"sn7": sc7, "sn10": sc10}
                print(
                    f"  [{name}] ({time.time()-ts:.1f}s) SN>7: "
                    f"m_rec={sc7['rec']['m_1e3']:+.2f}+/-{sc7['rec']['m_err_1e3']:.2f}, "
                    f"m_sh={sc7['sh']['m_1e3']:+.2f}+/-{sc7['sh']['m_err_1e3']:.2f}, "
                    f"dm(sh-rec)={sc7['dm_sh_minus_rec']['val_1e3']:+.3f}+/-{sc7['dm_sh_minus_rec']['err_1e3']:.3f}, "
                    f"off_p90={sc7['offset_stats_arcsec']['p90']:.3f}\", cross={sc7['offset_stats_arcsec']['frac_cross_object_shared']:.2%}",
                    flush=True,
                )

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Done part={args.part} in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
