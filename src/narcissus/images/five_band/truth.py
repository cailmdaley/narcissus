"""Input galaxies and stars of one simulated UNIONS block, and the arms to draw them in.

SKiLLS galaxies (`r < 27`) keep their own clustering: their patch is moved onto the block's tiles.
By default their magnitudes are shifted to the deep-field counts in each redshift slice
(`deep_counts_and_colors.npz`, which also supplies five-band COSMOS2020 colors and spectral
moments, and the colors of real stars). Positions are arcsec toward West and North on the tangent plane at `centre`, good to
1 mas. The Milky Way's dust dims and reddens each galaxy by the E(B-V) [mag] that ShapePipe reads at its place
(`milky_way_dust`); every `gal_` magnitude and spectral moment is then as observed. Stars are
uniform at the block's density, with TRILEGAL magnitudes and the colors of real stars, and a few in a hundred
are close pairs.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from astropy.wcs import WCS
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

from narcissus.galaxies.shapes import compose_ellipticity
from narcissus.images.morphology import BULGE_DISK_COLOR_OFFSETS, band_bulge_fraction, bulge_disk_parameters
from narcissus.images.pairing import friends_of_friends, quarter_turn, shear_in_groups
from narcissus.images.psf.chromatic import (
    SUBARU_LAM_REF_NM,
    chromatic_psf_moments,
    load_bandpass,
    star_bp_rp_from_bln,
    star_spectral_moments,
    subaru_star_moments,
)
from narcissus.survey.skymaps.foregrounds import extinction_coefficient, fitzpatrick99
from narcissus.survey.surveys.stars import gaia_g_from_r

# @sc [decision:images_and_psf.sheared_groups]
R_ANCHOR = 26.0  # neighbors move together under a shear if one is brighter than this
R_MAX = 27.0
SLICES = (0.10, 0.38, 0.55, 0.75, 1.20)  # true-redshift edges; slice 0 lies below them, slice 5 above
N_SLICES = len(SLICES) + 1
SHEAR = 0.025  # per component
ARMS = {"r0p": ("0", 1), "r0m": ("0", -1), "r9p": ("90", 1), "r9m": ("90", -1)}  # turn angle, noise sign
COLOR_Z_EDGES = np.array([0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25, 1.60, 2.20, 3.00, 10.0])
COLOR_Z_FINE_EDGES = np.concatenate(
    [np.arange(0.0, 1.5, 0.025), np.arange(1.5, 2.5, 0.05), np.arange(2.5, 3.5, 0.1), [3.5, 4.0, 10.0]]
)
COLOR_R_EDGES = np.array([15.0, 20.5, 21.5, 22.25, 22.75, 23.25, 23.75, 24.25, 24.75, 25.5, 30.0])
# Median SFD E(B-V) [mag] of the real UNIONS stars stored in `deep_counts_and_colors.npz`.
# @sc [decision:images_and_psf.star_colors]
STAR_COLOR_REF_EBV = 0.025
# Exponential scale height [pc] of the Milky Way dust disk for nearby M-dwarf foreground extinction.
# @sc [decision:images_and_psf.star_colors]
STAR_DUST_SCALE_HEIGHT_PC = 125.0
# Bandpass extinction coefficients A_b / E(B-V) matching ShapePipe's Tractor dereddening.
_STAR_EXT_COEFF = {"u": 4.239, "g": 3.303, "r": 2.285, "i": 1.698, "z": 1.263}
# IAU J2000 North Galactic Pole [rad] for Galactic latitude |b|.
_NGP_RA_RAD = float(np.deg2rad(192.85948))
_NGP_DEC_RAD = float(np.deg2rad(27.12825))
# COSMOS2020 (Farmer) minus CLAUDS + HSC colors of the same galaxies [mag], by COSMOS2020 r: its r grows too bright and its i too
# faint toward faint galaxies. The u row has CLAUDS u's own 0.05 mag error (by SDSS stars) taken out.
# @sc [decision:images_and_psf.five_band_galaxy_colors]
COLOR_DRIFT_R = (19.75, 21.0, 21.75, 22.25, 22.75, 23.25, 23.75, 24.25, 24.7)
# @sc [decision:images_and_psf.five_band_galaxy_colors]
COLOR_DRIFT = {
    "u": (-0.0017, 0.0128, 0.0178, 0.0238, 0.0298, 0.0364, 0.044, 0.0567, 0.0692),
    "g": (-0.0231, -0.0118, -0.006, -0.0014, 0.0037, 0.0094, 0.0165, 0.026, 0.0363),
    "i": (0.0298, 0.0306, 0.0332, 0.0365, 0.0403, 0.045, 0.0508, 0.059, 0.0676),
    "z": (0.0455, 0.043, 0.0432, 0.045, 0.0465, 0.049, 0.052, 0.0565, 0.0628),
}
# @sc [decision:images_and_psf.five_band_galaxy_colors]
COLOR_MORPH_RHO = 0.5  # Gaussian-copula rank correlation between Sérsic n and g - i color
# The same between size and g - i at fixed n, for each bin of COLOR_Z_EDGES: from two Euclid Q1 tiles, tested on three others
# @sc [decision:images_and_psf.five_band_galaxy_colors]
COLOR_SIZE_RHO = (-0.095, -0.095, -0.095, -0.065, -0.065, 0.09, 0.09, 0.285, 0.285, 0.285, 0.285)
# @sc [decision:images_and_psf.star_colors]
STAR_COLOR_NEIGHBORS = 1000  # a star takes the colors of one of so many real stars nearest to it in r
# External PS1 DR2 / SDSS DR17 AB zero-point tie [mag] relative to r (ShapePipe `gaia_zp.LOCUS_TABLES`
# commit bb7c912c6), applied to pre-tie UNIONS star tables so simulated stars match `gaia_zp` without
# triggering a spurious zero-point shift (notably -0.0746 mag in Pan-STARRS i).
# @sc [decision:images_and_psf.star_colors]
STAR_COLOR_EXT_TIE = {"u": -0.0229, "g": -0.0039, "i": -0.0746, "z": 0.0099}
# Pairs per star, per magnitude of difference and unit of ln(separation), at 1 arcsec and its power of the separation.
# @sc [decision:images_and_psf.unresolved_binaries]
PAIR_RATE = 0.0035
# @sc [decision:images_and_psf.unresolved_binaries]
PAIR_SLOPE = -0.4
# @sc [decision:images_and_psf.unresolved_binaries]
PAIR_SEPARATIONS = (0.15, 3.0)  # arcsec
# @sc [decision:images_and_psf.unresolved_binaries]
PAIR_MAX_DMAG = 3.0

DUST_BANDS = {"u": "cfht_megacam-u", "g": "hsc2017-g", "r": "cfht_megacam-r", "i": "panstarrs-i", "z": "hsc2017-z"}
MAUNAKEA_AIR = {"pressure_kpa": 61.5, "temp_k": 275.0, "h2o_pressure_kpa": 0.25}
DEFAULT_COUNTS_NAME = "deep_counts_and_colors.npz"


def sky_centre(coords: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Mean ``(ra, dec)`` [deg] of points in one small field, handling RA wraparound across 0/360."""
    from narcissus.survey.surveys.unions_conditions import unwrap_ra

    pts = np.asarray(coords, dtype=np.float64)
    return np.array([float(unwrap_ra(pts[:, 0]).mean() % 360.0), float(pts[:, 1].mean())])


def tangent_plane(ra: float, dec: float) -> WCS:
    """Plane centred on ``(ra, dec)`` with x toward West and y toward North, in degrees; use origin 0."""
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra, dec], [1, 1], [-1, 1]
    return w


def near_exposures(plane: WCS, x: np.ndarray, y: np.ndarray, chips: list[np.ndarray], margin: float = 30 / 3600) -> np.ndarray:
    """Which points of the plane fall on, or within ``margin`` degrees of, any exposure's focal plane."""
    keep = np.zeros(len(x), bool)
    for corners in chips:
        cx, cy = plane.all_world2pix(corners, 0).T
        keep |= (x > cx.min() - margin) & (x < cx.max() + margin) & (y > cy.min() - margin) & (y < cy.max() + margin)
    return keep


def read_skills(pattern: str, patch: list[float] | tuple[float, float], half: float) -> dict[str, np.ndarray]:
    """Read SKiLLS galaxies inside ``half`` degrees of ``patch`` with ``15 <= MAG < R_MAX``."""
    from pyarrow import feather

    cols = {
        "index": "SKILLS_INDEX",
        "ra": "ra",
        "dec": "dec",
        "r_SDSS_apparent_corr": "MAG",
        "zobs": "Z",
        "Re_arcsec": "RE",
        "BA": "Q",
        "shape/sersic_n": "N",
        "PA_random": "PA",
    }
    col_names = list(cols)
    cos_dec = float(np.cos(np.radians(patch[1])))

    def _read_one(path: str) -> dict[str, np.ndarray]:
        t = feather.read_table(path, columns=col_names)
        d = {v: t[k].to_numpy() for k, v in cols.items()}
        ok = (np.abs(d["dec"] - patch[1]) < half) & (np.abs(d["ra"] - patch[0]) * cos_dec < half)
        ok &= (d["MAG"] >= 15) & (d["MAG"] < R_MAX)
        return {k: v[ok] for k, v in d.items()}

    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"SKiLLS pattern matched no files: {pattern!r}")
    if len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
            parts = list(pool.map(_read_one, paths))
    else:
        parts = [_read_one(p) for p in paths]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def like_deep_counts(
    g: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    table: Any,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """SKiLLS galaxies with the number of deep fields at each r magnitude and redshift.

    In a redshift slice the n-th brightest galaxy keeps its position and takes the magnitude at which
    the deep fields have as many (``table``), with the size and profile of the SKiLLS galaxy of the
    slice nearest to that magnitude. So the clustering stays, and galaxies pushed beyond SKiLLS's
    limit drop out. SKiLLS ends at ``z = 2.5``: galaxies beyond are copies of its ``z = 1.5`` to
    ``2.5`` ones, turned by 180 degrees about the patch's centre.
    """
    far = (g["Z"] > 1.5) & (rng.uniform(size=len(x)) < np.interp(g["MAG"], table["mag"], table["far"]))
    beyond = {k: v[far] for k, v in g.items()} | {"Z": rng.choice(table["far_z"], far.sum())}
    own, donor = [], []
    slices_idx = np.digitize(g["Z"], table["z"][1:-1])
    for k in range(len(table["z"]) - 1):
        i = np.flatnonzero(slices_idx == k)
        i = i[np.argsort(g["MAG"][i], kind="stable")]
        nearest = np.searchsorted(g["MAG"][i], g["MAG"][i] + np.interp(g["MAG"][i], table["mag"], table["shift"][:, k]))
        keep = nearest < len(i)
        own.append(i[keep])
        donor.append(i[nearest[keep]])
    own, donor = np.concatenate(own), np.concatenate(donor)
    out = {k: np.concatenate([v[donor if k in ("MAG", "RE", "Q", "N") else own], beyond[k]]) for k, v in g.items()}
    return out, np.concatenate([x[own], -x[far]]), np.concatenate([y[own], -y[far]])


# @sc [decision:images_and_psf.five_band_galaxy_colors]
def like_deep_colors(
    mag_r: np.ndarray,
    z: np.ndarray,
    sersic_n: np.ndarray,
    table: Any,
    rng: np.random.Generator,
    hlr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Match each galaxy in ``(z, r)`` to COSMOS2020 UNIONS five-band colors and spectral moments.

    The moments are ``(b_ln, V_DCR)`` of `r`, and ``b_ln`` of Subaru `g` and `z` where the table has them.

    Within each coarse ``(z, r)`` cell (`COLOR_Z_EDGES`, `COLOR_R_EDGES`), computes a Gaussian-copula
    color quantile ``q`` from Sérsic index ``n`` (correlation ``COLOR_MORPH_RHO``) and, when ``hlr`` is
    supplied, size at fixed ``n`` (``COLOR_SIZE_RHO``). Each galaxy then takes the ``q``-th ``g - i``
    quantile among COSMOS2020 templates in its narrow redshift bin (`COLOR_Z_FINE_EDGES`, widening only
    in redshift when a bin holds fewer than 25 templates), so colors track redshift continuously while
    preserving the joint 4D color distribution and morphology-color correlations. The colors it takes
    are the template's without COSMOS2020's drift with brightness (`COLOR_DRIFT`).
    """
    n_gal = len(mag_r)
    cr, cz = np.asarray(table["col_r"], dtype=np.float64), np.asarray(table["col_z"], dtype=np.float64)
    cgi = np.asarray(table["col_gr"], dtype=np.float64) + np.asarray(table["col_ri"], dtype=np.float64)
    n_z = len(COLOR_Z_EDGES) - 1
    n_r = len(COLOR_R_EDGES) - 1
    gz = np.clip(np.digitize(z, COLOR_Z_EDGES) - 1, 0, n_z - 1)
    gr = np.clip(np.digitize(mag_r, COLOR_R_EDGES) - 1, 0, n_r - 1)

    # Step 1: copula color quantile q in each coarse (iz, ir) cell where sample size is large.
    g_cell = gz * n_r + gr
    g_idx = np.argsort(g_cell, kind="stable")
    g_bounds = np.searchsorted(g_cell[g_idx], np.arange(n_z * n_r + 1))
    sqrt_one_minus_rho2 = np.sqrt(1.0 - COLOR_MORPH_RHO**2)

    q_all = np.empty(n_gal, dtype=np.float64)
    for iz in range(n_z):
        for ir in range(n_r):
            c = iz * n_r + ir
            gi = g_idx[g_bounds[c] : g_bounds[c + 1]]
            if len(gi) == 0:
                continue
            perm = np.argsort(sersic_n[gi], kind="stable")
            order = np.empty(len(gi), dtype=np.intp)
            order[perm] = np.arange(len(gi))
            u_n = (order + 0.5) / len(gi)
            score_n, rest = ndtri(u_n), rng.standard_normal(len(gi))
            if hlr is not None and len(gi) > 20:
                score_size = ndtri((rankdata(hlr[gi], method="ordinal") - 0.5) / len(gi))
                score_size -= score_n * (score_size @ score_n) / (score_n @ score_n)
                std = score_size.std()
                if std > 0:
                    score_size /= std
                    rho = COLOR_SIZE_RHO[iz]
                    rest = rho * score_size + np.sqrt(1.0 - rho**2) * rest
            score = COLOR_MORPH_RHO * score_n + sqrt_one_minus_rho2 * rest
            q_all[gi] = ndtr(score)

    # Step 2: match each galaxy to a COSMOS2020 template in its fine (iz_fine, ir) cell.
    n_zf = len(COLOR_Z_FINE_EDGES) - 1
    gzf = np.clip(np.digitize(z, COLOR_Z_FINE_EDGES) - 1, 0, n_zf - 1)
    tzf = np.clip(np.digitize(cz, COLOR_Z_FINE_EDGES) - 1, 0, n_zf - 1)
    tr = np.clip(np.digitize(cr, COLOR_R_EDGES) - 1, 0, n_r - 1)

    gf_cell = gzf * n_r + gr
    gf_idx = np.argsort(gf_cell, kind="stable")
    gf_bounds = np.searchsorted(gf_cell[gf_idx], np.arange(n_zf * n_r + 1))

    tf_cell = tzf * n_r + tr
    tf_idx = np.argsort(tf_cell, kind="stable")
    tf_bounds = np.searchsorted(tf_cell[tf_idx], np.arange(n_zf * n_r + 1))

    # Templates sorted by redshift within each r bin and globally for sparse-cell fallback.
    r_z_order = []
    for ir in range(n_r):
        in_r = np.flatnonzero(tr == ir)
        ord_r = in_r[np.argsort(cz[in_r], kind="stable")] if len(in_r) else in_r
        r_z_order.append((ord_r, cz[ord_r] if len(ord_r) else np.empty(0, dtype=np.float64)))
    all_z_ord = np.argsort(cz, kind="stable")
    all_cz = cz[all_z_ord]

    def _nearest_in_z(ord_idx: np.ndarray, z_sorted: np.ndarray, z_target: float, k: int = 40) -> np.ndarray:
        m = len(ord_idx)
        if m <= k:
            return ord_idx
        pos = int(np.searchsorted(z_sorted, z_target))
        lo = max(0, min(pos - k // 2, m - k))
        return ord_idx[lo : lo + k]

    pick = np.empty(n_gal, dtype=np.int64)
    for izf in range(n_zf):
        for ir in range(n_r):
            c = izf * n_r + ir
            gi = gf_idx[gf_bounds[c] : gf_bounds[c + 1]]
            if len(gi) == 0:
                continue
            ti = tf_idx[tf_bounds[c] : tf_bounds[c + 1]]
            if len(ti) < 25:
                z_mid = float(np.median(z[gi]))
                ord_r, z_r = r_z_order[ir]
                cand = _nearest_in_z(ord_r, z_r, z_mid, k=40) if len(ord_r) >= 25 else np.empty(0, dtype=np.int64)
                if len(cand) >= 25 and float(np.max(np.abs(cz[cand] - z_mid))) <= 0.25:
                    ti = cand
                else:
                    ti = _nearest_in_z(all_z_ord, all_cz, z_mid, k=40)
            ti_sorted = ti[np.argsort(cgi[ti], kind="stable")]
            idx = np.clip((q_all[gi] * len(ti_sorted)).astype(np.int64), 0, len(ti_sorted) - 1)
            pick[gi] = ti_sorted[idx]

    r = np.asarray(mag_r, dtype=np.float64)
    drift = {b: np.interp(cr[pick], COLOR_DRIFT_R, d) for b, d in COLOR_DRIFT.items()}
    return {
        "MAG_u": (r + table["col_ur"][pick] - drift["u"]).astype("f4"),
        "MAG_g": (r + table["col_gr"][pick] - drift["g"]).astype("f4"),
        "MAG_i": (r - table["col_ri"][pick] - drift["i"]).astype("f4"),
        "MAG_z": (r - table["col_rz"][pick] - drift["z"]).astype("f4"),
        "B_LN": table["col_bln"][pick].astype("f4"),
        "V_DCR": table["col_vdcr"][pick].astype("f4"),
    } | {f"B_LN_HSC_{b}": table[f"col_bln_hsc_{b.lower()}"][pick].astype("f4") for b in "GZ" if f"col_bln_hsc_{b.lower()}" in table}


def bulge_disk_chromatic_moments(
    z: np.ndarray,
    bulge_frac_r: np.ndarray,
    gal_moments: dict[str, np.ndarray],
    table: Any,
) -> dict[str, np.ndarray]:
    """Split each galaxy's spectral moments into redder bulge and bluer disk components.

    Uses the COSMOS2020 redshift-binned regression slope ``Cov(m, g - r) / Var(g - r)`` times
    ``BULGE_DISK_COLOR_OFFSETS["g"]`` (``+0.55 mag`` bulge-minus-disk ``g - r`` contrast, including
    the 4000 A break across bands) and conserves ``f_b * m_bulge + (1 - f_b) * m_disk = m_gal``
    identically in each band (``r``, Subaru ``g``, Subaru ``z``).
    """
    cz = np.asarray(table["col_z"], dtype=np.float64)
    cgr = np.asarray(table["col_gr"], dtype=np.float64)
    delta_gr = float(BULGE_DISK_COLOR_OFFSETS["g"])
    n_z = len(COLOR_Z_EDGES) - 1
    gz = np.clip(np.digitize(z, COLOR_Z_EDGES) - 1, 0, n_z - 1)
    tz = np.clip(np.digitize(cz, COLOR_Z_EDGES) - 1, 0, n_z - 1)

    spec_map = [
        ("B_LN", "col_bln", "r"),
        ("V_DCR", "col_vdcr", "r"),
        ("B_LN_HSC_G", "col_bln_hsc_g", "g"),
        ("B_LN_HSC_Z", "col_bln_hsc_z", "z"),
    ]
    out: dict[str, np.ndarray] = {}
    f_r = np.clip(np.asarray(bulge_frac_r, dtype=np.float64), 0.0, 1.0)
    for gal_key, tab_key, band in spec_map:
        if gal_key not in gal_moments or tab_key not in table:
            continue
        cm = np.asarray(table[tab_key], dtype=np.float64)
        slopes = np.zeros(n_z, dtype=np.float64)
        ok_all = np.isfinite(cgr) & np.isfinite(cm)
        var_all = float(np.var(cgr[ok_all])) if ok_all.sum() > 10 else 0.0
        fallback = float(np.cov(cgr[ok_all], cm[ok_all])[0, 1] / var_all) if var_all > 1e-6 else 0.0
        for iz in range(n_z):
            m = ok_all & (tz == iz)
            if m.sum() >= 30:
                vx = float(np.var(cgr[m]))
                slopes[iz] = float(np.cov(cgr[m], cm[m])[0, 1] / vx) if vx > 1e-6 else fallback
            else:
                slopes[iz] = fallback
        dm = slopes[gz] * delta_gr
        f_b = f_r if band == "r" else band_bulge_fraction(f_r, band)
        base = np.asarray(gal_moments[gal_key], dtype=np.float64)
        out[f"{gal_key}_BULGE"] = (base + (1.0 - f_b) * dm).astype("f4")
        out[f"{gal_key}_DISK"] = (base - f_b * dm).astype("f4")
    return out


# @sc [decision:galaxies_and_survey.galactic_extinction_law]
def milky_way_dust(ebv: float) -> tuple[dict[str, float], dict[str, float]]:
    """Extinction in each band (mag), and the shifts of the spectral moments, behind an SFD reddening ``ebv``.

    The moments are named as in the truth file: ``B_LN`` and ``V_DCR`` of `r`, ``B_LN_HSC_G``, and ``B_LN_HSC_Z``.
    They are those of a spectrum flat in ``f_lambda``, whose ``b_ln`` in MegaCam r (0.0048) is that of the mean
    UNIONS shear galaxy.
    """
    extinction: dict[str, float] = {}
    shifts: dict[str, float] = {}
    one_micron = extinction_coefficient(np.array([9999.0, 10001.0]), np.ones(2))
    for band, curve in DUST_BANDS.items():
        lam, trans = load_bandpass(curve)
        extinction[band] = ebv * float(extinction_coefficient(10 * lam, trans, ebv_sfd=ebv))
        if band not in "rgz":
            continue
        grid = np.linspace(lam[0], lam[-1], 400)
        clear = grid * np.interp(grid, lam, trans)
        dusty = clear * 10 ** (-0.4 * ebv * np.asarray(one_micron * fitzpatrick99(10 * grid) / fitzpatrick99(1e4)))
        change = dusty / dusty.sum() - clear / clear.sum()
        shifts["B_LN" if band == "r" else f"B_LN_HSC_{band.upper()}"] = float(-np.sum(change * np.log(grid)))
        if band == "r":
            v_dcr = [
                chromatic_psf_moments(
                    grid, w / w.sum(), fwhm_ref_arcsec=1.0, lam_ref_nm=644.20, zenith_deg=45.0, **MAUNAKEA_AIR
                ).dcr_var_arcsec2
                for w in (clear, dusty)
            ]
            shifts["V_DCR"] = float(v_dcr[1] - v_dcr[0])
    return extinction, shifts


def dust_changes(ebv: np.ndarray) -> dict[str, np.ndarray]:
    """What `milky_way_dust` adds to the magnitudes and spectral moments of galaxies behind the reddening ``ebv`` of each."""
    if not ebv.any():
        return {}
    nodes = np.linspace(0, ebv.max(), 9)[1:]
    found = [{"MAG": a["r"]} | shifts | {f"MAG_{b}": a[b] for b in "ugiz"} for a, shifts in map(milky_way_dust, nodes)]
    return {k: np.interp(ebv, [0, *nodes], [0, *(f[k] for f in found)]) for k in found[0]}


# @sc [decision:images_and_psf.star_colors]
def like_real_stars(mag_r: np.ndarray, table: Any, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """``u``, ``g``, ``i`` and ``z`` of stars, each with the colors of a real star of nearly its `r` magnitude.

    ``table`` holds ``star_r``, sorted, and ``star_ur``, ``star_gr``, ``star_ri`` and ``star_rz``. Each star draws from the
    ``STAR_COLOR_NEIGHBORS`` rows around its magnitude, or from as many at the end of the table. Applies ``STAR_COLOR_EXT_TIE`` unless ``table`` already declares
    ``star_locus_external_tie``.
    """
    window = min(STAR_COLOR_NEIGHBORS, len(table["star_r"]))
    first = np.clip(np.searchsorted(table["star_r"], mag_r) - window // 2, 0, len(table["star_r"]) - window)
    k = first + rng.integers(0, window, len(mag_r))
    already_tied = "star_locus_external_tie" in table and bool(np.asarray(table["star_locus_external_tie"]).item())
    tie = {b: 0.0 for b in "ugiz"} if already_tied else STAR_COLOR_EXT_TIE
    return {
        "u": mag_r + table["star_ur"][k] + tie["u"],
        "g": mag_r + table["star_gr"][k] + tie["g"],
        "i": mag_r - table["star_ri"][k] + tie["i"],
        "z": mag_r - table["star_rz"][k] + tie["z"],
    }


def sample_stars(
    cfg: dict[str, Any],
    count: int,
    rng: np.random.Generator,
    *,
    with_colors: bool = False,
    real: Any = None,
) -> tuple[str, dict[str, np.ndarray]]:
    """Sample stars from the matching TRILEGAL field, adding five-band colors and spectral moments when ``with_colors``.

    With the table ``real``, colors are those of real stars (`like_real_stars`) and not TRILEGAL's, whose red dwarfs are
    too blue and too few.
    """
    pops = np.load(cfg["star_magnitudes"])
    pop = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    if with_colors:
        tri_path = Path(cfg["star_magnitudes"]).parents[1] / "skills/stars" / f"trilegal_9band_{pop}_10deg2_default.feather"
        if tri_path.is_file():
            from pyarrow import feather

            t = feather.read_table(tri_path, columns=["u", "g", "r", "i", "Z"])
            r_all = t["r"].to_numpy()
            keep = (r_all >= 17.5) & (r_all < 26.0)
            idx = rng.integers(0, int(keep.sum()), count)
            u, g, r, i, z = (t[c].to_numpy()[keep][idx].astype("f4") for c in ("u", "g", "r", "i", "Z"))
            if real is not None and "star_r" in real:
                u, g, i, z = (m.astype("f4") for m in like_real_stars(r, real, np.random.default_rng([cfg["seed"], 6])).values())
            b_ln, v_dcr = star_spectral_moments(r_i=r - i, g_r=g - r)
            bp_rp = star_bp_rp_from_bln(b_ln, mag_r=r)  # as Gaia measures it, biased for faint stars
            true_bp_rp = star_bp_rp_from_bln(b_ln)
            return pop, {
                "MAG": r,
                "MAG_u": u,
                "MAG_g": g,
                "MAG_i": i,
                "MAG_z": z,
                "BP_RP": bp_rp.astype("f4"),
                "B_LN": b_ln.astype("f4"),
                "V_DCR": v_dcr.astype("f4"),
            } | {f"B_LN_HSC_{b.upper()}": subaru_star_moments(b, true_bp_rp).astype("f4") for b in SUBARU_LAM_REF_NM}
    return pop, {"MAG": rng.choice(pops[pop], count).astype("f4")}


# @sc [decision:images_and_psf.unresolved_binaries]
def split_into_pairs(
    x: np.ndarray, y: np.ndarray, stars: dict[str, np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Make some stars two, at the rate of close pairs in Gaia DR4, and append the fainter ones.

    ``x`` and ``y`` are in arcsec. A pair keeps the star's light in every band and its center, and both stars have
    its color. ``PAIR`` is the row of a star's companion, or -1.
    """
    near, far = np.power(PAIR_SEPARATIONS, PAIR_SLOPE)
    i = np.flatnonzero(rng.uniform(size=len(x)) < PAIR_RATE * PAIR_MAX_DMAG * (far - near) / PAIR_SLOPE)
    separation = rng.uniform(far, near, len(i)) ** (1 / PAIR_SLOPE)
    angle = rng.uniform(0, 2 * np.pi, len(i))
    fainter = 1 / (1 + 10 ** (0.4 * rng.uniform(0, PAIR_MAX_DMAG, len(i))))  # its share of the light
    pair = np.full(len(x) + len(i), -1)
    pair[i], pair[len(x) :] = np.arange(len(x), len(pair)), i
    moved = []
    for at, step in ((x, separation * np.cos(angle)), (y, separation * np.sin(angle))):
        at = np.append(at, at[i] + (1 - fainter) * step)
        at[i] -= fainter * step
        moved.append(at)
    out = {k: np.append(v, v[i]) for k, v in stars.items()}
    for k in out:
        if k.startswith("MAG"):
            out[k][i] -= 2.5 * np.log10(1 - fainter)
            out[k][len(x) :] -= 2.5 * np.log10(fainter)
    return *moved, out | {"PAIR": pair}


def quarter_turns(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
    """Galaxies as catalogued and turned by 90 degrees, each under sky noise and its negative."""
    group = friends_of_friends(x, y, 2.5, anchor=mag < R_ANCHOR)
    x90, y90 = quarter_turn(x, y, flux, group)
    columns = {"X90": x90, "Y90": y90, "G1_90": -e1, "G2_90": -e2}
    if disk is not None:
        columns |= {"DISK_G1_90": -disk[0], "DISK_G2_90": -disk[1]}
    if bulge is not None:
        columns |= {"BG1_90": -bulge[0], "BG2_90": -bulge[1]}
    layers = {"0": (["X0", "Y0", "G1", "G2"], None), "90": (["X90", "Y90", "G1_90", "G2_90"], None)}
    return group, columns, layers, {arm: ([angle], sign) for arm, (angle, sign) in ARMS.items()}


def slices(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
    """One redshift slice sheared at a time (``z0p``, ``z0m``, ... ``z5m``) and all of them (``allp``, ``allm``)."""
    group = friends_of_friends(x, y, 4.0, anchor=mag < R_ANCHOR, z=z)
    columns = {"SLICE": np.digitize(z, SLICES)}
    layers, n = {}, range(N_SLICES)
    for name, g in (("p", SHEAR), ("m", -SHEAR)):
        moved = shear_in_groups(x, y, e1, e2, flux, group, g, g)
        columns |= {f"{k}_{name}": v for k, v in zip(("X", "Y", "G1", "G2"), moved)}
        if disk is not None:
            dg1, dg2 = compose_ellipticity(disk[0], disk[1], g, g)
            columns |= {f"DISK_G1_{name}": dg1, f"DISK_G2_{name}": dg2}
        if bulge is not None:
            bg1, bg2 = compose_ellipticity(bulge[0], bulge[1], g, g)
            columns |= {f"BG1_{name}": bg1, f"BG2_{name}": bg2}
        layers |= {f"{s}{name}": ([f"X_{name}", f"Y_{name}", f"G1_{name}", f"G2_{name}"], s) for s in n}
    layers |= {f"{s}0": (["X0", "Y0", "G1", "G2"], s) for s in n}
    arms = {f"z{s}{name}": ([f"{t}{name if t == s else 0}" for t in n], 1) for s in n for name in "pm"}
    return group, columns, layers, arms | {f"all{name}": ([f"{t}{name}" for t in n], 1) for name in "pm"}


def shears(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
    """Every galaxy sheared by +-0.025 in one component (``1p2z``, ``1m2z``, ``1z2p``, ``1z2m``), each close group about its centre."""
    group = friends_of_friends(x, y, 4.0, anchor=mag < R_ANCHOR)
    columns, layers = {}, {}
    for arm, g in {"1p2z": (SHEAR, 0.0), "1m2z": (-SHEAR, 0.0), "1z2p": (0.0, SHEAR), "1z2m": (0.0, -SHEAR)}.items():
        names = [f"{k}_{arm}" for k in ("X", "Y", "G1", "G2")]
        columns |= dict(zip(names, shear_in_groups(x, y, e1, e2, flux, group, *g)))
        if disk is not None:
            dg1, dg2 = compose_ellipticity(disk[0], disk[1], *g)
            columns |= {f"DISK_G1_{arm}": dg1, f"DISK_G2_{arm}": dg2}
        if bulge is not None:
            bg1, bg2 = compose_ellipticity(bulge[0], bulge[1], *g)
            columns |= {f"BG1_{arm}": bg1, f"BG2_{arm}": bg2}
        layers[arm] = (names, None)
    return group, columns, layers, {arm: ([arm], 1) for arm in layers}


_ARM_MODES: dict[str, Callable] = {
    "shears": shears,
    "slices": slices,
    "quarter_turns": quarter_turns,
}


def resolve_counts_path(
    cfg: dict[str, Any],
    counts: str | Path | None = None,
    no_counts: bool = False,
    *,
    kit_dir: str | Path | None = None,
) -> str | None:
    """Deep-counts table to apply: explicit ``counts``, block ``counts``, or ``kit_dir/kit`` default."""
    if no_counts:
        return None
    if counts:
        return str(counts)
    base = Path(kit_dir) if kit_dir is not None else Path(os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims"))
    kit = base / "kit"
    if cfg.get("counts"):
        p = Path(cfg["counts"])
        return str(p if p.is_absolute() else kit / p)
    table = kit / DEFAULT_COUNTS_NAME
    if table.is_file():
        return str(table)
    raise FileNotFoundError(f"No table of deep counts and colors at {table}; pass counts=TABLE or no_counts=True.")


def _abs_galactic_lat_deg(ra_deg: float, dec_deg: float) -> float:
    """Absolute IAU J2000 Galactic latitude ``|b|`` [deg] at ``(ra_deg, dec_deg)``."""
    ra_rad = np.deg2rad(float(ra_deg))
    dec_rad = np.deg2rad(float(dec_deg))
    sin_b = (
        np.sin(dec_rad) * np.sin(_NGP_DEC_RAD)
        + np.cos(dec_rad) * np.cos(_NGP_DEC_RAD) * np.cos(ra_rad - _NGP_RA_RAD)
    )
    return float(np.abs(np.rad2deg(np.arcsin(np.clip(sin_b, -1.0, 1.0)))))


def _invert_gaia_bp0(gi: np.ndarray, g_bin: np.ndarray, gaia_zp: Any) -> np.ndarray:
    """Invert dereddened ``g_0 - i_0`` onto ``gaia_zp.BPRP_KNOTS`` per ``G_0`` bin, extrapolating redward of the table."""
    bp_out = np.empty_like(gi, dtype=np.float64)
    knots = gaia_zp.BPRP_KNOTS
    for q in range(gaia_zp.LOCUS_TABLES["g"].shape[0]):
        iq = g_bin == q
        if not np.any(iq):
            continue
        lgi = gaia_zp.LOCUS_TABLES["g"][q] - gaia_zp.LOCUS_TABLES["i"][q]
        ord_idx = np.argsort(lgi, kind="stable")
        lgi_s, kn_s = lgi[ord_idx], knots[ord_idx]
        val = np.interp(gi[iq], lgi_s, kn_s)
        hi = gi[iq] > lgi_s[-1]
        if np.any(hi):
            slope_hi = (lgi_s[-1] - lgi_s[-5]) / (kn_s[-1] - kn_s[-5])
            val[hi] = kn_s[-1] + (gi[iq][hi] - lgi_s[-1]) / max(slope_hi, 0.5)
        bp_out[iq] = val
    return bp_out


def _pre_tie_locus_shifts(star_table: Any, gaia_zp: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Measure the per-``G_0``-bin median locus offset of an untied star table against ``gaia_zp.LOCUS_TABLES``."""
    r = np.asarray(star_table["star_r"], dtype=np.float64)
    r0 = r - _STAR_EXT_COEFF["r"] * STAR_COLOR_REF_EBV
    colors0 = {
        "u": np.asarray(star_table["star_ur"], dtype=np.float64) + STAR_COLOR_EXT_TIE["u"] - (_STAR_EXT_COEFF["u"] - _STAR_EXT_COEFF["r"]) * STAR_COLOR_REF_EBV,
        "g": np.asarray(star_table["star_gr"], dtype=np.float64) + STAR_COLOR_EXT_TIE["g"] - (_STAR_EXT_COEFF["g"] - _STAR_EXT_COEFF["r"]) * STAR_COLOR_REF_EBV,
        "i": -np.asarray(star_table["star_ri"], dtype=np.float64) + STAR_COLOR_EXT_TIE["i"] - (_STAR_EXT_COEFF["i"] - _STAR_EXT_COEFF["r"]) * STAR_COLOR_REF_EBV,
        "z": -np.asarray(star_table["star_rz"], dtype=np.float64) + STAR_COLOR_EXT_TIE["z"] - (_STAR_EXT_COEFF["z"] - _STAR_EXT_COEFF["r"]) * STAR_COLOR_REF_EBV,
    }
    gi0 = colors0["g"] - colors0["i"]
    bp0 = _invert_gaia_bp0(gi0, np.full(len(r), 2, dtype=np.int64), gaia_zp)
    g0 = gaia_g_from_r(r0, bp0)
    g_bin = np.clip(np.digitize(g0, gaia_zp.G_EDGES) - 1, 0, len(gaia_zp.G_EDGES) - 2)
    bp0 = _invert_gaia_bp0(gi0, g_bin, gaia_zp)

    g_edges = np.asarray(gaia_zp.G_EDGES, dtype=np.float64)
    n_bins = len(g_edges) - 1
    bin_centers = 0.5 * (g_edges[:-1] + g_edges[1:])
    knots = np.append(bin_centers, g_edges[-1] + 0.7)
    in_loc = (r0 > gaia_zp.R_MAG_MIN) & (r0 < gaia_zp.R_MAG_MAX) & (bp0 > gaia_zp.BPRP_MIN) & (bp0 < gaia_zp.BPRP_MAX)
    shifts: dict[str, np.ndarray] = {}
    for b in "ugiz":
        vals = np.full(n_bins, np.nan, dtype=np.float64)
        for q in range(n_bins):
            iq = in_loc & (g0 >= g_edges[q]) & (g0 < g_edges[q + 1])
            if iq.sum() >= 30:
                pred = np.interp(bp0[iq], gaia_zp.BPRP_KNOTS, gaia_zp.LOCUS_TABLES[b][q])
                vals[q] = float(np.median(colors0[b][iq] - pred))
        valid = np.isfinite(vals)
        vals = np.interp(bin_centers, bin_centers[valid], vals[valid]) if valid.any() else np.zeros(n_bins)
        shifts[b] = np.append(vals, 0.0)
    return knots, shifts


def _star_dust_fraction(r0: np.ndarray, ri0: np.ndarray, abs_b_deg: float) -> np.ndarray:
    """Fraction of the full SFD dust column in front of each star for an exponential dust disk of scale height ``STAR_DUST_SCALE_HEIGHT_PC``."""
    ri_c = np.clip(ri0, 0.2, 2.0)
    m_r_abs = 4.0 + 11.86 * ri_c - 10.74 * ri_c**2 + 5.99 * ri_c**3 - 1.20 * ri_c**4
    d_pc = 10.0 ** (0.2 * (r0 - m_r_abs) + 1.0)
    z_pc = d_pc * float(np.sin(np.deg2rad(max(float(abs_b_deg), 5.0))))
    return np.where(ri0 > 0.5, 1.0 - np.exp(-z_pc / STAR_DUST_SCALE_HEIGHT_PC), 1.0)


# @sc [decision:images_and_psf.star_colors]
def _apply_star_dust_and_bprp(
    star_cols: dict[str, np.ndarray],
    star_ebv: np.ndarray,
    *,
    abs_b_deg: float | None = None,
    star_table: Any = None,
) -> dict[str, np.ndarray]:
    """Align star colors to ShapePipe's 2D Gaia stellar locus, apply Galactic-latitude ``u`` metallicity and 3D dust, and derive ``BP_RP`` and spectral moments."""
    from tael import colour_term

    out = dict(star_cols)
    out["EBV"] = star_ebv.astype("f4")
    if "MAG_g" not in out or "MAG_i" not in out:
        return out
    r = out["MAG"].astype(np.float64)
    r0 = r - _STAR_EXT_COEFF["r"] * star_ebv
    m0 = {
        b: out[f"MAG_{b}"].astype(np.float64) - (_STAR_EXT_COEFF[b] - _STAR_EXT_COEFF["r"]) * STAR_COLOR_REF_EBV
        for b in "ugiz"
        if f"MAG_{b}" in out
    }
    try:
        from shapepipe.modules.tractor_package import gaia_zp

        gi0 = m0["g"] - m0["i"]
        bp0 = _invert_gaia_bp0(gi0, np.full(len(r), 2, dtype=np.int64), gaia_zp)
        g0_est = gaia_g_from_r(r0, bp0)
        g_bin = np.clip(np.digitize(g0_est, gaia_zp.G_EDGES) - 1, 0, len(gaia_zp.G_EDGES) - 2)
        bp0 = _invert_gaia_bp0(gi0, g_bin, gaia_zp)

        already_tied = (
            star_table is not None
            and "star_locus_external_tie" in star_table
            and bool(np.asarray(star_table["star_locus_external_tie"]).item())
        )
        if star_table is not None and not already_tied and "star_r" in star_table:
            g_knots, shifts = _pre_tie_locus_shifts(star_table, gaia_zp)
            for b in m0:
                if b in shifts:
                    m0[b] = m0[b] - np.interp(g0_est, g_knots, shifts[b])
            bp0 = _invert_gaia_bp0(m0["g"] - m0["i"], g_bin, gaia_zp)

        if abs_b_deg is not None and "u" in m0:
            m0["u"] = m0["u"] + float(np.polyval(gaia_zp.U_GALB_POLY, abs_b_deg))

        f_dust = _star_dust_fraction(r0, r - m0["i"], abs_b_deg) if abs_b_deg is not None else np.ones_like(star_ebv)
        eff_ebv = star_ebv * f_dust
        for b, val0 in m0.items():
            out[f"MAG_{b}"] = (val0 + (_STAR_EXT_COEFF[b] - _STAR_EXT_COEFF["r"]) * eff_ebv).astype("f4")
        bp_rp = bp0 + gaia_zp.GAIA_E_BPRP * eff_ebv
        b_ln, v_dcr, _ = colour_term.gaia_star_spectral_moments(bp_rp, mag_r=None)
    except ImportError:
        f_dust = _star_dust_fraction(r0, r - m0["i"], abs_b_deg) if abs_b_deg is not None else np.ones_like(star_ebv)
        eff_ebv = star_ebv * f_dust
        for b, val0 in m0.items():
            out[f"MAG_{b}"] = (val0 + (_STAR_EXT_COEFF[b] - _STAR_EXT_COEFF["r"]) * eff_ebv).astype("f4")
        b_ln, v_dcr = star_spectral_moments(
            r_i=r - out["MAG_i"].astype(np.float64), g_r=out["MAG_g"].astype(np.float64) - r
        )
        bp_rp = star_bp_rp_from_bln(b_ln, mag_r=r)
    out["BP_RP"] = bp_rp.astype("f4")
    out["B_LN"] = b_ln.astype("f4")
    out["V_DCR"] = v_dcr.astype("f4")
    for b in SUBARU_LAM_REF_NM:
        out[f"B_LN_HSC_{b.upper()}"] = subaru_star_moments(b, bp_rp).astype("f4")
    return out


# Empirical SKiLLS -> real UNIONS morphology, size, and radial ellipticity transform over
# (mag_r, circularized HLR [arcsec]), calibrated against real UNIONS tiles at r < 24.5.
# Bright compact-to-medium galaxies are smaller, rounder, higher-n spheroids than SKiLLS;
# faint and resolved galaxies are diskier (lower n) with a broader high-ellipticity tail mapped
# via a smooth monotone softened hyperbolic-rapidity warp
# eta_out = a * eta_in * ((eta_in + eta_c) / (eta_0 + eta_c))**(gamma - 1).
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_MAG_KNOTS = (20.0, 21.5, 22.5, 23.5, 24.25)
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_HLR_KNOTS = (0.16, 0.23, 0.32, 0.44, 0.62, 0.90)
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_HLR_SCALE = (
    (0.78, 0.75, 0.66, 0.64, 0.68, 0.76),
    (0.96, 0.95, 0.93, 0.92, 0.90, 0.92),
    (0.96, 0.96, 0.94, 0.92, 0.90, 0.90),
    (0.95, 0.96, 0.96, 0.94, 0.91, 0.89),
    (0.94, 0.98, 0.98, 0.97, 0.95, 0.92),
)
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_N_SCALE = (
    (1.45, 1.85, 2.30, 1.90, 1.05, 0.40),
    (1.55, 1.90, 1.75, 1.05, 0.60, 0.42),
    (1.75, 1.62, 1.02, 0.60, 0.48, 0.52),
    (1.40, 1.12, 0.68, 0.49, 0.44, 0.42),
    (1.20, 0.88, 0.68, 0.45, 0.35, 0.34),
)
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_E_SCALE = (
    (0.67, 0.65, 0.70, 0.94, 1.16, 1.25),
    (0.72, 0.70, 0.76, 0.97, 1.16, 1.25),
    (0.76, 0.83, 0.90, 1.14, 1.20, 1.19),
    (0.84, 0.85, 0.96, 1.08, 1.09, 1.06),
    (0.93, 0.93, 1.05, 1.06, 1.03, 1.00),
)
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_E_GAMMA = (1.06, 1.10, 1.12, 1.10, 1.04, 1.02)
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_E_PIVOT = 0.35
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_E_SOFT = 0.16
# @sc [decision:images_and_psf.real_galaxy_morphology]
MORPH_E_MAX = 0.84


def _interp_2d_morph(
    mag_r: np.ndarray,
    hlr: np.ndarray,
    grid: tuple[tuple[float, ...], ...],
) -> np.ndarray:
    """Bilinearly interpolate a ``(len(MORPH_MAG_KNOTS), len(MORPH_HLR_KNOTS))`` scale grid with edge clamping."""
    m_knots = np.asarray(MORPH_MAG_KNOTS, dtype=np.float64)
    h_knots = np.asarray(MORPH_HLR_KNOTS, dtype=np.float64)
    g = np.asarray(grid, dtype=np.float64)
    m = np.clip(mag_r, m_knots[0], m_knots[-1])
    h = np.clip(hlr, h_knots[0], h_knots[-1])
    im = np.clip(np.searchsorted(m_knots, m, side="right") - 1, 0, len(m_knots) - 2)
    ih = np.clip(np.searchsorted(h_knots, h, side="right") - 1, 0, len(h_knots) - 2)
    tm = (m - m_knots[im]) / (m_knots[im + 1] - m_knots[im])
    th = (h - h_knots[ih]) / (h_knots[ih + 1] - h_knots[ih])
    v0 = (1.0 - th) * g[im, ih] + th * g[im, ih + 1]
    v1 = (1.0 - th) * g[im + 1, ih] + th * g[im + 1, ih + 1]
    return (1.0 - tm) * v0 + tm * v1


# @sc [decision:images_and_psf.real_galaxy_morphology]
def like_real_profiles_and_shapes(
    hlr: np.ndarray,
    sersic_n: np.ndarray,
    q: np.ndarray,
    mag_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adjust SKiLLS sizes, Sérsic indices, and axis ratios vs ``(mag_r, hlr)`` to match real UNIONS galaxies.

    Applies smooth bilinear rescaling to circularized ``hlr`` and ``sersic_n``, and a strictly monotone
    softened hyperbolic-rapidity warp
    ``eta_out = a * eta_in * ((eta_in + eta_c) / (eta_0 + eta_c))**(gamma - 1)`` (with
    ``eta_0 = atanh(MORPH_E_PIVOT)``, ``eta_c = MORPH_E_SOFT``) so the full radial ``p(|g|)``
    distribution matches real tiles with finite positive slope at ``e = 0``. Preserves the rank order
    of ``sersic_n`` at fixed ``(mag_r, hlr)`` (keeping ``COLOR_MORPH_RHO`` intact) and clips ``hlr``
    to ``[0.04, 10.0]`` arcsec, ``sersic_n`` to ``[0.3, 6.2]``, and ``q`` to ``[0.04, 1.0]``.
    """
    hlr_a = np.asarray(hlr, dtype=np.float64)
    n_a = np.asarray(sersic_n, dtype=np.float64)
    q_a = np.clip(np.asarray(q, dtype=np.float64), 0.04, 1.0)
    mag_a = np.full_like(hlr_a, 23.0) if mag_r is None else np.asarray(mag_r, dtype=np.float64)
    hlr_scale = _interp_2d_morph(mag_a, hlr_a, MORPH_HLR_SCALE)
    n_scale = _interp_2d_morph(mag_a, hlr_a, MORPH_N_SCALE)
    e_scale = _interp_2d_morph(mag_a, hlr_a, MORPH_E_SCALE)
    e_gamma = np.interp(hlr_a, MORPH_HLR_KNOTS, MORPH_E_GAMMA)

    hlr_out = np.clip(hlr_a * hlr_scale, 0.04, 10.0)
    n_out = np.clip(n_a * n_scale, 0.3, 6.2)
    e_in = (1.0 - q_a) / (1.0 + q_a)
    eta_0 = np.arctanh(MORPH_E_PIVOT)
    eta_in = np.arctanh(np.clip(e_in, 0.0, 0.95))
    eta_out = e_scale * eta_in * np.power((eta_in + MORPH_E_SOFT) / (eta_0 + MORPH_E_SOFT), e_gamma - 1.0)
    e_out = np.clip(np.tanh(eta_out), 0.0, MORPH_E_MAX)
    q_out = np.clip((1.0 - e_out) / (1.0 + e_out), 0.04, 1.0)
    return hlr_out, n_out, q_out


# @sc [decision:images_and_psf.close_companions]
def build_truth(
    cfg: dict[str, Any],
    out: str | Path,
    *,
    dust_map: str | Path,
    mode: str = "shears",
    make_arms: Callable | None = None,
    counts: str | Path | None = None,
    colors: str | Path | None = None,
    bulge_disk: bool = True,
    binaries: bool = True,
    match_real_morphology: bool = True,
    dust_mismatch: bool = False,
    companions: bool | Any = True,
) -> dict[str, Any]:
    """Generate the truth ``.npz`` for one block and write it to ``out``.

    Parameters
    ----------
    cfg
        Block description dict (tiles, tile_centres, exposure_corners, star_density, seed,
        patch_centre, skills, star_magnitudes). ``quarter_turns`` turns the galaxy catalog
        that many times by 90 degrees about the patch's center.
    out
        Output ``.npz`` path.
    dust_map
        HEALPix map of E(B-V), the one that ShapePipe corrects the fluxes with.
    mode
        Arm layout name: ``"shears"`` (default), ``"slices"``, or ``"quarter_turns"``. Ignored
        when ``make_arms`` is supplied explicitly.
    make_arms
        Optional arm-builder callable overriding ``mode``.
    counts
        Path to the COSMOS2020+CANDELS deep-counts (and five-band color) ``.npz`` table, or ``None``.
    colors
        Optional separate COSMOS2020 color table ``.npz`` path.
    bulge_disk
        Whether to decompose galaxies into band-dependent redder bulge + bluer disk components.
    binaries
        Whether some stars are close pairs (`split_into_pairs`); the others stay the same.
    """
    if make_arms is None:
        if mode not in _ARM_MODES:
            raise ValueError(f"mode must be one of {tuple(_ARM_MODES)}, got {mode!r}")
        make_arms = _ARM_MODES[mode]

    centre = sky_centre(cfg["tile_centres"])
    plane, patch = tangent_plane(*centre), tangent_plane(*cfg["patch_centre"])
    chips = [np.array(c) for c in cfg["exposure_corners"].values()]
    half = max(np.abs(plane.all_world2pix(c, 0)).max() for c in chips) + 0.05

    g = read_skills(cfg["skills"], cfg["patch_centre"], half)
    x, y = patch.all_world2pix(np.stack([g.pop("ra"), g.pop("dec")], 1), 0).T
    for _ in range(cfg.get("quarter_turns", 0)):
        x, y, g["PA"] = -y, x, g["PA"] + 90
    counts_table = np.load(counts) if counts else None
    if counts_table is not None:
        g, x, y = like_deep_counts(g, x, y, counts_table, np.random.default_rng([cfg["seed"], 2]))
    from narcissus.images.five_band.companions import apply_five_band_companions, resolve_companion_model

    companion_model = resolve_companion_model(companions)
    if companion_model is not None:
        g, x, y, _, _ = apply_five_band_companions(
            g, x, y, np.random.default_rng([cfg["seed"], 9]), model=companion_model
        )
    keep = near_exposures(plane, x, y, chips)
    g = {k: v[keep] for k, v in g.items()}
    x, y = x[keep] * 3600, y[keep] * 3600
    q = np.clip(g["Q"], 0.04, 1.0)
    hlr = g["RE"] * np.sqrt(q)
    sersic_n = np.clip(g["N"], 0.3, 6.2)
    if match_real_morphology:
        hlr, sersic_n, q = like_real_profiles_and_shapes(hlr, sersic_n, q, g["MAG"])
    e = (1 - q) / (1 + q)
    e1, e2 = e * np.cos(np.radians(2 * g["PA"])), e * np.sin(np.radians(2 * g["PA"]))
    if bulge_disk:
        bd = bulge_disk_parameters(hlr, sersic_n, q, g["PA"])
        disk_e = (bd["disk_e1"], bd["disk_e2"])
        bulge_e = (bd["bulge_e1"], bd["bulge_e2"])
    else:
        disk_e = bulge_e = None
    group, columns, layers, arms = make_arms(
        x, y, e1, e2, 10 ** (-0.4 * (g["MAG"] - 30)), g["MAG"], g["Z"], disk=disk_e, bulge=bulge_e
    )
    size = np.bincount(group)[group]
    gal = (
        {
            "X0": x,
            "Y0": y,
            "MAG": g["MAG"],
            "Z": g["Z"],
            "HLR": hlr,
            "N": sersic_n,
            "G1": e1,
            "G2": e2,
            "GROUP_SIZE": size,
            "SKILLS_INDEX": g["SKILLS_INDEX"],
        }
        | columns
    )
    if bulge_disk:
        gal |= {
            "BULGE_FRAC": bd["bulge_frac_r"],
            "BULGE_HLR": bd["bulge_hlr"],
            "DISK_HLR": bd["disk_hlr"],
            "BULGE_N": bd["bulge_n"],
            "DISK_N": bd["disk_n"],
            "DISK_G1": bd["disk_e1"],
            "DISK_G2": bd["disk_e2"],
            "BG1": bd["bulge_e1"],
            "BG2": bd["bulge_e2"],
        }
    color_table = (
        np.load(colors)
        if colors
        else (counts_table if (counts_table is not None and "col_r" in counts_table.files) else None)
    )
    if color_table is not None:
        gal |= like_deep_colors(g["MAG"], g["Z"], sersic_n, color_table, np.random.default_rng([cfg["seed"], 4]), hlr)
        if bulge_disk:
            gal |= bulge_disk_chromatic_moments(g["Z"], gal["BULGE_FRAC"], gal, color_table)
    from shapepipe.modules.tractor_package.tile import lookup_ebv

    gal_ebv_map = lookup_ebv(*plane.all_pix2world(np.stack([x, y], 1) / 3600, 0).T, dust_map).astype(float)
    assert np.isfinite(gal_ebv_map).all(), f"{dust_map} has no dust at some of the galaxies"
    if dust_mismatch:
        from narcissus.images.artifacts import perturb_ebv

        gal["EBV_MAP"] = gal_ebv_map
        gal["EBV"] = perturb_ebv(gal_ebv_map, [cfg["seed"], 8])
    else:
        gal["EBV"] = gal_ebv_map
    shift = dust_changes(gal["EBV"])
    gal |= {k: gal[k] + v for k, v in shift.items() if k in gal}
    for k, v in shift.items():
        for suffix in ("_BULGE", "_DISK"):
            if f"{k}{suffix}" in gal:
                gal[f"{k}{suffix}"] = gal[f"{k}{suffix}"] + v
    print(f"Milky Way dust, median E(B-V) = {np.median(gal['EBV']):.4f}: " + ", ".join(f"{k} {np.median(v):+.3g}" for k, v in shift.items()))
    gal = {k: v.astype("i4" if v.dtype.kind == "i" else "f4") for k, v in gal.items()}

    rng = np.random.default_rng([cfg["seed"], 1])
    n = rng.poisson(cfg["star_density"] * (2 * half) ** 2)
    sx, sy = rng.uniform(-half, half, (2, n))
    on = near_exposures(plane, sx, sy, chips)
    pop, star_cols = sample_stars(cfg, int(on.sum()), rng, with_colors=color_table is not None, real=color_table)
    star_ebv_map = lookup_ebv(*plane.all_pix2world(np.stack([sx[on], sy[on]], 1), 0).T, dust_map).astype(float)
    assert np.isfinite(star_ebv_map).all(), f"{dust_map} has no dust at some of the stars"
    if dust_mismatch:
        from narcissus.images.artifacts import perturb_ebv

        star_ebv = perturb_ebv(star_ebv_map, [cfg["seed"], 8])
        star_cols["EBV_MAP"] = star_ebv_map.astype("f4")
    else:
        star_ebv = star_ebv_map
    abs_b = _abs_galactic_lat_deg(float(centre[0]), float(centre[1]))
    star_cols = _apply_star_dust_and_bprp(star_cols, star_ebv, abs_b_deg=abs_b, star_table=color_table)
    sx, sy = 3600 * sx[on], 3600 * sy[on]
    if binaries:
        sx, sy, star_cols = split_into_pairs(sx, sy, star_cols, np.random.default_rng([cfg["seed"], 5]))

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        **{f"gal_{k}": v for k, v in gal.items()},
        arms=json.dumps({"layers": layers, "arms": arms}),
        centre=centre,
        star_X=sx.astype("f4"),
        star_Y=sy.astype("f4"),
        **{f"star_{k}": v for k, v in star_cols.items()},
    )
    tags = []
    if color_table is not None:
        tags.append("COSMOS2020 colors")
    if bulge_disk:
        tags.append("bulge+disk")
    if "BP_RP" in star_cols:
        tags.append("star bp_rp")
    suffix = f" [{', '.join(tags)}]" if tags else ""
    print(
        f"{len(x)} galaxies ({(size > 1).mean():.2f} in groups, largest {size.max()}); "
        f"{on.sum()} stars from {pop}, {len(sx) - on.sum()} of them close pairs; arms {' '.join(arms)}{suffix}"
    )
    return {
        "out": out_path,
        "n_galaxies": len(x),
        "n_stars": len(sx),
        "star_pop": pop,
        "arms": list(arms),
    }
