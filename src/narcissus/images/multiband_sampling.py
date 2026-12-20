"""6-band UNIONS (`u, g, r, i, z, z2`) population and chromatic truth sampler.

Draws Blanton & Roweis (2007) blue/red galaxies with bulge-plus-disc colour gradients,
Pickles main-sequence stars, optional faint undetected background galaxies, PhotoPipe
extinction, and exact photon-weighted MegaCam `r.MP9602` chromatic moments
`(b_ln_true, v_dcr_true)` packaged in `MultibandTruthCatalog`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from scipy.spatial import cKDTree

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.images.sampling import _tile_object_id_base, build_seed_manifest

__all__ = [
    "CHROM_LAM_REF_NM",
    "CHROM_V_DCR_REF_ARCSEC2",
    "MAUNAKEA_H2O_KPA",
    "MAUNAKEA_PRESSURE_KPA",
    "MAUNAKEA_TEMP_K",
    "MEGACAM_R_MP9602_LAM_NM",
    "MEGACAM_R_MP9602_TRANS",
    "NMGY_TO_UJY",
    "UNIONS_BANDPASS_MAP",
    "UNIONS_BANDS",
    "UNIONS_EXTINCTION_RATIOS",
    "UNIONS_TOMO_BIN_EDGES",
    "UNIONS_ZEROPOINTS",
    "MultibandTruthCatalog",
    "adu_to_ujy",
    "compute_galaxy_chromatic_moments",
    "make_multiband_paired_arms",
    "maunakea_refraction_arcsec",
    "native_object_id",
    "nmgy_to_adu",
    "sample_multiband_tile",
]


# ---------------------------------------------------------------------------
# 6-Band UNIONS (u, g, r, i, z, z2) Multi-Band Population & Chromatic Sampler
# ---------------------------------------------------------------------------

UNIONS_BANDS: tuple[str, ...] = ("u", "g", "r", "i", "z", "z2")
UNIONS_BANDPASS_MAP: dict[str, str] = {
    "u": "cfht_megacam-u",
    "g": "hsc2017-g",
    "r": "cfht_megacam-r",
    "i": "panstarrs-i",
    "z": "hsc2017-z",
    "z2": "panstarrs-z",
}
# Interface contract v1 zero points (AB): u/r/i/z2 = 30, g/z = 27.
UNIONS_ZEROPOINTS: dict[str, float] = {
    "u": 30.0,
    "g": 27.0,
    "r": 30.0,
    "i": 30.0,
    "z": 27.0,
    "z2": 30.0,
}
# Interface contract v1 PhotoPipe extinction ratios A_b / E(B-V).
UNIONS_EXTINCTION_RATIOS: dict[str, float] = {
    "u": 4.239,
    "g": 3.303,
    "r": 2.285,
    "i": 1.698,
    "z": 1.263,
    "z2": 1.263,
}
# Standard UNIONS 4 tomographic bin edges covering 0.10 < z < 1.20.
UNIONS_TOMO_BIN_EDGES: tuple[float, ...] = (0.10, 0.40, 0.65, 0.90, 1.20)
# 1 nanomaggy (ZP=22.5) = 3.6307805477 uJy (ZP=23.9).
NMGY_TO_UJY: float = float(10.0 ** (0.4 * (23.9 - 22.5)))

# CFHT / Maunakea site constants and SVO MegaCam r.MP9602 curve (matching shapepipe chromatic.py).
MAUNAKEA_PRESSURE_KPA: float = 61.5
MAUNAKEA_TEMP_K: float = 275.0
MAUNAKEA_H2O_KPA: float = 0.2
CHROM_LAM_REF_NM: float = 644.20
CHROM_V_DCR_REF_ARCSEC2: float = 47.86e-4

MEGACAM_R_MP9602_LAM_NM: np.ndarray = np.array(
    [
        553.51, 555.54, 557.56, 559.57, 561.63, 563.61, 565.61, 567.70,
        569.86, 571.94, 574.01, 576.07, 578.20, 580.25, 582.28, 584.32,
        586.40, 588.41, 590.41, 592.40, 594.45, 596.42, 598.38, 600.32,
        602.32, 604.24, 606.15, 608.11, 610.00, 611.87, 613.73, 615.64,
        617.47, 619.28, 621.09, 622.93, 624.71, 626.46, 628.21, 630.14,
        632.05, 633.97, 635.87, 637.82, 639.70, 641.58, 643.44, 645.35,
        647.20, 649.03, 650.85, 652.71, 654.51, 656.29, 658.13, 659.89,
        661.63, 663.37, 665.15, 666.85, 668.55, 670.23, 672.02, 673.82,
        675.60, 677.38, 679.20, 680.96, 682.70, 684.44, 686.22, 687.93,
        689.63, 691.32, 693.05, 694.71, 696.36, 698.05, 699.68, 701.29,
        702.89, 704.65, 706.33, 708.01, 709.68, 711.39, 713.04, 714.67,
        716.30, 717.96, 719.56, 721.15, 722.72, 724.33, 725.88, 727.42,
    ],
    dtype=np.float64,
)
MEGACAM_R_MP9602_TRANS: np.ndarray = np.array(
    [
        0.003300, 0.002738, 0.002723, 0.003251, 0.005402, 0.016706, 0.152137, 0.428175,
        0.516203, 0.511003, 0.515959, 0.524681, 0.503122, 0.501828, 0.518571, 0.521151,
        0.522946, 0.515165, 0.517717, 0.509513, 0.493245, 0.496832, 0.511831, 0.515100,
        0.515431, 0.514802, 0.508991, 0.506596, 0.503443, 0.505553, 0.508204, 0.514899,
        0.513805, 0.510567, 0.514161, 0.509479, 0.504785, 0.507682, 0.494257, 0.505950,
        0.503107, 0.507596, 0.509263, 0.512275, 0.510731, 0.507505, 0.501515, 0.499865,
        0.499250, 0.503938, 0.511925, 0.514382, 0.512462, 0.511364, 0.512137, 0.509057,
        0.504394, 0.502923, 0.506617, 0.511894, 0.515465, 0.514187, 0.510927, 0.508138,
        0.508358, 0.509264, 0.508759, 0.506249, 0.505171, 0.502527, 0.481921, 0.423924,
        0.427613, 0.473899, 0.480315, 0.484340, 0.486616, 0.495136, 0.488354, 0.487017,
        0.483200, 0.487501, 0.488770, 0.488434, 0.479464, 0.449843, 0.370803, 0.230092,
        0.103435, 0.037409, 0.014551, 0.006608, 0.003350, 0.001840, 0.001388, 0.000917,
    ],
    dtype=np.float64,
)


def native_object_id(tile_id: str, number: np.ndarray | int) -> np.ndarray | int:
    """Compute interface-contract v1 ``OBJECT_ID = 10**12 + TILE_ID * 10**6 + NUMBER``."""
    base = 10**12 + _tile_object_id_base(tile_id)
    if np.ndim(number) == 0:
        return int(base + int(number))
    return (base + np.asarray(number, dtype=np.int64)).astype(np.int64)


def nmgy_to_adu(flux_nmgy: Any, band: str, *, zeropoint: float | None = None) -> np.ndarray:
    """Convert AB nanomaggies (`ZP=22.5`) to image counts at `zeropoint` (defaults to UNIONS contract `ZP_b`)."""
    zp = UNIONS_ZEROPOINTS[band] if zeropoint is None else float(zeropoint)
    return np.asarray(flux_nmgy, dtype=np.float64) * (10.0 ** (0.4 * (zp - 22.5)))


def adu_to_ujy(
    counts: Any,
    band: str,
    extinction_mag: Any = 0.0,
    *,
    zeropoint: float | None = None,
) -> np.ndarray:
    """Convert image counts to dereddened micro-Janskys (`ZP=23.9`) at `zeropoint`."""
    zp = UNIONS_ZEROPOINTS[band] if zeropoint is None else float(zeropoint)
    ext = np.asarray(extinction_mag, dtype=np.float64)
    return np.asarray(counts, dtype=np.float64) * (10.0 ** (-0.4 * (zp - 23.9))) * (10.0 ** (0.4 * ext))


def _pixel_to_tan_radec(
    x_px: np.ndarray,
    y_px: np.ndarray,
    *,
    nx: int,
    ny: int,
    pixel_scale: float,
    ra_center: float,
    dec_center: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact gnomonic (TAN) projection from 0-based tile pixels to ICRS `(ra, dec)` [deg].

    Matches the FITS TAN WCS header with ``CRPIX = 0.5 * (n + 1)``, ``CRVAL = (ra_center, dec_center)``,
    ``CD1_1 = -pixel_scale / 3600``, and ``CD2_2 = +pixel_scale / 3600``.
    """
    cx = 0.5 * (int(nx) - 1)
    cy = 0.5 * (int(ny) - 1)
    scale_rad = math.radians(float(pixel_scale) / 3600.0)
    xi = -(np.asarray(x_px, dtype=np.float64) - cx) * scale_rad
    eta = (np.asarray(y_px, dtype=np.float64) - cy) * scale_rad
    ra0 = math.radians(float(ra_center))
    dec0 = math.radians(float(dec_center))
    sin_d0 = math.sin(dec0)
    cos_d0 = math.cos(dec0)
    denom = cos_d0 - eta * sin_d0
    ra = np.mod(np.degrees(ra0 + np.arctan2(xi, denom)), 360.0)
    dec = np.degrees(np.arctan2(sin_d0 + eta * cos_d0, np.hypot(xi, denom)))
    return ra.astype(np.float64), dec.astype(np.float64)


def maunakea_refraction_arcsec(
    lam_nm: Any,
    zenith_deg: float = 45.0,
    *,
    pressure_kpa: float = MAUNAKEA_PRESSURE_KPA,
    temp_k: float = MAUNAKEA_TEMP_K,
    h2o_kpa: float = MAUNAKEA_H2O_KPA,
) -> np.ndarray | float:
    """Filippenko (1982) / Edlen (1953) atmospheric refraction ``R(lam, z)`` [arcsec]."""
    scalar = np.ndim(lam_nm) == 0
    lam_um = np.atleast_1d(np.asarray(lam_nm, dtype=np.float64)) * 1e-3
    sig2 = 1.0 / (lam_um * lam_um)
    P = pressure_kpa * 7.50061683
    T = temp_k - 273.15
    W = h2o_kpa * 7.50061683
    nm1 = (64.328 + 29498.1 / (146.0 - sig2) + 255.4 / (41.0 - sig2)) * 1e-6
    nm1 *= P * (1.0 + (1.049 - 0.0157 * T) * 1e-6 * P) / (720.883 * (1.0 + 0.003661 * T))
    nm1 -= (0.0624 - 0.000680 * sig2) / (1.0 + 0.003661 * T) * W * 1e-6
    r0 = nm1 * (nm1 + 2.0) / (2.0 * (nm1 * nm1 + 2.0 * nm1 + 1.0))
    r_arcsec = r0 * math.tan(math.radians(float(zenith_deg))) * (180.0 * 3600.0 / math.pi)
    return float(r_arcsec[0]) if scalar else r_arcsec


_MULTIBAND_SED_CACHE: dict[str, Any] | None = None


def _madau_igm_np(lam_obs_a: Any, z: Any) -> np.ndarray:
    """Madau (1995) Lyman-series IGM transmission for observed wavelength [Angstrom]."""
    lo = np.asarray(lam_obs_a, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    tau = np.zeros_like(lo)
    for lj, aj in ((1216.0, 0.0036), (1026.0, 0.0017), (973.0, 0.0012), (950.0, 0.00093)):
        tau += np.where(lo < lj * (1.0 + z_arr), aj * (lo / lj) ** 3.46, 0.0)
    return np.exp(-tau)


def _load_unions_sed_tables_np() -> dict[str, Any]:
    """Load and cache pure-NumPy 6-band UNIONS SED flux & exact r.MP9602 chromatic moment tables."""
    global _MULTIBAND_SED_CACHE
    if _MULTIBAND_SED_CACHE is not None:
        return _MULTIBAND_SED_CACHE

    lib_path = Path(__file__).resolve().parents[1] / "galaxies" / "data" / "population_seds.npz"
    lib = np.load(lib_path, allow_pickle=False)

    dz = 0.01
    z_grid = np.arange(0.01, 3.505, dz, dtype=np.float64)  # (350,)
    omega_m, h = 0.3, 0.7
    z0 = np.concatenate([[0.0], z_grid])
    inv_e = 1.0 / np.sqrt(omega_m * (1.0 + z0) ** 3 + 1.0 - omega_m)
    hubble = 2997.92458 / h
    dc = hubble * np.cumsum(np.concatenate([[0.0], 0.5 * (inv_e[1:] + inv_e[:-1]) * dz]))[1:]
    dist_mod = 5.0 * np.log10((1.0 + z_grid) * dc * 1e5)
    d_a_mpc = dc / (1.0 + z_grid)
    arcmin2_per_sr = (180.0 * 60.0 / math.pi) ** 2
    dvdz = hubble * dc**2 * inv_e[1:] / arcmin2_per_sr

    gal_wave = lib["galaxy_wavelength"].astype(np.float64)  # Angstrom
    gal_flam = lib["galaxy_templates"].astype(np.float64)   # (5, L)
    gal_fnu = gal_flam * (gal_wave**2)[None, :]
    n_t = gal_flam.shape[0]
    n_z = z_grid.size
    n_b = len(UNIONS_BANDS)

    def _band_avg(wave_a, fnu_arr, bp_name, z_vals, igm=True):
        bp_w = lib[f"bandpass:{bp_name}:wavelength"].astype(np.float64)
        bp_r = np.maximum(lib[f"bandpass:{bp_name}:response"].astype(np.float64), 0.0)
        keep = bp_r > 0.0
        bp_w, bp_r = bp_w[keep], bp_r[keep]
        norm = float(np.trapezoid(bp_r / bp_w, bp_w))
        out = np.empty((fnu_arr.shape[0], z_vals.size), dtype=np.float64)
        for iz, zv in enumerate(z_vals):
            w_rest = bp_w / (1.0 + zv)
            tr = bp_r * (_madau_igm_np(bp_w, zv) if igm else 1.0)
            wt = tr / bp_w
            for t in range(fnu_arr.shape[0]):
                f_interp = np.interp(w_rest, wave_a, fnu_arr[t], left=0.0, right=0.0)
                out[t, iz] = np.trapezoid(f_interp * wt, bp_w) / norm
        return out

    # Normalize templates to unit rest-frame B-band flux (matching narcissus.galaxies.population)
    ref_b = _band_avg(gal_wave, gal_fnu, "bessell-B", np.zeros(1), igm=False)[:, 0]
    gal_flux_tab = np.empty((n_t, n_z, n_b), dtype=np.float64)
    for ib, b in enumerate(UNIONS_BANDS):
        gal_flux_tab[:, :, ib] = (
            (1.0 + z_grid)[None, :]
            * _band_avg(gal_wave, gal_fnu, UNIONS_BANDPASS_MAP[b], z_grid, igm=True)
            / ref_b[:, None]
        )

    # Precompute exact r.MP9602 chromatic moment integrals per template on z_grid!
    lam_g = MEGACAM_R_MP9602_LAM_NM  # nm
    tr_g = MEGACAM_R_MP9602_TRANS
    r45 = np.asarray(maunakea_refraction_arcsec(lam_g, zenith_deg=45.0), dtype=np.float64)
    dr45 = r45 - float(maunakea_refraction_arcsec(CHROM_LAM_REF_NM, zenith_deg=45.0))
    neg_ln = -np.log(lam_g / CHROM_LAM_REF_NM)

    # Normalize f_lam templates by ref_b so template weights match gal_flux_tab weights!
    gal_flam_norm = gal_flam / ref_b[:, None]
    chrom_n = np.empty((n_t, n_z), dtype=np.float64)
    chrom_m1 = np.empty((n_t, n_z), dtype=np.float64)
    chrom_r1 = np.empty((n_t, n_z), dtype=np.float64)
    chrom_r2 = np.empty((n_t, n_z), dtype=np.float64)
    gal_wave_nm = gal_wave * 0.1
    for iz, zv in enumerate(z_grid):
        w_rest_nm = lam_g / (1.0 + zv)
        igm = _madau_igm_np(lam_g * 10.0, zv)
        for t in range(n_t):
            fl = np.interp(w_rest_nm, gal_wave_nm, gal_flam_norm[t], left=0.0, right=0.0)
            rate = np.maximum(fl, 0.0) * lam_g * tr_g * igm
            chrom_n[t, iz] = np.trapezoid(rate, lam_g)
            chrom_m1[t, iz] = np.trapezoid(rate * neg_ln, lam_g)
            chrom_r1[t, iz] = np.trapezoid(rate * dr45, lam_g)
            chrom_r2[t, iz] = np.trapezoid(rate * dr45 * dr45, lam_g)

    # Pickles stars: colours relative to bessell-V + exact r.MP9602 moments
    star_wave = lib["star_wavelength"].astype(np.float64)
    star_flam = lib["star_templates"].astype(np.float64)  # (28, L)
    star_fnu = star_flam * (star_wave**2)[None, :]
    star_v = _band_avg(star_wave, star_fnu, "bessell-V", np.zeros(1), igm=False)[:, 0]
    star_colours = np.empty((star_flam.shape[0], n_b), dtype=np.float64)
    for ib, b in enumerate(UNIONS_BANDS):
        fb = _band_avg(star_wave, star_fnu, UNIONS_BANDPASS_MAP[b], np.zeros(1), igm=False)[:, 0]
        star_colours[:, ib] = -2.5 * np.log10(np.maximum(fb, 1e-30) / np.maximum(star_v, 1e-30))

    star_wave_nm = star_wave * 0.1
    star_bln = np.empty(star_flam.shape[0], dtype=np.float64)
    star_vdcr = np.empty(star_flam.shape[0], dtype=np.float64)
    for s in range(star_flam.shape[0]):
        fl = np.interp(lam_g, star_wave_nm, star_flam[s], left=0.0, right=0.0)
        rate = np.maximum(fl, 0.0) * lam_g * tr_g
        tot = max(float(np.trapezoid(rate, lam_g)), 1e-30)
        w_pdf = rate / tot
        star_bln[s] = float(np.trapezoid(w_pdf * neg_ln, lam_g))
        dm = float(np.trapezoid(w_pdf * dr45, lam_g))
        star_vdcr[s] = float(np.trapezoid(w_pdf * (dr45 - dm) ** 2, lam_g))

    _MULTIBAND_SED_CACHE = {
        "z_grid": z_grid,
        "dist_mod": dist_mod,
        "d_a_mpc": d_a_mpc,
        "dvdz": dvdz,
        "gal_flux_tab": gal_flux_tab,  # (5, Z, 6)
        "chrom_n": chrom_n,            # (5, Z)
        "chrom_m1": chrom_m1,
        "chrom_r1": chrom_r1,
        "chrom_r2": chrom_r2,
        "star_colours": star_colours,  # (28, 6)
        "star_bln": star_bln,
        "star_vdcr": star_vdcr,
        "gal_wave_nm": gal_wave_nm,
        "gal_flam": gal_flam,
    }
    return _MULTIBAND_SED_CACHE


def compute_galaxy_chromatic_moments(
    z: np.ndarray,
    sed_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact MegaCam ``r.MP9602`` chromatic moments ``(b_ln, v_dcr_45)`` for composite SEDs.

    Uses precomputed photon-weighted integrals of the 5 Blanton & Roweis (2007) templates
    through ``r.MP9602`` at ``lam_ref = 644.20 nm`` and Maunakea 45 deg atmospheric refraction.
    """
    tab = _load_unions_sed_tables_np()
    zg = tab["z_grid"]
    z_clip = np.clip(np.asarray(z, dtype=np.float64), zg[0], zg[-1])
    w = np.asarray(sed_weights, dtype=np.float64)  # (N, 5)

    # Linear interpolation along z_grid
    idx = np.clip(np.searchsorted(zg, z_clip) - 1, 0, zg.size - 2)
    frac = (z_clip - zg[idx]) / (zg[idx + 1] - zg[idx])

    def _interp_tz(arr):
        # arr: (5, Z) -> (N, 5)
        a0 = arr[:, idx].T
        a1 = arr[:, idx + 1].T
        return a0 * (1.0 - frac[:, None]) + a1 * frac[:, None]

    n_tz = _interp_tz(tab["chrom_n"])
    m1_tz = _interp_tz(tab["chrom_m1"])
    r1_tz = _interp_tz(tab["chrom_r1"])
    r2_tz = _interp_tz(tab["chrom_r2"])

    tot_n = np.sum(w * n_tz, axis=1)
    safe_n = np.where(tot_n > 1e-30, tot_n, 1.0)
    b_ln = np.where(tot_n > 1e-30, np.sum(w * m1_tz, axis=1) / safe_n, 0.0)
    r_mean = np.where(tot_n > 1e-30, np.sum(w * r1_tz, axis=1) / safe_n, 0.0)
    r_sq = np.where(tot_n > 1e-30, np.sum(w * r2_tz, axis=1) / safe_n, CHROM_V_DCR_REF_ARCSEC2)
    v_dcr = np.maximum(r_sq - r_mean * r_mean, 0.0)
    return b_ln.astype(np.float32), v_dcr.astype(np.float32)


@dataclass(frozen=True)
class MultibandTruthCatalog:
    """6-band (`u, g, r, i, z, z2`) UNIONS truth catalogue on a shared TAN pixel grid.

    Wraps a validated `TruthCatalog` (carrying pre-magnification `flux_u..flux_z2` in AB
    nanomaggies) plus pixel positions, SED weights, exact in-band chromatic moments
    `(b_ln_true, v_dcr_true)`, optional bulge+disc colour-gradient fluxes, Milky Way
    extinction, and exact local crowding covariates for Pillar 5 transfer emulation.
    """

    truth: TruthCatalog
    tile_id: str
    pixel_scale: float
    nx: int
    ny: int
    x_px: np.ndarray                 # (N,) 0-based pixel x
    y_px: np.ndarray                 # (N,) 0-based pixel y
    sed_weights: np.ndarray          # (N, 5) Blanton+07 template weights (zeros for stars)
    b_ln_true: np.ndarray            # (N,) exact r.MP9602 -<ln(lam/644.20)>
    v_dcr_true: np.ndarray           # (N,) exact Maunakea 45 deg DCR variance [arcsec^2]
    ebv: np.ndarray                  # (N,) E(B-V) [mag]
    extinction: np.ndarray           # (N, 6) A_b [mag] in u,g,r,i,z,z2
    bulge_flux_nmgy: np.ndarray      # (N, 6) pre-lensing extincted bulge flux [nmgy]
    disc_flux_nmgy: np.ndarray       # (N, 6) pre-lensing extincted disc flux [nmgy]
    is_faint_bg: np.ndarray          # (N,) bool: faint undetected background population (r > 24.5)
    population_type: np.ndarray      # (N,) int8: 0=blue gal, 1=red gal, -1=star
    r_near_arcsec: np.ndarray        # (N,) nearest primary-galaxy neighbour separation [arcsec]
    f_near_ratio: np.ndarray         # (N,) nearest primary neighbour r-flux / target r-flux
    n_blend_1p5: np.ndarray          # (N,) count of primary neighbours within 1.5"
    n_blend_3p0: np.ndarray          # (N,) count of primary neighbours within 3.0"
    faint_bg_sb_r: np.ndarray        # (N,) local faint-bg r surface brightness within 2" [uJy/arcsec^2]
    dcolor_near_gr: np.ndarray       # (N,) |(g-r)_near - (g-r)_target| for nearest neighbour
    ra_center: float = 187.0         # Tile TAN tangent point RA [deg]
    dec_center: float = 38.5         # Tile TAN tangent point Dec [deg]

    def __len__(self) -> int:
        return len(self.truth)

    def fluxes_nmgy(self, *, dereddened: bool = False) -> np.ndarray:
        """Return ``(N, 6)`` pre-lensing fluxes in AB nanomaggies (`u, g, r, i, z, z2`)."""
        f = np.column_stack([self.truth[f"flux_{b}"] for b in UNIONS_BANDS]).astype(np.float64)
        if dereddened:
            f = f * (10.0 ** (0.4 * self.extinction.astype(np.float64)))
        return f

    def fluxes_ujy(self, *, dereddened: bool = True) -> np.ndarray:
        """Return ``(N, 6)`` pre-lensing fluxes in micro-Janskys (`u, g, r, i, z, z2`)."""
        return self.fluxes_nmgy(dereddened=dereddened) * NMGY_TO_UJY

    def mags_ab(self, *, dereddened: bool = True) -> np.ndarray:
        """Return ``(N, 6)`` AB magnitudes (`u, g, r, i, z, z2`)."""
        f = np.maximum(self.fluxes_nmgy(dereddened=dereddened), 1e-30)
        return (22.5 - 2.5 * np.log10(f)).astype(np.float32)

    def with_shear_and_rotation(
        self,
        *,
        dg1: float = 0.0,
        dg2: float = 0.0,
        rotate_90: bool = False,
        shear_positions: bool = True,
        shear_faint_bg: bool = True,
    ) -> MultibandTruthCatalog:
        """Return a CRN-paired arm with cosmic shear `(dg1, dg2)` and optional 90-deg shape rotation.

        Stars are never sheared or moved. When `rotate_90=True`, galaxy intrinsic ellipticities
        flip sign `(e1_int, e2_int) -> (-e1_int, -e2_int)` for exact shape-noise cancellation
        while keeping positions, fluxes, SEDs, neighbours, and noise locked.
        """
        t = self.truth
        is_star = t["object_type"] == int(ObjectType.STAR)
        active = ~is_star
        if not shear_faint_bg:
            active = active & (~self.is_faint_bg)

        tbl = t.table
        if rotate_90:
            e1 = t["e1_int"].copy()
            e2 = t["e2_int"].copy()
            rot = t["rot_angle"].copy()
            e1[~is_star] = -e1[~is_star]
            e2[~is_star] = -e2[~is_star]
            rot[~is_star] = np.float32(0.5 * math.pi)
            tbl = t._with_column(tbl, "e1_int", pa.array(e1, type=pa.float32()))
            tbl = t._with_column(tbl, "e2_int", pa.array(e2, type=pa.float32()))
            tbl = t._with_column(tbl, "rot_angle", pa.array(rot, type=pa.float32()))
            t = TruthCatalog(table=tbl, metadata=t.metadata)

        x_new = self.x_px.copy()
        y_new = self.y_px.copy()
        if dg1 != 0.0 or dg2 != 0.0:
            g1 = t["gamma1"].copy()
            g2 = t["gamma2"].copy()
            g1[active] += np.float32(dg1)
            g2[active] += np.float32(dg2)
            tbl = t._with_column(t.table, "gamma1", pa.array(g1, type=pa.float32()))
            tbl = t._with_column(tbl, "gamma2", pa.array(g2, type=pa.float32()))
            if shear_positions:
                g_sq = float(dg1) ** 2 + float(dg2) ** 2
                if g_sq >= 1.0:
                    raise ValueError(f"|dg|^2 must be < 1, got {g_sq}")
                fac = 1.0 / math.sqrt(1.0 - g_sq)
                cx = 0.5 * (self.nx - 1)
                cy = 0.5 * (self.ny - 1)
                dx = x_new[active] - cx
                dy = y_new[active] - cy
                # Tangent-plane pixel shear (IAU: +x West or East aligned with g1>0 stretching x)
                x_new[active] = cx + fac * ((1.0 + dg1) * dx + dg2 * dy)
                y_new[active] = cy + fac * (dg2 * dx + (1.0 - dg1) * dy)
                # Keep sky coordinates synchronized with the fixed tile TAN tangent point
                ra_new, dec_new = _pixel_to_tan_radec(
                    x_new,
                    y_new,
                    nx=self.nx,
                    ny=self.ny,
                    pixel_scale=self.pixel_scale,
                    ra_center=self.ra_center,
                    dec_center=self.dec_center,
                )
                tbl = t._with_column(tbl, "ra", pa.array(ra_new, type=pa.float64()))
                tbl = t._with_column(tbl, "dec", pa.array(dec_new, type=pa.float64()))
            t = TruthCatalog(table=tbl, metadata=t.metadata)

        return MultibandTruthCatalog(
            truth=t,
            tile_id=self.tile_id,
            pixel_scale=self.pixel_scale,
            nx=self.nx,
            ny=self.ny,
            x_px=x_new,
            y_px=y_new,
            sed_weights=self.sed_weights,
            b_ln_true=self.b_ln_true,
            v_dcr_true=self.v_dcr_true,
            ebv=self.ebv,
            extinction=self.extinction,
            bulge_flux_nmgy=self.bulge_flux_nmgy,
            disc_flux_nmgy=self.disc_flux_nmgy,
            is_faint_bg=self.is_faint_bg,
            population_type=self.population_type,
            r_near_arcsec=self.r_near_arcsec,
            f_near_ratio=self.f_near_ratio,
            n_blend_1p5=self.n_blend_1p5,
            n_blend_3p0=self.n_blend_3p0,
            faint_bg_sb_r=self.faint_bg_sb_r,
            dcolor_near_gr=self.dcolor_near_gr,
            ra_center=self.ra_center,
            dec_center=self.dec_center,
        )


def _draw_unions_6band_galaxies_np(
    n_gal: int,
    rng: np.random.Generator,
    *,
    mag_r_range: tuple[float, float] = (18.5, 25.0),
    z_range: tuple[float, float] = (0.04, 2.2),
    bulge_disc: bool = True,
) -> dict[str, np.ndarray]:
    """Draw physically realistic 6-band UNIONS galaxies from the UNIONS-tuned Blanton+07 model."""
    tab = _load_unions_sed_tables_np()
    zg = tab["z_grid"]
    gal_flux_tab = tab["gal_flux_tab"]  # (5, Z, 6)
    dist_mod = tab["dist_mod"]
    d_a_mpc = tab["d_a_mpc"]
    dvdz = tab["dvdz"]

    # UNIONS DR6-calibrated blue/red population parameters (matching galaxies/population.py)
    m_star_0 = np.array([-19.5322, -20.2524])
    m_star_slope = np.array([-3.2022, -1.5914])
    z_const = np.array([4.47, 2.38])
    log10_phi = np.array([-2.4791, -2.3942])
    phi_exp = np.array([0.4981, -1.0072])
    alpha = np.array([-1.2551, -0.4594])
    sed_logits = np.array(
        [
            [[-7.4510, -1.1175, -6.1868, -0.5297, -0.1094], [-9.5742, -2.2363, -9.9488, -0.5286, -1.0726]],
            [[-1.7675, -7.8900, 0.6642, -1.6893, -1.9620], [-0.6315, -3.2967, -10.6866, 1.2924, -1.2383]],
        ]
    )
    log_sed_conc = np.array([[1.0053, 3.5909], [-0.4014, 0.6077]])
    log_r50_0 = np.array([1.5535, 0.2348])
    r50_slope = np.array([-0.2589, 0.1079])
    r50_evol = np.array([-0.6733, 1.7659])
    r50_scatter = np.array([0.3629, 0.4041])
    sersic_med = np.array([1.40, 3.13])
    sersic_scat = np.array([0.40, 0.40])
    e_mode = np.array([0.30, 0.20])
    e_conc = np.array([6.0, 6.0])

    mag_lo, mag_hi = float(mag_r_range[0]), float(mag_r_range[1])
    z_lo, z_hi = float(z_range[0]), float(z_range[1])
    r_idx = UNIONS_BANDS.index("r")

    # Oversample and acceptance-cut on exact apparent r magnitude for exact Schechter + SED joint draw.
    z_mask = (zg >= z_lo) & (zg <= z_hi)
    z_sub = zg[z_mask]
    iz_sub = np.flatnonzero(z_mask)
    m_grid = np.linspace(-24.5, -13.5, 220)
    dm_step = float(m_grid[1] - m_grid[0])

    # Precompute Schechter dN/(dz dM) on (2, Z_sub, M)
    nz_pop = np.zeros((2, z_sub.size), dtype=np.float64)
    cdf_m = np.zeros((2, z_sub.size, m_grid.size), dtype=np.float64)
    max_r_flux_z = np.max(gal_flux_tab[:, iz_sub, r_idx], axis=0)  # (Z_sub,)
    for p in (0, 1):
        ms_z = m_star_0[p] + m_star_slope[p] * np.log10(1.0 + np.minimum(z_sub, z_const[p]))
        phi_z = (10.0 ** log10_phi[p]) * np.exp(phi_exp[p] * z_sub)
        x = 10.0 ** (0.4 * (ms_z[:, None] - m_grid[None, :]))
        phi_zm = 0.4 * math.log(10.0) * phi_z[:, None] * (x ** (alpha[p] + 1.0)) * np.exp(-x)
        # Truncate absolute mag where even brightest SED cannot reach mag_hi + 0.5
        m_faint_lim = mag_hi + 0.6 - dist_mod[iz_sub] + 2.5 * np.log10(np.maximum(max_r_flux_z, 1e-30))
        phi_zm = np.where(m_grid[None, :] <= m_faint_lim[:, None], phi_zm, 0.0)
        row_sum = np.sum(phi_zm, axis=1) * dm_step
        nz_pop[p] = row_sum * dvdz[iz_sub]
        cs = np.cumsum(phi_zm, axis=1)
        cdf_m[p] = cs / np.maximum(cs[:, -1:], 1e-30)

    pop_weights = np.sum(nz_pop, axis=1)
    pop_frac_red = float(pop_weights[1] / max(np.sum(pop_weights), 1e-30))
    z_cdfs = [np.cumsum(nz_pop[p]) / max(np.sum(nz_pop[p]), 1e-30) for p in (0, 1)]

    collected: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "pop", "z", "abs_mag", "sed_w", "flux_nmgy", "hlr", "sersic_n",
            "e1", "e2", "bulge_frac", "bulge_hlr", "bulge_flux", "disc_flux",
        )
    }
    got = 0
    batch_mult = 3
    while got < n_gal:
        need = max(int((n_gal - got) * batch_mult), 512)
        pop = (rng.random(need) < pop_frac_red).astype(np.int8)
        z_out = np.empty(need, dtype=np.float64)
        abs_m = np.empty(need, dtype=np.float64)
        iz_abs = np.empty(need, dtype=np.int64)
        for p in (0, 1):
            sel = np.flatnonzero(pop == p)
            if sel.size == 0:
                continue
            j_sub = np.clip(np.searchsorted(z_cdfs[p], rng.random(sel.size)), 0, z_sub.size - 1)
            z_draw = np.clip(z_sub[j_sub] + rng.uniform(-0.005, 0.005, size=sel.size), z_lo, z_hi)
            z_out[sel] = z_draw
            iz_abs[sel] = iz_sub[j_sub]
            u_m = rng.random(sel.size)
            # Vectorized quantile draw from per-z CDF
            cm = cdf_m[p][j_sub]  # (S, M)
            j_m = np.clip(np.sum(cm < u_m[:, None], axis=1), 0, m_grid.size - 1)
            abs_m[sel] = m_grid[j_m] + rng.uniform(-0.5 * dm_step, 0.5 * dm_step, size=sel.size)

        # Dirichlet 5-template SED weights interpolated in z in [0, 3]
        f_z = np.clip(z_out / 3.0, 0.0, 1.0)
        logits = sed_logits[pop, 0] * (1.0 - f_z[:, None]) + sed_logits[pop, 1] * f_z[:, None]
        logits = logits - np.max(logits, axis=1, keepdims=True)
        mean_w = np.exp(logits)
        mean_w /= np.sum(mean_w, axis=1, keepdims=True)
        conc = np.exp(log_sed_conc[pop, 0] * (1.0 - f_z) + log_sed_conc[pop, 1] * f_z)
        alpha_dir = np.maximum(mean_w * conc[:, None], 1e-3)
        gam = rng.gamma(alpha_dir)
        sed_w = gam / np.maximum(np.sum(gam, axis=1, keepdims=True), 1e-30)

        # Exact 6-band dereddened fluxes in nanomaggies
        # Linear interpolation on z_grid
        iz0 = np.clip(np.searchsorted(zg, z_out) - 1, 0, zg.size - 2)
        zf = (z_out - zg[iz0]) / (zg[iz0 + 1] - zg[iz0])
        dm_i = dist_mod[iz0] * (1.0 - zf) + dist_mod[iz0 + 1] * zf
        da_i = d_a_mpc[iz0] * (1.0 - zf) + d_a_mpc[iz0 + 1] * zf
        # gal_flux_tab: (5, Z, 6) -> (need, 5, 6)
        gft = (
            np.transpose(gal_flux_tab[:, iz0, :], (1, 0, 2)) * (1.0 - zf[:, None, None])
            + np.transpose(gal_flux_tab[:, iz0 + 1, :], (1, 0, 2)) * zf[:, None, None]
        )
        flux_maggies = (10.0 ** (-0.4 * (abs_m + dm_i)))[:, None] * np.einsum("nt,ntb->nb", sed_w, gft)
        flux_nmgy = flux_maggies * 1e9  # 1 maggie = 10^9 nanomaggies (ZP=22.5)
        mag_r = 22.5 - 2.5 * np.log10(np.maximum(flux_nmgy[:, r_idx], 1e-30))

        keep = (mag_r >= mag_lo) & (mag_r <= mag_hi) & np.all(np.isfinite(flux_nmgy), axis=1)
        if not np.any(keep):
            batch_mult = min(batch_mult * 2, 32)
            continue

        k_idx = np.flatnonzero(keep)[: n_gal - got]
        pop_k = pop[k_idx]
        z_k = z_out[k_idx]
        am_k = abs_m[k_idx]
        da_k = da_i[k_idx]
        sw_k = sed_w[k_idx]
        fl_k = flux_nmgy[k_idx]
        gft_k = gft[k_idx]
        dm_k = dm_i[k_idx]

        # Size (circularized HLR in arcsec)
        mu_lr = log_r50_0[pop_k] + r50_slope[pop_k] * (am_k + 20.0) + r50_evol[pop_k] * np.log1p(z_k)
        r50_kpc = np.exp(mu_lr + r50_scatter[pop_k] * rng.standard_normal(k_idx.size))
        hlr_arcsec = np.clip((r50_kpc * 1e-3 / np.maximum(da_k, 1e-3)) * (180.0 * 3600.0 / math.pi), 0.08, 2.5)

        # Sersic index & intrinsic reduced ellipticity
        sersic_n = np.clip(
            np.exp(np.log(sersic_med[pop_k]) + sersic_scat[pop_k] * rng.standard_normal(k_idx.size)),
            0.35,
            5.8,
        )
        a_b = 1.0 + e_mode[pop_k] * (e_conc[pop_k] - 2.0)
        e_abs = 0.85 * rng.beta(a_b, e_conc[pop_k] - a_b)
        pa = rng.uniform(0.0, math.pi, size=k_idx.size)
        e1 = e_abs * np.cos(2.0 * pa)
        e2 = e_abs * np.sin(2.0 * pa)

        # Bulge+disc colour gradients (preserving exact total 6-band flux!)
        if bulge_disc:
            b_frac_r = np.where(
                pop_k == 1,
                rng.uniform(0.45, 0.85, size=k_idx.size),
                rng.uniform(0.05, 0.35, size=k_idx.size),
            )
            # Redder bulge SED (boost red templates 0, 2) and bluer disc SED (boost 3, 4)
            w_bulge = sw_k * np.array([1.8, 1.2, 1.8, 0.5, 0.4])[None, :]
            w_bulge /= np.maximum(np.sum(w_bulge, axis=1, keepdims=True), 1e-30)
            w_disc = sw_k * np.array([0.4, 0.9, 0.5, 1.5, 1.8])[None, :]
            w_disc /= np.maximum(np.sum(w_disc, axis=1, keepdims=True), 1e-30)
            fb_raw = (10.0 ** (-0.4 * (am_k + dm_k)))[:, None] * 1e9 * np.einsum("nt,ntb->nb", w_bulge, gft_k)
            fd_raw = (10.0 ** (-0.4 * (am_k + dm_k)))[:, None] * 1e9 * np.einsum("nt,ntb->nb", w_disc, gft_k)
            # Scale bulge and disc so sum equals exact total flux in r while keeping colour gradient
            f_b = b_frac_r[:, None] * (fb_raw / np.maximum(fb_raw[:, r_idx : r_idx + 1], 1e-30)) * fl_k[:, r_idx : r_idx + 1]
            f_d = (1.0 - b_frac_r[:, None]) * (fd_raw / np.maximum(fd_raw[:, r_idx : r_idx + 1], 1e-30)) * fl_k[:, r_idx : r_idx + 1]
            # Re-normalize per band so f_b + f_d == fl_k exactly (exact total SED conservation!)
            scale_bd = fl_k / np.maximum(f_b + f_d, 1e-30)
            f_b = f_b * scale_bd
            f_d = f_d * scale_bd
            b_hlr = np.clip(hlr_arcsec * rng.uniform(0.35, 0.65, size=k_idx.size), 0.05, 1.5)
        else:
            b_frac_r = np.zeros(k_idx.size, dtype=np.float64)
            b_hlr = np.full(k_idx.size, np.nan, dtype=np.float64)
            f_b = np.zeros_like(fl_k)
            f_d = fl_k.copy()

        for key, arr in (
            ("pop", pop_k), ("z", z_k), ("abs_mag", am_k), ("sed_w", sw_k),
            ("flux_nmgy", fl_k), ("hlr", hlr_arcsec), ("sersic_n", sersic_n),
            ("e1", e1), ("e2", e2), ("bulge_frac", b_frac_r), ("bulge_hlr", b_hlr),
            ("bulge_flux", f_b), ("disc_flux", f_d),
        ):
            collected[key].append(arr)
        got += k_idx.size

    return {k: np.concatenate(v, axis=0) for k, v in collected.items()}


def sample_multiband_tile(
    *,
    tile_id: str = "187.257",
    nx: int = 2048,
    ny: int = 2048,
    pixel_scale: float = 0.1857,
    ra_center: float = 187.0,
    dec_center: float = 38.5,
    seed: int = 42,
    gal_density_arcmin2: float = 22.0,
    star_density_arcmin2: float = 1.8,
    cluster_pair_fraction: float = 0.0,
    pair_sep_range_arcsec: tuple[float, float] = (0.45, 2.4),
    mag_r_range: tuple[float, float] = (18.5, 25.0),
    include_faint_bg: bool = True,
    faint_bg_density_arcmin2: float = 90.0,
    faint_bg_mag_range: tuple[float, float] = (24.5, 27.5),
    ebv_mean: float = 0.025,
    ebv_scatter: float = 0.008,
    edge_buffer_px: int = 48,
    bulge_disc: bool = True,
) -> MultibandTruthCatalog:
    """Sample a physically realistic 6-band UNIONS (`u, g, r, i, z, z2`) tile population.

    Draws primary galaxies (`r <= 25.0`) on a clean Poisson sky by default
    (pass ``cluster_pair_fraction > 0`` for additional close-pair clustering), Pickles
    main-sequence stars, optional faint undetected background
    galaxies (`r in [24.5, 27.5]`, `~90/arcmin^2`), exact Milky Way extinction using
    interface-contract v1 PhotoPipe ratios, exact `r.MP9602` chromatic moments
    `(b_ln_true, v_dcr_true)`, and exact local crowding covariates.
    """
    seed_manifest = build_seed_manifest(seed, tile_id)
    rng_layout = np.random.default_rng(seed_manifest["layout"])
    rng_pop = np.random.default_rng(seed_manifest["population"])

    buf = int(edge_buffer_px)
    eff_w = max(nx - 2 * buf, 64)
    eff_h = max(ny - 2 * buf, 64)
    area_arcmin2 = (eff_w * pixel_scale / 60.0) * (eff_h * pixel_scale / 60.0)

    n_gal_primary = max(round(gal_density_arcmin2 * area_arcmin2), 10)
    n_stars = max(round(star_density_arcmin2 * area_arcmin2), 2) if star_density_arcmin2 > 0 else 0
    n_faint = (
        max(round(faint_bg_density_arcmin2 * area_arcmin2), 10)
        if (include_faint_bg and faint_bg_density_arcmin2 > 0)
        else 0
    )

    # 1. Draw primary galaxies (Poisson by default; optional close pairs if cluster_pair_fraction > 0)
    g_prim = _draw_unions_6band_galaxies_np(
        n_gal_primary, rng_pop, mag_r_range=mag_r_range, z_range=(0.04, 2.2), bulge_disc=bulge_disc
    )
    n_paired = round(cluster_pair_fraction * n_gal_primary)
    n_field = n_gal_primary - n_paired
    x_field = rng_layout.uniform(buf, nx - 1 - buf, size=n_field)
    y_field = rng_layout.uniform(buf, ny - 1 - buf, size=n_field)
    if n_paired > 0:
        host_idx = rng_layout.integers(0, n_field, size=n_paired)
        r_lo, r_hi = pair_sep_range_arcsec
        sep_px = rng_layout.uniform(r_lo, r_hi, size=n_paired) / pixel_scale
        ang = rng_layout.uniform(0.0, 2.0 * math.pi, size=n_paired)
        x_pair = np.clip(x_field[host_idx] + sep_px * np.cos(ang), buf, nx - 1 - buf)
        y_pair = np.clip(y_field[host_idx] + sep_px * np.sin(ang), buf, ny - 1 - buf)
        x_gal = np.concatenate([x_field, x_pair])
        y_gal = np.concatenate([y_field, y_pair])
    else:
        x_gal, y_gal = x_field, y_field

    # 2. Draw Pickles main-sequence stars
    tab = _load_unions_sed_tables_np()
    if n_stars > 0:
        x_star = rng_layout.uniform(buf, nx - 1 - buf, size=n_stars)
        y_star = rng_layout.uniform(buf, ny - 1 - buf, size=n_stars)
        star_type_idx = rng_pop.integers(0, tab["star_colours"].shape[0], size=n_stars)
        # Power-law V-mag distribution in [16.5, 22.5] for bright PSF stars + faint stars
        u_s = rng_pop.random(n_stars)
        slope = 0.28
        lo_s, hi_s = 10.0 ** (slope * (16.5 - 20.0)), 10.0 ** (slope * (22.5 - 20.0))
        v_mag = np.log10(lo_s + u_s * (hi_s - lo_s)) / slope + 20.0
        star_mags = v_mag[:, None] + tab["star_colours"][star_type_idx]  # (n_stars, 6)
        star_flux_nmgy = 10.0 ** (-0.4 * (star_mags - 22.5))
        star_bln = tab["star_bln"][star_type_idx]
        star_vdcr = tab["star_vdcr"][star_type_idx]
    else:
        x_star = np.empty(0, dtype=np.float64)
        y_star = np.empty(0, dtype=np.float64)
        star_flux_nmgy = np.empty((0, 6), dtype=np.float64)
        star_bln = np.empty(0, dtype=np.float64)
        star_vdcr = np.empty(0, dtype=np.float64)

    # 3. Draw faint undetected real-sky background population (r in [24.5, 27.5])
    if n_faint > 0:
        g_faint = _draw_unions_6band_galaxies_np(
            n_faint, rng_pop, mag_r_range=faint_bg_mag_range, z_range=(0.5, 3.0), bulge_disc=False
        )
        # Faint background galaxies are compact (hlr ~ 0.12 - 0.30") and placed across the full patch
        g_faint["hlr"] = np.clip(g_faint["hlr"] * 0.65, 0.08, 0.40)
        x_faint = rng_layout.uniform(16.0, nx - 17.0, size=n_faint)
        y_faint = rng_layout.uniform(16.0, ny - 17.0, size=n_faint)
    else:
        g_faint = None
        x_faint = np.empty(0, dtype=np.float64)
        y_faint = np.empty(0, dtype=np.float64)

    # Assemble unified arrays: [primary galaxies | stars | faint background]
    n_total = n_gal_primary + n_stars + n_faint
    x_px = np.concatenate([x_gal, x_star, x_faint]).astype(np.float64)
    y_px = np.concatenate([y_gal, y_star, y_faint]).astype(np.float64)

    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    ra, dec = _pixel_to_tan_radec(
        x_px,
        y_px,
        nx=nx,
        ny=ny,
        pixel_scale=pixel_scale,
        ra_center=ra_center,
        dec_center=dec_center,
    )

    object_id = native_object_id(tile_id, np.arange(1, n_total + 1, dtype=np.int64))
    object_type = np.concatenate(
        [
            np.full(n_gal_primary, int(ObjectType.GALAXY), dtype=np.uint8),
            np.full(n_stars, int(ObjectType.STAR), dtype=np.uint8),
            np.full(n_faint, int(ObjectType.GALAXY), dtype=np.uint8),
        ]
    )
    is_faint_bg = np.concatenate(
        [
            np.zeros(n_gal_primary + n_stars, dtype=bool),
            np.ones(n_faint, dtype=bool),
        ]
    )
    pop_type = np.concatenate(
        [
            g_prim["pop"].astype(np.int8),
            np.full(n_stars, -1, dtype=np.int8),
            g_faint["pop"].astype(np.int8) if g_faint is not None else np.empty(0, dtype=np.int8),
        ]
    )
    z_true = np.concatenate(
        [
            g_prim["z"],
            np.zeros(n_stars, dtype=np.float64),
            g_faint["z"] if g_faint is not None else np.empty(0, dtype=np.float64),
        ]
    ).astype(np.float32)
    sed_weights = np.vstack(
        [
            g_prim["sed_w"],
            np.zeros((n_stars, 5), dtype=np.float64),
            g_faint["sed_w"] if g_faint is not None else np.empty((0, 5), dtype=np.float64),
        ]
    ).astype(np.float32)
    flux_dered = np.vstack(
        [
            g_prim["flux_nmgy"],
            star_flux_nmgy,
            g_faint["flux_nmgy"] if g_faint is not None else np.empty((0, 6), dtype=np.float64),
        ]
    )
    bulge_dered = np.vstack(
        [
            g_prim["bulge_flux"],
            np.zeros((n_stars, 6), dtype=np.float64),
            g_faint["bulge_flux"] if g_faint is not None else np.empty((0, 6), dtype=np.float64),
        ]
    )
    disc_dered = np.vstack(
        [
            g_prim["disc_flux"],
            star_flux_nmgy,
            g_faint["disc_flux"] if g_faint is not None else np.empty((0, 6), dtype=np.float64),
        ]
    )

    # Smooth spatial E(B-V) gradient across tile + contract extinction ratios
    ebv = np.clip(
        ebv_mean + ebv_scatter * (0.6 * ((x_px - cx) / max(nx, 1)) + 0.4 * ((y_px - cy) / max(ny, 1))),
        0.002,
        0.25,
    ).astype(np.float32)
    ext_ratios = np.array([UNIONS_EXTINCTION_RATIOS[b] for b in UNIONS_BANDS], dtype=np.float64)
    extinction = (ebv[:, None].astype(np.float64) * ext_ratios[None, :]).astype(np.float32)
    atten = 10.0 ** (-0.4 * extinction.astype(np.float64))
    flux_ext = (flux_dered * atten).astype(np.float32)
    bulge_ext = (bulge_dered * atten).astype(np.float32)
    disc_ext = (disc_dered * atten).astype(np.float32)

    # Exact in-band r.MP9602 chromatic moments
    gal_bln, gal_vdcr = compute_galaxy_chromatic_moments(z_true[:n_gal_primary], sed_weights[:n_gal_primary])
    if n_faint > 0:
        f_bln, f_vdcr = compute_galaxy_chromatic_moments(z_true[n_gal_primary + n_stars :], sed_weights[n_gal_primary + n_stars :])
    else:
        f_bln, f_vdcr = np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    b_ln_true = np.concatenate([gal_bln, star_bln.astype(np.float32), f_bln]).astype(np.float32)
    v_dcr_true = np.concatenate([gal_vdcr, star_vdcr.astype(np.float32), f_vdcr]).astype(np.float32)

    # Morphology
    morph_gal = int(MorphType.BDF) if bulge_disc else int(MorphType.SERSIC)
    morph_type = np.concatenate(
        [
            np.full(n_gal_primary, morph_gal, dtype=np.uint8),
            np.full(n_stars, int(MorphType.POINT), dtype=np.uint8),
            np.full(n_faint, int(MorphType.SERSIC), dtype=np.uint8),
        ]
    )
    hlr = np.concatenate(
        [
            g_prim["hlr"],
            np.full(n_stars, np.nan),
            g_faint["hlr"] if g_faint is not None else np.empty(0),
        ]
    ).astype(np.float32)
    sersic_n = np.concatenate(
        [
            g_prim["sersic_n"],
            np.full(n_stars, np.nan),
            g_faint["sersic_n"] if g_faint is not None else np.empty(0),
        ]
    ).astype(np.float32)
    bulge_frac = np.concatenate(
        [
            g_prim["bulge_frac"],
            np.full(n_stars, np.nan),
            g_faint["bulge_frac"] if g_faint is not None else np.empty(0),
        ]
    ).astype(np.float32)
    bulge_hlr = np.concatenate(
        [
            g_prim["bulge_hlr"],
            np.full(n_stars, np.nan),
            g_faint["bulge_hlr"] if g_faint is not None else np.empty(0),
        ]
    ).astype(np.float32)
    e1_int = np.concatenate(
        [
            g_prim["e1"],
            np.zeros(n_stars),
            g_faint["e1"] if g_faint is not None else np.empty(0),
        ]
    ).astype(np.float32)
    e2_int = np.concatenate(
        [
            g_prim["e2"],
            np.zeros(n_stars),
            g_faint["e2"] if g_faint is not None else np.empty(0),
        ]
    ).astype(np.float32)

    # Assign true tomographic bin from UNIONS_TOMO_BIN_EDGES (-1 outside [0.10, 1.20) or stars)
    edges = np.asarray(UNIONS_TOMO_BIN_EDGES, dtype=np.float64)
    tomo_bin = np.full(n_total, -1, dtype=np.int16)
    is_gal_any = object_type == int(ObjectType.GALAXY)
    in_z = is_gal_any & (z_true >= edges[0]) & (z_true < edges[-1])
    tomo_bin[in_z] = (np.searchsorted(edges, z_true[in_z], side="right") - 1).astype(np.int16)

    # Exact local crowding covariates (primary + stars as detected-regime neighbours, plus faint-bg SB!)
    xy_all = np.column_stack([x_px, y_px]) * pixel_scale  # arcsec
    bright_mask = ~is_faint_bg
    xy_bright = xy_all[bright_mask]
    flux_r_all = flux_ext[:, UNIONS_BANDS.index("r")].astype(np.float64)
    flux_g_all = flux_ext[:, UNIONS_BANDS.index("g")].astype(np.float64)
    gr_all = -2.5 * np.log10(np.maximum(flux_g_all, 1e-30) / np.maximum(flux_r_all, 1e-30))
    flux_r_bright = flux_r_all[bright_mask]
    gr_bright = gr_all[bright_mask]

    r_near = np.full(n_total, 99.0, dtype=np.float32)
    f_near = np.zeros(n_total, dtype=np.float32)
    n_blend_1p5 = np.zeros(n_total, dtype=np.int32)
    n_blend_3p0 = np.zeros(n_total, dtype=np.int32)
    dcolor_near = np.zeros(n_total, dtype=np.float32)
    if xy_bright.shape[0] >= 2:
        tree_b = cKDTree(xy_bright)
        dists, idxs = tree_b.query(xy_all, k=2)
        # For bright objects, k=0 is self (dist=0); for faint_bg, k=0 is nearest bright object
        is_self = dists[:, 0] < 1e-9
        d_n = np.where(is_self, dists[:, 1], dists[:, 0])
        i_n = np.where(is_self, idxs[:, 1], idxs[:, 0])
        r_near = d_n.astype(np.float32)
        f_near = (flux_r_bright[i_n] / np.maximum(flux_r_all, 1e-30)).astype(np.float32)
        dcolor_near = np.abs(gr_bright[i_n] - gr_all).astype(np.float32)
        # Neighbor counts within 1.5" and 3.0" (excluding self)
        c15 = tree_b.query_ball_point(xy_all, r=1.5, return_length=True)
        c30 = tree_b.query_ball_point(xy_all, r=3.0, return_length=True)
        n_blend_1p5 = np.maximum(c15 - bright_mask.astype(np.int32), 0).astype(np.int32)
        n_blend_3p0 = np.maximum(c30 - bright_mask.astype(np.int32), 0).astype(np.int32)

    faint_bg_sb_r = np.zeros(n_total, dtype=np.float32)
    if n_faint > 0:
        tree_f = cKDTree(xy_all[is_faint_bg])
        f_ujy_faint = flux_r_all[is_faint_bg] * NMGY_TO_UJY
        hits = tree_f.query_ball_point(xy_all, r=2.0)
        area_2 = math.pi * 4.0
        for i, h_list in enumerate(hits):
            if h_list:
                faint_bg_sb_r[i] = float(np.sum(f_ujy_faint[h_list]) / area_2)

    cols: dict[str, np.ndarray] = {
        "object_id": object_id,
        "object_type": object_type,
        "ra": ra,
        "dec": dec,
        "prelensed_ra": ra.copy(),
        "prelensed_dec": dec.copy(),
        "z_true": z_true,
        "e1_int": e1_int,
        "e2_int": e2_int,
        "gamma1": np.zeros(n_total, dtype=np.float32),
        "gamma2": np.zeros(n_total, dtype=np.float32),
        "kappa": np.zeros(n_total, dtype=np.float32),
        "weight": np.ones(n_total, dtype=np.float32),
        "sed_id": np.argmax(sed_weights, axis=1).astype(np.int32),
        "morph_type": morph_type,
        "hlr": hlr,
        "sersic_n": sersic_n,
        "bulge_frac": bulge_frac,
        "bulge_hlr": bulge_hlr,
        "tomo_bin": tomo_bin,
        "inj_tier": np.zeros(n_total, dtype=np.uint8),
        "inj_weight": np.ones(n_total, dtype=np.float32),
        "pair_id": np.arange(n_total, dtype=np.int64),
        "rot_angle": np.zeros(n_total, dtype=np.float32),
        "parent_id": np.arange(1, n_total + 1, dtype=np.int64),
    }
    for ib, b in enumerate(UNIONS_BANDS):
        cols[f"flux_{b}"] = flux_ext[:, ib]

    metadata = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=UNIONS_BANDS,
        seed_manifest=seed_manifest,
    )
    truth = TruthCatalog.from_arrays(cols, metadata=metadata)
    return MultibandTruthCatalog(
        truth=truth,
        tile_id=tile_id,
        pixel_scale=pixel_scale,
        nx=nx,
        ny=ny,
        x_px=x_px,
        y_px=y_px,
        sed_weights=sed_weights,
        b_ln_true=b_ln_true,
        v_dcr_true=v_dcr_true,
        ebv=ebv,
        extinction=extinction,
        bulge_flux_nmgy=bulge_ext,
        disc_flux_nmgy=disc_ext,
        is_faint_bg=is_faint_bg,
        population_type=pop_type,
        r_near_arcsec=r_near,
        f_near_ratio=f_near,
        n_blend_1p5=n_blend_1p5,
        n_blend_3p0=n_blend_3p0,
        faint_bg_sb_r=faint_bg_sb_r,
        dcolor_near_gr=dcolor_near,
        ra_center=float(ra_center),
        dec_center=float(dec_center),
    )


def make_multiband_paired_arms(
    base: MultibandTruthCatalog,
    *,
    dg: float = 0.02,
    include_g2: bool = False,
    include_rot90: bool = False,
    shear_positions: bool = True,
    shear_faint_bg: bool = True,
) -> dict[str, MultibandTruthCatalog]:
    """Build CRN-locked paired multi-band shear arms (`noshear`, `1p`, `1m`, optional `2p`/`2m` and `rot90`)."""
    arms: dict[str, MultibandTruthCatalog] = {
        "noshear": base,
        "1p": base.with_shear_and_rotation(
            dg1=+dg, shear_positions=shear_positions, shear_faint_bg=shear_faint_bg
        ),
        "1m": base.with_shear_and_rotation(
            dg1=-dg, shear_positions=shear_positions, shear_faint_bg=shear_faint_bg
        ),
    }
    if include_g2:
        arms["2p"] = base.with_shear_and_rotation(
            dg2=+dg, shear_positions=shear_positions, shear_faint_bg=shear_faint_bg
        )
        arms["2m"] = base.with_shear_and_rotation(
            dg2=-dg, shear_positions=shear_positions, shear_faint_bg=shear_faint_bg
        )
    if include_rot90:
        for k in list(arms.keys()):
            arms[f"{k}_rot90"] = arms[k].with_shear_and_rotation(rotate_90=True)
    return arms
