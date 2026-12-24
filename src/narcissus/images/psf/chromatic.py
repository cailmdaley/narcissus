"""PSF averaged over an object's spectrum, with wavelength-dependent seeing and DCR.

The monochromatic PSF is a Moffat (or Gaussian) whose width scales as
``FWHM(lam) = fwhm_ref * (lam / lam_ref)**seeing_alpha`` and whose centroid moves
toward the zenith by the differential chromatic refraction ``R(lam) - R(lam_ref)``.

`sed_photon_weights` reduces a spectrum and a bandpass to a few wavelengths and photon
weights; `sed_weighted_psf` sums the monochromatic profiles into one achromatic
``galsim.GSObject``, which every renderer in `narcissus.images` accepts (a GalSim
chromatic object would need its spectrum and bandpass at draw time);
`chromatic_psf_moments` gives the same PSF's unweighted moments in closed form.

Refraction comes from ``galsim.dcr``. Not differentiable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

__all__ = [
    "load_bandpass",
    "sed_photon_weights",
    "ChromaticPsfMoments",
    "chromatic_psf_moments",
    "sed_weighted_psf",
    "MEGACAM_LAM_REF_NM",
    "MEGACAM_MEAN_STAR_BLN",
    "MEGACAM_MEAN_STAR_VDCR",
    "MegacamChromaticParams",
    "MEGACAM_CHROMATIC_PARAMS",
    "star_spectral_moments",
    "star_bp_rp_from_bln",
    "exposure_observing_geometry",
    "chip_psf_trace_arcsec2",
    "megacam_chromatic_distortion",
]


def load_bandpass(
    band: str | tuple[np.ndarray, np.ndarray], *, min_rel_response: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:
    """Return a bandpass as ``(wavelength_nm, throughput)``, trimmed to its support.

    Parameters
    ----------
    band : str or tuple of (np.ndarray, np.ndarray)
        Name in :func:`narcissus.galaxies.population.bandpass_names`, or a custom
        ``(wavelength_nm, throughput)`` pair with increasing wavelengths.
    min_rel_response : float, optional
        Drop the wings where the throughput stays below this fraction of its peak.
    """
    if isinstance(band, str):
        from narcissus.galaxies.population import _bandpass

        wave_a, trans = _bandpass(band)
        lam = np.asarray(wave_a, dtype=np.float64) / 10.0
    else:
        lam, trans = band
    lam = np.asarray(lam, dtype=np.float64)
    trans = np.maximum(np.asarray(trans, dtype=np.float64), 0.0)
    support = np.flatnonzero(trans >= min_rel_response * trans.max())
    keep = slice(support[0], support[-1] + 1)
    return lam[keep], trans[keep]


def sed_photon_weights(
    wave_nm: np.ndarray,
    sed_flam: np.ndarray,
    bandpass: str | tuple[np.ndarray, np.ndarray],
    *,
    n_lam: int = 25,
    redshift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a spectrum seen through a bandpass to ``n_lam`` wavelengths and photon weights.

    The band is cut into ``n_lam`` equal bins. Each bin's weight is its integrated photon
    rate ``lam * f_lam(lam / (1 + z)) * T(lam)``, and its node is the photon-weighted mean
    wavelength in the bin, so emission lines and filter edges narrower than a bin keep
    their flux and the effective wavelength is exact.

    Parameters
    ----------
    wave_nm, sed_flam : np.ndarray
        Rest-frame wavelengths [nm], increasing, and flux density per unit wavelength in
        any linear units, shape ``(L,)``.
    bandpass : str or tuple of (np.ndarray, np.ndarray)
        As in :func:`load_bandpass`.
    n_lam : int, optional
        Number of wavelength bins.
    redshift : float, optional
        Source redshift.

    Returns
    -------
    lam_nm, weights : np.ndarray
        Node wavelengths [nm] and photon weights summing to 1, shape ``(n_lam,)``.
    """
    bp_lam, bp_trans = load_bandpass(bandpass)
    wave = np.asarray(wave_nm, dtype=np.float64) * (1.0 + redshift)
    edges = np.linspace(bp_lam[0], bp_lam[-1], n_lam + 1)
    in_band = wave[(wave > bp_lam[0]) & (wave < bp_lam[-1])]
    uniform = np.linspace(bp_lam[0], bp_lam[-1], 257)
    grid = np.unique(np.concatenate([edges, bp_lam, in_band, uniform]))
    flux = np.interp(grid, wave, np.asarray(sed_flam, dtype=np.float64), left=0.0, right=0.0)
    rate = grid * np.maximum(flux, 0.0) * np.interp(grid, bp_lam, bp_trans)

    # Zeroth and first moments of the piecewise-linear photon rate on each grid segment.
    x0, x1, p0, p1 = grid[:-1], grid[1:], rate[:-1], rate[1:]
    seg = 0.5 * (p0 + p1) * (x1 - x0)
    seg_lam = (x1 - x0) / 6.0 * (x0 * (2.0 * p0 + p1) + x1 * (p0 + 2.0 * p1))
    bin_of = np.searchsorted(edges, 0.5 * (x0 + x1)) - 1
    counts = np.bincount(bin_of, seg, minlength=n_lam)
    counts_lam = np.bincount(bin_of, seg_lam, minlength=n_lam)
    if counts.sum() <= 0.0:
        raise ValueError("the spectrum has no flux inside the bandpass")

    lam_nodes = 0.5 * (edges[:-1] + edges[1:])
    filled = counts > 0.0
    lam_nodes[filled] = counts_lam[filled] / counts[filled]
    return lam_nodes, counts / counts.sum()


def _dcr_shift_arcsec(
    lam_nm: np.ndarray, lam_ref_nm: float, zenith_deg: float, **air: float
) -> np.ndarray:
    """Shift toward the zenith [arcsec] of light at ``lam_nm`` relative to ``lam_ref_nm``."""
    import galsim

    def refraction(lam):
        angle = galsim.dcr.get_refraction(lam, zenith_deg * galsim.degrees, **air)
        return angle * (galsim.radians / galsim.arcsec)

    return refraction(np.asarray(lam_nm, dtype=np.float64)) - refraction(lam_ref_nm)


@dataclass(frozen=True)
class ChromaticPsfMoments:
    """Unweighted second moments of a spectrum-averaged PSF.

    Attributes
    ----------
    lam_eff_nm : float
        Photon-weighted mean wavelength [nm].
    seeing_t_rel : float
        Trace from seeing alone, relative to the PSF at the reference wavelength.
    dcr_mean_arcsec : float
        Mean DCR shift toward the zenith relative to the reference wavelength [arcsec].
    dcr_var_arcsec2 : float
        Variance of the DCR shift over the spectrum [arcsec^2].
    total_t_rel : float
        Trace from seeing and DCR, relative to the PSF at the reference wavelength.
    dcr_g1, dcr_g2 : float
        Ellipticity ``(1 - q) / (1 + q)`` from DCR, in the sky frame ``(+west, +north)``.
    """

    lam_eff_nm: float
    seeing_t_rel: float
    dcr_mean_arcsec: float
    dcr_var_arcsec2: float
    total_t_rel: float
    dcr_g1: float
    dcr_g2: float


def chromatic_psf_moments(
    lam_nm: np.ndarray,
    photon_weights: np.ndarray,
    *,
    fwhm_ref_arcsec: float,
    lam_ref_nm: float,
    psf_beta: float | None = 3.5,
    seeing_alpha: float = -0.2,
    zenith_deg: float = 0.0,
    parallactic_angles_rad: float | Sequence[float] | np.ndarray = 0.0,
    pressure_kpa: float = 69.328,
    temp_k: float = 293.15,
    h2o_pressure_kpa: float = 1.067,
) -> ChromaticPsfMoments:
    """Unweighted moments of the PSF that :func:`sed_weighted_psf` builds, in closed form.

    Takes the same parameters. ``psf_beta`` must exceed 2, below which a Moffat has no
    second moment. Averaging over several parallactic angles reduces the ellipticity and
    keeps the DCR broadening.
    """
    lam = np.asarray(lam_nm, dtype=np.float64)
    w = np.asarray(photon_weights, dtype=np.float64)
    shift = _dcr_shift_arcsec(
        lam,
        lam_ref_nm,
        zenith_deg,
        pressure=pressure_kpa,
        temperature=temp_k,
        H2O_pressure=h2o_pressure_kpa,
    )
    if psf_beta is None:
        t_ref = fwhm_ref_arcsec**2 / (4.0 * np.log(2.0))
    elif psf_beta > 2.0:
        t_ref = fwhm_ref_arcsec**2 / (4.0 * (2.0 ** (1.0 / psf_beta) - 1.0) * (psf_beta - 2.0))
    else:
        raise ValueError(f"a Moffat has no second moment for psf_beta <= 2, got {psf_beta}")

    seeing_t_rel = np.sum(w * (lam / lam_ref_nm) ** (2.0 * seeing_alpha))
    mean = np.sum(w * shift)
    var = np.sum(w * (shift - mean) ** 2)
    trace = seeing_t_rel * t_ref + var

    # The zenith lies along (-sin q, cos q) in (+west, +north).
    angles = np.atleast_1d(parallactic_angles_rad)
    m_plus = -var * np.mean(np.cos(2.0 * angles))
    m_cross = -var * np.mean(np.sin(2.0 * angles))
    denom = trace + np.sqrt(trace**2 - m_plus**2 - m_cross**2)
    return ChromaticPsfMoments(
        lam_eff_nm=float(np.sum(w * lam)),
        seeing_t_rel=float(seeing_t_rel),
        dcr_mean_arcsec=float(mean),
        dcr_var_arcsec2=float(var),
        total_t_rel=float(trace / t_ref),
        dcr_g1=float(m_plus / denom),
        dcr_g2=float(m_cross / denom),
    )


def sed_weighted_psf(
    lam_nm: np.ndarray,
    photon_weights: np.ndarray,
    *,
    fwhm_ref_arcsec: float,
    lam_ref_nm: float,
    psf_beta: float | None = 3.5,
    seeing_alpha: float = -0.2,
    zenith_deg: float = 0.0,
    parallactic_angles_rad: float | Sequence[float] | np.ndarray = 0.0,
    subtract_mean_dcr: bool = False,
    pressure_kpa: float = 69.328,
    temp_k: float = 293.15,
    h2o_pressure_kpa: float = 1.067,
) -> Any:
    """PSF of an object with the given photon weights, as a unit-flux ``galsim.GSObject``.

    Parameters
    ----------
    lam_nm, photon_weights : np.ndarray
        Wavelengths [nm] and photon weights summing to 1, from :func:`sed_photon_weights`.
    fwhm_ref_arcsec, lam_ref_nm : float
        Monochromatic FWHM [arcsec] at the reference wavelength [nm].
    psf_beta : float or None, optional
        Moffat slope, or ``None`` for a Gaussian.
    seeing_alpha : float, optional
        Exponent of the FWHM with wavelength (-0.2 for Kolmogorov turbulence).
    zenith_deg : float, optional
        Zenith angle [deg].
    parallactic_angles_rad : float or sequence of float, optional
        Parallactic angle [rad], North through East. Several angles give the equal-weight
        average over exposures.
    subtract_mean_dcr : bool, optional
        Centre the PSF on its own photon-weighted mean DCR shift. By default the shift
        relative to ``lam_ref_nm`` stays, so components of one object with different
        colours are displaced from each other.
    pressure_kpa, temp_k, h2o_pressure_kpa : float, optional
        Air pressure, temperature and water-vapour pressure at the telescope (GalSim's
        defaults).
    """
    import galsim

    lam = np.asarray(lam_nm, dtype=np.float64)
    w = np.asarray(photon_weights, dtype=np.float64)
    shift = _dcr_shift_arcsec(
        lam,
        lam_ref_nm,
        zenith_deg,
        pressure=pressure_kpa,
        temperature=temp_k,
        H2O_pressure=h2o_pressure_kpa,
    )
    if subtract_mean_dcr:
        shift = shift - np.sum(w * shift)
    angles = np.atleast_1d(parallactic_angles_rad)

    parts = []
    for fwhm, flux, s in zip(
        fwhm_ref_arcsec * (lam / lam_ref_nm) ** seeing_alpha, w / angles.size, shift
    ):
        if flux == 0.0:
            continue
        profile = (
            galsim.Gaussian(fwhm=fwhm, flux=flux)
            if psf_beta is None
            else galsim.Moffat(beta=psf_beta, fwhm=fwhm, flux=flux)
        )
        parts += [profile.shift(-s * np.sin(q), s * np.cos(q)) for q in angles]
    return galsim.Add(parts)


# MegaCam r.MP9602 / Maunakea chromatic PSF model ----------------------------------------------------------------------

# @sc [decision:images_and_psf.megacam_chromatic_psf]
MEGACAM_LAM_REF_NM: float = 644.20
# @sc [decision:images_and_psf.megacam_chromatic_psf]
MEGACAM_MEAN_STAR_BLN: float = 0.001000
# @sc [decision:images_and_psf.megacam_chromatic_psf]
MEGACAM_MEAN_STAR_VDCR: float = 47.52e-4
_MAUNAKEA_LAT_DEG: float = 19.825252
_MEGACAM_ARCMIN_PER_PIX: float = 0.187 / 60.0
_CCD_NX: float = 2048.0
_CCD_NY: float = 4612.0

# DESI-spectra-calibrated stellar locus mapping s = 0.5*(g-r) + (r-i) -> b_ln on LAM_REF_NM = 644.20 nm
# (matched to ShapePipe's DESI Gaia DR3 star color table and p_see = 0.84).
_OWN_STAR_S_KNOTS = np.array(
    [
        -0.310000, -0.240170, 0.067650, 0.142354, 0.247369, 0.345735,
        0.450877, 0.547018, 0.660226, 0.778157, 0.919024, 1.069049,
        1.214676, 1.359746, 1.519032, 1.671407, 1.812158, 1.997596,
        2.400000, 2.990000,
    ],
    dtype=np.float64,
)
_OWN_STAR_BLN = np.array(
    [
        0.016815, 0.016044, 0.011874, 0.011370, 0.010329, 0.009152,
        0.008151, 0.007222, 0.005833, 0.004836, 0.003399, 0.001694,
        -0.000138, -0.002381, -0.004350, -0.006842, -0.009659, -0.012360,
        -0.017141, -0.023191,
    ],
    dtype=np.float64,
)

# 28-star Pickles stellar locus (A0V..M6V) through CFHT MegaCam g, r.MP9602, i on LAM_REF_NM = 644.20 nm.
_PICKLES_GR = np.array(
    [
        -0.2566, -0.2274, -0.1566, -0.1034, -0.0217, 0.1045, 0.1909, 0.2574,
        0.2904, 0.3642, 0.3875, 0.4580, 0.4904, 0.5783, 0.6284, 0.7791,
        0.8658, 1.0099, 1.1742, 1.3268, 1.3236, 1.3265, 1.4352, 1.4793,
        1.4967, 1.5738, 1.6740, 1.8527,
    ],
    dtype=np.float64,
)
_PICKLES_RI = np.array(
    [
        -0.1840, -0.1671, -0.1496, -0.1135, -0.0869, -0.0228, 0.0190, 0.0242,
        0.0611, 0.0778, 0.1181, 0.1303, 0.1391, 0.1601, 0.1798, 0.2063,
        0.2712, 0.3282, 0.3674, 0.5034, 0.5993, 0.7561, 0.8238, 1.0016,
        1.1641, 1.4260, 1.6903, 2.0668,
    ],
    dtype=np.float64,
)
_PICKLES_VDCR = np.array(
    [
        0.00501852, 0.00501390, 0.00500876, 0.00502731, 0.00499303, 0.00498399, 0.00495433, 0.00493094,
        0.00495247, 0.00492539, 0.00493569, 0.00492480, 0.00490500, 0.00490470, 0.00486531, 0.00485141,
        0.00485443, 0.00483259, 0.00476660, 0.00472875, 0.00474813, 0.00473238, 0.00459690, 0.00453790,
        0.00456010, 0.00445287, 0.00437934, 0.00414563,
    ],
    dtype=np.float64,
)
_PICKLES_S = 0.5 * _PICKLES_GR + _PICKLES_RI
_PICKLES_GI = _PICKLES_GR + _PICKLES_RI
_PICKLES_GR_ORDER = np.argsort(_PICKLES_GR)

# DESI-spectra-calibrated 2D Gaia DR3 (BP-RP, r) -> MegaCam r.MP9602 b_ln lookup table on LAM_REF_NM = 644.20 nm.
_GAIA_BPRP_KNOTS = np.array(
    [0.0, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.45, 2.8, 4.0],
    dtype=np.float64,
)
_GAIA_MAG_KNOTS = np.array(
    [18.2622, 18.7579, 19.2612, 19.7577, 20.2560, 20.7566, 21.1118, 21.3657, 21.6628, 22.1553],
    dtype=np.float64,
)
_GAIA_BPRP_MAG_BLN = np.array(
    [
        [0.015791, 0.015506, 0.014718, 0.014229, 0.013020, 0.010962, 0.009423, 0.005701, -0.003997, -0.012357],
        [0.012363, 0.012251, 0.012179, 0.011949, 0.011442, 0.010360, 0.008294, 0.000984, -0.006794, -0.014347],
        [0.010634, 0.010647, 0.010665, 0.010697, 0.010391, 0.009239, 0.006762, -0.001451, -0.008047, -0.015010],
        [0.008950, 0.009026, 0.009032, 0.008946, 0.008563, 0.007469, 0.004342, -0.004828, -0.010235, -0.015673],
        [0.007050, 0.007122, 0.007013, 0.006839, 0.005970, 0.004625, 0.001249, -0.006188, -0.010473, -0.016336],
        [0.005222, 0.005162, 0.005132, 0.004692, 0.003590, 0.001592, -0.001474, -0.007657, -0.011259, -0.017000],
        [0.003342, 0.003309, 0.003209, 0.002880, 0.001304, -0.001652, -0.004404, -0.008345, -0.012490, -0.017663],
        [0.001578, 0.001511, 0.001270, 0.000723, -0.001404, -0.004296, -0.006587, -0.009430, -0.012881, -0.018326],
        [-0.000909, -0.000985, -0.001163, -0.002042, -0.004068, -0.006714, -0.008036, -0.010721, -0.014067, -0.018989],
        [-0.003612, -0.003683, -0.003955, -0.004744, -0.006496, -0.008755, -0.009525, -0.011479, -0.013648, -0.019652],
        [-0.006241, -0.006441, -0.006681, -0.007404, -0.009068, -0.011020, -0.010383, -0.011185, -0.014167, -0.020481],
        [-0.009736, -0.010031, -0.010369, -0.011085, -0.012365, -0.013403, -0.010338, -0.010890, -0.013834, -0.021642],
        [-0.012529, -0.013800, -0.013788, -0.014562, -0.015765, -0.016127, -0.006215, -0.007731, -0.013788, -0.023963],
    ],
    dtype=np.float64,
)
# Bright reference 1D slice (r = 19.26) where Gaia BP-RP is unbiased.
_GAIA_BPRP_BLN = _GAIA_BPRP_MAG_BLN[:, 2]
_GAIA_BLN_ORDER = np.argsort(_GAIA_BPRP_BLN)


# @sc [decision:images_and_psf.megacam_chromatic_psf]
@dataclass(frozen=True)
class MegacamChromaticParams:
    """MegaCam r.MP9602 atmospheric, WFC optical chromaticity, and Maunakea DCR parameters."""

    p_see: float = 0.84
    dT_opt_arcsec2: float = -0.00125
    dT_opt_x_arcsec2: float = +0.04149
    dT_opt_y_arcsec2: float = +0.03618
    c_dcr_size: float = 1.13
    c_dcr_ellip: float = 1.13
    M1_opt_arcsec2: float = -0.00632
    M1_opt_x_arcsec2: float = +0.01715
    M1_opt_y_arcsec2: float = +0.00155
    M2_opt_arcsec2: float = -0.00179
    M2_opt_x_arcsec2: float = -0.00735
    M2_opt_y_arcsec2: float = +0.00717


MEGACAM_CHROMATIC_PARAMS = MegacamChromaticParams()


def star_spectral_moments(
    r_i: np.ndarray | None = None,
    g_r: np.ndarray | None = None,
    g_i: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map stellar ``(g-r, r-i)`` or ``g-i`` colors onto DESI-calibrated MegaCam r.MP9602 ``(b_ln, v_dcr_45)``."""
    ref = r_i if r_i is not None else (g_i if g_i is not None else g_r)
    if ref is None:
        raise ValueError("Provide at least one of r_i, g_r, or g_i.")
    n = len(ref)
    ri = np.full(n, np.nan) if r_i is None else np.asarray(r_i, dtype=np.float64)
    gr = np.full(n, np.nan) if g_r is None else np.asarray(g_r, dtype=np.float64)
    gi = np.full(n, np.nan) if g_i is None else np.asarray(g_i, dtype=np.float64)

    ok_ri = np.isfinite(ri) & (ri > -1.0) & (ri < 3.5)
    ok_gr = np.isfinite(gr) & (gr > -1.0) & (gr < 3.5)
    ok_gi = np.isfinite(gi) & (gi > -1.0) & (gi < 5.0)

    s_val = np.full(n, np.nan, dtype=np.float64)
    s_val = np.where(ok_ri & ok_gr, 0.5 * gr + ri, s_val)
    s_val = np.where(~np.isfinite(s_val) & ok_gi, np.interp(gi, _PICKLES_GI, _PICKLES_S), s_val)
    s_val = np.where(~np.isfinite(s_val) & ok_ri, np.interp(ri, _PICKLES_RI, _PICKLES_S), s_val)
    s_val = np.where(
        ~np.isfinite(s_val) & ok_gr,
        np.interp(gr, _PICKLES_GR[_PICKLES_GR_ORDER], _PICKLES_S[_PICKLES_GR_ORDER]),
        s_val,
    )
    valid = np.isfinite(s_val)
    s_clip_b = np.clip(np.where(valid, s_val, 1.0), _OWN_STAR_S_KNOTS[0], _OWN_STAR_S_KNOTS[-1])
    s_clip_v = np.clip(np.where(valid, s_val, _PICKLES_S[19]), _PICKLES_S[0], _PICKLES_S[-1])
    b_ln = np.where(valid, np.interp(s_clip_b, _OWN_STAR_S_KNOTS, _OWN_STAR_BLN), MEGACAM_MEAN_STAR_BLN)
    v_dcr = np.where(valid, np.interp(s_clip_v, _PICKLES_S, _PICKLES_VDCR), MEGACAM_MEAN_STAR_VDCR)
    return b_ln, v_dcr


def star_bp_rp_from_bln(b_ln: np.ndarray, mag_r: np.ndarray | None = None) -> np.ndarray:
    """Invert the DESI-calibrated Gaia DR3 ``(BP - RP, r) -> b_ln`` table to assign each star a consistent ``bp_rp``.

    When ``mag_r`` is omitted, inverts the bright reference slice (``r = 19.26``). When ``mag_r`` is
    provided, interpolates the 2D table at each star's ``r`` magnitude and inverts its monotonic
    physical branch so ShapePipe's 2D lookup recovers ``b_ln``.
    """
    b = np.asarray(b_ln, dtype=np.float64)
    if mag_r is None:
        return np.interp(b, _GAIA_BPRP_BLN[_GAIA_BLN_ORDER], _GAIA_BPRP_KNOTS[_GAIA_BLN_ORDER])
    scalar = b.ndim == 0 and np.ndim(mag_r) == 0
    b_1d, mr_1d = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(np.asarray(mag_r, dtype=np.float64)))
    mr = np.where(np.isfinite(mr_1d), mr_1d, 19.0)
    n_r = len(_GAIA_MAG_KNOTS)
    r_idx = np.clip(np.interp(mr, _GAIA_MAG_KNOTS, np.arange(n_r, dtype=np.float64)), 0.0, n_r - 1.0)
    lo = np.minimum(r_idx.astype(np.int64), n_r - 2)
    frac = r_idx - lo
    curves = (1.0 - frac[:, None]) * _GAIA_BPRP_MAG_BLN[:, lo].T + frac[:, None] * _GAIA_BPRP_MAG_BLN[:, lo + 1].T
    curves = np.minimum.accumulate(curves, axis=1)
    b_c = np.clip(b_1d, curves[:, -1], curves[:, 0])
    c_lo = np.sum(curves[:, 1:-1] > b_c[:, None], axis=1)
    rows = np.arange(len(b_1d))
    b0 = curves[rows, c_lo]
    b1 = curves[rows, c_lo + 1]
    t = np.where(b0 > b1, (b0 - b_c) / np.maximum(b0 - b1, 1e-15), 0.0)
    bp_rp = _GAIA_BPRP_KNOTS[c_lo] + t * (_GAIA_BPRP_KNOTS[c_lo + 1] - _GAIA_BPRP_KNOTS[c_lo])
    return float(bp_rp[0]) if scalar else bp_rp.reshape(b.shape)


def _parse_sexagesimal(val: str | float, is_hours: bool = False) -> float:
    if isinstance(val, (int, float, np.floating)):
        return float(val) * (15.0 if is_hours else 1.0)
    s = str(val).strip().strip("'\"")
    if ":" not in s:
        return float(s) * (15.0 if is_hours else 1.0)
    sign = -1.0 if s.startswith("-") else 1.0
    parts = [float(p) for p in s.lstrip("+-").split(":")]
    deg = parts[0] + (parts[1] / 60.0 if len(parts) > 1 else 0.0) + (parts[2] / 3600.0 if len(parts) > 2 else 0.0)
    return sign * deg * (15.0 if is_hours else 1.0)


def exposure_observing_geometry(header: Mapping[str, Any], *, lat_deg: float = _MAUNAKEA_LAT_DEG) -> dict[str, float]:
    """Zenith angle, ``tan^2(z)``, parallactic angle, and focal-plane DCR spin-2 unit vector from a FITS header."""
    ha_raw = header.get("HA", header.get("OBJCTHA", None))
    has_ha = ha_raw is not None and (not isinstance(ha_raw, str) or bool(ha_raw.strip()))
    ha_deg = 0.0
    if has_ha:
        try:
            ha_deg = _parse_sexagesimal(ha_raw, is_hours=isinstance(ha_raw, str) and ":" in ha_raw)
            if not math.isfinite(ha_deg):
                has_ha, ha_deg = False, 0.0
        except (TypeError, ValueError):
            has_ha, ha_deg = False, 0.0

    dec_raw = header.get("DEC", header.get("DEC_DEG", 45.0))
    try:
        dec_deg = _parse_sexagesimal(dec_raw, is_hours=False)
        if not math.isfinite(dec_deg):
            dec_deg = 45.0
    except (TypeError, ValueError):
        dec_deg = 45.0

    airmass_val: float | None = None
    am_raw = header.get("AIRMASS", None)
    if am_raw is not None and (not isinstance(am_raw, str) or bool(am_raw.strip())):
        try:
            am_f = float(am_raw)
            if math.isfinite(am_f) and am_f >= 1.0:
                airmass_val = am_f
        except (TypeError, ValueError):
            pass

    ha, dec, lat = math.radians(ha_deg), math.radians(dec_deg), math.radians(lat_deg)
    cos_z = max(1e-4, min(1.0, math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha)))
    if airmass_val is not None:
        tan_z = math.sqrt(max(airmass_val * airmass_val - 1.0, 0.0))
        z_deg = math.degrees(math.atan(tan_z))
    else:
        z_rad = math.acos(cos_z)
        tan_z = math.tan(z_rad)
        z_deg = math.degrees(z_rad)
        airmass_val = 1.0 / cos_z

    q_rad = math.atan2(
        math.sin(ha) * math.cos(lat),
        math.sin(lat) * math.cos(dec) - math.cos(lat) * math.sin(dec) * math.cos(ha),
    )
    dcr_u1 = -math.cos(2.0 * q_rad) if has_ha else 0.0
    dcr_u2 = -math.sin(2.0 * q_rad) if has_ha else 0.0
    if not has_ha and am_raw is None:
        tan_z = 0.0
    return dict(
        airmass=float(airmass_val),
        zenith_deg=float(z_deg),
        tan_z=float(tan_z),
        tan2_z=float(tan_z * tan_z),
        parang_rad=float(q_rad),
        dcr_u1=float(dcr_u1),
        dcr_u2=float(dcr_u2),
    )


def _megacam_ccd_center_fp(ccd: int) -> tuple[float, float]:
    """MegaCam CCD center ``(x_fp, y_fp)`` in focal-plane pixels, matching ShapePipe's ``psfex_reg``."""
    x_gap, y_gap = 70.0, 425.0
    if ccd < 9:
        return (ccd - 4) * (x_gap + _CCD_NX), y_gap + _CCD_NY
    if ccd < 18:
        return (ccd - 13) * (x_gap + _CCD_NX), 0.0
    if ccd < 27:
        return (ccd - 22) * (x_gap + _CCD_NX), -(y_gap + _CCD_NY)
    if ccd < 36:
        return (ccd - 31) * (x_gap + _CCD_NX), -2.0 * (y_gap + _CCD_NY)
    if ccd == 36:
        return -5.0 * (x_gap + _CCD_NX), 0.0
    if ccd == 37:
        return 5.0 * (x_gap + _CCD_NX), 0.0
    if ccd == 38:
        return -5.0 * (x_gap + _CCD_NX), -(y_gap + _CCD_NY)
    return 5.0 * (x_gap + _CCD_NX), -(y_gap + _CCD_NY)


def chip_psf_trace_arcsec2(stamp: np.ndarray, *, pixel_scale: float = 0.187) -> float:
    """Adaptive-moment trace ``T = 2 * sigma_HSM^2`` [arcsec^2] of a single PSF image."""
    im = np.asarray(stamp, dtype=np.float64)
    ny, nx = im.shape
    yy, xx = np.mgrid[:ny, :nx]
    x = xx - 0.5 * (nx - 1)
    y = yy - 0.5 * (ny - 1)
    w = np.maximum(im, 0.0) * (x * x + y * y < 36.0)
    s = float(w.sum())
    if s <= 0.0:
        return 0.18
    x0 = float((w * x).sum() / s)
    y0 = float((w * y).sum() / s)
    mxx, myy, mxy = 4.0, 4.0, 0.0
    for _ in range(16):
        dx, dy = x - x0, y - y0
        det = max(mxx * myy - mxy * mxy, 1e-6)
        q = (myy * dx * dx - 2.0 * mxy * dx * dy + mxx * dy * dy) / det
        g = np.exp(-0.5 * np.clip(q, 0.0, 50.0))
        wi = im * g
        sw = float(wi.sum())
        if sw <= 0.0:
            break
        x0 += float((wi * dx).sum() / sw)
        y0 += float((wi * dy).sum() / sw)
        dx, dy = x - x0, y - y0
        # Adaptive-moment covariance is 2x the weighted second moment of a Gaussian.
        mxx = max(2.0 * float((wi * dx * dx).sum() / sw), 0.25)
        myy = max(2.0 * float((wi * dy * dy).sum() / sw), 0.25)
        mxy = 2.0 * float((wi * dx * dy).sum() / sw)
    return max((mxx + myy) * pixel_scale * pixel_scale, 0.03)


# @sc [decision:images_and_psf.megacam_chromatic_psf]
def megacam_chromatic_distortion(
    b_ln: np.ndarray,
    v_dcr_45: np.ndarray,
    ccd: int,
    x1: np.ndarray,
    y1: np.ndarray,
    obs_geom: Mapping[str, float],
    t_psf_arcsec2: float,
    *,
    params: MegacamChromaticParams = MEGACAM_CHROMATIC_PARAMS,
    b_ln_ref: float = MEGACAM_MEAN_STAR_BLN,
    v_dcr_ref: float = MEGACAM_MEAN_STAR_VDCR,
) -> np.ndarray:
    """Chromatic PSF distortion ``(N, 3) = (dg1_sky, dg2_sky, dT/T)`` for `ChipDrawer.add`.

    Matches ShapePipe's physical atmospheric + MegaCam WFC optical + Maunakea DCR model
    in spectral-moment space ``(b_ln, v_dcr_45)``. Both ShapePipe's sky-aligned focal-plane
    frame and GalSim's sky frame use ``(+west, +north)``, so ``(dg1_sky, dg2_sky) = (dg1_fp, dg2_fp)``
    and ``dT/T = exp(dlnT) - 1``.
    """
    b = np.asarray(b_ln, dtype=np.float64)
    v = np.asarray(v_dcr_45, dtype=np.float64)
    if b.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    db = np.where(np.isfinite(b), b - float(b_ln_ref), 0.0)
    dv = np.where(np.isfinite(v), v - float(v_dcr_ref), 0.0)
    t_safe = max(float(t_psf_arcsec2), 0.03)

    sign = -1.0 if ((ccd < 18) or (ccd in (36, 37))) else 1.0
    cx, cy = _megacam_ccd_center_fp(int(ccd))
    x_deg = (cx + sign * (np.asarray(x1, dtype=np.float64) - 0.5 * _CCD_NX)) * (_MEGACAM_ARCMIN_PER_PIX / 60.0)
    y_deg = (cy + sign * (np.asarray(y1, dtype=np.float64) - 0.5 * _CCD_NY)) * (_MEGACAM_ARCMIN_PER_PIX / 60.0)

    tan2_z = float(obs_geom.get("tan2_z", 0.0))
    dcr_u1 = float(obs_geom.get("dcr_u1", 0.0))
    dcr_u2 = float(obs_geom.get("dcr_u2", 0.0))

    dt_opt = params.dT_opt_arcsec2 + params.dT_opt_x_arcsec2 * x_deg + params.dT_opt_y_arcsec2 * y_deg
    dln_t = (params.p_see + dt_opt / t_safe) * db + params.c_dcr_size * (dv * tan2_z / t_safe)

    dcr_e = params.c_dcr_ellip * (dv * tan2_z / (2.0 * t_safe))
    m1_opt = params.M1_opt_arcsec2 + params.M1_opt_x_arcsec2 * x_deg + params.M1_opt_y_arcsec2 * y_deg
    m2_opt = params.M2_opt_arcsec2 + params.M2_opt_x_arcsec2 * x_deg + params.M2_opt_y_arcsec2 * y_deg
    dg1_fp = dcr_e * dcr_u1 + (m1_opt / t_safe) * db
    dg2_fp = dcr_e * dcr_u2 + (m2_opt / t_safe) * db
    return np.column_stack([dg1_fp, dg2_fp, np.expm1(dln_t)])
