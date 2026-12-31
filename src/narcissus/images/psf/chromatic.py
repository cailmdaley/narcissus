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
from functools import lru_cache
import inspect
from pathlib import Path
from typing import Any

import numpy as np

from narcissus.survey.surveys.unions_conditions import PIXEL_SCALE

_BANDPASS_LIBRARY = Path(__file__).resolve().parents[2] / "galaxies" / "data" / "population_seds.npz"


@lru_cache(maxsize=1)
def _bandpass_table() -> dict[str, np.ndarray]:
    with np.load(_BANDPASS_LIBRARY) as f:
        return {k: np.asarray(f[k], dtype=np.float64) for k in f.files if k.startswith("bandpass:")}

__all__ = [
    "load_bandpass",
    "sed_photon_weights",
    "ChromaticPsfMoments",
    "chromatic_psf_moments",
    "sed_weighted_psf",
    "star_spectral_moments",
    "star_bp_rp_from_bln",
    "chip_psf_moments",
    "megacam_chromatic_distortion",
    "SUBARU_LAM_REF_NM",
    "subaru_growth",
    "subaru_star_moments",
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
        table = _bandpass_table()
        key = f"bandpass:{band}:"
        if key + "wavelength" not in table:
            raise ValueError(f"unknown bandpass {band!r}; see population.bandpass_names()")
        lam = table[key + "wavelength"] / 10.0
        trans = table[key + "response"]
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

# DESI-spectra-calibrated stellar locus mapping s = 0.5*(g-r) + (r-i) -> b_ln on LAM_REF_NM = 644.20 nm
# (matched to ShapePipe's DESI Gaia DR3 star color table).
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
_PICKLES_S = 0.5 * _PICKLES_GR + _PICKLES_RI
_PICKLES_GI = _PICKLES_GR + _PICKLES_RI
_PICKLES_GR_ORDER = np.argsort(_PICKLES_GR)


def star_spectral_moments(
    r_i: np.ndarray | None = None,
    g_r: np.ndarray | None = None,
    g_i: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map stellar ``(g-r, r-i)`` or ``g-i`` colors onto DESI-calibrated MegaCam r.MP9602 ``(b_ln, v_dcr_45)``.

    The refraction ``v_dcr_45`` follows from ``b_ln`` by ShapePipe's table of DESI star spectra.
    """
    from shapepipe.modules.jax_psf_package import colour_term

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
    b_ln = np.where(valid, np.interp(s_clip_b, _OWN_STAR_S_KNOTS, _OWN_STAR_BLN), colour_term.MEAN_STAR_BLN_644)
    v_dcr = np.where(valid, np.interp(b_ln, colour_term.STAR_BLN_VDCR_KNOTS, colour_term.STAR_BLN_VDCR), colour_term.MEAN_STAR_VDCR)
    return b_ln, v_dcr


def star_bp_rp_from_bln(b_ln: np.ndarray, mag_r: np.ndarray | None = None) -> np.ndarray:
    """Invert ShapePipe's DESI-calibrated Gaia DR3 ``(BP - RP, r) -> b_ln`` table for simulated stars.

    When ``mag_r`` is omitted, inverts the bright reference slice (``r = 19.26``). When ``mag_r`` is
    provided, interpolates ShapePipe's 2D table at each star's ``r`` magnitude and inverts its
    monotonic physical branch so ShapePipe's forward lookup recovers ``b_ln``.
    """
    from shapepipe.modules.jax_psf_package import colour_term

    b = np.asarray(b_ln, dtype=np.float64)
    knots = colour_term.GAIA_BPRP_KNOTS
    if mag_r is None:
        order = np.argsort(colour_term.GAIA_BPRP_BLN)
        return np.interp(b, colour_term.GAIA_BPRP_BLN[order], knots[order])
    scalar = b.ndim == 0 and np.ndim(mag_r) == 0
    b_1d, mr_1d = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(np.asarray(mag_r, dtype=np.float64)))
    mr = np.where(np.isfinite(mr_1d), mr_1d, 19.0)
    mag_knots = colour_term.GAIA_MAG_KNOTS
    table = colour_term.GAIA_BPRP_MAG_BLN
    n_r = len(mag_knots)
    r_idx = np.clip(np.interp(mr, mag_knots, np.arange(n_r, dtype=np.float64)), 0.0, n_r - 1.0)
    lo = np.minimum(r_idx.astype(np.int64), n_r - 2)
    frac = r_idx - lo
    curves = (1.0 - frac[:, None]) * table[:, lo].T + frac[:, None] * table[:, lo + 1].T
    curves = np.minimum.accumulate(curves, axis=1)
    b_c = np.clip(b_1d, curves[:, -1], curves[:, 0])
    c_lo = np.sum(curves[:, 1:-1] > b_c[:, None], axis=1)
    rows = np.arange(len(b_1d))
    b0 = curves[rows, c_lo]
    b1 = curves[rows, c_lo + 1]
    t = np.where(b0 > b1, (b0 - b_c) / np.maximum(b0 - b1, 1e-15), 0.0)
    bp_rp = knots[c_lo] + t * (knots[c_lo + 1] - knots[c_lo])
    return float(bp_rp[0]) if scalar else bp_rp.reshape(b.shape)


# Subaru's PSF and color -----------------------------------------------------------------------------------------------

# Reference wavelengths of ``b_ln = -<ln(lam / lam_ref)>`` [nm] in Subaru g (as ShapePipe's LAM_REF_HSC_G_NM) and z.
SUBARU_LAM_REF_NM = {"g": 480.0, "z": 890.0}
# Mean ``b_ln`` of 4,701 DESI star spectra by Gaia BP - RP.
_STAR_BP_RP = np.array(
    [
        0.658, 0.734, 0.839, 0.946, 1.051, 1.144, 1.267, 1.433,
        1.593, 1.786, 1.997, 2.207, 2.385, 2.598, 2.930,
    ],
    dtype=np.float64,
)
_STAR_BLN_SUBARU = {
    "g": np.array(
        [
            -0.00146, -0.00342, -0.00687, -0.00976, -0.01239, -0.01470, -0.01743, -0.02070,
            -0.02435, -0.02851, -0.03156, -0.03405, -0.03599, -0.03841, -0.04256,
        ],
        dtype=np.float64,
    ),
    "z": np.array(
        [
            -0.00029, -0.00037, -0.00054, -0.00066, -0.00081, -0.00089, -0.00103, -0.00120,
            -0.00130, -0.00150, -0.00174, -0.00202, -0.00233, -0.00272, -0.00335,
        ],
        dtype=np.float64,
    ),
}
# The color term of Subaru z: 88,362 clean single Gaia DR4 stars (G = 18 to 19.5 for slopes;
# 127,372 stars G = 18 to 20 for offset) in 742 coadds against ShapePipe's `HscCoaddPsf`
# (exact WCS pixel scale and 51x51 ngmix stamps; matches ShapePipe `colour_term.hsc_z_dlnT`).
# @sc [decision:images_and_psf.subaru_chromatic_psf]
HSC_Z_P_SEE = 0.249
# @sc [decision:images_and_psf.subaru_chromatic_psf]
HSC_Z_DT_OPT_ARCSEC2 = 0.1119
# @sc [decision:images_and_psf.subaru_chromatic_psf]
HSC_Z_BLN_REF = -0.00160
# @sc [decision:images_and_psf.subaru_chromatic_psf]
HSC_Z_OFFSET = 0.00085


def subaru_star_moments(band: str, bp_rp: np.ndarray) -> np.ndarray:
    """``b_ln`` in Subaru ``band`` of stars with Gaia ``bp_rp``, from DESI star spectra; NaN where the color is."""
    return np.interp(np.asarray(bp_rp, dtype=np.float64), _STAR_BP_RP, _STAR_BLN_SUBARU[band])


# @sc [decision:images_and_psf.subaru_chromatic_psf]
def subaru_growth(
    band: str,
    b_ln: np.ndarray,
    t_psf_arcsec2: np.ndarray | float,
    *,
    shift: tuple[float, float] | None = None,
) -> np.ndarray:
    """Growth ``dT/T`` of an object's PSF in Subaru `g` or `z` over the PSF model that comes with the coadd.

    Calls ShapePipe's ``colour_term.hsc_g_dlnT`` / ``colour_term.hsc_z_dlnT`` (falling back to the matching
    ``HSC_Z_*`` constants when running against an older ShapePipe commit without ``hsc_z_dlnT``). An object
    without a color takes that of the reference stars. Optional ``shift = (dp_see, ddT_opt_arcsec2)`` perturbs
    the slope about the reference color to test sensitivity to color-law fit errors.
    """
    from shapepipe.modules.jax_psf_package import colour_term

    b = np.asarray(b_ln, dtype=np.float64)
    t = np.asarray(t_psf_arcsec2, dtype=np.float64)
    if band == "g":
        b_ref = colour_term.HSC_G_BLN_REF
        b_eff = np.where(np.isfinite(b), b, b_ref)
        dln_t = colour_term.hsc_g_dlnT(b_eff, t)
    elif hasattr(colour_term, "hsc_z_dlnT"):
        b_ref = colour_term.HSC_Z_BLN_REF
        b_eff = np.where(np.isfinite(b), b, b_ref)
        dln_t = colour_term.hsc_z_dlnT(b_eff, t)
    else:
        b_ref = HSC_Z_BLN_REF
        b_eff = np.where(np.isfinite(b), b, b_ref)
        slope = HSC_Z_P_SEE + HSC_Z_DT_OPT_ARCSEC2 / t
        dln_t = HSC_Z_OFFSET + slope * (b_eff - b_ref)
    if shift is not None:
        dp_see, ddt_opt = shift
        dln_t = dln_t + (float(dp_see) + float(ddt_opt) / t) * (b_eff - b_ref)
    return np.expm1(dln_t)


def chip_psf_moments(stamp: np.ndarray, *, pixel_scale: float = PIXEL_SCALE) -> tuple[float, float, float]:
    """Adaptive moments ``(g1, g2, T_arcsec2)`` of a chip PSF stamp via ShapePipe's ``star_field.moments``."""
    from shapepipe.modules.psfex_reg_package import star_field

    g1, g2, t_pix = star_field.moments(np.asarray(stamp, dtype=np.float64)[None])[0]
    t = max(float(t_pix) * pixel_scale * pixel_scale, 0.03) if np.isfinite(t_pix) else 0.18
    return (float(g1) if np.isfinite(g1) else 0.0), (float(g2) if np.isfinite(g2) else 0.0), t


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
    params=None,
    b_ln_ref: float | None = None,
    v_dcr_ref: float | None = None,
    g_psf: Sequence[float] | np.ndarray | None = None,
    shift: tuple[float, float] | None = None,
) -> np.ndarray:
    """Chromatic PSF distortion ``(N, 3) = (dg1_sky, dg2_sky, dT/T)`` for `ChipDrawer.add`.

    Delegates directly to ShapePipe's ``jax_psf_package.colour_term`` (focal-plane coordinates,
    physical atmospheric + MegaCam WFC optical + Maunakea DCR moment shifts, and, when ``g_psf`` is
    supplied, the dilution of that ellipticity by the round chromatic broadening), converting ``dlnT`` to
    ``dT/T = exp(dlnT) - 1`` and zeroing non-finite inputs. Optional ``shift = (dp_see, ddT_opt_arcsec2)``
    perturbs ``p_see`` and ``dT_opt_arcsec2`` on ``params`` to test sensitivity to color-law fit errors.
    """
    from dataclasses import replace

    from shapepipe.modules.jax_psf_package import colour_term

    b = np.asarray(b_ln, dtype=np.float64)
    v = np.asarray(v_dcr_45, dtype=np.float64)
    if b.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    b_ref = colour_term.MEAN_STAR_BLN_644 if b_ln_ref is None else float(b_ln_ref)
    v_ref = colour_term.MEAN_STAR_VDCR if v_dcr_ref is None else float(v_dcr_ref)
    use_params = colour_term.MEGACAM_CALIBRATED if params is None else params
    if shift is not None:
        dp_see, ddt_opt = shift
        use_params = replace(
            use_params,
            p_see=float(use_params.p_see) + float(dp_see),
            dT_opt_arcsec2=float(use_params.dT_opt_arcsec2) + float(ddt_opt),
        )
    xa, ya = colour_term.focal_plane_arcmin(int(ccd), np.column_stack([x1, y1]))
    kwargs: dict[str, Any] = dict(
        xa_arcmin=xa,
        ya_arcmin=ya,
        params=use_params,
        b_ln_ref=b_ref,
        v_dcr_ref=v_ref,
    )
    if g_psf is not None and "g_psf" in inspect.signature(colour_term.predict_physical_chromatic_moments).parameters:
        kwargs["g_psf"] = np.asarray(g_psf, dtype=np.float64)
    shift = colour_term.predict_physical_chromatic_moments(
        np.where(np.isfinite(b), b, b_ref),
        np.where(np.isfinite(v), v, v_ref),
        float(obs_geom.get("tan2_z", 0.0)),
        float(obs_geom.get("dcr_u1", 0.0)),
        float(obs_geom.get("dcr_u2", 0.0)),
        float(t_psf_arcsec2),
        **kwargs,
    )
    shift[:, 2] = np.expm1(shift[:, 2])
    return shift
