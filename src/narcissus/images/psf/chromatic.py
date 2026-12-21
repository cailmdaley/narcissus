"""PSF averaged over an object's spectrum, with wavelength-dependent seeing and DCR.

The monochromatic PSF is a Moffat (or Gaussian) whose width scales as
``FWHM(lam) = fwhm_ref * (lam / lam_ref)**seeing_alpha`` and whose centroid moves
toward the zenith by the differential chromatic refraction ``R(lam) - R(lam_ref)``.

`sed_photon_weights` reduces a spectrum and a bandpass to a few wavelengths and photon
weights; `sed_weighted_psf` sums the monochromatic profiles into one achromatic
``galsim.GSObject``, which every renderer in `narcissus.images` accepts (a GalSim
chromatic object would need its spectrum and bandpass at draw time);
`chromatic_psf_moments` gives the same PSF's unweighted moments in closed form.

`SpectralPsf` makes any achromatic PSF (a real PSFEx model, say) chromatic for image
simulations: it treats the given PSF as the PSF of the reference spectrum and, for each
object, sums copies of it dilated, sheared and shifted to each wavelength of the object's
own spectrum. `ChromaticOptics` holds the wavelength dependence (seeing, a focal-plane
optics tensor, and refraction); `galaxy_photon_weights` and `star_photon_weights` turn
catalogue photometry into the in-band photon distributions it renders.

Refraction comes from ``galsim.dcr``. Not differentiable.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "load_bandpass",
    "sed_photon_weights",
    "ChromaticPsfMoments",
    "chromatic_psf_moments",
    "sed_weighted_psf",
    "ChromaticOptics",
    "MEGACAM_R_OPTICS",
    "SpectralPsf",
    "fine_band_grid",
    "galaxy_photon_weights",
    "star_photon_weights",
    "parallactic_angle_deg",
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


# --- chromatic image simulations ----------------------------------------------


@dataclass(frozen=True)
class ChromaticOptics:
    """Wavelength dependence of a PSF around a reference wavelength.

    With ``l = ln(lam / lam_ref_nm)``, the monochromatic PSF at ``lam`` has trace
    ``T(lam) = T_ref * exp(-size_slope * l) - t_opt * l`` and reduced shear
    ``g(lam) = -(m1_opt, m2_opt) * l / T_ref`` relative to the PSF at ``lam_ref_nm``,
    and sits ``sqrt(dcr_scale)`` times the refraction difference ``R(lam) - R(lam_ref)``
    toward the zenith. ``t_opt``, ``m1_opt`` and ``m2_opt`` [arcsec^2] are
    ``(constant, per degree of focal-plane x, per degree of focal-plane y)``.
    Linearised, these are the moment shifts of ShapePipe's chromatic PSF model
    (``jax_psf_package.chromatic.predict_physical_chromatic_moments``) with
    ``d(b_ln) = -l``, so `MEGACAM_R_OPTICS` reproduces the slopes fitted on real stars.
    """

    lam_ref_nm: float = 644.20
    size_slope: float = 0.0
    t_opt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m1_opt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    m2_opt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dcr_scale: float = 1.0
    pressure_kpa: float = 61.5
    temp_k: float = 275.0
    h2o_pressure_kpa: float = 0.2
    latitude_deg: float = 19.825252

    def tensor(self, coeffs: tuple[float, float, float], fp_deg: tuple[float, float]) -> float:
        return coeffs[0] + coeffs[1] * fp_deg[0] + coeffs[2] * fp_deg[1]


# @sc [decision:images_and_psf.chromatic_psf_truth,label:megacam-r] chromatic-truth-megacam-r
# MegaCam r.MP9602 chromatic PSF fitted on 716 real UNIONS exposures (198,877 reserve
# stars; CosmoStat/shapepipe MEGACAM_CALIBRATED_PHYS at feat/stack5-option-a cb979685),
# with Maunakea refraction at 1.13x textbook (Pando unions/v2-1-0-run/jax-psf-chromatic).
MEGACAM_R_OPTICS = ChromaticOptics(
    lam_ref_nm=644.20,
    size_slope=0.9504,
    t_opt=(-0.00125, 0.04149, 0.03618),
    m1_opt=(-0.00632, 0.01715, 0.00155),
    m2_opt=(-0.00179, -0.00735, 0.00717),
    dcr_scale=1.13,
)


def parallactic_angle_deg(ha_deg: Any, dec_deg: Any, latitude_deg: float = 19.825252) -> Any:
    """Parallactic angle [deg], North through East to the zenith, from hour angle and declination."""
    ha = np.radians(np.asarray(ha_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    lat = np.radians(latitude_deg)
    return np.degrees(
        np.arctan2(
            np.sin(ha) * np.cos(lat),
            np.sin(lat) * np.cos(dec) - np.cos(lat) * np.sin(dec) * np.cos(ha),
        )
    )


def fine_band_grid(band: str | tuple[np.ndarray, np.ndarray], n_fine: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Equal-width wavelength bins across a band: ``(edges_nm (n_fine + 1,), centres_nm (n_fine,))``."""
    lam, _ = load_bandpass(band)
    edges = np.linspace(lam[0], lam[-1], n_fine + 1)
    return edges, 0.5 * (edges[:-1] + edges[1:])


def _binned_photon_rates(
    wave_nm: np.ndarray, flam: np.ndarray, band: Any, edges: np.ndarray, redshifts: np.ndarray
) -> np.ndarray:
    """Photon rate ``lam f_lam(lam / (1 + z)) T(lam)`` integrated over each bin, ``(S, Z, K)``."""
    bp_lam, bp_t = load_bandpass(band)
    fine = np.linspace(edges[0], edges[-1], 40 * (edges.size - 1) + 1)
    trans = np.interp(fine, bp_lam, bp_t)
    bin_of = np.clip(np.searchsorted(edges, fine, side="right") - 1, 0, edges.size - 2)
    dl = np.gradient(fine)
    out = np.empty((flam.shape[0], redshifts.size, edges.size - 1))
    for iz, z in enumerate(redshifts):
        rest = fine / (1.0 + z)
        for s, f in enumerate(flam):
            rate = fine * np.interp(rest, wave_nm, f, left=0.0, right=0.0) * trans * dl
            out[s, iz] = np.bincount(bin_of, rate, minlength=edges.size - 1)
    return out


def galaxy_photon_weights(
    z: np.ndarray,
    mags: np.ndarray,
    phot_bands: Sequence[str],
    *,
    band: Any = "cfht_megacam-r",
    n_fine: int = 32,
    frac_err: float = 0.05,
) -> np.ndarray:
    """In-band photon weights of galaxies from their redshift and broad-band magnitudes.

    Fits each galaxy's magnitudes with a non-negative mix of the five Blanton & Roweis
    (2007) templates at its redshift (Madau IGM included), and returns the mix's photon
    distribution across `fine_band_grid` bins of ``band``, summing to 1.

    Parameters
    ----------
    z : np.ndarray
        Redshifts, shape ``(N,)``.
    mags : np.ndarray
        AB magnitudes in ``phot_bands``, shape ``(N, B)``.
    phot_bands : sequence of str
        Bandpass names from :func:`narcissus.galaxies.population.bandpass_names`.
    frac_err : float, optional
        Fractional flux error assigned to every band in the fit.
    """
    from scipy.optimize import nnls

    from narcissus.galaxies.population import _library, sed_tables

    lib = _library()
    tables = sed_tables(list(phot_bands), z_max=4.0, dz=0.01)
    zg = np.asarray(tables.z)
    gal_flux = np.asarray(tables.galaxy)  # (T, Z, B), per unit rest-frame B luminosity
    wave = lib["galaxy_wavelength"].astype(np.float64)
    flam = lib["galaxy_templates"].astype(np.float64)
    # Same per-template normalisation as `sed_tables` (unit rest-frame B-band f_nu).
    from narcissus.galaxies.population import _GALAXY_REFERENCE_BAND, _band_mean, _bandpass

    ref = _band_mean(wave, flam * wave**2, _bandpass(_GALAXY_REFERENCE_BAND), np.zeros(1), igm=False)[:, 0]
    edges, _ = fine_band_grid(band, n_fine)
    rates = _binned_photon_rates(wave / 10.0, flam / ref[:, None], band, edges, zg)  # (T, Z, K)

    z = np.asarray(z, dtype=np.float64)
    flux = 10.0 ** (-0.4 * np.asarray(mags, dtype=np.float64))
    iz = np.clip(np.rint(z / 0.01).astype(int) - 1, 0, zg.size - 1)
    out = np.empty((z.size, n_fine))
    for i in range(z.size):
        a_mat = gal_flux[:, iz[i], :].T / (frac_err * flux[i])[:, None]
        coef, _ = nnls(a_mat, np.ones(flux.shape[1]))
        w = coef @ rates[:, iz[i], :]
        out[i] = w / w.sum()
    return out.astype(np.float32)


def star_photon_weights(
    mags: np.ndarray,
    phot_bands: Sequence[str],
    *,
    band: Any = "cfht_megacam-r",
    n_fine: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """In-band photon weights of stars matched to the nearest stellar template by colour.

    Each star takes the template (of the 28 Pickles spectra in the library) whose
    colours in ``phot_bands`` best match its own after removing the mean magnitude.

    Returns
    -------
    weights : np.ndarray
        Photon weights per template, shape ``(28, n_fine)``, each summing to 1.
    template : np.ndarray
        Index of each star's template, shape ``(N,)``.
    """
    from narcissus.galaxies.population import _library, sed_tables

    lib = _library()
    colours = np.asarray(sed_tables(list(phot_bands), z_max=0.02, dz=0.01).star)  # (K, B)
    m = np.asarray(mags, dtype=np.float64)
    d = (m - m.mean(1, keepdims=True))[:, None, :] - (colours - colours.mean(1, keepdims=True))[None]
    template = np.argmin(np.sum(d**2, axis=-1), axis=1)
    edges, _ = fine_band_grid(band, n_fine)
    rates = _binned_photon_rates(
        lib["star_wavelength"].astype(np.float64) / 10.0,
        lib["star_templates"].astype(np.float64),
        band,
        edges,
        np.zeros(1),
    )[:, 0]
    return (rates / rates.sum(1, keepdims=True)).astype(np.float32), template


@dataclass
class SpectralPsf:
    """Chromatic PSF for image simulations, built around an achromatic PSF.

    The achromatic PSF handed to :meth:`render` (a PSFEx model, say) stands for the PSF of
    the reference spectrum at ``optics.lam_ref_nm``. Each object of library row
    ``sed_id`` is drawn through the photon-weighted sum of copies of that PSF at
    ``n_render`` wavelengths, each copy dilated, sheared and shifted as `ChromaticOptics`
    prescribes. A spectrum concentrated at the reference wavelength, at the zenith,
    returns the input PSF.

    Attributes
    ----------
    optics : ChromaticOptics
        Wavelength dependence.
    lam_nm : np.ndarray
        Centres of the fine wavelength bins [nm], shape ``(K,)`` (see `fine_band_grid`).
    weights : np.ndarray
        Photon weights per library row, shape ``(S, K)``.
    n_render : int
        Number of wavelengths each object is drawn at: the fine bins are merged into
        ``n_render`` contiguous groups, each at its photon-weighted mean wavelength.
    focal_plane : callable, optional
        ``(ccd_id, x, y) -> (x_deg, y_deg)`` focal-plane position of a CCD pixel
        (1-based); without it the optics tensor takes its constant term.
    """

    optics: ChromaticOptics
    lam_nm: np.ndarray
    weights: np.ndarray
    n_render: int = 5
    focal_plane: Callable[[int, float, float], tuple[float, float]] | None = None
    _nodes: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=np.float64)
        groups = np.array_split(np.arange(w.shape[1]), self.n_render)
        gw = np.stack([w[:, g].sum(1) for g in groups], axis=1)
        glam = np.stack([w[:, g] @ self.lam_nm[g] for g in groups], axis=1) / np.where(gw > 0, gw, 1.0)
        self._nodes = (glam, gw)

    def nodes(self, sed_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Render wavelengths [nm] and photon weights of library row ``sed_id``."""
        lam, w = self._nodes[0][sed_id], self._nodes[1][sed_id]
        keep = w > 0
        return lam[keep], w[keep]

    def render(
        self,
        psf_ref: Any,
        sed_id: int,
        *,
        t_ref: float,
        zenith_deg: float,
        parallactic_deg: float,
        fp_deg: tuple[float, float] = (0.0, 0.0),
    ) -> Any:
        """Chromatic PSF of one object as a unit-flux ``galsim.GSObject`` in sky coordinates.

        Parameters
        ----------
        psf_ref : galsim.GSObject
            Unit-flux PSF of the reference spectrum, in sky coordinates (+west, +north)
            [arcsec].
        sed_id : int
            Library row of the object's spectrum.
        t_ref : float
            Trace of ``psf_ref``'s second moments [arcsec^2] (adaptive, as ShapePipe
            measures it), the ``T_ref`` of `ChromaticOptics`.
        zenith_deg, parallactic_deg : float
            Zenith angle and parallactic angle (North through East) of the exposure [deg].
        fp_deg : tuple of float
            Focal-plane position [deg] for the optics tensor.
        """
        o = self.optics
        lam, w = self.nodes(sed_id)
        ell = np.log(lam / o.lam_ref_nm)
        scale = np.sqrt(np.exp(-o.size_slope * ell) - o.tensor(o.t_opt, fp_deg) * ell / t_ref)
        g1 = -o.tensor(o.m1_opt, fp_deg) * ell / t_ref
        g2 = -o.tensor(o.m2_opt, fp_deg) * ell / t_ref
        shift = np.sqrt(o.dcr_scale) * _dcr_shift_arcsec(
            lam,
            o.lam_ref_nm,
            zenith_deg,
            pressure=o.pressure_kpa,
            temperature=o.temp_k,
            H2O_pressure=o.h2o_pressure_kpa,
        )
        shift -= np.sum(w * shift)
        q = np.radians(parallactic_deg)
        parts = [
            psf_ref.shear(g1=a, g2=b).dilate(c).shift(-s * np.sin(q), s * np.cos(q)) * f
            for a, b, c, s, f in zip(g1, g2, scale, shift, w)
        ]
        return parts[0] if len(parts) == 1 else _galsim().Add(parts)


def _galsim():
    import galsim

    return galsim
