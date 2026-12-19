"""Physical `psf_true` simulation: atmospheric phase screens, optics, chromaticity, and DCR.

Models the true physical PSF entering a ground-based telescope (distinct from the fitted
`psf_model`):
1. Multi-layer frozen-flow von Kármán atmospheric phase screens (`GalSim AtmosphericScreen`
   + `SecondKick`), split into free atmosphere (Els et al. 2009 Maunakea 13N profile scaled
   to MASS seeing), ground layer (DIMM minus MASS), and optional dome/mirror layer, with
   line-of-sight airmass scaling and Bufton (1973) wind speeds projected onto the sky plane.
2. Chromatic wavelength sampling (`WavelengthSampler`) and differential chromatic
   refraction (`DcrPhotonOp`) displacing photons toward the local zenith.
3. Field-dependent Noll Zernike optical aberrations (`OpticalScreen`), per-night piston and
   tilt, per-CCD defocus, and detector charge diffusion.
4. Optional anisotropic zenith-directed PSF elongation scaling as $\\tan^2 z$, and one
   reduced shear per exposure (`PhysicalPsfConfig.exposure_ellipticity`, in the
   `(+west, +north)` sky frame) for guiding and tracking errors.

`PhysicalPsfField` conforms to `narcissus.contracts.PsfField` (`includes_pixel=True`,
`StampOrigin.TRUE_CENTER`, unit-sum postage stamps).

Not differentiable: photon-shooting GalSim phase-screen simulation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
import zlib

from jaxtyping import ArrayLike, Float, Int, PRNGKeyArray
import numpy as np

from narcissus.contracts import PsfStamp, RenderMode, StampOrigin

__all__ = [
    "AtmosphereConfig",
    "AtmosphereLayer",
    "ChromaticConfig",
    "DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2",
    "DEFAULT_JITTER_SIGMA_ANISO_ARCSEC",
    "DEFAULT_JITTER_SIGMA_ISO_ARCSEC",
    "DriftConfig",
    "FreshSpatialConfig",
    "GriddedPsfField",
    "JitterKernel",
    "OpticsConfig",
    "PhysicalPsfConfig",
    "PhysicalPsfField",
    "SiteConfig",
    "StarContaminationConfig",
    "anisotropic_zenith_stretch",
    "binary_moments_from_latents",
    "brighter_fatter_moments",
    "build_atmosphere_layers",
    "bufton_wind",
    "ccd_pathologies_from_latents",
    "chip_flatness_delta_t",
    "chip_flatness_from_latents",
    "chromatic_size_factor",
    "cn2_from_seeing",
    "draw_psf_latents",
    "enu_sky_basis",
    "fresh_spatial_from_latents",
    "instrument_drift_from_latents",
    "jitter_from_latents",
    "megacam_layout",
    "noll_zernikes",
    "powerlaw_lam_eff",
    "project_enu_to_sky",
    "r0_from_cn2",
    "render_physical_psf_grid",
    "sed_beta_from_gi",
    "simulate_star_moments",
    "unweighted_moments",
    "zenith_direction_sky",
]

# Calibrated anisotropic/isotropic guiding jitter amplitudes [arcsec] bringing simulated
# per-exposure ellipticity RMS from 0.0151 to the real UNIONS value of 0.0264.
# @sc [decision:images_and_psf.psf_model]
DEFAULT_JITTER_SIGMA_ANISO_ARCSEC: float = 0.0857
# @sc [decision:images_and_psf.psf_model]
DEFAULT_JITTER_SIGMA_ISO_ARCSEC: float = 0.030
# Chip-scale non-flatness peak-to-trough depth along the 4612-px axis (0.5% of T ~ 0.30 arcsec^2).
DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2: float = 0.0015

# Els et al. (2009) Maunakea 13N median free-atmosphere MASS profile.
DEFAULT_FREE_ALT_KM: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_FREE_CN2_M13: tuple[float, ...] = (
    5.11e-15,
    2.46e-15,
    8.98e-16,
    1.72e-14,
    6.21e-15,
    2.03e-14,
)
DEFAULT_GROUND_ALT_KM: tuple[float, ...] = (0.025, 0.200)
DEFAULT_GROUND_WEIGHTS: tuple[float, ...] = (0.6, 0.4)


def cn2_from_seeing(fwhm_500_arcsec: float) -> float:
    """Integrated $C_n^2\\,dh$ [$\\mathrm{m}^{1/3}$] for Kolmogorov FWHM [arcsec] at 500 nm."""
    if fwhm_500_arcsec <= 0.0:
        raise ValueError(f"fwhm_500_arcsec must be > 0, got {fwhm_500_arcsec}")
    r0 = 0.98 * 500e-9 / np.radians(float(fwhm_500_arcsec) / 3600.0)
    k = 2.0 * np.pi / 500e-9
    return float(r0 ** (-5.0 / 3.0) / (0.423 * k * k))


def r0_from_cn2(j_m13: float) -> float:
    """Fried parameter $r_0(500\\,\\mathrm{nm})$ [m] from integrated $C_n^2\\,dh$ [$\\mathrm{m}^{1/3}$]."""
    if j_m13 <= 0.0:
        raise ValueError(f"j_m13 must be > 0, got {j_m13}")
    k = 2.0 * np.pi / 500e-9
    return float((0.423 * k * k * float(j_m13)) ** (-3.0 / 5.0))


def bufton_wind(altitude_asl_km: float | np.ndarray) -> np.ndarray | float:
    """Bufton (1973) wind speed [m/s] as a function of altitude above sea level [km]."""
    h = np.asarray(altitude_asl_km, dtype=np.float64)
    speed = 5.0 + 30.0 * np.exp(-((h - 9.4) / 4.8) ** 2)
    return float(speed) if np.ndim(altitude_asl_km) == 0 else speed


def enu_sky_basis(
    alt_deg: float,
    az_deg: float,
    *,
    lat_deg: float = 19.8253,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(los, e_west, e_north)` unit vectors in local `(East, North, Up)` coordinates."""
    a = np.radians(float(alt_deg))
    az = np.radians(float(az_deg))
    phi = np.radians(float(lat_deg))
    los = np.array([np.cos(a) * np.sin(az), np.cos(a) * np.cos(az), np.sin(a)], dtype=np.float64)
    pole = np.array([0.0, np.cos(phi), np.sin(phi)], dtype=np.float64)
    e_north = pole - float(pole @ los) * los
    e_north /= np.linalg.norm(e_north)
    e_east = np.cross(e_north, los)
    return los, -e_east, e_north


def project_enu_to_sky(
    vec_enu: np.ndarray,
    alt_deg: float,
    az_deg: float,
    *,
    lat_deg: float = 19.8253,
) -> tuple[float, float]:
    """Project an `(East, North, Up)` vector onto the sky-tangent `(west, north)` basis."""
    _, e_west, e_north = enu_sky_basis(alt_deg, az_deg, lat_deg=lat_deg)
    v = np.asarray(vec_enu, dtype=np.float64)
    return float(v @ e_west), float(v @ e_north)


def zenith_direction_sky(
    alt_deg: float,
    az_deg: float,
    *,
    lat_deg: float = 19.8253,
) -> tuple[float, float]:
    """Unit `(west, north)` direction vector pointing toward local zenith on the sky plane."""
    zw, zn = project_enu_to_sky(np.array([0.0, 0.0, 1.0]), alt_deg, az_deg, lat_deg=lat_deg)
    norm = float(np.hypot(zw, zn))
    if norm == 0.0:
        return (0.0, 1.0)
    return (zw / norm, zn / norm)


def anisotropic_zenith_stretch(
    e1: float | np.ndarray,
    e2: float | np.ndarray,
    *,
    airmass: float,
    zenith_pa_rad: float,
    coeff_tan2z: float,
) -> tuple[np.ndarray | float | np.floating, np.ndarray | float | np.floating]:
    """Add zenith-aligned anisotropic PSF elongation scaling with $\\tan^2 z = X^2 - 1$.

    Parameters
    ----------
    e1, e2 : float or np.ndarray
        Baseline PSF ellipticity components in the sky frame.
    airmass : float
        Exposure airmass $X \\ge 1$.
    zenith_pa_rad : float
        Position angle [radians] of the zenith direction in the same frame as `(e1, e2)`.
    coeff_tan2z : float
        Amplitude $\\alpha$ such that $\\Delta e_{\\mathrm{zen}} = \\alpha \\tan^2 z$.

    Returns
    -------
    e1_out, e2_out : np.ndarray
        Stretched PSF ellipticity components.
    """
    tan2_z = max(float(airmass) ** 2 - 1.0, 0.0)
    de = float(coeff_tan2z) * tan2_z
    c2 = np.cos(2.0 * float(zenith_pa_rad))
    s2 = np.sin(2.0 * float(zenith_pa_rad))
    return (
        np.asarray(e1, dtype=np.float64) + de * c2,
        np.asarray(e2, dtype=np.float64) + de * s2,
    )


def sed_beta_from_gi(gi_color: float | np.ndarray) -> np.ndarray | float | np.floating:
    """Power-law SED slope $\\beta$ ($f_\\lambda \\propto \\lambda^\\beta$) matching AB $g - i$.

    Uses $g = 475\\,\\mathrm{nm}$ and $i = 770\\,\\mathrm{nm}$:
    $g - i = 2.5(\\beta + 2)\\log_{10}(770 / 475)$, so redder objects have larger $\\beta$.
    """
    return -2.0 + np.asarray(gi_color, dtype=np.float64) / (2.5 * np.log10(770.0 / 475.0))


def powerlaw_lam_eff(
    beta: float,
    *,
    band_nm: tuple[float, float] = (566.0, 714.0),
    lam0_nm: float = 640.0,
) -> float:
    """Photon-weighted effective wavelength [nm] of $f_\\lambda \\propto \\lambda^\\beta$ in a top-hat band."""
    w = np.linspace(float(band_nm[0]), float(band_nm[1]), 200)
    photons = (w / float(lam0_nm)) ** float(beta) * w
    return float(np.sum(w * photons) / np.sum(photons))


@dataclass(frozen=True)
class SiteConfig:
    """Observing site, telescope aperture, and bandpass geometry (defaults: CFHT MegaPrime r)."""

    lat_deg: float = 19.8253
    elevation_km: float = 4.2
    diam_m: float = 3.58
    obscuration: float = 0.38
    n_struts: int = 4
    strut_width_m: float = 0.05
    pixel_scale_arcsec: float = 0.187
    band_nm: tuple[float, float] = (566.0, 714.0)
    lam0_nm: float = 640.0
    fov_deg: float = 1.3
    charge_diffusion_arcsec: float = 0.04


@dataclass(frozen=True)
class AtmosphereConfig:
    """Per-exposure atmospheric state for frozen-flow von Kármán phase screens.

    The phase screens hold turbulence below `kcrit / r0_500` cycles per metre and GalSim's second
    kick adds the rest. A screen of pixel `screen_scale_m` resolves turbulence well only up to about
    40% of its Nyquist frequency `1 / (2 screen_scale_m)`; turbulence between there and the split
    is lost and the PSF comes out too small. `kcrit=None` sets the split to `1 / 2.5` of the
    Nyquist frequency, `kcrit = r0_500 / (5 screen_scale_m)`, so any screen pixel gives the size of
    GalSim's analytic von Kármán PSF and `screen_scale_m` trades only memory against how much
    turbulence varies across the field.
    """

    airmass: float = 1.1
    alt_deg: float = 65.0
    az_deg: float = 180.0
    exptime_s: float = 300.0
    dimm_seeing_arcsec: float = 0.65
    mass_seeing_arcsec: float = 0.35
    wind_speed_mps: float = 6.0
    wind_dir_deg: float = 90.0
    pressure_kpa: float = 61.7
    temp_k: float = 275.0
    outer_scale_m: float = 25.5
    dome_speed_mps: float = 1.0
    free_alt_km: tuple[float, ...] = DEFAULT_FREE_ALT_KM
    free_cn2_m13: tuple[float, ...] = DEFAULT_FREE_CN2_M13
    ground_alt_km: tuple[float, ...] = DEFAULT_GROUND_ALT_KM
    ground_weights: tuple[float, ...] = DEFAULT_GROUND_WEIGHTS
    atm_scale: float = 1.0
    gl_scale: float = 1.0
    screen_scale_m: float = 0.5
    max_screen_size_m: float = 4096.0
    kcrit: float | None = None
    include_free: bool = True
    include_ground: bool = True
    include_dome: bool = True


@dataclass(frozen=True)
class JitterKernel:
    """Per-exposure anisotropic Gaussian guiding/wind-shake blur in sky-tangent arcsec^2.

    Defined by its unweighted second-moment covariance matrix ``[[qxx, qxy], [qxy, qyy]]``.
    """

    qxx: float = 0.0
    qyy: float = 0.0
    qxy: float = 0.0

    @property
    def is_zero(self) -> bool:
        return self.qxx == 0.0 and self.qyy == 0.0 and self.qxy == 0.0

    @property
    def moments(self) -> Float[np.ndarray, "3"]:
        """Exact unweighted second moments ``[T, M1, M2]`` [arcsec^2] where ``M1 = (qxx - qyy)/2``."""
        return np.array(
            [self.qxx + self.qyy, 0.5 * (self.qxx - self.qyy), self.qxy], dtype=np.float64
        )


def jitter_from_latents(
    z: Float[ArrayLike, "2"],
    *,
    sigma_aniso_arcsec: float = DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    sigma_iso_arcsec: float = DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
) -> JitterKernel:
    """Map two unit-normal latents to a positive-definite per-exposure Gaussian `JitterKernel`.

    The spin-2 moments ``(M1, M2) = sigma_aniso_arcsec**2 * z`` are isotropic Gaussian, and the
    trace ``T = 2 * sigma_iso_arcsec**2 + 2 * hypot(M1, M2)`` guarantees a positive-semidefinite
    covariance matrix for every draw.
    """
    zv = np.asarray(z, dtype=np.float64)
    s2 = float(sigma_aniso_arcsec) ** 2
    m1 = s2 * float(zv[0])
    m2 = s2 * float(zv[1])
    half_t = float(sigma_iso_arcsec) ** 2 + float(np.hypot(m1, m2))
    return JitterKernel(qxx=half_t + m1, qyy=half_t - m1, qxy=m2)


@dataclass(frozen=True)
class DriftConfig:
    """Two-timescale camera-fixed instrument-state drift across exposures.

    Default weights and timescales match measured MegaCam temporal correlations:
    0.77 at 3 min (0.71–0.80 under 4 min), 0.40 at 1.5 h, and 0.20 at 24 h (next night).
    Global focal-plane focus and tilt drift via ``sigma_night_state_waves``, while per-CCD
    defocus and tilt drift (``sigma_ccd_defocus_waves``, ``sigma_ccd_tilt_waves``) set the
    persistent fraction of the per-CCD residual left after removing a degree-6 focal plane.
    """

    w_fast: float = 0.47
    tau_fast_s: float = 3060.0
    w_slow: float = 0.33
    tau_slow_s: float = 172_800.0
    w_fresh: float = 0.20
    sigma_night_state_waves: tuple[float, float, float] = (0.06, 0.05, 0.05)
    sigma_ccd_defocus_waves: float = 0.017
    sigma_ccd_tilt_waves: float = 0.028


def instrument_drift_from_latents(
    z_drift: Float[ArrayLike, "n_exp 3 d"],
    exposure_times_s: Float[ArrayLike, "n_exp"],
    *,
    config: DriftConfig = DriftConfig(),
) -> Float[np.ndarray, "n_exp d"]:
    """Generate unit-variance correlated camera-state trajectories `(n_exp, d)` from latents.

    Uses exact continuous-time Ornstein-Uhlenbeck updates for the fast and slow camera modes
    plus an independent fresh component, giving autocorrelation
    ``w_fast * exp(-dt / tau_fast) + w_slow * exp(-dt / tau_slow)`` for ``dt > 0``.
    """
    z = np.asarray(z_drift, dtype=np.float64)
    times = np.asarray(exposure_times_s, dtype=np.float64)
    n_exp, _, d = z.shape
    x_fast = np.zeros((n_exp, d), dtype=np.float64)
    x_slow = np.zeros((n_exp, d), dtype=np.float64)
    if n_exp > 0:
        x_fast[0] = z[0, 0]
        x_slow[0] = z[0, 1]
    for e in range(1, n_exp):
        dt = max(float(times[e] - times[e - 1]), 0.0)
        af = float(np.exp(-dt / float(config.tau_fast_s)))
        as_ = float(np.exp(-dt / float(config.tau_slow_s)))
        x_fast[e] = af * x_fast[e - 1] + np.sqrt(max(1.0 - af * af, 0.0)) * z[e, 0]
        x_slow[e] = as_ * x_slow[e - 1] + np.sqrt(max(1.0 - as_ * as_, 0.0)) * z[e, 1]
    return (
        np.sqrt(float(config.w_fast)) * x_fast
        + np.sqrt(float(config.w_slow)) * x_slow
        + np.sqrt(float(config.w_fresh)) * z[:, 2]
    )


@dataclass(frozen=True)
class ChromaticConfig:
    """Empirical chromatic PSF size law with a focal-plane colour-slope wedge.

    Default ``size_alpha = -0.73`` matches MegaCam quasar measurements (pure Kolmogorov is
    ``-0.40``), and ``focal_plane_slope`` tilts the exponent linearly across ``(u, v) / R_f``.
    """

    size_alpha: float = -0.73
    focal_plane_slope: tuple[float, float] = (0.25, -0.15)


def chromatic_size_factor(
    gi_color: float | Float[ArrayLike, "n"],
    u_arcsec: float | Float[ArrayLike, "n"],
    v_arcsec: float | Float[ArrayLike, "n"],
    *,
    config: ChromaticConfig = ChromaticConfig(),
    site: SiteConfig = SiteConfig(),
    field_radius_arcsec: float = 0.6 * 3600.0,
) -> np.ndarray | float:
    """Multiplicative PSF size ratio ``T(lambda, u, v) / T(lambda0, u, v)``."""
    scalar = np.ndim(gi_color) == 0 and np.ndim(u_arcsec) == 0 and np.ndim(v_arcsec) == 0
    gi = np.atleast_1d(np.asarray(gi_color, dtype=np.float64))
    u = np.atleast_1d(np.asarray(u_arcsec, dtype=np.float64))
    v = np.atleast_1d(np.asarray(v_arcsec, dtype=np.float64))
    beta = np.atleast_1d(np.asarray(sed_beta_from_gi(gi), dtype=np.float64))
    lam_eff = np.array(
        [powerlaw_lam_eff(float(b), band_nm=site.band_nm, lam0_nm=site.lam0_nm) for b in beta],
        dtype=np.float64,
    )
    su, sv = config.focal_plane_slope
    alpha = float(config.size_alpha) + float(su) * (u / float(field_radius_arcsec)) + float(sv) * (
        v / float(field_radius_arcsec)
    )
    ratio = (lam_eff / float(site.lam0_nm)) ** alpha
    return float(ratio[0]) if scalar else ratio


@dataclass(frozen=True)
class FreshSpatialConfig:
    """Seeing-independent per-exposure spatially correlated residual field.

    Models fresh per-exposure focal-plane variation (e.g. dome, mirror, and CCD-scale
    atmospheric turbulence) as a stationary isotropic 2D Matérn-3/2 random Fourier field
    whose per-component reduced-shear ellipticity RMS ``e_rms`` (matching ``M_k / T ≈ g_k``,
    not distortion ``2g``) and fractional-size amplitude ``t_rel_rms`` do not scale with
    atmospheric seeing.
    """

    e_rms: float = 0.0046
    t_rel_rms: float = 0.006
    corr_arcmin: float = 3.2
    n_modes: int = 48


def fresh_spatial_from_latents(
    z_fresh: Float[ArrayLike, "n_exp 3 n_modes"],
    u_arcmin: Float[ArrayLike, "n"],
    v_arcmin: Float[ArrayLike, "n"],
    exp_idx: Int[ArrayLike, "n"],
    *,
    config: FreshSpatialConfig = FreshSpatialConfig(),
    k_uv_inv_arcmin: Float[ArrayLike, "n_modes 2"] | None = None,
) -> Float[np.ndarray, "n 3"]:
    """Evaluate a seeing-independent per-exposure isotropic 2D field ``[dT/T, dg1, dg2]`` at stars."""
    z = np.asarray(z_fresh, dtype=np.float64)
    u = np.asarray(u_arcmin, dtype=np.float64)
    v = np.asarray(v_arcmin, dtype=np.float64)
    exp = np.asarray(exp_idx, dtype=np.int64)
    n_exp, _, n_modes = z.shape
    half = n_modes // 2
    if k_uv_inv_arcmin is None:
        # Isotropic wavevectors in [0, pi) with 2D Matérn-3/2 radial quantile spacing
        # (P(k) ~ (1 + (k L)^2)^(-5/2), radial CDF 1 - (1 + (k L)^2)^(-3/2)).
        ang = (np.arange(half, dtype=np.float64) + 0.5) * np.pi / max(half, 1)
        perm = np.random.default_rng(12345).permutation(half)
        u_q = ((np.arange(half, dtype=np.float64) + 0.5) / max(half, 1))[perm]
        rad = np.sqrt((1.0 - u_q) ** (-2.0 / 3.0) - 1.0) / max(float(config.corr_arcmin), 1e-3)
        k_uv = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    else:
        k_uv = np.asarray(k_uv_inv_arcmin, dtype=np.float64)[:half]

    out = np.zeros((len(exp), 3), dtype=np.float64)
    scales = np.array([config.t_rel_rms, config.e_rms, config.e_rms], dtype=np.float64)
    norm = np.sqrt(1.0 / max(half, 1))
    for e in range(n_exp):
        m = exp == e
        if not np.any(m):
            continue
        arg = u[m, None] * k_uv[None, :, 0] + v[m, None] * k_uv[None, :, 1]
        c_basis = np.cos(arg)
        s_basis = np.sin(arg)
        for comp in range(3):
            field = norm * (c_basis @ z[e, comp, :half] + s_basis @ z[e, comp, half : 2 * half])
            out[m, comp] = scales[comp] * field
    return out


@dataclass(frozen=True)
class StarContaminationConfig:
    """Training-star systematics biasing observed star moments relative to the true galaxy PSF.

    - Unresolved Gaia binaries add exact unweighted second moments ``q / (1 + q)^2 * d d^T``.
    - Brighter-fatter broadens bright stars as ``bf_t_at_ref_arcsec2 * (snr / snr_ref)^2``
      (capped at ``bf_max_t_arcsec2``), with optional pixel-axis ellipticity anisotropy.
    """

    binary_fraction: float = 0.06
    binary_sep_range_arcsec: tuple[float, float] = (0.08, 0.35)
    binary_flux_ratio_range: tuple[float, float] = (0.15, 1.0)
    bf_t_at_ref_arcsec2: float = 0.004
    bf_snr_ref: float = 250.0
    bf_max_t_arcsec2: float = 0.010
    bf_e1_fraction: float = 0.10


def binary_moments_from_latents(
    u_binary: Float[ArrayLike, "n 4"],
    *,
    config: StarContaminationConfig = StarContaminationConfig(),
) -> tuple[Float[np.ndarray, "n 3"], np.ndarray]:
    """Map uniform ``[0, 1)`` latents `(n, 4)` to unresolved-binary additive moments and mask."""
    u = np.asarray(u_binary, dtype=np.float64)
    is_bin = u[:, 0] < float(config.binary_fraction)
    s0, s1 = config.binary_sep_range_arcsec
    q0, q1 = config.binary_flux_ratio_range
    sep = float(s0) + (float(s1) - float(s0)) * u[:, 1]
    q = float(q0) + (float(q1) - float(q0)) * u[:, 2]
    pa = 2.0 * np.pi * u[:, 3]
    dx = sep * np.cos(pa)
    dy = sep * np.sin(pa)
    w = np.where(is_bin, q / (1.0 + q) ** 2, 0.0)
    d_t = w * (dx * dx + dy * dy)
    d_m1 = w * 0.5 * (dx * dx - dy * dy)
    d_m2 = w * (dx * dy)
    return np.column_stack([d_t, d_m1, d_m2]), is_bin


def brighter_fatter_moments(
    snr: Float[ArrayLike, "n"],
    *,
    config: StarContaminationConfig = StarContaminationConfig(),
) -> Float[np.ndarray, "n 3"]:
    """Additive brighter-fatter moments `[dT, dM1, dM2]` [arcsec^2] as a function of star S/N."""
    s = np.maximum(np.asarray(snr, dtype=np.float64), 0.0)
    dt = np.minimum(
        float(config.bf_t_at_ref_arcsec2) * (s / float(config.bf_snr_ref)) ** 2,
        float(config.bf_max_t_arcsec2),
    )
    dm1 = float(config.bf_e1_fraction) * dt
    return np.column_stack([dt, dm1, np.zeros_like(dt)])


@dataclass(frozen=True)
class OpticsConfig:
    """Field-dependent Noll Zernike aberration model (waves at `lam0_nm`)."""

    field_radius_arcsec: float = 0.6 * 3600.0
    defocus_curv: float = 0.10
    astig_const: tuple[float, float] = (0.04, 0.04)
    astig_field: float = 0.25
    astig_rot: float = 0.0
    coma_field: float = 0.12
    night_state: tuple[float, float, float] = (0.0, 0.0, 0.0)
    astig_mult_shear: float = 0.0
    ccd_defocus: Mapping[int, float] = field(default_factory=dict)
    ccd_height: Mapping[int, float] = field(default_factory=dict)
    ccd_tilt: Mapping[int, tuple[float, float]] = field(default_factory=dict)
    ccd_centers_arcsec: Mapping[int, tuple[float, float]] = field(default_factory=dict)
    ccd_half_size_arcsec: tuple[float, float] = (0.5 * 2048.0 * 0.187, 0.5 * 4612.0 * 0.187)
    ccd_extra_T: Mapping[int, float] = field(default_factory=dict)
    ccd_flatness_amp_arcsec2: Mapping[int, float] = field(default_factory=dict)
    ccd_flatness_phase: Mapping[int, float] = field(default_factory=dict)


def chip_flatness_from_latents(
    u_phase: Float[ArrayLike, "n_ccd"],
    ccd_ids: Sequence[int],
    *,
    amp_arcsec2: float = DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2,
) -> tuple[dict[int, float], dict[int, float]]:
    """Map uniform ``[0, 1)`` latents to per-CCD chip-non-flatness amplitudes and phases."""
    up = np.asarray(u_phase, dtype=np.float64)
    amps = {int(c): float(amp_arcsec2) for c in ccd_ids}
    phases = {int(c): float(2.0 * np.pi * up[i]) for i, c in enumerate(ccd_ids)}
    return amps, phases


def chip_flatness_delta_t(
    v_arcsec: float,
    *,
    optics: OpticsConfig,
    ccd_id: int | None,
) -> float:
    """Additive size pattern ``dT`` [arcsec^2] along the 4612-pixel chip axis (non-negative)."""
    if ccd_id is None or ccd_id not in optics.ccd_flatness_amp_arcsec2:
        return 0.0
    amp = float(optics.ccd_flatness_amp_arcsec2[ccd_id])
    if amp <= 0.0:
        return 0.0
    _, vc = optics.ccd_centers_arcsec.get(ccd_id, (0.0, 0.0))
    hv = float(optics.ccd_half_size_arcsec[1])
    eta = (float(v_arcsec) - float(vc)) / max(hv, 1e-6)
    phi = float(optics.ccd_flatness_phase.get(ccd_id, 0.0))
    # Exact extrema of cos(t) + 0.35 * cos(2t): max = 1.35 at t=0, min = -0.70714286 at cos(t) = -1/1.4.
    raw = np.cos(2.0 * np.pi * eta + phi) + 0.35 * np.cos(4.0 * np.pi * eta + 2.0 * phi)
    w_min = -0.35 - 1.0 / (8.0 * 0.35)
    w_max = 1.35
    return float(amp * np.clip((raw - w_min) / (w_max - w_min), 0.0, 1.0))


def ccd_pathologies_from_latents(
    z_ccd: Float[ArrayLike, "n_ccd 3"],
    ccd_centers_arcsec: Mapping[int, tuple[float, float]],
    *,
    sigma_height_waves: float = 0.08,
    sigma_tilt_waves: float = 0.06,
    ccd_ids: Sequence[int] | None = None,
) -> tuple[dict[int, float], dict[int, tuple[float, float]]]:
    """Map unit-normal latents `(n_ccd, 3)` to per-CCD height offsets and `(u, v)` chip tilts."""
    z = np.asarray(z_ccd, dtype=np.float64)
    ids = list(range(z.shape[0])) if ccd_ids is None else [int(c) for c in ccd_ids]
    heights: dict[int, float] = {}
    tilts: dict[int, tuple[float, float]] = {}
    for row, cid in enumerate(ids):
        if cid in ccd_centers_arcsec:
            heights[cid] = float(sigma_height_waves) * float(z[row, 0])
            tilts[cid] = (
                float(sigma_tilt_waves) * float(z[row, 1]),
                float(sigma_tilt_waves) * float(z[row, 2]),
            )
    return heights, tilts


def noll_zernikes(
    u_arcsec: float,
    v_arcsec: float,
    *,
    optics: OpticsConfig,
    ccd_id: int | None = None,
    include_optics: bool = True,
    include_ccd: bool = True,
) -> Float[np.ndarray, "12"]:
    """Evaluate Noll Zernike coefficients `z[0..11]` [waves] at focal-plane `(u, v)` [arcsec]."""
    z = np.zeros(12, dtype=np.float64)
    if include_optics:
        x = float(u_arcsec) / float(optics.field_radius_arcsec)
        y = float(v_arcsec) / float(optics.field_radius_arcsec)
        piston, tx, ty = optics.night_state
        z[4] += piston + tx * x + ty * y + optics.defocus_curv * (x * x + y * y)
        a5, a6 = optics.astig_const
        af, ar = optics.astig_field, optics.astig_rot
        z[5] += a5 + af * 2.0 * x * y + ar * (x * x - y * y)
        z[6] += a6 + af * (x * x - y * y) - ar * 2.0 * x * y
        z[7] += optics.coma_field * y
        z[8] += optics.coma_field * x
    if include_ccd and ccd_id is not None:
        dz = float(optics.ccd_defocus.get(ccd_id, 0.0)) + float(optics.ccd_height.get(ccd_id, 0.0))
        if ccd_id in optics.ccd_tilt:
            tu, tv = optics.ccd_tilt[ccd_id]
            uc, vc = optics.ccd_centers_arcsec.get(ccd_id, (0.0, 0.0))
            hu, hv = optics.ccd_half_size_arcsec
            dz += float(tu) * (float(u_arcsec) - float(uc)) / float(hu) + float(tv) * (
                float(v_arcsec) - float(vc)
            ) / float(hv)
        z[4] += dz
    return z


@dataclass(frozen=True)
class AtmosphereLayer:
    """Single frozen-flow turbulent layer scaled along the line of sight."""

    altitude_los_km: float
    cn2_eff_m13: float
    vx_west_mps: float
    vy_north_mps: float
    screen_size_m: float


def build_atmosphere_layers(
    atm: AtmosphereConfig,
    rng: np.random.Generator,
    *,
    site: SiteConfig = SiteConfig(),
    j_dome: float = 0.0,
) -> list[AtmosphereLayer]:
    """Construct line-of-sight atmospheric layers from site seeing and wind telemetry."""
    airmass = float(atm.airmass)
    free_j = np.asarray(atm.free_cn2_m13, dtype=np.float64)
    if np.isfinite(atm.mass_seeing_arcsec) and atm.mass_seeing_arcsec > 0.0:
        free_j = free_j * (cn2_from_seeing(atm.mass_seeing_arcsec) / float(free_j.sum()))
    if np.isfinite(atm.dimm_seeing_arcsec) and atm.dimm_seeing_arcsec > 0.0:
        j_dimm = cn2_from_seeing(atm.dimm_seeing_arcsec)
    else:
        j_dimm = float(free_j.sum()) + 2.41e-13

    j_ground = max(j_dimm - float(free_j.sum()), 0.1 * j_dimm) * float(atm.gl_scale)
    free_j = free_j * float(atm.atm_scale)
    j_ground = j_ground * float(atm.atm_scale)

    toward = np.radians(float(atm.wind_dir_deg) + 180.0)
    v_ground = float(atm.wind_speed_mps) * np.array(
        [np.sin(toward), np.cos(toward), 0.0], dtype=np.float64
    )

    raw_layers: list[tuple[float, float, float, float]] = []
    if atm.include_ground:
        vw, vn = project_enu_to_sky(v_ground, atm.alt_deg, atm.az_deg, lat_deg=site.lat_deg)
        for h_km, weight in zip(atm.ground_alt_km, atm.ground_weights):
            raw_layers.append((float(h_km), float(weight) * j_ground, vw, vn))

    if atm.include_free:
        for h_km, j_layer in zip(atm.free_alt_km, free_j):
            speed = float(bufton_wind(site.elevation_km + float(h_km)))
            direction = toward if h_km < 3.0 else np.radians(90.0 + float(rng.normal(0.0, 30.0)))
            v_vec = speed * np.array([np.sin(direction), np.cos(direction), 0.0], dtype=np.float64)
            vw, vn = project_enu_to_sky(v_vec, atm.alt_deg, atm.az_deg, lat_deg=site.lat_deg)
            raw_layers.append((float(h_km), float(j_layer), vw, vn))

    if atm.include_dome and j_dome > 0.0:
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        raw_layers.append(
            (0.0, float(j_dome), atm.dome_speed_mps * np.cos(angle), atm.dome_speed_mps * np.sin(angle))
        )

    layers: list[AtmosphereLayer] = []
    for h_km, j_val, vw, vn in raw_layers:
        fov_m = h_km * airmass * 1000.0 * np.radians(site.fov_deg)
        size_m = site.diam_m + fov_m + float(np.hypot(vw, vn)) * atm.exptime_s + 20.0
        size_m = float(min(float(atm.max_screen_size_m), 64.0 * np.ceil(size_m / 64.0)))
        layers.append(
            AtmosphereLayer(
                altitude_los_km=h_km * airmass,
                cn2_eff_m13=j_val * airmass,
                vx_west_mps=vw,
                vy_north_mps=vn,
                screen_size_m=size_m,
            )
        )
    return layers


@dataclass(frozen=True)
class PhysicalPsfConfig:
    """Configuration for a `PhysicalPsfField` (`psf_true`) exposure."""

    ra0_deg: float
    dec0_deg: float
    site: SiteConfig = field(default_factory=SiteConfig)
    atmosphere: AtmosphereConfig = field(default_factory=AtmosphereConfig)
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    j_dome: float = 0.0
    jitter: JitterKernel = field(default_factory=JitterKernel)
    chromatic: ChromaticConfig = field(default_factory=ChromaticConfig)
    exposure_ellipticity: tuple[float, float] = (0.0, 0.0)
    n_photons: int = 200_000
    stamp_size: int = 33
    seed: int = 0
    include_atmosphere: bool = True
    include_optics: bool = True
    include_ccd: bool = True
    include_chip_flatness: bool = True
    include_jitter: bool = True
    include_chromatic: bool = False
    include_dcr: bool = True
    include_diffusion: bool = True
    default_gi_color: float = 0.8


def _gaussian_from_cov(qxx: float, qyy: float, qxy: float) -> Any:
    """Build a GalSim 2D Gaussian with exact unweighted covariance ``[[qxx, qxy], [qxy, qyy]]``."""
    import galsim

    if qxy == 0.0 and qxx == qyy:
        return galsim.Gaussian(sigma=float(np.sqrt(qxx)))
    tr = qxx + qyy
    l00 = float(np.sqrt(max(qxx, 1e-12 * tr)))
    l10 = float(qxy) / l00
    l11 = float(np.sqrt(max(qyy - l10 * l10, 1e-12 * tr)))
    return galsim.Gaussian(sigma=1.0).transform(l00, 0.0, l10, l11)


class PhysicalPsfField:
    """Physical ground-based `psf_true` simulator conforming to `narcissus.contracts.PsfField`.

    Evaluates a unit-sum postage stamp at any `(ra, dec)` and optional source color `g - i`
    using GalSim atmospheric phase screens, Zernike optics, per-CCD height/tilt, anisotropic
    guiding jitter, chromatic DCR, and charge diffusion.
    """

    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def __init__(self, config: PhysicalPsfConfig) -> None:
        self.config = config
        self._layers = (
            build_atmosphere_layers(
                config.atmosphere,
                np.random.default_rng(config.seed),
                site=config.site,
                j_dome=config.j_dome,
            )
            if config.include_atmosphere
            else []
        )
        self._screens: list[Any] | None = None
        self._aper: Any | None = None
        self._optical_aper: Any | None = None
        self._r0_500: float | None = None
        self._kmax: float | None = None
        self._bandpass: Any | None = None
        self._dcr_op: Any | None = None
        self._second_kicks: dict[tuple[int, float, float], Any] = {}
        self._sk_ft_cache: dict[tuple[int, int, float, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def layers(self) -> list[AtmosphereLayer]:
        """Line-of-sight atmospheric layers built for this exposure."""
        return list(self._layers)

    @property
    def mean_wind_uv(self) -> Float[np.ndarray, "2"]:
        """Cn2-weighted mean wind unit vector `(w_u, w_v)` in sky-tangent `(west, north)` coords."""
        if not self._layers:
            return np.array([1.0, 0.0], dtype=np.float64)
        w = np.array([layer.cn2_eff_m13 for layer in self._layers], dtype=np.float64)
        vx = float(np.sum(w * np.array([layer.vx_west_mps for layer in self._layers])))
        vy = float(np.sum(w * np.array([layer.vy_north_mps for layer in self._layers])))
        norm = float(np.hypot(vx, vy))
        if norm == 0.0:
            return np.array([1.0, 0.0], dtype=np.float64)
        return np.array([vx / norm, vy / norm], dtype=np.float64)

    def _ensure_galsim_state(self, *, need_atmosphere: bool = True) -> None:
        import galsim

        cfg = self.config
        site = cfg.site
        atm = cfg.atmosphere

        if self._aper is None:
            self._aper = galsim.Aperture(
                diam=site.diam_m,
                obscuration=site.obscuration,
                nstruts=site.n_struts,
                strut_thick=site.strut_width_m / site.diam_m,
                lam=site.lam0_nm,
                oversampling=0.5,
                pad_factor=0.5,
            )
            self._optical_aper = galsim.Aperture(
                diam=site.diam_m,
                obscuration=site.obscuration,
                nstruts=site.n_struts,
                strut_thick=site.strut_width_m / site.diam_m,
                lam=site.lam0_nm,
                oversampling=1.0,
                pad_factor=1.0,
            )
            b0, b1 = site.band_nm
            self._bandpass = galsim.Bandpass(
                galsim.LookupTable([b0 - 1.0, b0, b1, b1 + 1.0], [0.0, 1.0, 1.0, 0.0], interpolant="linear"),
                "nm",
            )
            zdir = zenith_direction_sky(atm.alt_deg, atm.az_deg, lat_deg=site.lat_deg)
            self._dcr_op = _make_dcr_photon_op(
                zenith_deg=90.0 - atm.alt_deg,
                zdir=zdir,
                pressure_kpa=atm.pressure_kpa,
                temp_k=atm.temp_k,
                lam0_nm=site.lam0_nm,
                pixel_scale=site.pixel_scale_arcsec,
            )

        if not need_atmosphere or self._screens is not None:
            return
        if not self._layers:
            self._layers = build_atmosphere_layers(
                atm, np.random.default_rng(cfg.seed), site=site, j_dome=cfg.j_dome
            )
        j_total = sum(layer.cn2_eff_m13 for layer in self._layers)
        self._r0_500 = r0_from_cn2(j_total)
        r0_lam0 = self._r0_500 * (site.lam0_nm / 500.0) ** 1.2
        kcrit = atm.kcrit if atm.kcrit is not None else self._r0_500 / (5.0 * atm.screen_scale_m)
        self._kmax = kcrit / r0_lam0

        # GalSim draws a random seed when given 0, so the layers' seeds are at least 1.
        seeds = 1 + np.random.SeedSequence(cfg.seed).generate_state(len(self._layers)) % (2**31 - 1)
        self._screens = [
            galsim.AtmosphericScreen(
                screen_size=layer.screen_size_m,
                screen_scale=atm.screen_scale_m,
                altitude=layer.altitude_los_km,
                r0_500=r0_from_cn2(layer.cn2_eff_m13),
                L0=atm.outer_scale_m,
                vx=layer.vx_west_mps,
                vy=layer.vy_north_mps,
                rng=galsim.BaseDeviate(int(seed)),
            )
            for layer, seed in zip(self._layers, seeds)
        ]

    def _get_second_kick(self, lam_nm: float) -> Any:
        import galsim

        assert self._r0_500 is not None and self._kmax is not None
        site = self.config.site
        lam_bin = int(round(lam_nm / 5.0) * 5)
        key = (lam_bin, round(self._r0_500, 5), round(self._kmax, 5))
        if key not in self._second_kicks:
            r0 = self._r0_500 * (lam_bin / 500.0) ** 1.2
            self._second_kicks[key] = galsim.SecondKick(
                lam=float(lam_bin),
                r0=r0,
                diam=site.diam_m,
                obscuration=site.obscuration,
                kcrit=self._kmax * r0,
            )
        return self._second_kicks[key]

    def _get_sk_ft(self, lam_nm: float, pad_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cache 8-fold-symmetrised, pixel-deconvolved SecondKick Fourier transfer function."""
        import galsim

        assert self._r0_500 is not None and self._kmax is not None
        site = self.config.site
        lam_bin = int(round(lam_nm / 5.0) * 5)
        key = (lam_bin, int(pad_size), round(self._r0_500, 5), round(self._kmax, 5))
        if key not in self._sk_ft_cache:
            sk = self._get_second_kick(float(lam_bin))
            dx = float(site.pixel_scale_arcsec)
            im_sk = sk.drawImage(
                nx=int(pad_size),
                ny=int(pad_size),
                scale=dx,
                method="phot",
                n_photons=500_000,
                rng=galsim.BaseDeviate(99_991),
            ).array.astype(np.float64)
            # Enforce exact circular symmetry so the isotropic SecondKick adds zero M1/M2 noise.
            im_sk = 0.25 * (im_sk + im_sk[::-1, :] + im_sk[:, ::-1] + im_sk[::-1, ::-1])
            im_sk = 0.5 * (im_sk + im_sk.T)
            im_sk /= float(im_sk.sum())
            k1 = 2.0 * np.pi * np.fft.fftfreq(int(pad_size), d=dx)
            kx, ky = np.meshgrid(k1, k1, indexing="xy")
            pix_ft = np.sinc(kx * dx / (2.0 * np.pi)) * np.sinc(ky * dx / (2.0 * np.pi))
            sk_ft = np.fft.fft2(np.fft.ifftshift(im_sk)) / np.maximum(pix_ft, 0.2)
            self._sk_ft_cache[key] = (sk_ft, kx, ky)
        return self._sk_ft_cache[key]

    def eval_moments_low_variance(
        self,
        u_arcsec: float,
        v_arcsec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        color: float | Mapping[str, float] | None = None,
        include_atmosphere: bool | None = None,
        include_optics: bool | None = None,
        include_ccd: bool | None = None,
        include_chip_flatness: bool | None = None,
        include_jitter: bool | None = None,
        include_chromatic: bool | None = None,
        include_diffusion: bool | None = None,
        extra_shear: tuple[float, float] = (0.0, 0.0),
        extra_dilation: float = 1.0,
        seed_key: Any | None = None,
    ) -> Float[np.ndarray, "3"]:
        """Evaluate unweighted `[T, M1, M2]` using low-variance analytic SecondKick + Gaussian FFT.

        Shoots photons through the genuine GalSim `PhaseScreenList` + `OpticalScreen` without
        stochastic `SecondKick` or Gaussian jitter kicks, then convolves in Fourier space with the
        cached 8-fold-symmetrised `SecondKick` and exact continuous Gaussian FT for jitter,
        charge diffusion, and chip flatness. Cuts Monte Carlo noise ~13x and runtime ~6x while
        matching 2M-photon `eval_with_switches` to `< 3e-4` in ellipticity.
        """
        import galsim
        from scipy.ndimage import affine_transform

        cfg = self.config
        site = cfg.site
        inc_atm = cfg.include_atmosphere if include_atmosphere is None else bool(include_atmosphere)
        if not inc_atm:
            st = self.eval_with_switches(
                u_arcsec,
                v_arcsec,
                exp_id=exp_id,
                ccd_id=ccd_id,
                band=band,
                color=color,
                render_mode=RenderMode.CENTRED,
                include_atmosphere=False,
                include_optics=include_optics,
                include_ccd=include_ccd,
                include_chip_flatness=include_chip_flatness,
                include_jitter=include_jitter,
                include_chromatic=include_chromatic,
                include_diffusion=include_diffusion,
                include_dcr=False,
                extra_shear=extra_shear,
                extra_dilation=extra_dilation,
                method="auto",
                seed_key=seed_key,
            )
            return unweighted_moments(st.image, site.pixel_scale_arcsec)

        inc_opt = cfg.include_optics if include_optics is None else bool(include_optics)
        inc_ccd = cfg.include_ccd if include_ccd is None else bool(include_ccd)
        inc_flat = cfg.include_chip_flatness if include_chip_flatness is None else bool(include_chip_flatness)
        inc_jit = cfg.include_jitter if include_jitter is None else bool(include_jitter)
        inc_chrom = cfg.include_chromatic if include_chromatic is None else bool(include_chromatic)
        inc_diff = cfg.include_diffusion if include_diffusion is None else bool(include_diffusion)

        self._ensure_galsim_state(need_atmosphere=True)
        assert self._screens is not None and self._r0_500 is not None and self._kmax is not None

        if isinstance(color, Mapping):
            gi = float(next(iter(color.values()))) if color else cfg.default_gi_color
        elif color is not None:
            gi = float(color)
        else:
            gi = cfg.default_gi_color
        beta = float(sed_beta_from_gi(gi))

        zern = (
            noll_zernikes(
                u_arcsec,
                v_arcsec,
                optics=cfg.optics,
                ccd_id=ccd_id,
                include_optics=inc_opt,
                include_ccd=inc_ccd,
            )
            if (inc_opt or inc_ccd)
            else None
        )

        screens = list(self._screens)
        if zern is not None:
            screens.append(
                galsim.OpticalScreen(
                    diam=site.diam_m,
                    aberrations=zern.tolist(),
                    obscuration=site.obscuration,
                    lam_0=site.lam0_nm,
                )
            )
        psl = galsim.PhaseScreenList(screens)
        r0_lam0 = self._r0_500 * (site.lam0_nm / 500.0) ** 1.2

        margin = 9
        pad_size = int(cfg.stamp_size) + 2 * margin
        dx = float(site.pixel_scale_arcsec)
        # Evaluate the isotropic SecondKick at the band reference wavelength; chromatic size scaling
        # is applied explicitly via `chromatic_size_factor` when `include_chromatic=True`.
        sk_ft, kx, ky = self._get_sk_ft(float(site.lam0_nm), pad_size)

        psf_nosk = galsim.PhaseScreenPSF(
            psl,
            lam=site.lam0_nm,
            aper=self._aper,
            exptime=cfg.atmosphere.exptime_s,
            theta=(float(u_arcsec) * galsim.arcsec, float(v_arcsec) * galsim.arcsec),
            second_kick=galsim.DeltaFunction(),
            kcrit=self._kmax * r0_lam0,
        )
        key = (
            seed_key
            if seed_key is not None
            else (cfg.seed, int(exp_id), int(ccd_id), band, round(float(u_arcsec), 5), round(float(v_arcsec), 5))
        )
        pos_seed = zlib.crc32(repr(key).encode()) % (2**31 - 1) + 1
        im_n = psf_nosk.drawImage(
            nx=pad_size,
            ny=pad_size,
            scale=dx,
            method="phot",
            n_photons=cfg.n_photons,
            rng=galsim.BaseDeviate(pos_seed),
        ).array.astype(np.float64)

        sig2_iso = (
            (site.charge_diffusion_arcsec**2 if inc_diff else 0.0)
            + (0.5 * float(cfg.optics.ccd_extra_T.get(ccd_id, 0.0)) if inc_ccd else 0.0)
            + (0.5 * chip_flatness_delta_t(v_arcsec, optics=cfg.optics, ccd_id=ccd_id) if inc_flat else 0.0)
        )
        qxx = sig2_iso + (cfg.jitter.qxx if inc_jit else 0.0)
        qyy = sig2_iso + (cfg.jitter.qyy if inc_jit else 0.0)
        qxy = cfg.jitter.qxy if inc_jit else 0.0
        g_ft = (
            np.exp(-0.5 * (qxx * kx * kx + 2.0 * qxy * kx * ky + qyy * ky * ky))
            if (qxx + qyy) > 0.0
            else 1.0
        )
        im_pad = np.fft.ifft2(np.fft.fft2(im_n) * sk_ft * g_ft).real

        # Compose any affine shear/dilation (sub-unity seeing, chromaticity, fresh spatial, exposure ellipticity).
        dil = float(extra_dilation)
        if inc_chrom:
            r_chrom = float(
                chromatic_size_factor(
                    gi,
                    u_arcsec,
                    v_arcsec,
                    config=cfg.chromatic,
                    site=site,
                    field_radius_arcsec=cfg.optics.field_radius_arcsec,
                )
            )
            dil *= float(np.sqrt(max(r_chrom, 0.25)))
        g1 = float(extra_shear[0]) + float(cfg.exposure_ellipticity[0])
        g2 = float(extra_shear[1]) + float(cfg.exposure_ellipticity[1])
        if inc_opt and cfg.optics.astig_mult_shear != 0.0 and zern is not None:
            g1 += float(cfg.optics.astig_mult_shear) * float(zern[6])
            g2 += float(cfg.optics.astig_mult_shear) * float(zern[5])

        if abs(dil - 1.0) > 1e-12 or abs(g1) > 1e-12 or abs(g2) > 1e-12:
            denom = dil * float(np.sqrt(max(1.0 - g1 * g1 - g2 * g2, 1e-6)))
            # Axis 0 is y, axis 1 is x: A^{-1}_{(y, x)} maps output (y, x) to input (y, x).
            mat_inv = np.array([[1.0 + g1, -g2], [-g2, 1.0 - g1]], dtype=np.float64) / denom
            center = 0.5 * (pad_size - 1) * np.ones(2, dtype=np.float64)
            offset = center - mat_inv @ center
            im_pad = affine_transform(im_pad, mat_inv, offset=offset, order=3, mode="constant", cval=0.0)

        im_c = np.maximum(im_pad[margin : pad_size - margin, margin : pad_size - margin], 0.0)
        tot = float(im_c.sum())
        if tot > 0.0:
            im_c /= tot
        return unweighted_moments(im_c, dx)

    def _gnomonic_uv_arcsec(self, ra_deg: float, dec_deg: float) -> tuple[float, float]:
        ra, dec = np.radians(ra_deg), np.radians(dec_deg)
        ra0, dec0 = np.radians(self.config.ra0_deg), np.radians(self.config.dec0_deg)
        cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
        u_west = -np.degrees(np.cos(dec) * np.sin(ra - ra0) / cos_c) * 3600.0
        v_north = (
            np.degrees((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c)
            * 3600.0
        )
        return float(u_west), float(v_north)

    def eval_with_switches(
        self,
        u_arcsec: float,
        v_arcsec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.CENTRED,
        include_atmosphere: bool | None = None,
        include_optics: bool | None = None,
        include_ccd: bool | None = None,
        include_chip_flatness: bool | None = None,
        include_jitter: bool | None = None,
        include_chromatic: bool | None = None,
        include_diffusion: bool | None = None,
        include_dcr: bool | None = None,
        extra_shear: tuple[float, float] = (0.0, 0.0),
        extra_dilation: float = 1.0,
        method: str = "phot",
        seed_key: Any | None = None,
    ) -> PsfStamp:
        """Draw a unit-sum stamp at focal-plane `(u_arcsec, v_arcsec)` with per-component switches."""
        import galsim

        cfg = self.config
        site = cfg.site
        inc_atm = cfg.include_atmosphere if include_atmosphere is None else bool(include_atmosphere)
        inc_opt = cfg.include_optics if include_optics is None else bool(include_optics)
        inc_ccd = cfg.include_ccd if include_ccd is None else bool(include_ccd)
        inc_flat = (
            cfg.include_chip_flatness if include_chip_flatness is None else bool(include_chip_flatness)
        )
        inc_jit = cfg.include_jitter if include_jitter is None else bool(include_jitter)
        inc_chrom = cfg.include_chromatic if include_chromatic is None else bool(include_chromatic)
        inc_diff = cfg.include_diffusion if include_diffusion is None else bool(include_diffusion)
        inc_dcr = cfg.include_dcr if include_dcr is None else bool(include_dcr)

        self._ensure_galsim_state(need_atmosphere=inc_atm)

        if isinstance(color, Mapping):
            gi = float(next(iter(color.values()))) if color else cfg.default_gi_color
        elif color is not None:
            gi = float(color)
        else:
            gi = cfg.default_gi_color
        beta = float(sed_beta_from_gi(gi))

        zern = (
            noll_zernikes(
                u_arcsec,
                v_arcsec,
                optics=cfg.optics,
                ccd_id=ccd_id,
                include_optics=inc_opt,
                include_ccd=inc_ccd,
            )
            if (inc_opt or inc_ccd)
            else None
        )

        if inc_atm:
            assert self._screens is not None and self._r0_500 is not None and self._kmax is not None
            screens = list(self._screens)
            if zern is not None:
                screens.append(
                    galsim.OpticalScreen(
                        diam=site.diam_m,
                        aberrations=zern.tolist(),
                        obscuration=site.obscuration,
                        lam_0=site.lam0_nm,
                    )
                )
            psl = galsim.PhaseScreenList(screens)
            lam = powerlaw_lam_eff(beta, band_nm=site.band_nm, lam0_nm=site.lam0_nm)
            sk = self._get_second_kick(lam)
            r0_lam0 = self._r0_500 * (site.lam0_nm / 500.0) ** 1.2
            psf: Any = galsim.PhaseScreenPSF(
                psl,
                lam=site.lam0_nm,
                aper=self._aper,
                exptime=cfg.atmosphere.exptime_s,
                theta=(float(u_arcsec) * galsim.arcsec, float(v_arcsec) * galsim.arcsec),
                second_kick=sk,
                kcrit=self._kmax * r0_lam0,
            )
        else:
            psf = galsim.OpticalPSF(
                lam=site.lam0_nm,
                diam=site.diam_m,
                aper=self._optical_aper,
                aberrations=None if zern is None else zern.tolist(),
            )

        sig2_iso = (
            (site.charge_diffusion_arcsec**2 if inc_diff else 0.0)
            + (0.5 * float(cfg.optics.ccd_extra_T.get(ccd_id, 0.0)) if inc_ccd else 0.0)
            + (0.5 * chip_flatness_delta_t(v_arcsec, optics=cfg.optics, ccd_id=ccd_id) if inc_flat else 0.0)
        )
        qxx = sig2_iso + (cfg.jitter.qxx if inc_jit else 0.0)
        qyy = sig2_iso + (cfg.jitter.qyy if inc_jit else 0.0)
        qxy = cfg.jitter.qxy if inc_jit else 0.0
        obj = galsim.Convolve(psf, _gaussian_from_cov(qxx, qyy, qxy)) if (qxx + qyy) > 0.0 else psf
        if inc_opt and cfg.optics.astig_mult_shear != 0.0 and zern is not None:
            g1_m = float(cfg.optics.astig_mult_shear) * float(zern[6])
            g2_m = float(cfg.optics.astig_mult_shear) * float(zern[5])
            obj = obj.shear(g1=g1_m, g2=g2_m)
        if inc_chrom:
            r_chrom = float(
                chromatic_size_factor(
                    gi,
                    u_arcsec,
                    v_arcsec,
                    config=cfg.chromatic,
                    site=site,
                    field_radius_arcsec=cfg.optics.field_radius_arcsec,
                )
            )
            obj = obj.dilate(float(np.sqrt(max(r_chrom, 0.25))))
        if extra_dilation != 1.0:
            obj = obj.dilate(float(extra_dilation))
        if extra_shear != (0.0, 0.0):
            obj = obj.shear(g1=float(extra_shear[0]), g2=float(extra_shear[1]))
        if cfg.exposure_ellipticity != (0.0, 0.0):
            obj = obj.shear(g1=cfg.exposure_ellipticity[0], g2=cfg.exposure_ellipticity[1])

        ops: list[Any] = []
        if inc_dcr and method == "phot":
            b0, b1 = site.band_nm
            wave = np.linspace(b0 - 1.0, b1 + 1.0, 200)
            sed = galsim.SED(
                galsim.LookupTable(wave, (wave / site.lam0_nm) ** beta), "nm", "flambda"
            )
            ops = [galsim.WavelengthSampler(sed, self._bandpass), self._dcr_op]

        key = (
            seed_key
            if seed_key is not None
            else (cfg.seed, int(exp_id), int(ccd_id), band, round(float(u_arcsec), 5), round(float(v_arcsec), 5))
        )
        pos_seed = zlib.crc32(repr(key).encode()) % (2**31 - 1) + 1
        rng = galsim.BaseDeviate(pos_seed)
        offset = (0.0, 0.0)
        if render_mode is RenderMode.POSITION:
            ud = galsim.UniformDeviate(rng)
            offset = (float(ud() - 0.5), float(ud() - 0.5))

        if method == "phot":
            im = obj.drawImage(
                nx=cfg.stamp_size,
                ny=cfg.stamp_size,
                scale=site.pixel_scale_arcsec,
                method="phot",
                n_photons=cfg.n_photons,
                rng=rng,
                offset=offset,
                photon_ops=ops,
            )
        else:
            im = obj.drawImage(
                nx=cfg.stamp_size,
                ny=cfg.stamp_size,
                scale=site.pixel_scale_arcsec,
                method=method,
                offset=offset,
            )
        arr = np.asarray(im.array, dtype=np.float64)
        total = float(arr.sum())
        if total > 0.0:
            arr = arr / total
        return PsfStamp(
            image=arr,
            pixel_scale=site.pixel_scale_arcsec,
            includes_pixel=True,
            stamp_origin=StampOrigin.TRUE_CENTER,
            interpolant=self.interpolant,
            offset=offset,
        )

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        """Draw a unit-sum physical PSF stamp at `(ra, dec)` with optional source color."""
        del sed_id, flux
        u_arcsec, v_arcsec = self._gnomonic_uv_arcsec(float(ra), float(dec))
        key = (self.config.seed, int(exp_id), int(ccd_id), band, round(float(ra), 7), round(float(dec), 7))
        return self.eval_with_switches(
            u_arcsec,
            v_arcsec,
            exp_id=exp_id,
            ccd_id=ccd_id,
            band=band,
            color=color,
            render_mode=render_mode,
            seed_key=key,
        )


def _make_dcr_photon_op(
    *,
    zenith_deg: float,
    zdir: tuple[float, float],
    pressure_kpa: float,
    temp_k: float,
    lam0_nm: float,
    pixel_scale: float,
) -> Any:
    """Create a GalSim `PhotonOp` shifting each photon toward zenith by `R(lambda) - R(lam0)`."""
    import galsim

    class _DcrPhotonOp(galsim.PhotonOp):
        def __init__(self) -> None:
            self.z = zenith_deg * galsim.degrees
            self.zdir = zdir
            self.p = pressure_kpa
            self.t = temp_k
            self.r0 = galsim.dcr.get_refraction(
                lam0_nm, self.z, pressure=self.p, temperature=self.t, H2O_pressure=0.1
            )

        def applyTo(self, photon_array: Any, local_wcs: Any = None, rng: Any = None) -> None:
            del local_wcs, rng
            ref = (
                galsim.dcr.get_refraction(
                    photon_array.wavelength,
                    self.z,
                    pressure=self.p,
                    temperature=self.t,
                    H2O_pressure=0.1,
                )
                - self.r0
            )
            shift_px = np.degrees(ref) * 3600.0 / pixel_scale
            photon_array.x += shift_px * self.zdir[0]
            photon_array.y += shift_px * self.zdir[1]

    return _DcrPhotonOp()


class GriddedPsfField:
    """Pixel-frame `PsfField` backed by pre-rendered unit-sum stamp grids on each `(exp_id, ccd_id)`.

    ``grids[(exp_id, ccd_id)]`` has shape ``(ny_grid, nx_grid, stamp, stamp)`` over regular 1-based
    pixel nodes spanning ``[1, ccd_nx] × [1, ccd_ny]``. :meth:`eval_at_pixels` interpolates
    bilinearly between grid nodes and renormalises each stamp to unit sum, so :func:`images.inject`
    streams a physical PSF at PSFEx speed without re-shooting photons per object.
    """

    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def __init__(
        self,
        grids: Mapping[tuple[int, int], np.ndarray],
        *,
        ccd_nx: int = 2048,
        ccd_ny: int = 4612,
        pixel_scale: float = 0.1857,
        interpolant: str = "lanczos15",
    ) -> None:
        self.grids = {(int(e), int(c)): np.asarray(g, dtype=np.float64) for (e, c), g in grids.items()}
        self.ccd_nx = int(ccd_nx)
        self.ccd_ny = int(ccd_ny)
        self.pixel_scale = float(pixel_scale)
        self.interpolant = str(interpolant)

    def eval_at_pixels(
        self,
        x_1based: np.ndarray,
        y_1based: np.ndarray,
        *,
        exp_id: int,
        ccd_id: int,
    ) -> np.ndarray:
        """Return `(N, stamp, stamp)` unit-sum pixel-frame PSF stamps at 1-based pixel coordinates."""
        g = self.grids[(int(exp_id), int(ccd_id))]
        ny_g, nx_g, _, _ = g.shape
        x = np.asarray(x_1based, dtype=np.float64)
        y = np.asarray(y_1based, dtype=np.float64)
        gx = np.clip((x - 1.0) / max(self.ccd_nx - 1, 1) * (nx_g - 1), 0.0, nx_g - 1.0)
        gy = np.clip((y - 1.0) / max(self.ccd_ny - 1, 1) * (ny_g - 1), 0.0, ny_g - 1.0)
        ix0 = np.floor(gx).astype(np.int64)
        iy0 = np.floor(gy).astype(np.int64)
        ix1 = np.minimum(ix0 + 1, nx_g - 1)
        iy1 = np.minimum(iy0 + 1, ny_g - 1)
        fx = (gx - ix0)[:, None, None]
        fy = (gy - iy0)[:, None, None]
        out = (
            (1.0 - fy) * (1.0 - fx) * g[iy0, ix0]
            + (1.0 - fy) * fx * g[iy0, ix1]
            + fy * (1.0 - fx) * g[iy1, ix0]
            + fy * fx * g[iy1, ix1]
        )
        sums = out.sum(axis=(1, 2), keepdims=True)
        return out / np.where(sums > 0.0, sums, 1.0)

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        """Return the CCD-centre stamp when called without pixel coordinates."""
        del ra, dec, band, sed_id, flux, color, render_mode
        st = self.eval_at_pixels(
            np.array([0.5 * (self.ccd_nx + 1.0)]),
            np.array([0.5 * (self.ccd_ny + 1.0)]),
            exp_id=exp_id,
            ccd_id=ccd_id,
        )[0]
        return PsfStamp(
            image=st,
            pixel_scale=self.pixel_scale,
            includes_pixel=True,
            stamp_origin=StampOrigin.TRUE_CENTER,
            interpolant=self.interpolant,
        )


def render_physical_psf_grid(
    psf_field: PhysicalPsfField,
    ccd_headers: Mapping[int, Any],
    *,
    exp_id: int,
    band: str = "cfis_megacam_r",
    nx_grid: int = 5,
    ny_grid: int = 9,
    ccd_nx: int = 2048,
    ccd_ny: int = 4612,
    color: float | None = None,
) -> dict[int, np.ndarray]:
    """Pre-render a `PhysicalPsfField` onto `(ny_grid, nx_grid, stamp, stamp)` pixel-frame grids.

    Each sky-frame stamp from `psf_field.eval` (drawn on `(+west, +north)` axes) is flipped to
    GalSim's `(+east, +north)` tangent plane and mapped into the CCD's pixel frame via its local
    WCS (`lw.toImage`), so :class:`GriddedPsfField` preserves exact sky-frame orientation across
    rotated or flipped CCDs.
    """
    import galsim

    s = int(psf_field.config.stamp_size)
    scale = float(psf_field.config.site.pixel_scale_arcsec)
    xg = np.linspace(1.0, float(ccd_nx), int(nx_grid))
    yg = np.linspace(1.0, float(ccd_ny), int(ny_grid))
    interp = galsim.Lanczos(15)
    out: dict[int, np.ndarray] = {}
    for ccd_id, hdr in ccd_headers.items():
        gs_wcs = galsim.AstropyWCS(header=hdr)
        grid = np.empty((int(ny_grid), int(nx_grid), s, s), dtype=np.float32)
        for iy, y1 in enumerate(yg):
            for ix, x1 in enumerate(xg):
                pos = galsim.PositionD(float(x1), float(y1))
                sky = gs_wcs.toWorld(pos)
                st = psf_field.eval(
                    sky.ra / galsim.degrees,
                    sky.dec / galsim.degrees,
                    exp_id=int(exp_id),
                    ccd_id=int(ccd_id),
                    band=band,
                    color=color,
                    render_mode=RenderMode.CENTRED,
                )
                # PhysicalPsfField draws (+west, +north); flip x to GalSim's (+east, +north) before toImage.
                arr_en = np.ascontiguousarray(st.image[:, ::-1], dtype=np.float64)
                sky_obj = galsim.InterpolatedImage(
                    galsim.Image(arr_en, scale=scale),
                    normalization="flux",
                    x_interpolant=interp,
                )
                pix_obj = gs_wcs.local(pos).toImage(sky_obj)
                pix_im = pix_obj.drawImage(nx=s, ny=s, scale=1.0, method="no_pixel").array
                tot = float(pix_im.sum())
                grid[iy, ix] = (pix_im / tot if tot > 0.0 else pix_im).astype(np.float32)
        out[int(ccd_id)] = grid
    return out


def unweighted_moments(
    image: Float[ArrayLike, "ny nx"],
    pixel_scale: float,
) -> Float[np.ndarray, "3"]:
    """Unweighted second moments ``[T, M1, M2]`` [arcsec^2] of a 2D PSF postage stamp.

    Uses ``T = Qxx + Qyy``, ``M1 = (Qxx - Qyy) / 2``, and ``M2 = Qxy``. Because unweighted
    moments are linear in the second-moment covariance matrix ``Q``, they add identically under
    convolution, while ``(M1 / T, M2 / T) = ((Qxx - Qyy) / (2 T), Qxy / T)`` equals
    ``g / (1 + |g|^2)``, matching reduced shear ``g`` (not distortion ``2g``) to relative
    ``O(|g|^2)``.
    """
    arr = np.asarray(image, dtype=np.float64)
    ny, nx = arr.shape
    s = float(pixel_scale)
    y_grid, x_grid = np.mgrid[:ny, :nx]
    x = (x_grid - 0.5 * (nx - 1)) * s
    y = (y_grid - 0.5 * (ny - 1)) * s
    w = arr / float(arr.sum())
    dx = x - float(np.sum(w * x))
    dy = y - float(np.sum(w * y))
    qxx = float(np.sum(w * dx * dx))
    qyy = float(np.sum(w * dy * dy))
    qxy = float(np.sum(w * dx * dy))
    return np.array([qxx + qyy, 0.5 * (qxx - qyy), qxy], dtype=np.float64)


def megacam_layout(
    nx_ccd: int = 9,
    ny_ccd: int = 4,
    *,
    ccd_shape_px: tuple[int, int] = (2048, 4612),
    pixel_scale_arcsec: float = 0.187,
    gap_arcsec: tuple[float, float] = (13.0, 80.0),
) -> tuple[Any, dict[int, tuple[float, float]]]:
    """Build a MegaCam-like rectangular `FocalPlaneLayout` and `{ccd_id: (u_c, v_c)}` [arcsec]."""
    from .focal_plane import FocalPlaneLayout

    nx_px, ny_px = int(ccd_shape_px[0]), int(ccd_shape_px[1])
    w_arcmin = nx_px * float(pixel_scale_arcsec) / 60.0
    h_arcmin = ny_px * float(pixel_scale_arcsec) / 60.0
    step_u = w_arcmin + float(gap_arcsec[0]) / 60.0
    step_v = h_arcmin + float(gap_arcsec[1]) / 60.0
    scale_1k = 1000.0 * float(pixel_scale_arcsec) / 60.0

    n_ccd = int(nx_ccd) * int(ny_ccd)
    coef = np.zeros((n_ccd, 2, 3), dtype=np.float64)
    for iy in range(int(ny_ccd)):
        for ix in range(int(nx_ccd)):
            cid = iy * int(nx_ccd) + ix
            u0 = (ix - 0.5 * (nx_ccd - 1)) * step_u - 0.5 * w_arcmin
            v0 = (iy - 0.5 * (ny_ccd - 1)) * step_v - 0.5 * h_arcmin
            coef[cid, 0] = [u0, scale_1k, 0.0]
            coef[cid, 1] = [v0, 0.0, scale_1k]

    layout = FocalPlaneLayout(coef=coef, ccd_shape_px=(nx_px, ny_px))
    centers = layout.ccd_centers_arcmin
    centers_arcsec = {
        c: (float(centers[c, 0] * 60.0), float(centers[c, 1] * 60.0)) for c in range(n_ccd)
    }
    return layout, centers_arcsec


def draw_psf_latents(
    key: PRNGKeyArray,
    n_exp: int,
    n_stars: int,
    *,
    n_ccd: int = 0,
    n_fresh_modes: int = 48,
) -> dict[str, np.ndarray]:
    """Draw explicit unit-normal and uniform latents for all physical PSF components.

    Draws unit-normal arrays for ``jitter``, ``noise``, ``fresh_spatial``, and (when
    ``n_ccd > 0``) ``ccd`` pathologies and temporal ``drift``; draws uniform ``[0, 1)``
    arrays for ``binary`` companions and ``flatness`` chip phases. Also draws positive
    integer seeds in ``atmosphere_seeds`` for GalSim's external ``AtmosphericScreen`` RNG
    (outside the differentiable path).
    """
    import jax

    k_jit, k_noise, k_ccd, k_atm, k_bin, k_fresh, k_flat, k_drift = jax.random.split(key, 8)
    out: dict[str, np.ndarray] = {
        "jitter": np.asarray(jax.random.normal(k_jit, (int(n_exp), 2)), dtype=np.float64),
        "noise": np.asarray(jax.random.normal(k_noise, (int(n_stars), 3)), dtype=np.float64),
        "binary": np.asarray(jax.random.uniform(k_bin, (int(n_stars), 4)), dtype=np.float64),
        "fresh_spatial": np.asarray(
            jax.random.normal(k_fresh, (int(n_exp), 3, int(n_fresh_modes))), dtype=np.float64
        ),
        "atmosphere_seeds": np.asarray(
            jax.random.randint(k_atm, (int(n_exp),), 1, 2**31 - 1, dtype=jax.numpy.int32),
            dtype=np.int64,
        ),
    }
    if n_ccd > 0:
        out["ccd"] = np.asarray(jax.random.normal(k_ccd, (int(n_ccd), 3)), dtype=np.float64)
        out["flatness"] = np.asarray(jax.random.uniform(k_flat, (int(n_ccd),)), dtype=np.float64)
        out["drift"] = np.asarray(
            jax.random.normal(k_drift, (int(n_exp), 3, 3 + 3 * int(n_ccd))), dtype=np.float64
        )
    return out


def _poly2d_basis(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """2D monomial Vandermonde matrix up to total degree `degree`."""
    cols = []
    for d in range(int(degree) + 1):
        for i in range(d + 1):
            cols.append((x ** (d - i)) * (y**i))
    return np.column_stack(cols)


def _eval_optical_moments_per_ccd(
    field: PhysicalPsfField,
    ccd: np.ndarray,
    u_am: np.ndarray,
    v_am: np.ndarray,
    *,
    exp_id: int,
    band: str,
    include_optics: bool,
    include_ccd: bool,
    include_chip_flatness: bool = False,
    include_jitter: bool = False,
    include_diffusion: bool = False,
    grid_n: int = 5,
) -> np.ndarray:
    """Evaluate deterministic `OpticalPSF` unweighted moments `[T, M1, M2]` per CCD.

    Uses a Chebyshev `(grid_n, grid_n)` grid per CCD and degree-`(grid_n - 1)` 2D polynomial
    interpolation whenever a CCD has more than `grid_n**2` stars (exact to `< 1e-5` on smooth
    Zernike fields), falling back to direct per-star evaluation on small star counts.
    """
    n_stars = len(ccd)
    out = np.zeros((n_stars, 3), dtype=np.float64)
    dx = float(field.config.site.pixel_scale_arcsec)
    if n_stars == 0:
        return out

    def _eval_one(u_as: float, v_as: float, cid: int) -> np.ndarray:
        st = field.eval_with_switches(
            u_as,
            v_as,
            exp_id=exp_id,
            ccd_id=cid,
            band=band,
            include_atmosphere=False,
            include_optics=include_optics,
            include_ccd=include_ccd,
            include_chip_flatness=include_chip_flatness,
            include_jitter=include_jitter,
            include_chromatic=False,
            include_diffusion=include_diffusion,
            include_dcr=False,
            method="auto",
        )
        return unweighted_moments(st.image, dx)

    gn = int(grid_n)
    use_grid = gn >= 4 and not include_chip_flatness
    if use_grid:
        # Chebyshev nodes on [-1, 1] minimize Runge interpolation error on chip boundaries.
        k = np.arange(gn, dtype=np.float64)
        nodes_1d = -np.cos(np.pi * k / (gn - 1))
        gu_g, gv_g = np.meshgrid(nodes_1d, nodes_1d, indexing="xy")
        gu, gv = gu_g.ravel(), gv_g.ravel()
        a_grid = _poly2d_basis(gu, gv, gn - 1)

    for cid in np.unique(ccd):
        cid_int = int(cid)
        idx = np.flatnonzero(ccd == cid_int)
        if not use_grid or idx.size <= gn * gn:
            for i in idx:
                out[i] = _eval_one(float(u_am[i] * 60.0), float(v_am[i] * 60.0), cid_int)
            continue
        u_as = u_am[idx] * 60.0
        v_as = v_am[idx] * 60.0
        u0, u1 = float(u_as.min()), float(u_as.max())
        v0, v1 = float(v_as.min()), float(v_as.max())
        u_mid = 0.5 * (u0 + u1)
        v_mid = 0.5 * (v0 + v1)
        u_half = max(0.5 * (u1 - u0), 1.0)
        v_half = max(0.5 * (v1 - v0), 1.0)
        vals = np.array(
            [_eval_one(u_mid + float(x) * u_half, v_mid + float(y) * v_half, cid_int) for x, y in zip(gu, gv)],
            dtype=np.float64,
        )
        coef, _, _, _ = np.linalg.lstsq(a_grid, vals, rcond=None)
        a_pts = _poly2d_basis((u_as - u_mid) / u_half, (v_as - v_mid) / v_half, gn - 1)
        out[idx] = a_pts @ coef
    return out


def simulate_star_moments(
    exp_idx: Int[ArrayLike, "n"],
    ccd: Int[ArrayLike, "n"],
    u_arcmin: Float[ArrayLike, "n"],
    v_arcmin: Float[ArrayLike, "n"],
    snr: Float[ArrayLike, "n"],
    *,
    optics: OpticsConfig,
    atmosphere: AtmosphereConfig | Sequence[AtmosphereConfig],
    latents: Mapping[str, ArrayLike],
    site: SiteConfig = SiteConfig(),
    j_dome: float | Sequence[float] = 0.0,
    jitter_sigma_aniso_arcsec: float = DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    jitter_sigma_iso_arcsec: float = DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    noise_scale: float = 1.0,
    n_photons: int = 100_000,
    stamp_size: int = 37,
    include_atmosphere: bool = True,
    include_optics: bool = True,
    include_ccd: bool = True,
    include_chip_flatness: bool = True,
    include_drift: bool = False,
    include_fresh_spatial: bool = False,
    include_jitter: bool = True,
    include_chromatic: bool = False,
    include_diffusion: bool = True,
    include_dcr: bool = False,
    include_binaries: bool = False,
    include_brighter_fatter: bool = False,
    drift_config: DriftConfig | None = None,
    exposure_times_s: Float[ArrayLike, "n_exp"] | None = None,
    fresh_spatial_config: FreshSpatialConfig | None = None,
    chromatic_config: ChromaticConfig | None = None,
    gi_color: Float[ArrayLike, "n"] | None = None,
    contamination_config: StarContaminationConfig | None = None,
    ra0_deg: float = 150.0,
    dec0_deg: float = 30.0,
    band: str = "cfis_megacam_r",
    ccd_centers_arcmin: Float[ArrayLike, "n_ccd 2"] | None = None,
    fine_cell: Int[ArrayLike, "n"] | None = None,
    star_ids: Int[ArrayLike, "n"] | None = None,
    low_variance_sk: bool = True,
    optics_grid_n: int = 5,
    _cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate true per-component, total, and noisy measured PSF moments across exposures.

    All exposures share one baseline focal-plane `optics` state (smooth field Zernikes plus
    optional per-CCD height offset, tilt, defocus, extra size, and chip non-flatness along
    the 4612-pixel axis) with optional two-timescale temporal instrument-state drift across
    exposures (`include_drift`), per-exposure frozen-flow von Kármán atmospheric screens,
    optional seeing-independent fresh per-exposure variation (`include_fresh_spatial`),
    anisotropic Gaussian jitter, empirical chromatic size scaling (`include_chromatic`), and
    detector charge diffusion. Observed star moments (`measured`) add S/N-scaled measurement
    noise plus optional unresolved Gaia binaries (`include_binaries`) and brighter-fatter
    broadening (`include_brighter_fatter`).

    Moments are unweighted second moments ``[T, M1, M2]`` [arcsec^2] with ``M1 = (Qxx - Qyy)/2``
    and ``M2 = Qxy``, which add linearly under convolution. Not differentiable: wraps GalSim.
    """
    from dataclasses import replace

    exp = np.asarray(exp_idx, dtype=np.int64)
    cc = np.asarray(ccd, dtype=np.int64)
    u_am = np.asarray(u_arcmin, dtype=np.float64)
    v_am = np.asarray(v_arcmin, dtype=np.float64)
    snr_arr = np.asarray(snr, dtype=np.float64)
    n_stars = int(exp.shape[0])
    n_exp = int(exp.max()) + 1 if n_stars > 0 else 0
    n_ccd = int(cc.max()) + 1 if n_stars > 0 else 0
    sids = np.arange(n_stars, dtype=np.int64) if star_ids is None else np.asarray(star_ids, dtype=np.int64)
    cache = _cache if _cache is not None else {}

    z_jit = np.asarray(latents["jitter"], dtype=np.float64)
    z_noise = np.asarray(latents["noise"], dtype=np.float64)
    atm_seeds = np.asarray(latents["atmosphere_seeds"], dtype=np.int64)
    times_s = (
        np.arange(n_exp, dtype=np.float64) * 240.0
        if exposure_times_s is None
        else np.asarray(exposure_times_s, dtype=np.float64)
    )
    gi_arr = (
        np.full(n_stars, 0.8, dtype=np.float64)
        if gi_color is None
        else np.asarray(gi_color, dtype=np.float64)
    )

    atm_list = (
        [atmosphere] * n_exp
        if isinstance(atmosphere, AtmosphereConfig)
        else list(atmosphere)
    )
    dome_list = (
        [float(j_dome)] * n_exp
        if isinstance(j_dome, (int, float, np.floating))
        else [float(v) for v in j_dome]
    )

    jitter_kernels = [
        jitter_from_latents(
            z_jit[e],
            sigma_aniso_arcsec=jitter_sigma_aniso_arcsec,
            sigma_iso_arcsec=jitter_sigma_iso_arcsec,
        )
        if include_jitter
        else JitterKernel()
        for e in range(n_exp)
    ]

    # Per-exposure drifting optics states (fixed to the camera, correlated in time).
    d_cfg = DriftConfig() if drift_config is None else drift_config
    optics_per_exp: list[OpticsConfig] = [optics] * n_exp
    drift_traj: np.ndarray | None = None
    if include_drift and n_exp > 0:
        z_dr = np.asarray(latents["drift"], dtype=np.float64)
        drift_traj = instrument_drift_from_latents(z_dr, times_s, config=d_cfg)
        optics_per_exp = []
        p0, tx0, ty0 = optics.night_state
        sp, stx, sty = d_cfg.sigma_night_state_waves
        has_tilt_drift = (
            d_cfg.sigma_ccd_tilt_waves > 0.0 and drift_traj.shape[1] >= 3 + 3 * n_ccd
        )
        for e in range(n_exp):
            ns_e = (
                p0 + sp * float(drift_traj[e, 0]),
                tx0 + stx * float(drift_traj[e, 1]),
                ty0 + sty * float(drift_traj[e, 2]),
            )
            ccd_def_e = dict(optics.ccd_defocus)
            ccd_tilt_e = dict(optics.ccd_tilt)
            for c in range(min(n_ccd, drift_traj.shape[1] - 3)):
                ccd_def_e[c] = float(ccd_def_e.get(c, 0.0)) + float(
                    d_cfg.sigma_ccd_defocus_waves * drift_traj[e, 3 + c]
                )
                if has_tilt_drift:
                    tu0, tv0 = ccd_tilt_e.get(c, (0.0, 0.0))
                    ccd_tilt_e[c] = (
                        float(tu0) + float(d_cfg.sigma_ccd_tilt_waves * drift_traj[e, 3 + n_ccd + 2 * c]),
                        float(tv0) + float(d_cfg.sigma_ccd_tilt_waves * drift_traj[e, 3 + n_ccd + 2 * c + 1]),
                    )
            optics_per_exp.append(replace(optics, night_state=ns_e, ccd_defocus=ccd_def_e, ccd_tilt=ccd_tilt_e))

    # Optional seeing-independent fresh per-exposure spatial field [dT/T, dg1, dg2].
    fs_cfg = FreshSpatialConfig() if fresh_spatial_config is None else fresh_spatial_config
    fresh_et = (
        fresh_spatial_from_latents(latents["fresh_spatial"], u_am, v_am, exp, config=fs_cfg)
        if (include_fresh_spatial and n_stars > 0)
        else np.zeros((n_stars, 3), dtype=np.float64)
    )
    chrom_cfg = ChromaticConfig() if chromatic_config is None else chromatic_config

    optics_mom = np.zeros((n_stars, 3), dtype=np.float64)
    ccd_mom = np.zeros((n_stars, 3), dtype=np.float64)
    flat_mom = np.zeros((n_stars, 3), dtype=np.float64)
    drift_mom = np.zeros((n_stars, 3), dtype=np.float64)
    atm_mom = np.zeros((n_stars, 3), dtype=np.float64)
    fresh_mom = np.zeros((n_stars, 3), dtype=np.float64)
    jit_mom = np.zeros((n_stars, 3), dtype=np.float64)
    diff_mom = np.zeros((n_stars, 3), dtype=np.float64)
    chrom_mom = np.zeros((n_stars, 3), dtype=np.float64)
    tot_mom = np.zeros((n_stars, 3), dtype=np.float64)
    wind_vec_uv = np.zeros((n_exp, 2), dtype=np.float64)

    if include_diffusion:
        diff_mom[:, 0] = 2.0 * float(site.charge_diffusion_arcsec) ** 2

    if include_chip_flatness and optics.ccd_flatness_amp_arcsec2:
        for i in range(n_stars):
            flat_mom[i, 0] = chip_flatness_delta_t(
                float(v_am[i] * 60.0), optics=optics, ccd_id=int(cc[i])
            )

    # Focal-plane optical and per-CCD components (deterministic FFT, independent of atmosphere).
    m_base_opt = np.zeros((n_stars, 3), dtype=np.float64)
    if n_stars > 0 and (include_optics or include_ccd or include_drift):
        opt_field = PhysicalPsfField(
            PhysicalPsfConfig(
                ra0_deg=ra0_deg,
                dec0_deg=dec0_deg,
                site=site,
                atmosphere=atm_list[0],
                optics=optics,
                stamp_size=stamp_size,
                include_atmosphere=False,
                include_optics=include_optics,
                include_ccd=include_ccd,
                include_chip_flatness=False,
                include_jitter=False,
                include_chromatic=False,
                include_diffusion=False,
                include_dcr=False,
            )
        )
        if "m_airy" in cache:
            m_airy = cache["m_airy"]
        else:
            m_airy = unweighted_moments(
                opt_field.eval_with_switches(
                    0.0,
                    0.0,
                    exp_id=0,
                    ccd_id=0,
                    band=band,
                    include_atmosphere=False,
                    include_optics=False,
                    include_ccd=False,
                    include_chip_flatness=False,
                    include_jitter=False,
                    include_chromatic=False,
                    include_diffusion=False,
                    include_dcr=False,
                    method="auto",
                ).image,
                site.pixel_scale_arcsec,
            )
            cache["m_airy"] = m_airy

        if include_optics:
            if "m_opt_raw" in cache and cache["m_opt_raw"].shape[0] == n_stars:
                m_opt_raw = cache["m_opt_raw"]
            else:
                m_opt_raw = _eval_optical_moments_per_ccd(
                    opt_field,
                    cc,
                    u_am,
                    v_am,
                    exp_id=0,
                    band=band,
                    include_optics=True,
                    include_ccd=False,
                    grid_n=optics_grid_n,
                )
                cache["m_opt_raw"] = m_opt_raw
            optics_mom[:] = m_opt_raw - m_airy[None, :]
        else:
            m_opt_raw = np.broadcast_to(m_airy, (n_stars, 3))

        if include_ccd:
            ccd_cache_key = f"m_ccd_raw_{int(include_optics)}"
            if ccd_cache_key in cache and cache[ccd_cache_key].shape[0] == n_stars:
                m_ccd_raw = cache[ccd_cache_key]
            else:
                m_ccd_raw = _eval_optical_moments_per_ccd(
                    opt_field,
                    cc,
                    u_am,
                    v_am,
                    exp_id=0,
                    band=band,
                    include_optics=include_optics,
                    include_ccd=True,
                    grid_n=optics_grid_n,
                )
                cache[ccd_cache_key] = m_ccd_raw
            ccd_mom[:] = m_ccd_raw - m_opt_raw
            m_base_opt[:] = m_ccd_raw
        else:
            m_base_opt[:] = m_opt_raw

    # Per-exposure atmosphere + full total PSF sharing one screen build and common random numbers.
    eval_method = "phot" if include_atmosphere else "auto"
    use_lv = bool(low_variance_sk and include_atmosphere and not include_dcr)
    atm_cached = (
        include_atmosphere
        and "atm_mom" in cache
        and cache["atm_mom"].shape[0] == n_stars
    )
    if atm_cached:
        atm_mom[:] = cache["atm_mom"]

    screen_cache: dict[int, tuple[Any, Any, Any, Any, Any, Any]] = cache.setdefault("atm_screens", {})

    # Fast path when atmosphere is off and PSF does not vary across exposures: evaluate optics once per CCD.
    static_no_atm = (
        not include_atmosphere
        and not include_drift
        and not include_jitter
        and not include_chromatic
        and not include_fresh_spatial
        and not include_chip_flatness
    )
    if static_no_atm and n_stars > 0:
        cfg0 = PhysicalPsfConfig(
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            site=site,
            atmosphere=atm_list[0],
            optics=optics,
            j_dome=dome_list[0],
            jitter=JitterKernel(),
            chromatic=chrom_cfg,
            n_photons=n_photons,
            stamp_size=stamp_size,
            seed=int(atm_seeds[0]),
            include_atmosphere=False,
            include_optics=include_optics,
            include_ccd=include_ccd,
            include_chip_flatness=False,
            include_jitter=False,
            include_chromatic=False,
            include_diffusion=include_diffusion,
            include_dcr=False,
        )
        field0 = PhysicalPsfField(cfg0)
        wind_vec_uv[:] = field0.mean_wind_uv[None, :]
        tot_mom[:] = _eval_optical_moments_per_ccd(
            field0,
            cc,
            u_am,
            v_am,
            exp_id=0,
            band=band,
            include_optics=include_optics,
            include_ccd=include_ccd,
            include_chip_flatness=False,
            include_jitter=False,
            include_diffusion=include_diffusion,
            grid_n=optics_grid_n,
        )
        atm_mom[:] = (
            m_airy[None, :]
            if (include_optics or include_ccd or include_drift)
            else unweighted_moments(
                field0.eval_with_switches(
                    0.0,
                    0.0,
                    exp_id=0,
                    ccd_id=0,
                    band=band,
                    include_atmosphere=False,
                    include_optics=False,
                    include_ccd=False,
                    include_chip_flatness=False,
                    include_jitter=False,
                    include_chromatic=False,
                    include_diffusion=False,
                    include_dcr=False,
                    method="auto",
                ).image,
                site.pixel_scale_arcsec,
            )[None, :]
        )
        n_exp_loop = 0
    else:
        n_exp_loop = n_exp

    for e in range(n_exp_loop):
        idx = np.flatnonzero(exp == e)
        if idx.size == 0:
            continue
        cfg = PhysicalPsfConfig(
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            site=site,
            atmosphere=atm_list[e],
            optics=optics_per_exp[e],
            j_dome=dome_list[e],
            jitter=jitter_kernels[e],
            chromatic=chrom_cfg,
            n_photons=n_photons,
            stamp_size=stamp_size,
            seed=int(atm_seeds[e]),
            include_atmosphere=include_atmosphere,
            include_optics=include_optics,
            include_ccd=include_ccd,
            include_chip_flatness=include_chip_flatness,
            include_jitter=include_jitter,
            include_chromatic=include_chromatic,
            include_diffusion=include_diffusion,
            include_dcr=include_dcr,
        )
        field = PhysicalPsfField(cfg)
        if include_atmosphere:
            if e in screen_cache:
                layers_e, screens_e, aper_e, r0_e, kmax_e, sk_cache_e = screen_cache[e]
                field._layers = layers_e
                field._screens = screens_e
                field._aper = aper_e
                field._r0_500 = r0_e
                field._kmax = kmax_e
                field._sk_ft_cache = sk_cache_e
            else:
                field._ensure_galsim_state(need_atmosphere=True)
                screen_cache[e] = (
                    field._layers,
                    field._screens,
                    field._aper,
                    field._r0_500,
                    field._kmax,
                    field._sk_ft_cache,
                )
        wind_vec_uv[e] = field.mean_wind_uv
        if include_jitter:
            jit_mom[idx] = jitter_kernels[e].moments[None, :]

        if include_drift and (include_optics or include_ccd):
            m_dr = _eval_optical_moments_per_ccd(
                field,
                cc[idx],
                u_am[idx],
                v_am[idx],
                exp_id=e,
                band=band,
                include_optics=include_optics,
                include_ccd=include_ccd,
                grid_n=optics_grid_n,
            )
            drift_mom[idx] = m_dr - m_base_opt[idx]

        if not include_atmosphere:
            # No atmosphere: deterministic FFT PSF (exact m_airy + smooth optics grid when possible).
            if not include_chromatic and not include_fresh_spatial and not include_chip_flatness:
                tot_mom[idx] = _eval_optical_moments_per_ccd(
                    field,
                    cc[idx],
                    u_am[idx],
                    v_am[idx],
                    exp_id=e,
                    band=band,
                    include_optics=include_optics,
                    include_ccd=include_ccd,
                    include_chip_flatness=False,
                    include_jitter=include_jitter,
                    include_diffusion=include_diffusion,
                    grid_n=optics_grid_n,
                )
                atm_mom[idx] = m_airy[None, :] if (include_optics or include_ccd or include_drift) else unweighted_moments(
                    field.eval_with_switches(
                        0.0,
                        0.0,
                        exp_id=e,
                        ccd_id=0,
                        band=band,
                        include_atmosphere=False,
                        include_optics=False,
                        include_ccd=False,
                        include_chip_flatness=False,
                        include_jitter=False,
                        include_chromatic=False,
                        include_diffusion=False,
                        include_dcr=False,
                        method="auto",
                    ).image,
                    site.pixel_scale_arcsec,
                )[None, :]
                continue

        for i in idx:
            u_as = float(u_am[i] * 60.0)
            v_as = float(v_am[i] * 60.0)
            cid = int(cc[i])
            skey = (int(atm_seeds[e]), e, int(sids[i]))
            if not atm_cached:
                if use_lv:
                    atm_mom[i] = field.eval_moments_low_variance(
                        u_as,
                        v_as,
                        exp_id=e,
                        ccd_id=cid,
                        band=band,
                        color=float(gi_arr[i]),
                        include_atmosphere=True,
                        include_optics=False,
                        include_ccd=False,
                        include_chip_flatness=False,
                        include_jitter=False,
                        include_chromatic=False,
                        include_diffusion=False,
                        seed_key=skey,
                    )
                else:
                    st_atm = field.eval_with_switches(
                        u_as,
                        v_as,
                        exp_id=e,
                        ccd_id=cid,
                        band=band,
                        color=float(gi_arr[i]),
                        render_mode=RenderMode.CENTRED,
                        include_atmosphere=include_atmosphere,
                        include_optics=False,
                        include_ccd=False,
                        include_chip_flatness=False,
                        include_jitter=False,
                        include_chromatic=False,
                        include_diffusion=False,
                        include_dcr=False,
                        method=eval_method,
                        seed_key=skey,
                    )
                    atm_mom[i] = unweighted_moments(st_atm.image, site.pixel_scale_arcsec)

            extra_dil = float(np.sqrt(max(1.0 + fresh_et[i, 0], 0.25))) if include_fresh_spatial else 1.0
            extra_sh = (float(fresh_et[i, 1]), float(fresh_et[i, 2])) if include_fresh_spatial else (0.0, 0.0)

            if use_lv:
                tot_mom[i] = field.eval_moments_low_variance(
                    u_as,
                    v_as,
                    exp_id=e,
                    ccd_id=cid,
                    band=band,
                    color=float(gi_arr[i]),
                    include_atmosphere=True,
                    include_optics=include_optics,
                    include_ccd=include_ccd,
                    include_chip_flatness=include_chip_flatness,
                    include_jitter=include_jitter,
                    include_chromatic=include_chromatic,
                    include_diffusion=include_diffusion,
                    extra_shear=extra_sh,
                    extra_dilation=extra_dil,
                    seed_key=skey,
                )
            else:
                st_tot = field.eval_with_switches(
                    u_as,
                    v_as,
                    exp_id=e,
                    ccd_id=cid,
                    band=band,
                    color=float(gi_arr[i]),
                    render_mode=RenderMode.CENTRED,
                    include_atmosphere=include_atmosphere,
                    include_optics=include_optics,
                    include_ccd=include_ccd,
                    include_chip_flatness=include_chip_flatness,
                    include_jitter=include_jitter,
                    include_chromatic=include_chromatic,
                    include_diffusion=include_diffusion,
                    include_dcr=include_dcr,
                    extra_shear=extra_sh,
                    extra_dilation=extra_dil,
                    method=eval_method,
                    seed_key=skey,
                )
                tot_mom[i] = unweighted_moments(st_tot.image, site.pixel_scale_arcsec)

            base_i = optics_mom[i] + ccd_mom[i] + flat_mom[i] + drift_mom[i] + atm_mom[i] + jit_mom[i] + diff_mom[i]
            if include_fresh_spatial:
                fresh_mom[i] = np.array(
                    [fresh_et[i, 0] * base_i[0], fresh_et[i, 1] * base_i[0], fresh_et[i, 2] * base_i[0]],
                    dtype=np.float64,
                )
            if include_chromatic:
                r_c = float(
                    chromatic_size_factor(
                        float(gi_arr[i]),
                        u_as,
                        v_as,
                        config=chrom_cfg,
                        site=site,
                        field_radius_arcsec=optics.field_radius_arcsec,
                    )
                )
                chrom_mom[i] = (r_c - 1.0) * (base_i + fresh_mom[i])

    if include_atmosphere and not atm_cached and n_stars > 0:
        cache["atm_mom"] = atm_mom.copy()

    comp_sum = (
        optics_mom
        + ccd_mom
        + flat_mom
        + drift_mom
        + atm_mom
        + fresh_mom
        + jit_mom
        + diff_mom
        + chrom_mom
    )
    additivity_resid = tot_mom - comp_sum

    t_true = tot_mom[:, 0]
    inv_snr = float(noise_scale) / snr_arr
    noise_sigma = np.column_stack([np.sqrt(2.0) * t_true * inv_snr, t_true * inv_snr, t_true * inv_snr])
    noise = noise_sigma * z_noise

    contam_cfg = StarContaminationConfig() if contamination_config is None else contamination_config
    if include_binaries and n_stars > 0:
        bin_mom, is_bin = binary_moments_from_latents(latents["binary"], config=contam_cfg)
    else:
        bin_mom = np.zeros((n_stars, 3), dtype=np.float64)
        is_bin = np.zeros(n_stars, dtype=bool)
    if include_brighter_fatter and n_stars > 0:
        bf_mom = brighter_fatter_moments(snr_arr, config=contam_cfg)
    else:
        bf_mom = np.zeros((n_stars, 3), dtype=np.float64)

    measured = tot_mom + noise + bin_mom + bf_mom

    trace: dict[str, Any] = {
        "exp_idx": exp,
        "ccd": cc,
        "u_arcmin": u_am,
        "v_arcmin": v_am,
        "snr": snr_arr,
        "gi_color": gi_arr,
        "exposure_times_s": times_s,
        "wind_vec_uv": wind_vec_uv,
        "jitter_kernels": jitter_kernels,
        "optics": optics_mom,
        "ccd_terms": ccd_mom,
        "chip_flatness": flat_mom,
        "drift": drift_mom,
        "atmosphere": atm_mom,
        "fresh_spatial": fresh_mom,
        "jitter": jit_mom,
        "chromatic": chrom_mom,
        "diffusion": diff_mom,
        "total": tot_mom,
        "component_sum": comp_sum,
        "additivity_residual": additivity_resid,
        "noise_sigma": noise_sigma,
        "noise": noise,
        "binary_contamination": bin_mom,
        "is_binary": is_bin,
        "brighter_fatter": bf_mom,
        "measured": measured,
    }
    if drift_traj is not None:
        trace["drift_state"] = drift_traj
    if ccd_centers_arcmin is not None:
        trace["ccd_centers_arcmin"] = np.asarray(ccd_centers_arcmin, dtype=np.float64)
    if fine_cell is not None:
        trace["fine_cell"] = np.asarray(fine_cell, dtype=np.int64)
    return trace
