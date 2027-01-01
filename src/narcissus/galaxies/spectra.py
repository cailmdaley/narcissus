"""Physical galaxy spectra from star formation, metallicity, dust, emission lines, and 3.3 um PAH.

Builds each galaxy's rest-frame spectral energy distribution from a compact physical parameter set
``(log_ssfr, log_Z, av, line_scale, pah_scale)`` tied to redshift, stellar mass, and quiescent vs
star-forming type:

- **Stellar continuum**: six line-stripped FSPS stellar populations spanning old quiescent to young
  starburst (from EAZY's public ``QSF_12_v3`` and ``corr_sfhz_13`` libraries), interpolated smoothly
  in specific star-formation rate and metallicity.
- **Dust attenuation**: Calzetti (2000) + Kriek & Conroy (2013) attenuation curve with UV power-law
  tilt ``delta_uv`` and 2175 A bump ``eb_bump``, smoothly extended into the mid-infrared.
- **Nebular emission lines**: eleven optical/UV/NIR lines (``Lya``, ``[O II] 3727``, ``Hgamma``,
  ``Hbeta``, ``[O III] 4959/5007``, ``Halpha``, ``[N II] 6584``, ``[S II] 6724``, ``Pabeta``,
  ``Paalpha``) with luminosities tied to sSFR, Curti et al. (2020) strong-line metallicity ratios,
  and differential nebular dust attenuation.
- **Mid-IR 3.3 um PAH**: Drude emission profile at 3.29 um tied to star formation and dust for
  SPHEREx 102-band spectrophotometry.

Follows Narcissus's oracle-and-emulator pattern:

- **Oracle** (`rest_frame_spectrum`, `oracle_band_fluxes`, `oracle_chromatic_moments`): exact
  wavelength integration of the full redshifted spectrum (with Madau 1995 IGM attenuation) through
  arbitrary bandpasses and exact photon-weighted chromatic PSF moments ``(b_ln, V_DCR)``.
- **Fast JAX emulator** (`physical_sed_tables`, `band_fluxes`, `chromatic_moments`): precomputes
  exact continuum-by-dust, emission-line, and PAH band integrals and linear photon-moment tables
  on a ``(z, Av)`` grid. Differentiable in every physical parameter and fast enough for a million
  galaxies in seconds on CPU (milliseconds on GPU).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .population import _bandpass as _load_pop_bandpass

__all__ = [
    "PhysicalSedParams",
    "GalaxySpectrumParams",
    "PhysicalSedTables",
    "default_physical_sed_params",
    "sample_spectrum_params",
    "calzetti_kriek_conroy_k",
    "emission_line_ratios",
    "rest_frame_spectrum",
    "oracle_band_fluxes",
    "oracle_chromatic_moments",
    "spherex_bandpasses",
    "physical_sed_tables",
    "band_fluxes",
    "chromatic_moments",
]

_BASIS_PATH = Path(__file__).parent / "data" / "physical_sed_basis.npz"

# Default chromatic reference wavelengths [nm] matching ShapePipe colour_term.py
DEFAULT_CHROMATIC_LAM_REF_NM = {
    "cfht_megacam-r": 644.20,
    "hsc2017-g": 480.00,
    "hsc2017-z": 890.00,
}


@lru_cache(maxsize=1)
def _basis() -> dict[str, np.ndarray]:
    with np.load(_BASIS_PATH, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _resolve_bandpass(band: str | tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(wave_A, response)`` trimmed to positive support."""
    if isinstance(band, str):
        w, r = _load_pop_bandpass(band)
    else:
        w, r = band
    w = np.asarray(w, dtype=np.float64)
    r = np.maximum(np.asarray(r, dtype=np.float64), 0.0)
    ok = np.flatnonzero(r >= 1e-4 * r.max())
    return w[ok[0] : ok[-1] + 1], r[ok[0] : ok[-1] + 1]


def spherex_bandpasses() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Standard 102 SPHEREx LVF channels (6 bands x 17 channels, 0.75-5.00 um) as ``(name, wave_A, resp)``."""
    specs = (
        (0.75, 1.11, 41.0),
        (1.11, 1.64, 41.0),
        (1.64, 2.42, 41.0),
        (2.42, 3.82, 35.0),
        (3.82, 4.42, 110.0),
        (4.42, 5.00, 130.0),
    )
    out = []
    idx = 0
    for l0, l1, r_res in specs:
        edges = np.geomspace(l0, l1, 18)
        centers = np.sqrt(edges[:-1] * edges[1:])
        for c in centers:
            sig = (c / r_res) / 2.35482
            w_um = np.linspace(c - 3.5 * sig, c + 3.5 * sig, 31)
            resp = np.exp(-0.5 * ((w_um - c) / sig) ** 2)
            out.append((f"spherex-{idx:03d}", w_um * 1e4, resp))
            idx += 1
    return out


# ---------------------------------------------------------------------------
# Physical attenuation, IGM, and nebular line physics (NumPy + JAX shared)
# ---------------------------------------------------------------------------


def calzetti_kriek_conroy_k(
    wave_a: np.ndarray,
    *,
    delta_uv: float = -0.15,
    eb_bump: float = 0.85,
) -> np.ndarray:
    """Attenuation curve ``k(lam) = A(lam) / A_V`` (Calzetti 2000 + Kriek & Conroy 2013)."""
    w = np.clip(np.asarray(wave_a, dtype=np.float64) / 1e4, 0.0912, 5.5)
    rv = 4.05
    blue = 2.659 * (-2.156 + 1.509 / w - 0.198 / w**2 + 0.011 / w**3) + rv
    red = 2.659 * (-1.857 + 1.040 / w) + rv
    k22 = 2.659 * (-1.857 + 1.040 / 2.2) + rv
    k = np.where(w < 0.63, blue, np.where(w < 2.2, red, k22 * (w / 2.2) ** (-1.7)))
    k = np.maximum(k, 0.0)
    if eb_bump != 0.0:
        l0, gam = 0.2175, 0.035
        k = k + eb_bump * (w**2 * gam**2) / ((w**2 - l0**2) ** 2 + w**2 * gam**2)
    if delta_uv != 0.0:
        k = k * (w / 0.55) ** delta_uv
    return k / rv


def _madau_igm_np(wave_obs_a: np.ndarray, z: float) -> np.ndarray:
    """Madau (1995) IGM transmission at observed wavelength [A]."""
    lam = np.asarray(wave_obs_a, dtype=np.float64)
    tau = np.zeros_like(lam)
    for line, coeff in ((1216.0, 0.0036), (1026.0, 0.0017), (973.0, 0.0012), (950.0, 0.00093)):
        tau += np.where(lam < line * (1.0 + z), coeff * (lam / line) ** 3.46, 0.0)
    return np.where(lam < 912.0 * (1.0 + z), 0.0, np.exp(-tau))


def emission_line_ratios(log_Z: jax.Array | np.ndarray, *, use_jax: bool = False):
    """Metallicity-dependent nebular line ratios relative to Halpha, ordered as ``emission_line_names``.

    Returns shape ``(..., 11)`` for ``(Lya, OII, Hgamma, Hbeta, OIII4, OIII5, Halpha, NII, SII, Pabeta, Paalpha)``.
    """
    xp = jnp if use_jax else np
    lz = xp.clip(xp.asarray(log_Z, dtype=jnp.float64 if use_jax else np.float64), -1.5, 0.4)
    hb = xp.full_like(lz, 1.0 / 2.86)
    hg = xp.full_like(lz, 0.468 / 2.86)
    pab = xp.full_like(lz, 0.163 / 2.86)
    paa = xp.full_like(lz, 0.336 / 2.86)
    lya_fesc = xp.clip(0.03 * 10.0 ** (-0.9 * lz), 0.005, 0.35)
    lya = 8.7 * hb * lya_fesc

    log_o3_hb = xp.clip(-0.28 - 1.35 * lz - 0.55 * lz**2, -1.2, 0.85)
    o3_5007 = hb * (10.0 ** log_o3_hb)
    o3_4959 = o3_5007 / 2.98

    log_o2_hb = xp.clip(0.18 - 0.65 * lz - 0.70 * (lz + 0.35) ** 2, -0.6, 0.75)
    o2_3727 = hb * (10.0 ** log_o2_hb)

    log_n2_ha = xp.clip(-0.45 + 1.15 * lz - 0.25 * lz**2, -2.0, -0.1)
    n2_6584 = 10.0 ** log_n2_ha

    log_s2_ha = xp.clip(-0.65 + 0.45 * lz - 0.30 * lz**2, -1.5, -0.3)
    s2_6724 = 10.0 ** log_s2_ha

    ha = xp.ones_like(lz)
    return xp.stack([lya, o2_3727, hg, hb, o3_4959, o3_5007, ha, n2_6584, s2_6724, pab, paa], axis=-1)


def _continuum_weights(log_ssfr, log_Z, knots, *, use_jax: bool = False):
    xp = jnp if use_jax else np
    ssfr_eff = xp.clip(log_ssfr - 0.35 * log_Z, -12.2, -7.8)
    d2 = -0.5 * ((ssfr_eff[..., None] - knots) / 0.55) ** 2
    d2 = d2 - xp.max(d2, axis=-1, keepdims=True)
    w = xp.exp(d2)
    return w / xp.sum(w, axis=-1, keepdims=True)


def _line_rest_fluxes(
    log_ssfr,
    log_Z,
    av,
    line_scale,
    k_lines,
    *,
    f6563_cont=0.72,
    av_neb_ratio: float = 1.5,
    use_jax: bool = False,
):
    """Rest-frame integrated line fluxes (in units where stellar continuum f_lam(5500 A) = 1).

    Halpha rest-frame EW is calibrated to DESI DR1 faint blue galaxies (z = 0.2-0.5,
    r = 20.5-24.0), HiZELS z = 0.40 narrow-band emitters, and 3D-HST scaling relations,
    normalized to the galaxy's local stellar continuum at 6563 A.
    """
    xp = jnp if use_jax else np
    ew_ha = xp.clip(48.0 * 10.0 ** (0.70 * (log_ssfr + 9.4)), 0.0, 800.0) * line_scale
    ratios = emission_line_ratios(log_Z, use_jax=use_jax)
    av_neb = av_neb_ratio * xp.clip(av, 0.0, 2.8)
    atten = 10.0 ** (-0.4 * av_neb[..., None] * k_lines)
    return (f6563_cont * ew_ha)[..., None] * ratios * atten


def _pah_amplitude(log_ssfr, av, pah_scale, *, use_jax: bool = False):
    xp = jnp if use_jax else np
    # Suppress PAH smoothly for quiescent galaxies (log_ssfr < -10.8)
    sf_gate = 1.0 / (1.0 + xp.exp(-4.0 * (log_ssfr + 10.8)))
    return sf_gate * xp.clip(12.0 * (10.0 ** (0.55 * (log_ssfr + 9.5))) * (0.9 + 0.35 * xp.clip(av, 0.0, 2.8)), 0.0, 45.0) * pah_scale


# ---------------------------------------------------------------------------
# Parameter containers and population sampler
# ---------------------------------------------------------------------------


class PhysicalSedParams(NamedTuple):
    """Population scaling parameters mapping ``(z, log_mass, is_quiescent)`` to physical SED parameters."""

    sf_beta: jax.Array       # (6, 3) polynomial regression coefficients for star-forming galaxies
    sf_chol: jax.Array       # (3, 3) Cholesky factor of residual scatter for star-forming galaxies
    q_beta: jax.Array        # (6, 3) polynomial regression coefficients for quiescent galaxies
    q_chol: jax.Array        # (3, 3) Cholesky factor of residual scatter for quiescent galaxies
    line_log_scatter: jax.Array  # log-normal scatter on nebular line EW (default 0.35)
    pah_log_scatter: jax.Array   # log-normal scatter on 3.3 um PAH amplitude (default 0.25)


class GalaxySpectrumParams(NamedTuple):
    """Per-galaxy physical SED parameters (each shape ``(N,)``)."""

    log_ssfr: jax.Array    # log10(sSFR / yr^-1)
    log_Z: jax.Array       # log10(Z / Z_sun)
    av: jax.Array          # V-band dust attenuation [mag]
    line_scale: jax.Array  # multiplicative nebular line EW factor
    pah_scale: jax.Array   # multiplicative 3.3 um PAH factor


def default_physical_sed_params() -> PhysicalSedParams:
    """Default physical SED population parameters calibrated to COSMOS2020 + DESI DR1 emission lines."""
    b = _basis()
    return PhysicalSedParams(
        sf_beta=jnp.asarray(b["sf_beta"], dtype=jnp.float64),
        sf_chol=jnp.asarray(b["sf_chol"], dtype=jnp.float64),
        q_beta=jnp.asarray(b["q_beta"], dtype=jnp.float64),
        q_chol=jnp.asarray(b["q_chol"], dtype=jnp.float64),
        line_log_scatter=jnp.asarray(0.20, dtype=jnp.float64),
        pah_log_scatter=jnp.asarray(0.25, dtype=jnp.float64),
    )


@jax.jit
def sample_spectrum_params(
    params: PhysicalSedParams,
    z: jax.Array,
    log_mass: jax.Array,
    is_quiescent: jax.Array,
    key: jax.Array,
) -> GalaxySpectrumParams:
    """Draw physical SED parameters ``(log_ssfr, log_Z, av, line_scale, pah_scale)`` from ``(z, log M*, type)``."""
    z = jnp.asarray(z, dtype=jnp.float64)
    lm = jnp.asarray(log_mass, dtype=jnp.float64)
    is_q = jnp.asarray(is_quiescent, dtype=bool)
    k_main, k_line, k_pah = jax.random.split(key, 3)

    dm = jnp.clip(lm - 10.0, -2.2, 1.5)
    phi = jnp.stack([jnp.ones_like(z), z, z**2, dm, dm**2, z * dm], axis=-1)  # (N, 6)
    eps = jax.random.normal(k_main, (z.shape[0], 3), dtype=jnp.float64)

    sf_draw = phi @ params.sf_beta + eps @ params.sf_chol.T
    q_draw = phi @ params.q_beta + eps @ params.q_chol.T
    draw = jnp.where(is_q[:, None], q_draw, sf_draw)

    log_ssfr = jnp.clip(draw[:, 0], -12.2, -7.8)
    log_Z = jnp.clip(draw[:, 1], -1.3, 0.35)
    av = jnp.clip(draw[:, 2], 0.0, 2.75)
    line_scale = jnp.exp(params.line_log_scatter * jax.random.normal(k_line, z.shape, dtype=jnp.float64))
    pah_scale = jnp.exp(params.pah_log_scatter * jax.random.normal(k_pah, z.shape, dtype=jnp.float64))
    return GalaxySpectrumParams(
        log_ssfr=log_ssfr,
        log_Z=log_Z,
        av=av,
        line_scale=line_scale,
        pah_scale=pah_scale,
    )


# ---------------------------------------------------------------------------
# Oracle: exact wavelength integration of the full rest-frame spectrum
# ---------------------------------------------------------------------------


def rest_frame_spectrum(
    log_ssfr: float,
    log_Z: float,
    av: float,
    *,
    line_scale: float = 1.0,
    pah_scale: float = 1.0,
    lines_on: bool = True,
    delta_uv: float | None = None,
    eb_bump: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the full continuous rest-frame spectrum ``(wave_a, f_lam)`` for one galaxy (oracle).

    ``f_lam`` is normalized so that the unreddened stellar continuum has ``f_lam(5500 A) = 1``.
    Includes a dense fine grid around each nebular emission line so direct numerical integration
    captures narrow lines accurately.
    """
    b = _basis()
    base_wave = b["wave_a"].astype(np.float64)
    line_waves = b["emission_line_waves_a"].astype(np.float64)
    line_fwhm = b["emission_line_fwhm_a"].astype(np.float64)

    # Augment wavelength grid around each emission line for exact oracle quadrature
    extra = [base_wave]
    for lw, fw in zip(line_waves, line_fwhm):
        sig = fw / 2.35482
        extra.append(np.linspace(lw - 4.0 * sig, lw + 4.0 * sig, 25))
    wave_a = np.unique(np.concatenate(extra))

    cont_base = b["continuum_flam"].astype(np.float64)
    cont_on = np.vstack([np.interp(wave_a, base_wave, cont_base[i]) for i in range(cont_base.shape[0])])
    pah_on = np.interp(wave_a, base_wave, b["pah_33_flam"].astype(np.float64), left=0.0, right=0.0)
    knots = b["ssfr_knots"].astype(np.float64)

    duv = float(b["delta_uv"]) if delta_uv is None else float(delta_uv)
    ebb = float(b["eb_bump"]) if eb_bump is None else float(eb_bump)
    k_wave = calzetti_kriek_conroy_k(wave_a, delta_uv=duv, eb_bump=ebb)
    k_lines = calzetti_kriek_conroy_k(line_waves, delta_uv=duv, eb_bump=ebb)

    wc = _continuum_weights(np.asarray(log_ssfr), np.asarray(log_Z), knots, use_jax=False)
    flam = (wc @ cont_on) * (10.0 ** (-0.4 * float(av) * k_wave))

    if lines_on:
        f6563_base = b["f6563_base"].astype(np.float64) if "f6563_base" in b else np.array(
            [np.interp(6563.0, base_wave, cont_base[i]) for i in range(cont_base.shape[0])]
        )
        f6563_cont = float(wc @ f6563_base)
        lf = _line_rest_fluxes(
            np.asarray(log_ssfr), np.asarray(log_Z), np.asarray(av),
            np.asarray(line_scale), k_lines, f6563_cont=f6563_cont, use_jax=False,
        )
        for flux_l, lw, fw in zip(lf, line_waves, line_fwhm):
            sig = fw / 2.35482
            flam = flam + flux_l * np.exp(-0.5 * ((wave_a - lw) / sig) ** 2) / (np.sqrt(2.0 * np.pi) * sig)

    pah_amp = float(_pah_amplitude(np.asarray(log_ssfr), np.asarray(av), np.asarray(pah_scale), use_jax=False))
    flam = flam + pah_amp * pah_on
    return wave_a, flam


def oracle_band_fluxes(
    z: float,
    log_ssfr: float,
    log_Z: float,
    av: float,
    bands: Sequence[str | tuple[np.ndarray, np.ndarray]],
    *,
    line_scale: float = 1.0,
    pah_scale: float = 1.0,
    lines_on: bool = True,
    igm: bool = True,
) -> np.ndarray:
    """Exact wavelength-integrated band-mean ``f_nu`` (same linear units as `band_fluxes`) for one galaxy."""
    wave_a, flam = rest_frame_spectrum(
        log_ssfr, log_Z, av, line_scale=line_scale, pah_scale=pah_scale, lines_on=lines_on,
    )
    fnu_rest = flam * (wave_a**2)
    wave_obs_spec = wave_a * (1.0 + z)
    out = np.empty(len(bands), dtype=np.float64)
    for ib, band in enumerate(bands):
        bw, br = _resolve_bandpass(band)
        in_band = wave_obs_spec[(wave_obs_spec > bw[0]) & (wave_obs_spec < bw[-1])]
        grid = np.unique(np.concatenate([bw, in_band, np.linspace(bw[0], bw[-1], 512)]))
        resp = np.interp(grid, bw, br, left=0.0, right=0.0)
        fnu_q = np.interp(grid / (1.0 + z), wave_a, fnu_rest, left=0.0, right=0.0)
        tr = _madau_igm_np(grid, z) if igm else 1.0
        denom = np.trapezoid(resp / grid, grid)
        out[ib] = (1.0 + z) * np.trapezoid(fnu_q * tr * resp / grid, grid) / denom
    return out


def _maunakea_dcr_arcsec(lam_nm: np.ndarray, lam_ref_nm: float, zenith_deg: float = 45.0) -> np.ndarray:
    """Maunakea DCR shift [arcsec] at zenith angle (default 45 deg, matching ShapePipe V_DCR).

    Uses CFHT / Maunakea site constants (61.5 kPa, 275.0 K, 0.2 kPa H2O) matching
    ``shapepipe.modules.jax_psf_package.chromatic``.
    """
    import galsim

    lam = np.asarray(lam_nm, dtype=np.float64)
    ref_fn = lambda l: galsim.dcr.get_refraction(
        l, zenith_deg * galsim.degrees, pressure=61.5, temperature=275.0, H2O_pressure=0.2,
    ) * (galsim.radians / galsim.arcsec)
    return ref_fn(lam) - ref_fn(lam_ref_nm)


def oracle_chromatic_moments(
    z: float,
    log_ssfr: float,
    log_Z: float,
    av: float,
    band: str | tuple[np.ndarray, np.ndarray],
    lam_ref_nm: float,
    *,
    line_scale: float = 1.0,
    pah_scale: float = 1.0,
    lines_on: bool = True,
    igm: bool = True,
    compute_vdcr: bool = True,
) -> tuple[float, float]:
    """Exact photon-weighted chromatic PSF moments ``(b_ln, v_dcr_45)`` from the full redshifted spectrum.

    ``b_ln = -<ln(lam / lam_ref_nm)>`` weighted by photon rate ``lam * f_lam_obs(lam) * T(lam)``
    (equivalently ``f_nu_obs(lam) * T(lam) / lam``). ``v_dcr_45`` is the photon-weighted variance
    of the Maunakea 45-degree DCR shift in ``arcsec^2``.
    """
    wave_a, flam = rest_frame_spectrum(
        log_ssfr, log_Z, av, line_scale=line_scale, pah_scale=pah_scale, lines_on=lines_on,
    )
    fnu_rest = flam * (wave_a**2)
    wave_obs_spec = wave_a * (1.0 + z)
    bw, br = _resolve_bandpass(band)
    in_band = wave_obs_spec[(wave_obs_spec > bw[0]) & (wave_obs_spec < bw[-1])]
    grid = np.unique(np.concatenate([bw, in_band, np.linspace(bw[0], bw[-1], 512)]))
    resp = np.interp(grid, bw, br, left=0.0, right=0.0)
    fnu_q = np.interp(grid / (1.0 + z), wave_a, fnu_rest, left=0.0, right=0.0)
    tr = _madau_igm_np(grid, z) if igm else 1.0
    rate = np.maximum(fnu_q * tr * resp / grid, 0.0)  # proportional to photon rate dN_phot/dlam
    n_tot = float(np.trapezoid(rate, grid))
    if n_tot <= 0.0:
        return 0.0, 0.0
    lam_nm = grid / 10.0
    b_ln = float(np.trapezoid(rate * (-np.log(lam_nm / lam_ref_nm)), grid) / n_tot)
    if not compute_vdcr:
        return b_ln, 0.0
    dcr = _maunakea_dcr_arcsec(lam_nm, lam_ref_nm, zenith_deg=45.0)
    r1 = float(np.trapezoid(rate * dcr, grid) / n_tot)
    r2 = float(np.trapezoid(rate * dcr**2, grid) / n_tot)
    return b_ln, max(r2 - r1**2, 0.0)


# ---------------------------------------------------------------------------
# Fast JAX emulator: precomputed (z, Av) flux + linear chromatic moment tables
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PhysicalSedTables:
    """Precomputed band-flux and linear chromatic-moment tables for fast JAX evaluation."""

    z_grid: jax.Array            # (Z,)
    av_grid: jax.Array           # (A,)
    ssfr_knots: jax.Array        # (C,)
    f6563_base: jax.Array        # (C,) unattenuated stellar continuum f_lam(6563 A) / f_lam(5500 A)
    k_lines: jax.Array           # (L,)
    cont_flux: jax.Array         # (C, A, Z, B)
    line_flux: jax.Array         # (L, Z, B)
    pah_flux: jax.Array          # (Z, B)
    # Chromatic moment linear functionals (N, B_num, R1, R2) for each chromatic band: shape (..., Z, B_chrom, 4)
    chrom_cont: jax.Array        # (C, A, Z, Bc, 4)
    chrom_line: jax.Array        # (L, Z, Bc, 4)
    chrom_pah: jax.Array         # (Z, Bc, 4)
    bands: tuple[str, ...] = field(metadata=dict(static=True))
    chromatic_bands: tuple[str, ...] = field(metadata=dict(static=True))


def _integrate_linear_moments(
    wave_a: np.ndarray,
    templates_flam: np.ndarray,
    bw: np.ndarray,
    br: np.ndarray,
    z_grid: np.ndarray,
    lam_ref_nm: float | None = None,
    compute_dcr: bool = False,
    igm: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Integrate templates (T, L) through one bandpass for fluxes (T, Z) and optional chromatic moments (T, Z, 4)."""
    w_obs = np.unique(np.concatenate([bw, np.linspace(bw[0], bw[-1], 256)]))
    r_obs = np.interp(w_obs, bw, br, left=0.0, right=0.0)
    wt = r_obs / w_obs
    denom = np.trapezoid(wt, w_obs)
    wt_norm = wt / denom

    dw = np.empty_like(w_obs)
    dw[0] = 0.5 * (w_obs[1] - w_obs[0])
    dw[-1] = 0.5 * (w_obs[-1] - w_obs[-2])
    dw[1:-1] = 0.5 * (w_obs[2:] - w_obs[:-2])

    fnu_rest = np.asarray(templates_flam, dtype=np.float64) * (wave_a[None, :] ** 2)
    T = fnu_rest.shape[0]
    Z = len(z_grid)
    flux_out = np.empty((T, Z), dtype=np.float64)

    if lam_ref_nm is not None:
        lam_nm = w_obs / 10.0
        neg_ln = -np.log(lam_nm / lam_ref_nm)
        if compute_dcr:
            dcr = _maunakea_dcr_arcsec(lam_nm, lam_ref_nm, zenith_deg=45.0)
        else:
            dcr = np.zeros_like(lam_nm)
        mom_out = np.empty((T, Z, 4), dtype=np.float64)
        # Stack 4 moment kernels: [1, -ln(lam/lam_ref), dcr, dcr^2]
        kernels = np.stack([np.ones_like(lam_nm), neg_ln, dcr, dcr**2], axis=-1)  # (W, 4)
    else:
        mom_out = None
        kernels = None

    for iz, z in enumerate(z_grid):
        w_rest = w_obs / (1.0 + z)
        tr = _madau_igm_np(w_obs, z) if igm else 1.0
        quad = wt_norm * tr * (1.0 + z) * dw  # (W,)
        # Vectorized interp over all T templates using searchsorted
        idx = np.clip(np.searchsorted(wave_a, w_rest) - 1, 0, len(wave_a) - 2)
        frac = np.clip((w_rest - wave_a[idx]) / (wave_a[idx + 1] - wave_a[idx]), 0.0, 1.0)
        in_rng = (w_rest >= wave_a[0]) & (w_rest <= wave_a[-1])
        f_interp = np.where(in_rng[None, :], fnu_rest[:, idx] * (1.0 - frac)[None, :] + fnu_rest[:, idx + 1] * frac[None, :], 0.0)
        flux_out[:, iz] = f_interp @ quad
        if mom_out is not None:
            # (T, W) @ (W, 4) weighted by quad
            mom_out[:, iz, :] = (f_interp * quad[None, :]) @ kernels
    return flux_out, mom_out


def _integrate_lines_moments(
    line_waves_a: np.ndarray,
    line_fwhm_a: np.ndarray,
    bw: np.ndarray,
    br: np.ndarray,
    z_grid: np.ndarray,
    lam_ref_nm: float | None = None,
    compute_dcr: bool = False,
    igm: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Integrate unit-flux narrow emission lines (L,) through one bandpass for fluxes (L, Z) and chromatic moments (L, Z, 4)."""
    w_obs = np.unique(np.concatenate([bw, np.linspace(bw[0], bw[-1], 256)]))
    r_obs = np.interp(w_obs, bw, br, left=0.0, right=0.0)
    denom = np.trapezoid(r_obs / w_obs, w_obs)

    L = len(line_waves_a)
    Z = len(z_grid)
    flux_out = np.zeros((L, Z), dtype=np.float64)
    mom_out = np.zeros((L, Z, 4), dtype=np.float64) if lam_ref_nm is not None else None

    u = np.linspace(-3.0, 3.0, 11)
    gu = np.exp(-0.5 * u**2)
    gu /= gu.sum()

    for il, (lam0, fwhm) in enumerate(zip(line_waves_a, line_fwhm_a)):
        sig_rest = fwhm / 2.35482
        for iz, z in enumerate(z_grid):
            lam_c = lam0 * (1.0 + z)
            sig_obs = sig_rest * (1.0 + z)
            if lam_c + 4.0 * sig_obs < bw[0] or lam_c - 4.0 * sig_obs > bw[-1]:
                continue
            ls = lam_c + u * sig_obs
            rs = np.interp(ls, bw, br, left=0.0, right=0.0)
            tr = _madau_igm_np(ls, z) if igm else 1.0
            w_l = (1.0 + z) * gu * (ls / (1.0 + z)) * rs * tr / denom
            flux_out[il, iz] = float(np.sum(w_l))
            if mom_out is not None:
                lam_nm = ls / 10.0
                neg_ln = -np.log(lam_nm / lam_ref_nm)
                dcr = _maunakea_dcr_arcsec(lam_nm, lam_ref_nm, zenith_deg=45.0) if compute_dcr else np.zeros_like(lam_nm)
                mom_out[il, iz, 0] = float(np.sum(w_l))
                mom_out[il, iz, 1] = float(np.sum(w_l * neg_ln))
                mom_out[il, iz, 2] = float(np.sum(w_l * dcr))
                mom_out[il, iz, 3] = float(np.sum(w_l * dcr**2))
    return flux_out, mom_out


def physical_sed_tables(
    bands: Sequence[str | tuple[np.ndarray, np.ndarray]],
    *,
    chromatic_bands: Sequence[tuple[str, str | tuple[np.ndarray, np.ndarray], float, bool]] = (
        ("cfht_megacam-r", "cfht_megacam-r", 644.20, True),
        ("hsc2017-g", "hsc2017-g", 480.00, False),
        ("hsc2017-z", "hsc2017-z", 890.00, False),
    ),
    z_min: float = 0.005,
    z_max: float = 4.0,
    dz: float = 0.005,
    n_av: int = 29,
    av_max: float = 2.8,
    igm: bool = True,
) -> PhysicalSedTables:
    """Precompute exact band-flux and linear chromatic-moment tables on a ``(z, Av)`` grid.

    Parameters
    ----------
    bands
        Bandpass names from `population.bandpass_names` or ``(wave_A, response)`` pairs.
    chromatic_bands
        Sequence of ``(label, band, lam_ref_nm, compute_vdcr)`` tuples for exact chromatic PSF
        moments ``(b_ln, V_DCR)``.
    z_min, z_max, dz
        Uniform redshift grid (default ``dz = 0.005`` resolves narrow emission lines crossing filter edges).
    """
    b = _basis()
    wave_a = b["wave_a"].astype(np.float64)
    cont_flam = b["continuum_flam"].astype(np.float64)
    pah_flam = b["pah_33_flam"].astype(np.float64)[None, :]
    line_waves = b["emission_line_waves_a"].astype(np.float64)
    line_fwhm = b["emission_line_fwhm_a"].astype(np.float64)
    duv, ebb = float(b["delta_uv"]), float(b["eb_bump"])

    z_grid = np.arange(z_min, z_max + 0.5 * dz, dz, dtype=np.float64)
    av_grid = np.linspace(0.0, av_max, n_av, dtype=np.float64)
    k_wave = calzetti_kriek_conroy_k(wave_a, delta_uv=duv, eb_bump=ebb)
    k_lines = calzetti_kriek_conroy_k(line_waves, delta_uv=duv, eb_bump=ebb)

    C = cont_flam.shape[0]
    cont_dust = np.stack([cont_flam * (10.0 ** (-0.4 * av * k_wave))[None, :] for av in av_grid], axis=1)
    flat_cd = cont_dust.reshape(C * n_av, len(wave_a))

    band_names = tuple(bd if isinstance(bd, str) else f"custom-{i}" for i, bd in enumerate(bands))
    cont_list, line_list, pah_list = [], [], []
    for bd in bands:
        bw, br = _resolve_bandpass(bd)
        fc, _ = _integrate_linear_moments(wave_a, flat_cd, bw, br, z_grid, igm=igm)
        fl, _ = _integrate_lines_moments(line_waves, line_fwhm, bw, br, z_grid, igm=igm)
        fp, _ = _integrate_linear_moments(wave_a, pah_flam, bw, br, z_grid, igm=igm)
        cont_list.append(fc.reshape(C, n_av, len(z_grid)))
        line_list.append(fl)
        pah_list.append(fp[0])

    chrom_names = tuple(cb[0] for cb in chromatic_bands)
    cc_list, cl_list, cp_list = [], [], []
    for _, cband, lam_ref_nm, do_dcr in chromatic_bands:
        bw, br = _resolve_bandpass(cband)
        _, mc = _integrate_linear_moments(wave_a, flat_cd, bw, br, z_grid, lam_ref_nm=lam_ref_nm, compute_dcr=do_dcr, igm=igm)
        _, ml = _integrate_lines_moments(line_waves, line_fwhm, bw, br, z_grid, lam_ref_nm=lam_ref_nm, compute_dcr=do_dcr, igm=igm)
        _, mp = _integrate_linear_moments(wave_a, pah_flam, bw, br, z_grid, lam_ref_nm=lam_ref_nm, compute_dcr=do_dcr, igm=igm)
        cc_list.append(mc.reshape(C, n_av, len(z_grid), 4))
        cl_list.append(ml)
        cp_list.append(mp[0])

    f6563_base = b["f6563_base"].astype(np.float64) if "f6563_base" in b else np.array(
        [np.interp(6563.0, wave_a, cont_flam[i]) for i in range(cont_flam.shape[0])]
    )
    return PhysicalSedTables(
        z_grid=jnp.asarray(z_grid),
        av_grid=jnp.asarray(av_grid),
        ssfr_knots=jnp.asarray(b["ssfr_knots"], dtype=jnp.float64),
        f6563_base=jnp.asarray(f6563_base, dtype=jnp.float64),
        k_lines=jnp.asarray(k_lines, dtype=jnp.float64),
        cont_flux=jnp.asarray(np.stack(cont_list, axis=-1)),
        line_flux=jnp.asarray(np.stack(line_list, axis=-1)),
        pah_flux=jnp.asarray(np.stack(pah_list, axis=-1)),
        chrom_cont=jnp.asarray(np.stack(cc_list, axis=-2)) if cc_list else jnp.zeros((C, n_av, len(z_grid), 0, 4)),
        chrom_line=jnp.asarray(np.stack(cl_list, axis=-2)) if cl_list else jnp.zeros((len(line_waves), len(z_grid), 0, 4)),
        chrom_pah=jnp.asarray(np.stack(cp_list, axis=-2)) if cp_list else jnp.zeros((len(z_grid), 0, 4)),
        bands=band_names,
        chromatic_bands=chrom_names,
    )


def _interp_grid_indices(grid: jax.Array, vals: jax.Array) -> tuple[jax.Array, jax.Array]:
    step = grid[1] - grid[0]
    u = jnp.clip((vals - grid[0]) / step, 0.0, grid.shape[0] - 1.000001)
    idx = jnp.floor(u).astype(jnp.int32)
    return idx, u - idx


@partial(jax.jit, static_argnames=("lines_on",))
def band_fluxes(
    tables: PhysicalSedTables,
    z: jax.Array,
    spec: GalaxySpectrumParams,
    *,
    lines_on: bool = True,
) -> jax.Array:
    """Fast, differentiable band fluxes (shape ``(N, B)``) from precomputed `PhysicalSedTables`."""
    z = jnp.asarray(z, dtype=jnp.float64)
    iz, fz = _interp_grid_indices(tables.z_grid, z)
    iav, fav = _interp_grid_indices(tables.av_grid, spec.av)

    w_c = _continuum_weights(spec.log_ssfr, spec.log_Z, tables.ssfr_knots, use_jax=True)  # (N, C)

    # Geometric (log-linear) interpolation in Av (exact for exponential dust attenuation)
    # and linear interpolation in z: tables.cont_flux is (C, A, Z, B)
    tc = tables.cont_flux
    c00 = jnp.transpose(tc[:, iav, iz, :], (1, 0, 2))
    c10 = jnp.transpose(tc[:, iav + 1, iz, :], (1, 0, 2))
    c01 = jnp.transpose(tc[:, iav, iz + 1, :], (1, 0, 2))
    c11 = jnp.transpose(tc[:, iav + 1, iz + 1, :], (1, 0, 2))
    c_z0 = jnp.exp((1.0 - fav)[:, None, None] * jnp.log(jnp.maximum(c00, 1e-30)) + fav[:, None, None] * jnp.log(jnp.maximum(c10, 1e-30)))
    c_z1 = jnp.exp((1.0 - fav)[:, None, None] * jnp.log(jnp.maximum(c01, 1e-30)) + fav[:, None, None] * jnp.log(jnp.maximum(c11, 1e-30)))
    c_interp = c_z0 * (1.0 - fz)[:, None, None] + c_z1 * fz[:, None, None]
    flux = jnp.einsum("nc,ncb->nb", w_c, c_interp)

    if lines_on:
        f6563_cont = w_c @ tables.f6563_base
        lf = _line_rest_fluxes(
            spec.log_ssfr, spec.log_Z, spec.av, spec.line_scale, tables.k_lines,
            f6563_cont=f6563_cont, use_jax=True,
        )
        tl = tables.line_flux  # (L, Z, B)
        l_interp = jnp.transpose(tl[:, iz, :], (1, 0, 2)) * (1.0 - fz)[:, None, None] + jnp.transpose(tl[:, iz + 1, :], (1, 0, 2)) * fz[:, None, None]
        flux = flux + jnp.einsum("nl,nlb->nb", lf, l_interp)

    pah_amp = _pah_amplitude(spec.log_ssfr, spec.av, spec.pah_scale, use_jax=True)
    p_interp = tables.pah_flux[iz] * (1.0 - fz)[:, None] + tables.pah_flux[iz + 1] * fz[:, None]
    flux = flux + pah_amp[:, None] * p_interp
    return jnp.maximum(flux, 1e-30)


@partial(jax.jit, static_argnames=("lines_on",))
def chromatic_moments(
    tables: PhysicalSedTables,
    z: jax.Array,
    spec: GalaxySpectrumParams,
    *,
    lines_on: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Fast, differentiable chromatic PSF moments ``(b_ln, v_dcr)`` (each shape ``(N, Bc)``) from the same spectrum."""
    z = jnp.asarray(z, dtype=jnp.float64)
    iz, fz = _interp_grid_indices(tables.z_grid, z)
    iav, fav = _interp_grid_indices(tables.av_grid, spec.av)

    w_c = _continuum_weights(spec.log_ssfr, spec.log_Z, tables.ssfr_knots, use_jax=True)  # (N, C)

    # chrom_cont: (C, A, Z, Bc, 4) -> gather (N, C, Bc, 4)
    cc = tables.chrom_cont
    m00 = jnp.transpose(cc[:, iav, iz, :, :], (1, 0, 2, 3))
    m10 = jnp.transpose(cc[:, iav + 1, iz, :, :], (1, 0, 2, 3))
    m01 = jnp.transpose(cc[:, iav, iz + 1, :, :], (1, 0, 2, 3))
    m11 = jnp.transpose(cc[:, iav + 1, iz + 1, :, :], (1, 0, 2, 3))
    c_m = (
        m00 * ((1.0 - fav) * (1.0 - fz))[:, None, None, None]
        + m10 * (fav * (1.0 - fz))[:, None, None, None]
        + m01 * ((1.0 - fav) * fz)[:, None, None, None]
        + m11 * (fav * fz)[:, None, None, None]
    )
    mom = jnp.einsum("nc,ncbk->nbk", w_c, c_m)  # (N, Bc, 4)

    if lines_on:
        f6563_cont = w_c @ tables.f6563_base
        lf = _line_rest_fluxes(
            spec.log_ssfr, spec.log_Z, spec.av, spec.line_scale, tables.k_lines,
            f6563_cont=f6563_cont, use_jax=True,
        )
        cl = tables.chrom_line  # (L, Z, Bc, 4)
        l_m = (
            jnp.transpose(cl[:, iz, :, :], (1, 0, 2, 3)) * (1.0 - fz)[:, None, None, None]
            + jnp.transpose(cl[:, iz + 1, :, :], (1, 0, 2, 3)) * fz[:, None, None, None]
        )
        mom = mom + jnp.einsum("nl,nlbk->nbk", lf, l_m)

    pah_amp = _pah_amplitude(spec.log_ssfr, spec.av, spec.pah_scale, use_jax=True)
    p_m = tables.chrom_pah[iz] * (1.0 - fz)[:, None, None] + tables.chrom_pah[iz + 1] * fz[:, None, None]
    mom = mom + pah_amp[:, None, None] * p_m

    n_tot = jnp.maximum(mom[:, :, 0], 1e-30)
    b_ln = mom[:, :, 1] / n_tot
    r1 = mom[:, :, 2] / n_tot
    r2 = mom[:, :, 3] / n_tot
    v_dcr = jnp.maximum(r2 - r1**2, 0.0)
    return b_ln, v_dcr
