"""Unit, oracle-vs-emulator closure, differentiability, and speed tests for narcissus.galaxies.spectra."""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.galaxies import spectra as sp

jax.config.update("jax_enable_x64", True)

TEST_BANDS = (
    "cfht_megacam-u",
    "hsc2017-g",
    "cfht_megacam-r",
    "panstarrs-i",
    "hsc2017-z",
    "Euclid-Y",
    "Euclid-J",
    "Euclid-H",
)


@pytest.fixture(scope="module")
def tables():
    return sp.physical_sed_tables(TEST_BANDS, z_min=0.005, z_max=3.5, dz=0.005, n_av=29)


def test_oracle_vs_emulator_flux_closure(tables):
    """Fast JAX emulator matches exact wavelength-integrated oracle to < 0.005 mag RMS across types & z."""
    cases = [
        # (z, log_ssfr, log_Z, av, line_scale, pah_scale)
        (0.15, -11.8, 0.15, 0.15, 0.5, 0.2),   # quiescent low-z
        (0.32, -9.2, -0.25, 0.55, 1.4, 1.0),   # SF with [OIII] in r, Ha near r/i edge
        (0.68, -8.5, -0.55, 0.30, 2.0, 1.0),   # strong-line ELG ([OII] in r, [OIII] in z)
        (1.05, -9.6, -0.10, 1.35, 1.0, 1.2),   # dusty SF
        (1.85, -8.3, -0.70, 0.20, 1.8, 1.0),   # high-z UV-bright ELG
        (2.65, -8.8, -0.45, 0.65, 1.2, 1.0),   # z > 2.5 with IGM attenuation in u
    ]
    z = jnp.array([c[0] for c in cases])
    spec = sp.GalaxySpectrumParams(
        log_ssfr=jnp.array([c[1] for c in cases]),
        log_Z=jnp.array([c[2] for c in cases]),
        av=jnp.array([c[3] for c in cases]),
        line_scale=jnp.array([c[4] for c in cases]),
        pah_scale=jnp.array([c[5] for c in cases]),
    )
    f_emu = np.asarray(sp.band_fluxes(tables, z, spec))
    f_ora = np.vstack([
        sp.oracle_band_fluxes(c[0], c[1], c[2], c[3], TEST_BANDS, line_scale=c[4], pah_scale=c[5])
        for c in cases
    ])
    dm = -2.5 * np.log10(f_emu / f_ora)
    rms = float(np.sqrt(np.mean(dm**2)))
    max_abs = float(np.max(np.abs(dm)))
    assert rms < 0.005, f"Flux closure RMS {rms:.5f} mag exceeds 0.005 mag"
    assert max_abs < 0.02, f"Flux closure max |dm| {max_abs:.5f} mag exceeds 0.02 mag"


def test_oracle_vs_emulator_chromatic_moments_closure(tables):
    """Fast JAX chromatic_moments matches exact oracle (b_ln, V_DCR) to < 1e-4 / < 5e-5 even on line-edge z."""
    cases = [
        (0.18, -11.5, 0.10, 0.20, 1.0, 1.0),
        (0.28, -8.6, -0.50, 0.35, 1.8, 1.0),   # [OIII] 5007 inside MegaCam r!
        (0.45, -8.9, -0.35, 0.70, 1.5, 1.0),   # [OII] inside Subaru g!
        (0.78, -8.4, -0.60, 0.25, 2.0, 1.0),   # [OIII] inside Subaru z!
        (1.40, -9.3, -0.20, 1.10, 1.0, 1.0),
    ]
    z = jnp.array([c[0] for c in cases])
    spec = sp.GalaxySpectrumParams(
        log_ssfr=jnp.array([c[1] for c in cases]),
        log_Z=jnp.array([c[2] for c in cases]),
        av=jnp.array([c[3] for c in cases]),
        line_scale=jnp.array([c[4] for c in cases]),
        pah_scale=jnp.array([c[5] for c in cases]),
    )
    bln_emu, vdcr_emu = sp.chromatic_moments(tables, z, spec)
    bln_emu, vdcr_emu = np.asarray(bln_emu), np.asarray(vdcr_emu)

    band_specs = [("cfht_megacam-r", 644.20, True), ("hsc2017-g", 480.00, False), ("hsc2017-z", 890.00, False)]
    bln_ora = np.zeros_like(bln_emu)
    vdcr_ora = np.zeros_like(vdcr_emu)
    for ic, c in enumerate(cases):
        for ib, (bname, lref, do_dcr) in enumerate(band_specs):
            b, v = sp.oracle_chromatic_moments(
                c[0], c[1], c[2], c[3], bname, lref,
                line_scale=c[4], pah_scale=c[5], compute_vdcr=do_dcr,
            )
            bln_ora[ic, ib] = b
            vdcr_ora[ic, ib] = v

    rms_bln = float(np.sqrt(np.mean((bln_emu - bln_ora) ** 2)))
    rms_vdcr = float(np.sqrt(np.mean((vdcr_emu[:, 0] - vdcr_ora[:, 0]) ** 2)))
    assert rms_bln < 1e-4, f"b_ln closure RMS {rms_bln:.6f} exceeds 1e-4"
    assert rms_vdcr < 5e-5, f"V_DCR closure RMS {rms_vdcr:.6f} exceeds 5e-5"


def test_differentiable_in_physical_parameters(tables):
    """Fluxes and chromatic moments are smoothly differentiable in (log_ssfr, log_Z, av, line_scale)."""
    z = jnp.array([0.55])

    def loss_fn(x):
        spec = sp.GalaxySpectrumParams(
            log_ssfr=x[0:1], log_Z=x[1:2], av=x[2:3], line_scale=x[3:4], pah_scale=jnp.array([1.0]),
        )
        f = sp.band_fluxes(tables, z, spec)
        b, _ = sp.chromatic_moments(tables, z, spec)
        return jnp.sum(jnp.log(f)) + 10.0 * jnp.sum(b)

    g = jax.grad(loss_fn)(jnp.array([-9.0, -0.3, 0.6, 1.2]))
    assert np.all(np.isfinite(g))
    assert np.all(np.abs(g) > 1e-6)


def test_physics_dust_igm_lines_and_pah(tables):
    """Dust reddens g-r, IGM dims u at z=3.2, and emission lines boost r when [OIII]/Ha sit in-band."""
    z = jnp.array([0.30, 0.30, 3.20])
    spec_clean = sp.GalaxySpectrumParams(
        log_ssfr=jnp.array([-8.5, -8.5, -8.8]),
        log_Z=jnp.array([-0.5, -0.5, -0.5]),
        av=jnp.array([0.1, 1.5, 0.2]),
        line_scale=jnp.array([1.5, 1.5, 1.0]),
        pah_scale=jnp.array([1.0, 1.0, 1.0]),
    )
    f_on = np.asarray(sp.band_fluxes(tables, z, spec_clean, lines_on=True))
    f_off = np.asarray(sp.band_fluxes(tables, z, spec_clean, lines_on=False))

    # Dust reddens g-r (band 1 - band 2)
    gr_low_av = -2.5 * np.log10(f_on[0, 1] / f_on[0, 2])
    gr_hi_av = -2.5 * np.log10(f_on[1, 1] / f_on[1, 2])
    assert gr_hi_av > gr_low_av + 0.3

    # Emission lines ([OIII] 5007 at z=0.30 -> 6509 A inside r) brighten r-band
    assert f_on[0, 2] > f_off[0, 2] * 1.05

    # Madau IGM dims u-band relative to r at z=3.2
    assert f_on[2, 0] / f_on[2, 2] < 0.15


def test_million_galaxy_speed_and_sampling(tables):
    """Sampling + evaluating 100k galaxies scales to 1M galaxies well under 120 s on CPU."""
    params = sp.default_physical_sed_params()
    n = 100_000
    rng = np.random.default_rng(7)
    z = jnp.asarray(rng.uniform(0.05, 2.5, size=n))
    lm = jnp.asarray(rng.uniform(8.5, 11.5, size=n))
    is_q = jnp.asarray(rng.uniform(size=n) < 0.25)

    # Warm-up JIT
    spec0 = sp.sample_spectrum_params(params, z[:10], lm[:10], is_q[:10], jax.random.key(0))
    _ = sp.band_fluxes(tables, z[:10], spec0).block_until_ready()
    _ = sp.chromatic_moments(tables, z[:10], spec0)[0].block_until_ready()

    t0 = time.perf_counter()
    spec = sp.sample_spectrum_params(params, z, lm, is_q, jax.random.key(1))
    flux = sp.band_fluxes(tables, z, spec).block_until_ready()
    bln, vdcr = sp.chromatic_moments(tables, z, spec)
    bln.block_until_ready()
    dt = time.perf_counter() - t0
    est_1m = dt * 10.0
    assert flux.shape == (n, len(TEST_BANDS))
    assert bln.shape == (n, 3)
    assert np.all(np.isfinite(flux)) and np.all(np.isfinite(bln))
    assert est_1m < 120.0, f"Projected 1M galaxy time {est_1m:.1f}s exceeds 120s"


def test_faint_blue_dwarf_halpha_and_line_ratios():
    """Faint z~0.33 blue dwarfs have DESI-consistent EW(Halpha), [OIII]/Halpha, and [NII]/Halpha."""
    params = sp.default_physical_sed_params()
    n = 5000
    z = jnp.full(n, 0.33)
    lm = jnp.full(n, 8.4)
    is_q = jnp.zeros(n, dtype=bool)
    spec = sp.sample_spectrum_params(params, z, lm, is_q, jax.random.key(42))

    b = sp._basis()
    k_ha = float(sp.calzetti_kriek_conroy_k(np.array([6563.0]), delta_uv=float(b["delta_uv"]), eb_bump=float(b["eb_bump"]))[0])
    lssfr = np.asarray(spec.log_ssfr)
    lz = np.asarray(spec.log_Z)
    av = np.asarray(spec.av)
    lsc = np.asarray(spec.line_scale)

    ew_ha = np.clip(48.0 * 10.0 ** (0.70 * (lssfr + 9.4)), 0.0, 800.0) * lsc * (10.0 ** (-0.4 * 0.5 * av * k_ha))
    ratios = sp.emission_line_ratios(lz, use_jax=False)
    assert 35.0 < float(np.median(ew_ha)) < 85.0, f"Median EW(Ha)={np.median(ew_ha):.1f} A out of DESI/COSMOS range"
    assert float(np.percentile(ew_ha, 90)) < 180.0, f"p90 EW(Ha)={np.percentile(ew_ha, 90):.1f} A too extreme"
    assert 0.60 < float(np.median(ratios[:, 5])) < 1.10, f"Median [OIII]5007/Ha={np.median(ratios[:,5]):.2f} out of DESI range"
    assert float(np.median(ratios[:, 7])) < 0.12, f"Median [NII]/Ha={np.median(ratios[:,7]):.3f} too high for logM=8.4"
