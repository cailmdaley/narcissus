"""Tests of the physical PSF's components and of the star moments simulated from it."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from scipy.special import j0

from narcissus.contracts import RenderMode
from narcissus.images.psf.physical import matern32_wavevectors
from narcissus.images.psf import (
    AtmosphereConfig,
    ChromaticConfig,
    DriftConfig,
    FreshSpatialConfig,
    JitterKernel,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    StarContaminationConfig,
    draw_star_moments,
    megacam_layout,
    simulate_star_moments,
    unweighted_moments,
)
from narcissus.images.psf.physical import (
    DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2,
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    binary_moments_from_latents,
    brighter_fatter_moments,
    ccd_pathologies_from_latents,
    chip_flatness_delta_t,
    chip_flatness_from_latents,
    draw_psf_latents,
    fresh_spatial_from_latents,
    instrument_drift_from_latents,
    jitter_from_latents,
    noll_zernikes,
    powerlaw_lam_eff,
    sed_beta_from_gi,
)

pytestmark = pytest.mark.decision("images_and_psf.psf_model")


def test_jitter_kernel_moments_and_calibration():
    pytest.importorskip("galsim")
    z = np.array([1.2, -0.7])
    jk = jitter_from_latents(z, sigma_aniso_arcsec=0.09, sigma_iso_arcsec=0.03)
    assert jk.qxx * jk.qyy - jk.qxy**2 > 0.0

    # Verify PhysicalPsfField convolution matches JitterKernel.moments in unweighted moment space
    # on a Nyquist-sampled seeing-sized PSF.
    site = SiteConfig(pixel_scale_arcsec=0.08, charge_diffusion_arcsec=0.25)
    cfg0 = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=site,
        jitter=JitterKernel(),
        stamp_size=65,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_jitter=False,
        include_diffusion=True,
        include_dcr=False,
    )
    cfgj = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=site,
        jitter=jk,
        stamp_size=65,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_jitter=True,
        include_diffusion=True,
        include_dcr=False,
    )
    st0 = PhysicalPsfField(cfg0).eval_with_switches(
        0.0, 0.0, exp_id=0, ccd_id=0, band="r", render_mode=RenderMode.CENTRED, method="auto"
    )
    stj = PhysicalPsfField(cfgj).eval_with_switches(
        0.0, 0.0, exp_id=0, ccd_id=0, band="r", render_mode=RenderMode.CENTRED, method="auto"
    )
    dm = unweighted_moments(stj.image, site.pixel_scale_arcsec) - unweighted_moments(
        st0.image, site.pixel_scale_arcsec
    )
    np.testing.assert_allclose(dm, jk.moments, atol=3e-4)

    # Verify default jitter amplitude bridges 0.0151 -> 0.0264 at MegaCam baseline T0 ~ 0.309 arcsec^2.
    z_ens = np.random.default_rng(0).normal(size=(4000, 2))
    jm = np.array(
        [
            jitter_from_latents(
                zi,
                sigma_aniso_arcsec=DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
                sigma_iso_arcsec=DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
            ).moments
            for zi in z_ens
        ]
    )
    t0 = 0.309
    e1 = jm[:, 1] / (t0 + jm[:, 0])
    e2 = jm[:, 2] / (t0 + jm[:, 0])
    jit_rms = float(np.sqrt(np.mean(e1**2 + e2**2) / 2.0))
    combined = float(np.sqrt(0.0151**2 + jit_rms**2))
    assert abs(combined - 0.0264) < 5e-4


def test_ccd_height_and_tilt_pathologies():
    layout, centers_as = megacam_layout(nx_ccd=2, ny_ccd=1)
    z_ccd = np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]])
    heights, tilts = ccd_pathologies_from_latents(
        z_ccd, centers_as, sigma_height_waves=0.12, sigma_tilt_waves=0.08
    )
    optics = OpticsConfig(
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
    )

    # Linear defocus gradient across CCD 0.
    uc0, vc0 = centers_as[0]
    hu = optics.ccd_half_size_arcsec[0]
    z_left = noll_zernikes(uc0 - hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    z_mid = noll_zernikes(uc0, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    z_right = noll_zernikes(uc0 + hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    assert np.isclose(z_mid[4], 0.12, atol=1e-12)
    assert np.isclose(z_right[4] - z_left[4], 0.16, atol=1e-12)

    # Discontinuous jump across the chip boundary between CCD 0 (right edge) and CCD 1 (left edge).
    uc1, vc1 = centers_as[1]
    z_edge0 = noll_zernikes(uc0 + hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    z_edge1 = noll_zernikes(uc1 - hu, vc1, optics=optics, ccd_id=1, include_optics=False, include_ccd=True)
    assert abs(z_edge0[4] - z_edge1[4]) > 0.2

    # Switching include_ccd=False zeros all per-CCD defocus, height, and tilt.
    z_off = noll_zernikes(uc0 + hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=False)
    np.testing.assert_allclose(z_off, 0.0, atol=1e-15)


def test_simulate_star_moments_component_switches_and_additivity():
    pytest.importorskip("galsim")
    layout, centers_as = megacam_layout(nx_ccd=2, ny_ccd=2)
    n_ccd = layout.n_ccd
    n_exp = 3
    stars_per_exp = 16
    n_stars = n_exp * stars_per_exp

    rng = np.random.default_rng(13)
    exp_idx = np.repeat(np.arange(n_exp), stars_per_exp)
    ccd = rng.integers(0, n_ccd, size=n_stars)
    x_px = rng.uniform(0.0, layout.ccd_shape_px[0], size=n_stars)
    y_px = rng.uniform(0.0, layout.ccd_shape_px[1], size=n_stars)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    snr = rng.uniform(60.0, 180.0, size=n_stars)

    latents = draw_psf_latents(jax.random.key(3), n_exp, n_stars, n_ccd=n_ccd)
    heights, tilts = ccd_pathologies_from_latents(
        latents["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.07
    )
    optics = OpticsConfig(
        night_state=(0.04, 0.05, -0.04),
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
    )
    atm = AtmosphereConfig(
        airmass=1.15,
        dimm_seeing_arcsec=0.65,
        mass_seeing_arcsec=0.32,
        exptime_s=60.0,
        screen_scale_m=0.5,
        max_screen_size_m=256.0,
        free_alt_km=(2.0, 8.0),
        free_cn2_m13=(0.5, 0.5),
        ground_alt_km=(0.05,),
        ground_weights=(1.0,),
    )

    trace = simulate_star_moments(
        exp_idx,
        ccd,
        uv[:, 0],
        uv[:, 1],
        snr,
        optics=optics,
        atmosphere=atm,
        latents=latents,
        n_photons=50_000,
        stamp_size=37,
    )
    for k in ("optics", "ccd_terms", "atmosphere", "jitter", "diffusion", "total", "component_sum", "measured"):
        assert trace[k].shape == (n_stars, 3)
        assert np.all(np.isfinite(trace[k]))

    # Exact trace identities.
    np.testing.assert_allclose(
        trace["component_sum"],
        trace["optics"] + trace["ccd_terms"] + trace["atmosphere"] + trace["jitter"] + trace["diffusion"],
        atol=1e-14,
    )
    np.testing.assert_allclose(trace["measured"] - trace["total"], trace["noise"], atol=1e-14)
    # Jitter is constant within each exposure.
    for e in range(n_exp):
        m = exp_idx == e
        np.testing.assert_allclose(
            trace["jitter"][m], np.broadcast_to(trace["jitter"][m][0], trace["jitter"][m].shape), atol=1e-15
        )

    # Moment additivity check: residual should be < 1.5% in T and < 0.005 in M_{1,2} / T.
    res = trace["additivity_residual"]
    t_tot = trace["total"][:, 0]
    assert float(np.sqrt(np.mean((res[:, 0] / t_tot) ** 2))) < 0.015
    assert float(np.sqrt(np.mean((res[:, 1] / t_tot) ** 2))) < 0.005
    assert float(np.sqrt(np.mean((res[:, 2] / t_tot) ** 2))) < 0.005

    # Component switches turn components cleanly to zero.
    trace_no_jit_ccd = simulate_star_moments(
        exp_idx[:8],
        ccd[:8],
        uv[:8, 0],
        uv[:8, 1],
        snr[:8],
        optics=optics,
        atmosphere=atm,
        latents={
            "jitter": latents["jitter"][:1],
            "noise": latents["noise"][:8],
            "atmosphere_seeds": latents["atmosphere_seeds"][:1],
        },
        include_atmosphere=False,
        include_ccd=False,
        include_jitter=False,
        include_diffusion=False,
        stamp_size=37,
    )
    np.testing.assert_allclose(trace_no_jit_ccd["ccd_terms"], 0.0, atol=1e-15)
    np.testing.assert_allclose(trace_no_jit_ccd["jitter"], 0.0, atol=1e-15)
    np.testing.assert_allclose(trace_no_jit_ccd["diffusion"], 0.0, atol=1e-15)
    np.testing.assert_allclose(trace_no_jit_ccd["additivity_residual"], 0.0, atol=1e-12)


@pytest.mark.parametrize("config", [DriftConfig(), DriftConfig(w_fast=0.2, tau_fast_s=600.0, w_slow=0.7, tau_slow_s=20_000.0, w_fresh=0.1)])
def test_instrument_drift_has_its_autocorrelation(config):
    """Unit variance, and two decaying exponentials between any two exposures, however unevenly spaced."""
    times = np.array([0.0, 180.0, 700.0, 5400.0, 30_000.0, 86_400.0])
    n = 200_000
    states = instrument_drift_from_latents(np.random.default_rng(100).normal(size=(times.size, 3, n)), times, config=config)
    lag = np.abs(times[:, None] - times)
    expected = config.w_fast * np.exp(-lag / config.tau_fast_s) + config.w_slow * np.exp(-lag / config.tau_slow_s) + config.w_fresh * (lag == 0)
    np.testing.assert_allclose(states @ states.T / n, expected, atol=5 * np.sqrt(2 / n))


def test_chip_non_flatness_additive_4612px_pattern():
    pytest.importorskip("galsim")
    layout, centers_as = megacam_layout(nx_ccd=1, ny_ccd=1)
    amps, phases = chip_flatness_from_latents(
        np.array([0.0]), [0], amp_arcsec2=DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2
    )
    optics = OpticsConfig(
        ccd_centers_arcsec=centers_as,
        ccd_flatness_amp_arcsec2=amps,
        ccd_flatness_phase=phases,
    )
    hv = optics.ccd_half_size_arcsec[1]
    vs = np.linspace(-hv, hv, 200)
    dts = np.array([chip_flatness_delta_t(float(v), optics=optics, ccd_id=0) for v in vs])
    assert dts.min() >= -1e-12
    # Peak-to-trough depth is ~0.0015 arcsec^2 (0.5% of T ~ 0.30 arcsec^2).
    assert abs((dts.max() - dts.min()) - DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2) < 2e-4

    # Verify additive in arcsec^2 in PhysicalPsfField across two different seeing levels.
    v_peak = float(vs[int(np.argmax(dts))])
    v_trough = float(vs[int(np.argmin(dts))])
    diffs = []
    for sig_see in (0.28, 0.42):
        site = SiteConfig(charge_diffusion_arcsec=sig_see)
        cfg = PhysicalPsfConfig(
            ra0_deg=150.0,
            dec0_deg=30.0,
            site=site,
            optics=optics,
            stamp_size=45,
            include_atmosphere=False,
            include_optics=False,
            include_ccd=False,
            include_chip_flatness=True,
            include_jitter=False,
            include_diffusion=True,
            include_dcr=False,
        )
        f = PhysicalPsfField(cfg)
        m_hi = unweighted_moments(
            f.eval_with_switches(0.0, v_peak, exp_id=0, ccd_id=0, band="r", method="auto").image,
            site.pixel_scale_arcsec,
        )
        m_lo = unweighted_moments(
            f.eval_with_switches(0.0, v_trough, exp_id=0, ccd_id=0, band="r", method="auto").image,
            site.pixel_scale_arcsec,
        )
        diffs.append(m_hi[0] - m_lo[0])
    np.testing.assert_allclose(diffs[0], DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2, atol=2e-4)
    np.testing.assert_allclose(diffs[0], diffs[1], atol=1e-4)


def test_sub_unity_seeing_scaling_and_fresh_spatial_independence():
    pytest.importorskip("galsim")
    # 1. Fixed optical pattern scales as T^-0.80 (within Calum's [-0.86, -0.72]) with astig_mult_shear=0.008.
    optics = OpticsConfig(night_state=(0.05, 0.06, -0.04), astig_mult_shear=0.008)
    ts, es = [], []
    for sig_see in (0.28, 0.36, 0.48):
        site = SiteConfig(charge_diffusion_arcsec=sig_see)
        cfg = PhysicalPsfConfig(
            ra0_deg=150.0,
            dec0_deg=30.0,
            site=site,
            optics=optics,
            stamp_size=49,
            include_atmosphere=False,
            include_optics=True,
            include_ccd=False,
            include_jitter=False,
            include_diffusion=True,
            include_dcr=False,
        )
        st = PhysicalPsfField(cfg).eval_with_switches(
            1200.0, 600.0, exp_id=0, ccd_id=0, band="r", method="auto"
        )
        m = unweighted_moments(st.image, site.pixel_scale_arcsec)
        ts.append(m[0])
        es.append(np.hypot(m[1], m[2]) / m[0])
    slope = float(np.polyfit(np.log(ts), np.log(es), 1)[0])
    assert -0.86 <= slope <= -0.72

    # 2. Seeing-independent fresh per-exposure spatial field keeps ellipticity RMS fixed across seeing.
    rng = np.random.default_rng(7)
    z_f = rng.normal(size=(20, 3, 24))
    u = rng.uniform(-15.0, 15.0, size=20 * 50)
    v = rng.uniform(-15.0, 15.0, size=20 * 50)
    exp = np.repeat(np.arange(20), 50)
    fresh = fresh_spatial_from_latents(z_f, u, v, exp, config=FreshSpatialConfig(e_rms=0.006))
    rms_e = float(np.sqrt(0.5 * (fresh[:, 1].var() + fresh[:, 2].var())))
    assert abs(rms_e - 0.006) < 0.0015


def test_chromatic_lambda_minus_073_and_focal_plane_wedge():
    pytest.importorskip("galsim")
    site = SiteConfig(charge_diffusion_arcsec=0.32)
    chrom_cfg = ChromaticConfig(size_alpha=-0.73, focal_plane_slope=(0.25, -0.15))
    optics = OpticsConfig()
    gis = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
    lams = np.array(
        [powerlaw_lam_eff(float(sed_beta_from_gi(g)), band_nm=site.band_nm, lam0_nm=site.lam0_nm) for g in gis]
    )

    # Check PhysicalPsfField stamps at focal-plane center and +u edge.
    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=site,
        optics=optics,
        chromatic=chrom_cfg,
        stamp_size=49,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_jitter=False,
        include_chromatic=True,
        include_diffusion=True,
        include_dcr=False,
    )
    field = PhysicalPsfField(cfg)
    for u_as, expected_alpha in ((0.0, -0.73), (optics.field_radius_arcsec, -0.73 + 0.25)):
        ts = []
        for g in gis:
            st = field.eval_with_switches(
                float(u_as), 0.0, exp_id=0, ccd_id=0, band="r", color=float(g), method="auto"
            )
            ts.append(unweighted_moments(st.image, site.pixel_scale_arcsec)[0])
        measured_alpha = float(np.polyfit(np.log(lams / site.lam0_nm), np.log(ts), 1)[0])
        assert abs(measured_alpha - expected_alpha) < 0.05


def test_binaries_and_brighter_fatter_contaminate_measured_not_truth():
    pytest.importorskip("galsim")
    # Exact binary second-moment check for q=1, sep=0.3" along x (pa=0): dT = 0.25 * 0.09 = 0.0225.
    u_bin = np.array([[0.01, 1.0, 1.0, 0.0], [0.99, 1.0, 1.0, 0.0]])
    cfg = StarContaminationConfig(
        binary_fraction=0.1, binary_sep_range_arcsec=(0.1, 0.3), binary_flux_ratio_range=(0.2, 1.0)
    )
    bm, is_bin = binary_moments_from_latents(u_bin, config=cfg)
    assert bool(is_bin[0]) and not bool(is_bin[1])
    np.testing.assert_allclose(bm[0], [0.0225, 0.01125, 0.0], atol=1e-12)
    np.testing.assert_allclose(bm[1], [0.0, 0.0, 0.0], atol=1e-12)

    bf = brighter_fatter_moments(np.array([50.0, 250.0]), config=cfg)
    assert bf[1, 0] > bf[0, 0] > 0.0
    assert np.isclose(bf[1, 0], cfg.bf_t_at_ref_arcsec2, atol=1e-12)

    # In simulate_star_moments, binaries and BF enter measured but NOT total.
    layout, centers_as = megacam_layout(nx_ccd=1, ny_ccd=1)
    n_stars = 20
    latents = draw_psf_latents(jax.random.key(5), 1, n_stars, n_ccd=1)
    trace = simulate_star_moments(
        np.zeros(n_stars, dtype=np.int64),
        np.zeros(n_stars, dtype=np.int64),
        np.linspace(-2.0, 2.0, n_stars),
        np.linspace(-4.0, 4.0, n_stars),
        np.linspace(50.0, 260.0, n_stars),
        optics=OpticsConfig(ccd_centers_arcsec=centers_as),
        atmosphere=AtmosphereConfig(),
        latents=latents,
        include_atmosphere=False,
        include_optics=True,
        include_ccd=False,
        include_jitter=False,
        include_binaries=True,
        include_brighter_fatter=True,
        contamination_config=StarContaminationConfig(binary_fraction=0.25),
        stamp_size=33,
    )
    assert int(trace["is_binary"].sum()) >= 1
    np.testing.assert_allclose(
        trace["measured"] - trace["total"],
        trace["noise"] + trace["binary_contamination"] + trace["brighter_fatter"],
        atol=1e-14,
    )


def test_low_variance_shear_and_dilation_sign():
    pytest.importorskip("galsim")
    atm = AtmosphereConfig(
        exptime_s=20.0,
        screen_scale_m=0.5,
        max_screen_size_m=256.0,
        kcrit=0.2,
        free_alt_km=(2.0,),
        free_cn2_m13=(1.0,),
        ground_alt_km=(0.05,),
        ground_weights=(1.0,),
    )
    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        atmosphere=atm,
        optics=OpticsConfig(),
        stamp_size=37,
        n_photons=40_000,
        include_atmosphere=True,
        include_optics=False,
        include_ccd=False,
        include_jitter=False,
        include_diffusion=True,
        include_dcr=False,
    )
    f = PhysicalPsfField(cfg)
    m0 = f.eval_moments_low_variance(0.0, 0.0, exp_id=0, ccd_id=0, band="r", seed_key=(1, 0, 0))
    m_sh = f.eval_moments_low_variance(
        0.0, 0.0, exp_id=0, ccd_id=0, band="r", extra_shear=(0.04, -0.03), extra_dilation=1.10, seed_key=(1, 0, 0)
    )
    # Dilation by 1.10 increases T by ~1.21x; in unweighted moments M1 = (Qxx - Qyy)/2 and M2 = Qxy,
    # M1/T = 0.5*(Qxx - Qyy)/(Qxx + Qyy) = g1 and M2/T = Qxy/(Qxx + Qyy) = g2 for small shear.
    assert abs(m_sh[0] / m0[0] - 1.21) < 0.04
    de1 = m_sh[1] / m_sh[0] - m0[1] / m0[0]
    de2 = m_sh[2] / m_sh[0] - m0[2] / m0[0]
    assert abs(de1 - 0.04) < 0.008
    assert abs(de2 - (-0.03)) < 0.008


def test_fresh_spatial_isotropic_matern_and_sky_floor_spectrum():
    """Calibrated FreshSpatialConfig reproduces the UNIONS per-CCD degree 0-2 residual spectrum."""
    layout, _ = megacam_layout(nx_ccd=9, ny_ccd=4)
    n_ccd = layout.n_ccd
    rng = np.random.default_rng(7)
    n_per = 80
    n_exp = 6
    cc = np.repeat(np.arange(n_ccd), n_per)
    uv = layout.pixel_to_uv(
        cc,
        rng.uniform(0.0, layout.ccd_shape_px[0], size=n_ccd * n_per),
        rng.uniform(0.0, layout.ccd_shape_px[1], size=n_ccd * n_per),
    )
    u, v = uv[:, 0], uv[:, 1]
    u_all = np.tile(u, n_exp)
    v_all = np.tile(v, n_exp)
    exp_all = np.repeat(np.arange(n_exp), len(u))

    cfg = FreshSpatialConfig()
    z = rng.normal(size=(n_exp, 3, cfg.n_modes))
    fresh = fresh_spatial_from_latents(z, u_all, v_all, exp_all, config=cfg)

    # Stationary point variance matches e_rms^2.
    rms_e = float(np.sqrt(0.5 * (fresh[:, 1].var() + fresh[:, 2].var())))
    assert abs(rms_e - cfg.e_rms) / cfg.e_rms < 0.20

    # After leave-one-CCD-out degree-6 focal-plane subtraction, deg 0/1/2 variance sums to ~35-55e-6
    # with monotonically decreasing power across degrees 0 > 1 > 2.
    su, sv = float(np.abs(u).max()), float(np.abs(v).max())
    a_poly = np.stack([(u / su) ** i * (v / sv) ** j for i in range(7) for j in range(7 - i)], axis=1)
    gram = a_poly.T @ a_poly + 1e-10 * np.eye(a_poly.shape[1])
    fe = fresh[:, 1:3].reshape(n_exp, len(u), 2)
    deg = np.array([0, 1, 1, 2, 2, 2])
    rb = np.zeros((n_exp, n_ccd, 6, 2))
    for c in range(n_ccd):
        mc = cc == c
        at = a_poly[mc]
        go_inv = np.linalg.inv(gram - at.T @ at)
        um, uh = 0.5 * (u[mc].min() + u[mc].max()), 0.5 * (u[mc].max() - u[mc].min())
        vm, vh = 0.5 * (v[mc].min() + v[mc].max()), 0.5 * (v[mc].max() - v[mc].min())
        x, y = (u[mc] - um) / uh, (v[mc] - vm) / vh
        p_mat = np.stack(
            [
                np.ones_like(x),
                np.sqrt(3.0) * x,
                np.sqrt(3.0) * y,
                np.sqrt(5.0) * (3.0 * x * x - 1.0) / 2.0,
                3.0 * x * y,
                np.sqrt(5.0) * (3.0 * y * y - 1.0) / 2.0,
            ],
            axis=1,
        )
        p_inv = np.linalg.solve(p_mat.T @ p_mat + 1e-12 * np.eye(6), p_mat.T)
        for e in range(n_exp):
            ft = fe[e, mc]
            beta = go_inv @ (a_poly.T @ fe[e] - at.T @ ft)
            rb[e, c] = p_inv @ (ft - at @ beta)
    v_deg = np.array([float(np.mean(np.sum(rb[:, :, deg == g, :] ** 2, axis=(2, 3)))) * 1e6 for g in range(3)])
    assert 30.0 < float(v_deg.sum()) < 60.0
    assert v_deg[0] > v_deg[1] > v_deg[2] > 2.0


def test_unweighted_moments_give_reduced_shear_not_distortion():
    """Verify M_k / T = g / (1 + |g|^2) matches HSM reduced shear g, not distortion 2g."""
    galsim = pytest.importorskip("galsim")
    g1_in, g2_in = 0.04, -0.03
    g2_norm = g1_in**2 + g2_in**2
    expected_m_over_t = np.array([g1_in, g2_in]) / (1.0 + g2_norm)

    # 1. GalSim sheared Gaussian compared directly against HSM observed_shape.g1/g2 and e1/e2.
    scale = 0.187
    im = galsim.Gaussian(sigma=0.35).shear(g1=g1_in, g2=g2_in).drawImage(
        nx=41, ny=41, scale=scale, method="no_pixel"
    )
    moments = unweighted_moments(im.array, scale)
    e = moments[1:] / moments[0]
    hsm = galsim.hsm.FindAdaptiveMom(im)
    np.testing.assert_allclose(e, expected_m_over_t, atol=1e-5)
    np.testing.assert_allclose(e, [hsm.observed_shape.g1, hsm.observed_shape.g2], atol=2e-4)
    np.testing.assert_allclose(2.0 * e, [hsm.observed_shape.e1, hsm.observed_shape.e2], atol=1e-5)

    # 2. simulate_star_moments injects reduced-shear noise sigma(M_k / T) = 1 / snr.
    n_stars = 200
    latents = draw_psf_latents(jax.random.key(19), 1, n_stars, n_ccd=1)
    snr = np.full(n_stars, 100.0, dtype=np.float64)
    trace = simulate_star_moments(
        np.zeros(n_stars, dtype=np.int64),
        np.zeros(n_stars, dtype=np.int64),
        np.zeros(n_stars, dtype=np.float64),
        np.zeros(n_stars, dtype=np.float64),
        snr,
        optics=OpticsConfig(),
        atmosphere=AtmosphereConfig(),
        latents=latents,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_chip_flatness=False,
        include_jitter=False,
        include_diffusion=True,
        stamp_size=33,
    )
    sig_g = trace["noise_sigma"][:, 1:] / trace["total"][:, 0:1]
    np.testing.assert_allclose(sig_g, np.broadcast_to(1.0 / snr[:, None], (n_stars, 2)), atol=1e-12)


def test_draw_star_moments_splits_held_out_stars_and_repeats():
    """A key gives one set of conditions and stars, with the noise only in `measured`."""
    pytest.importorskip("galsim")
    a, b = (
        draw_star_moments(
            jax.random.key(4), n_exp=1, nx_ccd=2, ny_ccd=1, test_per_ccd=5, n_photons=2_000, max_screen_size_m=64.0
        )
        for _ in range(2)
    )
    n_train = a["conditions"]["train_per_ccd"]
    assert 55 <= n_train <= 120
    assert len(a["train"]["ccd"]) == 2 * n_train and len(a["test"]["ccd"]) == 2 * 5
    np.testing.assert_allclose(a["test"]["measured"] - a["test"]["total"], a["test"]["noise"], atol=1e-14)
    np.testing.assert_array_equal(a["test"]["total"], b["test"]["total"])


def test_fresh_field_correlation_length_is_matern_three_halves():
    """Wavevectors drawn for a length L give the correlation `(1 + x) exp(-x)`, `x = sqrt(3) r / L`, and scale as 1 / L."""
    rad, ang = matern32_wavevectors(4000, 4.0)
    r = np.array([0.5, 2.0, 4.0, 8.0])
    measured = [np.mean(j0(rad * x)) for x in r]
    x = np.sqrt(3.0) * r / 4.0
    np.testing.assert_allclose(measured, (1 + x) * np.exp(-x), atol=3e-3)
    np.testing.assert_allclose(matern32_wavevectors(4000, 8.0)[0], rad / 2, rtol=1e-12)
