"""Unit, physics-parity, and autodiff tests for `narcissus.fullshape.mocks`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.fullshape import mocks

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)


def _lin_pk_grid(cosmo: theory.Cosmology = COSMO):
    k = jnp.geomspace(1e-4, 10.0, 256)
    pk0 = theory.linear_matter_power(cosmo, k, jnp.asarray(0.0))
    return k, pk0


def test_growth_rate_and_fsigma8():
    z = 0.7
    f = float(mocks.growth_rate(COSMO, z))
    fs8 = float(mocks.fsigma8(COSMO, z))
    # Approximate LCDM f(z) ~ Omega_m(z)^0.55
    om_z = COSMO.omega_m * (1 + z) ** 3 / (COSMO.omega_m * (1 + z) ** 3 + (1 - COSMO.omega_m))
    assert abs(f - om_z**0.55) < 0.01
    bg = nbody.background(COSMO)
    d1_z = float(bg.at(bg.d1, jnp.asarray(1.0 / (1.0 + z))))
    np.testing.assert_allclose(fs8, f * d1_z * COSMO.sigma_8, rtol=1e-10)


def test_tidal_tensor_plane_wave():
    """Single plane wave along x has s_xx = 2/3 delta, s_yy = s_zz = -1/3 delta -> s^2 = 2/3 delta^2."""
    n, box = 16, 100.0
    g = np.arange(n) * box / n
    xx, _, _ = np.meshgrid(g, g, g, indexing="ij")
    k = 2.0 * np.pi * 2 / box
    delta = jnp.asarray(0.2 * np.cos(k * xx))
    s2 = mocks.tidal_tensor_s2(delta, box)
    np.testing.assert_allclose(s2, (2.0 / 3.0) * delta**2, atol=1e-12)


def test_apply_rsd_distant_observer_matches_plane_parallel():
    pos = jnp.asarray([[10.0, -5.0, 20.0], [30.0, 40.0, 50.0]])
    disp = jnp.asarray([[1.5, -2.0, 3.0], [-0.5, 1.0, -4.0]])
    s_z = mocks.apply_rsd(pos, disp, los="z")
    s_rad = mocks.apply_rsd(pos, disp, los="radial", observer=(0.0, 0.0, -1e9))
    np.testing.assert_allclose(s_rad, s_z, atol=1e-6)


@pytest.mark.parametrize("model", ["za", "2lpt", "pm"])
def test_box_particles_kaiser_multipoles_linear_regime(model):
    """In the small-amplitude linear regime, ZA/2LPT/PM + Lagrangian bias reproduce exact Kaiser P_0, P_2, P_4."""
    n, box = 48, 2000.0
    z = 0.5
    b1 = 1.6
    k, pk0 = _lin_pk_grid()
    # Small amplitude suppresses nonlinearities so Kaiser is exact on large scales.
    scale = 1e-2
    latents = jax.random.normal(jax.random.key(11), (n, n, n))
    delta0 = scale * nbody.linear_field(latents, box, k, pk0)

    pf = mocks.box_particles(COSMO, delta0, box_size=box, z=z, model=model, n_steps=4, mesh_factor=2)
    w = mocks.lagrangian_bias_weights(pf.delta_lag, b1=b1, positive_mode="none")
    pos_rsd = mocks.apply_rsd(pf.pos, pf.rsd_disp, los="z", box_size=box)
    delta_s = mocks.paint_cic(pos_rsd, box, n, weights=w)

    # Exact realization-matched linear Kaiser field: delta_K(k) = (b1 + f mu^2) D1 delta0(k).
    bg = nbody.background(COSMO)
    d1 = float(bg.at(bg.d1, jnp.asarray(1.0 / (1.0 + z))))
    f = float(mocks.growth_rate(COSMO, z))
    kx, ky, kz = nbody._wavevectors(n, box, delta0.dtype)
    k2 = kx**2 + ky**2 + kz**2
    mu2 = jnp.where(k2 > 0, (kz * kz) / jnp.where(k2 > 0, k2, 1.0), 0.0)
    delta_kaiser = jnp.fft.irfftn((b1 + f * mu2) * d1 * jnp.fft.rfftn(delta0), s=delta0.shape)

    # Stay well below k_Nyq = pi * n / box = 0.075 Mpc^-1 so CIC lattice finite-difference
    # suppression O((k * cell)^2 / 6) is < 3%.
    k_edges = np.linspace(0.004, 0.016, 4)
    _, pk_s, _ = mocks.measure_pk_multipoles(delta_s, box, k_edges, los="z", ells=(0, 2, 4), compensate_cic=False)
    _, pk_kaiser, _ = mocks.measure_pk_multipoles(delta_kaiser, box, k_edges, los="z", ells=(0, 2, 4), compensate_cic=False)

    np.testing.assert_allclose(pk_s[0], pk_kaiser[0], rtol=0.05)
    np.testing.assert_allclose(pk_s[1], pk_kaiser[1], rtol=0.08)
    np.testing.assert_allclose(pk_s[2], pk_kaiser[2], rtol=0.10, atol=0.06 * float(np.mean(pk_kaiser[0])))


def test_lognormal_za_fields_kaiser_and_positive():
    n, box = 32, 1500.0
    z = 0.5
    k, pk0 = _lin_pk_grid()
    latents = jax.random.normal(jax.random.key(12), (n, n, n))
    gf = mocks.lognormal_za_fields(COSMO, latents, k, pk0, box_size=box, z=z, exact_pk_transform=True)
    assert float(jnp.min(1.0 + gf.delta)) > 0.0
    assert abs(float(jnp.mean(gf.delta))) < 0.05
    # Verify ZA velocity has physical magnitude (~few hundred km/s)
    v_rms = float(jnp.sqrt(jnp.mean(jnp.sum(gf.vel**2, axis=-1))))
    assert 50.0 < v_rms < 2000.0

    # Reverse-mode gradients through exact_pk_transform must be finite even at kk == 0 / clamped modes.
    g_pk = jax.grad(
        lambda p: jnp.sum(
            mocks.lognormal_za_fields(COSMO, latents, k, p, box_size=box, z=z, exact_pk_transform=True).delta ** 2
        )
    )(pk0)
    assert bool(jnp.all(jnp.isfinite(g_pk))) and float(jnp.max(jnp.abs(g_pk))) > 0.0


def test_kaiser_photoz_smearing_and_outlier_dilution():
    """Verify Kaiser multipoles under sigma_NMAD = 0.01 and f_cat = 0.02 photo-z damping."""
    k = jnp.linspace(0.01, 0.25, 25)
    pk_lin = theory.linear_matter_power(COSMO, k, jnp.asarray(0.8))
    b1, f = 1.8, float(mocks.growth_rate(COSMO, 0.8))

    # Spec-z analytic check: P0 = (b^2 + 2/3 b f + 1/5 f^2) P_lin, P2 = (4/3 b f + 4/7 f^2) P_lin
    p_spec = mocks.kaiser_pk_multipoles(k, pk_lin, b1, f, ells=(0, 2, 4))
    np.testing.assert_allclose(p_spec[0], (b1**2 + 2.0 / 3.0 * b1 * f + 0.2 * f**2) * pk_lin, rtol=1e-10)
    np.testing.assert_allclose(p_spec[1], (4.0 / 3.0 * b1 * f + 4.0 / 7.0 * f**2) * pk_lin, rtol=1e-10)
    np.testing.assert_allclose(p_spec[2], (8.0 / 35.0 * f**2) * pk_lin, rtol=1e-10)

    # High-z sigma_NMAD = 0.01 + f_cat = 0.02 regime: strong k_par damping makes P_2 negative at high k!
    sig_chi = mocks.photoz_comoving_sigma(COSMO, 0.8, 0.01)
    sig_cat_chi = mocks.photoz_comoving_sigma(COSMO, 0.8, 0.15)
    p_pz = mocks.kaiser_pk_multipoles(
        k, pk_lin, b1, f, ells=(0, 2), sigma_z_chi=sig_chi, f_cat=0.02, sigma_cat_chi=sig_cat_chi
    )
    assert float(p_pz[0, -1]) < float(p_spec[0, -1])
    assert float(p_pz[1, -1]) < 0.0  # strong radial smearing flips quadrupole negative

    # Exact autodiff w.r.t. sigma_z_chi and f_cat
    loss = lambda sc, fc: jnp.sum(
        mocks.kaiser_pk_multipoles(k, pk_lin, b1, f, ells=(0, 2), sigma_z_chi=sc, f_cat=fc, sigma_cat_chi=sig_cat_chi)
    )
    g_sc, g_fc = jax.grad(loss, argnums=(0, 1))(sig_chi, 0.02)
    eps = 1e-5
    np.testing.assert_allclose(g_sc, (loss(sig_chi + eps, 0.02) - loss(sig_chi - eps, 0.02)) / (2 * eps), rtol=1e-5)
    np.testing.assert_allclose(g_fc, (loss(sig_chi, 0.02 + eps) - loss(sig_chi, 0.02 - eps)) / (2 * eps), rtol=1e-5)


def test_measure_xi_multipoles_quadrupole_sign():
    """On linear scales, Kaiser RSD produces positive xi_0 and negative xi_2."""
    n, box = 32, 800.0
    k, pk0 = _lin_pk_grid()
    latents = jax.random.normal(jax.random.key(21), (n, n, n))
    delta0 = nbody.linear_field(latents, box, k, pk0)
    pf = mocks.box_particles(COSMO, delta0, box_size=box, z=0.5, model="2lpt")
    pos_rsd = mocks.apply_rsd(pf.pos, pf.rsd_disp, los="z", box_size=box)
    delta_s = mocks.paint_cic(pos_rsd, box, n)

    s_edges = np.linspace(25.0, 125.0, 5)
    s_eff, xi_ells, n_pairs = mocks.measure_xi_multipoles(delta_s, box, s_edges, los="z", ells=(0, 2))
    assert np.all(np.asarray(n_pairs) > 0)
    assert np.all(np.isfinite(np.asarray(s_eff)))
    assert float(xi_ells[0, 0]) > 0.0
    assert float(xi_ells[1, 0]) < 0.0


def test_hod_counts_and_gradients():
    logm = jnp.linspace(11.5, 14.5, 16)
    hod = mocks.HODParams(log_m_min=12.5, sigma_log_m=0.25, log_m0=12.5, log_m1=13.7, alpha=1.1)
    n_cen, n_sat, n_tot = mocks.hod_expected_counts(logm, hod)
    assert float(n_cen[0]) < 0.01 and float(n_cen[-1]) > 0.99
    assert float(n_sat[-1]) > float(n_sat[0]) >= 0.0
    np.testing.assert_allclose(n_tot, n_cen + n_sat, rtol=1e-12)

    # Differentiable HOD sampling gradient check w.r.t. all 5 HOD parameters
    halo_pos = jax.random.uniform(jax.random.key(30), (16, 3), maxval=100.0)
    halo_vel = jax.random.normal(jax.random.key(31), (16, 3)) * 200.0
    w_proj = jax.random.normal(jax.random.key(32), (16 * 5,))

    def loss(h_params):
        _, _, w, _ = mocks.sample_hod_galaxies(
            halo_pos, halo_vel, logm, h_params, key=jax.random.key(33), max_sat_per_halo=4
        )
        return jnp.sum(w * w_proj)

    grads = jax.grad(loss)(hod)
    eps = 1e-5
    for field in hod._fields:
        val = getattr(hod, field)
        h_p = hod._replace(**{field: val + eps})
        h_m = hod._replace(**{field: val - eps})
        fd = (loss(h_p) - loss(h_m)) / (2 * eps)
        np.testing.assert_allclose(getattr(grads, field), fd, rtol=1e-4)


def test_survey_realism_mask_nz_photoz_fiber_collisions():
    key = jax.random.key(40)
    n_obj = 300
    ra = jax.random.uniform(key, (n_obj,), minval=10.0, maxval=20.0)
    dec = jax.random.uniform(jax.random.key(41), (n_obj,), minval=-5.0, maxval=5.0)
    z_rsd = jax.random.uniform(jax.random.key(42), (n_obj,), minval=0.2, maxval=1.0)

    # Angular mask (HEALPix + RA/Dec box)
    nside = 16
    mask_map = jnp.ones(12 * nside**2)
    w_ang = mocks.apply_angular_mask(ra, dec, mask_map=mask_map, ra_bounds=(12.0, 18.0), dec_bounds=(-3.0, 3.0))
    inside = (ra >= 12.0) & (ra <= 18.0) & (dec >= -3.0) & (dec <= 3.0)
    np.testing.assert_allclose(w_ang, inside.astype(jnp.float64), atol=1e-12)

    # Radial selection + FKP
    z_grid = jnp.linspace(0.0, 1.5, 50)
    nz_grid = 5e-4 * jnp.exp(-0.5 * ((z_grid - 0.6) / 0.25) ** 2)
    sel_p, w_fkp = mocks.apply_radial_selection(z_rsd, z_grid, nz_grid, p0_fkp=1e4)
    assert float(jnp.min(sel_p)) >= 0.0 and float(jnp.max(sel_p)) <= 1.0
    assert float(jnp.min(w_fkp)) > 0.0 and float(jnp.max(w_fkp)) <= 1.0

    # Photo-z scatter (sigma_NMAD = 0.01, f_cat = 0.02)
    z_obs = mocks.apply_photoz_scatter(z_rsd, 0.01, key=jax.random.key(43), f_cat=0.02, sigma_cat=0.15)
    nmad = 1.4826 * float(jnp.median(jnp.abs(z_obs - z_rsd) / (1.0 + z_rsd)))
    assert 0.005 < nmad < 0.02

    # Discrete fiber collisions conserve total NN weight = N
    w_fc, alive = mocks.apply_fiber_collisions(ra, dec, theta_fc_deg=0.5, p_fc=1.0, key=jax.random.key(44), differentiable=False)
    assert int(jnp.sum(alive)) < n_obj  # with 0.5 deg radius in 10x10 deg patch, collisions must occur
    np.testing.assert_allclose(float(jnp.sum(w_fc)), float(n_obj), rtol=1e-12)

    # Differentiable fiber collision weight
    w_fc_diff, mask_diff = mocks.apply_fiber_collisions(ra[:64], dec[:64], theta_fc_deg=0.5, p_fc=0.8, differentiable=True)
    assert bool(jnp.all(mask_diff))
    assert float(jnp.min(w_fc_diff)) > 0.0 and float(jnp.max(w_fc_diff)) <= 1.0


@pytest.mark.parametrize("model", ["za", "2lpt", "pm"])
def test_lightcone_particles_and_catalog(model):
    n, box = 16, 400.0
    k, pk0 = _lin_pk_grid()
    latents = jax.random.normal(jax.random.key(50), (n, n, n))
    delta0 = nbody.linear_field(latents, box, k, pk0)

    lc = mocks.lightcone_particles(
        COSMO,
        delta0,
        box_size=box,
        z_min=0.05,
        z_max=0.15,
        model=model,
        margin=40.0,
        n_steps=2,
        mesh_factor=1,
    )
    in_c = np.asarray(lc.in_cone, dtype=bool)
    assert np.sum(in_c) > 100
    bg = nbody.background(COSMO)
    chi_check = bg.at(bg.chi, 1.0 / (1.0 + lc.z_cosmo[in_c]))
    np.testing.assert_allclose(lc.chi_cosmo[in_c], chi_check, rtol=1e-4)
    chi_rsd_check = bg.at(bg.chi, 1.0 / (1.0 + lc.z_rsd[in_c]))
    np.testing.assert_allclose(lc.chi_rsd[in_c], chi_rsd_check, rtol=1e-4)

    cat = mocks.extract_lightcone_catalog(
        lc,
        COSMO,
        key=jax.random.key(51),
        b1=1.5,
        ra_bounds=(0.0, 180.0),
        dec_bounds=(-45.0, 45.0),
        sigma_z=0.01,
        f_cat=0.02,
        theta_fc_deg=0.05,
        n_target_per_particle=0.5,
    )
    assert cat.pos_rsd.shape[0] > 10
    assert float(jnp.min(cat.ra)) >= 0.0 and float(jnp.max(cat.ra)) <= 180.0
    assert float(jnp.min(cat.dec)) >= -45.0 and float(jnp.max(cat.dec)) <= 45.0


@pytest.mark.parametrize("model", ["za", "2lpt", "pm"])
def test_autodiff_periodic_box_to_pk_and_xi(model):
    """Exact reverse-mode gradients through box_particles -> RSD -> CIC -> P_ell & xi_ell."""
    n, box = 16, 300.0
    k, pk0 = _lin_pk_grid()
    latents = jax.random.normal(jax.random.key(60), (n, n, n))
    k_edges = np.linspace(0.02, 0.12, 4)
    s_edges = np.linspace(20.0, 80.0, 4)
    w_pk = jax.random.normal(jax.random.key(61), (2, 3))
    w_xi = jax.random.normal(jax.random.key(62), (2, 3))
    fog_key = jax.random.key(63)

    def loss(lat, om, b1, sig_fog):
        cosmo = theory.Cosmology(omega_m=om, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)
        d0 = nbody.linear_field(lat, box, k, pk0)
        pf = mocks.box_particles(cosmo, d0, box_size=box, z=0.5, model=model, n_steps=2, mesh_factor=1)
        w = mocks.lagrangian_bias_weights(pf.delta_lag, b1=b1, positive_mode="softplus")
        s = mocks.apply_rsd(pf.pos, pf.rsd_disp, los="z", box_size=box, sigma_fog=sig_fog, key=fog_key)
        delta_s = mocks.paint_cic(s, box, n, weights=w)
        _, pk_ells, _ = mocks.measure_pk_multipoles(delta_s, box, k_edges, ells=(0, 2))
        _, xi_ells, _ = mocks.measure_xi_multipoles(delta_s, box, s_edges, ells=(0, 2))
        return jnp.sum(w_pk * pk_ells) + 1e4 * jnp.sum(w_xi * xi_ells)

    args = (latents, 0.31, 1.5, 2.0)
    g_lat, g_om, g_b1, g_fog = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    d_lat = jax.random.normal(jax.random.key(64), latents.shape)
    eps = 1e-5

    fd_lat = (loss(latents + eps * d_lat, 0.31, 1.5, 2.0) - loss(latents - eps * d_lat, 0.31, 1.5, 2.0)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, d_lat), fd_lat, rtol=1e-3)

    fd_om = (loss(latents, 0.31 + eps, 1.5, 2.0) - loss(latents, 0.31 - eps, 1.5, 2.0)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=1e-3)

    fd_b1 = (loss(latents, 0.31, 1.5 + eps, 2.0) - loss(latents, 0.31, 1.5 - eps, 2.0)) / (2 * eps)
    np.testing.assert_allclose(g_b1, fd_b1, rtol=1e-3)

    fd_fog = (loss(latents, 0.31, 1.5, 2.0 + eps) - loss(latents, 0.31, 1.5, 2.0 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_fog, fd_fog, rtol=1e-3)


def test_autodiff_lightcone_with_survey_effects():
    """Exact reverse-mode gradients through lightcone 2LPT + mask + n(z) + photo-z + fiber collisions."""
    n, box = 8, 250.0
    k, pk0 = _lin_pk_grid()
    latents = jax.random.normal(jax.random.key(70), (n, n, n))
    nside = 4
    mask_map = jax.random.uniform(jax.random.key(71), (12 * nside**2,), minval=0.3, maxval=1.0)
    z_grid = jnp.linspace(0.0, 0.3, 20)
    nz_grid = 1e-3 * jnp.exp(-0.5 * ((z_grid - 0.1) / 0.05) ** 2)
    pz_key = jax.random.key(72)

    def loss(lat, om, sig_z, p_fc):
        cosmo = theory.Cosmology(omega_m=om, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)
        d0 = nbody.linear_field(lat, box, k, pk0)
        lc = mocks.lightcone_particles(cosmo, d0, box_size=box, z_min=0.05, z_max=0.12, model="2lpt", margin=30.0)
        w_ang = mocks.apply_angular_mask(lc.ra, lc.dec, mask_map=mask_map)
        z_obs = mocks.apply_photoz_scatter(lc.z_rsd, sig_z, key=pz_key, f_cat=0.0)
        sel_z, w_fkp = mocks.apply_radial_selection(z_obs, z_grid, nz_grid)
        w_fc, _ = mocks.apply_fiber_collisions(
            lc.ra, lc.dec, theta_fc_deg=0.02, p_fc=p_fc, differentiable=True, local_density_per_deg2=jnp.full_like(lc.ra, 500.0)
        )
        # Smooth cone edge in chi so gradient w.r.t. om is smooth.
        w_tot = w_ang * sel_z * w_fkp * w_fc * jax.nn.sigmoid((lc.z_cosmo - 0.05) / 0.01) * jax.nn.sigmoid((0.12 - lc.z_cosmo) / 0.01)
        return jnp.sum(w_tot * z_obs)

    args = (latents, 0.31, 0.01, 0.8)
    g_lat, g_om, g_sz, g_pfc = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    d_lat = jax.random.normal(jax.random.key(73), latents.shape)
    eps = 1e-5

    np.testing.assert_allclose(
        jnp.vdot(g_lat, d_lat),
        (loss(latents + eps * d_lat, 0.31, 0.01, 0.8) - loss(latents - eps * d_lat, 0.31, 0.01, 0.8)) / (2 * eps),
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        g_om, (loss(latents, 0.31 + eps, 0.01, 0.8) - loss(latents, 0.31 - eps, 0.01, 0.8)) / (2 * eps), rtol=2e-3
    )
    np.testing.assert_allclose(
        g_sz, (loss(latents, 0.31, 0.01 + eps, 0.8) - loss(latents, 0.31, 0.01 - eps, 0.8)) / (2 * eps), rtol=1e-4
    )
    np.testing.assert_allclose(
        g_pfc, (loss(latents, 0.31, 0.01, 0.8 + eps) - loss(latents, 0.31, 0.01, 0.8 - eps)) / (2 * eps), rtol=1e-4
    )
