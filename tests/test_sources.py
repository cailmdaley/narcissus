"""Tests for the number-weighted shear of a source sample (`narcissus.galaxies.sources`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.galaxies import sources

jax.config.update("jax_enable_x64", True)

S, B, NPIX = 4, 2, 50
RNG = np.random.default_rng(0)
KAPPA = jnp.asarray(RNG.normal(0, 0.02, (S, NPIX)))
GAMMA = jnp.asarray(RNG.normal(0, 0.02, (S, 2, NPIX)))
DELTA = jnp.asarray(np.expm1(RNG.normal(0, 0.5, (S, NPIX))))
P = jnp.asarray(RNG.uniform(0, 1, (B, S)))
P = P / P.sum(1, keepdims=True)


def test_no_effects_is_projected_shear():
    out = sources.source_shear_maps(KAPPA, GAMMA, P, reduced_shear=False).mean
    np.testing.assert_allclose(out, jnp.einsum("bs,scp->bcp", P, GAMMA), atol=1e-15)


def test_each_effect_matches_direct_weighting():
    alpha, bias = 2.5, 1.3
    out, number = sources.source_shear_maps(KAPPA, GAMMA, P, delta_shells=DELTA, bias=bias, mag_alpha=alpha)
    g = np.asarray(GAMMA) / (1 - np.asarray(KAPPA))[:, None]
    n = (np.asarray(P)[:, :, None] * np.maximum(1 + bias * np.asarray(DELTA), 0)[None]
         * np.maximum(1 + 2 * (alpha - 1) * np.asarray(KAPPA), 0)[None])
    ref = np.einsum("bsp,scp->bcp", n, g) / n.sum(1)[:, None]
    np.testing.assert_allclose(out, ref, rtol=1e-12)
    np.testing.assert_allclose(number, n.sum(1), rtol=1e-12)


def test_intrinsic_shells_add_to_lensing_and_gradient():
    ia = jnp.asarray(RNG.normal(0, 0.01, (S, 2, NPIX)))
    out = sources.source_shear_maps(KAPPA, GAMMA, P, reduced_shear=False, intrinsic_shells=ia).mean
    np.testing.assert_allclose(out, jnp.einsum("bs,scp->bcp", P, GAMMA + ia), atol=1e-15)

    f = lambda b: jnp.sum(sources.source_shear_maps(KAPPA, GAMMA, P, delta_shells=0.1 * DELTA, bias=b).mean ** 2)
    fd = (f(1.0 + 1e-6) - f(1.0 - 1e-6)) / 2e-6
    np.testing.assert_allclose(jax.grad(f)(1.0), fd, rtol=1e-6)


def test_shear_bias_scales_shapes_and_leaves_counts():
    x = jnp.asarray(RNG.normal(0, 0.3, NPIX))
    ia = jnp.asarray(RNG.normal(0, 0.01, (S, 2, NPIX)))
    kw = dict(delta_shells=DELTA, bias=1.0, intrinsic_shells=ia)
    plain = sources.source_shear_maps(KAPPA, GAMMA, P, **kw)
    out = sources.source_shear_maps(KAPPA, GAMMA, P, shear_bias=-0.02 + 0.1 * x, **kw)
    np.testing.assert_allclose(out.mean, (0.98 + 0.1 * x) * plain.mean, rtol=1e-12)
    np.testing.assert_array_equal(out.number, plain.number)

    per_shell = jnp.asarray(RNG.normal(0, 0.1, (B, S)))
    out = sources.source_shear_maps(KAPPA, GAMMA, P, reduced_shear=False, shear_bias=per_shell[:, :, None]).mean
    np.testing.assert_allclose(out, jnp.einsum("bs,scp->bcp", P * (1 + per_shell), GAMMA), atol=1e-15)

    f = lambda m1: jnp.sum(sources.source_shear_maps(KAPPA, GAMMA, P, shear_bias=m1 * x).mean ** 2)
    fd = (f(0.1 + 1e-6) - f(0.1 - 1e-6)) / 2e-6
    np.testing.assert_allclose(jax.grad(f)(0.1), fd, rtol=1e-6)


# ---------------------------------------------------------------------------
# Discrete cosmology-dependent source catalogues (`sources.sample_sources`)
# ---------------------------------------------------------------------------

import ducc0
import pytest

from narcissus.cosmology import theory
from narcissus.fields import alignments, lensing, lognormal, sht
from narcissus.galaxies import clustering, population


@pytest.fixture(scope="module")
def small_lightcone():
    nside, lmax = 32, 64
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    zb = theory.distance_grid(cosmo, 0.0, 1.5, num=5)
    shells = theory.linear_windows(zb)
    cls = theory.shell_cls(cosmo, shells, lmax=lmax)
    lat = jax.random.normal(jax.random.key(99), (len(shells), 2 * sht.nalm(lmax) - (lmax + 1)))
    deltas = np.asarray(lognormal.lognormal_shells(cls, lat, nside, lmax=lmax, ncorr=2))
    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    kappa = np.asarray(
        lensing.born_convergence(jnp.asarray(deltas), z_eff, w_lens, chi, theory.hubble_e(cosmo, z_eff), cosmo.omega_m)
    )
    kappa_alm = np.stack([np.asarray(lensing.kappa_to_alm(jnp.asarray(k), lmax=lmax)) for k in kappa], axis=0)
    tables = population.sed_tables(("cfht_megacam-r",), z_max=2.0, dz=0.01, omega_m=float(cosmo.omega_m), h=float(cosmo.h))
    return dict(nside=nside, lmax=lmax, cosmo=cosmo, shells=shells, deltas=deltas, kappa=kappa, kappa_alm=kappa_alm, tables=tables)


def test_lens_galaxies_deflect_false_keeps_positions(small_lightcone):
    lc = small_lightcone
    rng = np.random.default_rng(7)
    n = 150
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-0.8, 0.8, n)))
    z = rng.uniform(0.3, 1.2, n)
    undefl = clustering.lens_galaxies(ra, dec, z, lc["kappa_alm"], lc["shells"], deflect=False)
    defl = clustering.lens_galaxies(ra, dec, z, lc["kappa_alm"], lc["shells"], deflect=True)
    np.testing.assert_array_equal(undefl.ra, ra)
    np.testing.assert_array_equal(undefl.dec, dec)
    assert np.max(np.abs(defl.ra - ra)) > 1e-4
    np.testing.assert_allclose(
        undefl.magnification,
        1.0 / ((1.0 - undefl.kappa) ** 2 - undefl.gamma1**2 - undefl.gamma2**2),
        rtol=1e-12,
    )


def test_sample_sources_switches_and_common_random_numbers(small_lightcone):
    lc = small_lightcone
    common = dict(
        tables=lc["tables"],
        detection_band="cfht_megacam-r",
        mag_limit=23.5,
        draw_mag_margin=0.8,
        density_scale=1e-3,
        shape_noise=False,
    )
    key = jax.random.key(123)
    base = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], key,
        source_clustering=False, deflection=False, magnification=False, **common,
    )
    only_defl = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], key,
        source_clustering=False, deflection=True, magnification=False, **common,
    )
    only_mag = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], key,
        source_clustering=False, deflection=False, magnification=True, magnify_size=True, **common,
    )
    mag_nosize = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], key,
        source_clustering=False, deflection=False, magnification=True, magnify_size=False, **common,
    )

    assert base.size > 100
    # Common random numbers: identical parent draw across lensing/magnification switches
    assert base.n_parent == only_defl.n_parent == only_mag.n_parent == mag_nosize.n_parent
    # Deflection switch
    np.testing.assert_array_equal(base.ra, base.ra_true)
    np.testing.assert_array_equal(base.dec, base.dec_true)
    assert np.max(np.abs(only_defl.ra - only_defl.ra_true)) > 1e-4
    # Magnification switch (noiseless: flux == flux_true * mu, hlr == hlr_true * sqrt(mu))
    np.testing.assert_allclose(base.flux, base.flux_true, rtol=1e-12)
    np.testing.assert_allclose(base.hlr, base.hlr_true, rtol=1e-12)
    np.testing.assert_allclose(only_mag.flux, only_mag.flux_true * only_mag.magnification[:, None], rtol=1e-12)
    np.testing.assert_allclose(only_mag.hlr, only_mag.hlr_true * np.sqrt(only_mag.magnification), rtol=1e-12)
    np.testing.assert_allclose(mag_nosize.flux, mag_nosize.flux_true * mag_nosize.magnification[:, None], rtol=1e-12)
    np.testing.assert_allclose(mag_nosize.hlr, mag_nosize.hlr_true, rtol=1e-12)
    # Noiseless shapes equal reduced shear exactly
    np.testing.assert_allclose(base.e1, base.g1, atol=1e-14)
    np.testing.assert_allclose(base.e2, base.g2, atol=1e-14)


def test_sample_sources_spin2_reduced_shear_and_ia(small_lightcone):
    lc = small_lightcone
    kw = dict(
        tables=lc["tables"],
        detection_band="cfht_megacam-r",
        mag_limit=23.5,
        draw_mag_margin=0.6,
        density_scale=5e-4,
        source_clustering=False,
        deflection=False,
        magnification=False,
        shape_noise=False,
    )
    cat_iau = sources.sample_sources(lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(5), spin2="IAU", **kw)
    cat_hp = sources.sample_sources(lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(5), spin2="HEALPix", **kw)
    np.testing.assert_allclose(cat_iau.g1, cat_hp.g1, atol=1e-15)
    np.testing.assert_allclose(cat_iau.g2, -cat_hp.g2, atol=1e-15)

    cat_lin = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(5),
        spin2="IAU", reduced_shear=False, **kw,
    )
    np.testing.assert_allclose(cat_iau.g1, cat_lin.g1 / (1.0 - cat_iau.kappa), rtol=1e-12)

    # Intrinsic alignments add cleanly
    d_alm = jnp.stack([sht.map2alm(jnp.asarray(d), lc["lmax"], spin=0) for d in lc["deltas"]], axis=0)
    z_eff = jnp.array([s.zeff for s in lc["shells"]])
    ia_alm = np.asarray(alignments.intrinsic_shear_alm(d_alm, alignments.nla_amplitude(lc["cosmo"], z_eff, a_ia=1.0)))
    cat_ia = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(5),
        spin2="IAU", composition="linear", ia_alm=ia_alm, **kw,
    )
    assert np.std(cat_ia.e1 - cat_iau.g1) > 1e-4


def test_sample_sources_clustering_and_magnification_correlation(small_lightcone):
    """Verify source clustering traces deltas with the requested bias and magnification modulates counts with kappa."""
    lc = small_lightcone
    nside = lc["nside"]
    npix = 12 * nside * nside
    hb = ducc0.healpix.Healpix_Base(nside, "RING")

    # Amplify kappa_alm by 5x to measure magnification response with high S/N in a tiny fast test
    k_big = 5.0 * lc["kappa_alm"]
    k_map_high = lc["kappa"][-1] * 5.0

    # 1. Source clustering correlation with matter shell
    cat_cl = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(31),
        tables=lc["tables"], mag_limit=23.5, draw_mag_margin=0.5, density_scale=2e-3,
        source_clustering=True, bias=1.2, deflection=False, magnification=False, shape_noise=False,
    )
    cat_un = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(31),
        tables=lc["tables"], mag_limit=23.5, draw_mag_margin=0.5, density_scale=2e-3,
        source_clustering=False, deflection=False, magnification=False, shape_noise=False,
    )
    s_test = 1
    for cat, b_exp in ((cat_cl, 1.2), (cat_un, 0.0)):
        sel = cat.shell == s_test
        pix = hb.ang2pix(np.column_stack([np.radians(90.0 - cat.dec[sel]), np.radians(cat.ra[sel])]))
        cnt = np.bincount(pix, minlength=npix).astype(np.float64)
        dg = cnt / cnt.mean() - 1.0
        d_s = lc["deltas"][s_test]
        b_meas = float(np.mean(dg * d_s) / np.mean(d_s * d_s))
        assert abs(b_meas - b_exp) < 0.25

    # 2. Pure deflection dilutes surface density (-2 kappa); pure magnification boosts it (+2 alpha kappa)
    cat_defl = sources.sample_sources(
        lc["deltas"], k_big, lc["shells"], jax.random.key(41),
        tables=lc["tables"], mag_limit=23.5, draw_mag_margin=1.2, density_scale=2e-3,
        source_clustering=False, deflection=True, magnification=False, shape_noise=False,
    )
    cat_mag = sources.sample_sources(
        lc["deltas"], k_big, lc["shells"], jax.random.key(41),
        tables=lc["tables"], mag_limit=23.5, draw_mag_margin=1.2, density_scale=2e-3,
        source_clustering=False, deflection=False, magnification=True, shape_noise=False,
    )
    # High-z shell where kappa is largest
    for cat, expected_sign in ((cat_defl, -1.0), (cat_mag, +1.0)):
        sel = cat.shell == (len(lc["shells"]) - 1)
        pix = hb.ang2pix(np.column_stack([np.radians(90.0 - cat.dec[sel]), np.radians(cat.ra[sel])]))
        cnt = np.bincount(pix, minlength=npix).astype(np.float64)
        dg = cnt / cnt.mean() - 1.0
        slope = float(np.mean(dg * k_map_high) / np.mean(k_map_high * k_map_high))
        assert slope * expected_sign > 0.5


def test_sample_sources_noise_custom_select_and_empty(small_lightcone):
    lc = small_lightcone
    noise = population.NoiseModel(
        sky_noise=jnp.array([0.08]),
        aperture=jnp.array([1.0]),
        poisson_scale=jnp.array([0.01]),
        depth_scatter=jnp.array([0.05]),
        psf_hlr=jnp.asarray(0.35),
        psf_scatter=jnp.asarray(0.05),
        radius_scale=jnp.asarray(1.0),
        radius_noise=jnp.asarray(0.1),
    )
    cat = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(51),
        tables=lc["tables"], mag_limit=23.5, draw_mag_margin=0.8, density_scale=5e-4,
        noise=noise,
        select=lambda obs: np.where((obs["snr"][:, 0] > 10.0) & (obs["radius"] > 0.4), obs["snr"][:, 0], 0.0),
    )
    assert cat.size > 0
    assert np.all(cat.weight > 10.0)
    assert np.all(cat.radius > 0.4)
    assert np.all(cat.flux_err > 0.0)

    # Empty selection returns valid empty SourceCatalog
    empty = sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(51),
        tables=lc["tables"], mag_limit=23.5, draw_mag_margin=0.5, density_scale=5e-4,
        select=lambda obs: np.zeros(obs["z"].shape, dtype=bool),
    )
    assert empty.size == 0
    assert empty.flux.shape == (0, 1)
    assert empty.n_parent > 0


def test_recipes_shear_and_threextwopt_source_and_lens_effects():
    """Verify source clustering, source magnification, and lens magnification wired into recipes + gradients."""
    import numpyro.distributions as dist
    from narcissus.observe import analytic
    from narcissus.recipes import shear as shear_recipe, threextwopt

    nside, lmax, n_shells = 16, 24, 4
    cosmo_fixed = dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06)
    cosmo_fid = theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, **cosmo_fixed)
    zb = theory.distance_grid(cosmo_fid, 0.0, 1.5, num=n_shells + 1)
    shells = theory.linear_windows(zb)
    z_nz = np.linspace(0.05, 1.45, 80)
    nz_s = np.stack([np.exp(-0.5 * ((z_nz - 0.5) / 0.15) ** 2), np.exp(-0.5 * ((z_nz - 0.9) / 0.18) ** 2)])
    nz_l = np.stack([np.exp(-0.5 * ((z_nz - 0.4) / 0.10) ** 2)])
    npix = sht.nside2npix(nside)
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))
    dec_p, ra_p = 90.0 - np.degrees(ang[:, 0]), np.degrees(ang[:, 1])
    ra = np.concatenate([ra_p, ra_p])
    dec = np.concatenate([dec_p, dec_p])
    tomo_bin = np.concatenate([np.zeros(npix, dtype=np.int64), np.ones(npix, dtype=np.int64)])
    ell_edges = np.array([2, 10, 18, 25], dtype=np.int64)

    cond = {
        "shells": shells,
        "z_nz": z_nz,
        "nz": nz_s,
        "z_lens": z_nz,
        "nz_lens": nz_l,
        "ngal_lens": np.array([0.5]),
        "lens_weight": np.ones((1, npix)),
        "nside": nside,
        "lmax": lmax,
        "ra": ra,
        "dec": dec,
        "tomo_bin": tomo_bin,
        "weight": np.ones(ra.size),
        "ell_edges": ell_edges,
        "sigma_e": 0.25,
        "sigma_meas": 0.02,
        "response": 0.85,
        "observe": analytic.observe,
        "draw_observe_latents": analytic.draw_latents,
        "cosmo_fixed": cosmo_fixed,
        "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
    }
    theta = {
        "omega_m": 0.315,
        "sigma_8": 0.811,
        "a_ia": 0.5,
        "dz": jnp.zeros(2),
        "m": jnp.zeros(2),
        "dz_lens": jnp.zeros(1),
        "b1": jnp.array([0.6]),
        "b2": jnp.zeros(1),
        "bs": jnp.zeros(1),
        "bnabla": jnp.zeros(1),
    }
    lat_s = shear_recipe.draw_latents(jax.random.key(0), cond)
    lat_3 = threextwopt.draw_latents(jax.random.key(0), cond)

    base_s = shear_recipe.simulate(theta, lat_s, cond)
    eff_s = shear_recipe.simulate(
        {**theta, "source_bias": jnp.asarray(1.2), "source_mag_alpha": jnp.asarray(1.5)},
        lat_s,
        cond,
    )
    assert "source_number" in eff_s["f"] and "source_mean" in eff_s["f"]
    assert not np.allclose(eff_s["d"], base_s["d"])

    base_3 = threextwopt.simulate(theta, lat_3, cond)
    eff_3 = threextwopt.simulate(
        {**theta, "source_bias": jnp.asarray(1.2), "source_mag_alpha": jnp.asarray(1.5), "lens_mag_alpha": jnp.array([2.2])},
        lat_3,
        cond,
    )
    assert "kappa_lens" in eff_3["f"]
    assert not np.allclose(eff_3["d"]["gs"], base_3["d"]["gs"])
    assert not np.allclose(eff_3["i"], base_3["i"])

    # Differentiability of log_density w.r.t. source_bias, source_mag_alpha, lens_mag_alpha
    data_3 = {"lens": eff_3["i_hat"], "shear": eff_3["f_hat"]["shear"]}

    def ld_fn(sb, sma, lma):
        th = {**theta, "source_bias": sb, "source_mag_alpha": sma, "lens_mag_alpha": lma}
        return threextwopt.log_density(th, lat_3, data_3, cond)

    grads = jax.grad(ld_fn, argnums=(0, 1, 2))(jnp.asarray(1.0), jnp.asarray(1.3), jnp.array([1.8]))
    for g in grads:
        assert np.all(np.isfinite(g)) and float(jnp.max(jnp.abs(g))) > 0.0
