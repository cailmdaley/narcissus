"""Unit tests for narcissus.galaxies.clustering."""

from __future__ import annotations

import warnings

import ducc0
import glass
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.contracts.truth import Spin2Convention
from narcissus.cosmology import theory
from narcissus.fields import baryonify, lensing, lognormal, sht
from narcissus.galaxies import clustering

pytestmark = [
    pytest.mark.decision("galaxies_and_survey.galaxy_position_sampling"),
    pytest.mark.decision("galaxies_and_survey.galaxy_bias_model"),
    pytest.mark.decision("spin2_convention"),
]

jax.config.update("jax_enable_x64", True)


def _radec_to_pix(nside, ra, dec):
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    return hb.ang2pix(np.column_stack([np.radians(90.0 - dec), np.radians(ra)]))


@pytest.fixture(scope="module")
def lightcone():
    nside, lmax = 64, 128
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    zb = theory.distance_grid(cosmo, 0.0, 1.2, num=5)
    shells = theory.linear_windows(zb)
    cls = theory.shell_cls(cosmo, shells, lmax=lmax)
    latents = jax.random.normal(jax.random.key(10), (len(shells), 2 * sht.nalm(lmax) - (lmax + 1)))
    deltas = np.asarray(lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=3))
    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi, h_over_h0 = theory.distance_and_hubble(cosmo, z_eff)
    kappa = np.asarray(
        lensing.born_lensing(jnp.asarray(deltas), z_eff, w_lens, chi, h_over_h0, cosmo.omega_m).kappa_shells
    )
    return dict(nside=nside, lmax=lmax, cosmo=cosmo, shells=shells, deltas=deltas, kappa=kappa)


def test_subpixel_positions_roundtrip_and_uniformity():
    nside = 32
    npix = 12 * nside * nside
    rng = np.random.default_rng(123)
    ipix = np.repeat(np.arange(npix, dtype=np.int64), 4)
    ra, dec = clustering._pix_to_radec(nside, ipix, rng.random(ipix.size), rng.random(ipix.size))
    assert np.array_equal(_radec_to_pix(nside, ra, dec), ipix)
    assert abs(np.mean(np.sin(np.radians(dec)))) < 5e-3
    assert abs(np.mean(ra) - 180.0) < 1.5


def test_sample_redshifts_exact_moments():
    z_grid = np.array([0.2, 0.5, 0.9])
    nz = np.array([0.0, 1.0, 0.0])
    z_draw = clustering.sample_redshifts(200_000, z_grid, nz, jax.random.key(7))
    assert np.all((z_draw >= 0.2) & (z_draw <= 0.9))
    mean_exact = (0.2 + 0.5 + 0.9) / 3.0
    var_exact = (0.2**2 + 0.5**2 + 0.9**2 - 0.2 * 0.5 - 0.2 * 0.9 - 0.5 * 0.9) / 18.0
    assert abs(np.mean(z_draw) - mean_exact) < 5.0 * np.sqrt(var_exact / len(z_draw))
    assert abs(np.var(z_draw) - var_exact) < 5e-4


def test_restrict_and_shell_average_match_glass():
    shells = theory.linear_windows(np.linspace(0.0, 1.2, 7))
    z = np.linspace(0.0, 1.5, 300)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.2) ** 2)
    bz = 1.0 + 0.8 * z
    for sh in shells:
        gw = glass.RadialWindow(np.asarray(sh.za), np.asarray(sh.wa), float(sh.zeff))
        zg, fg = glass.restrict(z, nz, gw)
        zn, fn = clustering.restrict_nz(z, nz, sh)
        assert np.isclose(np.trapezoid(fn, zn), np.trapezoid(fg, zg), rtol=1e-12)
        ours = clustering.shell_average(lambda zz: np.interp(zz, z, bz), [sh], z, np.ones_like(z))[0]
        assert np.isclose(float(ours), float(glass.effective_bias(z, bz, gw)), rtol=1e-12)


def test_sample_galaxies_reproducible_across_threads_and_masked():
    nside = 32
    npix = 12 * nside * nside
    shells = theory.linear_windows(np.array([0.0, 0.3, 0.6, 0.9, 1.2]))
    deltas = np.zeros((len(shells), npix))
    z = np.linspace(0.0, 1.2, 200)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.15) ** 2)
    theta = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))[:, 0]
    vis = (theta < np.radians(60.0)).astype(np.float64)
    key = jax.random.key(42)
    cat1 = clustering.sample_galaxies(deltas, shells, z, nz, 0.05, key, visibility=vis)
    cat4 = clustering.sample_galaxies(deltas, shells, z, nz, 0.05, key, visibility=vis, nthreads=4)
    for name in ("ra", "dec", "z", "shell", "shell_counts"):
        assert np.array_equal(getattr(cat1, name), getattr(cat4, name))
    assert np.all(vis[_radec_to_pix(nside, cat1.ra, cat1.dec)] > 0.5)
    n_exp = 0.05 * float(np.mean(vis)) * clustering.ARCMIN2_SPHERE
    assert abs(cat1.size - n_exp) < 5.0 * np.sqrt(n_exp)


def test_expected_counts_matches_draw_and_gradients(lightcone):
    deltas, shells = lightcone["deltas"], lightcone["shells"]
    z = np.linspace(0.0, 1.3, 120)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.25) ** 2)
    kw = dict(bias=lambda zz: 1.0 + 0.5 * zz, kappa=lightcone["kappa"], mag_alpha=2.0)
    lam = clustering.expected_counts(deltas, shells, z, nz, 0.3, **kw)
    cat = clustering.sample_galaxies(
        deltas, shells, z, nz, 0.3, jax.random.key(1),
        bias=kw["bias"], kappa=lightcone["kappa"], mag_alpha=2.0,
    )
    expected = np.asarray(jnp.sum(lam, axis=1))
    assert np.all(np.abs(cat.shell_counts - expected) < 5.0 * np.sqrt(expected))

    def total(b1, alpha, nz_arr):
        lam = clustering.expected_counts(
            deltas, shells, z, nz_arr, 0.3, bias=b1, kappa=lightcone["kappa"], mag_alpha=alpha
        )
        return jnp.sum(lam[:, ::7] ** 2)

    args = (jnp.array([1.1, 1.3, 1.5, 1.7]), jnp.asarray(1.8), jnp.asarray(nz))
    grads = jax.grad(total, argnums=(0, 1, 2))(*args)
    eps = 1e-6
    for k, g in enumerate(grads):
        direction = np.random.default_rng(k).standard_normal(np.shape(args[k]))
        plus = list(args)
        minus = list(args)
        plus[k] = args[k] + eps * direction
        minus[k] = args[k] - eps * direction
        fd = (total(*plus) - total(*minus)) / (2 * eps)
        assert np.isclose(float(jnp.sum(g * direction)), float(fd), rtol=1e-6)


def test_quadratic_bias_and_tidal_field(lightcone):
    nside, lmax = lightcone["nside"], lightcone["lmax"]
    d = lightcone["deltas"][1]
    alm = sht.map2alm(jnp.asarray(d), lmax, niter=3)
    s2 = np.asarray(clustering.tidal_field(alm, nside))
    assert np.all(s2 >= 0.0)
    # s^2 = 2 (s11^2 + s12^2) has the variance of delta's traceless part: <s^2> ~ <delta^2> / 2
    d_band = np.asarray(sht.alm2map(alm, nside, lmax=lmax))
    assert 0.3 < np.mean(s2) / np.mean(d_band**2) < 0.7
    dg = clustering.quadratic_bias(d, 1.5, 0.4, -0.3, s2=s2)
    assert abs(np.mean(dg) - 1.5 * np.mean(d)) < 1e-12


def test_exact_positions_follow_field(lightcone):
    nside = lightcone["nside"]
    shells = lightcone["shells"][:1]
    lmax = 64
    d = lightcone["deltas"][:1]
    alm = np.asarray(sht.map2alm(jnp.asarray(d[0]), lmax, niter=3))[None]
    d_band = np.asarray(sht.alm2map(jnp.asarray(alm[0]), nside, lmax=lmax))[None]
    z = np.linspace(0.0, 1.3, 50)
    nz = np.ones_like(z)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = clustering.sample_galaxies(d_band, shells, z, nz, 0.05, jax.random.key(3), delta_alm=alm, nthreads=2)
    n_exp = 0.05 * clustering.ARCMIN2_SPHERE
    assert abs(cat.size - n_exp) < 5.0 * np.sqrt(n_exp)
    counts = np.bincount(_radec_to_pix(nside, cat.ra, cat.dec), minlength=d_band.shape[1])
    dg = counts / counts.mean() - 1.0
    b = np.mean(dg * d_band[0]) / np.mean(d_band[0] ** 2)
    assert abs(b - 1.0) < 0.05


def test_velocity_kernel_against_quadrature():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    shells = theory.linear_windows(np.linspace(0.05, 1.0, 9))
    kern = clustering._velocity_kernel(shells, cosmo, 40)
    # brute-force: v_r(chi_t) = -a H f D_t int dG/dchi(chi_t, chi') B_i(chi') / D(chi') chi'^2 dchi'
    z = np.linspace(0.05, 1.0, 380_001)  # contains the shell nodes exactly
    chi, growth, rate, hc = clustering._background(cosmo, z)
    basis = np.zeros((len(shells), z.size))
    for i, (idx, w) in enumerate(clustering._radial_basis(shells, z)):
        basis[i, idx] = w
    for t in (1, 4):
        zt = float(shells[t].zeff)
        k = int(np.argmin(np.abs(z - zt)))
        for ell in (0, 2, 10, 40):
            # integrate each side of the jump of dG/dchi at chi_t separately
            inner = (ell + 1.0) / (2 * ell + 1.0) * chi[: k + 1] ** ell / chi[k] ** (ell + 2)
            outer = -ell / (2 * ell + 1.0) * chi[k] ** (ell - 1) / chi[k:] ** (ell + 1)
            f = basis / growth[None] * chi[None] ** 2
            dphi = growth[k] * (
                np.trapezoid(inner * f[:, : k + 1], chi[: k + 1], axis=1)
                + np.trapezoid(outer * f[:, k:], chi[k:], axis=1)
            )
            brute = -theory.C_KMS * hc[k] * rate[k] / (1.0 + zt) * dphi
            assert np.allclose(kern[ell, t], brute, rtol=2e-3, atol=1e-4 * np.max(np.abs(brute)))


def test_velocities_have_the_units_and_sign_of_the_other_linear_theory():
    """`shell_velocities` against `baryonify.linear_velocity_cls`, two codes for one field, in a middle shell of a deep stack."""
    cosmo = theory.Cosmology(omega_m=0.31, sigma_8=0.81, A_s=None, m_nu=0.0)
    lmax, s = 40, 6
    windows = theory.tophat_windows(np.linspace(0.1, 0.9, 14))
    cl_dd, cl_vd, _ = (np.asarray(c) for c in baryonify.linear_velocity_cls(cosmo, windows, lmax))
    kern = clustering._velocity_kernel(windows, cosmo, lmax)
    ell = np.arange(5, 21)
    # correlation of the velocity of shell s with the density of the nearer half and the farther half of the stack
    for half in (slice(0, s), slice(s + 1, None)):
        mine = np.einsum("li,ijl->l", kern[:, s], cl_dd[:, half])[ell].sum()
        theirs = cl_vd[s, half][:, ell].sum()
        np.testing.assert_allclose(mine, theirs, rtol=0.15)


def test_lens_deflection_is_gradient_of_potential():
    lmax = 32
    rng = np.random.default_rng(5)
    nalm = sht.nalm(lmax)
    ell, m = sht.alm_ell_m(lmax)
    kappa_alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) * 1e-3 / (1.0 + ell)
    kappa_alm[m == 0] = kappa_alm[m == 0].real
    kappa_alm[ell < 1] = 0.0
    shells = theory.linear_windows(np.array([0.0, 0.5, 1.0]))
    n = 200
    ra = rng.uniform(0, 360, n)
    dec = np.degrees(np.arcsin(rng.uniform(-0.9, 0.9, n)))
    z = np.full(n, 0.5)
    lensed = clustering.lens_galaxies(ra, dec, z, kappa_alm[None], shells)
    psi_alm = np.where(ell > 0, -2.0 * kappa_alm / np.maximum(ell * (ell + 1.0), 1.0), 0.0)
    h = 1e-5

    def psi(ra_, dec_):
        return clustering._synthesis_at(psi_alm[None], 0, ra_, dec_, 1)[0]

    # the deflection is grad(psi) at the observed position
    th = np.radians(90.0 - dec)
    lr, ld = lensed.ra, lensed.dec
    d_theta = (psi(lr, ld - np.degrees(h)) - psi(lr, ld + np.degrees(h))) / (2 * h)
    d_phi = (psi(lr + np.degrees(h), ld) - psi(lr - np.degrees(h), ld)) / (2 * h * np.sin(np.radians(90.0 - ld)))
    # displacement in the local (theta, phi) basis
    th_new = np.radians(90.0 - lensed.dec)
    dphi = np.angle(np.exp(1j * np.radians(lensed.ra - ra)))
    assert np.allclose(th_new - th, d_theta, atol=1e-3 * np.max(np.abs(d_theta)))
    assert np.allclose(dphi * np.sin(th), d_phi, atol=1e-3 * np.max(np.abs(d_phi)))
    kap = clustering._synthesis_at(kappa_alm[None], 0, lensed.ra, lensed.dec, 1)[0]
    assert np.allclose(lensed.kappa, kap)
    # the observed position solves the lens equation beta = exp_theta(-alpha(theta))
    defl = np.where(ell > 0, -2.0 / np.sqrt(np.maximum(ell * (ell + 1.0), 1.0)), 0.0) * kappa_alm
    a = clustering._synthesis_at(np.stack([defl, 0 * defl]), 1, lensed.ra, lensed.dec, 1)
    back = clustering._radec_to_xyz(*clustering._displace(lensed.ra, lensed.dec, -a[0], -a[1]))
    assert np.max(np.linalg.norm(back - clustering._radec_to_xyz(ra, dec), axis=0)) < 1e-12
    assert np.allclose(lensed.magnification, 1.0 / ((1 - kap) ** 2 - lensed.gamma1**2 - lensed.gamma2**2))


def test_lens_galaxies_spin2_convention_defaults_iau_and_matches_healpix():
    lmax = 16
    rng = np.random.default_rng(17)
    nalm = sht.nalm(lmax)
    ell, m = sht.alm_ell_m(lmax)
    kappa_alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) * 1e-3 / (1.0 + ell)
    kappa_alm[m == 0] = kappa_alm[m == 0].real
    kappa_alm[ell < 2] = 0.0
    shells = theory.linear_windows(np.array([0.0, 0.5, 1.0]))
    ra = rng.uniform(0, 360, 128)
    dec = np.degrees(np.arcsin(rng.uniform(-0.8, 0.8, 128)))
    z = np.full(128, 0.5)

    lensed_iau = clustering.lens_galaxies(ra, dec, z, kappa_alm[None], shells)
    lensed_hp = clustering.lens_galaxies(ra, dec, z, kappa_alm[None], shells, spin2="HEALPix")
    assert lensed_iau.spin2 is Spin2Convention.IAU
    assert lensed_hp.spin2 is Spin2Convention.HEALPIX
    np.testing.assert_array_equal(lensed_iau.ra, lensed_hp.ra)
    np.testing.assert_array_equal(lensed_iau.dec, lensed_hp.dec)
    np.testing.assert_array_equal(lensed_iau.kappa, lensed_hp.kappa)
    np.testing.assert_array_equal(lensed_iau.gamma1, lensed_hp.gamma1)
    np.testing.assert_array_equal(lensed_iau.gamma2, -lensed_hp.gamma2)
    assert np.max(np.abs(lensed_iau.gamma2)) > 1e-5

    # Compare directly against field-level HEALPix shear synthesis at the observed positions.
    shear_alm = np.asarray(lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_alm), lmax=lmax))
    gam_hp = clustering._synthesis_at(shear_alm, 2, lensed_hp.ra, lensed_hp.dec, 1)
    np.testing.assert_allclose(lensed_hp.gamma1, gam_hp[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(lensed_hp.gamma2, gam_hp[1], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(lensed_iau.gamma2, -gam_hp[1], rtol=1e-12, atol=1e-14)

    for bad_str in ("iau", "COSMO"):
        with pytest.raises(ValueError, match="spin2"):
            clustering.lens_galaxies(ra[:4], dec[:4], z[:4], kappa_alm[None], shells, spin2=bad_str)
    for bad_non_str in (1, -1, True):
        with pytest.raises((ValueError, TypeError), match="spin2"):
            clustering.lens_galaxies(ra[:4], dec[:4], z[:4], kappa_alm[None], shells, spin2=bad_non_str)  # type: ignore[arg-type]


def test_halo_galaxies_occupation():
    nside = 32
    npix = 12 * nside * nside
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    shells = theory.linear_windows(np.array([0.1, 0.3, 0.5]))
    deltas = np.zeros((1, npix))
    z_halo = np.linspace(0.1, 0.5, 41)
    log10_mass = np.array([12.5, 13.5])
    density = np.tile([3e-4, 3e-5], (z_halo.size, 1))
    bias = np.tile([1.2, 2.0], (z_halo.size, 1))
    cat = clustering.sample_halo_galaxies(
        deltas, shells, cosmo, z_halo, log10_mass, density, bias, jax.random.key(0),
        log10_m_min=12.5, sigma_log10_m=0.3, log10_m0=12.0, log10_m1=13.0, alpha_sat=1.0,
    )
    sat = ~cat.central
    assert sat.any() and cat.central.any()
    # every satellite shares its halo with a central
    assert np.all(np.isin(cat.halo[sat], cat.halo[cat.central]))
    # mean satellites per central in the heavy bin: ((10^13.5 - 10^12) / 10^13)
    heavy = cat.halo_mass > 1e13
    ratio = np.count_nonzero(heavy & sat) / np.count_nonzero(heavy & cat.central)
    assert abs(ratio - (10**13.5 - 1e12) / 1e13) < 0.1
    assert np.all(cat.v_los[cat.central] == 0.0) and np.std(cat.v_los[sat]) > 0.0


def test_jax_healpix_geometry_matches_ducc0():
    for nside in (1, 2, 8, 64):
        pix = np.arange(12 * nside * nside)
        ref = ducc0.healpix.Healpix_Base(nside, "RING").pix2xyf(pix)
        got = np.stack([np.asarray(a) for a in clustering._ring2xyf_jax(nside, jnp.asarray(pix))], axis=1)
        assert np.array_equal(ref, got)
        rng = np.random.default_rng(nside)
        u, v = rng.random(pix.size), rng.random(pix.size)
        ra, dec = clustering._pix_to_radec(nside, pix, u.copy(), v.copy())
        ra_j, dec_j = clustering._xyf_to_radec_jax(nside, ref[:, 0] + u, ref[:, 1] + v, jnp.asarray(ref[:, 2]))
        assert np.allclose(ra, np.asarray(ra_j), atol=1e-9) and np.allclose(dec, np.asarray(dec_j), atol=1e-9)


def test_project_shells_eliminates_thin_shell_linear_bias_clipping_and_differentiates():
    # Ten uncorrelated lognormal shells with std(delta) ~ 0.9 and linear bias b = 1.8:
    # per-shell clipping max(1 + b delta_s, 0) biases the projected power low by >12%,
    # while project_shells preserves b^2 var(delta_bar) to <0.5%.
    rng = np.random.default_rng(123)
    n_shells, npix = 10, 200_000
    sig_g = 0.78
    g = rng.normal(0.0, sig_g, size=(n_shells, npix))
    deltas = np.exp(g - 0.5 * sig_g**2) - 1.0
    zb = np.linspace(0.2, 0.8, n_shells + 1)
    shells = theory.tophat_windows(zb)
    z = np.linspace(0.15, 0.85, 200)
    nz = np.exp(-0.5 * ((z - 0.5) / 0.15) ** 2)
    b1 = 1.8

    d_proj, win = clustering.project_shells(deltas, shells, z, nz)
    assert d_proj.shape == (1, npix) and len(win) == 1
    assert np.isclose(win[0].zeff, 0.5, atol=1e-3)

    # True linear projected variance
    var_lin = float(np.var(b1 * d_proj[0]))
    # Per-shell rectified variance (biased low)
    w = np.asarray(clustering._shell_densities(shells, z, nz, 1.0))
    ps = np.tensordot(w, np.maximum(1.0 + b1 * deltas, 0.0), axes=(0, 0))
    var_ps = float(np.var(ps / ps.mean() - 1.0))
    # Bin-projected rectified variance (unbiased)
    bp = np.maximum(1.0 + b1 * d_proj[0], 0.0)
    var_bp = float(np.var(bp / bp.mean() - 1.0))
    assert var_ps / var_lin < 0.88
    assert abs(var_bp / var_lin - 1.0) < 5e-3

    # Differentiability in fields and nz against central finite differences
    d_small = jnp.asarray(deltas[:, :16])
    nz_j = jnp.asarray(nz)

    def loss(d_arr, nz_arr):
        p, _ = clustering.project_shells(d_arr, shells, z, nz_arr)
        return jnp.sum(p**2)

    g_d, g_nz = jax.grad(loss, argnums=(0, 1))(d_small, nz_j)
    eps = 1e-6
    fd_d = float((loss(d_small.at[3, 5].add(eps), nz_j) - loss(d_small.at[3, 5].add(-eps), nz_j)) / (2 * eps))
    assert np.isclose(float(g_d[3, 5]), fd_d, rtol=1e-5)
    fd_nz = float((loss(d_small, nz_j.at[100].add(eps)) - loss(d_small, nz_j.at[100].add(-eps))) / (2 * eps))
    assert np.isclose(float(g_nz[100]), fd_nz, rtol=1e-5)


def test_device_sampler_skips_shells_outside_the_redshift_distribution(lightcone):
    deltas, shells = lightcone["deltas"], lightcone["shells"]
    z = np.linspace(0.0, 1.2, 601)
    nz = np.exp(-0.5 * ((z - 0.45) / 0.03) ** 2) * (np.abs(z - 0.45) < 0.1)
    args = (deltas, shells, z, nz, 0.01, jax.random.key(4))
    options = dict.fromkeys(("tidal", "kappa", "mag_alpha", "visibility"))
    cats = [
        clustering.sample_galaxies(*args),
        clustering._sample_galaxies_device(
            *args, jax.devices("cpu")[0], bias=1.0, bias_model="linear", remove_monopole=False, **options
        ),
    ]
    counts = [np.asarray(c.shell_counts) for c in cats]
    assert np.all((counts[0] == 0) == (counts[1] == 0)) and np.any(counts[1] == 0)
    assert abs(counts[0].sum() - counts[1].sum()) < 5 * np.sqrt(2 * counts[0].sum())
    assert np.all(np.abs(np.asarray(cats[1].z) - 0.45) < 0.103)


def test_growth_rate_of_the_velocities_solves_the_growth_equation():
    """`f(z)` of the galaxy velocities and `theory.growth_rate` against the growth equation integrated to 1e-11."""
    from scipy.integrate import solve_ivp

    z = np.linspace(0.0, 1.5, 61)
    cosmo = theory.Cosmology()
    om = cosmo.omega_m

    def rhs(lna, y):
        om_a = om * np.exp(-3 * lna) / (om * np.exp(-3 * lna) + 1 - om)
        return [y[1], -(2 - 1.5 * om_a) * y[1] + 1.5 * om_a * y[0]]

    start = [np.log(1e-3), 0.0]
    d, dp = solve_ivp(rhs, start, [1e-3, 1e-3], rtol=1e-11, atol=1e-14, dense_output=True).sol(-np.log1p(z))
    np.testing.assert_allclose(clustering._background(cosmo, z)[2], dp / d, rtol=1e-3)
    np.testing.assert_allclose(theory.growth_rate(cosmo, z), dp / d, rtol=1e-3)
