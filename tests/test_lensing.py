"""Tests for Born multi-plane convergence and spherical kappa -> shear transforms."""

from __future__ import annotations

import os

from astropy.io import fits
import camb
from cosmology.compat.camb import Cosmology
import glass
import glass.ext.camb
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht

pytestmark = [pytest.mark.decision("lightcone_engine.born_integration"), pytest.mark.decision("theory_and_spectra.camb_matter_species"), pytest.mark.decision("spin2_convention")]

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("seed", range(5))
def test_point_weights_match_glass_in_any_cosmology(seed: int):
    """`quadrature=False` is GLASS's multi-plane sum, as a matrix and on maps, for any density, curvature and shells."""
    rng = np.random.default_rng(seed)
    pars = camb.set_params(
        H0=rng.uniform(60.0, 80.0), ombh2=0.0224, omch2=rng.uniform(0.09, 0.15), mnu=rng.uniform(0.0, 0.2),
        omk=rng.uniform(-0.03, 0.03),
    )
    cosmo = Cosmology(camb.get_background(pars))
    shells = glass.linear_windows(glass.distance_grid(cosmo, 0.0, rng.uniform(0.8, 3.0), num=int(rng.integers(4, 12))))
    z_eff = np.array([w.zeff for w in shells])
    geometry = (
        jnp.asarray(z_eff),
        jnp.asarray([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells]),
        jnp.asarray([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff]),
        jnp.asarray([cosmo.H_over_H0(z) for z in z_eff]),
        cosmo.Omega_m0,
    )
    delta = rng.standard_normal((len(shells), sht.nside2npix(8)))
    planes = glass.MultiPlaneConvergence(cosmo)
    kappa_glass = []
    for d, w in zip(delta, shells, strict=True):
        planes.add_window(d.copy(), w)
        kappa_glass.append(planes.kappa.copy())

    weights = lensing.born_weights(geometry[2], *geometry, cosmo.Omega_k0, quadrature=False)
    kappa = lensing.born_lensing(jnp.asarray(delta), *geometry, omega_k0=cosmo.Omega_k0, quadrature=False).kappa_shells
    # CAMB splines the distance between two planes; ours is exact
    np.testing.assert_allclose(np.asarray(weights), glass.multi_plane_matrix(shells, cosmo), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(kappa), np.stack(kappa_glass), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("discretized", [False, True])
def test_kappa_to_shear_matches_glass(discretized: bool):
    """Compare kappa_to_shear against glass.from_convergence on a bandlimited map."""
    nside = 32
    lmax = 2 * nside
    rng = np.random.default_rng(7)
    nalm = sht.nalm(lmax)
    alm = rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)
    alm[: lmax + 1] = alm[: lmax + 1].real
    ell, _ = sht.alm_ell_m(lmax)
    # Realistic smooth power spectrum so map is smooth
    alm = alm / (ell + 5.0) ** 1.5
    alm[0] = 0.0
    kappa = hp.alm2map(alm, nside, lmax=lmax, pol=False)

    (gamma_glass,) = glass.from_convergence(
        kappa, lmax=lmax, shear=True, discretized=discretized
    )
    g1_glass, g2_glass = gamma_glass.real, gamma_glass.imag

    pw_ratio = None
    if discretized:
        pw0, pw2 = hp.pixwin(nside, lmax=lmax, pol=True, datapath=os.environ.get("HEALPY_DATAPATH"))
        pw_ratio = jnp.asarray(pw2 / pw0)

    # Exact match against GLASS when using the same pixel weights (or uniform
    # iter=3 fallback if healpy pixel weights are unavailable offline).
    dp = os.environ.get("HEALPY_DATAPATH")
    pw_path = (
        os.path.join(dp, "full_weights", f"healpix_full_weights_nside_{nside:04d}.fits")
        if dp
        else None
    )
    if pw_path is None or not os.path.exists(pw_path):
        from astropy.utils import data as astropy_data

        try:
            with (
                astropy_data.conf.set_temp("dataurl", hp.sphtfunc.DATAURL),
                astropy_data.conf.set_temp("dataurl_mirror", hp.sphtfunc.DATAURL_MIRROR),
                astropy_data.conf.set_temp("remote_timeout", 30),
            ):
                pw_path = astropy_data.get_pkg_data_filename(
                    f"full_weights/healpix_full_weights_nside_{nside:04d}.fits",
                    package="healpy",
                )
        except Exception:
            pw_path = None

    if pw_path is not None and os.path.exists(pw_path):
        with fits.open(pw_path) as hdul:
            pw_comp = np.asarray(hdul[1].data.field(0), dtype=np.float64).ravel()
        w_pix = jnp.asarray(sht._expand_pixel_weights(nside, pw_comp))
        niter_match = 0
    else:
        w_pix = None
        niter_match = 3
    gamma_matched = np.asarray(
        jax.jit(
            lambda k: lensing.kappa_to_shear(
                k, lmax=lmax, niter=niter_match, weights=w_pix, pixwin_ratio=pw_ratio
            )
        )(jnp.asarray(kappa))
    )
    np.testing.assert_allclose(gamma_matched[0], g1_glass, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(gamma_matched[1], g2_glass, rtol=1e-12, atol=1e-13)

    # Uniform-weight niter=3 map->shear recovers exact ground-truth shear of the bandlimited map
    # much more accurately than single-pass pixel weights at lmax = 2 * nside.
    gamma_true = np.asarray(
        sht.alm2map(
            lensing.kappa_alm_to_shear_alm(jnp.asarray(alm), lmax=lmax, pixwin_ratio=pw_ratio),
            nside,
            lmax=lmax,
            spin=2,
        )
    )
    gamma_ours = np.asarray(
        jax.jit(
            lambda k: lensing.kappa_to_shear(
                k, lmax=lmax, niter=3, pixwin_ratio=pw_ratio
            )
        )(jnp.asarray(kappa))
    )
    rms_true = np.sqrt(np.mean(gamma_true**2))
    rel_err_ours = np.sqrt(np.mean((gamma_ours - gamma_true) ** 2)) / rms_true
    assert rel_err_ours < 1e-5, f"Expected <1e-5 RMS error vs exact truth, got {rel_err_ours}"


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_shear_to_kappa_matches_healpy_and_separates_modes(grid: str):
    """Recover kappa_E and kappa_B from a shear map synthesised by healpy (or on a GL grid)."""
    nside, lmax = 32, 64
    rng = np.random.default_rng(11)
    ell, m = sht.alm_ell_m(lmax)
    alm = (rng.standard_normal((2, len(ell))) + 1j * rng.standard_normal((2, len(ell)))) / (ell + 5.0) ** 1.5
    alm[:, m == 0] = alm[:, m == 0].real
    alm[:, ell < 2] = 0.0
    factor = -np.sqrt((ell + 2.0) * (ell - 1.0) / np.maximum(ell * (ell + 1.0), 1.0) * (ell >= 2))
    if grid == "healpix":
        shear = np.stack(hp.alm2map_spin(list(factor * alm), nside, 2, lmax))
        expected = np.stack([hp.alm2map(a, nside, lmax=lmax, pol=False) for a in alm])
        kappa = lensing.shear_to_kappa(jnp.asarray(shear), lmax=lmax, niter=6, weights="uniform")
        atol = 1e-6
    else:
        shear = sht.alm2map_gl(jnp.asarray(factor * alm), lmax, spin=2)
        expected = np.stack([sht.alm2map_gl(jnp.asarray(a), lmax) for a in alm])
        kappa = lensing.shear_to_kappa(shear)
        atol = 1e-12
    np.testing.assert_allclose(kappa, expected, atol=atol * expected.std())

    direction = jnp.asarray(rng.standard_normal(shear.shape))
    f = lambda t: jnp.sum(lensing.shear_to_kappa(shear + t * direction, lmax=lmax)[0] ** 3)
    h = 1e-4 * float(expected.std())
    np.testing.assert_allclose(jax.grad(f)(0.0), (f(h) - f(-h)) / (2 * h), rtol=1e-5)


def test_lensing_end_to_end_grad_vs_fd():
    """Verify gradients through Born convergence -> kappa_to_shear -> masked bandpower."""
    nside, lmax, n_shells = 16, 24, 4
    npix = sht.nside2npix(nside)
    rng = np.random.default_rng(99)
    delta0 = jnp.asarray(0.1 * rng.standard_normal((n_shells, npix)))
    z_eff = jnp.asarray([0.2, 0.5, 0.8, 1.2])
    w_lens = jnp.asarray([0.3, 0.3, 0.35, 0.4])
    om0 = jnp.asarray(0.31)
    # Southern-cap sky mask
    mask = jnp.asarray((np.arange(npix) < npix // 2).astype(np.float64))
    ell = np.arange(lmax + 1)
    band = jnp.asarray(((ell >= 6) & (ell <= 18)).astype(np.float64))

    def bandpower(delta, omega_m0):
        chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=omega_m0), z_eff)
        kappas = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, omega_m0).kappa_shells
        gamma = lensing.kappa_to_shear(kappas[-1], lmax=lmax, niter=3)
        masked_gamma = gamma * mask[None, :]
        g_alm = sht.map2alm(masked_gamma, lmax, spin=2, niter=3)
        cl_ee = sht.alm2cl(g_alm[0], lmax=lmax)
        return jnp.sum(band * cl_ee) / jnp.sum(band)

    f_jit = jax.jit(bandpower)
    g_delta, g_om = jax.jit(jax.grad(bandpower, argnums=(0, 1)))(delta0, om0)

    eps_om = 1e-6
    fd_om = (f_jit(delta0, om0 + eps_om) - f_jit(delta0, om0 - eps_om)) / (2.0 * eps_om)
    np.testing.assert_allclose(float(g_om), float(fd_om), rtol=1e-6, atol=1e-10)

    v = jnp.asarray(rng.standard_normal(delta0.shape))
    v = v / jnp.linalg.norm(v)
    eps_d = 1e-6
    fd_d = (f_jit(delta0 + eps_d * v, om0) - f_jit(delta0 - eps_d * v, om0)) / (2.0 * eps_d)
    np.testing.assert_allclose(float(jnp.sum(g_delta * v)), float(fd_d), rtol=1e-6, atol=1e-10)


def test_camb_matter_shell_cls_total_matter_removes_cdm_and_neutrino_bias():
    """Verify camb_matter_shell_cls(target='delta_tot') corrects CAMB counts' CDM-only excess."""
    lmax = 600
    pars = camb.set_params(
        H0=67.66,
        ombh2=0.02242,
        omch2=0.11933,
        mnu=0.06,
        num_massive_neutrinos=1,
        omk=0.0,
        ns=0.9665,
        As=2.105e-9,
        NonLinear=camb.model.NonLinear_both,
        halofit_version="mead2020",
    )
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, 1.2, num=7)
    shells = glass.linear_windows(zb)

    # target="delta_cdm" matches glass.ext.camb.matter_cls identically
    cls_cdm = lensing.camb_matter_shell_cls(pars, lmax, shells, target="delta_cdm", limber=True)
    cls_glass = glass.ext.camb.matter_cls(pars, lmax, shells, limber=True)
    for i, j, cl in glass.enumerate_spectra(cls_glass):
        np.testing.assert_allclose(cls_cdm[i, j], cl[: lmax + 1], rtol=1e-12, atol=1e-15)

    # target="delta_tot" matches Limber delta_tot on an interior shell (removing ~0.92% nu + ~0.2% baryon lag)
    cls_tot = lensing.camb_matter_shell_cls(pars, lmax, shells, target="delta_tot", limber=True)
    pk_tot = camb.get_matter_power_interpolator(
        pars,
        nonlinear=True,
        hubble_units=False,
        k_hunit=False,
        kmax=20.0,
        zmax=1.5,
        var1="delta_tot",
        var2="delta_tot",
    )
    shell_idx = 2
    w = shells[shell_idx]
    z_grid = np.linspace(float(w.za[0]), float(w.za[-1]), 300)
    w_grid = np.interp(z_grid, w.za, w.wa)
    w_grid /= np.trapezoid(w_grid, z_grid)
    chi = np.asarray(bg.comoving_radial_distance(z_grid), dtype=np.float64)
    hz_c = np.asarray(bg.hubble_parameter(z_grid), dtype=np.float64) / 299792.458
    ells = np.arange(350, lmax + 1, dtype=np.float64)
    cl_lim_tot = np.array(
        [
            np.trapezoid(hz_c * (w_grid**2) / (chi**2) * pk_tot.P(z_grid, (el + 0.5) / chi, grid=False), z_grid)
            for el in ells
        ]
    )
    ratio_raw = float(np.mean(cls_cdm[shell_idx, shell_idx, 350 : lmax + 1] / cl_lim_tot))
    ratio_tot = float(np.mean(cls_tot[shell_idx, shell_idx, 350 : lmax + 1] / cl_lim_tot))
    # Raw CAMB counts sits ~+1.1% above delta_tot; corrected delta_tot agrees within 0.05%
    assert 1.009 < ratio_raw < 1.013, f"Expected raw counts ~1.011x delta_tot, got {ratio_raw}"
    assert abs(ratio_tot - 1.0) < 5e-4, f"Expected corrected delta_tot within 0.05%, got {ratio_tot}"


@pytest.mark.parametrize("grid", ["healpix", "GL"])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_stream_born_lensing_matches_stacked_and_grads(grid: str, dtype):
    """Verify checkpointed streaming Born matches stacked born_lensing in value and gradients."""
    n_shells, nside, lmax = 4, 16, 24
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    gls_np = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            gls_np[i, j] = np.exp(-0.6 * abs(i - j)) * base

    gls = jnp.asarray(gls_np, dtype=jnp.float64)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T).astype(dtype)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(1234)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=dtype)
    z_eff = jnp.asarray([0.2, 0.5, 0.85, 1.3], dtype=jnp.float64)
    w_lens = jnp.asarray([0.25, 0.3, 0.35, 0.4], dtype=jnp.float64)
    om0 = jnp.asarray(0.31, dtype=jnp.float64)
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    nz_bins = jnp.asarray(
        [
            [0.0, 0.2, 0.5, 0.3],
            [0.0, 0.0, 0.3, 0.7],
        ],
        dtype=jnp.float64,
    )

    def stacked(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, grid=grid
        )
        return lensing.born_lensing(
            deltas,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            nz_weights=nz_bins,
            chi_cmb=chi_cmb,
            quadrature=False,
            return_shells=False,
        )

    def streamed(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(
            alms,
            variances,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            nside=nside,
            lmax=lmax,
            grid=grid,
            nz_weights=nz_bins,
            chi_cmb=chi_cmb,
            quadrature=False,
            checkpoint=True,
        )

    res_ref = jax.jit(stacked)(z0)
    res_str = jax.jit(streamed)(z0)
    assert res_str.kappa_shells is None
    assert res_str.kappa_sources.dtype == dtype
    assert res_str.kappa_cmb.dtype == dtype

    rtol = 1e-12 if dtype == jnp.float64 else 1e-5
    atol = 1e-13 if dtype == jnp.float64 else 1e-6
    np.testing.assert_allclose(
        np.asarray(res_str.kappa_sources), np.asarray(res_ref.kappa_sources), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(res_str.kappa_cmb), np.asarray(res_ref.kappa_cmb), rtol=rtol, atol=atol
    )

    # Also test default single last-shell mode (nz_weights=None, chi_cmb=None)
    def streamed_last(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(
            alms, variances, z_eff, w_lens, chi, h_over_h0, om0, nside=nside, lmax=lmax, grid=grid,
            quadrature=False,
        ).kappa_sources

    def stacked_last(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, grid=grid
        )
        return lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, om0, quadrature=False).kappa_shells[-1]

    np.testing.assert_allclose(
        np.asarray(jax.jit(streamed_last)(z0)), np.asarray(jax.jit(stacked_last)(z0)), rtol=rtol, atol=atol
    )

    # Gradients match identically between stacked and checkpointed streaming
    def loss_ref(z):
        r = stacked(z)
        return 0.5 * jnp.mean(r.kappa_sources**2) + 0.3 * jnp.mean(r.kappa_cmb**2)

    def loss_str(z):
        r = streamed(z)
        return 0.5 * jnp.mean(r.kappa_sources**2) + 0.3 * jnp.mean(r.kappa_cmb**2)

    g_ref = np.asarray(jax.jit(jax.grad(loss_ref))(z0))
    g_str = np.asarray(jax.jit(jax.grad(loss_str))(z0))
    np.testing.assert_allclose(g_str, g_ref, rtol=rtol, atol=atol)
    assert g_str.dtype == np.dtype(dtype)


def _flat_shells(n_shells: int, z_max: float, om0: float = 0.31):
    """Top-hat shells uniform in distance to `z_max` in flat LCDM: edges, centres, z, E."""
    z_tab = jnp.linspace(0.0, z_max * 1.2 + 0.5, 4001)
    chi_tab, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_tab)
    chi_max, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(z_max))
    edges = jnp.linspace(0.0, chi_max, n_shells + 1)
    chi_mid = 0.5 * (edges[1:] + edges[:-1])
    z_eff = jnp.interp(chi_mid, chi_tab, z_tab)
    for _ in range(3):
        chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
        z_eff = z_eff - (chi - chi_mid) * h_over_h0
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
    return edges, chi, z_eff, h_over_h0, (chi_tab, z_tab)


def test_cell_weights():
    """16-node cell quadrature: exact against 512 nodes, truncation at the source, z(chi), thin-shell limit."""
    om0 = 0.31
    edges, chi, z_eff, h, (chi_tab, z_tab) = _flat_shells(4, 3.0, om0)  # ~1600 Mpc shells
    w_lens = jnp.ones_like(chi)  # unused by the quadrature
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    chi_src = jnp.asarray([0.0, 0.12, float(edges[1]), 0.48, float(edges[2]), 1.12, float(edges[-1]), float(chi_cmb)])

    # Default cells are the midpoints between centres, which here are the edges
    np.testing.assert_allclose(np.asarray(lensing.shell_cells(chi)), np.asarray(edges), rtol=1e-14, atol=1e-15)

    # 16 vs 512 nodes on ~1600 Mpc shells (~1e-8 from C^1 Hermite knot at the cell midpoint)
    w16 = lensing.born_weights(chi_src, z_eff, w_lens, chi, h, om0)
    w512 = lensing.born_weights(chi_src, z_eff, w_lens, chi, h, om0, n_quad=512)
    np.testing.assert_allclose(np.asarray(w16), np.asarray(w512), rtol=1e-7, atol=1e-15)
    for ok0 in (-0.02, 0.02):
        np.testing.assert_allclose(
            np.asarray(lensing.born_weights(chi_src, z_eff, w_lens, chi, h, om0, ok0)),
            np.asarray(lensing.born_weights(chi_src, z_eff, w_lens, chi, h, om0, ok0, n_quad=512)),
            rtol=1e-7, atol=1e-15,
        )

    # Zero weight behind the source; a source inside a shell is lensed by the matter in front of it there
    assert float(jnp.max(jnp.abs(w16[0]))) == 0.0
    assert float(w16[1, 0]) > 0.0 and float(jnp.max(jnp.abs(w16[1, 1:]))) == 0.0
    assert float(w16[3, 1]) > 0.0 and float(jnp.max(jnp.abs(w16[3, 2:]))) == 0.0

    # z(chi) through 20 shell centres (~150 Mpc at z ~ 1) is accurate to 1e-6, and 16 vs 512 nodes to 1e-11
    edges20, chi20, z20, h20, _ = _flat_shells(20, 1.0, om0)
    chi_q = jnp.linspace(0.0, float(edges20[-1]), 2001)
    z_q = lensing._z_of_chi(chi_q, z20, chi20, h20, jnp.asarray(0.0))
    assert float(jnp.max(jnp.abs(z_q - jnp.interp(chi_q, chi_tab, z_tab)))) < 1e-6
    chi_src20 = jnp.asarray([0.1, 0.35, 0.65, float(edges20[-1]), float(chi_cmb)])
    np.testing.assert_allclose(
        np.asarray(lensing.born_weights(chi_src20, z20, jnp.ones_like(chi20), chi20, h20, om0)),
        np.asarray(lensing.born_weights(chi_src20, z20, jnp.ones_like(chi20), chi20, h20, om0, n_quad=512)),
        rtol=1e-11, atol=1e-15,
    )

    # Thin shells: cell quadrature and point weights (w_lens = dz = E dchi) agree for the CMB plane to 0.3%
    w_lens20 = (edges20[1] - edges20[0]) * h20
    w_pt = lensing.born_weights(chi_cmb, z20, w_lens20, chi20, h20, om0, quadrature=False)
    w_q = lensing.born_weights(chi_cmb, z20, w_lens20, chi20, h20, om0)
    np.testing.assert_allclose(np.asarray(w_q)[1:], np.asarray(w_pt)[1:], rtol=3e-3)

    # Source bins on a distance grid contract the per-source weights
    chi_grid = jnp.linspace(0.05, 2.0, 80)
    nz = jnp.stack([jnp.exp(-0.5 * ((chi_grid - 0.8) / 0.2) ** 2), jnp.exp(-0.5 * ((chi_grid - 1.5) / 0.3) ** 2)])
    w_src = lensing.born_source_weights(nz, z_eff, w_lens, chi, h, om0, chi_sources=chi_grid)
    w_ref = (nz / nz.sum(-1, keepdims=True)) @ lensing.born_weights(chi_grid, z_eff, w_lens, chi, h, om0)
    np.testing.assert_allclose(np.asarray(w_src), np.asarray(w_ref), rtol=1e-14, atol=1e-16)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_born_quadrature_stacked_vs_streaming_both_grids(grid: str):
    """Quadrature weights give the same maps and gradients stacked and streamed, on HEALPix and GL."""
    n_shells, nside, lmax = 4, 16, 24
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    gls = jnp.asarray([[np.exp(-0.5 * abs(i - j)) * base for j in range(n_shells)] for i in range(n_shells)])
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    z0 = jnp.asarray(np.random.default_rng(555).standard_normal((n_shells, n_real)))

    om0 = 0.31
    edges, chi, z_eff, h, _ = _flat_shells(n_shells, 2.0, om0)
    w_lens = jnp.ones_like(chi)
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    chi_src = jnp.linspace(0.05, float(edges[-1]) * 0.98, 25)
    nz = jnp.stack([
        jnp.exp(-0.5 * ((chi_src - 0.35 * edges[-1]) / (0.15 * edges[-1])) ** 2),
        jnp.exp(-0.5 * ((chi_src - 0.75 * edges[-1]) / (0.20 * edges[-1])) ** 2),
    ])
    geometry = (z_eff, w_lens, chi, h, om0)

    def stacked(z, return_shells=True):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax, grid=grid)
        return lensing.born_lensing(
            deltas, *geometry, chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb, return_shells=return_shells
        )

    def streamed(z, **kw):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(alms, variances, *geometry, nside=nside, lmax=lmax, grid=grid, **kw)

    r_stk = jax.jit(lambda z: stacked(z, True))(z0)
    r_stk_ns = jax.jit(lambda z: stacked(z, False))(z0)
    r_str = jax.jit(lambda z: streamed(z, chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb))(z0)
    np.testing.assert_allclose(np.asarray(r_str.kappa_sources), np.asarray(r_stk.kappa_sources), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(r_stk_ns.kappa_sources), np.asarray(r_stk.kappa_sources), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(r_str.kappa_cmb), np.asarray(r_stk.kappa_cmb), rtol=1e-12, atol=1e-14)

    # At the last shell plane, the last shell's own front half lenses
    k_last = jax.jit(lambda z: streamed(z).kappa_sources)(z0)
    np.testing.assert_allclose(np.asarray(k_last), np.asarray(r_stk.kappa_shells[-1]), rtol=1e-12, atol=1e-14)

    g_stk = np.asarray(jax.jit(jax.grad(lambda z: jnp.mean(stacked(z, False).kappa_sources ** 2)))(z0))
    g_str = np.asarray(jax.jit(jax.grad(
        lambda z: jnp.mean(streamed(z, chi_sources=chi_src, nz_weights=nz).kappa_sources ** 2)
    ))(z0))
    np.testing.assert_allclose(g_str, g_stk, rtol=1e-12, atol=1e-13)
    assert float(np.linalg.norm(g_str[-1])) > 0.0


def _toy_gls(n_shells: int, lmax: int) -> np.ndarray:
    """Smooth SPD `(S, S, lmax + 1)` Gaussian shell spectra with nonzero distant-shell pairs."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[2:] = 2e-4 / (ell[2:] + 15.0) ** 1.3
    gls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.15 * i
        for j in range(n_shells):
            lag = abs(i - j)
            amp_j = 1.0 + 0.15 * j
            corr = np.exp(-0.5 * lag) * np.exp(-lag * ell / (3.5 * max(lmax, 1)))
            gls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return gls


def _latents_from_key(key: jax.Array, n_shells: int, lmax: int, dtype) -> jax.Array:
    """Materialize the exact per-shell white-noise draws used by `stream_born_*_from_key`."""
    keys = jax.random.split(key, n_shells)
    return jnp.stack([lognormal.white_noise_latents(k, lmax, dtype=dtype) for k in keys], axis=0)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 10), (0, 0), (None, 0)])
def test_stream_born_lensing_from_key_parity(grid: str, dtype, ncorr_cfg):
    """Exact parity of `stream_born_lensing_from_key` against `correlate_latents` + `stream_born_lensing`."""
    ncorr, l_cut = ncorr_cfg
    n_shells, nside, lmax = 6, 16, 24
    gls = jnp.asarray(_toy_gls(n_shells, lmax), dtype=jnp.float64)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T).astype(dtype)
    shifts = jnp.linspace(0.85, 1.15, n_shells, dtype=jnp.float64)

    om0 = 0.31
    edges, chi, z_eff, h, _ = _flat_shells(n_shells, 2.0, om0)
    w_lens = (edges[1:] - edges[:-1]) * h
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    chi_src = jnp.linspace(0.05, float(edges[-1]) * 0.98, 25)
    nz = jnp.stack([
        jnp.exp(-0.5 * ((chi_src - 0.35 * edges[-1]) / (0.15 * edges[-1])) ** 2),
        jnp.exp(-0.5 * ((chi_src - 0.75 * edges[-1]) / (0.20 * edges[-1])) ** 2),
    ])

    # Power-matched CMB tail
    shell_cls = gls
    w_cmb = lensing.born_weights(chi_cmb, z_eff, w_lens, chi, h, om0)
    cl_sh = jnp.einsum("i,j,ijl->l", w_cmb, w_cmb, shell_cls)
    ell = jnp.arange(lmax + 1, dtype=jnp.float64)
    cl_cmb_full = jnp.where(ell >= 2, 1.8 * cl_sh, 0.0)

    key = jax.random.PRNGKey(2026)
    tail_key = jax.random.PRNGKey(9001)
    gl_ov = 1.5 if grid == "GL" else 1.0

    def ref_fn():
        z = _latents_from_key(key, n_shells, lmax, dtype)
        alms = lognormal.correlate_latents(
            gls, z, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=l_cut
        )
        return lensing.stream_born_lensing(
            alms, variances, z_eff, w_lens, chi, h, om0,
            nside=nside, lmax=lmax, shifts=shifts, grid=grid, gl_oversample=gl_ov,
            chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb,
            cl_cmb_full=cl_cmb_full, shell_cls=shell_cls,
            ncorr=ncorr, ncorr_full_below_ell=l_cut, tail_key=tail_key,
        )

    def key_fn():
        return lensing.stream_born_lensing_from_key(
            gls, key, z_eff, w_lens, chi, h, om0,
            ncorr=ncorr, ncorr_full_below_ell=l_cut,
            nside=nside, lmax=lmax, shifts=shifts, grid=grid, gl_oversample=gl_ov,
            dtype=dtype, chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb,
            cl_cmb_full=cl_cmb_full, shell_cls=shell_cls, tail_key=tail_key,
        )

    res_ref = jax.jit(ref_fn)()
    res_jit = jax.jit(key_fn)()
    assert res_jit.kappa_shells is None
    assert res_jit.kappa_sources.dtype == dtype
    assert res_jit.kappa_cmb.dtype == dtype

    rtol = 1e-12 if dtype == jnp.float64 else 1e-5
    atol = 1e-13 if dtype == jnp.float64 else 1e-6
    np.testing.assert_allclose(
        np.asarray(res_jit.kappa_sources), np.asarray(res_ref.kappa_sources), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(res_jit.kappa_cmb), np.asarray(res_ref.kappa_cmb), rtol=rtol, atol=atol
    )

    # Verify eager execution matches jitted execution identically on one representative hybrid config
    if ncorr_cfg == (2, 10) and dtype == jnp.float64:
        res_eager = key_fn()
        np.testing.assert_allclose(
            np.asarray(res_eager.kappa_sources), np.asarray(res_ref.kappa_sources), rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            np.asarray(res_eager.kappa_cmb), np.asarray(res_ref.kappa_cmb), rtol=1e-12, atol=1e-13
        )


@pytest.mark.parametrize("grid", ["healpix", "GL"])
@pytest.mark.parametrize("quadrature", [True, False])
def test_stream_born_lensing_from_key_gen_lmax_and_quadrature(grid: str, quadrature: bool):
    """Parity for `gen_lmax > lmax`, `quadrature=True/False`, default last-shell mode, and 1D/2D convergence."""
    n_shells, nside, l_out, l_gen = 5, 16, 16, 24
    ncorr, l_cut = 2, 8
    gls = jnp.asarray(_toy_gls(n_shells, l_gen), dtype=jnp.float64)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    om0 = 0.31
    edges, chi, z_eff, h, _ = _flat_shells(n_shells, 2.0, om0)
    w_lens = (edges[1:] - edges[:-1]) * h
    key = jax.random.PRNGKey(31415)

    z = _latents_from_key(key, n_shells, l_gen, jnp.float64)
    alms = lognormal.correlate_latents(gls, z, lmax=l_gen, ncorr=ncorr, ncorr_full_below_ell=l_cut)

    # Default last-shell mode (nz_weights=None, chi_cmb=None) exercises the quadrature=False last-shell drop
    res_ref = jax.jit(
        lambda: lensing.stream_born_lensing(
            alms, variances, z_eff, w_lens, chi, h, om0,
            nside=nside, lmax=l_out, grid=grid, gl_oversample=1.25, quadrature=quadrature,
        )
    )()
    res_key = jax.jit(
        lambda: lensing.stream_born_lensing_from_key(
            gls, key, z_eff, w_lens, chi, h, om0,
            ncorr=ncorr, ncorr_full_below_ell=l_cut,
            nside=nside, lmax=l_out, grid=grid, gl_oversample=1.25, quadrature=quadrature,
        )
    )()
    np.testing.assert_allclose(
        np.asarray(res_key.kappa_sources), np.asarray(res_ref.kappa_sources), rtol=1e-12, atol=1e-13
    )
    assert res_key.kappa_cmb is None

    # Direct stream_born_convergence_from_key with 1D weights and explicit gen_lmax
    w1d = jnp.asarray([0.1, 0.25, 0.3, 0.2, 0.15], dtype=jnp.float64)
    k_ref = jax.jit(
        lambda: lensing.stream_born_convergence(
            alms, variances, w1d, nside=nside, lmax=l_out, grid=grid, gl_oversample=1.25
        )
    )()
    k_key = jax.jit(
        lambda: lensing.stream_born_convergence_from_key(
            gls, key, w1d, ncorr=ncorr, ncorr_full_below_ell=l_cut,
            nside=nside, lmax=l_out, gen_lmax=l_gen, grid=grid, gl_oversample=1.25,
        )
    )()
    np.testing.assert_allclose(np.asarray(k_key), np.asarray(k_ref), rtol=1e-12, atol=1e-13)


def test_kappa_to_shear_pixel_weighted_default_accuracy_and_glass_parity():
    nside = 64
    lmax = 2 * nside
    rng = np.random.default_rng(17)
    alm = sht.almxfl(sht.real_to_complex_alm(jnp.asarray(rng.standard_normal((lmax + 1) ** 2)), lmax), (np.arange(lmax + 1) > 0) / (np.arange(lmax + 1) + 5.0) ** 1.5)
    kappa = np.asarray(sht.alm2map(jnp.asarray(alm), nside, lmax=lmax, spin=0))

    gamma_true = np.asarray(
        sht.alm2map(lensing.kappa_alm_to_shear_alm(jnp.asarray(alm), lmax=lmax), nside, lmax=lmax, spin=2)
    )
    rms_true = float(np.sqrt(np.mean(gamma_true**2)))
    (gamma_glass,) = glass.from_convergence(kappa, lmax=lmax, shear=True, discretized=False)
    if not sht.has_pixel_weights(nside):
        pytest.skip(f"HEALPix pixel weights for nside={nside} not available locally")

    # Default: pixel weights + niter=1 -> >10x more accurate than niter=0 with 3 SHTs
    gamma_default = np.asarray(jax.jit(lambda k: lensing.kappa_to_shear(k, lmax=lmax))(jnp.asarray(kappa)))
    err_default = float(np.sqrt(np.mean((gamma_default - gamma_true) ** 2))) / rms_true

    # niter=0 + pixel weights matches GLASS bit-for-bit (~1e-13)
    gamma_pix0 = np.asarray(
        jax.jit(lambda k: lensing.kappa_to_shear(k, lmax=lmax, niter=0, weights="pixel"))(jnp.asarray(kappa))
    )
    err_pix0 = float(np.sqrt(np.mean((gamma_pix0 - gamma_true) ** 2))) / rms_true
    assert err_default < 2e-5, f"Expected <2e-5 RMS error at nside=64 with pixel+niter=1, got {err_default}"
    assert err_default < err_pix0 / 10.0, f"Expected pixel+niter=1 ({err_default}) << pixel+niter=0 ({err_pix0})"
    np.testing.assert_allclose(gamma_pix0[0], gamma_glass.real, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(gamma_pix0[1], gamma_glass.imag, rtol=1e-12, atol=1e-13)


def test_camb_matter_shell_cls_accepts_sparse_3pt_windows():
    zb = np.array([0.05, 0.25, 0.45, 0.65])
    sparse = theory.linear_windows(zb, dz=None)
    dense = theory.linear_windows(zb, dz=1e-3)
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122)
    pars.InitPower.set_params(As=2e-9, ns=0.965)
    pars.NonLinear = camb.model.NonLinear_none

    cls_sp = lensing.camb_matter_shell_cls(pars, 32, sparse, target="delta_cdm")
    cls_dn = lensing.camb_matter_shell_cls(pars, 32, dense, target="delta_cdm")
    assert cls_sp.shape == (2, 2, 33)
    assert np.all(np.isfinite(cls_sp))
    np.testing.assert_allclose(cls_sp[:, :, 2:], cls_dn[:, :, 2:], rtol=5e-3, atol=1e-12)


def _flat_geometry(n_shells: int, chi_max: float = 1.6, omega_m0: float = 0.31):
    edges = jnp.linspace(0.0, chi_max, n_shells + 1, dtype=jnp.float64)
    chi = 0.5 * (edges[:-1] + edges[1:])
    z_grid = jnp.linspace(0.0, 4.0, 2001, dtype=jnp.float64)
    chi_grid, h_grid = theory.distance_and_hubble(theory.Cosmology(omega_m=omega_m0), z_grid)
    z_eff = jnp.interp(chi, chi_grid, z_grid)
    h = jnp.interp(chi, chi_grid, h_grid)
    w_lens = (edges[1:] - edges[:-1]) * h
    return z_eff, w_lens, chi, h, omega_m0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 10), (None, 0)])
def test_stream_born_return_alm_cpu_and_traced_parity(dtype, ncorr_cfg):
    ncorr, l_cut = ncorr_cfg
    # Use 10 shells so ncorr=None exercises the k > 8 fori_loop path!
    n_shells, lmax = 10, 24
    gls = jnp.asarray(_toy_gls(n_shells, lmax), dtype=jnp.float64)
    shifts = jnp.linspace(0.9, 1.1, n_shells, dtype=jnp.float64)
    z_eff, w_lens, chi, h, om0 = _flat_geometry(n_shells)
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    chi_src = jnp.linspace(0.1, float(chi[-1]) * 0.95, 20)
    nz = jnp.stack([
        jnp.exp(-0.5 * ((chi_src - 0.4 * chi[-1]) / (0.18 * chi[-1])) ** 2),
        jnp.exp(-0.5 * ((chi_src - 0.75 * chi[-1]) / (0.20 * chi[-1])) ** 2),
    ])
    w_cmb = lensing.born_weights(chi_cmb, z_eff, w_lens, chi, h, om0)
    cl_sh = jnp.einsum("i,j,ijl->l", w_cmb, w_cmb, gls)
    ell = jnp.arange(lmax + 1, dtype=jnp.float64)
    cl_cmb_full = jnp.where(ell >= 2, 1.6 * cl_sh, 0.0)
    key = jax.random.PRNGKey(77)
    tail_key = jax.random.PRNGKey(88)

    res_map = lensing.stream_born_lensing_from_key(
        gls, key, z_eff, w_lens, chi, h, om0,
        ncorr=ncorr, ncorr_full_below_ell=l_cut, lmax=lmax, shifts=shifts,
        grid="GL", gl_oversample=1.5, dtype=dtype,
        chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb,
        cl_cmb_full=cl_cmb_full, shell_cls=gls, tail_key=tail_key,
        nthreads=4, return_alm=False, device="cpu",
    )
    res_alm = lensing.stream_born_lensing_from_key(
        gls, key, z_eff, w_lens, chi, h, om0,
        ncorr=ncorr, ncorr_full_below_ell=l_cut, lmax=lmax, shifts=shifts,
        grid="GL", gl_oversample=1.5, dtype=dtype,
        chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb,
        cl_cmb_full=cl_cmb_full, shell_cls=gls, tail_key=tail_key,
        nthreads=4, return_alm=True, device="cpu",
    )
    with jax.default_device(jax.devices("cpu")[0]):
        res_alm_jit = jax.jit(
            lambda g: lensing.stream_born_lensing_from_key(
                g, key, z_eff, w_lens, chi, h, om0,
                ncorr=ncorr, ncorr_full_below_ell=l_cut, lmax=lmax, shifts=shifts,
                grid="GL", gl_oversample=1.5, dtype=dtype,
                chi_sources=chi_src, nz_weights=nz, chi_cmb=chi_cmb,
                cl_cmb_full=cl_cmb_full, shell_cls=g, tail_key=tail_key,
                nthreads=1, return_alm=True,
            )
        )(jnp.asarray(gls))

    ref_src_alm = jnp.stack([sht.map2alm_gl(m, lmax, spin=0) for m in res_map.kappa_sources], axis=0)
    ref_cmb_alm = sht.map2alm_gl(res_map.kappa_cmb, lmax, spin=0)

    rtol = 1e-11 if dtype == jnp.float64 else 2e-5
    atol = 1e-12 if dtype == jnp.float64 else 2e-6
    np.testing.assert_allclose(np.asarray(res_alm.kappa_sources), np.asarray(ref_src_alm), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(res_alm.kappa_cmb), np.asarray(ref_cmb_alm), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(res_alm_jit.kappa_sources), np.asarray(ref_src_alm), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(res_alm_jit.kappa_cmb), np.asarray(ref_cmb_alm), rtol=rtol, atol=atol)


def test_stream_born_return_alm_ncorr_none_grad():
    """Verify jax.grad works cleanly through k > 8 fori_loop and return_alm=True."""
    n_shells, lmax = 10, 16
    with jax.default_device(jax.devices("cpu")[0]):
        gls = jnp.asarray(_toy_gls(n_shells, lmax), dtype=jnp.float64)
        w = jnp.linspace(0.05, 0.25, n_shells, dtype=jnp.float64)
        key = jax.random.PRNGKey(99)

        def loss(weights):
            alm = lensing.stream_born_convergence_from_key(
                gls, key, weights, ncorr=None, lmax=lmax, grid="GL", gl_oversample=1.25, return_alm=True
            )
            return jnp.sum(jnp.abs(alm) ** 2)

        g = jax.grad(loss)(w)
        eps = 1e-6
        fd = np.array([(float(loss(w.at[i].add(eps))) - float(loss(w.at[i].add(-eps)))) / (2 * eps) for i in range(n_shells)])
    np.testing.assert_allclose(np.asarray(g), fd, rtol=1e-5, atol=1e-8)
