"""Unit tests for CMB synthesis, lensing remapping, and full-sky quadratic estimator."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.fields import cmb, sht

pytestmark = pytest.mark.decision("astrophysics_and_cmb.cmb_lensing_estimator")

jax.config.update("jax_enable_x64", True)


def _toy_spectra(lmax: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ls = np.arange(lmax + 1, dtype=np.float64)
    on = ls >= 2
    cl_w = {
        "tt": np.where(on, 1.0 / (ls + 6.0) ** 2, 0.0),
        "ee": np.where(on, 0.12 / (ls + 6.0) ** 2, 0.0),
        "te": np.where(on, 0.18 / (ls + 6.0) ** 2, 0.0),
        "bb": np.where(on, 0.005 / (ls + 6.0) ** 2, 0.0),
    }
    cl_t = {
        "tt": cl_w["tt"] + np.where(on, 2e-3, 0.0),
        "ee": cl_w["ee"] + np.where(on, 1e-3, 0.0),
        "te": cl_w["te"].copy(),
        "bb": cl_w["bb"] + np.where(on, 1e-3, 0.0),
    }
    return cl_w, cl_t


@pytest.mark.parametrize("spin", [1, 3])
def test_sht_odd_spin_adjoint(spin: int):
    nside, lmax = 16, 24
    rng = np.random.default_rng(10 + spin)
    nalm = sht.nalm(lmax)
    alm = (rng.standard_normal((2, nalm)) + 1j * rng.standard_normal((2, nalm))) / np.sqrt(2.0)
    ell, m = sht.alm_ell_m(lmax)
    alm[:, m == 0] = rng.standard_normal((2, int(np.sum(m == 0))))
    alm[:, ell < spin] = 0.0
    alm_j = jnp.asarray(alm)

    maps = jnp.asarray(rng.standard_normal((2, sht.nside2npix(nside))))
    lhs = jnp.sum(sht.alm2map(alm_j, nside, lmax=lmax, spin=spin) * maps)
    rhs = sht.alm_inner_product(alm_j, sht.adjoint_alm2map(maps, lmax, spin=spin), lmax=lmax)
    np.testing.assert_allclose(float(lhs), float(rhs), rtol=1e-13, atol=1e-13)


def test_cmb_alm_correlation_and_latents():
    lmax = 32
    cl_w, _ = _toy_spectra(lmax)
    key = jax.random.key(0)
    z = jax.random.normal(key, (3, (lmax + 1) ** 2))
    alm_z = cmb.cmb_alm(cl_w["tt"], cl_w["ee"], cl_w["te"], cl_w["bb"], latents=z)
    alm_k = cmb.cmb_alm(cl_w["tt"], cl_w["ee"], cl_w["te"], cl_w["bb"], key=key, lmax=lmax)
    assert alm_z.shape == (3, sht.nalm(lmax))
    np.testing.assert_allclose(np.asarray(alm_z), np.asarray(alm_k), rtol=1e-14, atol=1e-14)

    t_only = cmb.cmb_alm(cl_w["tt"], latents=z[0])
    assert t_only.shape == (sht.nalm(lmax),)
    np.testing.assert_allclose(np.asarray(t_only), np.asarray(alm_z[0]), rtol=1e-14, atol=1e-14)


def test_lens_cmb_zero_deflection_and_map_vs_alm():
    nside, lmax = 16, 24
    cl_w, _ = _toy_spectra(lmax)
    alm = cmb.cmb_alm(cl_w["tt"], cl_w["ee"], cl_w["te"], np.zeros(lmax + 1), key=jax.random.key(1), lmax=lmax)
    zero_k = jnp.zeros(sht.nalm(lmax), dtype=jnp.complex128)
    lensed = cmb.lens_cmb(alm, zero_k, nside=nside, kappa_is_alm=True, epsilon=1e-12)
    t_ref = sht.alm2map(alm[0], nside, lmax=lmax, spin=0)
    qu_ref = sht.alm2map(alm[1:], nside, lmax=lmax, spin=2)
    np.testing.assert_allclose(np.asarray(lensed[0]), np.asarray(t_ref), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(lensed[1:]), np.asarray(qu_ref), rtol=1e-10, atol=1e-10)

    # Temperature-only matches component 0
    ls = np.arange(lmax + 1, dtype=np.float64)
    kap_alm = cmb.gaussian_alm(np.where((ls >= 2) & (ls <= 10), 1e-4, 0.0), key=jax.random.key(2), lmax=lmax)
    kap_map = sht.alm2map(kap_alm, nside, lmax=lmax, spin=0)
    l_pol = cmb.lens_cmb(alm, kap_alm, nside=nside, kappa_is_alm=True, epsilon=1e-10)
    l_t = cmb.lens_cmb(alm[0], kap_alm, nside=nside, kappa_is_alm=True, epsilon=1e-10)
    l_map = cmb.lens_cmb(alm[0], kap_map, lmax_kappa=lmax, epsilon=1e-10)
    np.testing.assert_allclose(np.asarray(l_t), np.asarray(l_pol[0]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(l_t), np.asarray(l_map), rtol=1e-3, atol=1e-3)


def test_qe_response_n0_optimality_and_unmatched():
    lmax_c, lmax_o = 32, 24
    cl_w, cl_t = _toy_spectra(lmax_c)
    r_tt, n_tt = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=4, lmax_out=lmax_o, estimator="tt")
    _r_pol, n_pol = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=4, lmax_out=lmax_o, estimator="pol")
    r_gmv, n_gmv = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=4, lmax_out=lmax_o, estimator="gmv")

    assert np.all(r_tt[:2] == 0.0) and np.all(n_tt[:2] == 0.0)
    assert np.all(n_gmv[2:] > 0.0)
    # GMV strictly improves on both TT and polarization alone
    assert np.all(n_gmv[2:] <= n_tt[2:] * (1.0 + 1e-12))
    assert np.all(n_gmv[2:] <= n_pol[2:] * (1.0 + 1e-12))

    # Passing explicit matched cls_cmb and cls_ivfs agrees with the fast matched shortcut
    fal = cmb._build_ivf_filter_np(cl_t, 4, lmax_c, "gmv")
    r_exp, n_exp = cmb.qe_response_n0(
        cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=4, lmax_out=lmax_o, estimator="gmv", cls_cmb=cl_w, cls_ivfs=fal
    )
    np.testing.assert_allclose(r_exp, r_gmv, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(n_exp, n_gmv, rtol=1e-11, atol=1e-15)


@pytest.mark.parametrize("estimator", ["tt", "pol", "gmv"])
def test_reconstruct_gl_vs_healpix_and_shapes(estimator: str):
    nside, lmax_c, lmax_o = 32, 24, 16
    cl_w, cl_t = _toy_spectra(lmax_c)
    rk, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, estimator=estimator)
    alm = cmb.cmb_alm(cl_t["tt"], cl_t["ee"], cl_t["te"], cl_t["bb"], key=jax.random.key(3), lmax=lmax_c)
    inp = alm[0] if estimator == "tt" else (alm[1:] if estimator == "pol" else alm)

    k_gl = cmb.reconstruct_cmb_lensing(
        inp, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
        estimator=estimator, response=rk, input_is_alm=True, return_alm=True, grid="gl",
    )
    k_hp = cmb.reconstruct_cmb_lensing(
        inp, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
        estimator=estimator, response=rk, input_is_alm=True, return_alm=True, grid="healpix", nside_qe=nside,
    )
    assert k_gl.shape == (sht.nalm(lmax_o),)
    assert np.linalg.norm(np.asarray(k_gl - k_hp)) / np.linalg.norm(np.asarray(k_gl)) < 5e-3


@pytest.mark.parametrize("estimator", ["tt", "gmv"])
def test_end_to_end_gradients_vs_fd(estimator: str):
    nside, lmax_c, lmax_o = 16, 16, 12
    cl_w, cl_t = _toy_spectra(lmax_c)
    ls = np.arange(lmax_c + 1, dtype=np.float64)
    bl = jnp.asarray(np.exp(-0.5 * ls * (ls + 1.0) * np.deg2rad(1.5) ** 2))
    rk, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, estimator=estimator)
    rk_j = jnp.asarray(rk)

    ka, kk, kf, kw = jax.random.split(jax.random.key(11), 4)
    alm_u = cmb.cmb_alm(cl_w["tt"], cl_w["ee"], cl_w["te"], cl_w["bb"], key=ka, lmax=lmax_c)
    u0 = sht.complex_alm_to_real(alm_u, lmax_c)
    kap = cmb.gaussian_map(np.where((ls >= 2) & (ls <= 8), 1e-4, 0.0), nside, key=kk, lmax=lmax_c)
    fg = jax.random.normal(kf, (sht.nside2npix(nside),)) * 1e-3
    w = cmb.gaussian_alm(np.ones(lmax_o + 1), key=kw, lmax=lmax_o)

    def loss(kap_in, fg_in, u_in):
        u = sht.real_to_complex_alm(u_in, lmax_c)
        lm = cmb.lens_cmb(u[0] if estimator == "tt" else u, kap_in, nside=nside, lmax_cmb=lmax_c, lmax_kappa=lmax_c, epsilon=1e-10)
        om = cmb.observe_cmb_maps(lm, beam_ell=bl, foreground=fg_in, lmax=lmax_c)
        kh = cmb.reconstruct_cmb_lensing(
            om, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
            estimator=estimator, beam_ell=bl, response=rk_j, return_alm=True,
        )
        return sht.alm_inner_product(kh, w, lmax=lmax_o)

    gk, gf, gu = jax.grad(loss, argnums=(0, 1, 2))(kap, fg, u0)
    rng = np.random.default_rng(5)
    dk = jnp.asarray(rng.standard_normal(kap.shape)) * 1e-6
    df = jnp.asarray(rng.standard_normal(fg.shape)) * 1e-6
    du = jnp.asarray(rng.standard_normal(u0.shape)) * 1e-6
    for ad, fd in (
        (jnp.sum(gk * dk), (loss(kap + dk, fg, u0) - loss(kap - dk, fg, u0)) / 2.0),
        (jnp.sum(gf * df), (loss(kap, fg + df, u0) - loss(kap, fg - df, u0)) / 2.0),
        (jnp.sum(gu * du), (loss(kap, fg, u0 + du) - loss(kap, fg, u0 - du)) / 2.0),
    ):
        assert abs(float(ad - fd)) / abs(float(fd)) < 1e-7


def test_hardened_nulls_exact_source_and_profile_scale_invariance():
    lmax_c, lmax_o = 32, 16
    cl_w, cl_t = _toy_spectra(lmax_c)
    ls = np.arange(lmax_c + 1, dtype=np.float64)
    profile = np.exp(-0.5 * ls * (ls + 1.0) * np.deg2rad(1.8) ** 2)

    # Single source at the north pole: a_{lm} = u_l * sqrt((2l+1)/(4pi)) * delta_{m0}
    ell, m = sht.alm_ell_m(lmax_c)
    delta_alm = np.where(m == 0, np.sqrt((2.0 * ell + 1.0) / (4.0 * np.pi)), 0.0).astype(np.complex128)
    for prof in (None, profile):
        src_alm = jnp.asarray(delta_alm if prof is None else delta_alm * prof[ell])
        r_plain, n_plain = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, estimator="tt")
        r_mat, r_bh, n_bh = cmb.qe_hardened_response_n0(
            cl_w, cl_t, profile_ell=prof, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o
        )
        assert r_mat.shape == (2, 2, lmax_o + 1)
        assert np.all(r_bh[:2] == 0.0) and np.all(n_bh[:2] == 0.0)
        assert np.all(n_bh[2:] >= n_plain[2:] * (1.0 - 1e-12))

        kh_plain = cmb.reconstruct_cmb_lensing(
            src_alm, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
            estimator="tt", response=r_plain, input_is_alm=True, return_alm=True, grid="gl",
        )
        kh_bh = cmb.reconstruct_cmb_lensing_hardened(
            src_alm, cl_w, cl_t, profile_ell=prof, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
            response_matrix=r_mat, input_is_alm=True, return_alm=True, grid="gl",
        )
        rel = float(np.linalg.norm(np.asarray(kh_bh)) / np.linalg.norm(np.asarray(kh_plain)))
        assert rel < 1e-12

    # Overall scaling of profile_ell leaves hardened response, N0, and reconstruction invariant
    r_mat1, r_bh1, n_bh1 = cmb.qe_hardened_response_n0(
        cl_w, cl_t, profile_ell=profile, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o
    )
    r_mat2, r_bh2, n_bh2 = cmb.qe_hardened_response_n0(
        cl_w, cl_t, profile_ell=3.7 * profile, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o
    )
    np.testing.assert_allclose(r_bh2, r_bh1, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(n_bh2, n_bh1, rtol=1e-13, atol=1e-15)
    t_alm = cmb.gaussian_alm(cl_t["tt"], key=jax.random.key(9), lmax=lmax_c)
    k1 = cmb.reconstruct_cmb_lensing_hardened(
        t_alm, cl_w, cl_t, profile_ell=profile, response_matrix=r_mat1,
        lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, input_is_alm=True, return_alm=True,
    )
    k2 = cmb.reconstruct_cmb_lensing_hardened(
        t_alm, cl_w, cl_t, profile_ell=3.7 * profile, response_matrix=r_mat2,
        lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, input_is_alm=True, return_alm=True,
    )
    np.testing.assert_allclose(np.asarray(k2), np.asarray(k1), rtol=1e-13, atol=1e-15)


def test_gradient_cleaned_reduces_to_plain_tt():
    lmax_c, lmax_o = 32, 16
    cl_w, cl_t = _toy_spectra(lmax_c)
    r1, n1 = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, estimator="tt")
    r2, n2 = cmb.qe_response_n0(
        cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
        estimator="tt", cls_total_grad=cl_t, cls_total_cross=cl_t,
    )
    np.testing.assert_allclose(r2, r1, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(n2, n1, rtol=1e-13, atol=1e-15)

    t_alm = cmb.gaussian_alm(cl_t["tt"], key=jax.random.key(4), lmax=lmax_c)
    k1 = cmb.reconstruct_cmb_lensing(
        t_alm, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
        estimator="tt", response=r1, input_is_alm=True, return_alm=True,
    )
    k2 = cmb.reconstruct_cmb_lensing(
        t_alm, cl_w, cl_t, grad_map=t_alm, cls_total_grad=cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
        estimator="tt", response=r2, input_is_alm=True, return_alm=True,
    )
    np.testing.assert_allclose(np.asarray(k2), np.asarray(k1), rtol=1e-14, atol=1e-15)


def test_hardened_and_grad_cleaned_gradients_vs_fd():
    nside, lmax_c, lmax_o = 16, 16, 12
    cl_w, cl_t = _toy_spectra(lmax_c)
    ls = np.arange(lmax_c + 1, dtype=np.float64)
    cl_tg = {"tt": cl_w["tt"] + np.where(ls >= 2, 4e-3, 0.0)}
    cl_tx = {"tt": cl_w["tt"] + np.where(ls >= 2, 5e-4, 0.0)}
    bl = jnp.asarray(np.exp(-0.5 * ls * (ls + 1.0) * np.deg2rad(1.5) ** 2))
    prof = jnp.asarray(np.exp(-0.5 * ls * (ls + 1.0) * np.deg2rad(2.0) ** 2))

    ka, kk, kf, kg, kw = jax.random.split(jax.random.key(21), 5)
    t_unl = cmb.cmb_alm(cl_w["tt"], key=ka, lmax=lmax_c)
    kap = cmb.gaussian_map(np.where((ls >= 2) & (ls <= 8), 1e-4, 0.0), nside, key=kk, lmax=lmax_c)
    fg = jax.random.normal(kf, (sht.nside2npix(nside),)) * 1e-3
    n_g = jax.random.normal(kg, (sht.nside2npix(nside),)) * 1e-3
    w = cmb.gaussian_alm(np.ones(lmax_o + 1), key=kw, lmax=lmax_o)

    rng = np.random.default_rng(7)
    dk = jnp.asarray(rng.standard_normal(kap.shape)) * 1e-6
    df = jnp.asarray(rng.standard_normal(fg.shape)) * 1e-6
    dn = jnp.asarray(rng.standard_normal(n_g.shape)) * 1e-6

    for use_prof in (None, prof):
        r_mat, _, _ = cmb.qe_hardened_response_n0(
            cl_w, cl_t, profile_ell=use_prof, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o
        )
        r_mat_j = jnp.asarray(r_mat)

        def loss_bh(kap_in, fg_in, _prof=use_prof, _rm=r_mat_j):
            lm = cmb.lens_cmb(t_unl, kap_in, nside=nside, lmax_cmb=lmax_c, lmax_kappa=lmax_c, epsilon=1e-10)
            om = cmb.observe_cmb_maps(lm, beam_ell=bl, foreground=fg_in, lmax=lmax_c)
            kh = cmb.reconstruct_cmb_lensing_hardened(
                om, cl_w, cl_t, profile_ell=_prof, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
                beam_ell=bl, response_matrix=_rm, return_alm=True,
            )
            return sht.alm_inner_product(kh, w, lmax=lmax_o)

        gk, gf = jax.grad(loss_bh, argnums=(0, 1))(kap, fg)
        for ad, fd in (
            (jnp.sum(gk * dk), (loss_bh(kap + dk, fg) - loss_bh(kap - dk, fg)) / 2.0),
            (jnp.sum(gf * df), (loss_bh(kap, fg + df) - loss_bh(kap, fg - df)) / 2.0),
        ):
            assert abs(float(ad - fd)) / abs(float(fd)) < 1e-7

    r_gc, _ = cmb.qe_response_n0(
        cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o,
        estimator="tt", cls_total_grad=cl_tg, cls_total_cross=cl_tx,
    )
    r_gc_j = jnp.asarray(r_gc)

    def loss_gc(kap_in, fg_in, ng_in):
        lm = cmb.lens_cmb(t_unl, kap_in, nside=nside, lmax_cmb=lmax_c, lmax_kappa=lmax_c, epsilon=1e-10)
        om = cmb.observe_cmb_maps(lm, beam_ell=bl, foreground=fg_in, lmax=lmax_c)
        gm = cmb.observe_cmb_maps(lm, beam_ell=bl, foreground=ng_in, lmax=lmax_c)
        kh = cmb.reconstruct_cmb_lensing(
            om, cl_w, cl_t, grad_map=gm, cls_total_grad=cl_tg, beam_ell=bl, beam_grad_ell=bl,
            lmax_cmb=lmax_c, lmin_cmb=2, lmax_out=lmax_o, estimator="tt", response=r_gc_j, return_alm=True,
        )
        return sht.alm_inner_product(kh, w, lmax=lmax_o)

    gk, gf, gn = jax.grad(loss_gc, argnums=(0, 1, 2))(kap, fg, n_g)
    for ad, fd in (
        (jnp.sum(gk * dk), (loss_gc(kap + dk, fg, n_g) - loss_gc(kap - dk, fg, n_g)) / 2.0),
        (jnp.sum(gf * df), (loss_gc(kap, fg + df, n_g) - loss_gc(kap, fg - df, n_g)) / 2.0),
        (jnp.sum(gn * dn), (loss_gc(kap, fg, n_g + dn) - loss_gc(kap, fg, n_g - dn)) / 2.0),
    ):
        assert abs(float(ad - fd)) / abs(float(fd)) < 1e-7
