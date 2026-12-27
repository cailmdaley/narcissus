"""Tests for tomographic angular power spectra and their real-space transforms (`narcissus.cosmology.spectra`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import eval_jacobi, eval_legendre, lpmv, spherical_jn

from narcissus.cosmology import spectra, theory

pytestmark = pytest.mark.decision("theory_and_spectra.tomographic_spectra_projection")

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(m_nu=0.0)
Z = np.linspace(0.0, 3.0, 301)
Z_FINE = np.linspace(0.0, 1.0, 1001)
NZ_LENS = np.exp(-0.5 * ((Z - 0.5) / 0.05) ** 2)[None]
NZ_SRC = np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2)[None]


def _pk_lin(cosmo, k, z):
    return theory.linear_matter_power(cosmo, k, z)


def _pk_nl(cosmo, k, z):
    return theory.nonlinear_matter_power(cosmo, k, z)


def _tracers(**kw):
    return [
        spectra.NumberCounts(Z, NZ_LENS, bias=1.5, rsd=True, magnification_slope=0.6, **kw),
        spectra.WeakLensing(Z, NZ_SRC, a1=1.0),
        spectra.CMBLensing(),
    ]


def _bessel(ell, x, der):
    j = spherical_jn(ell, x)
    if der == 0:
        return j
    if der == -1:
        return j / x**2
    return -2.0 / x * spherical_jn(ell, x, derivative=True) - (1.0 - ell * (ell + 1) / x**2) * j


def test_nonlimber_matches_brute_force_projection():
    """With a separable linear spectrum the FFTLog path is the exact projection."""
    ells = np.array([2, 10, 40])
    cl = np.asarray(spectra.angular_cls(COSMO, _tracers(), ells, _pk_lin, pk_lin_fn=_pk_lin, ell_limber=100))

    bg = spectra._background(COSMO, spectra._z_grid(4.0, 801, spectra.Z_CMB))
    tables = spectra._kernel_tables(_tracers(), bg)
    chi = np.linspace(0.5, 14500.0, 14500)
    k = np.geomspace(1e-5, 0.6, 2000)
    p0 = np.asarray(_pk_lin(COSMO, jnp.asarray(k), 0.0))
    for il, ell in enumerate(ells):
        transfer = np.zeros((3, k.size))
        for name, table in tables.items():
            f = np.stack([np.asarray(spectra._interp_cubic(chi, bg.chi, row * bg.growth)) for row in table])
            factor = spectra._ell_factor(name, np.array([ell]))[0]
            for i0 in range(0, k.size, 500):
                j = _bessel(ell, np.outer(k[i0 : i0 + 500], chi), spectra._DER[name])
                transfer[:, i0 : i0 + 500] += factor * (f @ j.T) * (chi[1] - chi[0])
        ref = (2.0 / np.pi) * np.trapezoid(k**2 * p0 * transfer[:, None] * transfer[None], k, axis=-1)
        scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
        assert np.all(np.abs(cl[:, :, il] - ref) <= 2e-3 * np.abs(ref) + 1e-3 * scale), (ell, cl[:, :, il] / ref - 1)


def test_nonlinear_power_on_thin_shells_matches_brute_force_projection():
    """Neighboring shells about 0.025 wide, with `sqrt(P(k, z1) P(k, z2))` integrated directly."""
    ells = np.array([2, 20, 80])
    centers, sigma = (0.3, 0.325), 0.01
    nz = np.stack([np.exp(-0.5 * ((Z_FINE - c) / sigma) ** 2) for c in centers])
    shells = [spectra.NumberCounts(Z_FINE, nz)]
    cl = np.asarray(spectra.angular_cls(COSMO, shells, ells, _pk_nl, pk_lin_fn=_pk_lin, ell_limber=100))

    bg = spectra._background(COSMO, spectra._z_grid(4.0, 801, None))
    table = spectra._kernel_tables(shells, bg)["density"]
    z = np.linspace(0.24, 0.385, 600)
    chi = np.interp(z, bg.z, bg.chi)
    f = np.stack([np.asarray(spectra._interp_cubic(chi, bg.chi, row)) for row in table]) * np.gradient(chi)
    k = np.arange(2.5e-4, 1.5, 5e-4)
    sqrt_p = np.sqrt(np.asarray(_pk_nl(COSMO, jnp.broadcast_to(jnp.asarray(k), (z.size, k.size)), jnp.asarray(z))))
    for il, ell in enumerate(ells):
        transfer = f @ (sqrt_p * spherical_jn(ell, np.outer(chi, k)))
        ref = (2.0 / np.pi) * (transfer * k**2 * 5e-4) @ transfer.T
        scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
        assert np.all(np.abs(cl[:, :, il] - ref) <= 4e-3 * scale), (ell, (cl[:, :, il] - ref) / scale)


def test_limber_converges_to_exact_at_high_ell():
    ells = np.array([150, 200])
    exact = spectra.angular_cls(COSMO, _tracers(), ells, _pk_lin)
    limber = spectra.angular_cls(COSMO, _tracers(), ells, _pk_lin, ell_limber=-1)
    np.testing.assert_allclose(limber, exact, rtol=2e-2)
    assert not np.allclose(limber, exact, rtol=1e-5)


def test_spectra_symmetric_and_shaped():
    ells = np.arange(2, 60)
    cl = np.asarray(spectra.angular_cls(COSMO, _tracers(), ells, _pk_nl, pk_lin_fn=_pk_lin))
    assert cl.shape == (3, 3, ells.size)
    np.testing.assert_allclose(cl, np.swapaxes(cl, 0, 1), rtol=1e-12)
    assert np.all(np.diagonal(cl, axis1=0, axis2=1) > 0)


def test_node_interpolation_matches_direct_evaluation():
    ells = np.arange(2, 3001)
    dense = np.asarray(spectra.angular_cls(COSMO, _tracers(), ells, _pk_nl))
    pick = np.array([2, 7, 33, 101, 517, 1234, 2999])
    direct = np.asarray(spectra.angular_cls(COSMO, _tracers(), pick, _pk_nl))
    np.testing.assert_allclose(dense[:, :, pick - 2], direct, rtol=2e-4)


def test_lensing_efficiency_of_a_single_source_plane():
    """A delta-function n(z) gives q = 3/2 Om (H0/c)^2 chi (chi_s - chi) / (a chi_s)."""
    z = np.linspace(0.0, 3.0, 3001)
    zs = 1.2
    nz = np.exp(-0.5 * ((z - zs) / 0.003) ** 2)[None]
    bg = spectra._background(COSMO, spectra._z_grid(3.0, 3001, None))
    q = np.asarray(spectra._lensing_efficiency(spectra._nz_on_grid(z, nz, bg.z), bg))[0]
    chi = np.asarray(bg.chi)
    chi_s = np.interp(zs, bg.z, chi)
    ref = np.asarray(bg.lens) * (1.0 + bg.z) * chi * np.clip(chi_s - chi, 0.0, None) / chi_s
    sel = bg.z < 1.1
    np.testing.assert_allclose(q[sel], ref[sel], rtol=1e-3, atol=1e-3 * ref.max())


def test_gradients_match_finite_differences():
    ells = np.array([5, 50, 300])

    def model(om, bias, dz, a_ia):
        cosmo = theory.Cosmology(omega_m=om, m_nu=0.0)
        tracers = [
            spectra.NumberCounts(Z + dz, NZ_LENS, bias=bias, rsd=True),
            spectra.WeakLensing(Z, NZ_SRC, a1=a_ia),
        ]
        return spectra.angular_cls(cosmo, tracers, ells, _pk_nl, pk_lin_fn=_pk_lin)

    args = (0.31, 1.5, 0.02, 0.8)
    reference = model(*args)

    def total(*a):
        return jnp.sum(model(*a) / reference)

    grads = jax.grad(total, argnums=(0, 1, 2, 3))(*args)
    for i, step in enumerate([1e-4, 1e-4, 1e-4, 1e-4]):
        up = list(args)
        dn = list(args)
        up[i] += step
        dn[i] -= step
        fd = (total(*up) - total(*dn)) / (2 * step)
        np.testing.assert_allclose(grads[i], fd, rtol=2e-3, atol=1e-6)


def test_tatt_without_quadratic_terms_is_nla():
    ells = np.array([10, 100, 1000])
    lens = spectra.NumberCounts(Z, NZ_LENS, bias=1.5)

    def cls(lens, **ia):
        tracers = [lens, spectra.WeakLensing(Z, NZ_SRC, a1=0.8, eta1=0.5, **ia)]
        return np.asarray(spectra.angular_cls(COSMO, tracers, ells, _pk_nl, pk_lin_fn=_pk_lin))

    nla = cls(lens)
    zero = cls(spectra.NumberCounts(Z, NZ_LENS, bias=1.5, b2=0.0, bs=0.0), a1delta=0.0, a2=0.0, eta2=-1.0)
    np.testing.assert_allclose(zero, nla, rtol=1e-12)
    tatt = cls(lens, a1delta=0.8, a2=-1.0)
    assert np.all(np.abs(tatt[1, 1] / nla[1, 1] - 1) > 1e-4)


def test_one_loop_bias_templates_match_direct_integration():
    """P_X(k) = 2 int d^3q / (2 pi)^3 P(q) P(|k - q|) K_X, by quadrature over (|q|, |k - q|).

    The auto-spectra of delta^2 and s^2 are less their k -> 0 limits 2 <K_X> sigma^4, where
    K_X at q_2 = -q_1 is 1, 2/3 and 4/9.
    """
    def p_lin(x):
        return np.asarray(_pk_lin(COSMO, jnp.ravel(jnp.asarray(x)), 0.0)).reshape(np.shape(x))

    k = np.logspace(-4, 2, 120)
    ours = spectra.one_loop_pk(k, jnp.asarray(p_lin(k)), ("d1d2", "d2d2", "d1s2", "d2s2", "s2s2"))
    gx, gw = np.polynomial.legendre.leggauss(200)
    q = np.geomspace(1e-4, 1e2, 3001)
    sigma4 = np.trapezoid(q**3 * p_lin(q) ** 2, np.log(q)) / (2 * np.pi**2)
    low_k = {"d1d2": 0.0, "d2d2": 2 * sigma4, "d1s2": 0.0, "d2s2": 4 / 3 * sigma4, "s2s2": 8 / 9 * sigma4}
    for kk in k[[40, 60, 80]]:  # 0.01, 0.1 and 1 Mpc^-1
        lo, hi = np.log(np.maximum(np.abs(kk - q), 1e-6)), np.log(kk + q)
        q1, q2 = q[:, None], np.exp(0.5 * (hi - lo)[:, None] * gx + 0.5 * (hi + lo)[:, None])
        mu = np.clip((kk**2 - q1**2 - q2**2) / (2 * q1 * q2), -1.0, 1.0)
        f2 = 5 / 7 + 0.5 * mu * (q1 / q2 + q2 / q1) + 2 / 7 * mu**2
        s = mu**2 - 1 / 3
        base = q1**2 * p_lin(q1) * q2**2 * p_lin(q2) * 0.5 * (hi - lo)[:, None] * gw
        for name, kernel in [("d1d2", f2), ("d2d2", 1.0), ("d1s2", f2 * s), ("d2s2", s), ("s2s2", s**2)]:
            ref = 2 * np.trapezoid(np.sum(base * kernel, axis=1), np.log(q)) / (4 * np.pi**2 * kk)
            value = np.asarray(ours[name])[k == kk][0]
            assert abs(value + low_k[name] - ref) < 1.5e-2 * abs(ref), (name, kk, (value + low_k[name]) / ref - 1)


def test_quadratic_bias_templates_vanish_on_large_scales():
    k = np.logspace(-4, 2, 120)
    templates = spectra.one_loop_pk(k, _pk_lin(COSMO, jnp.asarray(k), 0.0), ("d2d2", "d2s2", "s2s2"))
    for name, t in templates.items():
        assert abs(t[0]) < 1e-3 * np.max(np.abs(t)), name


def test_bias_terms_are_limber_integrals_of_the_templates_at_each_redshift():
    """The bias terms of C^gg and C^g gamma, whose templates `angular_cls` scales by D(z)^4 from z = 0, against
    Limber integrals of the templates computed from the linear power at each redshift."""
    ells = np.array([50, 200, 600])
    z = np.linspace(0.3, 0.7, 33)
    lens = np.exp(-0.5 * ((z - 0.5) / 0.05) ** 2)
    z_src = np.linspace(0.01, 2.0, 400)
    src = np.exp(-0.5 * ((z_src - 1.0) / 0.2) ** 2)
    b1, b2, bs, b3nl, bk2 = 1.5, 0.8, -0.4, 0.1, -4.0

    def ours(**bias):
        tracers = [spectra.NumberCounts(z, lens[None], bias=b1, **bias), spectra.WeakLensing(z_src, src[None])]
        cl = spectra.angular_cls(COSMO, tracers, ells, _pk_nl, pk_lin_fn=_pk_lin, ell_limber=-1)
        return np.asarray(cl[0, :2])

    chi = np.asarray(theory.comoving_distance(COSMO, z))
    hubble = np.asarray(theory.hubble_e(COSMO, z)) * 100 * COSMO.h / theory.C_KMS
    w_g = lens / np.trapezoid(lens, z) * hubble
    chi_s = np.asarray(theory.comoving_distance(COSMO, z_src))
    ratio = np.clip(1.0 - chi[:, None] / chi_s, 0.0, None)
    q = np.trapezoid(ratio * src, z_src, axis=1) / np.trapezoid(src, z_src)
    w_k = 1.5 * COSMO.omega_m * (100 * COSMO.h / theory.C_KMS) ** 2 * (1 + z) * chi * q
    f_ell = np.sqrt((ells + 2.0) * (ells + 1) * ells * (ells - 1)) / (ells + 0.5) ** 2  # shear over convergence

    k_t = np.geomspace(1e-4, 100.0, 480)
    limber = {}
    for i, zz in enumerate(z):
        lin = _pk_lin(COSMO, jnp.asarray(k_t), zz)
        rows = spectra.one_loop_pk(k_t, lin, ("d1d2", "d2d2", "d1s2", "d2s2", "s2s2", "sigma3")) | {"k2": k_t**2 * lin}
        for name, t in rows.items():
            limber.setdefault(name, []).append(np.interp(np.log((ells + 0.5) / chi[i]), np.log(k_t), np.asarray(t)))
    limber = {name: np.array(t) for name, t in limber.items()}

    def project(p, kernel):
        return np.trapezoid(p * (w_g * kernel / hubble / chi**2)[:, None], z, axis=0)

    base = ours()
    for bias, gg, gm in [
        ({"b2": b2}, b1 * b2 * limber["d1d2"] + b2**2 / 4 * limber["d2d2"], b2 / 2 * limber["d1d2"]),
        ({"bs": bs}, b1 * bs * limber["d1s2"] + bs**2 / 4 * limber["s2s2"], bs / 2 * limber["d1s2"]),
        ({"b3nl": b3nl}, 2 * b1 * b3nl * limber["sigma3"], b3nl * limber["sigma3"]),
        ({"bk2": bk2}, 2 * b1 * bk2 * limber["k2"], bk2 * limber["k2"]),
    ]:
        term = ours(**bias) - base
        np.testing.assert_allclose(term[0], project(gg, w_g), rtol=2e-2, err_msg=str(bias))
        np.testing.assert_allclose(term[1], project(gm, w_k) * f_ell, rtol=2e-2, err_msg=str(bias))
    both = ours(b2=b2, bs=bs) - ours(b2=b2) - ours(bs=bs) + base
    np.testing.assert_allclose(both[0], project(b2 * bs / 2 * limber["d2s2"], w_g), rtol=2e-2)


def test_residual_shot_noise_of_a_poisson_sample_is_one_over_n():
    """P = 1 / n_3D, with n_3D = N n(z) H / (c chi^2) for N galaxies per steradian, projects to 1 / N at every ell."""
    z = np.linspace(0.2, 1.2, 501)
    nz = np.stack([1.0 + 0.5 * np.sin(3 * z), np.exp(-0.5 * ((z - 0.7) / 0.3) ** 2)])
    chi = np.asarray(theory.comoving_distance(COSMO, z))
    h_over_c = np.asarray(theory.hubble_e(COSMO, z)) * 100 * COSMO.h / theory.C_KMS
    n = nz / np.trapezoid(nz, z, axis=-1)[:, None]
    per_sr = np.array([1e6, 4e6])
    p_shot = chi**2 / (per_sr[:, None] * n * h_over_c)
    ells = np.array([2, 30, 1000])
    kw = dict(z_max=1.5, n_z=1501)
    without = spectra.angular_cls(COSMO, [spectra.NumberCounts(z, nz)], ells, _pk_nl, **kw)
    shot = np.asarray(spectra.angular_cls(COSMO, [spectra.NumberCounts(z, nz, p_shot=p_shot)], ells, _pk_nl, **kw) - without)
    np.testing.assert_allclose(shot[[0, 1], [0, 1]], np.repeat(1 / per_sr[:, None], 3, axis=1), rtol=3e-3)
    np.testing.assert_allclose(shot[0, 1], np.mean(1 / per_sr), rtol=3e-3)  # int n_a n_b (1/n_a N_a + 1/n_b N_b) / 2
    two = [spectra.NumberCounts(z, nz[:1], p_shot=100.0), spectra.NumberCounts(z, nz[1:], p_shot=100.0)]
    np.testing.assert_allclose(spectra.angular_cls(COSMO, two, ells, _pk_nl, **kw)[0, 1], without[0, 1], rtol=1e-12)


def test_one_loop_gradients_match_finite_differences():
    ells = np.array([20, 200, 1000])

    def model(om, a1, a1delta, a2, eta1, b2, bs, b3nl, bk2, p_shot):
        cosmo = theory.Cosmology(omega_m=om, m_nu=0.0)
        tracers = [
            spectra.NumberCounts(Z, NZ_LENS, bias=1.5, b2=b2, bs=bs, b3nl=b3nl, bk2=bk2, p_shot=p_shot),
            spectra.WeakLensing(Z, NZ_SRC, a1=a1, a1delta=a1delta, a2=a2, eta1=eta1),
        ]
        return spectra.angular_cls(cosmo, tracers, ells, _pk_nl, pk_lin_fn=_pk_lin, ell_limber=0)

    args = (0.31, 0.8, 0.6, -1.2, 0.5, 0.4, -0.3, 0.05, -3.0, 500.0)
    reference = model(*args)

    def total(*a):
        return jnp.sum(model(*a) / reference)

    grads = jax.grad(total, argnums=tuple(range(len(args))))(*args)
    for i in range(len(args)):
        up, dn = list(args), list(args)
        up[i] += 1e-4
        dn[i] -= 1e-4
        fd = (total(*up) - total(*dn)) / 2e-4
        np.testing.assert_allclose(grads[i], fd, rtol=2e-3, atol=1e-6)


def test_shift_stretch_nz_preserves_normalisation_and_moves_mean():
    out = np.asarray(spectra.shift_stretch_nz(Z, NZ_SRC, shift=0.05, stretch=1.2))
    norm = np.trapezoid(out, Z, axis=-1)
    mean = np.trapezoid(out * Z, Z, axis=-1) / norm
    mean0 = np.trapezoid(NZ_SRC * Z, Z, axis=-1) / np.trapezoid(NZ_SRC, Z, axis=-1)
    np.testing.assert_allclose(norm, np.trapezoid(NZ_SRC, Z, axis=-1), rtol=1e-3)
    np.testing.assert_allclose(mean, mean0 + 0.05, atol=1e-3)


def test_correlation_matrices_match_closed_forms():
    edges = np.array([0.1, 0.5, 2.0])
    lmax = 400
    x = np.cos(np.radians(edges))
    ell = np.arange(lmax + 1)

    # w(theta): exact bin average of P_ell over d cos(theta)
    m_w = spectra._correlation_matrix(tuple(edges), lmax, "w")
    antiderivative = np.array([eval_legendre(ell + 1, xx) - eval_legendre(np.abs(ell - 1), xx) for xx in x])
    antiderivative /= 2 * ell + 1
    antiderivative[:, 0] = x  # the antiderivative of P_0 is x
    average = (antiderivative[:-1] - antiderivative[1:]) / (x[:-1] - x[1:])[:, None]
    ref = (2 * ell + 1) / (4 * np.pi) * average
    np.testing.assert_allclose(m_w, ref, rtol=1e-8, atol=1e-12)

    # d^ell_20 = sqrt((ell-2)! / (ell+2)!) P_ell^2 on a very narrow bin
    narrow = np.array([1.0, 1.0001])
    m_g = spectra._correlation_matrix(tuple(narrow), 60, "gamma_t")[0]
    xc = np.cos(np.radians(1.00005))
    l = np.arange(2, 61)
    d20 = np.sqrt(1.0 / ((l + 2.0) * (l + 1.0) * l * (l - 1.0))) * lpmv(2, l, xc)
    np.testing.assert_allclose(m_g[2:], (2 * l + 1) / (4 * np.pi) * d20, rtol=1e-4)

    # d^ell_{2, +-2} = ((1 +- x) / 2)^2 P^{(0, 4) or (4, 0)}_{ell - 2}(x), Jacobi polynomials
    for kind, (a, b), half in [("xi_plus", (0, 4), (1 + xc) / 2), ("xi_minus", (4, 0), (1 - xc) / 2)]:
        m = spectra._correlation_matrix(tuple(narrow), 60, kind)[0]
        d = half**2 * eval_jacobi(l - 2, a, b, xc)
        np.testing.assert_allclose(m[2:], (2 * l + 1) / (4 * np.pi) * d, rtol=1e-4, atol=1e-12)


def test_bandpower_windows_average_flat_spectrum():
    windows = spectra.bandpower_windows(np.array([2, 10, 50, 100]), 120)
    np.testing.assert_allclose(windows.sum(axis=1), 1.0)
    np.testing.assert_allclose(np.ones(121) @ windows.T, 1.0)


def test_projection_is_exact_without_a_linear_spectrum():
    ells = np.arange(2, 20)
    np.testing.assert_array_equal(
        spectra.angular_cls(COSMO, _tracers(), ells, _pk_nl),
        spectra.angular_cls(COSMO, _tracers(), ells, _pk_nl, pk_lin_fn=_pk_lin),
    )


@pytest.mark.parametrize("sources", [(1.5,), (3.0, spectra.Z_CMB), (2.0, 3.0), (30.0, spectra.Z_CMB)])
def test_each_source_plane_keeps_its_own_distance(sources):
    """The kernel of a plane is `3/2 Om (H0/c)^2 (1 + z) chi (chi_s - chi) / chi_s` below it and zero behind, whatever
    `z_max` and the other planes are."""
    bg = spectra._background(COSMO, spectra._z_grid(4.0, 801, max(sources)))
    assert np.all(np.diff(bg.z) > 0)
    for z_source in sources:
        kernel = spectra.CMBLensing(z_source=z_source)._kernels(bg)["convergence"][0]
        chi_s = float(theory.comoving_distance(COSMO, z_source))
        ref = bg.lens * (1 + bg.z) * bg.chi * np.maximum(1 - bg.chi / chi_s, 0.0)
        np.testing.assert_allclose(kernel, ref, atol=2e-4 * float(np.max(ref)))
    ells = np.array([30, 300, 1500])
    together = spectra.angular_cls(COSMO, [spectra.CMBLensing(z_source=z) for z in sources], ells, _pk_nl)
    for i, z_source in enumerate(sources):
        alone = spectra.angular_cls(COSMO, [spectra.CMBLensing(z_source=z_source)], ells, _pk_nl)
        np.testing.assert_allclose(together[i, i], alone[0, 0], rtol=2e-3)
