"""Tests for differentiable ducc0/jaxbind HEALPix SHT primitives."""

from __future__ import annotations

import math
import subprocess
import sys

from astropy.io import fits
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.fields import sht

pytestmark = [pytest.mark.decision("lightcone_engine.sht_grid_mode"), pytest.mark.decision("spin2_convention")]

jax.config.update("jax_enable_x64", True)


def _random_alm(rng: np.random.Generator, lmax: int, spin: int = 0) -> np.ndarray:
    size = sht.nalm(lmax)
    ncomp = 1 if spin == 0 else 2
    re = rng.standard_normal((ncomp, size))
    im = rng.standard_normal((ncomp, size))
    im[:, : lmax + 1] = 0.0
    alm = re + 1j * im
    if spin == 2:
        ell, _ = sht.alm_ell_m(lmax)
        alm[:, ell < 2] = 0.0
    return alm[0] if spin == 0 else alm


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("niter", [0, 3])
def test_agreement_with_healpy(spin: int, niter: int):
    nside, lmax = 32, 64
    rng = np.random.default_rng(100 + spin * 10 + niter)
    alm = _random_alm(rng, lmax, spin=spin)

    # alm2map agreement
    m_jax = np.asarray(jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=spin))(jnp.asarray(alm)))
    if spin == 0:
        m_hp = hp.alm2map(alm, nside, lmax=lmax, pol=False)
    else:
        m_hp = np.stack(hp.alm2map_spin([alm[0], alm[1]], nside, 2, lmax))
    np.testing.assert_allclose(m_jax, m_hp, rtol=1e-12, atol=1e-12)

    # map2alm agreement (uniform weights, same niter)
    a_jax = np.asarray(
        jax.jit(lambda m: sht.map2alm(m, lmax, spin=spin, niter=niter))(jnp.asarray(m_hp))
    )
    if spin == 0:
        a_hp = hp.map2alm(m_hp, lmax=lmax, iter=niter, pol=False)
    else:
        zeros = np.zeros_like(m_hp[0])
        _, e_hp, b_hp = hp.map2alm([zeros, m_hp[0], m_hp[1]], lmax=lmax, iter=niter, pol=True)
        a_hp = np.stack([e_hp, b_hp])
    np.testing.assert_allclose(a_jax, a_hp, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spin", [0, 2])
def test_alm2map_adjoint_identity(spin: int):
    nside, lmax = 32, 64
    rng = np.random.default_rng(200 + spin)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    npix = sht.nside2npix(nside)
    m_shape = (npix,) if spin == 0 else (2, npix)
    m = jnp.asarray(rng.standard_normal(m_shape))

    lhs = jnp.sum(sht.alm2map(alm, nside, lmax=lmax, spin=spin) * m)
    adj = sht.adjoint_alm2map(m, lmax, spin=spin)
    rhs = sht.alm_inner_product(alm, adj, lmax=lmax)
    np.testing.assert_allclose(float(lhs), float(rhs), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("niter", [0, 3])
def test_map2alm_adjoint_identity(spin: int, niter: int):
    nside, lmax = 16, 32
    rng = np.random.default_rng(300 + spin * 10 + niter)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    npix = sht.nside2npix(nside)
    m_shape = (npix,) if spin == 0 else (2, npix)
    m = jnp.asarray(rng.standard_normal(m_shape))
    # Test with non-uniform positive quadrature weights as well
    weights = jnp.asarray((4.0 * np.pi / npix) * (1.0 + 0.05 * rng.standard_normal(npix)))

    lhs = sht.alm_inner_product(
        sht.map2alm(m, lmax, spin=spin, niter=niter, weights=weights), alm, lmax=lmax
    )
    adj = sht.adjoint_map2alm(alm, nside, lmax=lmax, spin=spin, niter=niter, weights=weights)
    rhs = jnp.sum(m * adj)
    np.testing.assert_allclose(float(lhs), float(rhs), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("niter", [0, 3])
def test_grad_alm2map_nonlinearity_map2alm_vs_fd(spin: int, niter: int):
    """Verify jax.grad and jax.jvp through alm2map -> nonlinearity -> map2alm against FD."""
    nside, lmax = 16, 24
    rng = np.random.default_rng(400 + spin * 10 + niter)
    # Parameterize via real isometric alm so finite differences stay on the real-map manifold
    ncomp = 1 if spin == 0 else 2
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    x0 = jnp.asarray(0.1 * rng.standard_normal((ncomp, n_real)))
    target_weights = jnp.asarray(rng.standard_normal(lmax + 1))

    def loss(real_x):
        alm = sht.real_to_complex_alm(real_x, lmax)
        if spin == 0:
            alm = alm[0]
        m = sht.alm2map(alm, nside, lmax=lmax, spin=spin)
        # Smooth pixel-space nonlinearity
        m_nl = jnp.tanh(m) + 0.3 * m**2
        alm_out = sht.map2alm(m_nl, lmax, spin=spin, niter=niter)
        if spin == 0:
            cl = sht.alm2cl(alm_out, lmax=lmax)
            return jnp.sum(target_weights * cl)
        cl_e = sht.alm2cl(alm_out[0], lmax=lmax)
        cl_b = sht.alm2cl(alm_out[1], lmax=lmax)
        return jnp.sum(target_weights * (cl_e + 0.5 * cl_b))

    loss_jit = jax.jit(loss)
    grad_jit = jax.jit(jax.grad(loss))
    g = grad_jit(x0)

    # Check directional derivative along 5 random directions (JVP, VJP/grad, and central FD)
    eps = 1e-6
    for k in range(5):
        v = jnp.asarray(rng.standard_normal(x0.shape))
        v = v / jnp.linalg.norm(v)
        _, jvp_val = jax.jvp(loss_jit, (x0,), (v,))
        grad_dir = jnp.sum(g * v)
        fd_val = (loss_jit(x0 + eps * v) - loss_jit(x0 - eps * v)) / (2.0 * eps)
        np.testing.assert_allclose(float(jvp_val), float(grad_dir), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(float(grad_dir), float(fd_val), rtol=1e-7, atol=1e-9)


def test_alm2cl_matches_healpy():
    lmax = 64
    rng = np.random.default_rng(500)
    a1 = _random_alm(rng, lmax, spin=0)
    a2 = _random_alm(rng, lmax, spin=0)
    cl_auto_jax = np.asarray(sht.alm2cl(jnp.asarray(a1), lmax=lmax))
    cl_auto_hp = hp.alm2cl(a1, lmax=lmax)
    np.testing.assert_allclose(cl_auto_jax, cl_auto_hp, rtol=1e-13, atol=1e-13)

    cl_cross_jax = np.asarray(sht.alm2cl(jnp.asarray(a1), jnp.asarray(a2), lmax=lmax))
    cl_cross_hp = hp.alm2cl(a1, a2, lmax=lmax)
    np.testing.assert_allclose(cl_cross_jax, cl_cross_hp, rtol=1e-13, atol=1e-13)


def test_quadrature_non_exactness_effect():
    """Verify bandlimited roundtrip residual drops across iterations (uniform weights)."""
    nside, lmax = 32, 64
    rng = np.random.default_rng(600)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=0))
    m = sht.alm2map(alm, nside, lmax=lmax, spin=0)

    a0 = sht.map2alm(m, lmax, spin=0, niter=0)
    a3 = sht.map2alm(m, lmax, spin=0, niter=3)
    err0 = float(jnp.linalg.norm(a0 - alm) / jnp.linalg.norm(alm))
    err3 = float(jnp.linalg.norm(a3 - alm) / jnp.linalg.norm(alm))
    assert err0 > 1e-5, f"Expected non-zero iter=0 quadrature error, got {err0}"
    assert err3 < err0 * 1e-2, f"Expected iter=3 ({err3}) << iter=0 ({err0})"


def test_cosine_taper_values_smoothness_and_gradients():
    """Verify cosine_taper window values, ringing suppression, dtype preservation, and gradients to 1e-12."""
    lmax = 64
    l_min, l_cut, l_width = 2, 48, 16
    ell, _ = sht.alm_ell_m(lmax)
    ones = jnp.ones(sht.nalm(lmax), dtype=jnp.complex128)

    tapered = np.asarray(sht.cosine_taper(ones, l_min, l_cut, l_width, lmax=lmax))
    # Extract one entry per ell (m=0 occupies indices 0..lmax)
    w_ell = tapered[: lmax + 1].real
    np.testing.assert_array_equal(tapered[: lmax + 1].imag, 0.0)
    np.testing.assert_array_equal(w_ell[:l_min], 0.0)
    np.testing.assert_array_equal(w_ell[l_min : l_cut - l_width + 1], 1.0)
    np.testing.assert_array_equal(w_ell[l_cut:], 0.0)
    # Exact raised-cosine profile and monotonicity on the transition band
    ell_trans = np.arange(l_cut - l_width, l_cut + 1, dtype=np.float64)
    expected_trans = 0.5 * (1.0 + np.cos(np.pi * (ell_trans - (l_cut - l_width)) / l_width))
    np.testing.assert_allclose(w_ell[l_cut - l_width : l_cut + 1], expected_trans, rtol=1e-14, atol=1e-15)
    assert np.all(np.diff(w_ell[l_cut - l_width : l_cut + 1]) < 0.0)
    # Check C^1 smoothness: second differences are bounded by pi^2 / (2 * l_width^2)
    max_d2 = float(np.max(np.abs(np.diff(w_ell[l_min:], n=2))))
    assert max_d2 <= (np.pi**2) / (2.0 * l_width**2) + 1e-12

    # Hard cut when l_width == 0
    hard = np.asarray(sht.cosine_taper(ones, l_min, l_cut, 0, lmax=lmax))[: lmax + 1].real
    expected_hard = ((np.arange(lmax + 1) >= l_min) & (np.arange(lmax + 1) <= l_cut)).astype(np.float64)
    np.testing.assert_array_equal(hard, expected_hard)

    # Batch shape and float32/complex64 preservation
    ones_spin2_f32 = jnp.ones((2, sht.nalm(lmax)), dtype=jnp.complex64)
    out_f32 = sht.cosine_taper(ones_spin2_f32, l_min, l_cut, l_width, lmax=lmax)
    assert out_f32.shape == (2, sht.nalm(lmax))
    assert out_f32.dtype == jnp.complex64

    # Ringing suppression vs hard cutoff on a localized pixel spike
    nside = 32
    spike = np.zeros(sht.nside2npix(nside), dtype=np.float64)
    spike[0] = 1.0
    spike_alm = sht.map2alm(jnp.asarray(spike), lmax, spin=0, niter=3)
    map_hard = np.asarray(sht.alm2map(sht.cosine_taper(spike_alm, l_min, l_cut, 0, lmax=lmax), nside, lmax=lmax))
    map_smooth = np.asarray(
        sht.alm2map(sht.cosine_taper(spike_alm, l_min, l_cut, l_width, lmax=lmax), nside, lmax=lmax)
    )
    # Away from the north-pole spike (southern hemisphere), cosine taper suppresses Gibbs ringing
    south = slice(sht.nside2npix(nside) // 2, None)
    rms_hard = float(np.sqrt(np.mean(map_hard[south] ** 2)))
    rms_smooth = float(np.sqrt(np.mean(map_smooth[south] ** 2)))
    assert rms_smooth < 0.25 * rms_hard, f"Expected strong ringing reduction, got {rms_smooth} vs {rms_hard}"

    # Differentiability to < 1e-12: JVP/VJP transpose + central FD wrt alm, l_cut, l_width
    rng = np.random.default_rng(707)
    n_real = (lmax + 1) ** 2
    x0 = jnp.asarray(rng.standard_normal(n_real))
    v_x = jnp.asarray(rng.standard_normal(n_real))
    v_x = v_x / jnp.linalg.norm(v_x)
    cot_r = jnp.asarray(rng.standard_normal(n_real))

    def f_alm(x_real):
        a = sht.real_to_complex_alm(x_real, lmax)
        return sht.complex_alm_to_real(sht.cosine_taper(a, l_min, l_cut, l_width, lmax=lmax), lmax)

    y0, jvp_y = jax.jvp(jax.jit(f_alm), (x0,), (v_x,))
    _, vjp_fn = jax.vjp(jax.jit(f_alm), x0)
    (vjp_x,) = vjp_fn(cot_r)
    lhs = float(jnp.dot(jvp_y, cot_r))
    rhs = float(jnp.dot(v_x, vjp_x))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-14)
    # Linear in x_real -> central FD has zero truncation error; step=1.0 avoids cancellation roundoff
    eps_lin = 1.0
    fd_alm = float(jnp.dot((f_alm(x0 + eps_lin * v_x) - f_alm(x0 - eps_lin * v_x)) / (2.0 * eps_lin), cot_r))
    np.testing.assert_allclose(lhs, fd_alm, rtol=1e-13, atol=1e-14)

    # Smooth differentiability wrt (l_cut, l_width)
    def vec_params(lc, lw):
        a = sht.real_to_complex_alm(x0, lmax)
        return sht.complex_alm_to_real(sht.cosine_taper(a, l_min, lc, lw, lmax=lmax), lmax)

    p0 = (jnp.asarray(48.3), jnp.asarray(15.7))
    vp = (jnp.asarray(0.6), jnp.asarray(-0.8))
    _, jvp_p_vec = jax.jvp(jax.jit(vec_params), p0, vp)
    _, vjp_p_fn = jax.vjp(jax.jit(vec_params), *p0)
    g_p = vjp_p_fn(cot_r)
    jvp_p = float(jnp.dot(jvp_p_vec, cot_r))
    vjp_p = float(g_p[0] * vp[0] + g_p[1] * vp[1])
    np.testing.assert_allclose(jvp_p, vjp_p, rtol=1e-13, atol=1e-14)
    eps_p = 5e-5
    diff_vec = (
        vec_params(p0[0] + eps_p * vp[0], p0[1] + eps_p * vp[1])
        - vec_params(p0[0] - eps_p * vp[0], p0[1] - eps_p * vp[1])
    ) / (2.0 * eps_p)
    fd_p = float(jnp.dot(diff_vec, cot_r))
    np.testing.assert_allclose(vjp_p, fd_p, rtol=1e-10, atol=1e-12)


def test_async_sht_teardown_exits_cleanly():
    """Fresh process exiting with queued async SHT calls must drain cleanly (no SIGABRT)."""
    code = (
        "import jax.numpy as jnp, numpy as np\n"
        "from narcissus.fields import sht\n"
        "lmax, npts = 512, 200_000\n"
        "rng = np.random.default_rng(0)\n"
        "alm = (rng.standard_normal(sht.nalm(lmax)) + 1j * rng.standard_normal(sht.nalm(lmax))).astype(np.complex64)\n"
        "alm[:lmax + 1] = alm[:lmax + 1].real\n"
        "ra = rng.uniform(0.0, 360.0, size=npts)\n"
        "dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=npts)))\n"
        "alm_j = jnp.asarray(alm)\n"
        "for _ in range(4):\n"
        "    _ = sht.synthesis_points(alm_j, ra, dec, lmax=lmax, spin=0, nthreads=2)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"rc={proc.returncode} stderr={proc.stderr!r}"


def test_gl_shape_fits_shtns_and_stays_exact():
    for lmax in (31, 64, 255, 8192):
        for oversample in (1.0, 1.25):
            ntheta, nphi = sht.gl_shape(lmax, oversample=oversample)
            assert ntheta % 4 == 0 and nphi % 2 == 0
            assert ntheta >= max(lmax + 1, int(np.ceil(oversample * lmax)) + 1) and nphi >= 2 * lmax + 1
    lmax = 47
    alm = jnp.asarray(_random_alm(np.random.default_rng(3), lmax))
    back = sht.map2alm_gl(sht.alm2map_gl(alm, lmax), lmax)
    np.testing.assert_allclose(back, alm, atol=1e-12)


def test_shtns_backend_matches_ducc0_with_exact_adjoints():
    pytest.importorskip("shtns")
    lmax = 64
    ntheta, nphi = sht.gl_shape(lmax)
    rng = np.random.default_rng(7)
    alm = jnp.asarray(_random_alm(rng, lmax))
    m = jnp.asarray(rng.standard_normal((ntheta, nphi)))
    for fn in (
        lambda be: sht.alm2map_gl(alm, lmax, backend=be),
        lambda be: sht.map2alm_gl(m, lmax, backend=be),
        lambda be: sht.adjoint_alm2map_gl(m, lmax, backend=be),
        lambda be: sht.adjoint_map2alm_gl(alm, ntheta, nphi, lmax, backend=be),
    ):
        ref, got = np.asarray(fn("ducc0")), np.asarray(fn("shtns"))
        assert np.max(np.abs(got - ref)) < 1e-10 * np.max(np.abs(ref))

    # Reverse mode through a nonlinearity uses the SHTns adjoints; compare with ducc0.
    def loss(a, be):
        return jnp.sum(jnp.expm1(0.1 * sht.alm2map_gl(a, lmax, backend=be)) ** 2)

    g_ref = jax.grad(loss)(alm, "ducc0")
    g_shtns = jax.grad(loss)(alm, "shtns")
    np.testing.assert_allclose(g_shtns, g_ref, rtol=1e-9, atol=1e-12 * float(jnp.max(jnp.abs(g_ref))))
    with pytest.raises(ValueError):
        sht.alm2map_gl(jnp.stack([alm, alm]), lmax, spin=2, backend="shtns")


@pytest.mark.parametrize("nside", [32, 256])
def test_load_pixel_weights_matches_astropy(nside: int):
    path = sht._find_pixel_weights_file(nside)
    if path is None:
        pytest.skip(f"HEALPix pixel weights for nside={nside} not available locally")
    w_pure = sht.load_pixel_weights(nside)
    with fits.open(path) as hdul:
        pw_comp = np.asarray(hdul[1].data.field(0), dtype=np.float64).ravel()
    w_ref = sht.expand_pixel_weights(nside, pw_comp)
    np.testing.assert_array_equal(w_pure, w_ref)


@pytest.mark.parametrize("spin", [0, 2])
def test_alm2map_rings_matches_full_sky_and_adjoint(spin: int):
    nside, lmax = 32, 64
    rng = np.random.default_rng(2026 + spin)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    full_map = np.asarray(sht.alm2map(alm, nside, lmax=lmax, spin=spin))

    # Test both UNIONS-like northern cap (theta <= 60 deg) and Euclid-like Galactic cut (|b| >= 23 deg)
    hpx = sht._hpx_sht_info(nside)
    b_cut = math.radians(23.0)
    euclid_mask = np.abs(0.5 * math.pi - hpx["theta"]) >= b_cut
    subsets = [
        sht.healpix_ring_subset(nside, theta_min=0.0, theta_max=math.pi / 3.0),
        sht.healpix_ring_subset(nside, ring_mask=euclid_mask),
    ]
    for sub in subsets:
        m_sub = np.asarray(
            jax.jit(
                lambda a: sht.alm2map_rings(
                    a, sub["theta"], sub["nphi"], sub["phi0"], sub["ringstart"], lmax=lmax, spin=spin
                )
            )(alm)
        )
        ref = full_map[sub["pix_indices"]] if spin == 0 else full_map[:, sub["pix_indices"]]
        np.testing.assert_allclose(m_sub, ref, rtol=1e-13, atol=1e-14)

        # Adjoint dot-product check
        v_shape = (sub["npix"],) if spin == 0 else (2, sub["npix"])
        v = jnp.asarray(rng.standard_normal(v_shape))
        lhs = jnp.sum(jnp.asarray(m_sub) * v)
        adj = sht.adjoint_alm2map_rings(
            v, sub["theta"], sub["nphi"], sub["phi0"], sub["ringstart"], lmax, spin=spin
        )
        rhs = sht.alm_inner_product(alm, adj, lmax=lmax)
        np.testing.assert_allclose(float(lhs), float(rhs), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("oversample", [1.0, 1.25])
def test_gl_roundtrip_and_adjoints(spin: int, oversample: float):
    lmax = 48
    rng = np.random.default_rng(3000 + spin * 10 + int(oversample * 100))
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    ntheta, nphi = sht.gl_shape(lmax, oversample=oversample)

    # Exact 1-pass roundtrip
    m_gl = jax.jit(lambda a: sht.alm2map_gl(a, lmax=lmax, spin=spin, oversample=oversample))(alm)
    assert m_gl.shape == ((ntheta, nphi) if spin == 0 else (2, ntheta, nphi))
    alm_back = jax.jit(lambda m: sht.map2alm_gl(m, lmax, spin=spin))(m_gl)
    np.testing.assert_allclose(np.asarray(alm_back), np.asarray(alm), rtol=1e-13, atol=1e-13)

    # Adjoint of synthesis_2d
    m_rand = jnp.asarray(rng.standard_normal(m_gl.shape))
    lhs_syn = jnp.sum(m_gl * m_rand)
    adj_syn = sht.adjoint_alm2map_gl(m_rand, lmax, spin=spin)
    rhs_syn = sht.alm_inner_product(alm, adj_syn, lmax=lmax)
    np.testing.assert_allclose(float(lhs_syn), float(rhs_syn), rtol=1e-13, atol=1e-13)

    # Adjoint of analysis_2d
    alm_rand = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    lhs_ana = sht.alm_inner_product(sht.map2alm_gl(m_rand, lmax, spin=spin), alm_rand, lmax=lmax)
    adj_ana = sht.adjoint_map2alm_gl(alm_rand, ntheta, nphi, lmax=lmax, spin=spin)
    rhs_ana = jnp.sum(m_rand * adj_ana)
    np.testing.assert_allclose(float(lhs_ana), float(rhs_ana), rtol=1e-13, atol=1e-13)
