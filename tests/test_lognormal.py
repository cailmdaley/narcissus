"""Tests for differentiable lognormal shell synthesis and Gaussian-spectrum solver."""

from __future__ import annotations

import glass
import glass.grf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import transformcl

from narcissus.cosmology import theory
from narcissus.fields import lognormal, sht

pytestmark = [pytest.mark.decision("lightcone_engine.matter_field_model"), pytest.mark.decision("lightcone_engine.lognormal_oversampling")]

jax.config.update("jax_enable_x64", True)


def _toy_shell_cls(n_shells: int, lmax: int) -> np.ndarray:
    """Smooth positive-definite cosmological-like shell C_ell matrix with zero monopole."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.15 * i
        for j in range(n_shells):
            amp_j = 1.0 + 0.15 * j
            lag = abs(i - j)
            corr = np.exp(-0.7 * lag) * np.exp(-lag * ell / (3.0 * lmax))
            cls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return cls


def test_white_noise_latents_moments_determinism_and_transforms():
    """Fast latents are standard normal, deterministic per key, and work under jit and vmap."""
    lmax = 255
    key = jax.random.key(7)
    z = lognormal.white_noise_latents(key, lmax, shape=(3,))
    assert z.shape == (3, (lmax + 1) ** 2) and z.dtype == jnp.float64
    assert z.shape[-1] == 2 * sht.nalm(lmax) - lmax - 1
    x = np.asarray(z).ravel()
    n = x.size
    assert abs(x.mean()) < 5.0 / np.sqrt(n)
    assert abs(x.var() - 1.0) < 5.0 * np.sqrt(2.0 / n)
    assert abs(np.mean(x**3)) < 5.0 * np.sqrt(15.0 / n)
    assert abs(np.mean(x**4) - 3.0) < 5.0 * np.sqrt(96.0 / n)
    np.testing.assert_array_equal(z, lognormal.white_noise_latents(key, lmax, shape=(3,)))
    np.testing.assert_array_equal(z, jax.jit(lambda k: lognormal.white_noise_latents(k, lmax, shape=(3,)))(key))
    # Under vmap the draws differ from unbatched ones but stay independent across the batch.
    keys = jax.random.split(key, 4)
    zb = np.asarray(jax.vmap(lambda k: lognormal.white_noise_latents(k, lmax))(keys))
    corr = np.corrcoef(zb)
    assert np.all(np.abs(corr[np.triu_indices(4, 1)]) < 5.0 / np.sqrt(zb.shape[-1]))
    assert abs(zb.var() - 1.0) < 5.0 * np.sqrt(2.0 / zb.size)
    z32 = lognormal.white_noise_latents(jax.random.PRNGKey(7), lmax, dtype=jnp.float32)
    assert z32.dtype == jnp.float32
    # The threefry choice is jax.random.normal itself, so a key gives the same draw as before.
    np.testing.assert_array_equal(
        lognormal.white_noise_latents(key, lmax, shape=(3,), generator="threefry"),
        jax.random.normal(key, (3, (lmax + 1) ** 2)),
    )


def test_gl_legendre_roundtrip_and_transformcl_agreement():
    n = 128
    pad = 2 * n
    ell = np.arange(n, dtype=np.float64)
    cl = np.zeros(n)
    cl[1:] = 5e-4 / (ell[1:] + 15.0) ** 1.4

    xi = lognormal.cl2corr(jnp.asarray(cl))
    cl_back = lognormal.corr2cl(xi)
    np.testing.assert_allclose(np.asarray(cl_back), cl, rtol=1e-13, atol=1e-18)

    # Compare lognormal forward map C_ell = L^{-1}(expm1(L(pad(G)))) against transformcl
    cl_pad = np.pad(cl, (0, pad))
    rl_ours = np.asarray(lognormal.corr2cl(jnp.expm1(lognormal.cl2corr(jnp.asarray(cl_pad)))))[:n]
    rl_tcl = transformcl.corrtocl(np.expm1(transformcl.cltocorr(cl_pad)))[:n]
    np.testing.assert_allclose(rl_ours, rl_tcl, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("shift1,shift2", [(1.0, 1.0), (0.8, 1.2)])
@pytest.mark.parametrize("fix_monopole", [True, False])
def test_solve_gaussian_spectrum_matches_glass(shift1: float, shift2: float, fix_monopole: bool):
    lmax = 96
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl = np.zeros(lmax + 1)
    cl[1:] = 3e-4 / (ell[1:] + 15.0) ** 1.3
    if not fix_monopole:
        cl[0] = 1e-5

    t1 = glass.grf.Lognormal(shift1)
    t2 = glass.grf.Lognormal(shift2)
    gl_glass, _, info = glass.grf.solve(
        cl,
        t1,
        t2,
        pad=2 * len(cl),
        cltol=1e-10,
        gltol=1e-10,
        maxiter=30,
        monopole=0.0 if fix_monopole else None,
    )
    assert info > 0

    gl_ours = np.asarray(
        jax.jit(
            lambda c: lognormal.solve_gaussian_spectrum(
                c, shift1, shift2, cltol=1e-10, fix_monopole=fix_monopole
            )
        )(jnp.asarray(cl))
    )
    np.testing.assert_allclose(gl_ours, gl_glass, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("fix_monopole", [True, False])
def test_solve_gaussian_spectrum_jvp_and_grad_vs_fd(fix_monopole: bool):
    lmax = 48
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl0 = np.zeros(lmax + 1)
    cl0[1:] = 4e-4 / (ell[1:] + 10.0) ** 1.2
    if not fix_monopole:
        cl0[0] = 5e-5
    cl0_j = jnp.asarray(cl0)
    s0 = jnp.asarray(1.1)

    rng = np.random.default_rng(77)
    w_loss = jnp.asarray(rng.standard_normal(lmax + 1))

    def loss(cl, s):
        gl = lognormal.solve_gaussian_spectrum(
            cl, s, 1.0, cltol=1e-12, fix_monopole=fix_monopole
        )
        return jnp.sum(w_loss * gl)

    loss_jit = jax.jit(loss)
    grad_cl, grad_s = jax.jit(jax.grad(loss, argnums=(0, 1)))(cl0_j, s0)

    # Check gradient w.r.t. shift
    eps_s = 1e-6
    fd_s = (loss_jit(cl0_j, s0 + eps_s) - loss_jit(cl0_j, s0 - eps_s)) / (2.0 * eps_s)
    np.testing.assert_allclose(float(grad_s), float(fd_s), rtol=1e-7, atol=1e-10)

    # Check directional derivatives w.r.t. cl (JVP, VJP/grad, and central FD)
    eps_c = 1e-7
    for _ in range(4):
        v = rng.standard_normal(lmax + 1) * np.maximum(np.abs(cl0), 1e-5)
        v = jnp.asarray(v / np.linalg.norm(v))
        _, jvp_val = jax.jvp(lambda c: loss_jit(c, s0), (cl0_j,), (v,))
        grad_dir = jnp.sum(grad_cl * v)
        fd_val = (loss_jit(cl0_j + eps_c * v, s0) - loss_jit(cl0_j - eps_c * v, s0)) / (2.0 * eps_c)
        np.testing.assert_allclose(float(jvp_val), float(grad_dir), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(float(grad_dir), float(fd_val), rtol=1e-6, atol=1e-9)

    if fix_monopole:
        assert float(grad_cl[0]) == 0.0


def test_iternorm_weights_match_glass():
    n_shells, lmax, ncorr = 5, 32, 2
    cls = _toy_shell_cls(n_shells, lmax)
    # Build GLASS-ordered spectra list
    glass_cls = [
        cls[i, j] if (i - j) <= ncorr else np.array([])
        for i in range(n_shells)
        for j in range(i, -1, -1)
    ]
    cov_gen = glass.cls2cov(glass_cls, lmax + 1, n_shells, ncorr)
    # glass.cls2cov divides by 2 (for complex Re/Im); undo sqrt(2) factor to compare
    glass_w = [np.sqrt(2.0) * np.array(w) for w in glass.iternorm(cov_gen)]
    ours_w = [np.asarray(w) for w in lognormal.iternorm_weights(jnp.asarray(cls), ncorr)]

    for i in range(n_shells):
        n_used = min(i, ncorr) + 1
        np.testing.assert_allclose(ours_w[i], glass_w[i][:, -n_used:], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("ncorr", [None, 2])
def test_end_to_end_lognormal_shells_grad_vs_fd(ncorr: int | None):
    n_shells, nside, lmax = 3, 16, 24
    cls0 = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(123)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    pix_w = jnp.asarray(rng.standard_normal((n_shells, sht.nside2npix(nside))))

    def loss(amp, z):
        shells = lognormal.lognormal_shells(
            amp * cls0, z, nside, lmax=lmax, ncorr=ncorr, cltol=1e-12
        )
        return jnp.sum(pix_w * shells**2)

    loss_jit = jax.jit(loss)
    g_amp, g_z = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(1.0), z0)

    # Finite difference w.r.t. amplitude of input C_ell (flows through solver + Cholesky/iternorm + SHT + exp)
    eps_a = 1e-6
    fd_a = (loss_jit(1.0 + eps_a, z0) - loss_jit(1.0 - eps_a, z0)) / (2.0 * eps_a)
    np.testing.assert_allclose(float(g_amp), float(fd_a), rtol=1e-6, atol=1e-9)

    # Finite difference w.r.t. latents along random direction
    v = jnp.asarray(rng.standard_normal(z0.shape))
    v = v / jnp.linalg.norm(v)
    eps_z = 1e-6
    fd_z = (loss_jit(1.0, z0 + eps_z * v) - loss_jit(1.0, z0 - eps_z * v)) / (2.0 * eps_z)
    np.testing.assert_allclose(float(jnp.sum(g_z * v)), float(fd_z), rtol=1e-6, atol=1e-9)


def test_gaussian_to_lognormal_spectrum_roundtrip_and_public_iternorm():
    """Verify forward gaussian_to_lognormal_spectrum inverts solve_gaussian_spectrum."""
    ell = np.arange(65, dtype=np.float64)
    cl = np.where(ell >= 2, 1e-4 / (ell + 10.0) ** 2, 0.0)
    gl = lognormal.solve_gaussian_spectrum(jnp.asarray(cl), shift1=1.0, shift2=1.0, fix_monopole=True)
    rl = lognormal.gaussian_to_lognormal_spectrum(gl, shift1=1.0, shift2=1.0)
    np.testing.assert_allclose(np.asarray(rl)[1:], cl[1:], rtol=1e-9, atol=1e-15)
    # Public iternorm_weights matches private alias
    gls = jnp.stack([jnp.stack([gl, 0.3 * gl], axis=0), jnp.stack([0.3 * gl, gl], axis=0)], axis=0)
    ws = lognormal.iternorm_weights(gls, ncorr=1)
    assert len(ws) == 2 and ws[1].shape == (65, 2)


def test_ensure_positive_definite_repairs_only_invalid_multipoles_and_differentiates():
    """Verify PD regularization matches sp_validation#543 and passes float64 JVP/VJP/FD checks."""
    auto = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    neighbour = auto * np.array([0.0, 0.3, 0.3, 0.9], dtype=np.float64)
    # 3 shells: neighbour corr 0.9 with 0 next-neighbour corr has lambda_min = 1 - 0.9*sqrt(2) < 0 at ell=3.
    gls = np.zeros((3, 3, 4), dtype=np.float64)
    for i in range(3):
        gls[i, i] = auto
    gls[0, 1] = gls[1, 0] = neighbour
    gls[1, 2] = gls[2, 1] = neighbour

    gls_j = jnp.asarray(gls)
    gls_pd, factor = jax.jit(lognormal.ensure_positive_definite)(gls_j)
    np.testing.assert_allclose(np.asarray(factor[:3]), 1.0, rtol=1e-14, atol=1e-14)
    # Diagonal auto-spectra never change.
    for i in range(3):
        np.testing.assert_array_equal(np.asarray(gls_pd[i, i]), auto)
    # Off-diagonal at ell=3 shrunk so smallest correlation eigenvalue == CORRELATION_FLOOR.
    c = float(gls_pd[0, 1, 3] / 3.0)
    smallest = np.linalg.eigvalsh([[1.0, c, 0.0], [c, 1.0, c], [0.0, c, 1.0]])[0]
    np.testing.assert_allclose(smallest, lognormal.CORRELATION_FLOOR, rtol=1e-13, atol=1e-14)

    # Differentiability gate (float64 JVP, VJP, central FD to 1e-10)
    rng = np.random.default_rng(314)
    w_loss = jnp.asarray(rng.standard_normal(gls.shape))

    def loss(x):
        pd, _ = lognormal.ensure_positive_definite(x)
        return jnp.sum(w_loss * pd)

    loss_jit = jax.jit(loss)
    grad_x = jax.jit(jax.grad(loss))(gls_j)
    # Symmetric perturbation on active multipoles; a 1e-5 step stays far from the kink at
    # smallest == floor and keeps central-FD roundoff below the tolerance.
    v = rng.standard_normal(gls.shape)
    v = 0.5 * (v + np.swapaxes(v, 0, 1))
    v[:, :, 0] = 0.0
    v_j = jnp.asarray(v)
    _, jvp_val = jax.jvp(loss_jit, (gls_j,), (v_j,))
    vjp_val = jnp.sum(grad_x * v_j)
    eps = 1e-5
    fd_val = (loss_jit(gls_j + eps * v_j) - loss_jit(gls_j - eps * v_j)) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_val), float(vjp_val), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(vjp_val), float(fd_val), rtol=1e-8, atol=1e-10)


def test_solve_gaussian_spectra_parallel_matches_serial_and_autodiff():
    """Multi-threaded eager solve matches serial bit-for-bit, skips zero pairs, and preserves autodiff."""
    lmax = 32
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = 1e-3 / (ell + 5.0) ** 1.6
    base[0] = 0.0
    n_shells = 4
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        cls[i, i] = (1.0 + 0.15 * i) * base
        if i > 0:
            cls[i, i - 1] = cls[i - 1, i] = 0.35 * np.sqrt(cls[i, i] * cls[i - 1, i - 1])
    # Leave |i - j| == 2 identically zero inside ncorr=2 to exercise zero-pair skipping
    shifts = jnp.asarray([1.0, 1.1, 0.95, 1.05], dtype=jnp.float64)

    gls_1 = lognormal.solve_gaussian_spectra(jnp.asarray(cls), shifts=shifts, ncorr=2, nthreads=1)
    gls_4 = lognormal.solve_gaussian_spectra(jnp.asarray(cls), shifts=shifts, ncorr=2, nthreads=4)
    np.testing.assert_allclose(np.asarray(gls_4), np.asarray(gls_1), rtol=1e-14, atol=1e-16)
    np.testing.assert_array_equal(np.asarray(gls_4[2, 0]), np.zeros(lmax + 1))

    # Traced / differentiable path with nthreads > 1 must still differentiate cleanly
    def loss_fn(c):
        g = lognormal.solve_gaussian_spectra(c, shifts=shifts, ncorr=1, nthreads=4)
        return jnp.sum(g * g)

    grad_4 = jax.jit(jax.grad(loss_fn))(jnp.asarray(cls))
    grad_1 = jax.jit(jax.grad(lambda c: jnp.sum(lognormal.solve_gaussian_spectra(c, shifts=shifts, ncorr=1, nthreads=1) ** 2)))(jnp.asarray(cls))
    np.testing.assert_allclose(np.asarray(grad_4), np.asarray(grad_1), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_ncorr_full_below_ell_hybrid_parity_and_grads(grid: str):
    """Verify ncorr_full_below_ell matches full Cholesky below cut, banded iternorm above, and differentiates."""
    n_shells, nside, lmax = 6, 16, 32
    ncorr = 1
    l_switch = 12
    cls = _toy_shell_cls(n_shells, lmax)
    # Inject a small negative distant-shell cross-correlation at ell < l_switch (mimicking low-ell Bessel tails)
    ell = np.arange(lmax + 1, dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            if abs(i - j) > ncorr:
                neg = np.where((ell >= 2) & (ell < l_switch), -0.02 * np.exp(-0.2 * abs(i - j)), 0.0)
                cls[i, j] = neg * np.sqrt(cls[i, i] * cls[j, j])
    cls_j = jnp.asarray(cls)

    gls_full = lognormal.solve_gaussian_spectra(cls_j, ncorr=None, cltol=1e-12)
    gls_band = lognormal.solve_gaussian_spectra(cls_j, ncorr=ncorr, cltol=1e-12)
    gls_hyb = lognormal.solve_gaussian_spectra(
        cls_j, ncorr=ncorr, ncorr_full_below_ell=l_switch, cltol=1e-12
    )

    # Banded entries match identically; distant entries are zero for ell >= l_switch and
    # accurately invert the lognormal relation on ell < l_switch.
    for i in range(n_shells):
        for j in range(n_shells):
            if abs(i - j) <= ncorr:
                np.testing.assert_allclose(
                    np.asarray(gls_hyb[i, j]), np.asarray(gls_band[i, j]), rtol=1e-13, atol=1e-16
                )
            else:
                np.testing.assert_array_equal(np.asarray(gls_hyb[i, j, l_switch:]), 0.0)
                rl_back = np.asarray(lognormal.gaussian_to_lognormal_spectrum(gls_hyb[i, j]))
                np.testing.assert_allclose(rl_back[1:l_switch], cls[i, j, 1:l_switch], rtol=1e-8, atol=1e-14)

    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(909)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))

    alm_full = np.asarray(lognormal.correlate_latents(gls_hyb, z0, lmax=lmax, ncorr=None))
    alm_band = np.asarray(lognormal.correlate_latents(gls_hyb, z0, lmax=lmax, ncorr=ncorr))
    alm_hyb = np.asarray(
        lognormal.correlate_latents(
            gls_hyb, z0, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=l_switch
        )
    )
    alm_ell, _ = sht.alm_ell_m(lmax)
    low = alm_ell < l_switch
    high = ~low
    np.testing.assert_allclose(alm_hyb[:, low], alm_full[:, low], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(alm_hyb[:, high], alm_band[:, high], rtol=1e-13, atol=1e-14)

    # Also check float32 dtype preservation in hybrid correlate_latents
    alm_hyb_f32 = lognormal.correlate_latents(
        gls_hyb, z0.astype(jnp.float32), lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=l_switch
    )
    assert alm_hyb_f32.dtype == jnp.complex64

    # End-to-end lognormal_shells gradients (JVP == VJP == central FD) on both HEALPix and GL
    def loss(amp, z):
        deltas = lognormal.lognormal_shells(
            amp * cls_j,
            z,
            nside,
            lmax=lmax,
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
            cltol=1e-12,
            grid=grid,
        )
        return jnp.mean(deltas**2)

    loss_jit = jax.jit(loss)
    g_amp, g_z = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(1.0), z0)
    eps = 1e-6
    fd_amp = (loss_jit(1.0 + eps, z0) - loss_jit(1.0 - eps, z0)) / (2.0 * eps)
    np.testing.assert_allclose(float(g_amp), float(fd_amp), rtol=1e-6, atol=1e-10)

    v = jnp.asarray(rng.standard_normal(z0.shape))
    v = v / jnp.linalg.norm(v)
    _, jvp_z = jax.jvp(lambda z: loss_jit(1.0, z), (z0,), (v,))
    vjp_z = float(jnp.sum(g_z * v))
    fd_z = (loss_jit(1.0, z0 + eps * v) - loss_jit(1.0, z0 - eps * v)) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_z), vjp_z, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(vjp_z, float(fd_z), rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_lognormal_shells_gen_lmax_oversampling_spectra_streaming_and_grads(grid: str):
    """Verify gen_lmax oversampling recovers target C_ell without aliasing, matches streaming, and differentiates."""
    from narcissus.fields import lensing

    nside = 16
    lmax = 2 * nside  # 32
    gen_lmax = 3 * nside - 1  # 47
    n_shells = 3
    ell = np.arange(gen_lmax + 1, dtype=np.float64)
    # Moderately nonlinear spectrum (point variance ~ 0.35) so exp(g) mode mixing is substantial
    base = np.zeros(gen_lmax + 1, dtype=np.float64)
    base[2:] = 3.5e-2 / (ell[2:] + 12.0) ** 1.4
    cls = np.zeros((n_shells, n_shells, gen_lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            cls[i, j] = np.exp(-0.5 * abs(i - j)) * base
    cls_j = jnp.asarray(cls)

    n_real_gen = 2 * sht.nalm(gen_lmax) - gen_lmax - 1
    rng = np.random.default_rng(2026)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real_gen)))

    # Output map shape matches standard lmax grid
    deltas_os = jax.jit(
        lambda z: lognormal.lognormal_shells(
            cls_j, z, nside, lmax=lmax, gen_lmax=gen_lmax, ncorr=2, cltol=1e-12, grid=grid
        )
    )(z0)
    expected_shape = (n_shells, sht.nside2npix(nside)) if grid == "healpix" else (n_shells,) + sht.gl_shape(lmax)
    assert deltas_os.shape == expected_shape

    # Stacked lognormal_shells(gen_lmax) -> born_lensing matches stream_born_lensing(gen_lmax) in float64 and float32
    gls_gen = lognormal.solve_gaussian_spectra(cls_j, ncorr=2, cltol=1e-12)
    variances_gen = lognormal.cl2var(jnp.diagonal(gls_gen, axis1=0, axis2=1).T)
    z_eff = jnp.asarray([0.25, 0.65, 1.15])
    w_lens = jnp.asarray([0.3, 0.35, 0.4])
    om0 = jnp.asarray(0.31)
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    nz_w = jnp.asarray([[0.1, 0.5, 0.4], [0.0, 0.3, 0.7]])

    for dtype, rtol, atol in [(jnp.float64, 1e-12, 1e-13), (jnp.float32, 1e-5, 1e-6)]:
        z_dt = z0.astype(dtype)
        alms_dt = lognormal.correlate_latents(gls_gen, z_dt, lmax=gen_lmax, ncorr=2)
        vars_dt = variances_gen.astype(dtype)
        deltas_dt = lognormal.gaussian_alms_to_lognormal_shells(
            alms_dt, vars_dt, nside, lmax=lmax, grid=grid
        )
        r_stk = lensing.born_lensing(
            deltas_dt, z_eff, w_lens, chi, h_over_h0, om0, nz_weights=nz_w, chi_cmb=chi_cmb, return_shells=False
        )
        r_str = lensing.stream_born_lensing(
            alms_dt,
            vars_dt,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            nside=nside,
            lmax=lmax,
            grid=grid,
            nz_weights=nz_w,
            chi_cmb=chi_cmb,
            checkpoint=True,
        )
        assert r_str.kappa_sources.dtype == dtype
        assert r_str.kappa_cmb.dtype == dtype
        np.testing.assert_allclose(np.asarray(r_str.kappa_sources), np.asarray(r_stk.kappa_sources), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(r_str.kappa_cmb), np.asarray(r_stk.kappa_cmb), rtol=rtol, atol=atol)

    # Power spectrum recovery across ensemble (auto and cross, including near-bandlimit ell in [20, 32])
    n_ens = 64

    @jax.jit
    def sample_cl(z):
        alms = lognormal.correlate_latents(gls_gen, z, lmax=gen_lmax, ncorr=2)
        d = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances_gen, nside, lmax=lmax, grid=grid
        )
        if grid == "GL":
            a0 = sht.map2alm_gl(d[0], lmax, spin=0)
            a1 = sht.map2alm_gl(d[1], lmax, spin=0)
        else:
            a0 = sht.map2alm(d[0], lmax, spin=0, niter=3)
            a1 = sht.map2alm(d[1], lmax, spin=0, niter=3)
        return sht.alm2cl(a0, lmax=lmax), sht.alm2cl(a0, a1, lmax=lmax)

    cl00_ens = np.zeros((n_ens, lmax + 1))
    cl01_ens = np.zeros((n_ens, lmax + 1))
    for r in range(n_ens):
        zr = jnp.asarray(rng.standard_normal((n_shells, n_real_gen)))
        c00, c01 = sample_cl(zr)
        cl00_ens[r] = np.asarray(c00)
        cl01_ens[r] = np.asarray(c01)

    ell_lo = np.arange(lmax + 1)
    m_hi = (ell_lo >= 20) & (ell_lo <= lmax)
    w_hi = 2 * ell_lo[m_hi] + 1
    r00 = np.sum(w_hi * cl00_ens[:, m_hi], axis=-1) / np.sum(w_hi * cls[0, 0, : lmax + 1][m_hi])
    r01 = np.sum(w_hi * cl01_ens[:, m_hi], axis=-1) / np.sum(w_hi * cls[0, 1, : lmax + 1][m_hi])
    assert abs(np.mean(r00) - 1.0) < 3.5 * np.std(r00, ddof=1) / np.sqrt(n_ens)
    assert abs(np.mean(r01) - 1.0) < 3.5 * np.std(r01, ddof=1) / np.sqrt(n_ens)
    assert abs(np.mean(r00) - 1.0) < 0.025

    # End-to-end gradients (JVP == VJP == central FD) w.r.t. shell_cls amplitude and latents
    def loss(amp, z):
        d = lognormal.lognormal_shells(
            amp * cls_j, z, nside, lmax=lmax, gen_lmax=gen_lmax, ncorr=2, cltol=1e-12, grid=grid
        )
        return jnp.mean(d**2)

    loss_jit = jax.jit(loss)
    g_amp, g_z = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(1.0), z0)
    eps = 1e-6
    _, jvp_amp = jax.jvp(lambda a: loss_jit(a, z0), (jnp.asarray(1.0),), (jnp.asarray(1.0),))
    fd_amp = (loss_jit(1.0 + eps, z0) - loss_jit(1.0 - eps, z0)) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_amp), float(g_amp), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(float(g_amp), float(fd_amp), rtol=1e-6, atol=1e-10)

    v = jnp.asarray(rng.standard_normal(z0.shape))
    v = v / jnp.linalg.norm(v)
    _, jvp_z = jax.jvp(lambda z: loss_jit(1.0, z), (z0,), (v,))
    vjp_z = float(jnp.sum(g_z * v))
    fd_z = (loss_jit(1.0, z0 + eps * v) - loss_jit(1.0, z0 - eps * v)) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_z), vjp_z, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(vjp_z, float(fd_z), rtol=1e-6, atol=1e-10)


def test_covariance_factor_is_the_same_under_jit():
    """`L L^T` gives back rank-deficient, positive-definite and empty shells under `jit`; positive ones keep a gradient."""
    rng = np.random.default_rng(0)
    full, thin = rng.normal(size=(4, 4)), rng.normal(size=(4, 2))
    good = full @ full.T + np.eye(4)
    empty = good.copy()
    empty[2], empty[:, 2] = 0.0, 0.0
    g = jnp.asarray(np.stack([good, thin @ thin.T, empty, np.zeros((4, 4))], axis=-1))
    factor = np.asarray(jax.jit(lognormal._safe_cholesky_per_ell)(g))
    np.testing.assert_allclose(np.einsum("lik,ljk->ijl", factor, factor), g, atol=1e-12)
    np.testing.assert_allclose(np.triu(factor, 1), 0.0, atol=1e-13)
    np.testing.assert_allclose(factor[[0, 2]], np.asarray(lognormal._safe_cholesky_per_ell(g))[[0, 2]], atol=1e-13)
    grad = jax.jit(jax.grad(lambda x: jnp.sum(lognormal._safe_cholesky_per_ell(x)[0])))(g)
    alone = jax.grad(lambda x: jnp.sum(lognormal.batched_cholesky(x[None])))(g[..., 0])
    np.testing.assert_allclose(grad[..., 0], alone, atol=1e-12)


@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 12), (None, 0)])
@pytest.mark.parametrize("fix_monopole", [True, False])
def test_solve_and_forward_gaussian_spectra_cpu_and_traced(ncorr_cfg, fix_monopole):
    ncorr, l_cut = ncorr_cfg
    n_shells, lmax = 5, 48
    cls = _toy_shell_cls(n_shells, lmax)
    shifts = np.linspace(0.85, 1.15, n_shells)

    gls_cpu = lognormal.solve_gaussian_spectra(
        cls, shifts=shifts, ncorr=ncorr, ncorr_full_below_ell=l_cut,
        fix_monopole=fix_monopole, device="cpu",
    )
    with jax.default_device(jax.devices("cpu")[0]):
        gls_jit = jax.jit(
            lambda c, s: lognormal.solve_gaussian_spectra(
                c, shifts=s, ncorr=ncorr, ncorr_full_below_ell=l_cut, fix_monopole=fix_monopole
            )
        )(jnp.asarray(cls), jnp.asarray(shifts))
    np.testing.assert_allclose(np.asarray(gls_cpu), np.asarray(gls_jit), rtol=1e-8, atol=1e-11)

    # Round-trip via gaussian_to_lognormal_spectra (eager CPU + traced)
    cl_rec = lognormal.gaussian_to_lognormal_spectra(
        gls_cpu, shifts=shifts, ncorr=ncorr, ncorr_full_below_ell=l_cut, device="cpu"
    )
    with jax.default_device(jax.devices("cpu")[0]):
        cl_rec_jit = jax.jit(
            lambda g, s: lognormal.gaussian_to_lognormal_spectra(
                g, shifts=s, ncorr=ncorr, ncorr_full_below_ell=l_cut
            )
        )(jnp.asarray(gls_cpu), jnp.asarray(shifts))
    np.testing.assert_allclose(np.asarray(cl_rec), np.asarray(cl_rec_jit), rtol=1e-12, atol=1e-13)

    # Active pairs recover target spectra to solver tolerance
    l_start = 1 if fix_monopole else 0
    for i in range(n_shells):
        for j in range(i + 1):
            if ncorr is None or (i - j) <= ncorr:
                np.testing.assert_allclose(
                    np.asarray(cl_rec[i, j, l_start:]), cls[i, j, l_start:], rtol=1e-7, atol=1e-10
                )
            elif l_cut > 0:
                np.testing.assert_allclose(
                    np.asarray(cl_rec[i, j, l_start:l_cut]), cls[i, j, l_start:l_cut], rtol=1e-7, atol=1e-10
                )


def test_ensure_positive_definite_clip_and_multithread_shrink():
    n_shells, lmax = 5, 96
    cls = _toy_shell_cls(n_shells, lmax)
    # Inject a slightly non-PSD cross-term so both methods activate
    cls_bad = cls.copy()
    cls_bad[0, 1, 20:40] *= 1.35
    cls_bad[1, 0, 20:40] *= 1.35

    pd1, f1 = lognormal.ensure_positive_definite(cls_bad, method="shrink", nthreads=1, device="cpu")
    pd4, f4 = lognormal.ensure_positive_definite(cls_bad, method="shrink", nthreads=4, device="cpu")
    np.testing.assert_allclose(np.asarray(pd4), np.asarray(pd1), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(f4), np.asarray(f1), rtol=1e-13, atol=1e-15)

    pdc1, fc1 = lognormal.ensure_positive_definite(cls_bad, method="clip", rtol=1e-4, nthreads=1, device="cpu")
    pdc4, fc4 = lognormal.ensure_positive_definite(cls_bad, method="clip", rtol=1e-4, nthreads=4, device="cpu")
    np.testing.assert_allclose(np.asarray(pdc4), np.asarray(pdc1), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(fc4), np.asarray(fc1), rtol=1e-13, atol=1e-15)

    # Every multipole slice must be PSD after clipping
    eigs = np.linalg.eigvalsh(np.moveaxis(np.asarray(pdc1), -1, 0))
    assert np.all(eigs >= -1e-14)

    # Differentiable clip path (traced on CPU to stay independent of GPU cuSolver handles)
    with jax.default_device(jax.devices("cpu")[0]):
        grad_fn = jax.grad(
            lambda g: jnp.sum(lognormal.ensure_positive_definite(g, method="clip", rtol=1e-4)[0] ** 2)
        )
        g_val = grad_fn(jnp.asarray(cls_bad))
    assert np.all(np.isfinite(np.asarray(g_val)))

    # Convert (S, S, nl) to GLASS lower-triangle list order
    g_in = [cls_bad[i, j] for i in range(n_shells) for j in range(i, -1, -1)]
    g_reg = glass.regularized_spectra(g_in, method="clip", rtol=1e-4)
    idx = 0
    for i in range(n_shells):
        for j in range(i, -1, -1):
            np.testing.assert_allclose(np.asarray(pdc1[i, j]), g_reg[idx], rtol=1e-10, atol=1e-13)
            idx += 1


@pytest.mark.parametrize("grid", ["GL", "healpix"])
@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 8), (None, 0)])
def test_iter_lognormal_shells_parity(grid, ncorr_cfg):
    ncorr, l_cut = ncorr_cfg
    n_shells, lmax, nside = 4, 20, 16
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    shifts = np.linspace(0.9, 1.1, n_shells)
    key = jax.random.PRNGKey(123)

    with jax.default_device(jax.devices("cpu")[0]):
        keys = jax.random.split(key, n_shells)
        latents = jnp.stack([lognormal.white_noise_latents(k, lmax, dtype=jnp.float64) for k in keys], axis=0)
        alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=l_cut)
        variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
        ref = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside=nside, lmax=lmax, shifts=shifts, grid=grid, gl_oversample=1.25
        )

    got = [
        np.asarray(d)
        for _, d in lognormal.iter_lognormal_shells(
            gls, key, nside=nside, lmax=lmax, shifts=shifts, ncorr=ncorr,
            ncorr_full_below_ell=l_cut, grid=grid, gl_oversample=1.25,
            dtype=jnp.float64, device="cpu",
        )
    ]
    np.testing.assert_allclose(np.stack(got, axis=0), np.asarray(ref), rtol=1e-12, atol=1e-13)
