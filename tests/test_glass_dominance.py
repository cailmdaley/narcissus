"""Tests for GLASS-dominance speedups, GPU SHT/streaming, and 3x2pt/catalog APIs."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import _gpu_sht, lensing, lognormal, sht
from narcissus.galaxies import catalog, clustering

jax.config.update("jax_enable_x64", True)

_HAS_GPU = _gpu_sht.resolve_device("auto") == "gpu"


def _toy_cls(n_shells: int, lmax: int, amp: float = 1e-2) -> np.ndarray:
    """Smooth positive-definite symmetric `(S, S, lmax+1)` target spectra."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = amp / (ell + 10.0) ** 2.2
    base[0] = 0.0
    base[1] = 0.0
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(i + 1):
            lag = i - j
            corr = math.exp(-0.45 * lag) * (1.0 - 0.12 * (lag > 0) * (ell / max(lmax, 1)))
            scale = math.sqrt((1.0 + 0.08 * i) * (1.0 + 0.08 * j))
            c = base * corr * scale
            cls[i, j] = c
            cls[j, i] = c
    return cls


def _flat_geometry(n_shells: int, chi_max: float = 1.6, omega_m0: float = 0.31):
    edges = jnp.linspace(0.0, chi_max, n_shells + 1, dtype=jnp.float64)
    chi = 0.5 * (edges[:-1] + edges[1:])
    z_grid = jnp.linspace(0.0, 4.0, 2001, dtype=jnp.float64)
    chi_grid, h_grid = lensing.flat_lcdm_background(z_grid, omega_m0)
    z_eff = jnp.interp(chi, chi_grid, z_grid)
    h = jnp.interp(chi, chi_grid, h_grid)
    w_lens = (edges[1:] - edges[:-1]) * h
    return z_eff, w_lens, chi, h, omega_m0


# ---------------------------------------------------------------------------
# Cosmology: linear_windows & partition_nz + CAMB sparse-window densification
# ---------------------------------------------------------------------------


def test_linear_windows_and_partition_nz_match_glass():
    zb = np.linspace(0.0, 1.5, 16)
    shells_dense = theory.linear_windows(zb, dz=1e-3)
    shells_sparse = theory.linear_windows(zb, dz=None)
    assert len(shells_dense) == len(zb) - 2
    assert all(len(s.za) >= 16 and np.max(np.diff(s.za)) <= 1.05e-3 for s in shells_dense)
    assert all(len(s.za) == 3 for s in shells_sparse)

    # Custom weight callback tilts the window profile while preserving zeff = zmid
    shells_w = theory.linear_windows(zb, dz=2e-3, weight=lambda z: 1.0 + z)
    assert all(np.all(s.wa >= 0.0) for s in shells_w)
    assert shells_w[0].zeff == shells_dense[0].zeff
    z_mean_w = float(np.trapezoid(shells_w[0].wa * shells_w[0].za, shells_w[0].za) / np.trapezoid(shells_w[0].wa, shells_w[0].za))
    assert z_mean_w > shells_dense[0].zeff

    z = np.linspace(0.0, 1.6, 801)
    nz1 = np.exp(-0.5 * ((z - 0.55) / 0.15) ** 2)
    nz2 = np.exp(-0.5 * ((z - 0.95) / 0.18) ** 2)
    nz_2d = np.stack([nz1, nz2], axis=0)

    w_nnls = theory.partition_nz(z, nz_2d, shells_dense, method="nnls")
    w_lstsq = theory.partition_nz(z, nz_2d, shells_dense, method="lstsq")
    w_rest = theory.partition_nz(z, nz_2d, shells_dense, method="restrict")
    assert w_nnls.shape == (len(shells_dense), 2)
    assert np.all(w_nnls >= 0.0)
    assert w_lstsq.shape == w_rest.shape == (len(shells_dense), 2)

    w_norm = theory.partition_nz(z, nz_2d, shells_dense, method="nnls", normalize=True)
    np.testing.assert_allclose(np.sum(w_norm, axis=0), 1.0, rtol=1e-12)

    # 1D input returns 1D output
    w_1d = theory.partition_nz(z, nz1, shells_dense, method="nnls")
    assert w_1d.shape == (len(shells_dense),)
    np.testing.assert_allclose(w_1d, w_nnls[:, 0], rtol=1e-11, atol=1e-14)

    glass = pytest.importorskip("glass")
    g_shells = glass.linear_windows(zb, dz=1e-3)
    for ns, gs in zip(shells_dense, g_shells, strict=True):
        np.testing.assert_allclose(ns.za, gs.za, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(ns.wa, gs.wa, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(ns.zeff, gs.zeff, rtol=1e-12, atol=1e-13)
    g_nnls = glass.partition(z, nz_2d, g_shells, method="nnls")
    g_rest = glass.partition(z, nz_2d, g_shells, method="restrict")
    np.testing.assert_allclose(w_nnls, g_nnls, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(w_rest, g_rest, rtol=1e-12, atol=1e-13)


def test_camb_matter_shell_cls_accepts_sparse_3pt_windows():
    camb = pytest.importorskip("camb")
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


# ---------------------------------------------------------------------------
# Lognormal: batched solver, forward spectra, clip regularization, iterator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 12), (None, 0)])
@pytest.mark.parametrize("fix_monopole", [True, False])
def test_solve_and_forward_gaussian_spectra_cpu_and_traced(ncorr_cfg, fix_monopole):
    ncorr, l_cut = ncorr_cfg
    n_shells, lmax = 5, 48
    cls = _toy_cls(n_shells, lmax)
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


@pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
def test_solve_and_forward_gaussian_spectra_gpu_and_x64_false():
    n_shells, lmax = 6, 64
    cls = _toy_cls(n_shells, lmax)
    shifts = np.linspace(0.9, 1.1, n_shells)

    gls_cpu = lognormal.solve_gaussian_spectra(cls, shifts=shifts, ncorr=2, device="cpu")
    gls_gpu = lognormal.solve_gaussian_spectra(cls, shifts=shifts, ncorr=2, device="gpu")
    np.testing.assert_allclose(np.asarray(gls_gpu), np.asarray(gls_cpu), rtol=1e-9, atol=1e-11)

    cl_gpu = lognormal.gaussian_to_lognormal_spectra(gls_gpu, shifts=shifts, ncorr=2, device="gpu")
    cl_cpu = lognormal.gaussian_to_lognormal_spectra(gls_cpu, shifts=shifts, ncorr=2, device="cpu")
    np.testing.assert_allclose(np.asarray(cl_gpu), np.asarray(cl_cpu), rtol=1e-12, atol=1e-13)

    # Must stay accurate even when caller leaves JAX default x64=False!
    with jax.enable_x64(False):
        gls_gpu_32 = lognormal.solve_gaussian_spectra(cls, shifts=shifts, ncorr=2, device="gpu")
    np.testing.assert_allclose(np.asarray(gls_gpu_32), np.asarray(gls_cpu), rtol=1e-5, atol=1e-7)


def test_ensure_positive_definite_clip_and_multithread_shrink():
    n_shells, lmax = 5, 96
    cls = _toy_cls(n_shells, lmax)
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

    glass = pytest.importorskip("glass")
    # Convert (S, S, nl) to GLASS lower-triangle list order
    g_in = [cls_bad[i, j] for i in range(n_shells) for j in range(i, -1, -1)]
    g_reg = glass.regularized_spectra(g_in, method="clip", rtol=1e-4)
    idx = 0
    for i in range(n_shells):
        for j in range(i, -1, -1):
            np.testing.assert_allclose(np.asarray(pdc1[i, j]), g_reg[idx], rtol=1e-10, atol=1e-13)
            idx += 1


def test_safe_cholesky_per_ell_rank_deficient_psd():
    """Clipped PSD spectra with zero eigenvalues factor via QR without LinAlgError."""
    n_shells, lmax = 4, 8
    gls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    # ell=0: all empty shells; ell=1..4: rank-deficient PSD (shells 0 and 1 identical, shell 3 empty)
    base = np.array(
        [
            [1.0, 1.0, 0.4, 0.0],
            [1.0, 1.0, 0.4, 0.0],
            [0.4, 0.4, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    for ell in range(1, 5):
        gls[:, :, ell] = base * (1.0 / ell)
    # ell=5..8: strictly positive definite on active shells 0..2, empty shell 3
    pd = np.array(
        [
            [1.0, 0.3, 0.1, 0.0],
            [0.3, 0.8, 0.2, 0.0],
            [0.1, 0.2, 0.6, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    for ell in range(5, lmax + 1):
        gls[:, :, ell] = pd * (1.0 / ell)

    g_psd, _ = lognormal.ensure_positive_definite(jnp.asarray(gls), method="clip")
    chol = np.asarray(lognormal._safe_cholesky_per_ell(g_psd))
    assert chol.shape == (lmax + 1, n_shells, n_shells)
    assert np.all(np.isfinite(chol))
    for ell in range(lmax + 1):
        L = chol[ell]
        # Strictly lower-triangular with non-negative diagonal
        np.testing.assert_allclose(np.triu(L, k=1), 0.0, atol=1e-15)
        assert np.all(np.diag(L) >= 0.0)
        np.testing.assert_allclose(L @ L.T, np.asarray(g_psd[:, :, ell]), rtol=1e-13, atol=1e-14)
    # Strictly PD slices match numpy Cholesky exactly
    for ell in range(5, lmax + 1):
        np.testing.assert_allclose(chol[ell, :3, :3], np.linalg.cholesky(np.asarray(g_psd[:3, :3, ell])), rtol=1e-14, atol=1e-15)
    # End-to-end correlate_latents with ncorr=None runs cleanly without LinAlgError
    keys = jax.random.split(jax.random.PRNGKey(0), n_shells)
    latents = jnp.stack([lognormal.white_noise_latents(k, lmax, dtype=jnp.float64) for k in keys], axis=0)
    alms = lognormal.correlate_latents(g_psd, latents, lmax=lmax, ncorr=None)
    assert np.all(np.isfinite(np.asarray(alms)))


@pytest.mark.parametrize("grid", ["GL", "healpix"])
@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 8), (None, 0)])
def test_iter_lognormal_shells_parity(grid, ncorr_cfg):
    ncorr, l_cut = ncorr_cfg
    n_shells, lmax, nside = 4, 20, 16
    gls = jnp.asarray(_toy_cls(n_shells, lmax))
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


# ---------------------------------------------------------------------------
# GPU SHT parity vs ducc0 (GL spin-0/2 + off-grid synthesis_points)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("odd_ntheta", [False, True])
def test_gpu_gl_sht_parity_vs_ducc0(dtype, odd_ntheta):
    lmax = 48
    ntheta = (lmax + 5) if odd_ntheta else (lmax + 4)
    nphi = 2 * ntheta
    cdtype = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
    tol_rms = 5e-6 if dtype == jnp.float32 else 1e-12

    def _rel_rms(a, b):
        aa, bb = np.asarray(a, dtype=np.complex128), np.asarray(b, dtype=np.complex128)
        return float(np.linalg.norm(aa - bb) / np.linalg.norm(bb))

    rng = np.random.default_rng(7)
    nalm = sht.nalm(lmax)
    alm0 = (rng.normal(size=nalm) + 1j * rng.normal(size=nalm)).astype(np.complex128)
    alm0[: lmax + 1] = alm0[: lmax + 1].real
    alm0_j = jnp.asarray(alm0, dtype=cdtype)

    m_cpu = sht.alm2map_gl(alm0_j, lmax=lmax, spin=0, ntheta=ntheta, nphi=nphi, backend="ducc0")
    m_gpu = sht.alm2map_gl(alm0_j, lmax=lmax, spin=0, ntheta=ntheta, nphi=nphi, backend="gpu")
    assert _rel_rms(m_gpu, m_cpu) < tol_rms

    a_cpu = sht.map2alm_gl(m_cpu, lmax=lmax, spin=0, backend="ducc0")
    a_gpu = sht.map2alm_gl(m_gpu, lmax=lmax, spin=0, backend="gpu")
    assert _rel_rms(a_gpu, a_cpu) < tol_rms

    adj_cpu = sht.adjoint_alm2map_gl(m_cpu, lmax=lmax, spin=0, backend="ducc0")
    adj_gpu = sht.adjoint_alm2map_gl(m_gpu, lmax=lmax, spin=0, backend="gpu")
    assert _rel_rms(adj_gpu, adj_cpu) < tol_rms

    # Spin-2
    alm2 = (rng.normal(size=(2, nalm)) + 1j * rng.normal(size=(2, nalm))).astype(np.complex128)
    alm2[:, : lmax + 1] = alm2[:, : lmax + 1].real
    ell, _ = sht.alm_ell_m(lmax)
    alm2[:, ell < 2] = 0.0
    alm2_j = jnp.asarray(alm2, dtype=cdtype)

    qu_cpu = sht.alm2map_gl(alm2_j, lmax=lmax, spin=2, ntheta=ntheta, nphi=nphi, backend="ducc0")
    qu_gpu = sht.alm2map_gl(alm2_j, lmax=lmax, spin=2, ntheta=ntheta, nphi=nphi, backend="gpu")
    assert _rel_rms(qu_gpu, qu_cpu) < tol_rms

    eb_cpu = sht.map2alm_gl(qu_cpu, lmax=lmax, spin=2, backend="ducc0")
    eb_gpu = sht.map2alm_gl(qu_gpu, lmax=lmax, spin=2, backend="gpu")
    assert _rel_rms(eb_gpu, eb_cpu) < tol_rms

    adj2_cpu = sht.adjoint_alm2map_gl(qu_cpu, lmax=lmax, spin=2, backend="ducc0")
    adj2_gpu = sht.adjoint_alm2map_gl(qu_gpu, lmax=lmax, spin=2, backend="gpu")
    assert _rel_rms(adj2_gpu, adj2_cpu) < tol_rms


@pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "dec_range",
    [(30.0, 89.99), (-89.99, -30.0), (-25.0, 25.0), (-89.9, 89.9)],
)
def test_gpu_synthesis_points_all_footprints_and_x64_false(dec_range):
    lmax = 64
    rng = np.random.default_rng(42)
    nalm = sht.nalm(lmax)
    ell, _ = sht.alm_ell_m(lmax)
    damp = 1.0 / (ell + 5.0)

    a0 = ((rng.normal(size=nalm) + 1j * rng.normal(size=nalm)) * damp).astype(np.complex64)
    a0[: lmax + 1] = a0[: lmax + 1].real
    a2 = ((rng.normal(size=(2, nalm)) + 1j * rng.normal(size=(2, nalm))) * damp[None, :]).astype(np.complex64)
    a2[:, : lmax + 1] = a2[:, : lmax + 1].real
    a2[:, ell < 2] = 0.0

    ra = rng.uniform(0.0, 360.0, size=2000)
    dec = rng.uniform(dec_range[0], dec_range[1], size=2000)

    k_cpu = np.asarray(sht.synthesis_points(a0, ra, dec, lmax=lmax, spin=0, device="cpu"))
    qu_cpu = np.asarray(sht.synthesis_points(a2, ra, dec, lmax=lmax, spin=2, device="cpu"))

    with jax.enable_x64(False):
        k_gpu = np.asarray(sht.synthesis_points(a0, ra, dec, lmax=lmax, spin=0, device="gpu"))
        qu_gpu = np.asarray(sht.synthesis_points(a2, ra, dec, lmax=lmax, spin=2, device="gpu"))

    rel_k = np.linalg.norm(k_gpu - k_cpu) / np.linalg.norm(k_cpu)
    rel_qu = np.linalg.norm(qu_gpu - qu_cpu) / np.linalg.norm(qu_cpu)
    assert rel_k < 5e-5
    assert rel_qu < 5e-5


# ---------------------------------------------------------------------------
# Lensing: return_alm, CPU/GPU streaming parity, ncorr=None > 8, grads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("ncorr_cfg", [(2, 0), (2, 10), (None, 0)])
def test_stream_born_return_alm_cpu_and_traced_parity(dtype, ncorr_cfg):
    ncorr, l_cut = ncorr_cfg
    # Use 10 shells so ncorr=None exercises the k > 8 fori_loop path!
    n_shells, lmax = 10, 24
    gls = jnp.asarray(_toy_cls(n_shells, lmax), dtype=jnp.float64)
    shifts = jnp.linspace(0.9, 1.1, n_shells, dtype=jnp.float64)
    z_eff, w_lens, chi, h, om0 = _flat_geometry(n_shells)
    chi_cmb, _ = lensing.flat_lcdm_background(jnp.asarray(1090.0), om0)
    chi_src = jnp.linspace(0.1, float(chi[-1]) * 0.95, 20)
    nz = jnp.stack([
        jnp.exp(-0.5 * ((chi_src - 0.4 * chi[-1]) / (0.18 * chi[-1])) ** 2),
        jnp.exp(-0.5 * ((chi_src - 0.75 * chi[-1]) / (0.20 * chi[-1])) ** 2),
    ])
    w_cmb = lensing.born_cmb_weights(z_eff, w_lens, chi, h, chi_cmb, om0)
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
        gls = jnp.asarray(_toy_cls(n_shells, lmax), dtype=jnp.float64)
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


@pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("ncorr_cfg", [(3, 0), (2, 10), (None, 0)])
@pytest.mark.parametrize("return_alm", [False, True])
def test_stream_born_gpu_vs_cpu_exact_parity(dtype, ncorr_cfg, return_alm):
    ncorr, l_cut = ncorr_cfg
    n_shells, lmax = 10, 32
    gls = jnp.asarray(_toy_cls(n_shells, lmax), dtype=jnp.float64)
    shifts = jnp.linspace(0.9, 1.1, n_shells, dtype=jnp.float64)
    rng = np.random.default_rng(11)
    # Include an all-zero shell (shell 0) and a partial-zero row to exercise zero-skipping!
    weights = rng.uniform(0.0, 0.3, size=(3, n_shells))
    weights[:, 0] = 0.0
    weights[0, 5:] = 0.0
    key = jax.random.PRNGKey(2026)

    out_cpu = lensing.stream_born_convergence_from_key(
        gls, key, weights, ncorr=ncorr, ncorr_full_below_ell=l_cut,
        lmax=lmax, shifts=shifts, grid="GL", gl_oversample=1.5, dtype=dtype,
        nthreads=4, return_alm=return_alm, device="cpu",
    )
    out_gpu = lensing.stream_born_convergence_from_key(
        gls, key, weights, ncorr=ncorr, ncorr_full_below_ell=l_cut,
        lmax=lmax, shifts=shifts, grid="GL", gl_oversample=1.5, dtype=dtype,
        nthreads=4, return_alm=return_alm, device="gpu",
    )
    assert out_gpu.shape == out_cpu.shape
    rtol = 1e-11 if dtype == jnp.float64 else 3e-5
    atol = 1e-12 if dtype == jnp.float64 else 3e-6
    np.testing.assert_allclose(np.asarray(out_gpu), np.asarray(out_cpu), rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Galaxies: catalog helpers + paint_sources GPU parity + clustering off-grid
# ---------------------------------------------------------------------------


def test_catalog_geometry_and_sampling_helpers():
    rng = np.random.default_rng(17)
    ra = rng.uniform(120.0, 140.0, size=500)
    dec = rng.uniform(35.0, 55.0, size=500)

    rots = catalog.random_placements(ra, dec, n=4, key=jax.random.PRNGKey(1), gap_deg=5.0, nside=32)
    assert rots.shape == (4, 3, 3)
    for r in rots:
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-12)

    ra_r, dec_r, psi = catalog.rotate_positions(ra, dec, rots[0])
    ra_back, dec_back, psi_back = catalog.rotate_positions(ra_r, dec_r, rots[0].T)
    np.testing.assert_allclose(ra_back, ra, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(dec_back, dec, rtol=1e-10, atol=1e-10)
    # Forward + inverse tangent-frame rotations cancel mod 2*pi
    np.testing.assert_allclose(np.sin(psi + psi_back), 0.0, atol=1e-10)

    e1, e2 = catalog.sample_intrinsic_ellipticity(100_000, sigma_e=0.26, key=jax.random.PRNGKey(2))
    e_abs = np.hypot(np.asarray(e1), np.asarray(e2))
    assert np.all(e_abs < 1.0)
    assert abs(float(np.std(e1)) - 0.26) < 3e-3
    assert abs(float(np.std(e2)) - 0.26) < 3e-3

    z_true = np.full(50_000, 0.5)
    z_phot = np.asarray(catalog.gaussian_photoz(z_true, sigma_0=0.05, key=jax.random.PRNGKey(3), lower=0.0, upper=2.0))
    assert np.all((z_phot >= 0.0) & (z_phot <= 2.0))
    assert abs(float(np.std(z_phot)) - 0.05 * 1.5) < 2e-3


@pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
def test_paint_sources_gpu_vs_cpu_parity():
    lmax = 64
    rng = np.random.default_rng(21)
    nalm = sht.nalm(lmax)
    ell, _ = sht.alm_ell_m(lmax)
    k_alm = ((rng.normal(size=nalm) + 1j * rng.normal(size=nalm)) * 1e-2 / (ell + 5.0)).astype(np.complex64)
    k_alm[: lmax + 1] = k_alm[: lmax + 1].real
    k_alm[ell < 2] = 0.0

    n_gal = 5000
    ra = rng.uniform(0.0, 360.0, size=n_gal)
    dec = rng.uniform(30.0, 80.0, size=n_gal)
    e_mod = np.abs(rng.normal(0.0, 0.25, size=n_gal)).clip(0.0, 0.95).astype(np.float32)
    b_idx = rng.integers(0, 2, size=n_gal, dtype=np.int32)
    k_alms = np.stack([k_alm, 0.8 * k_alm], axis=0)
    key = jax.random.PRNGKey(99)

    out_cpu = catalog.paint_sources(
        ra, dec, e_mod, kappa_alm=k_alms, tomo_bin=b_idx, key=key, lmax=lmax, device="cpu"
    )
    out_gpu = catalog.paint_sources(
        ra, dec, e_mod, kappa_alm=k_alms, tomo_bin=b_idx, key=key, lmax=lmax, device="gpu"
    )
    for field in ("g1_true", "g2_true", "e1", "e2"):
        c = np.asarray(getattr(out_cpu, field))
        g = np.asarray(getattr(out_gpu, field))
        rel = np.linalg.norm(g - c) / max(np.linalg.norm(c), 1e-12)
        assert rel < 5e-5, f"{field}: rel={rel}"


def test_clustering_shell_weights_stein_and_sample_galaxies_from_alm():
    zb = np.linspace(0.0, 1.0, 11)
    shells = theory.linear_windows(zb, dz=1e-3)
    z = np.linspace(0.0, 1.0, 501)
    nz = np.exp(-0.5 * ((z - 0.5) / 0.15) ** 2)
    sw = np.asarray(clustering.shell_weights(shells, z, nz, ngal=10.0))
    assert sw.shape == (len(shells),)
    np.testing.assert_allclose(np.sum(sw), 10.0, rtol=1e-12)

    # Stein bias correction: b <= 1 unchanged; b > 1 lifts raw bias to hit target linear bias
    rng = np.random.default_rng(31)
    g = rng.normal(0.0, 0.7, size=200_000)
    delta = np.expm1(g - 0.5 * np.var(g))
    assert clustering.stein_bias_correction(delta, 0.9) == 0.9
    b_raw_full = clustering.stein_bias_correction(delta, 2.0, damping=1.0)
    b_raw_damped = clustering.stein_bias_correction(delta, 2.0, damping=0.85)
    assert 2.0 < b_raw_damped < b_raw_full
    w_clip = np.maximum(1.0 + b_raw_full * delta, 0.0)
    b_eff = float(np.cov(w_clip, g)[0, 1] / (np.mean(w_clip) * np.var(g)))
    assert abs(b_eff - 2.0) < 0.02

    # Off-grid Poisson sampling from delta_alm with visibility mask
    lmax = 32
    nalm = sht.nalm(lmax)
    ell, _ = sht.alm_ell_m(lmax)
    d_alm = ((rng.normal(size=nalm) + 1j * rng.normal(size=nalm)) * 0.05 / (ell + 4.0)).astype(np.complex64)
    d_alm[: lmax + 1] = d_alm[: lmax + 1].real
    d_alm[0] = 0.0

    # North-cap visibility mask at nside=16
    nside = 16
    npix = sht.nside2npix(nside)
    import healpy as hp
    th_pix, _ = hp.pix2ang(nside, np.arange(npix))
    vis = (th_pix < math.radians(60.0)).astype(np.float64)

    ra_c, dec_c, over_c = clustering.sample_galaxies_from_alm(
        d_alm, ngal=0.002, key=jax.random.PRNGKey(55), visibility=vis,
        lmax=lmax, nthreads=2, device="cpu", return_over=True,
    )
    assert over_c == 0
    assert ra_c.size > 1000
    assert np.all(dec_c >= 25.0)

    if _HAS_GPU:
        ra_g, dec_g, over_g = clustering.sample_galaxies_from_alm(
            d_alm, ngal=0.002, key=jax.random.PRNGKey(55), visibility=vis,
            lmax=lmax, nthreads=2, device="gpu", return_over=True,
        )
        assert over_g == 0
        assert abs(ra_g.size - ra_c.size) / ra_c.size < 1e-4
        assert np.all(dec_g >= 25.0)
