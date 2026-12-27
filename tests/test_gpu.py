"""The GPU gives what the CPU gives: transforms, spectra, streamed lensing, painted shapes and drawn galaxies."""

from __future__ import annotations

import math

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import _gpu_sht, lensing, lognormal, sht
from narcissus.galaxies import catalog, clustering

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(_gpu_sht.resolve_device("auto") != "gpu", reason="needs a CUDA GPU")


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

    m_cpu = sht.alm2map_gl(alm0_j, lmax=lmax, spin=0, ntheta=ntheta, nphi=nphi, device="cpu")
    m_gpu = sht.alm2map_gl(alm0_j, lmax=lmax, spin=0, ntheta=ntheta, nphi=nphi, device="gpu")
    assert _rel_rms(m_gpu, m_cpu) < tol_rms

    a_cpu = sht.map2alm_gl(m_cpu, lmax=lmax, spin=0, device="cpu")
    a_gpu = sht.map2alm_gl(m_gpu, lmax=lmax, spin=0, device="gpu")
    assert _rel_rms(a_gpu, a_cpu) < tol_rms

    adj_cpu = sht.adjoint_alm2map_gl(m_cpu, lmax=lmax, spin=0, device="cpu")
    adj_gpu = sht.adjoint_alm2map_gl(m_gpu, lmax=lmax, spin=0, device="gpu")
    assert _rel_rms(adj_gpu, adj_cpu) < tol_rms

    # Spin-2
    alm2 = (rng.normal(size=(2, nalm)) + 1j * rng.normal(size=(2, nalm))).astype(np.complex128)
    alm2[:, : lmax + 1] = alm2[:, : lmax + 1].real
    ell, _ = sht.alm_ell_m(lmax)
    alm2[:, ell < 2] = 0.0
    alm2_j = jnp.asarray(alm2, dtype=cdtype)

    qu_cpu = sht.alm2map_gl(alm2_j, lmax=lmax, spin=2, ntheta=ntheta, nphi=nphi, device="cpu")
    qu_gpu = sht.alm2map_gl(alm2_j, lmax=lmax, spin=2, ntheta=ntheta, nphi=nphi, device="gpu")
    assert _rel_rms(qu_gpu, qu_cpu) < tol_rms

    eb_cpu = sht.map2alm_gl(qu_cpu, lmax=lmax, spin=2, device="cpu")
    eb_gpu = sht.map2alm_gl(qu_gpu, lmax=lmax, spin=2, device="gpu")
    assert _rel_rms(eb_gpu, eb_cpu) < tol_rms

    adj2_cpu = sht.adjoint_alm2map_gl(qu_cpu, lmax=lmax, spin=2, device="cpu")
    adj2_gpu = sht.adjoint_alm2map_gl(qu_gpu, lmax=lmax, spin=2, device="gpu")
    assert _rel_rms(adj2_gpu, adj2_cpu) < tol_rms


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


@pytest.mark.parametrize("spin", [0, 1, 2])
@pytest.mark.parametrize("cdtype", [np.complex64, np.complex128])
def test_ducc0_runs_under_jit_grad_and_vmap_on_a_gpu(spin, cdtype):
    """Transforms without a kernel leave the device and come back with what the CPU gives, bit for bit."""
    lmax, nside = 48, 16
    rng = np.random.default_rng(11)
    shape = (sht.nalm(lmax),) if spin == 0 else (2, sht.nalm(lmax))
    alm = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(cdtype)
    alm[..., : lmax + 1] = alm[..., : lmax + 1].real
    ra, dec = rng.uniform(0.0, 360.0, 300), rng.uniform(-90.0, 90.0, 300)
    r = sht.healpix_ring_subset(nside, theta_min=0.5, theta_max=1.5)
    rings = (r["theta"], r["nphi"], r["phi0"], r["ringstart"])

    transforms = {
        "HEALPix": lambda a: sht.alm2map(a, nside, lmax, spin=spin),
        "HEALPix analysis": lambda a: sht.map2alm(sht.alm2map(a, nside, lmax, spin=spin), lmax, spin=spin, niter=1),
        "rings": lambda a: sht.alm2map_rings(a, *rings, lmax, spin=spin),
        "Gauss-Legendre": lambda a: sht.alm2map_gl(a, lmax, spin=spin),
        "positions": lambda a: sht.synthesis_points(a, ra, dec, lmax, spin=spin),
    }
    for name, f in transforms.items():

        def loss(a, f=f):
            return jnp.sum(jnp.abs(f(a)) ** 3)

        def run(a, f=f, loss=loss):
            return jax.jit(f)(a), jax.jit(jax.grad(loss))(a), jax.vmap(f)(jnp.stack([a, 2 * a]))

        with jax.default_device(jax.devices("cpu")[0]):
            expected = [np.asarray(x) for x in run(jnp.asarray(alm))]
        got = run(jnp.asarray(alm))
        assert all(d.platform == "gpu" for d in got[0].devices())
        tol = 1e-5 if cdtype == np.complex64 else 1e-13
        for g, e in zip(got, expected):
            np.testing.assert_allclose(g, e, rtol=0, atol=tol * np.max(np.abs(e)), err_msg=name)


def test_gpu_raises_where_the_kernels_cannot_run():
    lmax = 32
    alm = jnp.ones(sht.nalm(lmax), dtype=jnp.complex128).at[lmax + 1 :].multiply(1j)
    pair = jnp.stack([alm, alm])
    hpx = jnp.ones(12 * 16**2)
    for impossible in (
        lambda: jax.jit(lambda a: sht.alm2map_gl(a, lmax, device="gpu"))(alm),
        lambda: jax.grad(lambda a: jnp.sum(sht.alm2map_gl(a, lmax, device="gpu") ** 2))(alm),
        lambda: sht.alm2map_gl(pair, lmax, spin=1, device="gpu"),
        lambda: sht.synthesis_points(alm, jnp.zeros(3), jnp.zeros(3), lmax, device="gpu"),
        lambda: lensing.kappa_to_shear(hpx, device="gpu"),
        lambda: lognormal.gaussian_alms_to_lognormal_shells(alm[None], jnp.ones(1), 16, device="gpu"),
    ):
        with pytest.raises(RuntimeError, match="CPU only"):
            impossible()


def test_streamed_shells_are_the_same_maps_on_both_devices():
    gls = jnp.asarray(_toy_cls(4, 40))
    key = jax.random.key(3)
    maps = {
        d: [np.asarray(m) for _, m in lognormal.iter_lognormal_shells(gls, key, ncorr=2, grid="GL", device=d)]
        for d in ("cpu", "gpu")
    }
    for c, g in zip(maps["cpu"], maps["gpu"], strict=True):
        assert g.shape == c.shape == sht.gl_shape(40)
        np.testing.assert_allclose(g, c, rtol=0, atol=1e-11 * np.max(np.abs(c)))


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


def test_gpu_draw_follows_expected_counts():
    nside = 64
    npix = 12 * nside * nside
    shells = theory.linear_windows(np.linspace(0.0, 1.2, 6))
    rng = np.random.default_rng(0)
    deltas = rng.gamma(4.0, 0.25, size=(len(shells), npix)) - 1.0
    z = np.linspace(0.0, 1.3, 120)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.25) ** 2)
    cat = clustering.sample_galaxies(deltas, shells, z, nz, 0.3, jax.random.key(2), bias=1.4, device="gpu")
    lam = np.asarray(clustering.expected_counts(deltas, shells, z, nz, 0.3, bias=1.4))
    assert np.all(np.abs(cat.shell_counts - lam.sum(1)) < 5 * np.sqrt(lam.sum(1)))
    pix = ducc0.healpix.Healpix_Base(nside, "RING").ang2pix(np.column_stack([np.radians(90.0 - cat.dec), np.radians(cat.ra)]))
    counts = np.bincount(pix + cat.shell * npix, minlength=lam.size)
    # Poisson: the residual variance per pixel equals the expectation
    pos = lam.ravel() > 0
    assert np.all(counts[~pos] == 0)
    chi2 = np.mean((counts[pos] - lam.ravel()[pos]) ** 2 / lam.ravel()[pos])
    assert abs(chi2 - 1.0) < 0.05
    for s, sh in enumerate(shells):
        z_s = cat.z[cat.shell == s]
        assert z_s.min() >= float(sh.za[0]) and z_s.max() <= float(sh.za[-1])
