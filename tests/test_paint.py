"""Tests for off-grid ducc0 SHTs (`sht.synthesis_points`) and shear painting (`catalog.paint_sources`)."""

from __future__ import annotations

import ducc0
import glass
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.fields import lensing, sht
from narcissus.galaxies import catalog
from narcissus.observe import analytic, transfer

pytestmark = [pytest.mark.decision("galaxies_and_survey.shear_composition"), pytest.mark.decision("spin2_convention")]

jax.config.update("jax_enable_x64", True)


def _random_alm(rng: np.random.Generator, lmax: int, spin: int = 0) -> np.ndarray:
    size = sht.nalm(lmax)
    ncomp = 1 if spin == 0 else 2
    re = rng.standard_normal((ncomp, size))
    im = rng.standard_normal((ncomp, size))
    im[:, : lmax + 1] = 0.0
    ell, _ = sht.alm_ell_m(lmax)
    alm = (re + 1j * im) / (ell[None, :] + 4.0) ** 1.5
    if spin == 2:
        alm[:, ell < 2] = 0.0
    else:
        alm[:, 0] = 0.0
    return alm[0] if spin == 0 else alm


def _random_sky_positions(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    ra = rng.uniform(0.0, 360.0, size=n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n)))
    return ra, dec


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("epsilon,tol", [(1e-10, 1e-9), (1e-12, 1e-11)])
def test_synthesis_points_matches_healpy_at_pixel_centers(spin: int, epsilon: float, tol: float):
    """Validation (1): off-grid synthesis at HEALPix pixel centres matches healpy/sht.alm2map."""
    nside, lmax = 32, 64
    npix = sht.nside2npix(nside)
    rng = np.random.default_rng(1000 + spin * 10 + (1 if epsilon < 1e-11 else 0))
    alm = _random_alm(rng, lmax, spin=spin)
    ra, dec = hp.pix2ang(nside, np.arange(npix), lonlat=True)

    vals = np.asarray(
        jax.jit(lambda a, r, d: sht.synthesis_points(a, r, d, lmax=lmax, spin=spin, epsilon=epsilon))(
            jnp.asarray(alm), jnp.asarray(ra), jnp.asarray(dec)
        )
    )
    if spin == 0:
        ref_hp = hp.alm2map(alm, nside, lmax=lmax, pol=False)
    else:
        ref_hp = np.stack(hp.alm2map_spin([alm[0], alm[1]], nside, 2, lmax))
    ref_sht = np.asarray(sht.alm2map(jnp.asarray(alm), nside, lmax=lmax, spin=spin))

    scale = float(np.max(np.abs(ref_hp)))
    np.testing.assert_allclose(vals, ref_hp, rtol=tol, atol=tol * scale)
    np.testing.assert_allclose(vals, ref_sht, rtol=tol, atol=tol * scale)


@pytest.mark.parametrize("reduced_shear,composition", [(True, "seitz_schneider"), (False, "linear")])
def test_paint_sources_matches_glass_galaxy_shear_at_pixel_centers(
    reduced_shear: bool, composition: str
):
    """Validation (1): paint_sources at HEALPix pixel centres matches glass.galaxy_shear."""
    nside, lmax = 16, 32
    npix = sht.nside2npix(nside)
    rng = np.random.default_rng(1100 + int(reduced_shear))
    kappa_alm = _random_alm(rng, lmax, spin=0) * 0.05
    shear_alm = np.asarray(lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_alm), lmax=lmax))

    kappa_map = hp.alm2map(kappa_alm, nside, lmax=lmax, pol=False)
    g1_map, g2_map = hp.alm2map_spin([shear_alm[0], shear_alm[1]], nside, 2, lmax)
    ra, dec = hp.pix2ang(nside, np.arange(npix), lonlat=True)

    e_mod = rng.uniform(0.0, 0.5, size=npix)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=npix)
    eps_int = e_mod * np.exp(1j * angles)

    obs_glass = glass.galaxy_shear(
        ra, dec, eps_int, kappa_map, g1_map, g2_map, reduced_shear=reduced_shear
    )
    painted = catalog.paint_sources(
        jnp.asarray(ra),
        jnp.asarray(dec),
        jnp.asarray(e_mod),
        kappa_alm=jnp.asarray(kappa_alm),
        rotation_angle=jnp.asarray(angles),
        reduced_shear=reduced_shear,
        composition=composition,
        spin2="HEALPix",
        epsilon=1e-12,
    )
    np.testing.assert_allclose(np.asarray(painted.e1), obs_glass.real, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(painted.e2), obs_glass.imag, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("spin2,pol_factor", [("IAU", -1), ("HEALPix", 1)])
@pytest.mark.parametrize("reduced_shear,shear_mode", [(False, "gamma"), (True, "reduced")])
def test_paint_sources_matches_sp_validation_value_for_value(
    spin2: str, pol_factor: int, reduced_shear: bool, shear_mode: str
):
    """Validation (2): exact value-for-value match against sp_validation/mocks/painted.py (PR #543)."""
    lmax = 64
    n_pts = 500
    rng = np.random.default_rng(2000 + (0 if pol_factor == -1 else 10) + int(reduced_shear))
    kappa_alm = _random_alm(rng, lmax, spin=0) * 0.05
    ra, dec = _random_sky_positions(rng, n_pts)
    e1_in = rng.normal(0.0, 0.25, size=n_pts)
    e2_in = rng.normal(0.0, 0.25, size=n_pts)
    weight = rng.uniform(0.5, 2.0, size=n_pts)

    # Exact sp_validation/mocks/painted.py (PR #543) reference equations:
    # shear_alm + evaluate_alm + paint_shear
    ell = np.arange(lmax + 1, dtype=float)
    factor = np.zeros_like(ell)
    factor[2:] = -np.sqrt((ell[2:] + 2) * (ell[2:] - 1) / (ell[2:] * (ell[2:] + 1)))
    e_alm_ref = hp.almxfl(kappa_alm, factor)
    loc = np.column_stack([np.radians(90.0 - dec), np.radians(np.mod(ra, 360.0))])
    kap_ref = ducc0.sht.experimental.synthesis_general(
        alm=np.ascontiguousarray(kappa_alm[None, :], dtype=complex),
        spin=0,
        lmax=lmax,
        loc=loc,
        epsilon=1e-10,
        nthreads=1,
    )[0]
    gam_ref = ducc0.sht.experimental.synthesis_general(
        alm=np.ascontiguousarray(np.stack([e_alm_ref, np.zeros_like(e_alm_ref)]), dtype=complex),
        spin=2,
        lmax=lmax,
        loc=loc,
        epsilon=1e-10,
        nthreads=1,
    )
    g_ref = gam_ref[0] + 1j * pol_factor * gam_ref[1]
    if shear_mode == "reduced":
        g_ref = g_ref / (1.0 - kap_ref)
    theta_rot = rng.uniform(0.0, np.pi, size=n_pts)
    noise_ref = np.hypot(e1_in, e2_in) * np.exp(2j * theta_rot)
    mock_ref = (g_ref + noise_ref) / (1.0 + np.conj(g_ref) * noise_ref)

    painted = catalog.paint_sources(
        jnp.asarray(ra),
        jnp.asarray(dec),
        jnp.asarray(np.hypot(e1_in, e2_in)),
        jnp.asarray(weight),
        kappa_alm=jnp.asarray(kappa_alm),
        rotation_angle=jnp.asarray(2.0 * theta_rot),
        reduced_shear=reduced_shear,
        composition="seitz_schneider",
        spin2=spin2,
        epsilon=1e-10,
    )

    np.testing.assert_allclose(np.asarray(painted.kappa_true), kap_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(painted.g1_true), g_ref.real, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(painted.g2_true), g_ref.imag, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(painted.e1_noise), noise_ref.real, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(painted.e2_noise), noise_ref.imag, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(painted.e1), mock_ref.real, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(painted.e2), mock_ref.imag, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(painted.weight), weight)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("epsilon", [1e-10, 1e-5])
def test_synthesis_points_adjoint_dot_product(spin: int, epsilon: float):
    """Validation (3): exact discrete adjoint identity <S a, v>_pts == <a, S^T v>_alm."""
    lmax = 48
    n_pts = 300
    rng = np.random.default_rng(3000 + spin * 10 + (0 if epsilon < 1e-7 else 1))
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    ra, dec = _random_sky_positions(rng, n_pts)
    ra_j, dec_j = jnp.asarray(ra), jnp.asarray(dec)
    v_shape = (n_pts,) if spin == 0 else (2, n_pts)
    v = jnp.asarray(rng.standard_normal(v_shape))

    fwd = sht.synthesis_points(alm, ra_j, dec_j, lmax=lmax, spin=spin, epsilon=epsilon)
    adj = sht.adjoint_synthesis_points(v, ra_j, dec_j, lmax=lmax, spin=spin, epsilon=epsilon)
    lhs = float(jnp.sum(fwd * v))
    rhs = float(sht.alm_inner_product(alm, adj, lmax=lmax))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("composition", ["seitz_schneider", "linear"])
@pytest.mark.parametrize("reduced_shear", [True, False])
@pytest.mark.parametrize("spin2", ["IAU", "HEALPix"])
def test_paint_sources_grad_and_jvp_vs_finite_differences(
    composition: str, reduced_shear: bool, spin2: str
):
    """Validation (3): JVP, VJP/grad, and central finite differences of loss on painted ellipticities."""
    lmax = 16
    nbins = 2
    n_pts = 120
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(
        4000 + (0 if composition == "seitz_schneider" else 10) + int(reduced_shear) * 2 + (0 if spin2 == "IAU" else 1)
    )
    x0 = jnp.asarray(0.02 * rng.standard_normal((nbins, n_real)))
    ra, dec = _random_sky_positions(rng, n_pts)
    ra_j, dec_j = jnp.asarray(ra), jnp.asarray(dec)
    e_mod = jnp.asarray(rng.uniform(0.05, 0.45, size=n_pts))
    weight = jnp.asarray(rng.uniform(0.5, 2.0, size=n_pts))
    tomo_bin = rng.integers(0, nbins, size=n_pts)
    key = jax.random.PRNGKey(123)
    target_e1 = jnp.asarray(rng.normal(0.0, 0.2, size=n_pts))
    target_e2 = jnp.asarray(rng.normal(0.0, 0.2, size=n_pts))

    def loss(real_kappa_alms):
        kappa_alm = sht.real_to_complex_alm(real_kappa_alms, lmax)
        cat = catalog.paint_sources(
            ra_j,
            dec_j,
            e_mod,
            weight,
            kappa_alm=kappa_alm,
            tomo_bin=tomo_bin,
            key=key,
            reduced_shear=reduced_shear,
            composition=composition,
            spin2=spin2,
            lmax=lmax,
            epsilon=1e-12,
        )
        return 0.5 * jnp.sum(cat.weight * ((cat.e1 - target_e1) ** 2 + (cat.e2 - target_e2) ** 2))

    loss_jit = jax.jit(loss)
    grad_jit = jax.jit(jax.grad(loss))
    g = grad_jit(x0)

    eps = 1e-6
    for _ in range(4):
        v = jnp.asarray(rng.standard_normal(x0.shape))
        v = v / jnp.linalg.norm(v)
        _, jvp_val = jax.jvp(loss_jit, (x0,), (v,))
        grad_dir = jnp.sum(g * v)
        fd_val = (loss_jit(x0 + eps * v) - loss_jit(x0 - eps * v)) / (2.0 * eps)
        np.testing.assert_allclose(float(jvp_val), float(grad_dir), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(float(grad_dir), float(fd_val), rtol=1e-7, atol=1e-10)


def test_synthesis_points_vmap_float32_and_edge_cases():
    """Verify vmap, float32 precision, exact poles, wrapping RA, and empty inputs."""
    lmax = 16
    rng = np.random.default_rng(5000)

    # vmap over batch of 3 spin-0 alms
    batch_alm = jnp.stack([jnp.asarray(_random_alm(rng, lmax, spin=0)) for _ in range(3)], axis=0)
    ra = jnp.asarray([0.0, 360.0, -30.0, 123.45, 210.0])
    dec = jnp.asarray([90.0, -90.0, 0.0, 45.0, -45.0])
    batched = jax.vmap(lambda a: sht.synthesis_points(a, ra, dec, lmax=lmax, spin=0))(batch_alm)
    assert batched.shape == (3, 5)
    for b in range(3):
        single = sht.synthesis_points(batch_alm[b], ra, dec, lmax=lmax, spin=0)
        np.testing.assert_allclose(np.asarray(batched[b]), np.asarray(single), rtol=1e-14, atol=1e-14)

    # float32 / complex64 path
    alm32 = jnp.asarray(_random_alm(rng, lmax, spin=2), dtype=jnp.complex64)
    vals32 = sht.synthesis_points(alm32, ra, dec, lmax=lmax, spin=2)
    vals64 = sht.synthesis_points(alm32.astype(jnp.complex128), ra, dec, lmax=lmax, spin=2)
    assert vals32.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(vals32), np.asarray(vals64), rtol=1e-4, atol=1e-5)

    # Empty catalogue
    empty = jnp.zeros((0,), dtype=jnp.float64)
    out0 = sht.synthesis_points(batch_alm[0], empty, empty, lmax=lmax, spin=0)
    out2 = sht.synthesis_points(alm32, empty, empty, lmax=lmax, spin=2)
    adj2 = sht.adjoint_synthesis_points(out2, empty, empty, lmax=lmax, spin=2)
    assert out0.shape == (0,)
    assert out2.shape == (2, 0)
    assert adj2.shape == (2, sht.nalm(lmax))
    assert float(jnp.max(jnp.abs(adj2))) == 0.0


def test_paint_sources_chunking_and_validation_errors():
    """Verify chunked streaming matches single-shot painting and invalid arguments raise clearly."""
    lmax = 24
    n_pts = 250
    rng = np.random.default_rng(6000)
    kappa_alm = jnp.asarray(np.stack([_random_alm(rng, lmax, spin=0) * 0.05 for _ in range(3)]))
    ra, dec = _random_sky_positions(rng, n_pts)
    e_mod = rng.uniform(0.0, 0.5, size=n_pts)
    weight = rng.uniform(0.5, 2.0, size=n_pts)
    tomo_bin = rng.integers(0, 3, size=n_pts)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)

    full = catalog.paint_sources(
        jnp.asarray(ra),
        jnp.asarray(dec),
        jnp.asarray(e_mod),
        jnp.asarray(weight),
        kappa_alm=kappa_alm,
        tomo_bin=tomo_bin,
        rotation_angle=jnp.asarray(angles),
        spin2="IAU",
    )
    chunked = catalog.paint_sources(
        ra,
        dec,
        e_mod,
        weight,
        kappa_alm=kappa_alm,
        tomo_bin=tomo_bin,
        rotation_angle=angles,
        spin2="IAU",
        block_size=73,
    )
    np.testing.assert_allclose(np.asarray(chunked.e1), np.asarray(full.e1), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(chunked.e2), np.asarray(full.e2), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(chunked.kappa_true), np.asarray(full.kappa_true), rtol=1e-9, atol=1e-9
    )

    # Chunking with explicit key preserves |e_noise| == e_mod and is deterministic
    key = jax.random.PRNGKey(99)
    c1 = catalog.paint_sources(
        ra, dec, e_mod, weight, kappa_alm=kappa_alm, tomo_bin=tomo_bin, key=key, block_size=73
    )
    c2 = catalog.paint_sources(
        ra, dec, e_mod, weight, kappa_alm=kappa_alm, tomo_bin=tomo_bin, key=key, block_size=73
    )
    np.testing.assert_array_equal(np.asarray(c1.e1), np.asarray(c2.e1))
    np.testing.assert_allclose(
        np.hypot(np.asarray(c1.e1_noise), np.asarray(c1.e2_noise)), e_mod, rtol=1e-14, atol=1e-14
    )

    # Typed spin2 must reject ints and booleans
    for bad_spin2 in (-1, 1, True, False, "iau", "COSMO"):
        with pytest.raises((ValueError, TypeError), match="spin2"):
            catalog.paint_sources(
                ra, dec, e_mod, kappa_alm=kappa_alm[0], key=key, spin2=bad_spin2  # type: ignore[arg-type]
            )

    # Missing kappa_alm with reduced_shear=True
    shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm[0], lmax=lmax)
    with pytest.raises(ValueError, match="kappa_alm"):
        catalog.paint_sources(ra, dec, e_mod, shear_alm=shear_alm, key=key, reduced_shear=True)

    # shear_alm-only with reduced_shear=False works and leaves kappa_true=None
    only_shear = catalog.paint_sources(
        jnp.asarray(ra),
        jnp.asarray(dec),
        jnp.asarray(e_mod),
        shear_alm=shear_alm,
        key=key,
        reduced_shear=False,
    )
    assert only_shear.kappa_true is None
    assert only_shear.e1.shape == (n_pts,)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("dtype,eps,tol", [(np.complex128, 1e-12, 1e-12), (np.complex64, 1e-5, 1e-5)])
def test_prepared_points_matches_synthesis_points(spin: int, dtype, eps: float, tol: float):
    """Decoupled prepare_synthesis_points + eval_prepared_points matches synthesis_points across sky and poles."""
    lmax = 48
    rng = np.random.default_rng(6100 + spin * 10 + (0 if dtype == np.complex128 else 1))
    alm64 = _random_alm(rng, lmax, spin=spin) * 0.05
    alm = alm64.astype(dtype)
    ra_r, dec_r = _random_sky_positions(rng, 400)
    ra = np.concatenate([[0.0, 360.0, -45.0, 180.0], ra_r])
    dec = np.concatenate([[90.0, -90.0, 0.0, 89.999999], dec_r])

    ref = np.asarray(
        sht.synthesis_points(
            jnp.asarray(alm), jnp.asarray(ra), jnp.asarray(dec), lmax=lmax, spin=spin, epsilon=eps, device="cpu"
        )
    )
    prep = sht.prepare_synthesis_points(alm, lmax=lmax, spin=spin, epsilon=eps, npoints_estimate=len(ra))
    got = sht.eval_prepared_points(prep, ra, dec)
    assert got.dtype == (np.float64 if dtype == np.complex128 else np.float32)
    scale = float(np.max(np.abs(ref)))
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol * scale)

    # Also check pure-E and pure-B spin-2 fields
    if spin == 2:
        for comp in (0, 1):
            alm_sub = np.zeros_like(alm)
            alm_sub[comp] = alm[comp]
            ref_sub = np.asarray(
                sht.synthesis_points(
                    jnp.asarray(alm_sub), jnp.asarray(ra), jnp.asarray(dec), lmax=lmax, spin=2, epsilon=eps,
                    device="cpu",
                )
            )
            prep_sub = sht.prepare_synthesis_points(
                alm_sub, lmax=lmax, spin=2, epsilon=eps, npoints_estimate=len(ra)
            )
            got_sub = sht.eval_prepared_points(prep_sub, ra, dec)
            s_sub = float(np.max(np.abs(ref_sub)))
            np.testing.assert_allclose(got_sub, ref_sub, rtol=tol, atol=tol * s_sub)

    empty = np.zeros((0,), dtype=np.float64)
    got_empty = sht.eval_prepared_points(prep, empty, empty)
    assert got_empty.shape == ((0,) if spin == 0 else (2, 0))


@pytest.mark.parametrize("dtype,eps,tol", [(np.complex128, 1e-12, 1e-12), (np.complex64, 1e-5, 1e-5)])
@pytest.mark.parametrize("reduced_shear,composition,spin2", [
    (True, "seitz_schneider", "IAU"),
    (False, "linear", "HEALPix"),
])
def test_paint_sources_chunked_parity_and_single_legendre_per_bin(
    monkeypatch,
    dtype,
    eps: float,
    tol: float,
    reduced_shear: bool,
    composition: str,
    spin2: str,
):
    """Chunked painting matches unchunked to 1e-12 (f64) / 1e-5 (f32) and runs getPlane once per bin."""
    lmax = 32
    nbins = 3
    n_pts = 500
    rdtype = np.float64 if dtype == np.complex128 else np.float32
    rng = np.random.default_rng(6200 + (0 if dtype == np.complex128 else 10) + int(reduced_shear))

    kappa_alm = jnp.asarray(
        np.stack([_random_alm(rng, lmax, spin=0) * 0.05 for _ in range(nbins)]).astype(dtype)
    )
    shear_alm = jnp.stack(
        [lensing.kappa_alm_to_shear_alm(kappa_alm[b], lmax=lmax) for b in range(nbins)], axis=0
    )
    ra, dec = _random_sky_positions(rng, n_pts)
    e_mod = rng.uniform(0.05, 0.45, size=n_pts).astype(rdtype)
    weight = rng.uniform(0.5, 2.0, size=n_pts).astype(rdtype)
    # Leave bin 1 empty to verify empty bins skip Legendre work cleanly
    tomo_bin = rng.choice([0, 2], size=n_pts)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_pts).astype(rdtype)

    kw = dict(
        kappa_alm=kappa_alm if reduced_shear else None,
        shear_alm=shear_alm,
        tomo_bin=tomo_bin,
        rotation_angle=angles,
        reduced_shear=reduced_shear,
        composition=composition,
        spin2=spin2,
        lmax=lmax,
        epsilon=eps,
        device="cpu",
    )
    full = catalog.paint_sources(
        jnp.asarray(ra), jnp.asarray(dec), jnp.asarray(e_mod), jnp.asarray(weight), **kw
    )

    getplane_calls = []
    orig_plan_cls = ducc0.totalconvolve.ConvolverPlan

    class CountingConvolverPlan:
        def __init__(self, *args, **kwargs):
            self._inner = orig_plan_cls(*args, **kwargs)

        def getPlane(self, *args, **kwargs):
            getplane_calls.append(args[2] if len(args) > 2 else kwargs.get("mbeam"))
            return self._inner.getPlane(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(ducc0.totalconvolve, "ConvolverPlan", CountingConvolverPlan)

    chunked = catalog.paint_sources(ra, dec, e_mod, weight, block_size=37, **kw)

    # 2 populated bins (bin 0 and bin 2), ~7 row blocks per bin -> getPlane runs ONCE per field per bin
    expected_calls = 4 if reduced_shear else 2
    assert len(getplane_calls) == expected_calls

    assert np.asarray(chunked.e1).dtype == rdtype
    np.testing.assert_allclose(np.asarray(chunked.e1), np.asarray(full.e1), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(chunked.e2), np.asarray(full.e2), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(chunked.g1_true), np.asarray(full.g1_true), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(chunked.g2_true), np.asarray(full.g2_true), rtol=tol, atol=tol)
    if reduced_shear:
        np.testing.assert_allclose(
            np.asarray(chunked.kappa_true), np.asarray(full.kappa_true), rtol=tol, atol=tol
        )
    else:
        assert chunked.kappa_true is None

    # Also verify single-bin (tomo_bin=None) chunking parity with default epsilon in float64
    if dtype == np.complex128 and reduced_shear:
        full_1 = catalog.paint_sources(
            jnp.asarray(ra),
            jnp.asarray(dec),
            jnp.asarray(e_mod),
            kappa_alm=kappa_alm[0],
            rotation_angle=jnp.asarray(angles),
            lmax=lmax,
        )
        getplane_calls.clear()
        chunk_1 = catalog.paint_sources(
            ra,
            dec,
            e_mod,
            kappa_alm=kappa_alm[0],
            rotation_angle=angles,
            lmax=lmax,
            block_size=37,
        )
        assert len(getplane_calls) == 2
        # Default float64 epsilon is 1e-10; chunked and unchunked agree within O(epsilon)
        np.testing.assert_allclose(np.asarray(chunk_1.e1), np.asarray(full_1.e1), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(chunk_1.e2), np.asarray(full_1.e2), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            np.asarray(chunk_1.kappa_true), np.asarray(full_1.kappa_true), rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize("seed", [7, 42])
def test_inject_systematics_per_bin_invariants_and_autodiff(seed: int):
    """Verify exact zero, per-bin (alpha, beta, eta, c) linearity, and float64 JVP/VJP/FD."""
    rng = np.random.default_rng(seed)
    n_pts, nbins = 600, 4
    e1 = jnp.asarray(rng.normal(0.0, 0.25, n_pts))
    e2 = jnp.asarray(rng.normal(0.0, 0.25, n_pts))
    p1 = jnp.asarray(rng.normal(0.0, 0.04, n_pts))
    p2 = jnp.asarray(rng.normal(0.0, 0.04, n_pts))
    de1 = jnp.asarray(rng.normal(0.0, 0.008, n_pts))
    de2 = jnp.asarray(rng.normal(0.0, 0.008, n_pts))
    q1 = jnp.asarray(rng.normal(0.0, 0.003, n_pts))
    q2 = jnp.asarray(rng.normal(0.0, 0.003, n_pts))
    tomo_bin = jnp.asarray(rng.integers(0, nbins, size=n_pts, dtype=np.int32))

    # 1. Exact zero invariant without supplying PSF arrays
    o1, o2, i1, i2 = catalog.inject_systematics(e1, e2, tomo_bin=tomo_bin)
    np.testing.assert_array_equal(np.asarray(i1), 0.0)
    np.testing.assert_array_equal(np.asarray(i2), 0.0)
    np.testing.assert_array_equal(np.asarray(o1), np.asarray(e1))
    np.testing.assert_array_equal(np.asarray(o2), np.asarray(e2))

    # 2. Guard: non-zero coeff without template raises ValueError
    with pytest.raises(ValueError, match="psf_residual"):
        catalog.inject_systematics(e1, e2, beta=jnp.ones(nbins), tomo_bin=tomo_bin)

    # 3. Exact per-bin linearity + JVP/VJP/FD gate (< 1e-10)
    alpha = jnp.asarray(rng.uniform(-0.06, 0.06, nbins))
    beta = jnp.asarray(rng.uniform(-1.5, 1.5, nbins))
    eta = jnp.asarray(rng.uniform(-2.0, 2.0, nbins))
    c1 = jnp.asarray(rng.uniform(-1e-3, 1e-3, nbins))
    c2 = jnp.asarray(rng.uniform(-1e-3, 1e-3, nbins))

    e1_obs, e2_obs, inj1, inj2 = jax.jit(
        lambda a, b, et, add1, add2: catalog.inject_systematics(
            e1,
            e2,
            psf=(p1, p2),
            alpha=a,
            psf_residual=(de1, de2),
            beta=b,
            psf_size_residual=(q1, q2),
            eta=et,
            additive=(add1, add2),
            tomo_bin=tomo_bin,
        )
    )(alpha, beta, eta, c1, c2)

    tb_np = np.asarray(tomo_bin)
    exp1 = np.asarray(c1)[tb_np] + np.asarray(alpha)[tb_np] * np.asarray(p1) + np.asarray(beta)[tb_np] * np.asarray(de1) + np.asarray(eta)[tb_np] * np.asarray(q1)
    exp2 = np.asarray(c2)[tb_np] + np.asarray(alpha)[tb_np] * np.asarray(p2) + np.asarray(beta)[tb_np] * np.asarray(de2) + np.asarray(eta)[tb_np] * np.asarray(q2)
    np.testing.assert_allclose(np.asarray(inj1), exp1, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(inj2), exp2, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(e1_obs) - np.asarray(e1), exp1, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(e2_obs) - np.asarray(e2), exp2, rtol=1e-14, atol=1e-15)

    w1 = jnp.asarray(rng.standard_normal(n_pts))
    w2 = jnp.asarray(rng.standard_normal(n_pts))

    def loss(params):
        a, b, et, add1, add2 = params
        o1_, o2_, _, _ = catalog.inject_systematics(
            e1,
            e2,
            psf=(p1, p2),
            alpha=a,
            psf_residual=(de1, de2),
            beta=b,
            psf_size_residual=(q1, q2),
            eta=et,
            additive=(add1, add2),
            tomo_bin=tomo_bin,
        )
        return jnp.sum(w1 * o1_**2 + w2 * o2_**2)

    p0 = (alpha, beta, eta, c1, c2)
    loss_jit = jax.jit(loss)
    grads = jax.jit(jax.grad(loss))(p0)
    tangents = tuple(jnp.asarray(rng.standard_normal(nbins)) for _ in p0)
    _, jvp_val = jax.jvp(loss_jit, (p0,), (tangents,))
    vjp_val = sum(jnp.sum(g * t) for g, t in zip(grads, tangents, strict=True))
    eps = 1e-6
    p_plus = tuple(x + eps * t for x, t in zip(p0, tangents, strict=True))
    p_minus = tuple(x - eps * t for x, t in zip(p0, tangents, strict=True))
    fd_val = (loss_jit(p_plus) - loss_jit(p_minus)) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_val), float(vjp_val), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(float(vjp_val), float(fd_val), rtol=1e-9, atol=1e-11)


def test_inject_systematics_per_galaxy_values_ignore_the_bins():
    """A coefficient per galaxy acts galaxy by galaxy, with or without `tomo_bin`; one per bin equals its expansion."""
    rng = np.random.default_rng(3)
    n, nbins = 100, 4
    e1, e2, p1, p2, c, alpha = jnp.asarray(rng.normal(size=(6, n)))
    bins = rng.integers(0, nbins, n)
    psf = (p1, p2)
    _, _, i1, i2 = catalog.inject_systematics(e1, e2, psf=psf, alpha=alpha, additive=(c, 0.0), tomo_bin=bins)
    np.testing.assert_allclose(i1, c + alpha * p1, rtol=1e-14)
    np.testing.assert_allclose(i2, alpha * p2, rtol=1e-14)
    per_bin = jnp.asarray(rng.normal(size=nbins))
    a = catalog.inject_systematics(e1, e2, psf=psf, alpha=per_bin, tomo_bin=bins)
    b = catalog.inject_systematics(e1, e2, psf=psf, alpha=per_bin[bins], tomo_bin=bins)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="tomo_bin"):
        catalog.inject_systematics(e1, e2, psf=psf, alpha=per_bin)


@pytest.mark.parametrize("reduced_shear", [True, False])
@pytest.mark.parametrize("spin2", ["IAU", "HEALPix"])
def test_painted_dict_holds_the_shear_that_observers_expect(reduced_shear: bool, spin2: str):
    """`gamma` of the catalogue dict is the shear: observers divide it by `1 - kappa`, once."""
    rng = np.random.default_rng(6400)
    lmax, n = 24, 300
    kappa_alm = _random_alm(rng, lmax, spin=0) * 0.05
    ra, dec = _random_sky_positions(rng, n)
    painted = catalog.paint_sources(
        ra, dec, rng.uniform(0.0, 0.5, n), kappa_alm=jnp.asarray(kappa_alm), key=jax.random.key(1),
        reduced_shear=reduced_shear, spin2=spin2,
    )
    c = painted.as_dict()
    gamma = np.array(sht.synthesis_points(lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_alm), lmax=lmax), ra, dec, spin=2))
    gamma[1] *= -1.0 if spin2 == "IAU" else 1.0
    np.testing.assert_allclose(np.asarray(c["gamma"]), gamma.T, atol=1e-9)
    if reduced_shear:
        assert float(jnp.max(jnp.abs(c["kappa"]))) > 0.01
        np.testing.assert_allclose(transfer.lensed_ellipticity(c["e_int"], c["gamma"], c["kappa"]), c["e"], atol=1e-12)
        cond = {"response": 0.8, "m": 0.01, "sigma_meas": 0.1}
        latents = analytic.draw_latents(jax.random.key(2), cond, n)
        c = {**c, "weight": jnp.ones(n), "tomo_bin": jnp.zeros(n, dtype=jnp.int32)}
        without_e = {k: v for k, v in c.items() if k != "e"}
        np.testing.assert_allclose(
            analytic.observe(without_e, cond, latents)["e"], analytic.observe(c, cond, latents)["e"], atol=1e-12
        )


def test_orientations_do_not_depend_on_block_size():
    rng = np.random.default_rng(6500)
    lmax, n = 24, 400
    kappa_alm = jnp.asarray(np.stack([_random_alm(rng, lmax, spin=0) * 0.05 for _ in range(2)]))
    ra, dec = _random_sky_positions(rng, n)
    kw = dict(kappa_alm=kappa_alm, tomo_bin=rng.integers(0, 2, n), key=jax.random.key(3))
    e_mod = rng.uniform(0.0, 0.5, n)
    whole = catalog.paint_sources(ra, dec, e_mod, **kw)
    for block_size in (31, 170, 1000):
        blocks = catalog.paint_sources(ra, dec, e_mod, block_size=block_size, **kw)
        np.testing.assert_array_equal(blocks.e1_noise, whole.e1_noise)
        np.testing.assert_allclose(blocks.e2, whole.e2, atol=1e-8)


def test_paint_sources_traces_the_key_and_the_intrinsic_shear():
    """A transformation over the key or the intrinsic shear alone gives the eager result."""
    rng = np.random.default_rng(6600)
    lmax, n = 16, 50
    kappa_alm = jnp.asarray(_random_alm(rng, lmax, spin=0) * 0.05)
    ra, dec = _random_sky_positions(rng, n)
    e_mod, ia = rng.uniform(0.0, 0.5, n), jnp.asarray(rng.normal(0.0, 0.02, (2, n)))

    def e1(key, ia):
        return catalog.paint_sources(ra, dec, e_mod, kappa_alm=kappa_alm, key=key, intrinsic_shear=(ia[0], ia[1])).e1

    key = jax.random.key(4)
    np.testing.assert_allclose(jax.jit(lambda k: e1(k, ia))(key), e1(key, ia), atol=1e-12)
    np.testing.assert_allclose(jax.jit(lambda g: e1(key, g))(ia), e1(key, ia), atol=1e-12)
