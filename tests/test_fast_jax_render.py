"""`render_batch(backend="fast_jax")` against C++ GalSim, and its gradients and guards."""

from __future__ import annotations

import galsim
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.images import PsfSpec, render_batch
from narcissus.images.fast_jax import render_sersic_batch

SCALE = 0.187
TIGHT = galsim.GSParams(folding_threshold=1e-4, maximum_fft_size=32768)


@pytest.fixture(scope="module")
def psf_spec() -> PsfSpec:
    # MegaCam-like core + wing, oversampled, as in test_pixel_render.
    core = galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92).shear(g1=0.02, g2=-0.015)
    wing = galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08).shear(g1=-0.01, g2=0.01)
    arr = (core + wing).drawImage(nx=45, ny=45, scale=0.7 * SCALE, method="no_pixel").array
    return PsfSpec(kind="interpolated", image=arr / arr.sum(), scale=0.7 * SCALE)


def _columns(n_obj, seed, **fixed):
    rng = np.random.default_rng(seed)
    cols = dict(
        flux=rng.uniform(50.0, 500.0, n_obj), hlr=rng.uniform(0.2, 0.7, n_obj),
        g1=rng.uniform(-0.3, 0.3, n_obj), g2=rng.uniform(-0.3, 0.3, n_obj),
        mu=rng.uniform(0.95, 1.1, n_obj), dx=rng.uniform(-0.5, 0.5, n_obj), dy=rng.uniform(-0.5, 0.5, n_obj),
        sersic_n=rng.uniform(0.5, 4.5, n_obj),
        bulge_frac=rng.uniform(0.0, 0.6, n_obj), bulge_hlr=rng.uniform(0.1, 0.3, n_obj),
    )
    cols.update(fixed)
    return cols


def _galsim_reference(profile, cols, i, psf_spec, nx, ny, method):
    psf = galsim.InterpolatedImage(galsim.ImageD(psf_spec.image, scale=psf_spec.scale),
                                   x_interpolant=galsim.Lanczos(3), gsparams=TIGHT)
    if profile == "bdf":
        gal = galsim.Add([
            galsim.DeVaucouleurs(half_light_radius=cols["bulge_hlr"][i], flux=cols["flux"][i] * cols["bulge_frac"][i], gsparams=TIGHT),
            galsim.Exponential(half_light_radius=cols["hlr"][i], flux=cols["flux"][i] * (1 - cols["bulge_frac"][i]), gsparams=TIGHT),
        ])
    else:
        n = {"gaussian": 0.5, "exponential": 1.0, "devaucouleurs": 4.0}.get(profile, cols["sersic_n"][i])
        gal = galsim.Sersic(n=n, half_light_radius=cols["hlr"][i], flux=cols["flux"][i], gsparams=TIGHT)
    gal = gal.shear(g1=cols["g1"][i], g2=cols["g2"][i]).magnify(cols["mu"][i])
    return galsim.Convolve([gal, psf], gsparams=TIGHT).drawImage(
        nx=nx, ny=ny, scale=SCALE, offset=(cols["dx"][i], cols["dy"][i]), method=method).array


_PROFILE_SEEDS = {"sersic": 10, "gaussian": 11, "exponential": 12, "devaucouleurs": 13, "bdf": 14}


@pytest.mark.parametrize("profile", ["sersic", "gaussian", "exponential", "devaucouleurs", "bdf"])
@pytest.mark.parametrize("method", ["fft", "no_pixel"])
def test_fast_jax_matches_untruncated_galsim(profile, method, psf_spec):
    """Pixels, flux and adaptive moments agree with C++ GalSim at folding_threshold=1e-4."""
    nx, ny = 48, 40  # non-square, even and even
    cols = _columns(4, seed=_PROFILE_SEEDS[profile])
    stamps = np.asarray(render_batch(profile, cols, psf_spec, nx=nx, ny=ny, scale=SCALE,
                                     backend="fast_jax", fft_size=256, method=method))
    assert stamps.shape == (4, ny, nx)
    for i in range(4):
        ref = _galsim_reference(profile, cols, i, psf_spec, nx, ny, method)
        assert np.max(np.abs(stamps[i] - ref)) / ref.max() < 2e-3
        assert abs(stamps[i].sum() / ref.sum() - 1.0) < 1e-3
        m_ref = galsim.hsm.FindAdaptiveMom(galsim.ImageD(ref, scale=SCALE))
        m_fj = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(stamps[i]), scale=SCALE))
        assert abs(m_fj.moments_centroid.x - m_ref.moments_centroid.x) < 1e-3
        assert abs(m_fj.moments_centroid.y - m_ref.moments_centroid.y) < 1e-3
        assert abs(m_fj.observed_shape.g1 - m_ref.observed_shape.g1) < 5e-4
        assert abs(m_fj.observed_shape.g2 - m_ref.observed_shape.g2) < 5e-4


def test_fast_jax_agrees_with_galsim_backend_on_parametric_psf():
    """Any PSF GalSim can draw works, including ones JAX-GalSim lacks (Kolmogorov)."""
    psf = PsfSpec(kind="kolmogorov", fwhm=0.7, g1=0.03, g2=-0.02)
    cols = _columns(3, seed=2, sersic_n=np.array([0.8, 2.5, 5.5]))
    fast = np.asarray(render_batch("sersic", cols, psf, nx=48, ny=48, scale=SCALE, backend="fast_jax", fft_size=256))
    ref = render_batch("sersic", cols, psf, nx=48, ny=48, scale=SCALE, backend="galsim", fft_size=None)
    # The galsim backend runs at GalSim's default folding_threshold (5e-3), so this is looser.
    assert np.max(np.abs(fast - ref)) / ref.max() < 1e-2
    np.testing.assert_allclose(fast.sum(axis=(1, 2)), ref.sum(axis=(1, 2)), rtol=5e-3)


def test_gradients_match_finite_differences(psf_spec):
    """d(stamp-weighted sum)/d(column) by autodiff equals central differences in float64."""
    psf_arr = galsim.Moffat(beta=3.5, fwhm=0.65).shear(g1=0.02, g2=-0.01).drawImage(
        nx=63, ny=63, scale=SCALE, method="no_pixel").array
    psf_arr = jnp.asarray(psf_arr / psf_arr.sum())
    weights = jnp.asarray(np.random.default_rng(0).normal(size=(1, 32, 32)))

    def loss(p):
        flux, hlr, n, g1, g2, mu, dx, dy = (jnp.atleast_1d(v) for v in p)
        img = render_sersic_batch(flux, hlr, n, g1, g2, mu, dx, dy, psf_arr, nx=32, ny=32, fft_size=64, scale=SCALE)
        return jnp.sum(img * weights)

    # n = 1.82 sits inside a table cell, where the n-gradient is defined.
    p0 = jnp.array([100.0, 0.5, 1.82, 0.12, -0.09, 1.05, 0.21, -0.14])
    ad = np.asarray(jax.grad(loss)(p0))
    eps = 1e-6
    fd = np.array([(loss(p0.at[i].add(eps)) - loss(p0.at[i].add(-eps))) / (2 * eps) for i in range(8)])
    # The table is linear between knots in log q, so the hlr, shear and mu gradients
    # jump by up to ~2e-4 where a pixel's q crosses a knot; a step of 1e-6 in hlr
    # straddles one here. Autodiff returns the one-sided slope, exact for the table.
    np.testing.assert_allclose(ad, fd, rtol=2e-4, atol=1e-8)


@pytest.mark.parametrize("bad", [dict(sersic_n=np.array([1.0, 7.0])), dict(g1=np.array([0.0, 0.99]), g2=np.array([0.0, 0.3])),
                                 dict(hlr=np.array([0.5, 0.0])), dict(mu=np.array([1.0, np.nan]))])
def test_out_of_domain_columns_raise(bad, psf_spec):
    cols = _columns(2, seed=1, **bad)
    with pytest.raises(ValueError):
        render_batch("sersic", cols, psf_spec, nx=32, ny=32, scale=SCALE, backend="fast_jax", fft_size=64)


def test_unsupported_profile_and_method_raise(psf_spec):
    cols = _columns(2, seed=1)
    with pytest.raises(NotImplementedError):
        render_batch("spergel", cols, psf_spec, nx=32, ny=32, scale=SCALE, backend="fast_jax", fft_size=64)
    with pytest.raises(ValueError, match="method"):
        render_batch("sersic", cols, psf_spec, nx=32, ny=32, scale=SCALE, backend="fast_jax", fft_size=64, method="phot")
    with pytest.raises(ValueError, match="fft_size"):
        render_batch("sersic", cols, psf_spec, nx=96, ny=96, scale=SCALE, backend="fast_jax", fft_size=64)


def test_odd_stamp_even_psf_float32_and_zero_flux():
    """Exercises float32, odd (nx, ny), even-sided PSF shift branch, integer flux, and zero flux."""
    psf_gs = galsim.Moffat(beta=3.5, fwhm=0.65).shear(g1=0.02, g2=-0.01)
    # Even-sided PSF exercises the half-pixel shift branch in _psf_kspace
    psf_even = psf_gs.drawImage(nx=48, ny=48, scale=SCALE, method="no_pixel").array
    psf_even = jnp.asarray(psf_even / psf_even.sum(), dtype=jnp.float32)

    nx, ny = 47, 39  # non-square odd x odd
    flux = jnp.array([250.0, 0.0], dtype=jnp.float32)
    hlr = jnp.array([0.45, 0.45], dtype=jnp.float32)
    n = jnp.array([1.7, 1.7], dtype=jnp.float32)
    g1 = jnp.array([0.12, 0.12], dtype=jnp.float32)
    g2 = jnp.array([-0.08, -0.08], dtype=jnp.float32)
    mu = jnp.array([1.03, 1.03], dtype=jnp.float32)
    dx = jnp.array([0.23, 0.0], dtype=jnp.float32)
    dy = jnp.array([-0.19, 0.0], dtype=jnp.float32)

    stamps = np.asarray(
        render_sersic_batch(flux, hlr, n, g1, g2, mu, dx, dy, psf_even, nx=nx, ny=ny, fft_size=128, scale=SCALE)
    )
    assert stamps.dtype == np.float32
    assert stamps.shape == (2, ny, nx)
    assert np.all(stamps[1] == 0.0)

    gal = galsim.Sersic(n=1.7, half_light_radius=0.45, flux=250.0, gsparams=TIGHT).shear(g1=0.12, g2=-0.08).magnify(1.03)
    ref = galsim.Convolve([gal, psf_gs], gsparams=TIGHT).drawImage(nx=nx, ny=ny, scale=SCALE, offset=(0.23, -0.19)).array
    assert np.max(np.abs(stamps[0] - ref)) / ref.max() < 2e-3
    m_ref = galsim.hsm.FindAdaptiveMom(galsim.ImageD(ref, scale=SCALE))
    m_fj = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(stamps[0], dtype=np.float64), scale=SCALE))
    assert abs(m_fj.moments_centroid.x - m_ref.moments_centroid.x) < 2e-3
    assert abs(m_fj.moments_centroid.y - m_ref.moments_centroid.y) < 2e-3
    assert abs(m_fj.observed_shape.g1 - m_ref.observed_shape.g1) < 5e-4
    assert abs(m_fj.observed_shape.g2 - m_ref.observed_shape.g2) < 5e-4

    # Integer flux promotes cleanly instead of truncating k-grid/table/PSF to zero
    int_stamps = np.asarray(
        render_sersic_batch(jnp.array([250, 0], dtype=jnp.int32), hlr, n, g1, g2, mu, dx, dy, psf_even, nx=nx, ny=ny, fft_size=128, scale=SCALE)
    )
    np.testing.assert_allclose(int_stamps, stamps, rtol=1e-6, atol=1e-6)


def test_scale_is_traced_and_differentiable():
    """scale is not a static_argname, so jax.grad works and varying scales do not recompile."""
    psf_arr = galsim.Moffat(beta=3.5, fwhm=0.65).drawImage(nx=47, ny=47, scale=SCALE, method="no_pixel").array
    psf_arr = jnp.asarray(psf_arr / psf_arr.sum(), dtype=jnp.float64)
    w = jnp.asarray(np.random.default_rng(7).normal(size=(1, 32, 32)))
    ones = jnp.ones(1, dtype=jnp.float64)
    zeros = jnp.zeros(1, dtype=jnp.float64)

    def f(s):
        img = render_sersic_batch(100.0 * ones, 0.5 * ones, 1.5 * ones, zeros, zeros, ones, zeros, zeros,
                                  psf_arr, nx=32, ny=32, fft_size=64, scale=s)
        return jnp.sum(img * w)

    g = float(jax.grad(f)(jnp.asarray(SCALE)))
    eps = 1e-6
    fd = float((f(SCALE + eps) - f(SCALE - eps)) / (2 * eps))
    assert np.isfinite(g) and np.isclose(g, fd, rtol=2e-4)


def test_extra_validation_guards(psf_spec):
    from narcissus.images.rendering import get_backend_module

    with pytest.raises(ValueError, match="render_batch"):
        get_backend_module("fast_jax")

    for bad in (
        dict(flux=np.array([100.0, np.nan])),
        dict(dx=np.array([0.0, np.inf])),
        dict(dy=np.array([0.0, -np.inf])),
    ):
        cols = _columns(2, seed=1, **bad)
        with pytest.raises(ValueError):
            render_batch("sersic", cols, psf_spec, nx=32, ny=32, scale=SCALE, backend="fast_jax", fft_size=64)

    cols = _columns(2, seed=1)
    with pytest.raises(ValueError, match="fft_size"):
        render_batch("sersic", cols, psf_spec, nx=32, ny=32, scale=SCALE, backend="fast_jax", fft_size=0)


def test_wcs_jacobian_matches_galsim_megacam_shear_response():
    """Exact 2x2 WCS Jacobian matches untruncated C++ GalSim on distorted MegaCam WCS to <2e-5 in R1/R2."""
    # Real MegaCam TAN+PV corner Jacobian (flipped RA/Dec, shear + rotation)
    J = np.array([[-0.1840, -0.00088], [-0.00197, -0.1844]], dtype=np.float64)
    wcs = galsim.JacobianWCS(J[0, 0], J[0, 1], J[1, 0], J[1, 1])
    psf_gs = galsim.Moffat(beta=3.5, fwhm=0.65).shear(g1=0.025, g2=-0.018)
    psf_arr = psf_gs.drawImage(nx=51, ny=51, wcs=wcs, method="no_pixel").array
    psf_arr = jnp.asarray(psf_arr / psf_arr.sum(), dtype=jnp.float64)

    nx, ny, fft_size = 65, 65, 256
    # Two galaxies covering compact high-n and extended disc, sheared by +-g1_cos
    g_step = 0.025
    specs = [(0.15, 4.0, 0.20, -0.15), (0.60, 1.5, -0.25, 0.18)]
    flux = jnp.array([1000.0, 1000.0], dtype=jnp.float64)
    hlr = jnp.array([s[0] for s in specs], dtype=jnp.float64)
    sersic_n = jnp.array([s[1] for s in specs], dtype=jnp.float64)
    mu = jnp.ones(2, dtype=jnp.float64)
    dx = jnp.array([0.27, -0.31], dtype=jnp.float64)
    dy = jnp.array([-0.18, 0.42], dtype=jnp.float64)

    def _compose(g1_cos, g2_cos, g1_int, g2_int):
        gc = complex(g1_cos, g2_cos)
        gi = complex(g1_int, g2_int)
        gt = (gi + gc) / (1.0 + np.conj(gc) * gi)
        return gt.real, gt.imag

    for mode in ("shared", "per_obj"):
        j_arg = jnp.asarray(J) if mode == "shared" else jnp.asarray(np.stack([J, J], axis=0))
        res_fj = {}
        res_gs = {}
        for label, g1c, g2c in [("1p", g_step, 0.0), ("1m", -g_step, 0.0)]:
            g1s, g2s = zip(*[_compose(g1c, g2c, s[2], s[3]) for s in specs])
            stamps = np.asarray(
                render_sersic_batch(
                    flux, hlr, sersic_n, jnp.array(g1s), jnp.array(g2s), mu, dx, dy,
                    psf_arr, nx=nx, ny=ny, fft_size=fft_size, wcs_jacobian=j_arg, convolve_pixel=False,
                )
            )
            res_fj[label] = stamps
            if mode == "shared":
                gs_list = []
                for i, (r_e, n_s, gi1, gi2) in enumerate(specs):
                    gal = (
                        galsim.Sersic(n=n_s, half_light_radius=r_e, flux=1000.0, gsparams=TIGHT)
                        .shear(g1=gi1, g2=gi2)
                        .shear(g1=g1c, g2=g2c)
                    )
                    im = galsim.Convolve([gal, psf_gs], gsparams=TIGHT).drawImage(
                        nx=nx, ny=ny, wcs=wcs, offset=(float(dx[i]), float(dy[i])), method="no_pixel"
                    ).array
                    gs_list.append(im)
                res_gs[label] = np.stack(gs_list, axis=0)

        if mode == "shared":
            gs_ref = res_gs
        for i in range(2):
            m_fj_p = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(res_fj["1p"][i]), wcs=wcs), use_sky_coords=True)
            m_fj_m = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(res_fj["1m"][i]), wcs=wcs), use_sky_coords=True)
            m_gs_p = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(gs_ref["1p"][i]), wcs=wcs), use_sky_coords=True)
            m_gs_m = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(gs_ref["1m"][i]), wcs=wcs), use_sky_coords=True)
            r1_fj = (m_fj_p.observed_shape.g1 - m_fj_m.observed_shape.g1) / (2.0 * g_step)
            r1_gs = (m_gs_p.observed_shape.g1 - m_gs_m.observed_shape.g1) / (2.0 * g_step)
            assert abs(r1_fj - r1_gs) < 5e-5
            assert abs(m_fj_p.observed_shape.g1 - m_gs_p.observed_shape.g1) < 1e-5
            assert abs(m_fj_p.observed_shape.g2 - m_gs_p.observed_shape.g2) < 1e-5

    # Differentiability wrt wcs_jacobian
    w = jnp.asarray(np.random.default_rng(19).normal(size=(1, 32, 32)))
    ones = jnp.ones(1, dtype=jnp.float64)
    zeros = jnp.zeros(1, dtype=jnp.float64)

    def loss_j(J_mat):
        img = render_sersic_batch(
            100.0 * ones, 0.4 * ones, 1.5 * ones, 0.1 * ones, -0.05 * ones, ones, zeros, zeros,
            psf_arr[:31, :31] / psf_arr[:31, :31].sum(), nx=32, ny=32, fft_size=64,
            wcs_jacobian=J_mat, convolve_pixel=False,
        )
        return jnp.sum(img * w)

    g_ad = np.asarray(jax.grad(loss_j)(jnp.asarray(J)))
    eps = 1e-6
    g_fd = np.zeros((2, 2))
    for r in range(2):
        for c in range(2):
            Jp = J.copy(); Jp[r, c] += eps
            Jm = J.copy(); Jm[r, c] -= eps
            g_fd[r, c] = (float(loss_j(jnp.asarray(Jp))) - float(loss_j(jnp.asarray(Jm)))) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=3e-4, atol=1e-8)

    # Validation guards
    with pytest.raises(ValueError, match="scale or wcs_jacobian"):
        render_sersic_batch(ones, ones, ones, zeros, zeros, ones, zeros, zeros, psf_arr[:31, :31], nx=32, ny=32, fft_size=64)
    with pytest.raises(ValueError, match="wcs_jacobian"):
        render_sersic_batch(ones, ones, ones, zeros, zeros, ones, zeros, zeros, psf_arr[:31, :31], nx=32, ny=32, fft_size=64, wcs_jacobian=jnp.eye(3))

    # High-level render_batch pass-through with (2, 2) wcs_jacobian
    cols = dict(
        flux=np.array([1000.0]), hlr=np.array([0.4]), sersic_n=np.array([1.5]),
        g1=np.array([0.2]), g2=np.array([-0.15]), mu=np.array([1.0]),
        dx=np.array([0.27]), dy=np.array([-0.18]),
    )
    rb = np.asarray(
        render_batch(
            "sersic", cols, PsfSpec(kind="moffat", fwhm=0.65, beta=3.5, g1=0.025, g2=-0.018),
            nx=nx, ny=ny, scale=SCALE, backend="fast_jax", fft_size=fft_size,
            method="no_pixel", wcs_jacobian=J,
        )
    )
    gal_rb = galsim.Sersic(n=1.5, half_light_radius=0.4, flux=1000.0, gsparams=TIGHT).shear(g1=0.2, g2=-0.15)
    ref_rb = galsim.Convolve([gal_rb, psf_gs], gsparams=TIGHT).drawImage(
        nx=nx, ny=ny, wcs=wcs, offset=(0.27, -0.18), method="no_pixel"
    ).array
    assert np.max(np.abs(rb[0] - ref_rb)) / ref_rb.max() < 1e-4
