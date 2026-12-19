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


@pytest.mark.parametrize("profile", ["sersic", "gaussian", "exponential", "devaucouleurs", "bdf"])
@pytest.mark.parametrize("method", ["fft", "no_pixel"])
def test_fast_jax_matches_untruncated_galsim(profile, method, psf_spec):
    """Pixels, flux and adaptive moments agree with C++ GalSim at folding_threshold=1e-4."""
    nx, ny = 48, 40  # non-square, even and even
    cols = _columns(4, seed=hash(profile) % 1000)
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
