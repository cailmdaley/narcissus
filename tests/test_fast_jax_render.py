"""Sersic galaxies of `images.fast_jax.render_batch_psf_basis` against C++ GalSim, and its gradients."""

from __future__ import annotations

import galsim
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.images.fast_jax import (
    _psf_kspace_numpy,
    psf_basis_coefficients,
    psf_basis_kspace,
    render_batch,
    render_batch_psf_basis,
    render_batch_psf_k,
)

TIGHT = galsim.GSParams(folding_threshold=1e-4, maximum_fft_size=32768)
# A chip in the corner of MegaCam: RA and Dec flipped, with the distortion's shear and rotation.
J = np.array([[-0.1840, -0.00088], [-0.00197, -0.1844]])


def _wcs(jacobian):
    return galsim.JacobianWCS(*np.ravel(jacobian))


def _interpolated(image, **kwargs):
    """The PSF that samples define between pixels, for GalSim."""
    return galsim.InterpolatedImage(galsim.Image(image, **kwargs), x_interpolant=galsim.Lanczos(3), flux=1.0, gsparams=TIGHT)


def _one_psf(image, n_obj, fft_size, dtype=np.float64):
    """The coefficients and basis transforms that give ``n_obj`` objects the PSF ``image``."""
    image = np.asarray(image, dtype)
    coefficients = psf_basis_coefficients([image.sum()], np.ones((n_obj, 1)), np.zeros((n_obj, 3)))
    return jnp.asarray(coefficients, dtype), psf_basis_kspace(image[None], J, fft_size)


@pytest.mark.parametrize("dtype, psf_side", [(np.float64, 255), (np.float32, 253)])
def test_sersic_galaxies_match_untruncated_galsim(dtype, psf_side):
    """Pixels, flux and adaptive moments, each galaxy with its own shape, center and Jacobian."""
    nx, ny, fft_size = 48, 40, 256
    rng = np.random.default_rng(10)
    n = np.array([0.4, 0.5, 1.0, 1.5, 2.5, 4.0, 5.0, 6.0])
    n_obj = len(n)
    flux, hlr = rng.uniform(50.0, 500.0, n_obj), rng.uniform(0.2, 0.7, n_obj)
    g1, g2 = rng.uniform(-0.3, 0.3, (2, n_obj))
    dx, dy = rng.uniform(-0.5, 0.5, (2, n_obj))
    jacobians = J + rng.uniform(-3e-3, 3e-3, (n_obj, 2, 2))

    # A MegaCam-like core and wing in pixels, drawn with the pixel response, as PSFEx measures it.
    psf = galsim.Moffat(beta=3.5, fwhm=3.5, flux=0.92).shear(g1=0.02, g2=-0.015) + galsim.Moffat(
        beta=2.2, fwhm=6.1, flux=0.08).shear(g1=-0.01, g2=0.01)
    psf = psf.withGSParams(TIGHT)
    image = psf.drawImage(nx=psf_side, ny=psf_side, scale=1.0, dtype=float).array
    coefficients, basis_k = _one_psf(image, n_obj, fft_size, dtype)
    psf = _interpolated(image, scale=1.0)
    f = lambda v: jnp.asarray(v, dtype)
    stamps = np.asarray(render_batch_psf_basis(f(flux), f(dx), f(dy), coefficients, basis_k, (f(hlr), f(n), f(g1), f(g2)),
                                               f(jacobians), nx=nx, ny=ny, fft_size=fft_size))
    assert stamps.dtype == dtype and stamps.shape == (n_obj, ny, nx)
    for i in range(n_obj):
        wcs = _wcs(jacobians[i])
        gal = galsim.Sersic(n=n[i], half_light_radius=hlr[i], flux=flux[i], gsparams=TIGHT).shear(g1=g1[i], g2=g2[i])
        ref = galsim.Convolve([gal, wcs.profileToWorld(psf)], gsparams=TIGHT).drawImage(
            nx=nx, ny=ny, wcs=wcs, offset=(dx[i], dy[i]), method="no_pixel", dtype=float).array
        m, r = (galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.array(a, float), scale=1.0)) for a in (stamps[i], ref))
        errors = dict(pixel=np.abs(stamps[i] - ref).max() / ref.max(), flux=stamps[i].sum() / ref.sum() - 1.0,
                      x=m.moments_centroid.x - r.moments_centroid.x, y=m.moments_centroid.y - r.moments_centroid.y,
                      g1=m.observed_shape.g1 - r.observed_shape.g1, g2=m.observed_shape.g2 - r.observed_shape.g2)
        print(f"n={n[i]} hlr={hlr[i]:.2f}", " ".join(f"{k}={v:.1e}" for k, v in errors.items()))
        assert errors["pixel"] < 2e-5 and abs(errors["flux"]) < 5e-4
        assert max(abs(errors["x"]), abs(errors["y"])) < 1e-5
        assert max(abs(errors["g1"]), abs(errors["g2"])) < 1e-5


def test_shear_response_matches_galsim():
    """The ellipticity of a compact n=4 galaxy and an extended one, and its response to a cosmic shear."""
    side, fft_size, step = 65, 256, 0.025
    wcs = _wcs(J)
    psf = galsim.Moffat(beta=3.5, fwhm=0.65).shear(g1=0.025, g2=-0.018)
    image = psf.drawImage(nx=51, ny=51, wcs=wcs, method="no_pixel", dtype=float).array
    coefficients, basis_k = _one_psf(image, 2, fft_size)
    psf = _interpolated(image, wcs=wcs)
    hlr, n = np.array([0.15, 0.60]), np.array([4.0, 1.5])
    intrinsic = [galsim.Shear(g1=0.20, g2=-0.15), galsim.Shear(g1=-0.25, g2=0.18)]
    dx, dy = np.array([0.27, -0.31]), np.array([-0.18, 0.42])

    def shapes(stamps):
        found = [galsim.hsm.FindAdaptiveMom(galsim.Image(np.array(s, float), wcs=wcs), use_sky_coords=True) for s in stamps]
        return np.array([[m.observed_shape.g1, m.observed_shape.g2] for m in found])

    ours, theirs = [], []
    for cosmic in (step, -step):
        total = [galsim.Shear(g1=cosmic) + s for s in intrinsic]
        g1, g2 = np.array([[s.g1, s.g2] for s in total]).T
        ours.append(shapes(render_batch_psf_basis(jnp.full(2, 1e3), jnp.asarray(dx), jnp.asarray(dy), coefficients, basis_k,
                                                  tuple(map(jnp.asarray, (hlr, n, g1, g2))), jnp.asarray(np.stack([J, J])),
                                                  nx=side, ny=side, fft_size=fft_size)))
        theirs.append(shapes([
            galsim.Convolve([galsim.Sersic(n=n[i], half_light_radius=hlr[i], flux=1e3, gsparams=TIGHT).shear(total[i]), psf],
                            gsparams=TIGHT).drawImage(nx=side, ny=side, wcs=wcs, offset=(dx[i], dy[i]), method="no_pixel").array
            for i in range(2)]))
    ours, theirs = np.array(ours), np.array(theirs)
    print("shape", np.abs(ours - theirs).max(), "response", np.abs(np.subtract(*ours) - np.subtract(*theirs)).max() / (2 * step))
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.subtract(*ours) / (2 * step), np.subtract(*theirs) / (2 * step), rtol=0, atol=2e-6)


def test_gradients_match_finite_differences():
    """d(weighted sum of a stamp)/d(parameter) by autodiff, for the galaxy, its PSF and its Jacobian."""
    side, fft_size = 32, 64
    psf = galsim.Moffat(beta=3.5, fwhm=0.65).shear(g1=0.02, g2=-0.01)
    coefficients, basis_k = _one_psf(psf.drawImage(nx=31, ny=31, wcs=_wcs(J), method="no_pixel", dtype=float).array, 1, fft_size)
    weights = jnp.asarray(np.random.default_rng(0).normal(size=(1, side, side)))

    @jax.jit
    def loss(p):
        flux, dx, dy, *sersic = p[:7, None]
        image = render_batch_psf_basis(flux, dx, dy, p[None, 7:11], basis_k, tuple(sersic), p[11:].reshape(1, 2, 2),
                                       nx=side, ny=side, fft_size=fft_size)
        return jnp.sum(image * weights)

    p0 = jnp.concatenate([jnp.array([100.0, 0.21, -0.14, 0.5, 1.82, 0.12, -0.09]), coefficients[0], jnp.asarray(J.ravel())])
    ad = np.asarray(jax.grad(loss)(p0))
    eps = 1e-6
    fd = np.array([(loss(p0.at[i].add(eps)) - loss(p0.at[i].add(-eps))) / (2 * eps) for i in range(len(p0))])
    print("worst relative difference", np.max(np.abs(ad / fd - 1)))
    np.testing.assert_allclose(ad, fd, rtol=1e-5)


def test_fourier_psf_mode_preserves_bare_psf_moments_and_shear_response():
    """``lanczos=False`` matches the bare PSF stamp for stars and sheared Sersic galaxies without Lanczos-3 shrinkage."""
    side, fft_size, step = 65, 256, 0.025
    wcs = _wcs(J)
    psf_gs = galsim.Moffat(beta=3.5, fwhm=0.68).shear(g1=0.025, g2=-0.018).withGSParams(TIGHT)
    psf_im = psf_gs.drawImage(nx=51, ny=51, wcs=wcs, method="no_pixel", dtype=float).array
    psf_im /= psf_im.sum()
    psf_k = jnp.asarray(_psf_kspace_numpy(psf_im[None], fft_size))
    coefficients, basis_k = _one_psf(psf_im, 2, fft_size)

    # 1. Sub-pixel stars: lanczos=False matches the bare PSF adaptive moment T; lanczos=True shrinks it.
    dx, dy = np.array([0.37, -0.29]), np.array([-0.23, 0.41])
    stars_fourier = np.asarray(
        render_batch_psf_k(
            jnp.ones(2), jnp.asarray(dx), jnp.asarray(dy), jnp.repeat(psf_k, 2, axis=0), None, None,
            nx=side, ny=side, fft_size=fft_size, lanczos=False,
        )
    )
    stars_lanczos = np.asarray(
        render_batch_psf_k(
            jnp.ones(2), jnp.asarray(dx), jnp.asarray(dy), jnp.repeat(psf_k, 2, axis=0), None, None,
            nx=side, ny=side, fft_size=fft_size, lanczos=True,
        )
    )
    stars_basis = np.asarray(
        render_batch_psf_basis(
            jnp.ones(2), jnp.asarray(dx), jnp.asarray(dy), coefficients, basis_k, None, None,
            nx=side, ny=side, fft_size=fft_size, lanczos=False,
        )
    )
    stars_batch = np.asarray(
        render_batch(
            jnp.ones(2), jnp.asarray(dx), jnp.asarray(dy), jnp.repeat(jnp.asarray(psf_im[None]), 2, axis=0), None, None,
            nx=side, ny=side, fft_size=fft_size, lanczos=False,
        )
    )
    np.testing.assert_allclose(stars_fourier, stars_basis, rtol=0, atol=1e-12)
    np.testing.assert_allclose(stars_fourier, stars_batch, rtol=0, atol=1e-12)

    t_bare = galsim.hsm.FindAdaptiveMom(galsim.Image(psf_im, scale=1.0)).moments_sigma ** 2
    cen = 0.5 * (side + 1)
    for i in range(2):
        m_f = galsim.hsm.FindAdaptiveMom(galsim.Image(stars_fourier[i], scale=1.0))
        m_l = galsim.hsm.FindAdaptiveMom(galsim.Image(stars_lanczos[i], scale=1.0))
        assert abs(m_f.moments_sigma**2 / t_bare - 1.0) < 2e-4
        assert abs((m_f.moments_centroid.x - cen) - dx[i]) < 2e-4
        assert abs((m_f.moments_centroid.y - cen) - dy[i]) < 2e-4
        assert m_l.moments_sigma**2 / t_bare < 0.996

    # Reflection symmetry on an even-sided stamp with half-pixel y shift (real Nyquist mode).
    sym_psf = galsim.Moffat(beta=3.5, fwhm=0.45).withGSParams(TIGHT).drawImage(nx=51, ny=51, scale=0.1857, method="auto", dtype=float).array
    sym_psf /= sym_psf.sum()
    sym_k = jnp.asarray(_psf_kspace_numpy(sym_psf[None], 128))
    even_star = np.asarray(
        render_batch_psf_k(jnp.ones(1), jnp.zeros(1), jnp.array([0.5]), sym_k, None, None, nx=48, ny=48, fft_size=128, lanczos=False)
    )[0]
    np.testing.assert_allclose(even_star, even_star[:, ::-1], rtol=0, atol=1e-12)

    # 2. Sheared Sersic galaxies: lanczos=False matches direct convolution with the bare continuous PSF.
    hlr, n = np.array([0.35, 0.60]), np.array([4.0, 1.5])
    intrinsic = [galsim.Shear(g1=0.20, g2=-0.15), galsim.Shear(g1=-0.25, g2=0.18)]

    def shapes(stamps):
        found = [galsim.hsm.FindAdaptiveMom(galsim.Image(np.array(s, float), wcs=wcs), use_sky_coords=True) for s in stamps]
        return np.array([[m.observed_shape.g1, m.observed_shape.g2] for m in found])

    ours, theirs = [], []
    for cosmic in (step, -step):
        total = [galsim.Shear(g1=cosmic) + s for s in intrinsic]
        g1, g2 = np.array([[s.g1, s.g2] for s in total]).T
        ours.append(
            shapes(
                render_batch_psf_k(
                    jnp.full(2, 1e3), jnp.asarray(dx), jnp.asarray(dy), jnp.repeat(psf_k, 2, axis=0),
                    tuple(map(jnp.asarray, (hlr, n, g1, g2))), jnp.asarray(np.stack([J, J])),
                    nx=side, ny=side, fft_size=fft_size, lanczos=False,
                )
            )
        )
        theirs.append(
            shapes([
                galsim.Convolve([galsim.Sersic(n=n[i], half_light_radius=hlr[i], flux=1e3, gsparams=TIGHT).shear(total[i]), psf_gs],
                                gsparams=TIGHT).drawImage(nx=side, ny=side, wcs=wcs, offset=(dx[i], dy[i]), method="no_pixel").array
                for i in range(2)
            ])
        )
    ours, theirs = np.array(ours), np.array(theirs)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-4)
    np.testing.assert_allclose(np.subtract(*ours) / (2 * step), np.subtract(*theirs) / (2 * step), rtol=0, atol=2e-4)
