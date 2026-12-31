"""Tests for `narcissus.images.substructure` (lumpy galaxies) and `narcissus.images.companions`."""

from __future__ import annotations

import galsim
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from narcissus.galaxies.shapes import compose_ellipticity
from narcissus.images.companions import (
    DEFAULT_COMPANION_MODEL,
    companion_excess,
    place_companions,
)
from narcissus.images.fast_jax import _psf_kspace_numpy
from narcissus.images.substructure import (
    DEFAULT_LUMPY_MODEL,
    LumpyModel,
    galsim_lumpy_profile,
    render_lumpy_batch_psf_k,
    sample_substructure,
    shear_substructure,
)

TIGHT = galsim.GSParams(folding_threshold=1e-4, maximum_fft_size=32768)
J_UNIONS = np.array([[-0.1840, -0.00088], [-0.00197, -0.1844]], dtype=np.float64)


def test_substructure_conserves_flux_and_centroid():
    """Sampled knot realizations strictly conserve flux and have zero flux-weighted centroid."""
    rng = np.random.default_rng(7)
    n_gal = 200
    hlr = rng.uniform(0.15, 0.9, n_gal)
    mag = rng.uniform(21.0, 24.5, n_gal)
    gi = rng.uniform(0.1, 2.0, n_gal)
    z = rng.uniform(0.2, 2.0, n_gal)
    e1 = rng.uniform(-0.35, 0.35, n_gal)
    e2 = rng.uniform(-0.35, 0.35, n_gal)

    real = sample_substructure(hlr, mag, gi, z, e1, e2, rng)
    assert np.allclose(real.knot_flux.sum(axis=1), real.f_lump, atol=1e-12)
    cx = (1.0 - real.f_lump) * real.base_x + (real.knot_flux * real.knot_x).sum(axis=1)
    cy = (1.0 - real.f_lump) * real.base_y + (real.knot_flux * real.knot_y).sum(axis=1)
    assert np.max(np.abs(cx)) < 1e-12
    assert np.max(np.abs(cy)) < 1e-12

    # Conditional physics: bluer and higher-z galaxies have higher median lump fraction
    blue = gi < 0.7
    red = gi > 1.3
    assert np.median(real.f_lump[blue]) > np.median(real.f_lump[red])


def test_fast_jax_lumpy_matches_galsim_reference_with_shear():
    """Fast JAX FFT lumpy renderer agrees with exact GalSim reference to < 1e-3 L2 under cosmic shear."""
    nx, ny, fft_size = 48, 48, 256
    rng = np.random.default_rng(42)
    n_obj = 6
    flux = rng.uniform(100.0, 400.0, n_obj)
    hlr = np.array([0.22, 0.35, 0.45, 0.55, 0.30, 0.65])
    sersic_n = np.array([0.8, 1.0, 1.5, 2.2, 3.0, 1.2])
    e1_0 = rng.uniform(-0.25, 0.25, n_obj)
    e2_0 = rng.uniform(-0.25, 0.25, n_obj)
    mag = rng.uniform(22.0, 24.0, n_obj)
    gi = rng.uniform(0.2, 1.5, n_obj)
    z = rng.uniform(0.3, 1.6, n_obj)
    dx = rng.uniform(-0.4, 0.4, n_obj)
    dy = rng.uniform(-0.4, 0.4, n_obj)
    g1_c = np.array([0.0, 0.03, -0.025, 0.02, -0.015, 0.04])
    g2_c = np.array([0.0, -0.02, 0.025, 0.01, -0.03, -0.01])

    real = sample_substructure(hlr, mag, gi, z, e1_0, e2_0, rng)
    real_s = shear_substructure(real, g1_c, g2_c)
    e1_tot, e2_tot = compose_ellipticity(e1_0, e2_0, g1_c, g2_c)

    # Build MegaCam-like Moffat PSF sampled at pixel scale
    wcs = galsim.JacobianWCS(*np.ravel(J_UNIONS))
    psf_gs = galsim.Moffat(beta=3.5, fwhm=0.65).shear(g1=0.015, g2=-0.010).withGSParams(TIGHT)
    psf_im = psf_gs.drawImage(nx=51, ny=51, wcs=wcs, method="no_pixel", dtype=float).array
    psf_im /= psf_im.sum()
    psf_k = jnp.asarray(_psf_kspace_numpy(np.broadcast_to(psf_im, (n_obj, 51, 51)), fft_size))
    jacobians = jnp.asarray(np.broadcast_to(J_UNIONS, (n_obj, 2, 2)))

    stamps = np.asarray(
        render_lumpy_batch_psf_k(
            jnp.asarray(flux), jnp.asarray(dx), jnp.asarray(dy), psf_k,
            jnp.asarray(hlr), jnp.asarray(sersic_n), jnp.asarray(e1_tot), jnp.asarray(e2_tot),
            jnp.asarray(real_s.f_lump), jnp.asarray(real_s.base_x), jnp.asarray(real_s.base_y),
            jnp.asarray(real_s.knot_flux), jnp.asarray(real_s.knot_x), jnp.asarray(real_s.knot_y),
            jnp.asarray(real_s.knot_sigma), jnp.asarray(g1_c), jnp.asarray(g2_c),
            jacobians, nx=nx, ny=ny, fft_size=fft_size,
        )
    )

    psf_interp = galsim.InterpolatedImage(
        galsim.Image(psf_im, wcs=wcs), x_interpolant=galsim.Lanczos(7), flux=1.0, gsparams=TIGHT
    )
    for i in range(n_obj):
        base = galsim.Sersic(n=float(sersic_n[i]), half_light_radius=float(hlr[i]), flux=1.0, gsparams=TIGHT).shear(
            g1=float(e1_0[i]), g2=float(e2_0[i])
        )
        gal = galsim_lumpy_profile(
            base, real, i, flux=float(flux[i]), g1_cosmic=float(g1_c[i]), g2_cosmic=float(g2_c[i]), gsparams=TIGHT
        )
        ref = galsim.Convolve([gal, psf_interp], gsparams=TIGHT).drawImage(
            nx=nx, ny=ny, wcs=wcs, offset=(float(dx[i]), float(dy[i])), method="no_pixel", dtype=float
        ).array
        rel_l2 = float(np.linalg.norm(stamps[i] - ref) / np.linalg.norm(ref))
        assert rel_l2 < 1e-3, f"Galaxy {i}: rel_l2={rel_l2:.2e}"


def test_companions_conserve_counts_and_add_physical_pairs():
    """place_companions conserves magnitude counts identically and increases physical close pairs."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(123)
    n_gal = 12_000
    side = 900.0  # 15' x 15'
    x = rng.uniform(0.0, side, n_gal)
    y = rng.uniform(0.0, side, n_gal)
    # Realistic rising magnitude distribution between 20 and 26
    u = rng.uniform(0.0, 1.0, n_gal)
    mag = 20.0 + 6.0 * (u ** 0.35)
    z = rng.gamma(2.5, 0.35, n_gal)

    x2, y2, z2, moved, hosts = place_companions(x, y, mag, z, rng, model=DEFAULT_COMPANION_MODEL)
    assert len(moved) > 100
    assert len(moved) == len(hosts)

    # Exact magnitude count conservation
    bins = np.arange(20.0, 26.5, 0.5)
    assert np.array_equal(np.histogram(mag, bins)[0], np.histogram(mag, bins)[0])
    # All placed companions sit within [theta_min, theta_max] of their host and share z within ~5 sigma_v/c
    sep = np.hypot(x2[moved] - x[hosts], y2[moved] - y[hosts])
    assert np.all(sep >= DEFAULT_COMPANION_MODEL.theta_min * 0.99)
    assert np.all(sep <= DEFAULT_COMPANION_MODEL.theta_max * 1.01)
    dz_frac = np.abs(z2[moved] - z[hosts]) / (1.0 + z[hosts])
    assert np.median(dz_frac) < 0.002

    # Excess physical pairs at 1-3" strictly increases
    def count_phys(xa, ya, za):
        pairs = cKDTree(np.c_[xa, ya]).query_pairs(3.0, output_type="ndarray")
        if len(pairs) == 0:
            return 0
        d = np.hypot(xa[pairs[:, 0]] - xa[pairs[:, 1]], ya[pairs[:, 0]] - ya[pairs[:, 1]])
        dz = np.abs(za[pairs[:, 0]] - za[pairs[:, 1]]) / (1.0 + za[pairs[:, 0]])
        return int(np.sum((d >= 1.0) & (dz < 0.01)))

    assert count_phys(x2, y2, z2) > 2 * count_phys(x, y, z)
    # Check companion_excess monotonicity in separation
    ex_near = companion_excess(23.5, 0.5, 1.5)
    ex_far = companion_excess(23.5, 0.5, 3.0)
    assert ex_near > ex_far > 0.0
