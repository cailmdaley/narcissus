"""Paired draws, per-object PSFs and conditional PSF errors, each against an independent calculation."""

import galsim
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from narcissus.images.fast_jax import psf_basis_coefficients, psf_basis_kspace, render_batch, render_batch_psf_basis
from narcissus.images.pairing import friends_of_friends, noise_sign, quarter_turn, shear_in_groups
from narcissus.images.psf.residual_draw import ResidualPrior, draw_residual_grids, fit_residual_prior, residual_pairs
from narcissus.images.psf.star_residuals import interp_grid

J = np.array([[-0.1862, 0.0011], [0.0007, 0.1874]])


def _basis():
    """A two-image model: a round PSF plus an elliptical one that a polynomial term mixes in."""
    draw = lambda p: p.drawImage(nx=51, ny=51, wcs=galsim.JacobianWCS(*J.ravel()), method="no_pixel", dtype=float).array
    a = draw(galsim.Moffat(beta=3.5, fwhm=0.7))
    a /= a.sum()
    return np.stack([a, draw(galsim.Moffat(beta=3.5, fwhm=0.75).shear(g1=0.05, g2=0.02)) - a])


def _hsm(image):
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.array(image, float), wcs=galsim.JacobianWCS(*J.ravel())), use_sky_coords=True)
    return np.array([m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma**2])


def test_each_star_gets_its_own_distorted_psf():
    """A shear and growth of the PSF arrive in the drawn star's sky-frame moments."""
    basis = _basis()
    want = np.array([[0.0, 0, 0], [0.004, 0, 0], [0, 0.004, 0], [0, 0, 0.02], [-0.003, 0.002, -0.01]])
    poly = np.column_stack([np.ones(5), np.full(5, 0.4)])
    coef = psf_basis_coefficients(basis.sum((1, 2)), poly, want)
    stars = render_batch_psf_basis(jnp.full(5, 1e3), jnp.zeros(5), jnp.zeros(5), jnp.asarray(coef),
                                   psf_basis_kspace(basis, J, 128), None, None, nx=51, ny=51, fft_size=128)
    np.testing.assert_allclose(np.asarray(stars).sum((1, 2)), 1e3, rtol=2e-4)
    m = np.array([_hsm(s) for s in stars])
    np.testing.assert_allclose(stars[0] / 1e3, (p := basis[0] + 0.4 * basis[1]) / p.sum(), atol=1e-6)
    got = np.column_stack([m[:, :2] - m[0, :2], m[:, 2] / m[0, 2] - 1])
    np.testing.assert_allclose(got[:, :2], want[:, :2], atol=2e-5)  # the last star's shear times its size change is 1.5e-5
    np.testing.assert_allclose(got[:, 2], want[:, 2], atol=5e-4)  # first order in dT/T: off by its square


def test_galaxy_matches_galsim_with_its_own_psf():
    basis = _basis()
    d, poly = np.array([[0.004, -0.003, 0.01]]), np.array([[1.0, -0.3]])
    coef = psf_basis_coefficients(basis.sum((1, 2)), poly, d)
    got = render_batch_psf_basis(jnp.array([100.0]), jnp.array([0.3]), jnp.array([-0.2]), jnp.asarray(coef),
                                 psf_basis_kspace(basis, J, 256), tuple(jnp.array([v]) for v in (0.4, 1.5, 0.2, -0.1)),
                                 jnp.asarray(J)[None], nx=65, ny=65, fft_size=256)[0]
    wcs = galsim.JacobianWCS(*J.ravel())
    gsp = galsim.GSParams(folding_threshold=1e-4, maximum_fft_size=16384)
    psf = galsim.InterpolatedImage(galsim.Image(np.tensordot(poly[0], basis, 1), wcs=wcs), flux=1.0,
                                   x_interpolant=galsim.Lanczos(3), gsparams=gsp)
    psf = psf.shear(galsim.Shear(g1=d[0, 0], g2=d[0, 1])).dilate(np.sqrt(1 + d[0, 2]))
    gal = galsim.Sersic(n=1.5, half_light_radius=0.4, flux=100.0, gsparams=gsp).shear(g1=0.2, g2=-0.1)
    ref = galsim.Convolve([gal, psf], gsparams=gsp).drawImage(nx=65, ny=65, wcs=wcs, offset=(0.3, -0.2), method="no_pixel").array
    assert np.abs(np.asarray(got) - ref).max() < 1e-3 * ref.max()
    np.testing.assert_allclose(_hsm(got)[:2], _hsm(ref)[:2], atol=5e-5)


def test_stars_between_pixels_read_the_interpolated_psf():
    """In 0.5" seeing the PSF has light at the pixels' highest frequency, and a Fourier shift would ring by 1e-3 of the flux."""
    psf = galsim.Moffat(beta=3.0, fwhm=0.48).drawImage(nx=51, ny=51, scale=0.187, dtype=float).array
    coef = jnp.asarray(psf_basis_coefficients(np.array([psf.sum()]), np.ones((3, 1)), np.zeros((3, 3))))
    dx, dy = np.array([0.5, 0.0, 0.3]), np.array([0.5, -0.5, -0.2])
    got = render_batch_psf_basis(jnp.ones(3), jnp.asarray(dx), jnp.asarray(dy), coef, psf_basis_kspace(psf[None], 0.187 * np.eye(2), 128),
                                 None, None, nx=65, ny=65, fft_size=128)
    model = galsim.InterpolatedImage(galsim.Image(psf, scale=1), x_interpolant=galsim.Lanczos(3), flux=1.0)
    for g, x, y in zip(got, dx, dy):
        want = model.drawImage(nx=65, ny=65, scale=1, offset=(x, y), method="no_pixel", dtype=float).array
        np.testing.assert_allclose(g, want, atol=1e-5)


def test_quarter_turn_is_rigid():
    rng = np.random.default_rng(3)
    x, y, flux = rng.uniform(0, 60, 400), rng.uniform(0, 60, 400), rng.lognormal(size=400)
    group = friends_of_friends(x, y, 1.5)
    assert 20 < len(np.unique(group)) < 400
    x1, y1 = quarter_turn(x, y, flux, group)
    alone = np.bincount(group)[group] == 1
    np.testing.assert_allclose(x1[alone], x[alone])
    for g in np.unique(group[~alone]):
        m = group == g
        z, z1 = x[m] + 1j * y[m], x1[m] + 1j * y1[m]
        np.testing.assert_allclose(z1 - z1[0], 1j * (z - z[0]), atol=1e-10)
        np.testing.assert_allclose(flux[m] @ z1, flux[m] @ z)


def test_groups_form_around_anchors():
    x, y = np.array([0.0, 1.0, 2.0, 3.0, 9.0]), np.zeros(5)
    assert len(np.unique(friends_of_friends(x, y, 1.1))) == 2
    assert list(friends_of_friends(x, y, 1.1, z=np.array([0.5, 0.505, 0.7, 0.7, 0.7]))) == [0, 0, 1, 1, 2]
    g = friends_of_friends(x, y, 1.1, anchor=np.array([True, False, False, False, True]))
    assert g[0] == g[1] and len(np.unique(g)) == 4


def test_shearing_one_slice_at_a_time():
    """Only the slice moves, its members as GalSim shears them, and the slices' changes add up to the all-sheared sky."""
    rng = np.random.default_rng(4)
    n = 300
    x, y, w, part = *rng.uniform(0, 60, (2, n)), rng.lognormal(size=n), rng.integers(0, 5, n)
    e = rng.uniform(-0.4, 0.4, (2, n))
    group = friends_of_friends(x, y, 2.0)
    base = np.array([x, y, *e])
    for g in ((0.025, 0.025), (-0.025, -0.025)):
        sheared = lambda on: np.array(shear_in_groups(x, y, *e, w, group, g[0] * on, g[1] * on)) - base
        whole = sheared(np.ones(n))
        changes = [sheared(part == s) for s in range(5)]
        for s, change in enumerate(changes):
            assert (change[:, part != s] == 0).all() and (np.abs(change[2:, part == s]) > 1e-3).any(0).all()
        np.testing.assert_allclose(np.sum(changes, 0), whole, atol=1e-14)
        shear = galsim.Shear(g1=g[0], g2=g[1])
        k = np.flatnonzero(np.bincount(group)[group] > 2)[0]
        m = group == group[k]
        centre = np.array([w[m] @ x[m], w[m] @ y[m]]) / w[m].sum()
        np.testing.assert_allclose(whole[:2, k] + base[:2, k], centre + shear.getMatrix() @ (base[:2, k] - centre), atol=1e-12)
        both = shear + galsim.Shear(g1=e[0, k], g2=e[1, k])
        np.testing.assert_allclose(whole[2:, k] + e[:, k], [both.g1, both.g2], atol=1e-12)


def test_noise_sign_spares_stars():
    s = noise_sign((40, 50), [10.0, 49.0], [20.0, 0.0], 3.0)
    assert s[20, 10] == s[23, 10] == s[0, 49] == 1 and s[24, 10] == s[0, 0] == -1
    assert set(np.unique(s)) == {-1.0, 1.0}


def _chips():
    """Four chips side by side, 0.187 arcsec pixels."""
    return {c: (lambda x, y, c=c: np.column_stack([np.asarray(x) * 0.187 / 60 + 6.6 * c, np.asarray(y) * 0.187 / 60])) for c in range(4)}


def _stars(rng, n):
    return dict(x1=rng.uniform(1, 2048, n), y1=rng.uniform(1, 4612, n), ccd=rng.integers(0, 4, n), snr=rng.uniform(60, 400, n))


def test_prior_draws_have_the_fitted_covariance():
    """Fields drawn from a prior and sampled at stars give that prior's pair covariance back."""
    prior = ResidualPrior(var=2e-5, length=1.5, poly_var=1e-6, noise0=0.0, noise_snr=0.5)
    rng, chips, pairs = np.random.default_rng(5), _chips(), []
    none = dict(ccd=np.empty(0, int))
    for k in range(60):
        s = _stars(rng, 120)
        g = draw_residual_grids(none, chips, (prior, prior), seed=k)
        d = np.empty((120, 2))
        for c in range(4):
            m = s["ccd"] == c
            d[m] = interp_grid(g[c], s["x1"][m], s["y1"][m])[:, :2]
        d += rng.standard_normal(d.shape) * np.sqrt(prior.star_variance(s["snr"]))[:, None]
        pairs.append(residual_pairs(dict(s, d=d, chip_uv=chips), lengths=(1.5,)))
    fit, curve = fit_residual_prior(pairs)
    expected = sum(p["unit"][0] for p in pairs) / sum(p["count"] for p in pairs)
    model = prior.var * expected[0] + prior.poly_var * expected[1]
    assert np.sum(((curve["data"] - model) / curve["err"]) ** 2) < 25  # 11 bins
    np.testing.assert_allclose([fit.poly_var, fit.noise_snr], [prior.poly_var, prior.noise_snr], rtol=0.25)


def test_draw_agrees_with_its_stars():
    """Conditioned draws scatter about the stars by their noise, and vary between them."""
    prior = ResidualPrior(var=2e-5, length=1.5, poly_var=1e-6, noise0=0.0, noise_snr=0.05)
    rng, chips = np.random.default_rng(7), _chips()
    s = _stars(rng, 100)
    truth = draw_residual_grids(dict(ccd=np.empty(0, int)), chips, (prior, prior), seed=0)
    at = lambda g: np.concatenate([interp_grid(g[c], s["x1"][s["ccd"] == c], s["y1"][s["ccd"] == c]) for c in range(4)])
    order = np.concatenate([np.flatnonzero(s["ccd"] == c) for c in range(4)])
    s = {k: v[order] for k, v in s.items()}
    d = at(truth) + rng.standard_normal((100, 3)) * np.sqrt(prior.star_variance(s["snr"]))[:, None]
    draws = [draw_residual_grids(dict(s, d=d), chips, (prior, prior), seed=k) for k in (1, 2, 3, 4)]
    prior_rms = np.std(at(truth))
    assert np.std([at(g) - at(truth) for g in draws]) < 0.6 * prior_rms
    far = np.std([draws[0][c] - draws[1][c] for c in range(4)])
    assert far > 1.2 * np.std(at(draws[0]) - at(draws[1]))


def test_unprojected_residual_grids_keep_full_matern_variance_and_condition_on_stars():
    """Unprojected draws (`project_poly=False`) retain full Matérn variance and still condition on stars."""
    prior = ResidualPrior(var=4e-5, length=2.0, poly_var=0.0, noise0=0.0, noise_snr=0.05)
    rng, chips = np.random.default_rng(13), _chips()
    none = dict(ccd=np.empty(0, int))
    var_unproj = np.mean([
        np.mean([g[c][2].var() for c in range(4)])
        for g in (draw_residual_grids(none, chips, (prior, prior), seed=k, project_poly=False) for k in range(25))
    ])
    var_proj = np.mean([
        np.mean([g[c][2].var() for c in range(4)])
        for g in (draw_residual_grids(none, chips, (prior, prior), seed=k, project_poly=True) for k in range(25))
    ])
    assert var_unproj > 1.4 * var_proj
    assert abs(var_unproj / prior.var - 1.0) < 0.25

    s = _stars(rng, 100)
    truth = draw_residual_grids(none, chips, (prior, prior), seed=0, project_poly=False)
    at = lambda g: np.concatenate([interp_grid(g[c], s["x1"][s["ccd"] == c], s["y1"][s["ccd"] == c]) for c in range(4)])
    order = np.concatenate([np.flatnonzero(s["ccd"] == c) for c in range(4)])
    s = {k: v[order] for k, v in s.items()}
    d = at(truth) + rng.standard_normal((100, 3)) * np.sqrt(prior.star_variance(s["snr"]))[:, None]
    draws = [draw_residual_grids(dict(s, d=d), chips, (prior, prior), seed=k, project_poly=False) for k in (1, 2, 3, 4)]
    prior_rms = np.std(at(truth))
    assert np.std([at(g) - at(truth) for g in draws]) < 0.5 * prior_rms
    far = np.std([draws[0][c] - draws[1][c] for c in range(4)])
    assert far > 1.2 * np.std(at(draws[0]) - at(draws[1]))


def test_a_psf_image_per_object_draws_what_the_linear_model_draws():
    basis = _basis()
    poly = np.array([[1.0, 0.4], [1.0, -0.3]])
    psfs = np.tensordot(poly, basis, 1)
    coef = jnp.asarray(psf_basis_coefficients(basis.sum((1, 2)), poly, np.zeros((2, 3))))
    objects = jnp.array([100.0, 50.0]), jnp.array([0.3, -0.4]), jnp.array([-0.2, 0.1])
    jacobians, size = jnp.broadcast_to(jnp.asarray(J), (2, 2, 2)), dict(nx=65, ny=65, fft_size=128)
    for sersic in (None, tuple(jnp.array(v) for v in ([0.4, 0.6], [1.5, 3.0], [0.2, 0.0], [-0.1, 0.3]))):
        want = render_batch_psf_basis(*objects, coef, psf_basis_kspace(basis, J, 128), sersic, jacobians, **size)
        got = render_batch(*objects, jnp.asarray(psfs / psfs.sum((1, 2), keepdims=True)), sersic, jacobians, **size)
        np.testing.assert_allclose(got, want, atol=1e-10)
