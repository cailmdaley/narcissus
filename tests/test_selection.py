"""Unit tests for narcissus.observe.selection."""

from __future__ import annotations

import math

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr

from narcissus.cosmology import theory
from narcissus.fields import sht
from narcissus.observe import selection
import pytest

pytestmark = pytest.mark.decision("observe_and_transfer.variable_depth_mode_coupling")

jax.config.update("jax_enable_x64", True)


def _fd(f, x, eps=1e-6):
    x = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (float(f(jnp.asarray(xp))) - float(f(jnp.asarray(xm)))) / (2 * eps)
    return g


def _coupling_matrix(win_cl: np.ndarray, lmax: int, l_in: int) -> np.ndarray:
    """Brute-force spin-0 mode-coupling matrix from Wigner 3j symbols."""
    m = np.zeros((lmax + 1, l_in + 1))
    lw = win_cl.size - 1
    for l1 in range(lmax + 1):
        for l2 in range(l_in + 1):
            lmin, w3j = ducc0.misc.wigner3j_int(l1, l2, 0, 0)
            ls = np.arange(lmin, lmin + w3j.size)
            ok = ls <= lw
            m[l1, l2] = (2 * l2 + 1) / (4 * math.pi) * np.sum((2 * ls[ok] + 1) * win_cl[ls[ok]] * w3j[ok] ** 2)
    return m


def test_template_selection_forms_and_gradient():
    rng = np.random.default_rng(0)
    t = jnp.asarray(rng.normal(size=(3, 50)))
    a = jnp.asarray([0.05, -0.1, 0.02])
    q = jnp.asarray([0.01, 0.0, -0.02])
    p = np.asarray(a)[:, None] * np.asarray(t) + np.asarray(q)[:, None] * np.asarray(t) ** 2
    assert np.allclose(selection.template_selection(t, a, quadratic=q), 1 + p.sum(0))
    assert np.allclose(selection.template_selection(t, a, quadratic=q, form="exponential"), np.exp(p.sum(0)))
    assert np.allclose(selection.template_selection(t, a, quadratic=q, form="product"), np.prod(1 + p, axis=0))

    f = lambda c: jnp.sum(selection.template_selection(t, c, quadratic=q, form="product") ** 2)
    assert np.allclose(jax.grad(f)(a), _fd(f, a), rtol=1e-6)


def test_standardize_and_obscuration():
    rng = np.random.default_rng(1)
    t = jnp.asarray(rng.normal(3.0, 2.0, size=(2, 400)))
    mask = jnp.asarray((np.arange(400) % 3 > 0).astype(float))
    ts = np.asarray(selection.standardize_templates(t, mask))
    on = np.asarray(mask) > 0
    assert np.allclose(ts[:, on].mean(1), 0, atol=1e-12)
    assert np.allclose(ts[:, on].std(1), 1, atol=1e-12)
    assert np.all(ts[:, ~on] == 0)

    # Constant template on the footprint must return zeros with finite gradients (no sqrt(0) NaN).
    t_const = jnp.vstack([jnp.full((1, 400), 5.0), t[:1]])
    ts_c = selection.standardize_templates(t_const, mask)
    assert np.all(np.asarray(ts_c[0]) == 0.0)
    g_c = jax.grad(lambda x: jnp.sum(selection.standardize_templates(x, mask) ** 2))(t_const)
    assert bool(jnp.all(jnp.isfinite(g_c)))

    # Poisson discs: the uncovered fraction of a unit square matches exp(-n A).
    n_star, radius = 4000.0, 0.01
    xy = rng.uniform(-0.1, 1.1, size=(int(n_star * 1.44), 2))
    grid = rng.uniform(0, 1, size=(20000, 2))
    covered = np.zeros(len(grid), dtype=bool)
    for c in xy:
        covered |= np.sum((grid - c) ** 2, axis=1) < radius**2
    expected = float(selection.stellar_obscuration(jnp.asarray([n_star]), math.pi * radius**2)[0])
    assert abs((~covered).mean() - expected) < 0.025


def test_flux_error_and_observe():
    depth = jnp.asarray([24.0, 23.5])
    sigma = selection.flux_error(depth, snr=10.0)
    assert np.allclose(10 ** (-0.4 * (np.asarray(depth) - 22.5)) / np.asarray(sigma), 10.0)
    ext = selection.flux_error(depth, snr=10.0, size=0.5, psf_fwhm=1.0)
    assert np.allclose(ext / sigma, math.sqrt(2.0))
    assert np.allclose(selection.resolution(0.5, 1.0), 0.5)

    n = 200_000
    mag = jnp.full((n, 2), 23.0)
    ebv = jnp.full((n,), 0.1)
    coeffs = jnp.asarray([3.2, 2.2])
    a = ebv[:, None] * coeffs
    z_flux = jax.random.normal(jax.random.key(0), (n, 2), dtype=mag.dtype)
    flux, err = selection.observe_fluxes(
        mag, z_flux, depth=jnp.broadcast_to(depth, (n, 2)), extinction=a, dereddening=a,
    )
    truth = 10 ** (-0.4 * (23.0 - 22.5))
    assert np.allclose(np.mean(flux, axis=0), truth, rtol=5e-3)
    assert np.allclose(np.std(flux, axis=0) / np.asarray(err[0]), 1.0, atol=5e-3)
    assert np.allclose(err[0], selection.flux_error(depth) * 10 ** (0.4 * 0.1 * np.asarray(coeffs)))


def test_selection_function_matches_gaussian_threshold():
    rng = np.random.default_rng(2)
    n_obj = 300
    mag = jnp.asarray(rng.uniform(22.0, 25.0, size=(n_obj, 1)))
    z = jnp.asarray(rng.uniform(0.0, 1.0, size=n_obj))
    depth = jnp.asarray([[24.0], [23.0], [24.5]])
    ebv = jnp.asarray([0.0, 0.05, 0.1])
    coeffs = jnp.asarray([2.0])
    flux_cut = 10 ** (-0.4 * (23.8 - 22.5))
    hard = lambda m: (m["flux"][..., 0] > flux_cut).astype(m["flux"].dtype)
    ext = ebv[:, None] * coeffs

    lat_4000 = jax.random.normal(jax.random.key(1), (4000, n_obj, 1), dtype=mag.dtype)
    frac, nz = selection.selection_function(
        hard, {"mag": mag}, z, lat_4000, z_edges=jnp.linspace(0, 1, 5),
        conditions={"depth": depth, "extinction": ext},
    )
    f_true = 10 ** (-0.4 * (np.asarray(mag[:, 0])[None] + 2.0 * np.asarray(ebv)[:, None] - 22.5))
    sig = 10 ** (-0.4 * (np.asarray(depth) - 22.5)) / 5.0
    exact = ndtr((f_true - flux_cut) / sig).mean(axis=1)
    assert np.allclose(frac, exact, atol=4e-3)
    assert np.allclose(np.sum(nz * 0.25, axis=1), frac, rtol=1e-12)

    soft = lambda m: jax.nn.sigmoid((m["flux"][..., 0] - flux_cut) / (0.05 * flux_cut))
    lat_8 = jax.random.normal(jax.random.key(1), (8, n_obj, 1), dtype=mag.dtype)

    def total(d):
        fr, _ = selection.selection_function(
            soft, {"mag": mag}, z, lat_8, z_edges=jnp.linspace(0, 1, 5),
            conditions={"depth": d, "extinction": ext},
        )
        return jnp.sum(fr)

    assert np.allclose(jax.grad(total)(depth), _fd(total, depth), rtol=1e-5)


def test_custom_observer_replaces_photometry():
    """An Observer that returns detection probabilities directly drives selection_function unchanged."""
    z = jnp.asarray([0.2, 0.5, 0.8])
    truth = {"mag": jnp.asarray([[22.0], [23.0], [24.0]])}
    conditions = {"depth": jnp.asarray([[23.5], [24.5]])}

    def observe(c, cond, latents):
        return {"p_detect": jax.nn.sigmoid(2.0 * (cond["depth"][0] - c["mag"][:, 0]))}

    frac, nz = selection.selection_function(
        lambda m: m["p_detect"], truth, z, {}, z_edges=jnp.asarray([0.0, 0.5, 1.0]),
        conditions=conditions, observe=observe,
    )
    expect = np.mean(1 / (1 + np.exp(-2.0 * (np.array([[23.5], [24.5]]) - np.array([22.0, 23.0, 24.0])))), axis=1)
    assert np.allclose(frac, expect, rtol=1e-12)


def test_shell_visibility_and_weights():
    shells = theory.linear_windows(np.linspace(0.0, 1.2, 5))
    z_edges = np.linspace(0.0, 1.2, 25)
    nz_parent = np.exp(-0.5 * ((0.5 * (z_edges[1:] + z_edges[:-1]) - 0.6) / 0.25) ** 2)
    nz = np.stack([nz_parent, 0.5 * nz_parent])
    vis = np.asarray(selection.shell_visibility(nz, nz_parent, z_edges, shells))
    populated = vis[:, 0] > 0
    assert np.allclose(vis[populated, 0], 1.0) and np.allclose(vis[populated, 1], 0.5)

    v = jnp.asarray(np.random.default_rng(3).uniform(0.5, 1.5, size=(1, 48)))
    w, c = selection.overdensity_weights(v, jnp.ones(48), additive=0.1 * jnp.ones(48))
    assert np.isclose(float(jnp.mean(w[0])), float(jnp.mean(v) / (jnp.mean(v) + 0.1)))
    assert np.isclose(float(jnp.mean(c)), 0.0, atol=1e-12)


def test_expected_cls_matches_wigner_coupling_and_gradient():
    nside, lmax, l_in = 16, 30, 40
    npix = 12 * nside**2
    rng = np.random.default_rng(4)
    ell = np.arange(l_in + 1)
    cl = 1.0 / (ell + 5.0) ** 1.5
    vec = np.asarray(ducc0.healpix.Healpix_Base(nside, "RING").pix2vec(np.arange(npix))).T
    window = 1.0 + 0.3 * vec[2] + 0.2 * vec[0] * vec[1] + 0.05 * rng.normal(size=npix)
    lw = 3 * nside - 1
    out = np.asarray(selection.expected_cls(cl[None, None], window[None], lmax=lmax, window_lmax=lw))
    win_cl = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(window), lw)))
    brute = _coupling_matrix(win_cl, lmax, l_in) @ cl
    assert np.allclose(out, brute, rtol=1e-10)

    templ = jnp.asarray(vec[2])

    def f(a):
        w = selection.template_selection(templ[None], a)[None]
        return jnp.sum(selection.expected_cls(cl[None, None], w, lmax=lmax, offset_a=w[0] - 1.0))

    a0 = jnp.asarray([0.2])
    assert np.allclose(jax.grad(f)(a0), _fd(f, a0), rtol=1e-6)


def test_randoms_follow_selection():
    nside = 8
    npix = 12 * nside**2
    vis = np.ones(npix)
    vis[: npix // 2] = 0.25
    z_edges = np.array([0.0, 0.5, 1.0])
    nz = np.zeros((npix, 2))
    nz[: npix // 2, 0] = 2.0
    nz[npix // 2 :, 1] = 2.0
    ra, dec, z = selection.sample_randoms(0.05, jax.random.key(0), visibility=vis, nz=nz, z_edges=z_edges)
    north = selection._pixel_index(nside, ra, dec) < npix // 2
    assert abs(north.sum() / (~north).sum() - 0.25) < 0.03
    assert np.all(z[north] < 0.5) and np.all(z[~north] >= 0.5)

    keep = selection.apply_selection(jax.random.key(1), ra, dec, vis)
    assert abs(keep[north].mean() - 0.25) < 0.02 and keep[~north].all()


def test_organised_visibility_recovers_step():
    nside = 16
    npix = 12 * nside**2
    rng = np.random.default_rng(5)
    t = rng.normal(size=(2, npix))
    truth = np.where(t[0] > 0, 1.2, 0.8)
    counts = rng.poisson(200.0 * truth)
    vis = selection.organised_visibility(counts, t, np.ones(npix), n_groups=16, key=jax.random.key(0))
    np.testing.assert_allclose(vis.mean(), 1.0, rtol=1e-12)
    # Groups that straddle the step mix both sides, so the error is not that of the counts; no information would give 0.2.
    assert np.sqrt(np.mean((vis - truth) ** 2)) < 0.1


def test_end_to_end_gradient_depth_to_spectrum():
    """d C_ell / d(depth offset) through selection_function, shell_visibility and expected_cls."""
    nside, lmax = 8, 12
    npix = 12 * nside**2
    rng = np.random.default_rng(6)
    n_obj = 200
    mag = jnp.asarray(rng.uniform(22.0, 25.0, size=(n_obj, 1)))
    z = jnp.asarray(rng.uniform(0.1, 1.1, size=n_obj))
    z_edges = np.linspace(0.0, 1.2, 13)
    shells = theory.linear_windows(np.linspace(0.0, 1.2, 5))
    depth_map = jnp.asarray(24.0 + 0.3 * rng.normal(size=(npix, 1)))
    nz_parent = jnp.asarray(np.histogram(np.asarray(z), z_edges)[0] / n_obj / np.diff(z_edges))
    ell = np.arange(3 * nside)
    cls = jnp.asarray(np.einsum("ij,l->ijl", np.eye(3) + 0.3 * np.eye(3, k=1) + 0.3 * np.eye(3, k=-1), 1 / (ell + 3.0) ** 2))
    flux_cut = 10 ** (-0.4 * (23.5 - 22.5))
    cut = lambda m: jax.nn.sigmoid((m["flux"][..., 0] - flux_cut) / (0.1 * flux_cut))

    lat_4 = jax.random.normal(jax.random.key(0), (4, n_obj, 1), dtype=mag.dtype)

    def spectrum(dm):
        _, nz = selection.selection_function(
            cut, {"mag": mag}, z, lat_4, z_edges=jnp.asarray(z_edges),
            conditions={"depth": depth_map + dm}, batch_size=64,
        )
        vis = selection.shell_visibility(nz, nz_parent, z_edges, shells)
        w, c = selection.overdensity_weights(vis, jnp.ones(npix))
        return selection.expected_cls(cls, w, lmax=lmax, offset_a=c)[4]

    dm = jnp.asarray(0.1)
    fd = (float(spectrum(dm + 1e-5)) - float(spectrum(dm - 1e-5))) / 2e-5
    assert np.isclose(float(jax.grad(spectrum)(dm)), fd, rtol=1e-5)


def _coupling_spin2(win_cl: np.ndarray, lmax: int, l_in: int, kind: str) -> np.ndarray:
    """Brute-force spin-2 (EE->EE, EE->BB) and spin-0x2 (TE->TE) coupling matrices from Wigner 3j symbols."""
    m = np.zeros((lmax + 1, l_in + 1))
    lw = win_cl.size - 1
    for l1 in range(2, lmax + 1):
        for l2 in range(2, l_in + 1):
            lmin, w22 = ducc0.misc.wigner3j_int(l2, l1, 2, -2)  # (L l2 l1; 0 2 -2) over L
            ls = lmin + np.arange(w22.size)
            ok = ls <= lw
            ls, w22 = ls[ok], w22[ok]
            parity = (-1.0) ** (l1 + l2 + ls)
            if kind == "TE":
                lmin0, w00 = ducc0.misc.wigner3j_int(l2, l1, 0, 0)
                w00 = np.interp(ls, lmin0 + np.arange(w00.size), w00, left=0, right=0) * (ls >= lmin0)
                m[l1, l2] = (2 * l2 + 1) / (4 * math.pi) * np.sum((2 * ls + 1) * win_cl[ls] * w00 * w22 * (1 + parity) / 2)
            else:
                sign = 1.0 if kind == "EE" else -1.0
                m[l1, l2] = (2 * l2 + 1) / (8 * math.pi) * np.sum((2 * ls + 1) * win_cl[ls] * w22**2 * (1 + sign * parity))
    return m


def test_expected_cls_spin2_matches_wigner_coupling():
    nside, lmax, l_in = 16, 30, 40
    npix = 12 * nside**2
    rng = np.random.default_rng(7)
    ell = np.arange(l_in + 1)
    cl = np.where(ell >= 2, 1.0 / (ell + 5.0) ** 1.5, 0.0)
    vec = np.asarray(ducc0.healpix.Healpix_Base(nside, "RING").pix2vec(np.arange(npix)))
    window = 1.0 + 0.3 * vec[:, 2] + 0.2 * vec[:, 0] * vec[:, 1] + 0.05 * rng.normal(size=npix)
    lw = 3 * nside - 1
    win_cl = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(window), lw)))
    ee_bb = np.asarray(selection.expected_cls(cl[None, None], window[None], lmax=lmax, spins=(2, 2), window_lmax=lw))
    te = np.asarray(selection.expected_cls(cl[None, None], window[None], lmax=lmax, spins=(0, 2), window_lmax=lw))
    for got, kind in [(ee_bb[0], "EE"), (ee_bb[1], "BB"), (te, "TE")]:
        brute = _coupling_spin2(win_cl, lmax, l_in, kind) @ cl
        assert np.allclose(got[2:], brute[2:], rtol=1e-8, atol=1e-12 * np.abs(brute).max())
    # A uniform full-sky window returns the input E-mode spectrum and no B (to the HEALPix quadrature of a constant).
    full = np.asarray(selection.expected_cls(cl[None, None], np.ones((1, npix)), lmax=lmax, spins=(2, 2), window_lmax=lw))
    assert np.allclose(full[0, 2:], cl[2 : lmax + 1], rtol=1e-4) and np.all(np.abs(full[1]) < 1e-4 * cl.max())


def test_noise_from_maps_absolute_relative_and_gradients():
    from narcissus.galaxies import population as pop

    depth = jnp.array([[24.0, 23.5, 23.0], [23.5, 23.0, 22.5]])
    psf_fwhm = jnp.array([0.70, 1.00])
    ebv = jnp.array([0.02, 0.10])
    r_ext = jnp.array([4.2, 2.3, 1.3])

    # Absolute depth mode matches selection.flux_error exactly
    noise_abs, trans = selection.noise_from_maps(
        depth, snr=5.0, psf_fwhm=psf_fwhm, ebv=ebv, extinction_coeffs=r_ext
    )
    assert np.allclose(noise_abs.sky_noise, selection.flux_error(depth, snr=5.0), rtol=1e-14)
    assert np.allclose(noise_abs.psf_hlr, 0.5 * psf_fwhm, rtol=1e-14)
    assert np.allclose(trans, 10.0 ** (-0.4 * ebv[:, None] * r_ext[None, :]), rtol=1e-14)
    assert float(noise_abs.depth_scatter) == 0.0 and float(noise_abs.psf_scatter) == 0.0

    # Matches observe_fluxes for point sources (aperture = inf, poisson_scale = 0)
    n_mc = 100_000
    d_mc = jnp.broadcast_to(depth[0], (n_mc, 3))
    e_mc = jnp.full((n_mc,), 0.05)
    noise_mc, trans_mc = selection.noise_from_maps(
        d_mc, snr=5.0, psf_fwhm=jnp.full((n_mc,), 0.8), ebv=e_mc, extinction_coeffs=r_ext
    )
    flux_true = jnp.full((n_mc, 3), 10.0)
    obs = pop.observe(flux_true * trans_mc, jnp.zeros(n_mc), jax.random.key(0), noise_mc, detection_band=1)
    assert np.allclose(np.mean(obs.flux, axis=0), 10.0 * np.asarray(trans_mc[0]), rtol=5e-3)
    assert np.allclose(np.std(obs.flux, axis=0), np.asarray(selection.flux_error(depth[0], snr=5.0)), rtol=1e-2)

    # Relative depth mode scales base_noise.sky_noise by 10^(-0.4 * (depth - depth_ref))
    base = pop.NoiseModel(
        sky_noise=jnp.array([0.04, 0.02, 0.05]),
        aperture=jnp.array([2.0, 1e3, 2.0]),
        poisson_scale=jnp.zeros(3),
        depth_scatter=jnp.full(3, 0.2),
        psf_hlr=jnp.asarray(0.35),
        psf_scatter=jnp.asarray(0.05),
        radius_scale=jnp.asarray(1.0),
        radius_noise=jnp.asarray(0.0),
    )
    depth_ref = depth[0]
    noise_rel, trans_none = selection.noise_from_maps(depth, base_noise=base, depth_ref=depth_ref)
    assert np.allclose(noise_rel.sky_noise[0], base.sky_noise, rtol=1e-14)
    assert np.allclose(noise_rel.sky_noise[1] / noise_rel.sky_noise[0], 10.0 ** (0.4 * 0.5), rtol=1e-12)
    assert np.allclose(noise_rel.aperture, base.aperture)
    assert np.allclose(trans_none, 1.0)

    # Differentiable wrt depth, psf_fwhm and ebv
    def scalar_out(x):
        n_m, t_m = selection.noise_from_maps(
            depth + x[0], psf_fwhm=psf_fwhm + x[1], ebv=ebv + x[2], extinction_coeffs=r_ext
        )
        return jnp.sum(n_m.sky_noise**2) + jnp.sum(n_m.psf_hlr**2) + jnp.sum(t_m**2)

    x0 = jnp.zeros(3)
    assert np.allclose(jax.grad(scalar_out)(x0), _fd(scalar_out, x0), rtol=1e-6)


def test_magnification_response_analytic_fd_and_size_coupling():
    from narcissus.galaxies import population as pop

    # 1. Exact closed-form Gaussian-noise flux-cut closure:
    #    E[N(kappa)] = sum_i Phi((mu(kappa) F_i - F_cut) / sigma)
    #    dE[N]/dkappa |_0 = sum_i (2 F_i / sigma) phi((F_i - F_cut) / sigma)
    rng = np.random.default_rng(42)
    n_obj = 4000
    alpha_true = 1.6
    # Pareto flux draws F >= 0.5 with p(F) ~ F^(-(alpha + 1))
    u = rng.uniform(size=n_obj)
    flux = jnp.asarray((0.5 * (1.0 - u) ** (-1.0 / alpha_true))[:, None], dtype=jnp.float64)
    sigma = 0.25
    f_cut = 1.5
    tau = 0.02

    def obs_gauss(c, cond, latents):
        return {"flux": c["flux"] + cond["sigma"] * latents}

    soft_cut = lambda m: jax.nn.sigmoid((m["flux"][:, 0] - f_cut) / tau)
    hard_cut = lambda m: (m["flux"][:, 0] > f_cut).astype(m["flux"].dtype)
    lat_64 = jax.random.normal(jax.random.key(0), (64, n_obj, 1), dtype=jnp.float64)
    c_flux = {"flux": flux}
    cond_sigma = {"sigma": sigma}

    res_ad = selection.magnification_response(
        soft_cut, obs_gauss, c_flux, cond_sigma, lat_64, average_draws=True
    )
    res_fd_soft = selection.magnification_response(
        soft_cut, obs_gauss, c_flux, cond_sigma, lat_64, average_draws=True, dkappa=1e-5
    )
    res_fd_hard = selection.magnification_response(
        hard_cut, obs_gauss, c_flux, cond_sigma, lat_64, average_draws=True, dkappa=0.01
    )

    # Exact AD agrees with smooth FD on same draws to < 1e-6
    assert np.isclose(float(res_ad.dlnN_dkappa), float(res_fd_soft.dlnN_dkappa), rtol=1e-6)
    assert np.isclose(float(res_ad.alpha), 0.5 * float(res_ad.dlnN_dkappa))
    assert np.isclose(float(res_ad.s), 0.2 * float(res_ad.dlnN_dkappa))
    assert np.isclose(float(res_ad.c_mag), float(res_ad.dlnN_dkappa) - 2.0)

    # Analytic Gaussian integral over the exact same sample
    z_arg = (np.asarray(flux[:, 0]) - f_cut) / sigma
    n_exact = float(np.sum(ndtr(z_arg)))
    dn_exact = float(np.sum((2.0 * np.asarray(flux[:, 0]) / sigma) * np.exp(-0.5 * z_arg**2) / math.sqrt(2.0 * math.pi)))
    alpha_exact = 0.5 * dn_exact / n_exact
    assert np.isclose(float(res_ad.alpha), alpha_exact, rtol=0.03)
    assert np.isclose(float(res_fd_hard.alpha), alpha_exact, rtol=0.04)

    # 2. Multi-bin (N, K) output, weights, GAaP aperture size magnification, and outer gradient
    hlr = jnp.asarray(rng.lognormal(math.log(0.45), 0.4, size=n_obj), dtype=jnp.float64)
    flux_2b = jnp.concatenate([flux, 0.8 * flux], axis=1)
    noise = pop.NoiseModel(
        sky_noise=jnp.array([0.08, 0.08]),
        aperture=jnp.array([0.8, 0.8]),
        poisson_scale=jnp.zeros(2),
        depth_scatter=jnp.zeros(2),
        psf_hlr=jnp.asarray(0.35),
        psf_scatter=jnp.asarray(0.0),
        radius_scale=jnp.asarray(1.0),
        radius_noise=jnp.asarray(0.0),
    )

    def obs_pop(c, cond, latents):
        # pop.observe still takes a PRNG key; pass a fixed key in cond or latents for external adapter parity.
        obs = pop.observe(c["flux"], c["size"], cond["key"], cond["noise"], detection_band=0)
        return {"flux": obs.flux, "flux_err": obs.flux_err, "radius": obs.radius}

    cut_2bin = lambda o: jnp.stack(
        [
            jax.nn.sigmoid((o["flux"][:, 0] - 1.2) / 0.05),
            jax.nn.sigmoid((o["flux"][:, 1] - 1.8) / 0.05),
        ],
        axis=1,
    )
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=n_obj), dtype=jnp.float64)
    c_2b = {"flux": flux_2b, "size": hlr}
    cond_pop = {"noise": noise, "key": jax.random.key(3)}
    r_full = selection.magnification_response(
        cut_2bin, obs_pop, c_2b, cond_pop, {}, weights=w, include_size=True
    )
    r_flux = selection.magnification_response(
        cut_2bin, obs_pop, c_2b, cond_pop, {}, weights=w, include_size=False
    )
    assert r_full.alpha.shape == (2,)
    # Larger magnified sizes lose more flux outside a finite GAaP aperture -> smaller alpha
    assert np.all(np.asarray(r_full.alpha) < np.asarray(r_flux.alpha) - 0.02)

    # Outer differentiability of magnification_response wrt threshold
    c_sub = {"flux": flux_2b[:200], "size": hlr[:200]}
    cond_sub = {"noise": noise, "key": jax.random.key(4)}

    def alpha_of_thresh(th):
        c_fn = lambda o: jax.nn.sigmoid((o["flux"][:, 0] - th) / 0.08)
        return selection.magnification_response(c_fn, obs_pop, c_sub, cond_sub, {}).alpha

    th0 = jnp.asarray(1.5)
    assert np.isclose(float(jax.grad(alpha_of_thresh)(th0)), float(_fd(alpha_of_thresh, th0, eps=1e-5)), rtol=1e-5)



def test_additive_map_of_one_field_leaves_the_cross_spectrum():
    rng = np.random.default_rng(0)
    wa, wb, offset = jnp.asarray(rng.uniform(0.0, 1.0, (3, 1, 12 * 8**2)))
    cl = jnp.asarray(1.0 / (1.0 + np.arange(17.0)))[None, None]
    plain = selection.expected_cls(cl, wa, wb, lmax=12)
    for kw in (dict(offset_a=offset[0]), dict(offset_b=offset[0])):
        np.testing.assert_array_equal(selection.expected_cls(cl, wa, wb, lmax=12, **kw), plain)
