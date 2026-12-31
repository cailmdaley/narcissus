"""End-to-end and property tests for `narcissus.recipes` (`cmb_lensing`, `shear`, and `threextwopt`)."""

from __future__ import annotations

import math

import ducc0
import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import numpyro.distributions as dist
import pytest
from scipy.stats import chi2 as chi2_dist

from narcissus.cosmology import spectra, theory
from narcissus.fields import alignments, lensing, lognormal, sht
from narcissus.galaxies import catalog, clustering
from narcissus.observe import analytic, emulated, selection, transfer
from narcissus.recipes import cmb_lensing, shear, threextwopt

pytestmark = pytest.mark.decision("spin2_convention")

jax.config.update("jax_enable_x64", True)

_COSMO_FIXED = dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06)


# ---------------------------------------------------------------------------
# Shared test builders (small enough for a laptop CPU)
# ---------------------------------------------------------------------------


def _smooth_mask(nside: int, dec_cut_deg: float = -20.0, width_deg: float = 15.0) -> np.ndarray:
    """Smooth apodized footprint mask on HEALPix RING pixels."""
    hpx = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = hpx.pix2ang(np.arange(sht.nside2npix(nside)))
    dec = 90.0 - np.degrees(ang[:, 0])
    t = np.clip((dec - dec_cut_deg) / width_deg, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


def _cmb_cond(
    *,
    nside: int = 16,
    lmax: int = 24,
    n_shells: int = 4,
    noise_sigma: float = 0.02,
    mask: np.ndarray | None = None,
    ell_edges: np.ndarray | None = None,
) -> dict:
    zb = np.linspace(0.0, 2.0, n_shells + 2)
    shells = theory.linear_windows(zb)
    if mask is None:
        mask = _smooth_mask(nside)
    if ell_edges is None:
        ell_edges = np.linspace(2, lmax + 1, 4, dtype=np.int64)
    return {
        "shells": shells,
        "nside": nside,
        "lmax": lmax,
        "mask": jnp.asarray(mask, dtype=jnp.float64),
        "noise_sigma": noise_sigma,
        "ell_edges": ell_edges,
        "cosmo_fixed": _COSMO_FIXED,
        "priors": {
            "omega_m": dist.Normal(0.315, 0.05),
            "sigma_8": dist.Normal(0.811, 0.08),
        },
    }


def _shear_cond(
    *,
    nside: int = 16,
    lmax: int = 24,
    n_shells: int = 5,
    n_bins: int = 2,
    sigma_e: float = 0.25,
    sigma_meas: float = 0.02,
    response: float = 0.85,
    full_sky: bool = False,
    ell_edges: np.ndarray | None = None,
) -> dict:
    cosmo_fid = theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, **_COSMO_FIXED)
    zb = theory.distance_grid(cosmo_fid, 0.0, 1.8, num=n_shells + 1)
    shells = theory.linear_windows(zb)
    z_nz = np.linspace(0.02, 1.75, 120)
    centers = np.linspace(0.55, 1.05, n_bins)
    nz = np.stack([np.exp(-0.5 * ((z_nz - z0) / 0.16) ** 2) for z0 in centers], axis=0)

    npix = sht.nside2npix(nside)
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))
    dec_pix = 90.0 - np.degrees(ang[:, 0])
    ra_pix = np.degrees(ang[:, 1])
    sel_pix = np.arange(npix) if full_sky else np.flatnonzero(dec_pix > -25.0)

    ra = np.concatenate([ra_pix[sel_pix] for _ in range(n_bins)])
    dec = np.concatenate([dec_pix[sel_pix] for _ in range(n_bins)])
    tomo_bin = np.concatenate([np.full(sel_pix.size, b, dtype=np.int64) for b in range(n_bins)])
    if ell_edges is None:
        ell_edges = np.linspace(2, lmax + 1, 4, dtype=np.int64)
    return {
        "shells": shells,
        "z_nz": z_nz,
        "nz": nz,
        "nside": nside,
        "lmax": lmax,
        "ra": ra,
        "dec": dec,
        "tomo_bin": tomo_bin,
        "weight": np.ones(ra.size, dtype=np.float64),
        "ell_edges": ell_edges,
        "sigma_e": sigma_e,
        "sigma_meas": sigma_meas,
        "response": response,
        "observe": analytic.observe,
        "draw_observe_latents": analytic.draw_latents,
        "cosmo_fixed": _COSMO_FIXED,
        "priors": {
            "omega_m": dist.Normal(0.315, 0.05),
            "sigma_8": dist.Normal(0.811, 0.05),
            "a_ia": dist.Normal(0.0, 2.0),
            "m": dist.Normal(jnp.zeros(n_bins), 0.02),
            "dz": dist.Normal(jnp.zeros(n_bins), 0.02),
        },
    }


def _fit_synthetic_transfer_model(seed: int = 0) -> transfer.TransferModel:
    """Fit a small `TransferModel` (detection, shapes, response) on synthetic data."""
    rng = np.random.default_rng(seed)
    n = 512
    inputs = {
        "mag": jnp.asarray(rng.uniform(20.0, 25.0, n)),
        "hlr": jnp.asarray(rng.uniform(0.2, 1.2, n)),
        "depth": jnp.asarray(rng.uniform(24.0, 25.0, n)),
    }
    logit = -2.0 * (np.asarray(inputs["mag"]) - 23.5) + 0.5 * (np.asarray(inputs["depth"]) - 24.5)
    detected = jnp.asarray((rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float64))
    det = transfer.fit_detection(inputs, detected, key=jax.random.key(seed), hidden=(16,), steps=60, batch_size=256)

    e_int = jnp.asarray(rng.normal(0.0, 0.25, (n, 2)))
    e_psf = jnp.broadcast_to(jnp.array([0.01, -0.01]), (n, 2))
    e_obs = 0.85 * e_int + 0.02 * e_psf + jnp.asarray(rng.normal(0.0, 0.02, (n, 2)))
    shapes = transfer.fit_shapes(inputs, e_int, e_psf, e_obs, key=jax.random.key(seed + 1), hidden=(16,), steps=60, batch_size=256)

    step = 0.02
    e_plus = e_obs + 0.85 * jnp.array([step, 0.0])
    e_minus = e_obs - 0.85 * jnp.array([step, 0.0])
    resp = transfer.fit_shear_response(inputs, e_plus, e_minus, step=step, key=jax.random.key(seed + 2), hidden=(16,), steps=60, batch_size=256)
    return transfer.TransferModel(detection=det, measurement=None, shapes=shapes, response=resp)


# ---------------------------------------------------------------------------
# 1. jax.eval_shape of the full trace + analytic/emulated observer parity
# ---------------------------------------------------------------------------


def test_cmb_lensing_eval_shape():
    cond = _cmb_cond(nside=16, lmax=24, n_shells=4)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
    latents = cmb_lensing.draw_latents(jax.random.key(0), cond)

    shapes = jax.eval_shape(lambda th, z: cmb_lensing.simulate(th, z, cond), theta, latents)
    npix = sht.nside2npix(16)
    assert set(shapes) == {"f", "f_hat", "d"}
    assert shapes["f"]["delta"].shape == (4, npix)
    assert shapes["f"]["kappa"].shape == (npix,)
    assert shapes["f_hat"].shape == (npix,)
    assert shapes["d"].shape == (3,)

    lp_shape = jax.eval_shape(
        lambda th, z, d: cmb_lensing.log_density(th, z, d, cond),
        theta,
        latents,
        jnp.zeros(npix, dtype=jnp.float64),
    )
    assert lp_shape.shape == ()


def test_shear_eval_shape_analytic_and_emulated_observers():
    cond_analytic = _shear_cond(nside=8, lmax=10, n_shells=4, n_bins=2)
    n_gal = cond_analytic["ra"].size
    model = _fit_synthetic_transfer_model(seed=0)
    cond_emulated = {
        **cond_analytic,
        "observe": emulated.observe,
        "draw_observe_latents": emulated.draw_latents,
        "transfer": model,
        "mag": np.full(n_gal, 22.5),
        "hlr": np.full(n_gal, 0.5),
        "depth": np.full(n_gal, 24.5),
        "e_psf": np.array([0.01, -0.01]),
    }
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.5),
        "m": jnp.asarray([0.01, -0.02]),
        "dz": jnp.asarray([0.01, -0.01]),
    }
    lat_a = shear.draw_latents(jax.random.key(1), cond_analytic)
    lat_e = shear.draw_latents(jax.random.key(1), cond_emulated)

    shapes_a = jax.eval_shape(lambda th, z: shear.simulate(th, z, cond_analytic), theta, lat_a)
    shapes_e = jax.eval_shape(lambda th, z: shear.simulate(th, z, cond_emulated), theta, lat_e)
    assert shapes_a == shapes_e

    npix = sht.nside2npix(8)
    assert set(shapes_a) == {"f", "c", "c_hat", "f_hat", "d"}
    assert set(shapes_a["c"]) == {"ra", "dec", "e_int", "gamma", "e", "kappa", "weight", "tomo_bin"}
    assert set(shapes_a["c_hat"]) == {"ra", "dec", "p_det", "weight", "e"}
    assert shapes_a["c"]["e_int"].shape == (n_gal, 2)
    assert shapes_a["c"]["gamma"].shape == (n_gal, 2)
    assert shapes_a["c"]["e"].shape == (n_gal, 2)
    assert shapes_a["c_hat"]["e"].shape == (n_gal, 2)
    assert shapes_a["f_hat"].shape == (2, 2, npix)
    assert shapes_a["d"].shape == (3, 3)

    # Both observers execute end-to-end under jit and differentiate cleanly w.r.t. sigma_8
    for cond_i, lat_i in ((cond_analytic, lat_a), (cond_emulated, lat_e)):
        trace = jax.jit(lambda th, z, c=cond_i: shear.simulate(th, z, c))(theta, lat_i)
        assert bool(jnp.all(jnp.isfinite(trace["d"])))
        g_s8 = jax.grad(lambda s8, c=cond_i, z=lat_i: jnp.sum(shear.simulate({**theta, "sigma_8": s8}, z, c)["d"]))(
            theta["sigma_8"]
        )
        assert bool(jnp.isfinite(g_s8)) and float(g_s8) != 0.0


# ---------------------------------------------------------------------------
# 2. check_grads of d and log_density w.r.t. theta and latents
# ---------------------------------------------------------------------------


def test_cmb_lensing_check_grads():
    cond = _cmb_cond(nside=8, lmax=10, n_shells=3, noise_sigma=0.02)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
    latents = cmb_lensing.draw_latents(jax.random.key(2), cond)
    data = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond)["f_hat"])(theta, latents)

    check_grads(
        jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond)["d"]),
        (theta, latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-6,
    )
    field_latents = {"matter": latents["matter"], "tail": latents["tail"]}
    check_grads(
        jax.jit(lambda th, z: cmb_lensing.log_density(th, z, data, cond)),
        (theta, field_latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-5,
    )


def test_shear_check_grads():
    cond = _shear_cond(nside=8, lmax=10, n_shells=3, n_bins=2, sigma_e=0.2, sigma_meas=0.02)
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.6),
        "m": jnp.asarray([0.02, -0.01]),
        "dz": jnp.asarray([0.01, -0.015]),
    }
    latents = shear.draw_latents(jax.random.key(3), cond)
    data = jax.jit(lambda th, z: shear.simulate(th, z, cond)["f_hat"])(theta, latents)

    check_grads(
        jax.jit(lambda th, z: shear.simulate(th, z, cond)["d"]),
        (theta, latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-6,
    )
    check_grads(
        jax.jit(lambda th, z: shear.log_density(th, {"matter": z}, data, cond)),
        (theta, latents["matter"]),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 3. jax.linear_transpose adjoint identity on the linear forward maps
# ---------------------------------------------------------------------------


def test_cmb_lensing_linear_transpose_adjoint():
    nside, lmax, n_shells = 16, 20, 4
    cond = _cmb_cond(nside=nside, lmax=lmax, n_shells=n_shells)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    shells = cond["shells"]
    shell_cls = theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power)
    mask = jnp.asarray(cond["mask"], dtype=jnp.float64)

    # Linear map from Gaussian matter latents through Born CMB lensing to masked map
    @jax.jit
    def forward_matter(z_matter):
        alms = lognormal.correlate_latents(shell_cls, z_matter, lmax=lmax)
        delta = jnp.stack([sht.alm2map(alms[i], nside, lmax=lmax, spin=0) for i in range(n_shells)], axis=0)
        return mask * lensing.born_cmb_lensing(cosmo, shells, delta, lmax=lmax)

    latents = cmb_lensing.draw_latents(jax.random.key(4), cond)
    x = latents["matter"]
    y = jax.random.normal(jax.random.key(5), (sht.nside2npix(nside),), dtype=jnp.float64)
    ax = forward_matter(x)
    (aty,) = jax.linear_transpose(forward_matter, x)(y)
    np.testing.assert_allclose(float(jnp.vdot(ax, y)), float(jnp.vdot(x, aty)), rtol=1e-12, atol=1e-14)


def test_shear_linear_transpose_adjoint():
    nside, lmax, n_shells, n_bins = 8, 12, 3, 2
    cond = _shear_cond(nside=nside, lmax=lmax, n_shells=n_shells, n_bins=n_bins, sigma_e=0.0, sigma_meas=0.0)
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.7),
        "m": jnp.asarray([0.02, -0.03]),
        "dz": jnp.asarray([0.0, 0.0]),
    }
    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    shells = cond["shells"]
    shell_cls = theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power)
    z_nz = jnp.asarray(cond["z_nz"], dtype=jnp.float64)
    nz = jnp.asarray(cond["nz"], dtype=jnp.float64)
    z_eff = jnp.asarray([s.zeff for s in shells], dtype=jnp.float64)
    p_bs = theory.partition_nz(np.asarray(cond["z_nz"]), nz, shells, method="restrict", normalize=True).T
    f_ia = alignments.nla_amplitude(cosmo, z_eff, a_ia=theta["a_ia"])
    n_gal = cond["ra"].size
    zeros_gal = jnp.zeros(n_gal, dtype=jnp.float64)
    zero_obs = {"z_shape": jnp.zeros((n_gal, 2), dtype=jnp.float64)}
    tomo_bin = np.asarray(cond["tomo_bin"], dtype=np.int64)

    @jax.jit
    def forward_matter(z_matter):
        alms = lognormal.correlate_latents(shell_cls, z_matter, lmax=lmax)
        delta = jnp.stack([sht.alm2map(alms[i], nside, lmax=lmax, spin=0) for i in range(n_shells)], axis=0)
        kappa = lensing.born_tomographic_convergence(cosmo, shells, delta, z_nz, nz)
        kappa_ia = alignments.intrinsic_convergence(delta, f_ia, weights=p_bs)
        kappa_alm = jnp.stack([lensing.kappa_to_alm(k, lmax=lmax, niter=1, weights="uniform") for k in kappa], axis=0)
        shear_alm = jnp.stack([lensing.kappa_alm_to_shear_alm(a, lmax=lmax) for a in kappa_alm], axis=0)
        ia_alm = jnp.stack([lensing.kappa_to_shear_alm(k, lmax=lmax, niter=1, weights="uniform") for k in kappa_ia], axis=0)
        gamma_ia = alignments.intrinsic_shear_at(cond["ra"], cond["dec"], ia_alm, index=tomo_bin)
        c = catalog.paint_sources(
            cond["ra"], cond["dec"], zeros_gal, weight=cond["weight"], kappa_alm=kappa_alm,
            shear_alm=shear_alm, tomo_bin=tomo_bin, rotation_angle=zeros_gal,
            intrinsic_shear=gamma_ia, reduced_shear=False, composition="linear",
            spin2="IAU", lmax=lmax,
        ).as_dict()
        c_hat = analytic.observe(c, {**cond, "m": theta["m"]}, zero_obs)
        f_hat, _ = catalog.weighted_shear_maps(
            cond["ra"], cond["dec"], c_hat["e"], c_hat["weight"], cond["tomo_bin"],
            nside, n_bins, response=cond["response"], spin2="IAU",
        )
        return f_hat

    x = shear.draw_latents(jax.random.key(6), cond)["matter"]
    y = jax.random.normal(jax.random.key(7), (n_bins, 2, sht.nside2npix(nside)), dtype=jnp.float64)
    ax = forward_matter(x)
    (aty,) = jax.linear_transpose(forward_matter, x)(y)
    np.testing.assert_allclose(float(jnp.vdot(ax, y)), float(jnp.vdot(x, aty)), rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 4. Ensemble mean of d against cosmology.spectra + observe.selection.expected_cls
# ---------------------------------------------------------------------------


def test_cmb_lensing_ensemble_mean_vs_theory():
    nside, lmax = 32, 48
    mask = _smooth_mask(nside, dec_cut_deg=-25.0, width_deg=20.0)
    noise_sigma = 0.015
    ell_edges = np.array([4, 12, 20, 30, 40, 48], dtype=np.int64)
    cond = _cmb_cond(nside=nside, lmax=lmax, n_shells=6, noise_sigma=noise_sigma, mask=mask, ell_edges=ell_edges)
    theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}

    sim_jit = jax.jit(lambda z: cmb_lensing.simulate(theta, z, cond)["d"])
    n_sims = 64
    keys = jax.random.split(jax.random.key(10), n_sims)
    draws = np.stack([np.asarray(sim_jit(cmb_lensing.draw_latents(k, cond))) for k in keys])

    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    cl_th = np.asarray(
        spectra.angular_cls(
            cosmo,
            [spectra.CMBLensing()],
            np.arange(lmax + 1),
            theory.nonlinear_matter_power,
            pk_lin_fn=theory.linear_matter_power,
        )[0, 0]
    )
    cl_coupled = np.asarray(
        selection.expected_cls(cl_th[None, None, :], mask[None, :], mask[None, :], lmax=lmax, spins=(0, 0))
    )
    npix = sht.nside2npix(nside)
    noise_cl = (4.0 * math.pi / npix**2) * float(np.sum((mask * noise_sigma) ** 2))
    d_theory = spectra.bandpower_windows(ell_edges, lmax) @ (cl_coupled + noise_cl)

    mean = draws.mean(axis=0)
    cov_mean = np.cov(draws, rowvar=False) / n_sims
    diff = mean - d_theory
    dof = d_theory.size
    hartlap = (n_sims - dof - 2) / (n_sims - 1)
    chi2 = float(hartlap * (diff @ np.linalg.solve(cov_mean, diff)))
    pte = float(chi2_dist.sf(chi2, dof))
    assert pte > 0.05, f"CMB lensing chi2={chi2:.2f}/{dof} (PTE={pte:.3f}), mean/th={mean / d_theory}"


def test_shear_ensemble_mean_vs_theory():
    nside, lmax, n_bins = 32, 40, 2
    ell_edges = np.array([4, 12, 20, 28, 36], dtype=np.int64)
    cond = _shear_cond(
        nside=nside,
        lmax=lmax,
        n_shells=24,
        n_bins=n_bins,
        sigma_e=0.005,
        sigma_meas=0.001,
        response=0.85,
        full_sky=False,
        ell_edges=ell_edges,
    )
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.8),
        "m": jnp.asarray([0.03, -0.02]),
        "dz": jnp.asarray([0.02, -0.015]),
    }

    sim_jit = jax.jit(lambda z: shear.simulate(theta, z, cond)["d"])
    n_sims = 96
    keys = jax.random.split(jax.random.key(12), n_sims)
    draws = np.stack([np.asarray(sim_jit(shear.draw_latents(k, cond))) for k in keys])

    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    nz_shifted = spectra.shift_stretch_nz(jnp.asarray(cond["z_nz"]), jnp.asarray(cond["nz"]), shift=theta["dz"])
    cl_th = np.asarray(
        spectra.angular_cls(
            cosmo,
            [spectra.WeakLensing(z=jnp.asarray(cond["z_nz"]), nz=nz_shifted, a1=theta["a_ia"])],
            np.arange(lmax + 1),
            theory.nonlinear_matter_power,
            pk_lin_fn=theory.linear_matter_power,
        )
    )

    m_np = np.asarray(theta["m"])
    npix = sht.nside2npix(nside)
    pix = catalog._ang2pix_ring(cond["ra"], cond["dec"], nside)
    tomo_bin = np.asarray(cond["tomo_bin"])
    bp_win = spectra.bandpower_windows(ell_edges, lmax)

    masks, noise_cls = [], []
    for b in range(n_bins):
        w_map = np.bincount(pix[tomo_bin == b], minlength=npix).astype(np.float64)
        w_mean = w_map.sum() / npix
        masks.append(w_map / w_mean)
        gal_var = cond["sigma_e"] ** 2 + cond["sigma_meas"] ** 2
        v_pix = (w_map * gal_var) / (cond["response"] * w_mean) ** 2
        noise_cls.append((4.0 * math.pi / npix**2) * float(np.sum(v_pix)))

    d_theory_rows = []
    for a in range(n_bins):
        for b in range(a, n_bins):
            cl_ab = (1.0 + m_np[a]) * (1.0 + m_np[b]) * cl_th[a, b]
            coupled = np.asarray(
                selection.expected_cls(
                    cl_ab[None, None, :], masks[a][None, :], masks[b][None, :],
                    lmax=lmax, spins=(2, 2), window_lmax=2 * lmax,
                )
            )[0]
            if a == b:
                coupled = coupled + noise_cls[a]
            d_theory_rows.append(bp_win @ coupled)
    d_theory = np.stack(d_theory_rows, axis=0)

    mean_flat = draws.mean(axis=0).ravel()
    th_flat = d_theory.ravel()
    draws_flat = draws.reshape(n_sims, -1)
    cov_mean = np.cov(draws_flat, rowvar=False) / n_sims
    diff = mean_flat - th_flat
    dof = th_flat.size
    hartlap = (n_sims - dof - 2) / (n_sims - 1)
    chi2 = float(hartlap * (diff @ np.linalg.solve(cov_mean, diff)))
    pte = float(chi2_dist.sf(chi2, dof))
    assert pte > 0.05, f"Shear chi2={chi2:.2f}/{dof} (PTE={pte:.3f}), mean/th={mean_flat / th_flat}"


# ---------------------------------------------------------------------------
# 5. Field-level posterior calibration / coverage via narcissus.inference.sample
# ---------------------------------------------------------------------------


def test_cmb_lensing_field_level_coverage():
    """Verify field-level posterior calibration across repeated prior draws with MCLMC."""
    pytest.importorskip("blackjax")
    from narcissus.inference import sample, unconstrain

    nside, lmax, n_shells = 8, 8, 2
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(sht.nside2npix(nside)))
    mask = (90.0 - np.degrees(ang[:, 0]) > -20.0).astype(np.float64)
    prior_std = 0.08
    cond = _cmb_cond(
        nside=nside,
        lmax=lmax,
        n_shells=n_shells,
        noise_sigma=0.0015,
        mask=mask,
        ell_edges=np.array([2, 5, 9], dtype=np.int64),
    )
    sim_jit = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond)["f_hat"])

    n_trials = 4
    in68 = 0
    in95 = 0
    z_scores = []
    for trial in range(n_trials):
        k_s8, k_lat, k_samp = jax.random.split(jax.random.key(100 + trial), 3)
        s8_true = float(np.clip(0.811 + prior_std * float(jax.random.normal(k_s8)), 0.45, 1.25))
        th_true = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(s8_true)}
        z_true = cmb_lensing.draw_latents(k_lat, cond)
        data = sim_jit(th_true, z_true)

        def log_post(q, d=data):
            return cmb_lensing.log_density(
                {"omega_m": jnp.asarray(0.315), "sigma_8": q["sigma_8"]},
                {"matter": q["matter"], "tail": q["tail"]},
                d,
                cond,
            )

        example = {
            "sigma_8": jnp.asarray(0.811),
            "matter": jnp.zeros_like(z_true["matter"]),
            "tail": jnp.zeros_like(z_true["tail"]),
        }
        log_p_u, to_params, to_u = unconstrain(log_post, {"sigma_8": (0.4, 1.3)}, example)
        u0 = to_u(example)

        samps, diag = sample(
            log_p_u,
            u0,
            k_samp,
            method="mclmc",
            num_warmup=100,
            num_samples=200,
            num_chains=2,
            diagonal_preconditioning=False,
            desired_energy_var=1e-4,
        )
        assert float(diag["rhat"][0]) < 1.15, f"Trial {trial}: rhat={float(diag['rhat'][0]):.3f}"
        assert float(diag["ess"][0]) > 20.0, f"Trial {trial}: ess={float(diag['ess'][0]):.1f}"

        s8 = np.asarray(to_params(samps)["sigma_8"]).ravel()
        mean_s8, std_s8 = float(s8.mean()), float(s8.std(ddof=1))
        assert std_s8 < prior_std, f"Trial {trial}: posterior std {std_s8:.4f} did not tighten over prior {prior_std}"
        q025, q16, q84, q975 = np.quantile(s8, [0.025, 0.16, 0.84, 0.975])
        in68 += int(q16 <= s8_true <= q84)
        in95 += int(q025 <= s8_true <= q975)
        z_scores.append((s8_true - mean_s8) / std_s8)

    assert in68 >= 1, f"68% coverage too low: {in68}/{n_trials}, z={z_scores}"
    assert in95 >= 3, f"95% coverage too low: {in95}/{n_trials}, z={z_scores}"
    assert abs(float(np.mean(z_scores))) < 1.5, f"Biased mean z-score: {np.mean(z_scores):.3f}"


# ---------------------------------------------------------------------------
# 6. 3x2pt recipe (`narcissus.recipes.threextwopt`) and bias closure
# ---------------------------------------------------------------------------


def _threextwopt_cond(
    *,
    nside: int = 16,
    lmax: int = 24,
    n_shells: int = 5,
    n_lens: int = 2,
    n_src: int = 2,
    ngal_lens: float = 2.0,
    sigma_e: float = 0.25,
    sigma_meas: float = 0.02,
    response: float = 0.85,
    full_sky: bool = False,
    ell_edges: np.ndarray | None = None,
) -> dict:
    base = _shear_cond(
        nside=nside, lmax=lmax, n_shells=n_shells, n_bins=n_src,
        sigma_e=sigma_e, sigma_meas=sigma_meas, response=response,
        full_sky=full_sky, ell_edges=ell_edges,
    )
    z_lens = np.linspace(0.02, 1.6, 200)
    lens_centers = np.linspace(0.38, 0.68, n_lens)
    nz_lens = np.stack([np.exp(-0.5 * ((z_lens - z0) / 0.16) ** 2) for z0 in lens_centers], axis=0)
    lens_weight = np.ones(sht.nside2npix(nside), dtype=np.float64) if full_sky else _smooth_mask(nside, -25.0, 15.0)
    priors = {
        **base["priors"],
        "b1": dist.Normal(jnp.full(n_lens, 0.5), 1.0),
        "b2": dist.Normal(jnp.zeros(n_lens), 1.0),
        "bs": dist.Normal(jnp.zeros(n_lens), 1.0),
        "bnabla": dist.Normal(jnp.zeros(n_lens), 5.0),
        "dz_lens": dist.Normal(jnp.zeros(n_lens), 0.02),
    }
    return {
        **base,
        "z_lens": z_lens,
        "nz_lens": nz_lens,
        "ngal_lens": ngal_lens,
        "lens_weight": lens_weight,
        "priors": priors,
    }


def _threextwopt_theta(n_lens: int = 2, n_src: int = 2, *, nonlinear_bias: bool = True) -> dict:
    return {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.6),
        "m": jnp.linspace(0.02, -0.01, n_src),
        "dz": jnp.linspace(0.01, -0.015, n_src),
        "b1": jnp.linspace(0.5, 0.9, n_lens),
        "b2": jnp.linspace(0.25, -0.15, n_lens) if nonlinear_bias else jnp.zeros(n_lens),
        "bs": jnp.linspace(-0.12, 0.18, n_lens) if nonlinear_bias else jnp.zeros(n_lens),
        "bnabla": jnp.linspace(-0.8, 0.4, n_lens) if nonlinear_bias else jnp.zeros(n_lens),
        "dz_lens": jnp.linspace(0.01, -0.01, n_lens),
    }


def test_threextwopt_eval_shape_and_shear_parity():
    cond = _threextwopt_cond(nside=8, lmax=10, n_shells=4, n_lens=2, n_src=2)
    theta = _threextwopt_theta(2, 2)
    latents = threextwopt.draw_latents(jax.random.key(20), cond)
    npix = sht.nside2npix(8)
    n_gal = cond["ra"].size

    shapes = jax.eval_shape(lambda th, z: threextwopt.simulate(th, z, cond), theta, latents)
    assert set(shapes) == {"f", "c", "i", "i_hat", "c_hat", "f_hat", "d"}
    assert set(shapes["f"]) == {"delta", "kappa", "kappa_ia", "shear_alm", "delta_g", "basis"}
    assert set(shapes["f"]["basis"]) == {"1", "delta", "delta2", "s2", "nabla2delta"}
    assert shapes["f"]["delta_g"].shape == (2, npix)
    assert shapes["i"].shape == (2, npix)
    assert shapes["i_hat"].shape == (2, npix)
    assert shapes["c"]["e"].shape == (n_gal, 2)
    assert shapes["f_hat"]["lens"].shape == (2, npix)
    assert shapes["f_hat"]["shear"].shape == (2, 2, npix)
    assert shapes["d"]["gg"].shape == (3, 3)
    assert shapes["d"]["gs"].shape == (4, 3)
    assert shapes["d"]["ss"].shape == (3, 3)

    data = {"lens": jnp.zeros((2, npix)), "shear": jnp.zeros((2, 2, npix))}
    lp_shape = jax.eval_shape(lambda th, z, d: threextwopt.log_density(th, z, d, cond), theta, latents, data)
    assert lp_shape.shape == ()

    # Source bandpowers must match `shear.simulate` identically for the same latents
    tr_3x2 = jax.jit(lambda th, z: threextwopt.simulate(th, z, cond))(theta, latents)
    tr_sh = jax.jit(lambda th, z: shear.simulate(th, z, cond))(theta, latents)
    np.testing.assert_allclose(np.asarray(tr_3x2["d"]["ss"]), np.asarray(tr_sh["d"]), rtol=1e-12, atol=1e-15)


def test_threextwopt_check_grads():
    cond = _threextwopt_cond(nside=8, lmax=10, n_shells=3, n_lens=2, n_src=2, ngal_lens=1.0, sigma_e=0.2, sigma_meas=0.02)
    theta = _threextwopt_theta(2, 2, nonlinear_bias=True)
    latents = threextwopt.draw_latents(jax.random.key(21), cond)
    tr = jax.jit(lambda th, z: threextwopt.simulate(th, z, cond))(theta, latents)
    data = {"lens": tr["i_hat"], "shear": tr["f_hat"]["shear"]}

    check_grads(
        jax.jit(lambda th, z: threextwopt.simulate(th, z, cond)["d"]),
        (theta, latents),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-6,
    )
    check_grads(
        jax.jit(lambda th, z: threextwopt.log_density(th, {"matter": z}, data, cond)),
        (theta, latents["matter"]),
        order=1,
        modes=["fwd", "rev"],
        eps=1e-6,
        rtol=1e-4,
        atol=1e-5,
    )
    grads = jax.grad(lambda th: threextwopt.log_density(th, {"matter": latents["matter"]}, data, cond))(theta)
    for key in ("omega_m", "sigma_8", "b1", "b2", "bs", "bnabla", "dz_lens", "a_ia", "m", "dz"):
        assert bool(jnp.all(jnp.isfinite(grads[key]))), f"Non-finite grad for {key}"
        assert float(jnp.max(jnp.abs(grads[key]))) > 0.0, f"Zero grad for {key}"


def test_threextwopt_ensemble_mean_vs_theory():
    nside, lmax, n_lens, n_src = 32, 40, 2, 2
    ell_edges = np.array([4, 12, 20, 28, 36], dtype=np.int64)
    cond = _threextwopt_cond(
        nside=nside, lmax=lmax, n_shells=40, n_lens=n_lens, n_src=n_src,
        ngal_lens=2.0, sigma_e=0.005, sigma_meas=0.001, response=0.85,
        full_sky=False, ell_edges=ell_edges,
    )
    theta = _threextwopt_theta(n_lens, n_src, nonlinear_bias=False)

    sim_jit = jax.jit(lambda z: threextwopt.simulate(theta, z, cond)["d"])
    n_sims = 128
    keys = jax.random.split(jax.random.key(22), n_sims)
    draws = [jax.tree.map(np.asarray, sim_jit(threextwopt.draw_latents(k, cond))) for k in keys]
    d_gg = np.stack([d["gg"] for d in draws])
    d_gs = np.stack([d["gs"] for d in draws])
    d_ss = np.stack([d["ss"] for d in draws])

    cosmo = theory.cosmology_from_theta(theta, cond["cosmo_fixed"])
    nz_lens = spectra.shift_stretch_nz(jnp.asarray(cond["z_lens"]), jnp.asarray(cond["nz_lens"]), shift=theta["dz_lens"])
    nz_src = spectra.shift_stretch_nz(jnp.asarray(cond["z_nz"]), jnp.asarray(cond["nz"]), shift=theta["dz"])
    cl_all = np.asarray(
        spectra.angular_cls(
            cosmo,
            [
                spectra.NumberCounts(z=jnp.asarray(cond["z_lens"]), nz=nz_lens, bias=1.0 + theta["b1"]),
                spectra.WeakLensing(z=jnp.asarray(cond["z_nz"]), nz=nz_src, a1=theta["a_ia"]),
            ],
            np.arange(lmax + 1),
            theory.nonlinear_matter_power,
            pk_lin_fn=theory.linear_matter_power,
        )
    )

    npix = sht.nside2npix(nside)
    bp_win = spectra.bandpower_windows(ell_edges, lmax)
    w_lens = np.broadcast_to(np.asarray(cond["lens_weight"], dtype=np.float64), (n_lens, npix))
    ngal = np.broadcast_to(np.asarray(cond["ngal_lens"], dtype=np.float64), (n_lens,))
    masks_l = [w_lens[a] / w_lens[a].mean() for a in range(n_lens)]
    noise_l = [(4.0 * math.pi / npix) / (ngal[a] * (clustering.ARCMIN2_SPHERE / npix) * w_lens[a].mean()) for a in range(n_lens)]

    pix = catalog._ang2pix_ring(cond["ra"], cond["dec"], nside)
    tomo_bin = np.asarray(cond["tomo_bin"])
    m_np = np.asarray(theta["m"])
    masks_s, noise_s = [], []
    for b in range(n_src):
        w_map = np.bincount(pix[tomo_bin == b], minlength=npix).astype(np.float64)
        w_mean = w_map.sum() / npix
        masks_s.append(w_map / w_mean)
        v_pix = (w_map * (cond["sigma_e"] ** 2 + cond["sigma_meas"] ** 2)) / (cond["response"] * w_mean) ** 2
        noise_s.append((4.0 * math.pi / npix**2) * float(np.sum(v_pix)))

    th_gg = np.stack([
        bp_win @ (
            np.asarray(selection.expected_cls(cl_all[a, b][None, None], masks_l[a][None], masks_l[b][None], lmax=lmax, spins=(0, 0), window_lmax=2 * lmax))
            + (noise_l[a] if a == b else 0.0)
        )
        for a in range(n_lens) for b in range(a, n_lens)
    ])
    th_gs = np.stack([
        bp_win @ np.asarray(
            selection.expected_cls(
                ((1.0 + m_np[b]) * cl_all[a, n_lens + b])[None, None],
                masks_l[a][None], masks_s[b][None], lmax=lmax, spins=(0, 2), window_lmax=2 * lmax,
            )
        )
        for a in range(n_lens) for b in range(n_src)
    ])
    th_ss = np.stack([
        bp_win @ (
            np.asarray(
                selection.expected_cls(
                    ((1.0 + m_np[a]) * (1.0 + m_np[b]) * cl_all[n_lens + a, n_lens + b])[None, None],
                    masks_s[a][None], masks_s[b][None], lmax=lmax, spins=(2, 2), window_lmax=2 * lmax,
                )
            )[0]
            + (noise_s[a] if a == b else 0.0)
        )
        for a in range(n_src) for b in range(a, n_src)
    ])

    def _chi2_pte(sim_arr: np.ndarray, th_arr: np.ndarray) -> tuple[float, int, float]:
        flat = sim_arr.reshape(n_sims, -1)
        th = th_arr.ravel()
        diff = flat.mean(axis=0) - th
        cov = np.cov(flat, rowvar=False) / n_sims
        dof = th.size
        hartlap = (n_sims - dof - 2) / (n_sims - 1)
        c2 = float(hartlap * (diff @ np.linalg.solve(cov, diff)))
        return c2, dof, float(chi2_dist.sf(c2, dof))

    stats = []
    for name, sim_a, th_a in (("gg", d_gg, th_gg), ("gs", d_gs, th_gs), ("ss", d_ss, th_ss)):
        c2, dof, pte = _chi2_pte(sim_a, th_a)
        ratios = sim_a.mean(0) / th_a
        print(f"3x2pt {name}: chi2={c2:.2f}/{dof} (PTE={pte:.3f}), ratio=[{ratios.min():.4f}, {ratios.max():.4f}]", flush=True)
        stats.append((name, c2, dof, pte, ratios))

    joint_sim = np.concatenate([d_gg.reshape(n_sims, -1), d_gs.reshape(n_sims, -1), d_ss.reshape(n_sims, -1)], axis=1)
    joint_th = np.concatenate([th_gg.ravel(), th_gs.ravel(), th_ss.ravel()])
    c2_j, dof_j, pte_j = _chi2_pte(joint_sim, joint_th)
    print(f"3x2pt joint: chi2={c2_j:.2f}/{dof_j} (PTE={pte_j:.3f})", flush=True)

    for name, c2, dof, pte, ratios in stats:
        assert pte > 0.01, f"3x2pt {name} chi2={c2:.2f}/{dof} (PTE={pte:.3f}), mean/th={ratios}"
    assert pte_j > 0.01, f"3x2pt joint chi2={c2_j:.2f}/{dof_j} (PTE={pte_j:.3f})"


def test_bias_closure_exact_recovery():
    nside, lmax, n_real = 16, 24, 6
    npix = sht.nside2npix(nside)
    rng = np.random.default_rng(30)
    ell = np.arange(lmax + 1, dtype=np.float64)
    delta = np.zeros((n_real, npix))
    s2 = np.zeros((n_real, npix))
    lap = np.zeros((n_real, npix))
    for r in range(n_real):
        alm = sht.real_to_complex_alm(jnp.asarray(rng.normal(0.0, 0.05, (lmax + 1) ** 2)), lmax=lmax)
        d = np.asarray(sht.alm2map(alm, nside, lmax=lmax, spin=0))
        delta[r] = d
        s2[r] = np.asarray(clustering.tidal_field(alm, nside, lmax=lmax))
        s2[r] -= s2[r].mean()
        lap[r] = np.asarray(sht.alm2map(sht.almxfl(alm, -ell * (ell + 1.0) / 1e4, lmax=lmax), nside, lmax=lmax, spin=0))
    basis = {
        "1": 1.0 + delta,
        "delta": delta,
        "delta2": delta**2 - np.mean(delta**2, axis=-1, keepdims=True),
        "s2": s2,
        "nabla2delta": lap,
    }
    truth = {"b1": 0.7, "b2": -0.35, "bs": 0.22, "bnabla": -1.4}
    dg = np.asarray(clustering.hybrid_bias(basis, **truth))
    fit = clustering.fit_hybrid_bias(basis, dg, lmax=lmax, lmin=2)
    for k, v in truth.items():
        np.testing.assert_allclose(fit[k], v, rtol=1e-10, atol=1e-10)

    edges = np.array([2, 8, 16, 24], dtype=np.int64)
    res = clustering.bias_closure(basis, dg, edges, lmax=lmax, lmin_fit=2, lmax_fit=20)
    np.testing.assert_allclose(res["ratio_gg"], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res["ratio_gm"], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res["r_cc"], 1.0, rtol=1e-10, atol=1e-10)
    assert abs(res["c_shot"]) < 1e-18


def test_threextwopt_log_density_penalizes_negative_overdensity():
    """Observed footprint pixels must stay penalized (never drop out or diverge) when 1 + delta_g <= 0."""
    cond = _threextwopt_cond(nside=8, lmax=10, n_shells=3, n_lens=2, n_src=2, ngal_lens=2.0)
    cond_flat = {**cond, "priors": {}}
    theta_ok = _threextwopt_theta(2, 2, nonlinear_bias=False)
    latents = threextwopt.draw_latents(jax.random.key(31), cond_flat)

    # Drive 1 + delta_g <= 0 on a substantial fraction of observed pixels.
    z_big = 8.0 * latents["matter"]
    theta_big = {**theta_ok, "b1": jnp.array([25.0, 25.0])}
    tr_big = threextwopt.simulate(theta_big, {**latents, "matter": z_big}, cond_flat)
    clamped_obs = (tr_big["f"]["delta_g"] <= -1.0) & (cond_flat["lens_weight"] > 0.0)
    assert int(jnp.sum(clamped_obs)) > 20

    # Changing observed counts on clamped footprint pixels must penalize log_density (never silently drop out).
    data_a = {"lens": jnp.where(clamped_obs, 10.0, tr_big["i"]), "shear": tr_big["f_hat"]["shear"]}
    data_b = {"lens": jnp.where(clamped_obs, 100.0, tr_big["i"]), "shear": tr_big["f_hat"]["shear"]}
    lp_a = float(threextwopt.log_density(theta_big, {"matter": z_big}, data_a, cond_flat))
    lp_b, grad_b = jax.value_and_grad(
        lambda b1: threextwopt.log_density({**theta_ok, "b1": b1}, {"matter": z_big}, data_b, cond_flat)
    )(theta_big["b1"])
    assert math.isfinite(lp_a) and math.isfinite(float(lp_b))
    assert float(lp_b) < lp_a - 100.0
    assert bool(jnp.all(jnp.isfinite(grad_b)))

    # Zero-count pixels with tiny lambda must stay finite (no +inf singularity as lam -> 0+).
    data_zero = {"lens": jnp.zeros_like(tr_big["i_hat"]), "shear": tr_big["f_hat"]["shear"]}
    lp_zero = float(threextwopt.log_density(theta_big, {"matter": z_big}, data_zero, cond_flat))
    assert math.isfinite(lp_zero)


def test_shear_log_density_emulated_observer_without_observe_latents():
    """`shear.log_density` with an emulated observer containing a measurement layer works with only `latents['matter']`."""
    cond_base = _shear_cond(nside=8, lmax=10, n_shells=3, n_bins=2)
    n_gal = cond_base["ra"].size
    base_model = _fit_synthetic_transfer_model(seed=4)
    # Attach a lightweight Measurement layer so `emulated.observe` requires `u_meas` and `z_meas`.
    n_comp, d, k_out = 2, 3, 1
    n_head = n_comp * (1 + k_out + k_out * (k_out + 1) // 2)
    meas = transfer.Measurement(
        params=transfer._init_mlp(jax.random.key(99), (d, 8, n_head)),
        mean=base_model.detection.mean,
        scale=base_model.detection.scale,
        out_mean=jnp.array([22.5], dtype=jnp.float64),
        out_scale=jnp.array([1.5], dtype=jnp.float64),
        out_min=jnp.array([15.0], dtype=jnp.float64),
        out_max=jnp.array([30.0], dtype=jnp.float64),
        n_components=n_comp,
        input_names=base_model.detection.input_names,
        output_names=("mag",),
    )
    model = transfer.TransferModel(
        detection=base_model.detection,
        measurement=meas,
        shapes=base_model.shapes,
        response=base_model.response,
    )
    cond = {
        **cond_base,
        "observe": emulated.observe,
        "draw_observe_latents": emulated.draw_latents,
        "transfer": model,
        "mag": np.full(n_gal, 22.5),
        "hlr": np.full(n_gal, 0.5),
        "depth": np.full(n_gal, 24.5),
        "e_psf": np.array([0.01, -0.01]),
    }
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.5),
        "m": jnp.zeros(2),
        "dz": jnp.zeros(2),
    }
    latents = shear.draw_latents(jax.random.key(5), cond)
    data = jax.jit(lambda th, z: shear.simulate(th, z, cond)["f_hat"])(theta, latents)

    # Call log_density with only `{"matter": ...}` (no `"observe"` key), matching the documented interface.
    lp, g_s8 = jax.jit(
        jax.value_and_grad(lambda s8: shear.log_density({**theta, "sigma_8": s8}, {"matter": latents["matter"]}, data, cond))
    )(theta["sigma_8"])
    log_density = jax.jit(lambda s8, z: shear.log_density({**theta, "sigma_8": s8}, z, data, cond))
    np.testing.assert_allclose(lp, log_density(theta["sigma_8"], latents), rtol=1e-12)  # the observer's latents don't enter
    fd = [float(log_density(theta["sigma_8"] + d, {"matter": latents["matter"]})) for d in (-1e-5, 1e-5)]
    np.testing.assert_allclose(g_s8, (fd[1] - fd[0]) / 2e-5, rtol=1e-5)


def test_shear_emulated_observer_alignments_m_and_single_reduced_shear():
    """With `emulated.observe`, `shear` passes alignments and `theta['m']`, and avoids double `(1 - kappa)` with source effects."""
    cond_base = _shear_cond(nside=8, lmax=10, n_shells=4, n_bins=2)
    n_gal = cond_base["ra"].size
    model = _fit_synthetic_transfer_model(seed=17)
    cond = {
        **cond_base,
        "observe": emulated.observe,
        "draw_observe_latents": emulated.draw_latents,
        "transfer": model,
        "mag": np.full(n_gal, 22.5),
        "hlr": np.full(n_gal, 0.5),
        "depth": np.full(n_gal, 24.5),
        "e_psf": np.array([0.01, -0.01]),
    }
    theta = {
        "omega_m": jnp.asarray(0.315),
        "sigma_8": jnp.asarray(0.811),
        "a_ia": jnp.asarray(0.8),
        "m": jnp.asarray([0.05, -0.05]),
        "dz": jnp.zeros(2),
    }
    latents = shear.draw_latents(jax.random.key(23), cond)

    # 1. Intrinsic alignments and multiplicative bias `m` both enter `c_hat['e']` and differentiate cleanly.
    g_ia, g_m = jax.grad(
        lambda a_ia, m: jnp.sum(shear.simulate({**theta, "a_ia": a_ia, "m": m}, latents, cond)["d"]),
        argnums=(0, 1),
    )(theta["a_ia"], theta["m"])
    assert bool(jnp.isfinite(g_ia)) and abs(float(g_ia)) > 1e-10
    assert bool(jnp.all(jnp.isfinite(g_m))) and float(jnp.max(jnp.abs(g_m))) > 1e-10

    # 2. With source effects enabled in the null limit (source_bias=0, source_mag_alpha=1),
    #    `c['gamma']` is shear `gamma = g * (1 - kappa)` (not already-reduced `g`), so `emulated.observe`
    #    recovers the same shear signal without dividing by `(1 - kappa)` a second time.
    tr_base = shear.simulate({**theta, "a_ia": jnp.asarray(0.0), "m": jnp.zeros(2)}, latents, cond)
    tr_src = shear.simulate(
        {
            **theta,
            "a_ia": jnp.asarray(0.0),
            "m": jnp.zeros(2),
            "source_bias": jnp.asarray(0.0),
            "source_mag_alpha": jnp.asarray(1.0),
        },
        latents,
        cond,
    )
    g_from_c = transfer.reduced_shear(tr_src["c"]["gamma"], tr_src["c"]["kappa"])
    e_from_c = transfer.lensed_ellipticity(tr_src["c"]["e_int"], g_from_c)
    np.testing.assert_allclose(np.asarray(e_from_c), np.asarray(tr_src["c"]["e"]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(tr_src["d"]), np.asarray(tr_base["d"]), rtol=0.05)
