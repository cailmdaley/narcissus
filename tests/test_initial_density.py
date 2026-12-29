"""`recipes.threextwopt` with the matter evolved from one initial density field (`cond["gravity"]`)."""

import ducc0
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from narcissus.cosmology import theory
from narcissus.fields import nbody, sht
from narcissus.observe import analytic
from narcissus.recipes import threextwopt


def _cond(gravity="lpt", n=32, nside=8, lmax=16):
    cosmo_fixed = dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.0)
    cosmo = theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, **cosmo_fixed)
    box = 4000.0  # Mpc; observer at the centre, so the lightcone to 2000 Mpc holds no replica
    chi_edges = np.linspace(400.0, 2000.0, 5)
    z_nz = np.linspace(0.02, 1.2, 100)
    npix = sht.nside2npix(nside)
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))
    dec_p, ra_p = 90.0 - np.degrees(ang[:, 0]), np.degrees(ang[:, 1])
    cond = {
        "gravity": gravity,
        "n_particles": n,
        "box_size": box,
        "chi_edges": chi_edges,
        "observer": (box / 2,) * 3,
        "k_lin": np.geomspace(2 * np.pi / box / 2, 4 * np.pi * n / box, 256),
        "gravity_kwargs": {"n_blocks": 2},
        "shells": nbody.shell_windows(cosmo, chi_edges),
        "z_nz": z_nz,
        "nz": np.stack([np.exp(-0.5 * ((z_nz - 0.45) / 0.05) ** 2), np.exp(-0.5 * ((z_nz - 0.8) / 0.1) ** 2)]),
        "z_lens": z_nz,
        "nz_lens": np.stack([np.exp(-0.5 * ((z_nz - 0.25) / 0.05) ** 2)]),
        "ngal_lens": np.array([0.05]),
        "lens_weight": np.ones((1, npix)),
        "nside": nside,
        "lmax": lmax,
        "ra": np.concatenate([ra_p, ra_p]),
        "dec": np.concatenate([dec_p, dec_p]),
        "tomo_bin": np.concatenate([np.zeros(npix, dtype=np.int64), np.ones(npix, dtype=np.int64)]),
        "weight": np.ones(2 * npix),
        "ell_edges": np.array([2, 6, 11, 17], dtype=np.int64),
        "sigma_e": 0.002,
        "sigma_meas": 0.0,
        "response": 1.0,
        "observe": analytic.observe,
        "draw_observe_latents": analytic.draw_latents,
        "cosmo_fixed": cosmo_fixed,
        "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
    }
    theta = {
        "omega_m": 0.315, "sigma_8": 0.811, "a_ia": 0.0, "dz": jnp.zeros(2), "m": jnp.zeros(2),
        "dz_lens": jnp.zeros(1), "b1": jnp.array([0.5]), "b2": jnp.zeros(1), "bs": jnp.zeros(1), "bnabla": jnp.zeros(1),
    }
    return cond, theta


def test_one_initial_field_gives_lens_counts_and_shear():
    cond, theta = _cond()
    latents = threextwopt.draw_latents(jax.random.key(3), cond)
    assert latents["matter"].shape == (32, 32, 32) and latents["matter"].dtype == jnp.float32
    trace = threextwopt.simulate(theta, latents, cond)
    npix = sht.nside2npix(cond["nside"])
    assert trace["f"]["delta"].shape == (4, npix)
    assert trace["f"]["kappa"].shape == (2, npix)
    assert trace["i"].shape == (1, npix)
    # Shells are normalised by the mean density: their mean contrast is zero up to the
    # graininess of a 125 Mpc lattice in a 400 Mpc shell.
    shell_means = np.asarray(trace["f"]["delta"]).mean(axis=1)
    print("shell means", shell_means, "rms", np.asarray(trace["f"]["delta"]).std(axis=1))
    assert np.all(np.abs(shell_means) < 0.1)
    # The lenses sit in the mass that lenses the sources behind them.
    dg = np.asarray(trace["f"]["delta_g"][0])
    print("corr(delta_g, kappa bin 1)", np.corrcoef(dg, np.asarray(trace["f"]["kappa"][1]))[0, 1])
    assert np.corrcoef(dg, np.asarray(trace["f"]["kappa"][1]))[0, 1] > 0.3
    # Changing the initial field changes the lens counts and both shear bins.
    for pick in (lambda t: jnp.sum(t["i"] ** 2), lambda t: jnp.sum(t["f_hat"]["shear"][0] ** 2), lambda t: jnp.sum(t["f_hat"]["shear"][1] ** 2)):
        g = jax.grad(lambda m: pick(threextwopt.simulate(theta, {**latents, "matter": m}, cond)))(latents["matter"])
        assert np.isfinite(np.asarray(g)).all() and float(jnp.abs(g).max()) > 0.0


def test_log_density_gradient_matches_finite_differences():
    cond, theta = _cond()
    latents = threextwopt.draw_latents(jax.random.key(3), cond)
    trace = threextwopt.simulate(theta, latents, cond)
    data = {"lens": trace["i_hat"], "shear": trace["f_hat"]["shear"]}
    # A different field than the one that made the data, so the gradient is not near zero.
    m0 = jax.random.normal(jax.random.key(8), latents["matter"].shape, dtype=jnp.float64)

    # Particles are single precision in use, where rounding in the log density swamps a
    # finite difference. The derivative is checked in double precision, and the
    # single-precision gradient against it.
    def lp(m):
        return threextwopt.log_density(theta, {"matter": m}, data, cond)

    g = np.asarray(jax.grad(lp)(m0))
    g32 = np.asarray(jax.grad(lp)(m0.astype(jnp.float32)), dtype=np.float64)
    assert np.isfinite(g).all() and np.isfinite(g32).all()
    rng = np.random.default_rng(0)
    for _ in range(3):
        v = rng.standard_normal(m0.shape)
        v /= np.linalg.norm(v)
        eps = 1e-3
        fd = (float(lp(m0 + eps * v)) - float(lp(m0 - eps * v))) / (2 * eps)
        print("grad.v", np.sum(g * v), "finite difference", fd, "single precision", np.sum(g32 * v))
        np.testing.assert_allclose(np.sum(g * v), fd, rtol=1e-5)
        np.testing.assert_allclose(np.sum(g32 * v), np.sum(g * v), rtol=1e-2)


if __name__ == "__main__":
    import time

    for fn in (test_one_initial_field_gives_lens_counts_and_shear, test_log_density_gradient_matches_finite_differences):
        t = time.perf_counter()
        fn()
        print(fn.__name__, "passed", f"{time.perf_counter() - t:.1f}s", flush=True)
