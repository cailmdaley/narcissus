"""Recover the initial density field of a mock universe from its galaxy counts and cosmic shear.

One white-noise field on an `(n, n, n)` lattice makes both data sets through
`recipes.threextwopt` with 2LPT gravity. The posterior of that field and of the two lens
biases is sampled from (a) galaxies, (b) shear, (c) both, on a mock whose truth is known.

    python validation/study_initial_density_recovery.py check  --out DIR
    python validation/study_initial_density_recovery.py bench  --out DIR
    python validation/study_initial_density_recovery.py sample --out DIR --case both
    python validation/study_initial_density_recovery.py report --out DIR

Two parts of the recipe are replaced here, and `check` compares each with the original.

- `smooth_shells` replaces `nbody.lpt_shells`. The library assigns a particle to a shell by a
  hard edge in distance, so its density jumps when a particle crosses an edge and its gradient
  with respect to radial displacement is zero. Hamiltonian trajectories need the gradient of
  the function they climb, so shells here hand particles over across a ramp of width `RAMP`.
- `harmonic_matrices` replaces the spherical-harmonic calls of the shear likelihood with the
  same linear maps as dense matrices, which stay on the GPU.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import ducc0
import jax

jax.config.update("jax_enable_x64", True)
# By default an H100 multiplies float32 matrices with 10-bit mantissas (TF32). The error, 3e-4,
# moves the log likelihood by several units from one leapfrog step to the next.
jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody, sht
from narcissus.observe import analytic
from narcissus.recipes import shear, threextwopt

H = 0.674
COSMO_FIXED = dict(omega_b=0.049, h=H, n_s=0.965, m_nu=0.0)
BOX = 3000.0 / H  # Mpc
CHI_EDGES = np.linspace(300.0, 1500.0, 13) / H
RAMP = 50.0 / H  # Mpc, about one lattice cell at n = 64
NGAL_LENS, NGAL_SOURCE, SIGMA_E = 0.1, 3.5, 0.28
CASES = ("galaxies", "shear", "both")
K_BANDS = np.geomspace(2 * np.pi / 3000.0 * 0.99, np.pi * 128 / 3000.0, 6)  # h/Mpc


# --------------------------------------------------------------------------- the mock survey


def survey(n, nside, lmax, gravity="lpt"):
    """`cond` and the true `theta` of `recipes.threextwopt` for this geometry."""
    cosmo = theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, **COSMO_FIXED)
    z = np.linspace(0.01, 1.6, 320)
    npix = sht.nside2npix(nside)
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))
    dec, ra = 90.0 - np.degrees(ang[:, 0]), np.degrees(ang[:, 1])
    per_pixel = NGAL_SOURCE * 148510660.5 / npix

    def gauss(mean, width):
        return np.exp(-0.5 * ((z - mean) / width) ** 2)

    cond = {
        "gravity": gravity,
        "n_particles": n,
        "box_size": BOX,
        "chi_edges": CHI_EDGES,
        "observer": (BOX / 2,) * 3,
        "periodic": False,  # the light cone just fits the box
        "k_lin": np.geomspace(np.pi / BOX, 4 * np.pi * n / BOX, 512),
        "shells": nbody.shell_windows(cosmo, CHI_EDGES),
        "z_nz": z,
        "nz": np.stack([gauss(0.5, 0.08), gauss(0.9, 0.15)]),
        "z_lens": z,
        "nz_lens": np.stack([gauss(0.22, 0.04), gauss(0.38, 0.04)]),
        "ngal_lens": np.array([NGAL_LENS, NGAL_LENS]),
        "lens_weight": np.ones((2, npix)),
        "nside": nside,
        "lmax": lmax,
        # One entry per pixel and bin stands for all its galaxies.
        "ra": np.concatenate([ra, ra]),
        "dec": np.concatenate([dec, dec]),
        "tomo_bin": np.repeat(np.arange(2), npix),
        "weight": np.ones(2 * npix),
        "sigma_e": SIGMA_E / np.sqrt(per_pixel),
        "sigma_meas": 0.0,
        "response": 1.0,
        "observe": analytic.observe,
        "draw_observe_latents": analytic.draw_latents,
        "ell_edges": np.array([2, lmax // 2, lmax + 1], dtype=np.int64),
        "cosmo_fixed": COSMO_FIXED,
        "priors": {"b1": dist.Normal(0.5, 0.5)},
    }
    theta = {
        "omega_m": 0.315, "sigma_8": 0.811, "a_ia": 0.0, "dz": jnp.zeros(2), "m": jnp.zeros(2),
        "dz_lens": jnp.zeros(2), "b1": jnp.array([0.5, 0.5]), "b2": jnp.zeros(2), "bs": jnp.zeros(2),
        "bnabla": jnp.zeros(2),
    }
    return cosmo, cond, theta


def shell_ramps(chi_edges, ramp):
    """Centres of the hand-over ramps: on the inner edges, and just inside the two outer ones."""
    c = np.array(chi_edges, dtype=np.float64)
    c[0] += ramp / 2
    c[-1] -= ramp / 2
    return c


def _rise(chi, centre, ramp, xp=jnp):
    t = xp.clip((chi - centre) / ramp + 0.5, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_shells(delta_lin, bg, *, box_size, chi_edges, ramp, nside, observer):
    """`nbody.lpt_shells` with shells that hand particles over across a ramp in distance.

    A particle at distance `chi` near the edge between shells `s - 1` and `s` counts as `1 - u`
    in the first and `u` in the second, `u` a smoothstep of width `ramp`. The maps are then
    continuous in all three components of a displacement. The box is not tiled.
    """
    n, dtype = delta_lin.shape[0], delta_lin.dtype
    # Half the particles start too far from the shells to reach them (64 Mpc, as in the library).
    q2 = [((np.arange(n) * box_size / n - o) ** 2) for o in observer]
    far2 = q2[0][:, None, None] + q2[1][None, :, None] + q2[2][None, None, :]
    near = np.flatnonzero((far2 > (chi_edges[0] - 64.0) ** 2) & (far2 < (chi_edges[-1] + 64.0) ** 2)).astype(np.int32)
    # In float32 the reverse pass of `lpt` is wrong by a few percent: the second-order source is a
    # total derivative, so its adjoint is a small difference of large terms. The FFTs run in float64.
    psi1, psi2 = (p.reshape(-1, 3)[near].astype(dtype) for p in nbody.lpt(delta_lin.astype(jnp.float64), box_size))
    site = jnp.stack([jnp.asarray(near) // n**2, (jnp.asarray(near) // n) % n, jnp.asarray(near) % n], axis=-1)
    x0 = site.astype(dtype) * (box_size / n) - jnp.asarray(observer, dtype=dtype)

    def position(a):
        return x0 + bg.at(bg.d1, a)[:, None].astype(dtype) * psi1 + bg.at(bg.d2, a)[:, None].astype(dtype) * psi2

    a = bg.a_of_chi(jnp.linalg.norm(x0, axis=-1))
    for _ in range(2):
        a = bg.a_of_chi(jnp.linalg.norm(position(a), axis=-1))
    r = position(a)

    rho = jnp.sqrt(r[:, 0] ** 2 + r[:, 1] ** 2)
    chi = jnp.sqrt(rho**2 + r[:, 2] ** 2)
    pix, w = nbody.healpix_interp_weights(
        jnp.arctan2(rho, r[:, 2]), jnp.mod(jnp.arctan2(r[:, 1], r[:, 0]), 2.0 * np.pi), nside
    )
    centres = shell_ramps(chi_edges, ramp)
    j = jnp.searchsorted(jnp.asarray(0.5 * (centres[1:] + centres[:-1]), dtype=dtype), chi)
    u = _rise(chi, jnp.asarray(centres, dtype=dtype)[j], ramp)

    n_shells, npix = len(chi_edges) - 1, 12 * nside * nside
    # Slots 0 and n_shells + 1 collect what lies nearer or farther than the light cone.
    counts = jnp.zeros((n_shells + 2, npix), dtype=dtype)
    counts = counts.at[j[:, None], pix].add((1.0 - u)[:, None] * w)
    counts = counts.at[j[:, None] + 1, pix].add(u[:, None] * w)

    x = np.linspace(chi_edges[0], chi_edges[-1], 200001)
    rise = np.stack([_rise(x, c, ramp, np) for c in centres])
    volume = np.trapezoid((rise[:-1] - rise[1:]) * x**2, x, axis=1) * 4.0 * np.pi / npix
    mean = volume * n**3 / box_size**3
    return counts[1:-1] / jnp.asarray(mean, dtype=dtype)[:, None] - 1.0


def refine_lattice(field, factor):
    """Fourier interpolation of a periodic field onto a lattice `factor` times finer.

    The Nyquist planes, whose derivatives have no defined sign, are dropped.
    """
    n = field.shape[0]
    h, m = n // 2, factor * n
    f = jnp.fft.rfftn(field)[:, :, :h]
    out = jnp.zeros((m, m, m // 2 + 1), dtype=f.dtype)
    for i, a in ((slice(0, h), slice(0, h)), (slice(h + 1, n), slice(m - h + 1, m))):
        for j, b in ((slice(0, h), slice(0, h)), (slice(h + 1, n), slice(m - h + 1, m))):
            out = out.at[a, b, :h].set(f[i, j])
    return jnp.fft.irfftn(out, s=(m, m, m)) * np.float32(factor**3)


def make_matter(cosmo, cond, ramp=RAMP, refine=1):
    """`matter(white noise) -> (S, npix)` density contrast at fixed cosmology.

    `refine` puts `refine^3` particles in each cell of the field. With one, a pixel holds a few
    particles, and the pattern of the lattice in the maps outweighs the galaxies' shot noise: the
    posterior then measures bulk displacements from the lattice, which no real survey has.
    """
    k = jnp.asarray(cond["k_lin"])
    pk = theory.linear_matter_power(cosmo, k, 0.0)
    bg = nbody.background(cosmo)

    def matter(z):
        linear = nbody.linear_field(z, cond["box_size"], k, pk)
        if refine > 1:
            linear = refine_lattice(linear, refine)
        return smooth_shells(linear, bg, box_size=cond["box_size"], chi_edges=cond["chi_edges"], ramp=ramp,
                             nside=cond["nside"], observer=cond["observer"])

    return matter


# --------------------------------------------------------------------------- the likelihood


def harmonic_matrices(nside, lmax):
    """Dense `analyse` (nlm, npix) and `synthesise` (3, npix, nlm) of the shear model.

    `synthesise @ (analyse @ kappa)` is the band-limited convergence and the two HEALPix shear
    components, as `kappa_to_alm(niter=1, weights="uniform")` and `kappa_alm_to_shear_alm` give.
    """
    nlm, npix = (lmax + 1) ** 2, sht.nside2npix(nside)

    def one(x):
        alm = sht.real_to_complex_alm(x, lmax)
        kappa = sht.alm2map(alm, nside, lmax=lmax, spin=0)
        gamma = sht.alm2map(lensing.kappa_alm_to_shear_alm(alm, lmax=lmax), nside, lmax=lmax, spin=2)
        return jnp.concatenate([kappa[None], gamma])

    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        many = jax.jit(jax.vmap(one))
        columns = []
        for i in range(0, nlm, 256):
            unit = np.zeros((min(256, nlm - i), nlm))
            unit[np.arange(len(unit)), i + np.arange(len(unit))] = 1.0
            columns.append(np.asarray(many(unit)))
    synth = np.concatenate(columns).transpose(1, 2, 0)
    adjoint = synth[0].T * (4.0 * np.pi / npix)
    analyse = 2.0 * adjoint - (adjoint @ synth[0]) @ adjoint
    return jnp.asarray(analyse, dtype=jnp.float32), jnp.asarray(synth, dtype=jnp.float32)


def projections(cosmo, cond):
    """Shell weights of each source bin's convergence and each lens bin's density."""
    shells = threextwopt._shells(cond)
    edges = cond["chi_edges"] * (100.0 * cosmo.h / theory.C_KMS)
    to_kappa = lensing.born_tomographic_convergence(cosmo, shells, jnp.eye(len(shells)), cond["z_nz"], cond["nz"], chi_edges=edges)
    to_lens = jnp.asarray(theory.partition_nz(cond["z_lens"], cond["nz_lens"], shells, method="restrict", normalize=True).T)
    return to_kappa, to_lens


def make_likelihood(cond, weights, matrices):
    """The two likelihood terms of `threextwopt.log_density` as functions of the shells.

    `matrices` are arguments of the compiled functions, never constants inside them: at
    nside 32 they hold a gigabyte.
    """
    (to_kappa, to_lens), (analyse, synth) = weights, matrices
    mean_counts = NGAL_LENS * 148510660.5 / sht.nside2npix(cond["nside"])

    def lens_model(delta, b1):
        mu = mean_counts * (1.0 + (1.0 + b1[:, None]) * (to_lens.astype(delta.dtype) @ delta))
        return mu, jnp.maximum(mu, 0.01 * mean_counts)

    def shear_model(delta):
        kappa = to_kappa.astype(delta.dtype) @ delta
        fields = jnp.einsum("cpl,lb->bcp", synth.astype(delta.dtype), analyse.astype(delta.dtype) @ kappa.T)
        return fields[:, 1:] / (1.0 - fields[:, :1])

    def log_lens(delta, b1, counts):
        mu, var = lens_model(delta, b1)
        return -0.5 * jnp.sum(((counts - mu) ** 2 / var + jnp.log(2 * np.pi * var)).astype(jnp.float64))

    def log_shear(delta, maps):
        chi2 = ((maps - shear_model(delta)) / cond["sigma_e"]) ** 2
        return -0.5 * jnp.sum((chi2 + np.log(2 * np.pi * cond["sigma_e"] ** 2)).astype(jnp.float64))

    return dict(lens_model=lens_model, shear_model=shear_model, log_lens=log_lens, log_shear=log_shear,
                to_kappa=to_kappa, to_lens=to_lens)


def make_data(seed, cosmo, cond, theta, matter):
    """True field and noisy data, observed with the recipe's own noise and shear painting."""
    latents = threextwopt.draw_latents(jax.random.key(seed), cond)
    delta = matter(latents["matter"]).astype(jnp.float64)
    _, _, lam, _, _ = threextwopt._lens_fields(cosmo, delta, theta, cond)
    counts = lam + jnp.sqrt(lam) * latents["lens"]
    _, *alms = shear._source_fields(cosmo, threextwopt._shells(cond), delta, theta, cond)
    e_mod, angle = shear._intrinsic_shapes(latents, cond, delta.dtype)
    _, _, maps, _ = shear._paint_and_observe(theta, tuple(alms), e_mod, angle, latents["observe"], cond)
    return latents["matter"], {"lens": counts, "shear": maps}


def make_log_like(case, matter, like, data, b1_scale):
    """`log_like(z, u)`, everything in the log posterior except `-|z|^2 / 2 - |u|^2 / 2`.

    `u = (b1 - 0.5) / b1_scale` puts the bias on the scale of its posterior. Its Normal(0.5, 0.5)
    prior therefore enters here, less the unit Gaussian the sampler assumes.
    """
    counts = data["lens"].astype(jnp.float32)
    maps = data["shear"].astype(jnp.float32)

    def log_like(z, u):
        delta = matter(z)
        b1 = 0.5 + b1_scale * u
        out = 0.5 * jnp.sum(u * u) - 0.5 * jnp.sum((b1 - 0.5) ** 2) / 0.25
        out = out.astype(jnp.float64)
        if case != "shear":
            out = out + like["log_lens"](delta, b1.astype(delta.dtype), counts)
        if case != "galaxies":
            out = out + like["log_shear"](delta, maps)
        return out

    return log_like


# --------------------------------------------------------------------------- inference


def stiffness(grad_fn, q, key, n_iter=40):
    """Largest curvatures of `-log_like` over the field (Lanczos), and its curvature along each bias.

    A leapfrog step must stay below `2 / sqrt(curvature)`.
    """
    curve = lambda v: jax.jvp(lambda *x: grad_fn(*x)[1], q, v)[1]
    basis = jnp.zeros((n_iter, q[0].size), jnp.float32)
    v = jax.random.normal(key, (q[0].size,), jnp.float32)
    v = v / jnp.linalg.norm(v)

    def body(state, i):
        basis, v = state
        basis = basis.at[i].set(v)
        w = -curve((v.reshape(q[0].shape), jnp.zeros_like(q[1])))[0].ravel()
        alpha = jnp.vdot(v, w)
        for _ in range(2):
            w = w - basis.T @ (basis @ w)
        beta = jnp.linalg.norm(w)
        return (basis, w / beta), (alpha, beta)

    _, (alpha, beta) = jax.lax.scan(body, (basis, v), jnp.arange(n_iter))
    ritz = jnp.linalg.eigvalsh(jnp.diag(alpha) + jnp.diag(beta[:-1], 1) + jnp.diag(beta[:-1], -1))[::-1]
    bias = jnp.stack([-curve((jnp.zeros_like(q[0]), e))[1][i] for i, e in enumerate(jnp.eye(2, dtype=q[1].dtype))])
    return ritz, bias


def find_maximum(make_loss, arrays, z, u, n_steps, log, centre=0.0, fix_bias=False):
    """Maximum of `make_loss(arrays)(z, u) - |z - centre|^2 / 2 - |u|^2 / 2` by L-BFGS in double precision."""
    import optax

    q = (z.astype(jnp.float64), u.astype(jnp.float64))
    opt = optax.lbfgs(memory_size=10)

    @jax.jit
    def step(q, state, arrays, centre):
        log_like = make_loss(arrays)

        def loss(q):
            u = jax.lax.stop_gradient(q[1]) if fix_bias else q[1]
            return 0.5 * jnp.sum((q[0] - centre) ** 2) + 0.5 * jnp.sum(u**2) - log_like(q[0], u)

        value, grad = optax.value_and_grad_from_state(loss)(q, state=state)
        updates, state = opt.update(grad, state, q, value=value, grad=grad, value_fn=loss)
        return optax.apply_updates(q, updates), state, value, optax.global_norm(grad)

    state, trace = opt.init(q), []
    for i in range(n_steps):
        q, state, value, norm = step(q, state, arrays, centre)
        trace.append((float(value), float(norm)))
        if i % 200 == 0 or i == n_steps - 1:
            log(f"maximum {i}: -log posterior {trace[-1][0]:.2f}, gradient norm {trace[-1][1]:.3g}")
        if i > 20 and trace[-21][0] - trace[-1][0] < 0.05:
            log(f"maximum reached at {i}: {trace[-1][0]:.2f}, gradient norm {trace[-1][1]:.3g}")
            break
    return q, np.array(trace)


def energy(q, p, ll):
    return 0.5 * sum(jnp.sum(a.astype(jnp.float64) ** 2) for a in (*q, *p)) - ll


def hmc_step(grad_fn, key, q, ll, g, eps, n_leap):
    """One Metropolis-adjusted trajectory that solves the Gaussian prior exactly.

    Between kicks from the likelihood, position and momentum rotate in the harmonic potential
    of the prior. Directions the data leave free then contribute no energy error, so the step
    size does not shrink with their number (Beskos et al. 2011). The field is float64: in float32
    the force is off by 0.2%, which adds an energy error that smaller steps do not remove.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    p = (jax.random.normal(k1, q[0].shape, q[0].dtype), jax.random.normal(k2, q[1].shape, q[1].dtype))
    c, s = jnp.cos(eps), jnp.sin(eps)
    start = energy(q, p, ll)

    def kick(p, g, h):
        return tuple((a + h.astype(a.dtype) * b).astype(a.dtype) for a, b in zip(p, g))

    def body(_, state):
        q, p, _, g = state
        p = kick(p, g, 0.5 * eps)
        q, p = (
            tuple((c * a + s * b).astype(a.dtype) for a, b in zip(q, p)),
            tuple((c * b - s * a).astype(b.dtype) for a, b in zip(q, p)),
        )
        ll, g = grad_fn(*q)
        return q, kick(p, g, 0.5 * eps), ll, g

    q1, p1, ll1, g1 = jax.lax.fori_loop(0, n_leap, body, (q, p, ll, g))
    d_energy = energy(q1, p1, ll1) - start
    prob = jnp.where(jnp.isfinite(d_energy), jnp.minimum(1.0, jnp.exp(-d_energy)), 0.0)
    accept = jax.random.uniform(k3) < prob
    pick = lambda a, b: jnp.where(accept, a, b)
    return jax.tree.map(pick, (q1, ll1, g1), (q, ll, g)), prob, d_energy


def mode_bands(n):
    """Wavenumber of each `rfftn` mode in h/Mpc, its multiplicity, and its band in `K_BANDS`."""
    kf = 2 * np.pi / 3000.0
    k1, k3 = np.fft.fftfreq(n, 1.0 / n) * kf, np.fft.rfftfreq(n, 1.0 / n) * kf
    k = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    weight = np.broadcast_to(np.where((np.arange(n // 2 + 1) % (n // 2)) == 0, 1.0, 2.0), k.shape)
    return k, weight, np.digitize(k, K_BANDS) - 1


def modes(z):
    """Fourier modes of white noise, scaled so real and imaginary parts have unit variance."""
    return jnp.fft.rfftn(z) * np.float32(np.sqrt(2.0 / z.size))


def sample(out, case, n, nside, lmax, seed, n_warm, n_draws, minutes, refine, n_map, path_length=1.4, target=0.8):
    """Two chains from independent dispersed starts; results go to disk as they come."""
    t0 = time.perf_counter()
    tag = f"{case}_n{n}_s{seed}"
    logfile = open(out / f"{tag}.log", "a")

    def log(msg):
        line = f"[{time.perf_counter() - t0:7.0f}s] {msg}"
        print(tag, line, flush=True)
        print(line, file=logfile, flush=True)

    cosmo, cond, theta = survey(n, nside, lmax)
    matter = make_matter(cosmo, cond, refine=refine)
    weights, matrices = projections(cosmo, cond), harmonic_matrices(nside, lmax)
    z_true, data = make_data(seed, cosmo, cond, theta, matter)

    def log_like_with(matrices, scale=None, observed=data):
        return make_log_like(case, matter, make_likelihood(cond, weights, matrices), observed, b1_scale if scale is None else scale)

    def grad_with(matrices, scale=None):
        return jax.value_and_grad(log_like_with(matrices, scale), argnums=(0, 1))

    b1_scale = jnp.array([0.5, 0.5])

    value = jax.jit(lambda z, u, m: log_like_with(m)(z, u))
    at_truth = [float(value(z_true.astype(t), jnp.zeros(2), matrices)) for t in (jnp.float32, jnp.float64)]
    log(f"model ready on {jax.devices()[0].device_kind}; log likelihood at truth, single and double: {at_truth}")
    curvatures, bias = jax.jit(lambda q, m: stiffness(grad_with(m, jnp.array([0.01, 0.01])), q, jax.random.key(4)))(
        (z_true, jnp.zeros(2)), matrices)
    if case != "shear":  # shear says nothing about the lenses, so their biases keep the prior's scale
        # As wide as the step size allows: a quarter of the stiffest curvature of the field.
        b1_scale = jnp.minimum(0.5, 0.01 * jnp.sqrt(0.25 * curvatures[0] / bias))
    eps0 = 0.4 / float(jnp.sqrt(curvatures[0]))
    log(f"largest curvatures of -log likelihood at truth {np.asarray(curvatures[:8]).round(0)}; b1 scale {np.asarray(b1_scale).round(4)}, "
        f"b1 sd at fixed field {np.asarray(0.01 / jnp.sqrt(bias)).round(4)}; first step size {eps0:.4f}")

    _, _, band = mode_bands(n)
    band = jnp.asarray(np.where((band >= 0) & (band < 5), band, 5))
    in_band = jnp.zeros(6).at[band].add(1.0)[:5]
    cells = np.random.default_rng(1).choice(n**3, 20, replace=False)

    def observe(z, u):
        """What is recorded at each draw: scalars to trace, and arrays to average."""
        f = modes(z)
        power = jnp.zeros(6).at[band].add(0.5 * (f.real**2 + f.imag**2))[:5] / in_band
        low = f[:3, :3, :3].ravel()[1:]
        delta = matter(z)
        kappa = weights[0].astype(delta.dtype) @ delta
        trace = dict(b1=0.5 + b1_scale * u, cells=z.ravel()[cells], power=power, low_re=low.real, low_im=low.imag)
        return trace, dict(z=z, f2=f.real**2, g2=f.imag**2, kappa=kappa, kappa2=kappa**2, delta=delta, delta2=delta**2)

    def iteration(carry, key, grad_fn):
        q, ll, g, log_eps, rate, longest, total = carry
        k_len, k_step = jax.random.split(key)
        eps = jnp.exp(log_eps)
        length = path_length * jax.random.uniform(k_len, minval=0.5, maxval=1.5)
        n_leap = jnp.clip(jnp.round(length / eps), 1, longest).astype(jnp.int32)
        (q, ll, g), prob, d_energy = jax.vmap(
            lambda k, q, ll, g: hmc_step(grad_fn, k, q, ll, g, eps, n_leap)
        )(jax.random.split(k_step, 2), q, ll, g)
        log_eps = jnp.clip(log_eps + rate * (jnp.mean(prob) - target), np.log(0.2 * eps0), np.log(2.0 * eps0))
        trace, arrays = jax.vmap(observe)(*q)
        total = jax.tree.map(lambda t, a: t + a.astype(t.dtype), total, arrays)
        trace.update(log_like=ll, prob=prob, d_energy=d_energy, eps=jnp.broadcast_to(eps, (2,)),
                     n_leap=jnp.broadcast_to(n_leap, (2,)))
        return (q, ll, g, log_eps, rate, longest, total), trace

    block = jax.jit(lambda carry, keys, m: jax.lax.scan(lambda c, k: iteration(c, k, grad_with(m)), carry, keys))

    state_file = out / f"{tag}_state.npz"
    key = jax.random.key(1000 + seed)
    if state_file.exists():
        saved = np.load(state_file)
        b1_scale = jnp.asarray(saved["b1_scale"])
        z, u, log_eps, done = jnp.asarray(saved["z"]), jnp.asarray(saved["u"]), float(saved["log_eps"]), int(saved["done"])
        log(f"resumed after {done} iterations")
    else:
        # Not exactly zero: undisplaced lattice sites on the polar axis have no defined longitude.
        nearly_zero = 1e-2 * jax.random.normal(jax.random.key(3), z_true.shape, jnp.float32)
        q_map, trace = find_maximum(log_like_with, matrices, nearly_zero, jnp.zeros(2), n_map, log)
        np.savez(out / f"{tag}_map.npz", z=np.asarray(q_map[0], np.float32), b1=0.5 + np.asarray(b1_scale) * np.asarray(q_map[1]), trace=trace)
        # The joint maximum lies far from the bulk of the posterior: a weak field with a large bias fits
        # as well as the truth and costs less prior. So each chain starts instead from a random draw of
        # field and noise, refitted to the data at its own bias: for a linear model, a posterior sample.
        starts, u = [], jnp.array([[-3.0, 3.0], [3.0, -3.0]])
        for c in range(2):
            ka, kb, kc = jax.random.split(jax.random.fold_in(jax.random.key(77 + seed), c), 3)
            shaken = {"lens": data["lens"] + jnp.sqrt(data["lens"]) * jax.random.normal(ka, data["lens"].shape),
                      "shear": data["shear"] + cond["sigma_e"] * jax.random.normal(kb, data["shear"].shape)}
            draw = jax.random.normal(kc, z_true.shape, jnp.float32)
            fit, _ = find_maximum(lambda a: log_like_with(a[0], observed=a[1]), (matrices, shaken), draw, u[c], n_map, log,
                                  centre=draw.astype(jnp.float64), fix_bias=True)
            starts.append(fit[0])
        z = jnp.stack(starts)

        @jax.jit
        def energy_errors(q, m):
            """Energy error of one short trajectory for falling step sizes; it should fall as the square."""
            grad_fn = grad_with(m)
            errors = [hmc_step(grad_fn, jax.random.key(9), q, *grad_fn(*q), jnp.asarray(0.32 / k), k)[2] for k in (8, 16, 32, 64, 128)]
            return jnp.stack(errors)

        log(f"energy error over a path of 0.32 in 8, 16, 32, 64, 128 steps: {np.asarray(energy_errors((z[0], u[0]), matrices)).round(3)}")
        log_eps, done = float(np.log(eps0)), 0

    ll, g = jax.jit(lambda z, u, m: jax.vmap(grad_with(m))(z, u))(z, u, matrices)
    shapes = jax.eval_shape(jax.vmap(observe), z, u)[1]
    zero = jax.tree.map(lambda s: jnp.zeros(s.shape, jnp.float32), shapes)
    total_file, trace_file = out / f"{tag}_sums.npz", out / f"{tag}_trace.npz"
    traces, total, kept = [], zero, 0
    if done:
        old = np.load(trace_file)
        traces = [{k: old[k] for k in old.files}]
        if total_file.exists():
            sums = np.load(total_file)
            kept = int(sums["kept"])
            total = {k: jnp.asarray(sums[k]) for k in zero}

    size = 10
    while done < n_warm + n_draws:
        warm = done < n_warm
        rate = 0.0 if not warm else 0.4 / np.sqrt(1 + done / 10)
        longest = 200
        carry = ((z, u), ll, g, jnp.asarray(log_eps), jnp.asarray(rate), jnp.asarray(float(longest)), zero if warm else total)
        t = time.perf_counter()
        ((z, u), ll, g, new_eps, _, _, new_total), tr = block(carry, jax.random.split(jax.random.fold_in(key, done), size), matrices)
        tr = {k: np.asarray(v) for k, v in tr.items()}
        took = time.perf_counter() - t
        log_eps = float(new_eps)
        done += size
        if not warm:
            total, kept = new_total, kept + size
        traces.append(tr)
        if done % 50 == 0 or done <= 50:
            log(f"{done}{' warm-up' if warm else ''}: accept {tr['prob'].mean(0).round(2)}, dH {np.abs(tr['d_energy']).mean(0).round(2)}, "
                f"eps {np.exp(log_eps):.4f}, steps {tr['n_leap'][:, 0].mean():.0f}, b1 {tr['b1'][-1].round(3).tolist()}, "
                f"log like {tr['log_like'][-1].round(0)}, {1e3 * took / tr['n_leap'][:, 0].sum():.1f} ms per step of both chains")
        out_of_time = (time.perf_counter() - t0) / 60 > minutes
        if done % 100 == 0 or out_of_time or done >= n_warm + n_draws:
            traces = [{k: np.concatenate([x[k] for x in traces]) for k in tr}]
            np.savez(trace_file, **traces[0])
            np.savez(state_file, z=np.asarray(z), u=np.asarray(u), log_eps=log_eps, done=done, b1_scale=np.asarray(b1_scale))
            if kept:
                np.savez(total_file, kept=kept, **{k: np.asarray(v) for k, v in total.items()})
        if out_of_time:
            log("out of time")
            break

    lattice_imprint(out, n, nside, refine)
    delta_true = matter(z_true)
    np.savez(out / f"{tag}_truth.npz", z=np.asarray(z_true), delta=np.asarray(delta_true),
             kappa=np.asarray(weights[0].astype(jnp.float32) @ delta_true), to_kappa=np.asarray(weights[0]),
             to_lens=np.asarray(weights[1]), n_warm=n_warm, nside=nside)
    log(f"finished: {done} iterations, {kept} kept")


# --------------------------------------------------------------------------- checks and benchmark


def check(out, n=64, nside=16, lmax=32):
    """Compare the replacements with the recipe, and slopes with finite differences."""
    result = {}
    cosmo, cond, theta = survey(n, nside, lmax)
    matter, weights = make_matter(cosmo, cond), projections(cosmo, cond)
    like = make_likelihood(cond, weights, harmonic_matrices(nside, lmax))
    z_true, data = make_data(5, cosmo, cond, theta, matter)
    z0 = jax.random.normal(jax.random.key(8), z_true.shape, jnp.float64)

    def recipe_terms(delta):
        """The two likelihood terms as `threextwopt.log_density` forms them."""
        dg, _, lam, mean, _ = threextwopt._lens_fields(cosmo, delta, theta, cond)
        sd = jnp.sqrt(jnp.maximum(lam, 1e-2 * mean))
        lens = dist.Normal(mean * (1 + dg), sd).log_prob(data["lens"]).sum()
        _, *alms = shear._source_fields(cosmo, threextwopt._shells(cond), delta, theta, cond)
        return lens, shear._source_log_like(theta, tuple(alms), delta.dtype, data["shear"], cond, {})

    delta0 = matter(z0)
    for i, name in enumerate(("lens", "shear")):
        mine = (lambda d: like["log_lens"](d, theta["b1"], data["lens"])) if i == 0 else (lambda d: like["log_shear"](d, data["shear"]))
        a, ga = jax.value_and_grad(mine)(delta0)
        b, gb = jax.value_and_grad(lambda d: recipe_terms(d)[i])(delta0)
        result[f"{name}_term"] = dict(mine=float(a), recipe=float(b), gradient_rms_ratio=float(jnp.std(ga - gb) / jnp.std(gb)))
    print(json.dumps(result), flush=True)

    k = jnp.asarray(cond["k_lin"])
    pk = theory.linear_matter_power(cosmo, k, 0.0)

    def hard(z):
        return nbody.lpt_shells(cosmo, nbody.linear_field(z, BOX, k, pk), box_size=BOX, chi_edges=CHI_EDGES, nside=nside,
                                observer=cond["observer"], periodic=False)

    sharp = make_matter(cosmo, cond, ramp=1e-6)(z0)
    reference = hard(z0)
    result["sharp_ramp_against_lpt_shells_max_abs"] = float(jnp.abs(sharp - reference).max())
    project = lambda d: jnp.concatenate([weights[1] @ d, weights[0] @ d])
    result["smooth_against_hard_corr_lens1_lens2_kappa1_kappa2"] = [
        float(np.corrcoef(a, b)[0, 1]) for a, b in zip(np.asarray(project(delta0)), np.asarray(project(reference)))
    ]
    print(json.dumps(result), flush=True)

    # Slope of the joint log likelihood along large-scale directions: autodiff at the centre
    # against finite steps. A step of 1 is one prior standard deviation of that direction.
    kk, _, _ = mode_bands(n)
    keep = jnp.asarray((kk > 0) & (kk < 4.5 * 2 * np.pi / 3000.0))
    rows = []
    for name, model in (("hard edges", hard), ("smooth edges", matter)):
        def ll(z):
            d = model(z)
            return like["log_lens"](d, theta["b1"], data["lens"]) + like["log_shear"](d, data["shear"])
        value, grad = jax.jit(ll), jax.jit(jax.grad(ll))(z0)
        single = jax.jit(jax.grad(ll))(z0.astype(jnp.float32))
        for i in range(4):
            v = jnp.fft.irfftn(jnp.fft.rfftn(jax.random.normal(jax.random.key(20 + i), z0.shape)) * keep, s=z0.shape)
            v = v / jnp.linalg.norm(v)
            slopes = {str(e): float((value(z0 + e * v) - value(z0 - e * v)) / (2 * e)) for e in (1e-4, 1e-2, 0.1, 0.5)}
            rows.append(dict(model=name, direction=i, autodiff=float(jnp.sum(grad * v)), autodiff_single=float(jnp.sum(single * v)), finite=slopes))
            print(json.dumps(rows[-1]), flush=True)
    result["slopes"] = rows

    (out / "check.json").write_text(json.dumps(result, indent=1))


def check_sampler(out):
    """The split sampler on a Gaussian problem whose posterior is known."""
    rng = np.random.default_rng(0)
    design = jnp.asarray(rng.standard_normal((30, 200)) * np.linspace(0.1, 1.0, 30)[:, None])
    y = design @ jnp.asarray(rng.standard_normal(200)) + jnp.asarray(rng.standard_normal(30))
    cov = np.linalg.inv(np.eye(200) + np.asarray(design.T @ design))
    mean = cov @ np.asarray(design.T @ y)
    grad_fn = jax.value_and_grad(lambda z, u: -0.5 * jnp.sum((y - design @ z) ** 2), argnums=(0, 1))

    def one(carry, key):
        q, ll, g = carry
        k1, k2 = jax.random.split(key)
        eps = 0.06
        n_leap = jnp.round(1.4 * jax.random.uniform(k1, minval=0.5, maxval=1.5) / eps).astype(jnp.int32)
        carry, prob, _ = hmc_step(grad_fn, k2, q, ll, g, jnp.asarray(eps), n_leap)
        return carry, (carry[0][0], prob)

    q = (jnp.zeros(200), jnp.zeros(2))
    _, (draws, prob) = jax.lax.scan(one, (q, *grad_fn(*q)), jax.random.split(jax.random.key(0), 20000))
    draws = np.asarray(draws[500:])
    result = dict(accept=float(prob.mean()), mean_error_in_sd_rms=float(np.std((draws.mean(0) - mean) / np.sqrt(np.diag(cov)))),
                  variance_ratio_mean=float(np.mean(draws.var(0) / np.diag(cov))), variance_ratio_sd=float(np.std(draws.var(0) / np.diag(cov))))
    print("sampler on a Gaussian", json.dumps(result), flush=True)
    (out / "check_sampler.json").write_text(json.dumps(result, indent=1))


def lattice(out, sizes):
    """Imprint of the particle lattice on the lens maps, and the curvature it gives the posterior."""
    rows = []
    for n, nside, factors in sizes:
        cosmo, cond, theta = survey(n, nside, 2 * nside)
        weights, matrices = projections(cosmo, cond), harmonic_matrices(nside, 2 * nside)
        shot = float(np.sqrt(sht.nside2npix(nside) / (NGAL_LENS * 148510660.5)))
        for refine in factors:
            matter = make_matter(cosmo, cond, refine=refine)
            z, data = make_data(5, cosmo, cond, theta, matter)
            for case in CASES:
                @jax.jit
                def run(z, m):
                    like = make_log_like(case, matter, make_likelihood(cond, weights, m), data, 0.01)
                    grad_fn = jax.value_and_grad(like, argnums=(0, 1))
                    return stiffness(grad_fn, (z, jnp.zeros(2)), jax.random.key(4))
                ritz, bias = run(z, matrices)
                grad = jax.jit(jax.vmap(lambda z, m: jax.grad(make_log_like(case, matter, make_likelihood(cond, weights, m), data, 0.01))(z, jnp.zeros(2)), in_axes=(0, None)))
                two = jnp.stack([z, -z])
                jax.block_until_ready(grad(two, matrices))
                t = time.perf_counter()
                for _ in range(5):
                    jax.block_until_ready(grad(two, matrices))
                empty = weights[1] @ matter(1e-3 * z).astype(jnp.float64)
                rows.append(dict(n=n, nside=nside, refine=refine, case=case, curvatures=np.asarray(ritz[:12]).round(1).tolist(),
                                 b1_sd_at_fixed_field=np.asarray(0.01 / jnp.sqrt(bias)).round(5).tolist(), shot_noise=shot,
                                 lens_map_rms_without_perturbations=np.asarray(empty.std(axis=1)).round(5).tolist(),
                                 lens_map_rms=np.asarray((weights[1] @ matter(z).astype(jnp.float64)).std(axis=1)).round(5).tolist(),
                                 seconds_gradient_two_chains=(time.perf_counter() - t) / 5))
                print(json.dumps(rows[-1]), flush=True)
                (out / "lattice.json").write_text(json.dumps(rows, indent=1))


def bench_one(gravity, n, nside, what):
    """Time and peak device memory of the recipe's own `log_density`, or of this script's version."""
    cosmo, cond, theta = survey(n, nside, 2 * nside, gravity="pm" if gravity == "pm" else "lpt")
    npix = sht.nside2npix(nside)
    data = {"lens": jnp.full((2, npix), 148510660.5 * NGAL_LENS / npix), "shear": jnp.zeros((2, 2, npix))}
    if gravity == "script":
        matter, weights, matrices = make_matter(cosmo, cond), projections(cosmo, cond), harmonic_matrices(nside, 2 * nside)
        fn = lambda z, m: make_log_like("both", matter, make_likelihood(cond, weights, m), data, 0.02)(z, jnp.zeros(2))
    else:
        matrices = None
        fn = lambda z, m: threextwopt.log_density(theta, {"matter": z}, data, cond)
    fn = jax.jit(fn if what == "forward" else jax.value_and_grad(fn))
    z = jax.random.normal(jax.random.key(0), (n, n, n), jnp.float32)
    t = time.perf_counter()
    jax.block_until_ready(fn(z, matrices))
    first = time.perf_counter() - t
    times = []
    for i in range(5):
        t = time.perf_counter()
        jax.block_until_ready(fn(z + 1e-3 * i, matrices))
        times.append(time.perf_counter() - t)
    stats = jax.devices()[0].memory_stats() or {}
    return dict(gravity=gravity, n=n, nside=nside, what=what, seconds=float(np.median(times)), first_call_seconds=first,
                peak_gb=stats.get("peak_bytes_in_use", float("nan")) / 1e9, device=jax.devices()[0].device_kind)


def bench(out, sizes):
    """Each configuration in a fresh process, so its peak memory is its own."""
    rows = []
    for n, nside in sizes:
        for gravity in ("lpt", "pm", "script"):
            for what in ("forward", "gradient"):
                run = subprocess.run([sys.executable, __file__, "bench-one", "--out", str(out), "--bench", gravity, str(n), str(nside), what],
                                     capture_output=True, text=True)
                line = [x for x in run.stdout.splitlines() if x.startswith("{")]
                rows.append(json.loads(line[-1]) if line else dict(gravity=gravity, n=n, nside=nside, what=what, error=run.stderr[-600:]))
                print(json.dumps(rows[-1]), flush=True)
                (out / "bench.json").write_text(json.dumps(rows, indent=1))


# --------------------------------------------------------------------------- results


def base_pixel_blocks(nside):
    import healpy

    return healpy.ring2nest(nside, np.arange(12 * nside**2)) // nside**2


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum()))


def corr_with_error(a, b, blocks):
    """Correlation of two maps, with a jackknife over the twelve HEALPix base pixels."""
    left = [corr(a[blocks != i], b[blocks != i]) for i in range(12)]
    return corr(a, b), float(np.sqrt(11 / 12 * np.sum((np.array(left) - np.mean(left)) ** 2)))


def cross_correlation(a, b, edges):
    """Coefficient r(k) of two `(n, n, n)` fields in bins of k, with its mode-counting error."""
    k, w, _ = mode_bands(a.shape[0])
    fa, fb = np.fft.rfftn(a), np.fft.rfftn(b)
    idx = np.digitize(k, edges) - 1
    centre, r, err = [], [], []
    for i in range(len(edges) - 1):
        m = idx == i
        count = w[m].sum()
        if count < 4:
            continue
        ab, aa, bb = ((w * np.real(x * np.conj(y)))[m].sum() for x, y in ((fa, fb), (fa, fa), (fb, fb)))
        centre.append((w * k)[m].sum() / count)
        r.append(ab / np.sqrt(aa * bb))
        err.append((1 - r[-1] ** 2) / np.sqrt(count))
    return np.array(centre), np.array(r), np.array(err)


def lattice_imprint(out, n, nside, refine=2, n_fields=64):
    """Shells averaged over fields drawn from the prior: the pattern the particle lattice leaves in every sky.

    Truth and posterior share it, so correlations of maps are taken after subtracting it.
    """
    path = out / f"imprint_n{n}.npz"
    if not path.exists():
        cosmo, cond, _ = survey(n, nside, 2 * nside)
        matter = jax.jit(make_matter(cosmo, cond, refine=refine))
        keys = jax.random.split(jax.random.key(12345), n_fields)
        mean = sum(np.asarray(matter(jax.random.normal(k, (n, n, n), jnp.float32)), np.float64) for k in keys) / n_fields
        np.savez(path, delta=mean, kappa=np.asarray(projections(cosmo, cond)[0]) @ mean)
    return np.load(path)


def summarise(out, tag):
    """Every number of one run, and the arrays its figures need."""
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

    truth, trace, sums = (np.load(out / f"{tag}_{x}.npz") for x in ("truth", "trace", "sums"))
    kept, nside = int(sums["kept"]), int(truth["nside"])
    tr = {k: trace[k][-kept:] for k in trace.files}
    n = truth["z"].shape[0]
    res = dict(tag=tag, kept_per_chain=kept, acceptance=tr["prob"].mean(0).tolist(), step_size=float(tr["eps"][-1, 0]),
               leapfrog_mean=float(tr["n_leap"].mean()), gradients_both_chains=int(2 * trace["n_leap"][:, 0].sum()),
               mean_abs_energy_error=float(np.abs(tr["d_energy"]).mean()))

    def diagnose(x):
        x = np.swapaxes(x, 0, 1).astype(np.float64)
        return dict(rhat=np.atleast_1d(split_gelman_rubin(x)).round(4).tolist(), ess=np.atleast_1d(effective_sample_size(x)).round(0).tolist())

    res["diagnostics"] = {k: diagnose(tr[k]) for k in ("b1", "cells", "power", "low_re", "low_im", "log_like")}
    b1 = tr["b1"].reshape(-1, 2)
    res["b1"] = dict(mean=b1.mean(0).tolist(), sd=b1.std(0).tolist(), pull=((b1.mean(0) - 0.5) / b1.std(0)).tolist())

    chain_z = sums["z"] / kept
    mean_z = chain_z.mean(0)
    k, w, band = mode_bands(n)
    f_true, f_mean = (np.asarray(modes(jnp.asarray(x))) for x in (truth["z"], mean_z))
    var_re = sums["f2"].mean(0) / kept - f_mean.real**2
    var_im = sums["g2"].mean(0) / kept - f_mean.imag**2
    f_chain = [np.asarray(modes(jnp.asarray(c))) for c in chain_z]
    generic = np.zeros(k.shape, bool)
    generic[:, :, 1 : n // 2] = True  # leaves out planes where a mode is its own conjugate
    res["fourier_pulls"], pulls_all = [], []
    for i in range(5):
        for name, cut in (("all", 9.0), ("constrained", 0.7)):
            pulls, gaps, variances = [], [], []
            for part, var in (("real", var_re), ("imag", var_im)):
                m = generic & (band == i) & (var < cut)
                sd = np.sqrt(var[m])
                pulls.append((getattr(f_mean, part)[m] - getattr(f_true, part)[m]) / sd)
                gaps.append((getattr(f_chain[0], part)[m] - getattr(f_chain[1], part)[m]) ** 2)
                variances.append(var[m])
            p, gap, v = (np.concatenate(x) for x in (pulls, gaps, variances))
            if name == "all":
                pulls_all.append(p)
            if p.size > 4:
                res["fourier_pulls"].append(dict(
                    k_range=K_BANDS[i : i + 2].round(4).tolist(), modes=name, count=int(p.size), mean=float(p.mean()),
                    mean_error=float(p.std() / np.sqrt(p.size)), sd=float(p.std()), sd_error=float(p.std() / np.sqrt(2 * p.size)),
                    posterior_variance=float(v.mean()), ess_per_chain_from_chain_gap=float(2 * v.sum() / gap.sum())))

    blocks = base_pixel_blocks(nside)
    kappa, delta = (sums[x].mean(0) / kept for x in ("kappa", "delta"))
    kappa_var = sums["kappa2"].mean(0) / kept - kappa**2
    p = (kappa - truth["kappa"]) / np.sqrt(kappa_var)
    res["kappa_pulls"] = []
    for b in range(2):
        left = np.array([[p[b][blocks != i].mean(), p[b][blocks != i].std()] for i in range(12)])
        e = np.sqrt(11 / 12 * ((left - left.mean(0)) ** 2).sum(0))
        res["kappa_pulls"].append(dict(bin=b + 1, mean=float(p[b].mean()), mean_error=float(e[0]), sd=float(p[b].std()), sd_error=float(e[1])))
    imprint = lattice_imprint(out, n, nside)
    res["r_kappa"] = [corr_with_error(kappa[b] - imprint["kappa"][b], truth["kappa"][b] - imprint["kappa"][b], blocks) for b in range(2)]
    res["r_shell"] = [corr_with_error(delta[s] - imprint["delta"][s], truth["delta"][s] - imprint["delta"][s], blocks) for s in range(delta.shape[0])]
    res["r_kappa_with_imprint"] = [corr(kappa[b], truth["kappa"][b]) for b in range(2)]
    res["r_shell_with_imprint"] = [corr(delta[s], truth["delta"][s]) for s in range(delta.shape[0])]
    res["shell_centres_mpc_h"] = (0.5 * (CHI_EDGES[1:] + CHI_EDGES[:-1]) * H).tolist()

    edges = np.concatenate([[0.5, 1.8, 3.2, 5.0], np.geomspace(5.0, n / 2 * 1.0001, 12)[1:]]) * 2 * np.pi / 3000.0
    kc, r, err = cross_correlation(mean_z, truth["z"], edges)
    q = (np.arange(n) - n / 2) * 3000.0 / n
    chi = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
    inside = (chi > 300) & (chi < 1500)
    _, r_in, _ = cross_correlation(mean_z * inside, truth["z"] * inside, edges)
    _, r_chains, _ = cross_correlation(chain_z[0], chain_z[1], edges)
    res["r_k"] = dict(k=kc.tolist(), r=r.tolist(), error=err.tolist(), r_inside_light_cone=r_in.tolist(), r_between_chain_means=r_chains.tolist())
    return res, dict(mean_z=mean_z, kappa=kappa - imprint["kappa"], kappa_true=truth["kappa"] - imprint["kappa"], pulls=pulls_all, kappa_pull=p[1], trace=trace, truth=truth, kept=kept)


def report(out, n, seeds):
    import healpy
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(Path(__file__).resolve().parents[1] / "docs/assets/narcissus.mplstyle")
    figs = out / "figs"
    figs.mkdir(exist_ok=True)
    summary, plots = [], {}
    for seed in seeds:
        for case in CASES:
            if (out / f"{case}_n{n}_s{seed}_sums.npz").exists() and (out / f"{case}_n{n}_s{seed}_truth.npz").exists():
                res, arrays = summarise(out, f"{case}_n{n}_s{seed}")
                summary.append(res)
                plots[case, seed] = (res, arrays)
    (out / f"summary_n{n}.json").write_text(json.dumps(summary, indent=1))
    first = {c: plots[c, seeds[0]] for c in CASES if (c, seeds[0]) in plots}
    if not first:
        return
    truth = next(iter(first.values()))[1]["truth"]
    label = {"galaxies": "Galaxies only", "shear": "Shear only", "both": "Galaxies and shear"}

    # Slices of the linear density, smoothed alike so the eye compares the same scales.
    cosmo, cond, _ = survey(n, 16, 32)
    k = jnp.asarray(cond["k_lin"])
    pk = theory.linear_matter_power(cosmo, k, 0.0)
    kh, _, _ = mode_bands(n)
    smooth = np.exp(-0.5 * (kh * 40.0) ** 2)

    def picture(z):
        d = np.asarray(nbody.linear_field(jnp.asarray(z), BOX, k, pk))
        return np.fft.irfftn(np.fft.rfftn(d) * smooth, s=d.shape, axes=(0, 1, 2))[:, :, n // 2 + n // 8]

    images = [("Truth", picture(truth["z"]))] + [(label[c], picture(a["mean_z"])) for c, (_, a) in first.items()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.4), constrained_layout=True)
    limit = 2.5 * images[0][1].std()
    height = 3000.0 / 8
    for ax, (title, im) in zip(axes.flat, images):
        h = ax.imshow(im.T, origin="lower", extent=(-1500, 1500, -1500, 1500), cmap="RdBu_r", vmin=-limit, vmax=limit)
        for radius in (300.0, 1500.0):
            if radius > height:
                ax.add_patch(plt.Circle((0, 0), np.sqrt(radius**2 - height**2), fill=False, color="k", lw=0.8, ls="--"))
        ax.set(title=title, xlabel="x [Mpc/h]", ylabel="y [Mpc/h]")
        ax.grid(False)
    fig.colorbar(h, ax=axes, shrink=0.7, label="initial density contrast, scaled to z = 0, smoothed by 40 Mpc/h")
    fig.savefig(figs / "slices.png", dpi=110)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for c, (res, _) in first.items():
        rk = res["r_k"]
        axes[0].errorbar(rk["k"], rk["r"], rk["error"], marker="o", label=label[c])
        axes[1].errorbar(res["shell_centres_mpc_h"], *np.array(res["r_shell"]).T, marker="o", label=label[c])
    axes[0].axvline(np.pi * n / 3000.0, color="0.6", ls=":", lw=1)
    axes[0].axhline(0, color="0.6", lw=0.8)
    axes[0].set(xscale="log", xticks=[0.003, 0.01, 0.03, 0.1], xticklabels=["0.003", "0.01", "0.03", "0.1"], xlabel="k [h/Mpc]", ylabel="r(k), posterior mean against true initial field", title="Initial field, whole box")
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    kernel = truth["to_lens"] / truth["to_lens"].max()
    for b in range(2):
        axes[1].fill_between(first[next(iter(first))][0]["shell_centres_mpc_h"], 0, 0.25 * kernel[b], step="mid", color="0.6", alpha=0.35, lw=0)
    axes[1].set(xlabel="shell distance [Mpc/h]", ylabel="r of the shell's matter map", title="Matter in each shell (grey: where the lenses sit)", ylim=(-0.05, 1))
    axes[0].legend()
    fig.savefig(figs / "correlation.png", dpi=130)

    fig = plt.figure(figsize=(12, 3.3 * len(first)))
    t = next(iter(first.values()))[1]["kappa_true"][1]
    lim = 3 * t.std()
    for i, (c, (res, a)) in enumerate(first.items()):
        for j, (m, name) in enumerate(((t, "true"), (a["kappa"][1], f"{label[c]}: posterior mean"), (a["kappa"][1] - t, "mean minus true"))):
            healpy.mollview(m, fig=fig.number, sub=(len(first), 3, 3 * i + j + 1), min=-lim, max=lim, cmap="RdBu_r", title=name, cbar=j == 0 and i == len(first) - 1, unit="convergence, source bin 2", format="%.3f")
    fig.savefig(figs / "convergence.png", dpi=100)

    fig, axes = plt.subplots(len(first), 6, figsize=(15, 2.7 * len(first)), constrained_layout=True, squeeze=False)
    x = np.linspace(-4.5, 4.5, 46)
    for row, (c, (res, a)) in zip(axes, first.items()):
        names = [f"k = {K_BANDS[i]:.3f}-{K_BANDS[i + 1]:.3f}" for i in range(5)] + ["convergence, bin 2"]
        for ax, p, name in zip(row, a["pulls"] + [a["kappa_pull"]], names):
            ax.hist(p, bins=x, density=True, alpha=0.6)
            ax.plot(x, np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi), color="k", lw=1)
            ax.set_title(f"{name}\nmean {p.mean():.2f}, sd {p.std():.2f}", fontsize=9)
            ax.set_xlabel("pull")
        row[0].set_ylabel(label[c])
    fig.savefig(figs / "pulls.png", dpi=110)

    fig, axes = plt.subplots(len(first), 4, figsize=(15, 2.8 * len(first)), constrained_layout=True, squeeze=False)
    for row, (c, (res, a)) in zip(axes, first.items()):
        tr = a["trace"]
        start = len(tr["b1"]) - a["kept"]
        for ax, y, name in zip(row, (tr["b1"][:, :, 0], tr["b1"][:, :, 1], tr["low_re"][:, :, 0], tr["log_like"]),
                               ("b1, lens bin 1", "b1, lens bin 2", "a mode at the box scale", "log likelihood")):
            ax.plot(y, lw=0.7)
            ax.axvline(start, color="0.5", ls="--", lw=0.8)
            if name.startswith("b1"):
                ax.axhline(0.5, color="k", lw=0.8)
            if name == "log likelihood":
                ax.set_ylim(np.percentile(y[start:], 0.1) - 50, np.percentile(y[start:], 99.9) + 50)
            ax.set(title=name, xlabel="iteration (dashed: warm-up ends)")
        row[0].set_ylabel(label[c])
    fig.savefig(figs / "traces.png", dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=("check", "bench", "bench-one", "lattice", "sample", "report"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=CASES, default="both")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--nside", type=int, default=32)
    p.add_argument("--lmax", type=int, default=64)
    p.add_argument("--seed", type=int, nargs="+", default=[5])
    p.add_argument("--warm", type=int, default=150)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--minutes", type=float, default=50.0)
    p.add_argument("--refine", type=int, default=2)
    p.add_argument("--map-steps", type=int, default=1000)
    p.add_argument("--bench", nargs=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.task == "check":
        check_sampler(a.out)
        check(a.out)
    elif a.task == "bench":
        bench(a.out, ((64, 16), (128, 32), (256, 64)))
    elif a.task == "lattice":
        lattice(a.out, ((64, 16, (1, 2, 4)), (128, 32, (1, 2))))
    elif a.task == "bench-one":
        gravity, n, nside, what = a.bench
        print(json.dumps(bench_one(gravity, int(n), int(nside), what)), flush=True)
    elif a.task == "sample":
        for seed in a.seed:
            sample(a.out, a.case, a.n, a.nside, a.lmax, seed, a.warm, a.draws, a.minutes, a.refine, a.map_steps)
    else:
        report(a.out, a.n, a.seed)


if __name__ == "__main__":
    main()
