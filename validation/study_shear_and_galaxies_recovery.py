"""What shear adds to galaxies about the initial density field, at a size a CPU can sample.

The mock survey is that of `study_initial_density_recovery.py` (twelve shells, two lens bins,
two source bins) with 32 cells a side, 27 particles per cell and the library's ramped shells.

    python validation/study_shear_and_galaxies_recovery.py check  --out DIR
    python validation/study_shear_and_galaxies_recovery.py linear --out DIR
    python validation/study_shear_and_galaxies_recovery.py sample --out DIR --case both --seed 1

`linear` replaces gravity by linear growth, for which the posterior is a known Gaussian, and
averages over many skies. `sample` draws from the posterior of the full model (2LPT, reduced
shear, free lens biases) by Metropolis-adjusted Hamiltonian Monte Carlo, in coordinates where
the linear posterior is a unit Gaussian; the linear solution sets the speed of the sampler,
not its answer.
"""

import argparse
import json
from pathlib import Path
import time

import study_initial_density_recovery as study  # enables x64

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.sparse

from narcissus.cosmology import theory
from narcissus.fields import nbody

N, NSIDE, LMAX, REFINE = 32, 8, 16, 3
NPIX, NLM = 12 * NSIDE**2, (LMAX + 1) ** 2
CASES = ("galaxies", "shear", "both")
B1 = 0.5
K_EDGES = np.array([0.0015, 0.005, 0.010, 0.016, 0.022, 0.028, 0.0335])  # h/Mpc, to the Nyquist frequency


def pixel_response(fine=1024):
    """Share of a uniform sky that `healpix_interp_weights` gives each pixel, over the mean.

    The weights interpolate; they do not divide the sphere into equal areas. At nside 8 the
    shares scatter by 1.9%, against 0.7% of shot noise in a lens map.
    """
    out = np.zeros(NPIX)
    for i in range(0, 12 * fine**2, 2**20):
        theta, phi = hp.pix2ang(fine, np.arange(i, min(i + 2**20, 12 * fine**2)))
        pix, w = nbody.healpix_interp_weights(jnp.asarray(theta), jnp.asarray(phi), NSIDE)
        out += np.bincount(np.asarray(pix).ravel(), np.asarray(w).ravel(), NPIX)
    return out / out.mean()


class Setup:
    """Geometry, weights and matrices shared by every run."""

    def __init__(self):
        self.cosmo, cond, self.theta = study.survey(N, NSIDE, LMAX)
        cond["ramp"] = study.RAMP
        cond["shells"] = nbody.shell_windows(self.cosmo, cond["chi_edges"], ramp=study.RAMP)
        self.cond = cond
        self.k, self.bg = jnp.asarray(cond["k_lin"]), nbody.background(self.cosmo)
        self.pk = theory.linear_matter_power(self.cosmo, self.k, 0.0)
        shells = study.threextwopt._shells(cond)
        cells = nbody.ramp_centres(cond["chi_edges"], study.RAMP) * (100.0 * self.cosmo.h / theory.C_KMS)
        self.to_kappa = np.asarray(study.lensing.born_tomographic_convergence(
            self.cosmo, shells, jnp.eye(len(shells)), cond["z_nz"], cond["nz"], chi_edges=cells))
        self.to_lens = np.asarray(theory.partition_nz(cond["z_lens"], cond["nz_lens"], shells, method="restrict", normalize=True).T)
        self.matrices = tuple(m.astype(jnp.float64) for m in study.harmonic_matrices(NSIDE, LMAX))
        self.like = study.make_likelihood(cond, (jnp.asarray(self.to_kappa), jnp.asarray(self.to_lens)), self.matrices)
        self.mean_counts = study.NGAL_LENS * 148510660.5 / NPIX
        self.response = pixel_response()
        # The mean shells over fields drawn from the prior: the lattice's pattern, smeared by the
        # displacements. The pattern of the lattice at rest is 1.7 times stronger, and removing that
        # one from the data biases the linear fit.
        draws = [jax.random.normal(jax.random.key(500 + i), (N,) * 3, jnp.float64) for i in range(8)]
        matter = jax.jit(self.matter)
        self.pattern = np.mean([np.asarray(matter(sign * z)) for z in draws for sign in (1.0, -1.0)], axis=0)

    def matter(self, z):
        linear = study.refine_lattice(nbody.linear_field(z, study.BOX, self.k, self.pk), REFINE)
        delta = nbody.lpt_shells(self.cosmo, linear, box_size=study.BOX, chi_edges=self.cond["chi_edges"], nside=NSIDE,
                                 ramp=study.RAMP, observer=self.cond["observer"], periodic=False)
        return (1.0 + delta) / self.response - 1.0

    def linear_operator(self):
        """`rows(w)`: the rows `w @ d(shells)/dz` for weights `w` `(R, S, npix)`, in linear theory.

        Sites of the fine lattice stay put and carry `D1 delta`; each is shared among shells
        and pixels as a particle is.
        """
        m, box = REFINE * N, study.BOX
        x = np.stack(np.meshgrid(*[np.arange(m) * box / m] * 3, indexing="ij"), -1).reshape(-1, 3) - box / 2
        chi = np.linalg.norm(x, axis=1)
        edges = self.cond["chi_edges"]
        near = np.flatnonzero((chi > edges[0]) & (chi < edges[-1]))
        x, chi = x[near], chi[near]
        pix, w = nbody.healpix_interp_weights(jnp.arccos(jnp.asarray(x[:, 2] / chi)),
                                              jnp.mod(jnp.arctan2(x[:, 1], x[:, 0]), 2 * np.pi), NSIDE)
        c = nbody.ramp_centres(edges, study.RAMP)
        rise = np.stack([study._rise(chi, ci, study.RAMP, np) for ci in c])
        grid = np.linspace(edges[0], edges[-1], 200001)
        up = np.stack([study._rise(grid, ci, study.RAMP, np) for ci in c])
        mean = np.trapezoid((up[:-1] - up[1:]) * grid**2, grid, axis=1) * 4 * np.pi / NPIX * (m / box) ** 3
        growth = np.asarray(self.bg.at(self.bg.d1, self.bg.a_of_chi(jnp.asarray(chi))))
        share = (rise[:-1] - rise[1:]) / mean[:, None] * growth
        s, i = np.nonzero(share)
        paint = scipy.sparse.csr_matrix(
            ((share[s, i][:, None] * np.asarray(w)[i] / self.response[np.asarray(pix)[i]]).ravel(), ((s[:, None] * NPIX + np.asarray(pix)[i]).ravel(), np.repeat(near[i], 4))),
            shape=(len(mean) * NPIX, m**3))
        field = jax.jit(lambda z: study.refine_lattice(nbody.linear_field(z, box, self.k, self.pk), REFINE).ravel())
        adjoint = jax.jit(jax.vmap(lambda f: jax.vjp(field, jnp.zeros((N,) * 3))[1](f)[0].ravel()))

        def rows(weights):
            out = np.empty((len(weights), N**3))
            for i in range(0, len(weights), 32):
                out[i : i + 32] = adjoint(jnp.asarray((paint.T @ weights[i : i + 32].reshape(-1, paint.shape[0]).T).T))
            return out

        return rows, lambda z: (paint @ np.asarray(field(jnp.asarray(z)))).reshape(-1, NPIX)

    def data_weights(self, case):
        """Shell weights `(R, S, npix)` of the whitened data of `case`, whose noise is a unit Gaussian."""
        out = []
        if case != "shear":
            for b in range(2):
                scale = np.sqrt(self.mean_counts) * (1.0 + B1)
                out.append(scale * self.to_lens[b][None, :, None] * np.eye(NPIX)[:, None, :])
        if case != "galaxies":
            root = self.shear_root()[0]
            out += [self.to_kappa[b][None, :, None] * (root @ np.asarray(self.matrices[0]))[:, None, :] for b in range(2)]
        return np.concatenate(out)

    def shear_root(self):
        """Square root of the information of a shear map about its convergence harmonics, and the whitened data's matrix."""
        synth = np.asarray(self.matrices[1])[1:].reshape(2 * NPIX, NLM) / self.cond["sigma_e"]
        value, vec = np.linalg.eigh(synth.T @ synth)
        keep = value > 1e-8 * value.max()  # the monopole and dipole leave no shear
        root = (vec[:, keep] * np.sqrt(value[keep])).T
        return root, (vec[:, keep] / np.sqrt(value[keep])).T @ synth.T / self.cond["sigma_e"]

    def whiten(self, data, case):
        """`(y, pattern)`: the data of `case` are `y = J z + (1 + b1) pattern + unit noise` in linear theory."""
        y, pattern = [], []
        if case != "shear":
            y += [(np.asarray(data["lens"][b]) - self.mean_counts) / np.sqrt(self.mean_counts) for b in range(2)]
            pattern += [np.sqrt(self.mean_counts) * self.to_lens[b] @ self.pattern for b in range(2)]
        if case != "galaxies":
            to_data, still = self.shear_root()[1], np.asarray(self.like["shear_model"](jnp.asarray(self.pattern)))
            y += [to_data @ (np.asarray(data["shear"][b]) - still[b]).ravel() for b in range(2)]
            pattern += [np.zeros(len(to_data)) for b in range(2)]
        return np.concatenate(y), np.concatenate(pattern)


def shell_harmonics():
    """Weights `(S, NLM)` functionals: real spherical harmonics of each shell's map, `(NLM, npix)`, and their multipoles."""
    theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
    from scipy.special import sph_harm_y

    rows, ells = [], []
    for ell in range(LMAX + 1):
        for m in range(ell + 1):
            y = sph_harm_y(ell, m, theta, phi)
            for part in ((y.real,) if m == 0 else (np.sqrt(2) * y.real, np.sqrt(2) * y.imag)):
                rows.append(part * 4 * np.pi / NPIX)
                ells.append(ell)
    return np.array(rows), np.array(ells)


def fourier_correlation(mean, truth):
    """`r(k)` of two fields over the whole box in the bands `K_EDGES`."""
    k, weight, _ = study.mode_bands(N)
    a, b = np.fft.rfftn(np.reshape(mean, (N,) * 3)), np.fft.rfftn(np.reshape(truth, (N,) * 3))
    out = []
    for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]):
        s = weight * ((k >= lo) & (k < hi))
        out.append(np.sum(s * (a * b.conj()).real) / np.sqrt(np.sum(s * abs(a) ** 2) * np.sum(s * abs(b) ** 2)))
    return out


def scores(setup, mean_z, mean_shells, true_z, true_shells):
    """Correlations of posterior mean and truth: field, convergence, each shell, and steps between neighbouring shells."""
    corr = lambda a, b: [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(a, b)]
    return dict(r_k=fourier_correlation(mean_z, true_z), kappa=corr(setup.to_kappa @ mean_shells, setup.to_kappa @ true_shells),
                shells=corr(mean_shells, true_shells), steps=corr(np.diff(mean_shells, axis=0), np.diff(true_shells, axis=0)))


def fixed_numbers(prior, post):
    """`trace(1 - post / prior)` of `(S, S)` covariances: how many radial numbers the data fix."""
    return float(np.trace(np.eye(len(prior)) - np.linalg.solve(prior, post)))


BANDS_ELL = ((2, 3), (4, 10), (11, 16))


def linear(out, n_skies=40):
    """The Gaussian posterior of the linear model, for `n_skies` skies."""
    setup = Setup()
    rows, shells_of = setup.linear_operator()
    harm, ells = shell_harmonics()
    n_shells = len(setup.to_kappa[0])
    # T holds every shell's harmonics as functionals of the field.
    result = dict(shell_centres=(0.5 * (setup.cond["chi_edges"][1:] + setup.cond["chi_edges"][:-1]) * study.H).tolist(),
                  to_lens=setup.to_lens.tolist(), to_kappa=setup.to_kappa.tolist(), k_edges=K_EDGES.tolist(), bands_ell=BANDS_ELL)
    t = rows(np.concatenate([np.eye(n_shells)[s][None, :, None] * harm[:, None, :] for s in range(n_shells)]))
    prior = t @ t.T
    pick = lambda c, ell: sum(c[np.ix_(i, i)] for i in [np.flatnonzero(ells == ell)[m] + len(ells) * np.arange(n_shells) for m in range(2 * ell + 1)]) / (2 * ell + 1)
    result["prior_shell_covariance"] = {ell: pick(prior, ell).tolist() for ell in range(2, LMAX + 1)}
    skies = np.random.default_rng(100).standard_normal((n_skies, N**3))
    for case in CASES:
        j = rows(setup.data_weights(case))
        gram = j @ j.T
        gain = np.linalg.solve(gram + np.eye(len(gram)), np.eye(len(gram)))
        tj = t @ j.T
        post = prior - tj @ gain @ tj.T
        per_ell = {ell: fixed_numbers(pick(prior, ell), pick(post, ell)) for ell in range(2, LMAX + 1)}
        sky_scores = []
        noise = np.random.default_rng(200).standard_normal((n_skies, 6000))
        for z, e in zip(skies, noise):
            mean = j.T @ (gain @ (j @ z + e[: len(j)]))
            sky_scores.append(scores(setup, mean, shells_of(mean.reshape((N,) * 3)), z, shells_of(z.reshape((N,) * 3))))
        value = np.linalg.eigvalsh(gram)
        result[case] = dict(
            modes_fixed_in_all=float(np.sum(value / (1 + value))), rows=len(j), largest_curvature=float(value[-1]),
            radial_numbers_fixed=per_ell,
            radial_numbers_fixed_bands=[float(np.average([per_ell[l] for l in range(a, b + 1)], weights=[2 * l + 1 for l in range(a, b + 1)])) for a, b in BANDS_ELL],
            posterior_shell_covariance={ell: pick(post, ell).tolist() for ell in range(2, LMAX + 1)},
            mean={k: np.mean([s[k] for s in sky_scores], axis=0).tolist() for k in sky_scores[0]},
            sky_scatter={k: np.std([s[k] for s in sky_scores], axis=0, ddof=1).tolist() for k in sky_scores[0]},
            skies={k: [s[k] for s in sky_scores] for k in sky_scores[0]},
        )
        print(case, json.dumps({k: result[case][k] for k in ("modes_fixed_in_all", "largest_curvature", "radial_numbers_fixed_bands", "mean")}), flush=True)
    (out / "linear.json").write_text(json.dumps(result))


def check(out):
    """The likelihood, the linear operator and the shells against their originals; time per gradient."""
    setup = Setup()
    z = jax.random.normal(jax.random.key(1), (N,) * 3, jnp.float64)
    old = (1.0 + study.make_matter(setup.cosmo, setup.cond, refine=REFINE)(z)) / setup.response - 1.0
    new = setup.matter(z)
    report = dict(library_against_study_shells_max=float(jnp.abs(old - new).max()))
    _, shells_of = setup.linear_operator()
    small = 1e-3
    odd = np.asarray((setup.matter(small * z) - setup.matter(-small * z)) / (2 * small))
    lin = shells_of(z)
    full = np.asarray(new)
    report["linear_operator_against_2lpt_corr"] = dict(
        full_field=np.diag(np.corrcoef(lin, full)[:12, 12:]).round(4).tolist(), small_field=np.diag(np.corrcoef(lin, odd)[:12, 12:]).round(4).tolist())
    report["slope_of_2lpt_on_linear"] = [float(a @ b / (a @ a)) for a, b in zip(lin, full)]
    report["lattice_lens_map_rms_over_shot"] = (setup.to_lens @ np.asarray(setup.matter(1e-8 * z))).std(axis=1).tolist(), float(setup.mean_counts**-0.5)
    _, data = make_data(setup, 1)
    logp = jax.jit(jax.value_and_grad(lambda z: setup.like["log_lens"](setup.matter(z), jnp.full(2, B1), data["lens"]) + setup.like["log_shear"](setup.matter(z), data["shear"])))
    logp(z)
    t = time.perf_counter()
    for _ in range(5):
        jax.block_until_ready(logp(z))
    report["seconds_per_gradient"] = (time.perf_counter() - t) / 5
    print(json.dumps(report, indent=1))
    (out / "check.json").write_text(json.dumps(report, indent=1))


def make_data(setup, seed):
    """True field and noisy counts and shear maps of the full model."""
    k1, k2, k3 = jax.random.split(jax.random.key(seed), 3)
    z = jax.random.normal(k1, (N,) * 3, jnp.float64)
    delta = setup.matter(z)
    mu, var = setup.like["lens_model"](delta, jnp.full(2, B1))
    shear = setup.like["shear_model"](delta)
    return z, dict(lens=mu + jnp.sqrt(var) * jax.random.normal(k2, mu.shape), shear=shear + setup.cond["sigma_e"] * jax.random.normal(k3, shear.shape))


def linear_bias(gram, y, pattern, scale_of):
    """Lens biases that maximise the linear model's marginal likelihood, their errors, and the coefficients of the mean field.

    A row of the linear data scales as `(1 + b1) / (1 + B1)`. `coefficients(b1)` are those of
    the posterior mean field in the rows of the linear operator.
    """
    def solve(b1):
        s = scale_of(b1)
        c, low = scipy.linalg.cho_factor(s[:, None] * gram * s + np.eye(len(s)), lower=True)
        left = y - s * (1.0 + B1) * pattern
        x = scipy.linalg.cho_solve((c, low), left)
        return 0.5 * left @ x + np.log(np.diag(c)).sum() + 2.0 * np.sum((b1 - 0.5) ** 2), s * x

    b, h = np.full(2, B1), 0.02
    for _ in range(4):
        f0, e = solve(b)[0], h * np.eye(2)
        up, down = [solve(b + d)[0] for d in e], [solve(b - d)[0] for d in e]
        grad = (np.array(up) - down) / (2 * h)
        hess = np.diag((np.array(up) + down - 2 * f0) / h**2)
        hess[0, 1] = hess[1, 0] = (solve(b + e.sum(0))[0] + solve(b - e.sum(0))[0] - np.sum(up) - np.sum(down) + 2 * f0) / (2 * h**2)
        move = np.clip(np.linalg.solve(hess, grad), -0.15, 0.15)
        b = b - move
        if np.abs(move).max() < 1e-3:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(hess))), lambda b1: solve(b1)[1]


def sample(out, case, seed, n_warm, n_draws, minutes):
    """Two chains from draws of the linear posterior, with biases three standard deviations to either side."""
    t0 = time.perf_counter()
    setup = Setup()
    z_true, data = make_data(setup, seed)
    rows, _ = setup.linear_operator()
    j, (y, pattern) = rows(setup.data_weights(case)), setup.whiten(data, case)
    gram = j @ j.T
    has_bias = case != "shear"
    b_centre, b_sd = np.full(2, 0.5), np.full(2, 0.5)
    along = np.zeros((2, N**3))
    if has_bias:
        lens = [np.isin(np.arange(len(j)) // NPIX, [b]) for b in range(2)]
        b_centre, b_sd, coefficients = linear_bias(gram, y, pattern, lambda b1: 1.0 + sum(l * (b - B1) / (1.0 + B1) for l, b in zip(lens, b1)))
        mean = j.T @ coefficients(b_centre)
        along = np.stack([j.T @ (coefficients(b_centre + d) - coefficients(b_centre - d)) for d in 0.01 * np.eye(2)]) / 0.02
    else:
        mean = j.T @ np.linalg.solve(gram + np.eye(len(j)), y)
    value, u = np.linalg.eigh(gram)
    keep = value > 0.2  # directions the data hardly touch are left to the prior's own scale
    value, u = value[keep], u[:, keep]
    # Orthonormal directions the data see. In single precision: they shape the coordinates, and any
    # fixed shape samples the same posterior, whose density is evaluated at `z` in double.
    v = jnp.asarray((u / np.sqrt(value)).T @ j, dtype=jnp.float32)
    shrink = jnp.asarray(1.0 / np.sqrt(1 + value) - 1.0, dtype=jnp.float32)
    mean_j, along_j, b_centre_j, b_sd_j = (jnp.asarray(a) for a in (mean, along, b_centre, b_sd))
    print(f"[{time.perf_counter() - t0:5.0f}s] {case} s{seed}: linear b1 {b_centre.round(4)} +- {b_sd.round(4)}, {len(value)} directions", flush=True)

    def field(xi, u):
        """The linear posterior is close to a unit Gaussian in `(xi, u)`; the field's amplitude follows the bias."""
        flat = xi.ravel()
        seen = v.T @ (shrink * (v @ flat.astype(jnp.float32)))
        return (flat + seen.astype(jnp.float64) + mean_j + (b_sd_j * u) @ along_j).reshape((N,) * 3)

    def rest(xi, u):
        """Log posterior plus the unit Gaussian the integrator solves exactly."""
        z, b1 = field(xi, u), b_centre_j + b_sd_j * u
        delta = setup.matter(z)
        out = 0.5 * (jnp.sum(xi**2) + jnp.sum(u**2) - jnp.sum(z**2)) - 0.5 * jnp.sum((b1 - 0.5) ** 2) / 0.25
        if has_bias:
            out = out + setup.like["log_lens"](delta, b1, data["lens"])
        if case != "galaxies":
            out = out + setup.like["log_shear"](delta, data["shear"])
        return out

    grad_fn = jax.value_and_grad(rest, argnums=(0, 1))
    grad_jit = jax.jit(grad_fn)
    harm, ells = shell_harmonics()

    @jax.jit
    def step(key, q, ll, g, eps, n_leap):
        return study.hmc_step(grad_fn, key, q, ll, g, eps, n_leap)

    @jax.jit
    def look(q):
        z = field(*q)
        return z, setup.matter(z), v @ z.ravel().astype(jnp.float32)

    chains = []
    for c in range(2):
        key = jax.random.key(1000 * seed + c)
        q = (jax.random.normal(jax.random.fold_in(key, 0), (N,) * 3, jnp.float64), jnp.full(2, 3.0 if c else -3.0))
        ll, g = grad_jit(*q)
        log_eps, rng = np.log(0.3), np.random.default_rng(1000 * seed + c)
        tr = dict(b1=[], ll=[], prob=[], eps=[], cells=[], power=[], seen=[], alm=[])
        sum_z, sum_z2, sum_s, sum_s2, kept = 0.0, 0.0, 0.0, 0.0, 0
        for i in range(n_warm + n_draws):
            eps = np.exp(log_eps)
            n_leap = max(1, int(round(1.5 * rng.uniform(0.6, 1.4) / eps)))
            (q, ll, g), prob, _ = step(jax.random.fold_in(key, i + 1), q, ll, g, jnp.asarray(eps), n_leap)
            if i < n_warm:
                log_eps = min(log_eps + (float(prob) - 0.8) / np.sqrt(1 + i / 3), np.log(1.0))
                if i % 10 == 0:
                    print(f"[{time.perf_counter() - t0:5.0f}s] {case} s{seed} chain {c} warm-up {i}: accept {float(prob):.2f} eps {eps:.3f} steps {n_leap} b1 {np.asarray(b_centre + b_sd * np.asarray(q[1])).round(3)} ll {float(ll):.1f}", flush=True)
                continue
            z, s, seen = (np.asarray(a) for a in look(q))
            sum_z, sum_z2, sum_s, sum_s2, kept = sum_z + z, sum_z2 + z**2, sum_s + s, sum_s2 + s**2, kept + 1
            low = np.fft.rfftn(z)[:2, :2, :2].ravel()[1:]
            for name, x in (("b1", np.asarray(b_centre + b_sd * np.asarray(q[1]))), ("ll", float(ll)), ("prob", float(prob)), ("eps", eps), ("cells", z.ravel()[::1700]),
                            ("power", np.concatenate([low.real, low.imag])), ("seen", seen), ("alm", (harm @ s.T).T)):
                tr[name].append(x)
            if (time.perf_counter() - t0) / 60 > minutes * (c + 1) / 2:
                break
        print(f"[{time.perf_counter() - t0:5.0f}s] {case} s{seed} chain {c}: kept {kept}, accept {np.mean(tr['prob']):.2f}, eps {eps:.3f}, b1 {np.mean(tr['b1'], 0).round(4)} +- {np.std(tr['b1'], 0).round(4)}", flush=True)
        chains.append(dict(z=sum_z / kept, z2=sum_z2 / kept, s=sum_s / kept, s2=sum_s2 / kept, kept=kept, **{k: np.array(x) for k, x in tr.items()}))
    true_shells = np.asarray(setup.matter(z_true))
    np.savez(out / f"{case}_s{seed}.npz", z_true=z_true, true_shells=true_shells, curvature=value, ells=ells,
             true_seen=np.asarray(v @ z_true.ravel().astype(jnp.float32)), true_alm=(harm @ true_shells.T).T,
             linear_mean=mean.reshape((N,) * 3), linear_b1=b_centre, linear_b1_sd=b_sd, v=np.asarray(v), to_kappa=setup.to_kappa,
             **{f"{k}_{c}": x for c, chain in enumerate(chains) for k, x in chain.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("check", "linear", "sample"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=CASES, default="both")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--warm", type=int, default=40)
    p.add_argument("--draws", type=int, default=300)
    p.add_argument("--minutes", type=float, default=60.0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "sample":
        sample(a.out, a.case, a.seed, a.warm, a.draws, a.minutes)
    else:
        {"check": check, "linear": linear}[a.what](a.out)
