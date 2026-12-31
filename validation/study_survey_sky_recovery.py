"""Recover the initial field from lens counts and shear on part of the sky.

    python validation/study_survey_sky_recovery.py rows    --out DIR [--tag NAME] [options of the model]
    python validation/study_survey_sky_recovery.py targets --out DIR
    python validation/study_survey_sky_recovery.py mock    --out DIR --seed 1 --kind twin|particle
    python validation/study_survey_sky_recovery.py sample  --out DIR --seed 1 --kind twin --case both

`rows` stores the derivative of every datum with respect to the field in linear theory; with `targets`
(maps whose recovery is scored) it gives the Gaussian posterior for any case and any number of skies.
`sample` runs four chains of Metropolis-adjusted Hamiltonian Monte Carlo on the second-order model, in
coordinates where the Gaussian posterior is a unit normal. That choice sets the speed, not the answer.
"""

import argparse
import json
from pathlib import Path
import pickle
import time

import survey_sky as sky

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

FOLDER = Path("/mnt/calum/work/narcissus_survey_sky")
K_EDGES = np.array([0.0015, 0.005, 0.010, 0.016, 0.022, 0.028, 0.0335])  # h/Mpc
N_CELL = sky.N**3


def make_survey(out, keep=True, cap=False, **model):
    """The survey for the UNIONS outline (or for a round cap with as many pixels), from disk when these options were built before."""
    pix, cover, part = sky.cap_pixels() if cap else sky.unions_pixels()
    if not keep:
        return sky.Survey(pix, sky.harmonic_tables(FOLDER / "tables.npz"), frac=cover, **model), part
    name = FOLDER / ("survey_" + "_".join(f"{k}{float(v):g}" for k, v in sorted(model.items())) + ".pkl")
    if name.exists():
        with name.open("rb") as f:
            survey = pickle.load(f)
    else:
        survey = sky.Survey(pix, sky.harmonic_tables(FOLDER / "tables.npz"), frac=cover, **model)
        with name.open("wb") as f:
            pickle.dump(survey, f, protocol=5)
    return survey, part


def target_matrix(survey):
    """Linear maps to score: far-bin convergence of the whole sky at nside 16, and matter in 15 shells at nside 8 inside the survey."""
    chi, d = sky.rays(None, (0.0, sky.CHI_MAX))
    kern = survey.kern
    growth = np.interp(chi, kern.chi, kern.d1)
    dirs = np.stack(hp.pix2vec(sky.NSIDE, np.arange(sky.NPIX)), -1)
    kappa = sky.read_matrix(dirs, chi, (kern.at(kern.w_kappa, chi) * d * growth)[1:])
    inside = np.zeros(sky.NPIX)
    inside[survey.pixels] = 1
    coarse = np.flatnonzero(hp.ud_grade(inside, 8) >= 0.75)
    shells = np.stack([(chi > a) & (chi < b) for a, b in zip(sky.SHELL_EDGES[:-1], sky.SHELL_EDGES[1:])]).astype(float)
    shells *= growth / shells.sum(1, keepdims=True)
    child = hp.nest2ring(16, (hp.ring2nest(8, coarse)[:, None] * 4 + np.arange(4)).ravel())
    fine = sky.read_matrix(np.stack(hp.pix2vec(16, child), -1), chi, shells)
    mean = sky.scipy.sparse.kron(sky.scipy.sparse.eye(15 * len(coarse)), np.full((1, 4), 0.25)).tocsr()
    return sky.scipy.sparse.vstack([kappa, mean @ fine]).tocsr(), coarse


def rows(out, tag, model, powers, mocks=()):
    """Rows and noise of one model; also the `mocks`, as `(kind, seed)`, so that the survey need not be stored."""
    t = time.time()
    survey, _ = make_survey(out, keep=False, **model)
    for kind, seed in mocks:
        mock(out, seed, kind, survey)
        print("mock", kind, seed, f"{time.time() - t:.0f}s", flush=True)
    for power in powers:
        name = {1: "rows", 2: "second"}[power]
        j = survey.linear_rows(np.eye(6 * survey.n), (0.0, 0.0), power)
        np.save(out / f"{name}_{tag}.npy", j.astype(np.float32))
    np.savez(out / f"cov_{tag}.npz", cov=survey.cov, noise=survey.noise, k=np.asarray(survey.k), pk=np.asarray(survey.pk))
    print(tag, j.shape, f"{time.time() - t:.0f}s", flush=True)


def targets(out):
    survey, _ = make_survey(out, unresolved=False)
    op, coarse = target_matrix(survey)
    j = survey.functional_rows(op.T.tocsr())
    np.save(out / "targets.npy", j.astype(np.float32))
    np.save(out / "targets_coarse.npy", coarse)


def mock_name(out, seed, kind):
    return out / f"mock_{kind}_s{seed}.npz"


def mock(out, seed, kind, survey, b1=(sky.B1, sky.B1)):
    """`twin` data come from the fit model and its own noise; `particle` data from displaced particles."""
    rng = np.random.default_rng(1000 + seed)
    z = rng.standard_normal((sky.N,) * 3)
    if kind == "twin":
        y = survey.model(z, np.array(b1)) + np.linalg.cholesky(survey.cov) @ rng.standard_normal(6 * survey.n)
    else:
        velocity = "rsd" in kind
        maps = sky.particle_maps(z, survey.kern, seed=seed, velocity=velocity, n_field=(6 if "fine" in kind else 3) * sky.N)
        y = sky.observe(survey, maps, np.array(b1), 2000 + seed, velocity=velocity, far_seed=3000 + seed)
        np.savez(out / f"maps_{kind}_s{seed}.npz", maps=maps)
    np.savez(mock_name(out, seed, kind), z=z, y=y, b1=np.array(b1))


class Fast:
    """Likelihood of the second-order model from stored matrices: data = rows @ z + second @ w, `w` the second-order density.

    Each block of the data (lens 1, lens 2, shear) keeps the combinations in which the linear signal has more
    than `cut` of the noise variance.
    """

    def __init__(self, out, tag, case, y, cut=1e-3):
        name = out / f"fast_{tag}_{case}.pkl"
        if not name.exists():
            made = self._compress(out, tag, case, cut)
            with name.open("wb") as f:
                pickle.dump(made, f, protocol=5)
            del made
        with name.open("rb") as f:
            f = pickle.load(f)
        self.white, self.a1, self.a2, self.left, self.scaled, self.overlap = (f[k] for k in ("white", "a1", "a2", "left", "scaled", "overlap"))
        self.y = self.white @ y[f["rows"]]
        k, pk = jnp.asarray(f["k"]), jnp.asarray(f["pk"])
        self._w = jax.jit(jax.vmap(lambda z: sky.second_order(z, k, pk)))
        self._pull = jax.jit(jax.vmap(lambda z, g: jax.vjp(lambda x: sky.second_order(x, k, pk), z)[1](g)[0]))

    @staticmethod
    def _compress(out, tag, case, cut):
        stored = np.load(out / f"cov_{tag}.npz")
        cov = stored["cov"]
        n = len(cov) // 6
        r = {"galaxies": np.arange(2 * n), "shear": np.arange(2 * n, 6 * n), "both": np.arange(6 * n)}[case]
        white = scipy.linalg.solve_triangular(np.linalg.cholesky(cov[np.ix_(r, r)]), np.eye(len(r)), lower=True)
        first, second = (np.load(out / f"{name}_{tag}.npy", mmap_mode="r") for name in ("rows", "second"))
        spans = ([] if case == "shear" else [(0, n), (n, 2 * n)]) + ([] if case == "galaxies" else [(2 * n, 6 * n)])
        a1, a2, left, scaled = [], [], [], []
        for lo, hi in spans:
            root = np.linalg.cholesky(cov[lo:hi, lo:hi])
            inverse = scipy.linalg.solve_triangular(root, np.eye(hi - lo), lower=True)
            x = np.array(first[lo:hi])
            scale = 1.0 + sky.B1 if hi <= 2 * n else 1.0
            value, u = np.linalg.eigh(inverse @ (x @ x.T).astype(np.float64) @ inverse.T * scale**2)
            u = u[:, value > cut]
            to = (u.T @ inverse).astype(np.float32)
            a1.append(to @ x)
            a2.append(to @ np.array(second[lo:hi]))
            place = np.zeros((6 * n, u.shape[1]))
            place[lo:hi] = root @ u
            left.append(white @ place[r])
            scaled.append(hi <= 2 * n)
        whole = np.concatenate(a1)
        return dict(white=white, a1=a1, a2=a2, left=left, scaled=scaled, overlap=(whole @ whole.T).astype(np.float64), rows=r, k=stored["k"], pk=stored["pk"])

    def signal(self, z):
        """Block amplitudes `(rows, chains)` at `1 + b1 = 1` for fields `(chains, N^3)`."""
        w = np.asarray(self._w(jnp.asarray(z.reshape((-1,) + (sky.N,) * 3)))).reshape(len(z), -1).T.astype(np.float32)
        x = z.T.astype(np.float32)
        return [(a @ x + b @ w).astype(np.float64) for a, b in zip(self.a1, self.a2)]

    def __call__(self, z, b1):
        """Log likelihood `(chains,)` and its derivatives with respect to fields `(chains, N^3)` and biases `(chains, 2)`."""
        s, f = self.signal(z), iter((1 + b1).T)
        scale = [next(f) if on else np.ones(len(z)) for on in self.scaled]
        resid = self.y[:, None] - sum(l @ (q * x) for q, l, x in zip(scale, self.left, s))
        back = [l.T @ resid for l in self.left]
        gz = sum((q * x).astype(np.float32).T @ a for q, x, a in zip(scale, back, self.a1))
        gw = sum((q * x).astype(np.float32).T @ a for q, x, a in zip(scale, back, self.a2)).astype(np.float64)
        shape = (-1,) + (sky.N,) * 3
        gz = gz + np.asarray(self._pull(jnp.asarray(z.reshape(shape)), jnp.asarray(gw.reshape(shape)))).reshape(len(z), -1)
        gb = [np.sum(x * b, 0) for on, x, b in zip(self.scaled, s, back) if on]
        return -0.5 * np.sum(resid**2, 0), gz, np.stack(gb, 1) if gb else np.zeros((len(z), 2))

    def linear_bias(self):
        """Biases that maximise the likelihood of linear theory with the field integrated out.

        The joint maximum over field and biases is no start: it lies at a weak field and a large bias, far from
        the bulk of the posterior.
        """
        def minus_log(b1):
            f = iter(1 + b1)
            m = np.concatenate([(next(f) if on else 1.0) * l for on, l in zip(self.scaled, self.left)], 1)
            c = m @ self.overlap @ m.T
            c[np.diag_indices(len(c))] += 1.0
            root = np.linalg.cholesky(c)
            x = scipy.linalg.solve_triangular(root, self.y, lower=True)
            return 0.5 * x @ x + np.log(np.diag(root)).sum() + 2.0 * np.sum((b1 - 0.5) ** 2)

        n = sum(self.scaled)
        b, h, e = np.full(2, sky.B1), 0.03, 0.03 * np.eye(2)
        for _ in range(3 if n else 0):
            f0, up, down = minus_log(b), np.array([minus_log(b + d) for d in e]), np.array([minus_log(b - d) for d in e])
            b = b - np.clip((up - down) / (2 * h) / np.maximum((up + down - 2 * f0) / h**2, 1.0), -0.2, 0.2)
        return b

    def gaussian(self, cut=0.1):
        """Mean of the Gaussian posterior of `q = (z, u)` at `linear_bias`, the curvatures above `cut` at a draw from it, and their directions."""
        n_b = sum(self.scaled)
        whole = np.concatenate(self.a1)
        value, u = np.linalg.eigh(self.overlap)
        good = value > 1e-6 * value.max()
        ortho = (u[:, good] / np.sqrt(value[good])).T  # `ortho @ whole` has orthonormal rows
        back = u[:, good] * np.sqrt(value[good])  # whole = back @ ortho @ whole
        b1 = self.linear_bias()
        f = iter(1 + b1)
        c = [next(f) if on else 1.0 for on in self.scaled]
        m = np.concatenate([q * l for q, l in zip(c, self.left)], 1) @ back
        g = m.T @ m + np.eye(m.shape[1])
        small = np.zeros(m.shape[1])
        for _ in range(3):  # the second-order part of the model at the current mean is subtracted from the data
            q0 = np.zeros(N_CELL + 2)
            q0[:-2] = (ortho.T @ small) @ whole
            pred = sum(q * (l @ x[:, 0]) for q, l, x in zip(c, self.left, self.signal(q0[None, :-2])))
            small = np.linalg.solve(g, m.T @ (self.y - pred + m @ small))
        q0[:-2] = (ortho.T @ small) @ whole
        q0[-2:] = 2 * (b1 - 0.5)
        # The bias shows against a field of full strength, so its curvature is taken at a draw, not at the mean.
        rng = np.random.default_rng(0)
        fluctuation = np.linalg.solve(np.linalg.cholesky(g).T, rng.standard_normal(len(g)))
        s = self.signal((q0[:-2] + (ortho.T @ fluctuation) @ whole)[None])
        m = np.concatenate([m] + [0.5 * (l @ x) for on, l, x in zip(self.scaled, self.left, s) if on], 1)
        value, u = np.linalg.eigh(m.T @ m)
        value, u = value[value > cut], u[:, value > cut]
        v = np.zeros((len(value), N_CELL + 2), np.float32)
        v[:, :-2] = (u[: len(ortho)].T @ ortho).astype(np.float32) @ whole
        v[:, N_CELL : N_CELL + n_b] = u[len(ortho) :].T
        return q0, value, v


def band_powers(z):
    f = np.abs(np.fft.rfftn(z)) ** 2 / z.size
    return np.array([np.sum(w * f) / np.sum(w) for w in _bands()])


def _bands(cache=[]):
    if not cache:
        kf = 2 * np.pi / 3000.0
        a, c = np.fft.fftfreq(sky.N, 1 / sky.N) * kf, np.fft.rfftfreq(sky.N, 1 / sky.N) * kf
        k = np.sqrt(a[:, None, None] ** 2 + a[None, :, None] ** 2 + c[None, None] ** 2)
        two = np.where(np.arange(len(c)) % (sky.N // 2) == 0, 1.0, 2.0) * np.ones_like(k)
        cache += [two * ((k >= lo) & (k < hi)) for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])]
    return cache


def sample(out, seed, kind, case, n_chains, tag, n_warm, n_draws, minutes, label=""):
    """Chains side by side, which share only the step size and the number of steps of each trajectory.

    `q = (z, u)` with `b1 = 0.5 + 0.5 u`, so the prior of all of `q` is a unit normal. Between kicks from
    what the Gaussian posterior misses, position and momentum rotate exactly.
    """
    t0 = time.time()
    like = Fast(out, tag, case, np.load(mock_name(out, seed, kind))["y"])
    has_b = case != "shear"
    q0, value, v = like.gaussian()
    shrink = (1 / np.sqrt(1 + value) - 1).astype(np.float32)[:, None]
    stretch = lambda x: x + ((shrink * (v @ x.T.astype(np.float32))).T @ v)
    print(f"[{time.time() - t0:5.0f}s] {case} s{seed}: {len(value)} directions, largest curvature {value[-1]:.0f}, linear b1 {0.5 + 0.5 * q0[-2:]}", flush=True)

    target = np.load(out / "targets.npy", mmap_mode="r")
    few = np.concatenate([sky.unions_pixels()[0][::4], np.arange(sky.NPIX, len(target), 3)])

    def rest(xi):
        q = q0 + stretch(xi)
        ll, gz, gb = like(q[:, :-2], 0.5 + 0.5 * q[:, -2:])
        g = np.concatenate([gz, 0.5 * gb * has_b], 1) - q
        return ll - 0.5 * np.sum(q**2, 1) + 0.5 * np.sum(xi**2, 1), stretch(g) + xi, q, ll

    rng = np.random.default_rng([seed, 7])
    size = (n_chains, N_CELL + 2)
    xi = 1.5 * rng.standard_normal(size)  # wider than the posterior
    val, g, q, ll = rest(xi)
    log_eps, avg, n_grad = np.log(0.4), np.log(0.4), 0
    tr = dict(b1=[], ll=[], prob=[], cells=[], bands=[], modes=[], target=[])
    sums, kept = None, 0
    half = lambda x: 0.5 * np.sum(x**2, 1)
    for i in range(n_warm + n_draws):
        eps = np.exp(log_eps)
        n_leap = max(1, int(round(1.5 * rng.uniform(0.6, 1.4) / eps)))
        p = rng.standard_normal(size)
        x1, p1, g1 = xi, p, g
        for _ in range(n_leap):
            p1 = p1 + 0.5 * eps * g1
            x1, p1 = np.cos(eps) * x1 + np.sin(eps) * p1, np.cos(eps) * p1 - np.sin(eps) * x1
            val1, g1, q1, ll1 = rest(x1)
            p1 = p1 + 0.5 * eps * g1
        n_grad += n_leap
        dh = (val1 - half(x1) - half(p1)) - (val - half(xi) - half(p))
        prob = np.where(np.isfinite(dh), np.exp(np.minimum(dh, 0.0)), 0.0)
        yes = rng.random(n_chains) < prob
        pick = lambda a, b: np.where(yes.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        xi, val, g, q, ll = pick(x1, xi), pick(val1, val), pick(g1, g), pick(q1, q), pick(ll1, ll)
        if i < n_warm:
            log_eps = min(log_eps + (prob.mean() - 0.8) / (1 + i) ** 0.6, np.log(1.2))
            w = (i + 1) ** -0.75
            avg = w * log_eps + (1 - w) * avg
            if i == n_warm - 1:
                log_eps = avg
        else:
            z = q[:, :-2]
            t_all = (target @ z.T.astype(np.float32)).T.astype(np.float64)
            new = [q, q**2, t_all, t_all**2]
            sums, kept = new if sums is None else [a + b for a, b in zip(sums, new)], kept + 1
            cube = z.reshape((-1,) + (sky.N,) * 3)
            low = np.fft.rfftn(cube, axes=(1, 2, 3))[:, :3, :3, :3].reshape(n_chains, -1)[:, 1:] / np.sqrt(N_CELL)
            for name, x in (("b1", 0.5 + 0.5 * q[:, -2:]), ("ll", ll), ("prob", prob), ("cells", z[:, ::1700]), ("bands", np.stack([band_powers(c) for c in cube])),
                            ("modes", np.concatenate([low.real, low.imag], 1)), ("target", t_all[:, few])):
                tr[name].append(np.array(x))
        if i % 25 == 0 or i == n_warm - 1:
            print(f"[{time.time() - t0:5.0f}s] {i}: accept {prob.mean():.2f} eps {eps:.3f} steps {n_leap} b1 {(0.5 + 0.5 * q[:, -2:]).round(3).tolist()} ll {ll.round(0)} gradients {n_grad}", flush=True)
        late = (time.time() - t0) / 60 > minutes
        if kept and (kept % 100 == 0 or late or kept == n_draws):
            for c in range(n_chains):
                z_, z2, t_, t2 = (a[c] / kept for a in sums)
                np.savez(out / f"chain_{kind}{label}_{case}_s{seed}_c{c}.npz", z=z_, z2=z2, t=t_, t2=t2, kept=kept, few=few, q0=q0, eps=eps, gradients=n_grad, seconds=time.time() - t0,
                         curvature=value, **{k: np.array(x, dtype=np.float64)[:, c] for k, x in tr.items()})
            if late:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("rows", "targets", "mock", "sample"))
    p.add_argument("--out", type=Path, default=FOLDER / "out")
    p.add_argument("--tag", default="base")
    p.add_argument("--label", default="")
    p.add_argument("--model", type=json.loads, default={}, help="keyword arguments of `survey_sky.Survey`, as JSON")
    p.add_argument("--powers", type=int, nargs="+", default=[1, 2])
    p.add_argument("--mocks", nargs="*", default=[], help="KIND:SEED ..., made along with the rows")
    p.add_argument("--kind", default="twin")
    p.add_argument("--case", default="both")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--warm", type=int, default=150)
    p.add_argument("--draws", type=int, default=600)
    p.add_argument("--minutes", type=float, default=1e9)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "rows":
        rows(a.out, a.tag, a.model, a.powers, [(m.split(":")[0], int(m.split(":")[1])) for m in a.mocks])
    elif a.what == "targets":
        targets(a.out)
    elif a.what == "mock":
        mock(a.out, a.seed, a.kind, make_survey(a.out, **a.model)[0])
    else:
        sample(a.out, a.seed, a.kind, a.case, a.chains, a.tag, a.warm, a.draws, a.minutes, a.label)
