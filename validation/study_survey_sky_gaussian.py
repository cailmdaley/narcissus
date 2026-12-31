"""Gaussian posteriors for `study_survey_sky_recovery.py`: near matter, and the survey's outline.

    python validation/study_survey_sky_gaussian.py near      full sky, every multipole apart, no box
    python validation/study_survey_sky_gaussian.py outline   UNIONS outline, from `rows` and `targets`

With a linear model and Gaussian noise the error of the recovered maps is known without drawing skies:
an estimate `G d` of `t` from data `d` errs by `(1 - G S) t`-like terms whose covariance is computed here.
"""

import json
import sys

import study_survey_sky_recovery as run
import survey_sky as sky

import healpy as hp
import numpy as np
import scipy.linalg

OUT = run.FOLDER / "out"


def near():
    """Shells of 100 Mpc/h and the four maps on the full sky; the data hold all matter from 0 to 1500."""
    kern = sky.Kernels()
    shell = [np.where((kern.chi > a) & (kern.chi < b), 1.0 / (b - a), 0.0) for a, b in zip(sky.SHELL_EDGES[:-1], sky.SHELL_EDGES[1:])]
    close = kern.chi < 300 / sky.H
    maps = np.concatenate([(1 + sky.B1) * kern.n_lens, kern.w_kappa])
    c = sky.unresolved_spectra(kern, lmax=32, include_far=False, table=np.concatenate([shell, maps, maps * close, maps * ~close]))
    noise = np.diag(np.repeat([4 * np.pi / sky.NPIX / sky.COUNTS, sky.SHAPE**2 * 4 * np.pi / sky.NPIX], 2))
    report = {}
    for ls in ((2, 3), tuple(range(4, 11)), tuple(range(11, 17)), tuple(range(17, 33))):
        for case, use in (("galaxies", [0, 1]), ("shear", [2, 3]), ("both", [0, 1, 2, 3])):
            row = {}
            for name in ("from 0", "from 300, near matter ignored", "from 300, near matter in the noise"):
                numbers, chi2, mean_pull, dof = 0.0, 0.0, 0.0, 0.0
                for l in ls:
                    w, i = (2 * l + 1) / sum(2 * x + 1 for x in ls), np.array(use)
                    keep = np.arange(15) if name == "from 0" else np.arange(3, 15)
                    all_, nearby, beyond = 15 + i, 19 + i, 23 + i
                    truth = c[l][np.ix_(all_, all_)] + noise[np.ix_(i, i)]
                    cross = c[l][np.ix_(keep, all_)]
                    s = c[l][np.ix_(keep, keep)]
                    part = all_ if name == "from 0" else beyond
                    model = c[l][np.ix_(part, part)] + noise[np.ix_(i, i)]
                    if name.endswith("noise"):
                        model = model + c[l][np.ix_(nearby, nearby)]
                    assumed = c[l][np.ix_(keep, part)]
                    gain = assumed @ np.linalg.inv(model)
                    post = s - gain @ assumed.T
                    actual = s - gain @ cross.T - cross @ gain.T + gain @ truth @ gain.T
                    # Only combinations of shells the data inform can show a wrong error.
                    value, u = scipy.linalg.eigh(s - post, s)
                    good = value > 1e-3
                    u = u[:, good]
                    chi2 += w * np.trace(np.linalg.solve(u.T @ post @ u, u.T @ actual @ u)) / good.sum()
                    numbers += w * np.trace(np.eye(len(keep)) - np.linalg.solve(s, post))
                    dof += w * good.sum()
                row[name] = dict(numbers=round(numbers, 3), chi2=round(chi2, 3), combinations=round(dof, 1))
            report[f"l {ls[0]}-{ls[-1]} {case}"] = row
    for k, v in report.items():
        print(k, {a: (b["numbers"], b["chi2"]) for a, b in v.items()})
    (OUT / "near.json").write_text(json.dumps(report, indent=1))


def effects(k_max=0.2):
    """What ignoring one effect does to the recovered shells (full sky, linear theory, both data sets, modes to `k_max` h/Mpc).

    For each effect present in the data and absent from the model: chi2 per informed combination of shells,
    and the rms shift of a shell in units of its posterior error.
    """
    from scipy.special import spherical_jn

    kern = sky.Kernels()
    chi = np.arange(2.5, sky.CHI_MAX, 5.0)
    k = np.geomspace(2e-4, k_max * sky.H, 600)
    p = np.asarray(sky.theory.linear_matter_power(kern.cosmo, k, 0.0))
    growth, f = np.interp(chi, kern.chi, kern.d1), np.interp(chi, kern.chi, kern.f)
    shell = np.stack([(chi > a) & (chi < b) for a, b in zip(sky.SHELL_EDGES[:-1], sky.SHELL_EDGES[1:])]).astype(float)
    shell /= shell.sum(1, keepdims=True)
    lens, kappa = (1 + sky.B1) * kern.at(kern.n_lens, chi) * 5, kern.at(kern.w_kappa, chi) * 5
    zero = np.zeros_like(lens)
    slope = np.gradient(kern.at(kern.n_lens, chi), chi, axis=1) * 5 * f
    changes = {
        "alignments, amplitude 1": (np.concatenate([zero, kern.at(sky.Kernels(a_ia=1.0).w_ia, chi) * 5]), None),
        "alignments, amplitude 3": (np.concatenate([zero, kern.at(sky.Kernels(a_ia=3.0).w_ia, chi) * 5]), None),
        "lens redshift errors 0.02 (1+z)": (np.concatenate([(1 + sky.B1) * kern.at(sky.Kernels(photoz=0.02).n_lens, chi) * 5 - lens, zero]), None),
        "redshift-space distortions": (None, np.concatenate([slope, zero])),
    }
    noise = np.diag(np.repeat([4 * np.pi / sky.NPIX / sky.COUNTS, sky.SHAPE**2 * 4 * np.pi / sky.NPIX], 2))
    weight = 2 / np.pi * np.gradient(np.log(k)) * k**3 * p
    report = {}
    for name, (table, vel) in changes.items():
        rows = []
        for l in range(2, 17):
            x = np.outer(chi, k)
            j = spherical_jn(l, x) * growth[:, None]
            t, m = shell @ j, np.concatenate([lens, kappa]) @ j
            extra = table @ j if table is not None else vel @ (spherical_jn(l, x, derivative=True) * growth[:, None] / k)
            cov = lambda a, b: (a * weight) @ b.T
            s, cross = cov(t, t), cov(t, m)
            gain = cross @ np.linalg.inv(cov(m, m) + noise)
            post = s - gain @ cross.T
            d = m + extra
            actual = s - gain @ cov(d, t) - cov(t, d) @ gain.T + gain @ (cov(d, d) + noise) @ gain.T
            value, u = scipy.linalg.eigh(s - post, s)
            u = u[:, value > 1e-3]
            moved = gain @ cov(extra, extra) @ gain.T
            rows.append((np.trace(np.linalg.solve(u.T @ post @ u, u.T @ actual @ u)) / u.shape[1], np.sqrt(np.mean(np.diag(moved) / np.diag(post))),
                         np.sqrt(np.max(np.diag(moved) / np.diag(post)))))
        w = 2 * np.arange(2, 17) + 1
        a = np.average(rows, axis=0, weights=w)
        report[name] = dict(chi2=a[0], shift_over_error=a[1], shift_over_error_worst_shell=a[2])
        print(name, {q: round(v, 3) for q, v in report[name].items()}, flush=True)
    (OUT / "effects.json").write_text(json.dumps(report, indent=1))


class Gaussian:
    """Signal covariances of the data and of the targets for one set of stored rows."""

    def __init__(self, tag):
        j = np.load(OUT / f"rows_{tag}.npy")
        f = np.load(OUT / f"cov_{tag}.npz")
        n = j.shape[0] // 6
        j[: 2 * n] *= 1 + sky.B1
        self.n, self.cov, self.j = n, f["cov"], j
        self.s = (j @ j.T).astype(np.float64)

    def posterior(self, rows, cross, prior_diag):
        """Gain matrix and posterior variance of targets from the data `rows`; `cross` is their covariance with all data."""
        c = scipy.linalg.cho_factor((self.s + self.cov)[np.ix_(rows, rows)])
        cross = cross[:, rows].astype(np.float64)
        gain = scipy.linalg.cho_solve(c, cross.T).T
        return gain, prior_diag - np.sum(gain * cross, 1)


def rows_of(n, case, pixels=None):
    p = np.arange(n) if pixels is None else np.asarray(pixels)
    blocks = {"galaxies": (0, 1), "shear": (2, 3, 4, 5), "both": range(6)}[case]
    return np.concatenate([b * n + p for b in blocks])


def edge_distance(pixels):
    """Signed distance in degrees of each pixel to the outline: positive outside, negative inside."""
    v = np.stack(hp.pix2vec(sky.NSIDE, np.arange(sky.NPIX)), -1)
    inside = np.zeros(sky.NPIX, bool)
    inside[pixels] = True
    ang = lambda a, b: np.degrees(np.arccos(np.clip(a @ b.T, -1, 1))).min(1)
    d = np.where(inside, -ang(v, v[~inside]), ang(v, v[inside]))
    return d, inside


def bias(seeds="1,2,3,4,5,6,7,8", tag="base"):
    """Shift of the lens biases that particles minus fit model cause, to first order and without shot, shape or far noise.

    The field is integrated out, so a mismatch that a change of the field absorbs does not count. Particle maps are made when missing.
    """
    from types import SimpleNamespace

    pixels, cover, _ = sky.unions_pixels()
    n, kern = len(pixels), sky.Kernels()
    quiet = SimpleNamespace(pixels=pixels, n=n, kern=kern, noise=np.full(6 * n, 1e-20))
    b1, report = np.full(2, sky.B1), {}
    like = run.Fast(OUT, tag, "both", np.zeros(6 * n))
    scale = [1 + sky.B1, 1 + sky.B1, 1.0]
    m = np.concatenate([q * l for q, l in zip(scale, like.left)], 1)
    c = m @ like.overlap @ m.T
    c[np.diag_indices(len(c))] += 1.0
    c = scipy.linalg.cho_factor(c)
    blocks = {"all": slice(0, 6 * n), "lens 1": slice(0, n), "lens 2": slice(n, 2 * n), "shear": slice(2 * n, 6 * n)}
    for seed in map(int, seeds.split(",")):
        z = np.random.default_rng(1000 + seed).standard_normal((sky.N,) * 3)
        name = OUT / f"maps_particle_s{seed}.npz"
        if not name.exists():
            np.savez(name, maps=sky.particle_maps(z, kern, seed=seed))
        signal = [x[:, 0] for x in like.signal(z.reshape(1, -1))]
        d = like.white @ sky.observe(quiet, np.load(name)["maps"], b1, 0) - sum(q * (l @ x) for q, l, x in zip(scale, like.left, signal))
        slope = np.stack([l @ x for l, x in zip(like.left[:2], signal[:2])], 1)
        solved = scipy.linalg.cho_solve(c, slope)
        info = slope.T @ solved + 4 * np.eye(2)
        raw = np.linalg.solve(like.white, d)
        sd = np.sqrt(np.diag(np.linalg.inv(info)))
        row = {}
        for block, s in blocks.items():
            part = np.zeros(6 * n)
            part[s] = raw[s]
            row[block] = (np.linalg.solve(info, solved.T @ (like.white @ part)) / sd).tolist()
        row["sd"] = sd.tolist()
        # Regression of the noiseless data on the model, block by block.
        full = np.linalg.solve(like.white, sum(q * (l @ x) for q, l, x in zip(scale, like.left, signal)))
        row["slope"] = [float((raw[s] + full[s]) @ full[s] / (full[s] @ full[s])) for s in list(blocks.values())[1:]]
        report[seed] = row
        print(seed, {k: np.round(v, 3).tolist() for k, v in row.items()}, flush=True)
    for k in (*blocks, "slope"):
        x = np.array([r[k] for r in report.values()])
        print("mean", k, x.mean(0).round(3), "+-", (x.std(0, ddof=1) / np.sqrt(len(x))).round(3))
    (OUT / "bias.json").write_text(json.dumps(report, indent=1))


ZONES = (("inside, more than 5 deg from the edge", -99, -5.5), ("inside, pixels at the edge", -5.5, 0), ("outside, within 5 deg", 0, 5.5),
         ("outside, 5 to 10 deg", 5.5, 10.5), ("outside, 10 to 20 deg", 10.5, 20.5), ("outside, beyond 20 deg", 20.5, 999))


def outline(tag="base", n_skies=300):
    pixels, _, part = sky.cap_pixels() if tag == "cap" else sky.unions_pixels()
    g, t = Gaussian(tag), np.load(OUT / "targets.npy", mmap_mode="r")
    prior, cross = np.array([np.sum(x.astype(np.float64) ** 2) for x in t]), t @ g.j.T
    d, inside = edge_distance(pixels)
    d_main, _ = edge_distance(pixels[part == 0])
    kappa = np.arange(sky.NPIX)
    shells = np.arange(sky.NPIX, len(t))
    rng = np.random.default_rng(3)
    report = {}
    root = np.linalg.cholesky(g.cov)
    z = rng.standard_normal((n_skies, sky.N**3)).astype(np.float32)
    data = z @ g.j.T + rng.standard_normal((n_skies, len(root))) @ root.T
    truth = z @ t.T
    for name, chosen, dist in (("both parts", None, d), ("large part alone", np.flatnonzero(part == 0), d_main))[: 1 + part.any()]:
        for case in ("galaxies", "shear", "both"):
            gain, var = g.posterior(rows_of(g.n, case, chosen), cross, prior)
            r = np.sqrt(1 - var / prior)  # correlation of posterior mean and truth, over skies
            err = truth - data[:, rows_of(g.n, case, chosen)] @ gain.T
            pull = err / np.sqrt(var)
            zones = {}
            for zone, lo, hi in ZONES:
                p = kappa[(dist > lo) & (dist <= hi)]
                per_sky = pull[:, p].std(1), pull[:, p].mean(1)
                rms = np.sqrt(np.mean(pull[:, p] ** 2, 1))
                zones[zone] = dict(pixels=len(p), r=float(np.sqrt(1 - var[p].sum() / prior[p].sum())), pull_rms=float(np.sqrt(np.mean(rms**2))),
                                   pull_rms_error=float(np.std(rms, ddof=1) / np.sqrt(n_skies)), pull_mean=float(per_sky[1].mean()), pull_mean_error=float(per_sky[1].std(ddof=1) / np.sqrt(n_skies)))
            shell = var[shells].reshape(15, -1).sum(1) / prior[shells].reshape(15, -1).sum(1)
            report[f"{name}, {case}"] = dict(zones=zones, shell_r=np.sqrt(1 - shell).tolist())
            np.save(OUT / f"r_kappa_{'' if tag == 'base' else tag + '_'}{'all' if chosen is None else 'main'}_{case}.npy", r[kappa])
            print(name, case, {k[:28]: (round(v["r"], 3), round(v["pull_rms"], 3)) for k, v in zones.items()}, "shells", np.sqrt(1 - shell).round(2), flush=True)
            if chosen is None and part.any():
                small = part == 1
                report[f"{name}, {case}"]["r_small_part"] = float(np.sqrt(1 - var[pixels[small]].sum() / prior[pixels[small]].sum()))
                report[f"{name}, {case}"]["r_large_part"] = float(np.sqrt(1 - var[pixels[~small]].sum() / prior[pixels[~small]].sum()))
            elif chosen is not None:
                report[f"{name}, {case}"]["r_large_part"] = float(np.sqrt(1 - var[pixels[part == 0]].sum() / prior[pixels[part == 0]].sum()))
    (OUT / f"outline_{tag}.json").write_text(json.dumps(report, indent=1))


def zones(draws=10, tag="base"):
    """Pulls of the far-bin convergence by zone when particle maps replace the fit model, against twins of the same fields.

    Biases are fixed at the truth and the second-order part of the true field is subtracted, which leaves a linear problem.
    """
    from types import SimpleNamespace

    pixels, _, _ = sky.unions_pixels()
    g, t = Gaussian(tag), np.load(OUT / "targets.npy", mmap_mode="r")[: sky.NPIX]
    prior, cross = np.array([np.sum(x.astype(np.float64) ** 2) for x in t]), t @ g.j.T
    gain, var = g.posterior(np.arange(6 * g.n), cross, prior)
    d, _ = edge_distance(pixels)
    f = np.load(OUT / f"cov_{tag}.npz")
    survey = SimpleNamespace(pixels=pixels, n=g.n, kern=sky.Kernels(), noise=f["noise"])
    second, root, b1 = np.load(OUT / f"second_{tag}.npy", mmap_mode="r"), np.linalg.cholesky(g.cov), np.full(2, sky.B1)
    scale = np.where(np.arange(6 * g.n) < 2 * g.n, 1 + sky.B1, 1.0)
    report = {}
    for kind, seed in [("particle", s) for s in range(1, 9)] + [("particlefine", 3), ("particlefine", 4)]:
        z = np.random.default_rng(1000 + seed).standard_normal((sky.N,) * 3)
        w = np.asarray(sky.second_order(z, f["k"], f["pk"])).ravel().astype(np.float32)
        maps, linear, truth = np.load(OUT / f"maps_{kind}_s{seed}.npz")["maps"], g.j @ z.ravel().astype(np.float32), t @ z.ravel().astype(np.float32)
        curve, rng, squares = scale * (second @ w), np.random.default_rng(seed), []
        for i in range(int(draws)):
            y = sky.observe(survey, maps, b1, 50000 + 100 * seed + i, far_seed=60000 + 100 * seed + i) - curve
            both = np.stack([y, linear + root @ rng.standard_normal(len(root))], 1)
            pull = (truth[:, None] - gain @ both) / np.sqrt(var)[:, None]
            squares.append([np.mean(pull[(d > lo) & (d <= hi)] ** 2, 0) for _, lo, hi in ZONES])
        rms = np.sqrt(np.mean(squares, 0))
        report[f"{kind} {seed}"] = dict(particle=rms[:, 0].tolist(), twin=rms[:, 1].tolist())
        print(kind, seed, "particle", rms[:, 0].round(3), "twin", rms[:, 1].round(3), flush=True)
    x = np.array([[r["particle"], r["twin"]] for k, r in report.items() if "fine" not in k])
    for name, v in (("particle", x[:, 0]), ("twin", x[:, 1]), ("difference", x[:, 0] - x[:, 1])):
        print("mean", name, v.mean(0).round(3), "+-", (v.std(0, ddof=1) / np.sqrt(len(v))).round(3))
    (OUT / "zones.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"near": near, "outline": outline, "bias": bias, "effects": effects, "zones": zones}[sys.argv[1]](*sys.argv[2:])
