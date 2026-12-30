"""Convergence, calibration and correlations of the chains of `study_shear_and_galaxies_recovery.py`.

    python validation/report_shear_and_galaxies_recovery.py DIR

Writes `sampled.json` in DIR. Two summaries are biased by a finite chain: noise in the posterior mean lowers its correlation
with the truth, and spread about that mean is too small. Beside each plain value stands one corrected by the two chains, whose
noises are independent: products of one mean with the other carry none, and the chains' difference measures it.

Radial numbers compare the spread of the draws with a prior. The linear prior leaves out what particles add to the
shells (graininess that depends on the field), so they are also given against the full model's own prior, from random fields.
"""

import json
from pathlib import Path
import sys

import study_shear_and_galaxies_recovery as run

import jax
import jax.numpy as jnp
import numpy as np

out = Path(sys.argv[1])
linear = json.loads((out / "linear.json").read_text())
setup = run.Setup()
_, shells_of = setup.linear_operator()
N_PRIOR = 100
harm, _ells = run.shell_harmonics()
_matter = jax.jit(setup.matter)
_draws = np.stack([(harm @ np.asarray(_matter(jax.random.normal(jax.random.key(90000 + i), (run.N,) * 3, jnp.float64))).T).T for i in range(N_PRIOR)])
_draws -= _draws.mean(0)


def full_prior(ell):
    """Shell covariance of the full model at one multipole, scaled so that its inverse is unbiased."""
    i = np.flatnonzero(_ells == ell)
    dof, p = (N_PRIOR - 1) * len(i), _draws.shape[1]
    return np.einsum("dsm,dtm->st", _draws[:, :, i], _draws[:, :, i]) / (dof - p - 1)


def rhat_ess(x):
    """Split R-hat and effective number of draws of `(chains, draws, ...)`, by Geyer's initial positive pairs."""
    n = x.shape[1] // 2
    x = np.concatenate([x[:, :n], x[:, -n:]]).reshape(2 * x.shape[0], n, -1)
    within, between = x.var(1, ddof=1).mean(0), n * x.mean(1).var(0, ddof=1)
    total = (n - 1) / n * within + between / n
    d = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(d, 2 * n, axis=1)
    acov = np.fft.irfft(abs(f) ** 2, axis=1)[:, :n].mean(0) / n
    rho = 1.0 - (within - acov * n / (n - 1)) / total
    pairs = rho[0 : 2 * (n // 2) : 2] + rho[1 : 2 * (n // 2) : 2]
    good = np.cumprod(pairs > 0, axis=0)
    tau = np.maximum(-1.0 + 2.0 * np.sum(pairs * good, axis=0), 1.0 / np.log10(len(x) * n))
    return np.sqrt(total / within), len(x) * n / tau


def dots(za, sa, zb, sb):
    """The products whose ratios are the correlations of `run.scores`, in the same order."""
    k, weight, _ = run.study.mode_bands(run.N)
    a, b = np.fft.rfftn(za), np.fft.rfftn(zb)
    cov = lambda x, y: np.array([np.cov(p, q, ddof=0)[0, 1] for p, q in zip(x, y)])
    bands = [weight * ((k >= lo) & (k < hi)) for lo, hi in zip(run.K_EDGES[:-1], run.K_EDGES[1:])]
    return dict(r_k=np.array([np.sum(w * (a * b.conj()).real) for w in bands]), kappa=cov(setup.to_kappa @ sa, setup.to_kappa @ sb),
                shells=cov(sa, sb), steps=cov(np.diff(sa, axis=0), np.diff(sb, axis=0)))


def stat(p):
    return dict(count=len(p), mean=float(p.mean()), mean_error=float(p.std() / np.sqrt(len(p))), sd=float(p.std()), sd_error=float(p.std() / np.sqrt(2 * len(p))))


result = {}
for file in sorted(out.glob("*_s[0-9].npz")):
    d = np.load(file)
    case = file.stem.split("_")[0]
    n = min(int(d["kept_0"]), int(d["kept_1"]))
    both = lambda k: np.stack([d[f"{k}_{c}"][:n] for c in range(2)])
    names = ("cells", "power", "seen", "ll") + (("b1",) if case != "shear" else ())
    diag = {}
    for k in names:
        r, e = rhat_ess(both(k).astype(float))
        diag[k] = dict(rhat_max=float(r.max()), rhat_median=float(np.median(r)), ess_min=float(e.min()), ess_median=float(np.median(e)))
    kept = np.array([d["kept_0"], d["kept_1"]], dtype=float)
    pool = lambda k: (kept[0] * d[f"{k}_0"] + kept[1] * d[f"{k}_1"]) / kept.sum()
    z, s = pool("z"), pool("s")
    lin_s = shells_of(d["linear_mean"])
    seen = np.concatenate([d["seen_0"], d["seen_1"]]).astype(float)
    alm = np.concatenate([d["alm_0"], d["alm_1"]]).astype(float)
    pull = (seen.mean(0) - d["true_seen"]) / seen.std(0, ddof=1)
    alm_pull = (alm.mean(0) - d["true_alm"]) / alm.std(0, ddof=1)
    curve, ells = d["curvature"], d["ells"]
    da = alm - alm.mean(0)
    share = kept / kept.sum()
    gap = d["alm_0"].mean(0) - d["alm_1"].mean(0)
    numbers, corrected_numbers, full_numbers = [], [], []
    for lo, hi in run.BANDS_ELL:
        per, corrected, full, weight = [], [], [], []
        for ell in range(lo, hi + 1):
            i = np.flatnonzero(ells == ell)
            prior = np.array(linear["prior_shell_covariance"][str(ell)])
            post = np.einsum("dsm,dtm->st", da[:, :, i], da[:, :, i]) / len(da) / len(i)
            per.append(run.fixed_numbers(prior, post))
            # Spread about the pooled mean falls short by that mean's own variance.
            post = post + share.prod() * gap[:, i] @ gap[:, i].T / len(i)
            corrected.append(run.fixed_numbers(prior, post))
            full.append(run.fixed_numbers(full_prior(ell), post))
            weight.append(len(i))
        numbers.append(float(np.average(per, weights=weight)))
        corrected_numbers.append(float(np.average(corrected, weights=weight)))
        full_numbers.append(float(np.average(full, weights=weight)))
    b1 = np.concatenate([d["b1_0"], d["b1_1"]])
    plain = run.scores(setup, z, s, d["z_true"], d["true_shells"])
    pooled, crossed = dots(z, s, z, s), dots(d["z_0"], d["s_0"], d["z_1"], d["s_1"])
    corrected = {k: (np.array(x) * np.sqrt(pooled[k] / crossed[k])).tolist() for k, x in plain.items()}
    result[file.stem] = dict(
        draws=[int(x) for x in kept], accept=[float(d[f"prob_{c}"].mean()) for c in range(2)], step=[float(d[f"eps_{c}"][-1]) for c in range(2)], convergence=diag,
        sampled=plain, sampled_corrected=corrected,
        linear_same_sky=run.scores(setup, d["linear_mean"], lin_s, d["z_true"], d["true_shells"]),
        radial_numbers_fixed_bands=numbers, radial_numbers_fixed_corrected=corrected_numbers, radial_numbers_fixed_full_prior=full_numbers,
        b1=dict(mean=b1.mean(0).tolist(), sd=b1.std(0, ddof=1).tolist(), linear=d["linear_b1"].tolist(), linear_sd=d["linear_b1_sd"].tolist()) if case != "shear" else None,
        pulls=dict(well_measured=stat(pull[curve > 3]), poorly_measured=stat(pull[curve <= 3]),
                   shell_harmonics=stat(alm_pull[:, ells >= 2].ravel())),
        mean_field_change_between_chains=float(np.corrcoef(d["seen_0"].mean(0), d["seen_1"].mean(0))[0, 1]),
    )
    print(file.stem, json.dumps(result[file.stem], indent=None), "\n", flush=True)
(out / "sampled.json").write_text(json.dumps(result, indent=1))
