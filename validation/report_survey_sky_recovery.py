"""Convergence and scores of the chains of `study_survey_sky_recovery.py`.

    python validation/report_survey_sky_recovery.py twin_both_s1 twin_galaxies_s1 ...

The rule, fixed before the runs: rank-normalised split R-hat below 1.05 for every recorded quantity, and at least
400 effective draws of the likelihood and of each lens bias.
"""

import json
import sys

import study_survey_sky_gaussian as gaussian
import study_survey_sky_recovery as run
import survey_sky as sky

import numpy as np
from scipy.stats import norm, rankdata


def _split(x):
    h = x.shape[1] // 2
    return np.concatenate([x[:, :h], x[:, -h:]])


def _rank(x):
    return norm.ppf((rankdata(x.reshape(-1, x.shape[-1]), axis=0) - 0.375) / (x.shape[0] * x.shape[1] + 0.25)).reshape(x.shape)


def _basic(x):
    n = x.shape[1]
    within = x.var(1, ddof=1).mean(0)
    return np.sqrt((n - 1) / n + x.mean(1).var(0, ddof=1) / within)


def rhat(x):
    """Larger of the bulk and tail R-hat of `(chains, draws, quantities)` (Vehtari et al. 2021)."""
    s = _split(x)
    return np.maximum(_basic(_rank(s)), _basic(_rank(np.abs(s - np.median(s.reshape(-1, s.shape[-1]), 0)))))


def ess(x):
    """Bulk effective draws, Geyer's initial monotone sequence on rank-normalised split chains."""
    s = _rank(_split(x))
    m, n, q = s.shape
    c = s - s.mean(1, keepdims=True)
    f = np.fft.rfft(c, 2 * n, axis=1)
    acov = np.fft.irfft(np.abs(f) ** 2, axis=1)[:, :n].mean(0) / n
    within = acov[0] * n / (n - 1)
    total = within * (n - 1) / n + s.mean(1).var(0, ddof=1)
    rho = 1 - (within - acov) / total
    out = np.empty(q)
    for i in range(q):
        pairs = rho[: n // 2 * 2, i].reshape(-1, 2).sum(1)
        stop = np.argmax(pairs < 0) if (pairs < 0).any() else len(pairs)
        out[i] = m * n / max(2 * np.minimum.accumulate(pairs[:stop]).sum() - 1, 1 / np.log10(m * n))
    return out


def report(name, out=run.OUT if hasattr(run, "OUT") else run.FOLDER / "out"):
    files = sorted(out.glob(f"chain_{name}_c*.npz"))
    chains = [np.load(f) for f in files]
    kind, case, seed = name.rsplit("_", 2)
    n = min(len(c["ll"]) for c in chains)
    result = dict(chains=len(chains), draws=n, accept=[float(c["prob"].mean()) for c in chains], step=[float(c["eps"]) for c in chains],
                  seconds=[float(c["seconds"]) for c in chains], gradients=[int(c["gradients"]) for c in chains])
    traces = {k: np.stack([c[k][:n].reshape(n, -1) for c in chains]) for k in ("ll", "b1", "cells", "bands", "modes", "target")}
    if case == "shear":
        del traces["b1"]
    passed = True
    for k, x in traces.items():
        r = rhat(x)
        e = ess(x if x.shape[-1] < 400 else x[..., ::7])
        result[k] = dict(count=x.shape[-1], rhat_max=float(r.max()), above=int((r >= 1.05).sum()), ess_min=float(e.min()), ess_median=float(np.median(e)))
        passed &= bool(r.max() < 1.05) and (k not in ("ll", "b1") or bool(e.min() >= 400))
    result["passes"] = passed

    mock = np.load(run.mock_name(out, seed[1:], kind))
    kept = np.array([c["kept"] for c in chains])
    pool = lambda a: np.average([c[a] for c in chains], axis=0, weights=kept)
    mean, var = pool("t"), pool("t2") - pool("t") ** 2
    var = var * kept.sum() / (kept.sum() - 1)
    targets = np.load(out / "targets.npy", mmap_mode="r")
    truth, prior = targets @ mock["z"].ravel().astype(np.float32), np.sum(np.asarray(targets, np.float64) ** 2, 1)
    pixels, _, _ = sky.unions_pixels()
    d, _ = gaussian.edge_distance(pixels)
    pull = (truth - mean) / np.sqrt(var)
    zones = {}
    for zone, lo, hi in gaussian.ZONES:
        p = np.flatnonzero((d > lo) & (d <= hi))
        zones[zone] = dict(r=float(np.corrcoef(mean[p], truth[p])[0, 1]), r_expected=float(np.sqrt(max(0, 1 - var[p].sum() / prior[p].sum()))), pull_rms=float(np.sqrt(np.mean(pull[p] ** 2))), pull_mean=float(pull[p].mean()))
    s = slice(sky.NPIX, None)
    m, t = mean[s].reshape(15, -1), truth[s].reshape(15, -1)
    result["zones"] = zones
    result["shell_r"] = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(m, t)]
    result["shell_pull_rms"] = np.sqrt(np.mean(pull[s].reshape(15, -1) ** 2, 1)).tolist()
    result["shell_pull_mean"] = pull[s].reshape(15, -1).mean(1).tolist()
    if case != "shear":
        b = np.concatenate([c["b1"][:n] for c in chains])
        result["b1_mean"], result["b1_sd"] = b.mean(0).tolist(), b.std(0, ddof=1).tolist()
        result["b1_off"] = ((b.mean(0) - mock["b1"]) / b.std(0, ddof=1)).tolist()
    band = np.concatenate([c["bands"][:n] for c in chains])
    result["band_off"] = ((band.mean(0) - run.band_powers(mock["z"])) / band.std(0, ddof=1)).tolist()
    result["ll_value"] = dict(mean=float(traces["ll"].mean()), sd=float(traces["ll"].std()))
    (out / f"report_{name}.json").write_text(json.dumps(result, indent=1))
    print(name, "PASSES" if passed else "FAILS", json.dumps(result), "\n", flush=True)


if __name__ == "__main__":
    # The estimators on known chains: independent draws, and an AR(1) process whose effective size is known.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 2000, 50))
    y = x.copy()
    for i in range(1, y.shape[1]):
        y[:, i] = 0.8 * y[:, i - 1] + 0.6 * x[:, i]
    print("check: R-hat", rhat(x).max().round(3), "ESS / draws", (ess(x).mean() / 8000).round(2), "AR(1)", (ess(y).mean() / 8000).round(3), "expected", round(0.2 / 1.8, 3))
    for name in sys.argv[1:]:
        report(name)
