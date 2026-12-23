"""How PSF leakage depends on a galaxy's size and S/N: the coefficients of the catalog-level mock.

    response_fit.py OUT.json [NN<a|b> ...]     half-blocks (default: all in $K/results/blocks)

Everything is fitted to `narcissus.observe.psf_leakage.leakage_terms`, which gives each exposure of a galaxy
its own response and share, and to shapes before calibration. Two measurements, with q = 10 / (S/N):

1. The same images measured with two PSF models (`every_star` and `training_stars`). Shape and pixel noise
   cancel in the difference, which gives the two coefficients of the PSF error, and eta, precisely.
2. The four-draw mean shapes against the true PSF (`direct_leakage.matched`), which give
   alpha = a0 + a1 ln(size) + a2 q, and the factor by which the response to the true error differs from step 1.

Prints beta of calibrated shapes in cells of size and S/N beside the fit, and by spread of the seeing among a
galaxy's exposures. Errors: jackknife over half-blocks, or a bootstrap over 6' cells when there are fewer than four."""
import glob
import json
import os
import sys

import h5py
import jax
import numpy as np

from block import K
from direct_leakage import matched, selected
from narcissus.observe.psf_leakage import SIZE_POWER, leakage_terms
from truth import ARMS

jax.config.update("jax_enable_x64", True)
SIZES, SNRS = (0.4, 0.55, 0.7, 0.9, 1.2, 1.7, 2.4, 3.6, 9.0), (10, 13, 17, 25, 40, 80, 500)
SPREADS = (0, 0.1, 0.2, 0.3, 0.4, 2)
CONFIGS = ("every_star", "training_stars")


def beta(coefficients, size, snr):
    """Response to a PSF error where all exposures have the same seeing."""
    v = size**SIZE_POWER
    return coefficients[0] * v + coefficients[1] * v * v * 10 / snr


def swap(folder):
    """Change of every selected shape between the two choices of the galaxies' PSF, and what that choice changed."""
    parts = []
    for arm in ARMS:
        cats = []
        for config in CONFIGS:
            with h5py.File(f"{folder}/{config}/catalog.h5") as h:
                cats.append({k: v[:] for k, v in h[f"{arm}/catalog"].items()})
                o = {k: h[f"{arm}/objects/{k}"][:] for k in ("row", "weight", "fit", "fit_heldout")}
        a, b = cats
        assert np.array_equal(a["NUMBER"], b["NUMBER"]) and np.array_equal(a["TILE_ID"], b["TILE_ID"])
        with np.errstate(all="ignore"):
            size = (a["NGMIX_T_NOSHEAR"] / a["NGMIX_T_PSF_RECONV_NOSHEAR"] + b["NGMIX_T_NOSHEAR"] / b["NGMIX_T_PSF_RECONV_NOSHEAR"]) / 2
        snr = (a["NGMIX_SNR_NOSHEAR"] + b["NGMIX_SNR_NOSHEAR"]) / 2
        shape = lambda c: np.stack([c["NGMIX_G1_NOSHEAR"], c["NGMIX_G2_NOSHEAR"]], 1)
        e = shape(b) - shape(a)
        ok = (a["FLAGS"] <= 2) & (a["NGMIX_MCAL_FLAGS"] == 0) & (b["NGMIX_MCAL_FLAGS"] == 0) & (snr > 10) & (snr < 500) & (size > 0.4) & (size < 9)
        ok &= np.isfinite(e).all(1)
        response = np.mean([(a["NGMIX_G1_1P"] - a["NGMIX_G1_1M"])[ok].mean(), (a["NGMIX_G2_2P"] - a["NGMIX_G2_2M"])[ok].mean()]) / 0.02
        index = np.where(ok, np.cumsum(ok) - 1, -1)
        use = np.isfinite(o["fit"]).all(1) & np.isfinite(o["fit_heldout"]).all(1) & (index[o["row"]] >= 0)
        row, w, t = index[o["row"][use]], o["weight"][use], o["fit_heldout"][use][:, 2]
        terms = np.asarray(leakage_terms(o["fit_heldout"][use], o["fit"][use], w, row, size[ok], snr[ok]))  # `fit` in the place of the truth
        mean = lambda v: np.bincount(row, w * v, ok.sum()) / np.bincount(row, w, ok.sum())
        with np.errstate(invalid="ignore"):
            spread = np.sqrt(np.maximum(mean(t**2) / mean(t) ** 2 - 1, 0))
        cell = np.floor(np.stack([a["XWIN_WORLD"] * np.cos(np.radians(a["YWIN_WORLD"])), a["YWIN_WORLD"]], 1) * 10)[ok]
        good = np.isfinite(terms).all((1, 2))
        parts.append({k: v[good] for k, v in dict(e=e[ok], terms=terms, size=size[ok], snr=snr[ok], spread=spread, cell=cell, response=np.full(ok.sum(), response)).items()})
    g = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    return dict(g, cell=np.unique(g["cell"], axis=0, return_inverse=True)[1].ravel())


def sums(e, columns, group):
    """Normal equations of each group for coefficients common to both components, plus a constant for each."""
    n, m = len(e), group.max() + 1
    design = np.concatenate([np.concatenate([columns[:, k], np.eye(2)[np.full(n, k)]], 1) for k in (0, 1)])
    y, c = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([group, group])
    k = design.shape[1]
    ata = np.stack([np.stack([np.bincount(c, design[:, i] * design[:, j], m) for j in range(k)], 1) for i in range(k)], 1)
    return ata, np.stack([np.bincount(c, design[:, i] * y, m) for i in range(k)], 1)


def solve(ata, aty):
    return np.linalg.solve(ata.sum(0), aty.sum(0))[:-2]


def fit(galaxies, columns):
    """Coefficients and covariance over a list of half-blocks."""
    many = len(galaxies) >= 4
    parts = [sums(g["e"], columns(g), np.zeros(len(g["e"]), int) if many else g["cell"]) for g in galaxies]
    ata, aty = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
    n = len(ata)
    if many:
        s = np.array([solve(np.delete(ata, i, 0), np.delete(aty, i, 0)) for i in range(n)])
        return solve(ata, aty), (n - 1) * np.cov(s.T, ddof=0).reshape(s.shape[1], -1)
    draws = [np.random.default_rng(i).integers(n, size=n) for i in range(300)]
    return solve(ata, aty), np.cov(np.array([solve(ata[i], aty[i]) for i in draws]).T)


def show(name, value, cov):
    print(f"{name:34s}", "  ".join(f"{v:+.4f} +- {s:.4f}" for v, s in zip(value, np.sqrt(np.diag(cov)))))


if __name__ == "__main__":
    out, names = sys.argv[1], sys.argv[2:]
    ready = lambda p: all(os.path.exists(f"{p}/{c}/catalog.h5") for c in CONFIGS)
    folders = [f"{K}/results/blocks/{n}" for n in names] or [p for p in sorted(glob.glob(f"{K}/results/blocks/*")) if ready(p)]
    result = dict(halves=[os.path.basename(f) for f in folders])

    pairs = [swap(f) for f in folders]
    b, cov = fit(pairs, lambda g: g["terms"][:, :, 1:])
    print(len(folders), "half-blocks,", sum(len(g["e"]) for g in pairs), "shapes measured with both PSF models")
    show("swap: b0, b1, eta", b, cov)
    for name, g in zip(result["halves"], pairs):
        show(f"   {name} alone (mean response {g['response'].mean():.3f})", *fit([g], lambda g: g["terms"][:, :, 1:]))

    error = lambda g: (g["terms"][:, :, 1:3] @ b[:2])[:, :, None]  # what the fit says the error does to each shape

    def amplitudes(which, n):
        """Response in each class of galaxies over that of the fit."""
        a, cov = fit(pairs, lambda g: np.concatenate([error(g) * np.eye(n)[which(g).clip(0, n - 1)][:, None], g["terms"][:, :, 3:]], 2))
        return a[:n], np.sqrt(np.diag(cov))[:n]

    n = (len(SIZES) - 1) * (len(SNRS) - 1)
    which = lambda g: (np.digitize(g["size"], SIZES) - 1) * (len(SNRS) - 1) + np.digitize(g["snr"], SNRS) - 1
    a, err = amplitudes(which, n)
    model = sum(np.bincount(which(g), beta(b, g["size"], g["snr"]) / g["response"], n) for g in pairs) / sum(np.bincount(which(g), minlength=n) for g in pairs)
    print(f"beta in cells of size {SIZES} (across) and S/N {SNRS} (down): measured, error, fit; chi2 {(((a - 1) / err) ** 2).sum():.0f} for {n - 2}")
    for v in (a * model, err * model, model):
        print(np.array2string(v.reshape(-1, len(SNRS) - 1).T, precision=2, suppress_small=True))
    s, serr = amplitudes(lambda g: np.digitize(g["spread"], SPREADS) - 1, len(SPREADS) - 1)
    print("response over that of the fit, by spread of T_psf among a galaxy's exposures:", ", ".join(f"{lo}-{hi} {v:.3f} +- {u:.3f}" for lo, hi, v, u in zip(SPREADS, SPREADS[1:], s, serr)))
    result |= dict(beta=b[:2].tolist(), eta=float(b[2]), swap_cov=cov.tolist(), cells=(a * model).tolist(), cells_err=(err * model).tolist(), cells_fit=model.tolist(),
                   spread=s.tolist(), spread_err=serr.tolist())

    def columns(g):
        p = g["terms"][:, :, :1]
        return np.concatenate([p, p * np.log(g["size"])[:, None, None], p * (10 / g["snr"])[:, None, None], error(g), g["terms"][:, :, 3:]], 2)

    truths = {n: dict(np.load(f"{K}/truth/{n}.npz")) for n in {os.path.basename(f)[:2] for f in folders}}
    for kind, read in (("matched", matched), ("selected", selected)):
        for config in CONFIGS:
            gals = [read(truths[os.path.basename(f)[:2]], f"{f}/{config}") for f in folders]
            direct, cov = fit(gals, lambda g: g["x"])
            show(f"{kind} {config}: alpha, beta, eta", direct, cov)
            if kind == "matched":
                result[f"direct_{config}"] = direct.tolist()
            raw = [dict(g, e=g["e"] * g["response"][:, None]) for g in gals]
            a, cov = fit(raw, columns)
            show("   a0, a1, a2, true / swap, eta", a, cov)
            result[f"{kind}_{config}"] = dict(value=a.tolist(), cov=cov.tolist())
    json.dump(result, open(out, "w"), indent=1)
