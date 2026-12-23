"""How PSF leakage depends on a galaxy's size and S/N: the coefficients of the catalog-level mock.

    response_fit.py OUT.json [NN<a|b> ...]     half-blocks (default: all in $K/results/blocks)

Two measurements, with v = (T / T_PSF)^-0.8 and q = 10 / (S/N):

1. The same images measured with two PSF models (`every_star` and `training_stars`). Shape and pixel noise
   cancel in the difference, which gives beta(size, S/N) = b0 v + b1 v^2 q, and eta, precisely.
2. The four-draw mean shapes against the true PSF (`direct_leakage.matched`), which give
   alpha = a0 + a1 ln(size) + a2 q, and the factor by which beta of the true error differs from step 1.

Prints beta in cells of size and S/N beside the fit. Errors: jackknife over half-blocks, or a bootstrap
over 6' cells when there are fewer than four."""
import glob
import json
import os
import sys

import h5py
import numpy as np

from block import K
from direct_leakage import matched, selected
from truth import ARMS

POWER = -0.8
SIZES, SNRS = (0.4, 0.55, 0.7, 0.9, 1.2, 1.7, 2.4, 3.6, 9.0), (10, 13, 17, 25, 40, 80, 500)
CONFIGS = ("every_star", "training_stars")


def beta_terms(size, snr):
    v = size**POWER
    return np.stack([v, v * v * 10 / snr], 1)


def swap(folder):
    """Change of every selected shape, and of its PSF model, between the two choices of the galaxies' PSF."""
    parts = []
    for arm in ARMS:
        cats = []
        for config in CONFIGS:
            with h5py.File(f"{folder}/{config}/catalog.h5") as h:
                cats.append({k: v[:] for k, v in h[f"{arm}/catalog"].items()})
        a, b = cats
        assert np.array_equal(a["NUMBER"], b["NUMBER"]) and np.array_equal(a["TILE_ID"], b["TILE_ID"])
        both = lambda k: (a[k] + b[k]) / 2
        with np.errstate(all="ignore"):
            size = (a["NGMIX_T_NOSHEAR"] / a["NGMIX_T_PSF_RECONV_NOSHEAR"] + b["NGMIX_T_NOSHEAR"] / b["NGMIX_T_PSF_RECONV_NOSHEAR"]) / 2
        snr = both("NGMIX_SNR_NOSHEAR")
        ok = (a["FLAGS"] <= 2) & (a["NGMIX_MCAL_FLAGS"] == 0) & (b["NGMIX_MCAL_FLAGS"] == 0) & (snr > 10) & (snr < 500) & (size > 0.4) & (size < 9)
        shape = lambda c: np.stack([c["NGMIX_G1_NOSHEAR"], c["NGMIX_G2_NOSHEAR"]], 1)
        psf = lambda c: np.stack([c[f"NGMIX_{q}_PSF_ORIG_NOSHEAR"] for q in ("G1", "G2", "T")], 1)
        response = np.array([(a["NGMIX_G1_1P"] - a["NGMIX_G1_1M"])[ok].mean(), (a["NGMIX_G2_2P"] - a["NGMIX_G2_2M"])[ok].mean()]) / 0.02
        d, p = psf(a) - psf(b), (psf(a) + psf(b)) / 2  # an error is true minus model, so the sign of a change is turned
        x = np.stack([d[:, :2], p[:, :2] * (d[:, 2] / p[:, 2])[:, None]], 2)
        e = (shape(b) - shape(a)) / response
        ok &= np.isfinite(x).all((1, 2)) & np.isfinite(e).all(1)
        cell = np.floor(np.stack([a["XWIN_WORLD"] * np.cos(np.radians(a["YWIN_WORLD"])), a["YWIN_WORLD"]], 1) * 10)
        parts.append(dict(e=e[ok], x=x[ok], size=size[ok], snr=snr[ok], cell=cell[ok]))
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
    eta_column = lambda g: g["x"][:, :, 1:]
    scaled = lambda error, terms: error[:, :, None] * terms[:, None, :]
    b, cov = fit(pairs, lambda g: np.concatenate([scaled(g["x"][:, :, 0], beta_terms(g["size"], g["snr"])), eta_column(g)], 2))
    print(len(folders), "half-blocks,", sum(len(g["e"]) for g in pairs), "shapes measured with both PSF models")
    show("swap: one beta, eta", *fit(pairs, lambda g: g["x"]))
    show("swap: beta v, v^2 q, eta", b, cov)
    which = lambda g: (np.digitize(g["size"], SIZES) - 1) * (len(SNRS) - 1) + np.digitize(g["snr"], SNRS) - 1
    n = (len(SIZES) - 1) * (len(SNRS) - 1)
    c, ccov = fit(pairs, lambda g: np.concatenate([scaled(g["x"][:, :, 0], np.eye(n)[which(g).clip(0, n - 1)]), eta_column(g)], 2))
    power = sum(np.stack([np.bincount(which(g), (g["x"][:, :, 0] ** 2).sum(1) * w, n) for w in np.c_[np.ones(len(g["e"])), beta_terms(g["size"], g["snr"])].T]) for g in pairs)
    model, err = b[:2] @ (power[1:] / power[0]), np.sqrt(np.diag(ccov))[:n]
    print(f"cells of size {SIZES} (across) and S/N {SNRS} (down): measured, error, fit; chi2 {(((c[:n] - model) / err) ** 2).sum():.0f} for {n - 2}")
    for v in (c[:n], err, model):
        print(np.array2string(v.reshape(-1, len(SNRS) - 1).T, precision=2, suppress_small=True))
    result |= dict(beta=b[:2].tolist(), eta=float(b[2]), swap_cov=cov.tolist(), cells=c[:n].tolist(), cells_err=err.tolist(), cells_fit=model.tolist())

    def columns(g):
        p, error, eta = np.moveaxis(g["x"], 2, 0)
        return np.stack([p, p * np.log(g["size"])[:, None], p * (10 / g["snr"])[:, None], error * (beta_terms(g["size"], g["snr"]) @ b[:2])[:, None], eta], 2)

    truths = {n: dict(np.load(f"{K}/truth/{n}.npz")) for n in {os.path.basename(f)[:2] for f in folders}}
    for kind, read in (("matched", matched), ("selected", selected)):
        for config in CONFIGS:
            gals = [read(truths[os.path.basename(f)[:2]], f"{f}/{config}") for f in folders]
            direct, cov = fit(gals, lambda g: g["x"])
            show(f"{kind} {config}: alpha, beta, eta", direct, cov)
            if kind == "matched":
                result[f"direct_{config}"] = direct.tolist()
            a, cov = fit(gals, columns)
            show("   a0, a1, a2, beta / swap, eta", a, cov)
            result[f"{kind}_{config}"] = dict(value=a.tolist(), cov=cov.tolist())
    json.dump(result, open(out, "w"), indent=1)
