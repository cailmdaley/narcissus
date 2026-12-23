"""Leakage from the star-based estimators, against the answer read off at the galaxies.

    star_estimators.py CONFIG OUT.npz [NN ...]

CONFIG is `every_star` or `training_stars`; NN are blocks (default: all with both halves in
$K/results/blocks). For each block, tau correlates the four-draw mean shapes of the galaxies with
three quantities at the held-out stars, p (model ellipticity), d (star minus model), and
q = g_star (T_star - T_model) / T_star; the fit solves tau = rho theta, theta = (alpha, beta, eta),
with one of three templates rho:

- `plain`: star pairs, every star alike.
- `weighted`: one star of each pair weighted by n_gal / n_star of its 27' cell (shear_psf_leakage#63).
- `at galaxies`: the alpha column from the PSF model at the galaxies, the others from plain star pairs.

`direct` is `direct_leakage.regress` on the same galaxies. Blocks are added pair by pair, as one survey
would be, and jackknifed. Each estimator is run on the measured shapes and on noiseless ones built from
the direct answer and the true PSF error of each galaxy, which isolates what the template gets wrong."""
import glob
import os
import sys

import h5py
import numpy as np
import treecorr

from block import K
from direct_leakage import concatenate, matched, regress

THETA = dict(min_sep=1.0, max_sep=100.0, nbins=10, sep_units="arcmin")
CELL = 0.45  # degrees


def held_out_stars(outs):
    """Positions, exposure and (p, d, q) of the held-out stars of a block, each star of an exposure once."""
    parts = []
    for out in outs:
        with h5py.File(f"{out}/catalog.h5") as h:
            parts.append({k: v[:] for k, v in h["r0p/stars"].items()})
    s = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    s = {k: v[np.unique(np.stack([s["exposure"], s["ccd"], s["x"], s["y"]], 1), axis=0, return_index=True)[1]] for k, v in s.items()}
    star, model = (np.stack([s[f"HSM_{q}_{w}"] for q in ("G1", "G2")], 1) for w in ("STAR", "PSF"))
    size = 1 - s["HSM_T_PSF"] / s["HSM_T_STAR"]
    ok = (s["HSM_FLAG_STAR"] == 0) & (s["HSM_FLAG_PSF"] == 0) & (np.abs(size) < 0.3) & (np.abs(star - model) < 0.1).all(1)
    return np.stack([s["RA"], s["DEC"]], 1)[ok], np.stack([model, star - model, star * size[:, None]], 2)[ok], s["exposure"][ok]


def cells(world, dec):
    return np.floor(np.stack([world[:, 0] * np.cos(np.radians(dec)), world[:, 1]], 1) / CELL).astype(int)


def read_block(n, config):
    truth = dict(np.load(f"{K}/truth/{n}.npz"))
    outs = [f"{K}/results/blocks/{n}{h}/{config}" for h in "ab"]
    g = concatenate([matched(truth, o) for o in outs])
    g = {k: v[np.unique(g["id"], return_index=True)[1]] for k, v in g.items()}
    where, pdq, _ = held_out_stars(outs)
    dec = g["world"][:, 1].mean()
    of_gal, of_star = cells(g["world"], dec), cells(where, dec)
    used, index, n_gal = np.unique(of_gal, axis=0, return_inverse=True, return_counts=True)
    lookup = {tuple(c): m for c, m in zip(used, n_gal)}
    inside = np.array([lookup.get(tuple(c), 0) for c in of_star])
    n_star = np.unique(of_star, axis=0, return_inverse=True, return_counts=True)
    n_star = n_star[2][n_star[1].ravel()]
    keep = inside > 0
    return dict(g, star_world=where[keep], pdq=pdq[keep], star_weight=(inside / n_star)[keep])


def center(blocks):
    """Subtract survey means: of the shapes over galaxies, of p, d, q over stars and over galaxies."""
    stars = np.concatenate([b["pdq"] for b in blocks])
    mean = stars.mean(0)
    e = np.concatenate([b["e"] for b in blocks]).mean(0)
    x = np.concatenate([b["x"] for b in blocks]).mean(0)
    for b in blocks:
        b["pdq"], b["e"], b["x"] = b["pdq"] - mean, b["e"] - e, b["x"] - x


def pair_sums(world1, g1, w1, world2, g2, w2):
    """Weighted sums over pairs and total pair weight in each separation bin of xi+."""
    cat = lambda w, g, wt: treecorr.Catalog(ra=w[:, 0], dec=w[:, 1], ra_units="deg", dec_units="deg", g1=g[:, 0], g2=g[:, 1], w=wt)
    gg = treecorr.GGCorrelation(THETA, bin_slop=0.05)
    gg.process(cat(world1, g1, w1), cat(world2, g2, w2))
    return np.stack([gg.xip * gg.weight, gg.weight])


def block_sums(b):
    """Pair sums (two shapes: measured, noiseless), each (3 star quantities, columns, 2, theta)."""
    sw, pdq, w = b["star_world"], b["pdq"], b["star_weight"]
    one_s, one_g = np.ones(len(sw)), np.ones(len(b["e"]))
    tau = lambda e: np.stack([pair_sums(b["world"], e, one_g, sw, pdq[:, :, i], one_s) for i in range(3)])
    rho = lambda weight: np.stack([[pair_sums(sw, pdq[:, :, j], weight, sw, pdq[:, :, i], one_s) for j in range(3)] for i in range(3)])
    at_gal = np.stack([[pair_sums(b["world"], b["x"][:, :, j], one_g, sw, pdq[:, :, i], one_s) for j in range(3)] for i in range(3)])
    return dict(tau=tau(b["e"]), plain=rho(one_s), weighted=rho(w), galaxies=at_gal)


def solve(tau, rho, pairs, var):
    """theta from tau (3, n) and rho (3, 3, n), weighted by the shape noise of each tau."""
    weight = (pairs / var[:, None]).ravel()
    a = np.moveaxis(rho, 1, 2).reshape(-1, 3)
    return np.linalg.solve(a.T @ (a * weight[:, None]), a.T @ (weight * tau.ravel()))


def estimate(sums, var, theta):
    """theta of every estimator from pair sums, on measured and on noiseless shapes."""
    ratio = {k: sums[k][..., 0, :] / sums[k][..., 1, :] for k in sums}
    pairs = sums["tau"][:, 1]
    templates = dict(plain=ratio["plain"], weighted=ratio["weighted"],
                     at_galaxies=np.concatenate([ratio["galaxies"][:, :1], ratio["plain"][:, 1:]], 1), true_error=ratio["galaxies"])
    noiseless = np.einsum("j,ijt->it", theta, ratio["galaxies"])
    return {k: np.stack([solve(t, rho, pairs, var) for t in (ratio["tau"], noiseless)]) for k, rho in templates.items()}


if __name__ == "__main__":
    config, out = sys.argv[1:3]
    names = sys.argv[3:] or sorted({os.path.basename(p)[:2] for p in glob.glob(f"{K}/results/blocks/??b") if os.path.exists(f"{p}/{config}/catalog.h5") and os.path.exists(f"{p[:-1]}a/{config}/catalog.h5")})
    blocks = [read_block(n, config) for n in names]
    center(blocks)
    var = np.concatenate([b["pdq"] for b in blocks]).var(0).mean(0)
    sums = [block_sums(b) for b in blocks]
    direct = lambda use: regress(*(np.concatenate([blocks[i][k] for i in use]) for k in ("e", "x")), concatenate([blocks[i] for i in use])["cell"], n_boot=2)[0]
    total = lambda use: {k: sum(sums[i][k] for i in use) for k in sums[0]}
    everything = list(range(len(blocks)))
    theta = direct(everything)
    full = dict(estimate(total(everything), var, theta), direct=np.stack([theta, theta]))
    samples = {k: [] for k in full}
    for i in everything if len(blocks) > 1 else []:
        use = [j for j in everything if j != i]
        t = direct(use)
        for k, v in dict(estimate(total(use), var, t), direct=np.stack([t, t])).items():
            samples[k].append(v)
    n = len(blocks)
    print(config, n, "blocks,", sum(len(b["e"]) for b in blocks), "galaxies,", sum(len(b["pdq"]) for b in blocks), "held-out stars")
    keep = dict(names=names, theta_bins=np.geomspace(THETA["min_sep"], THETA["max_sep"], THETA["nbins"] + 1), **{f"sum_{k}": np.stack([s[k] for s in sums]) for k in sums[0]})
    for k, v in full.items():
        s = np.array(samples[k]) if n > 1 else np.full((1, 2, 3), np.nan)  # one block gives no error
        d = s - (np.array(samples["direct"]) if n > 1 else 0)
        err = lambda x: np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))
        keep |= {k: v, f"{k}_err": err(s), f"{k}_minus_direct_err": err(d)}
        for i, shapes in enumerate(("measured", "noiseless")):
            print(f"{k:12s} {shapes:9s} " + "  ".join(f"{q} {v[i, j]:+.4f} +- {err(s)[i, j]:.4f} (minus direct {v[i, j] - theta[j]:+.4f} +- {err(d)[i, j]:.4f})" for j, q in enumerate(("alpha", "beta", "eta"))))
    np.savez(out, **keep)
