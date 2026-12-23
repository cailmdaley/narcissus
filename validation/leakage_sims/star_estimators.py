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
the direct answer and the true PSF error of each galaxy, which isolates what the template gets wrong.

Twenty blocks are a small survey: noise in rho pulls beta toward zero, which it does not do over thousands of
square degrees. Two exact symmetries remove most of that noise and leave every expectation as it is:

- rho uses the true shape of each star in place of the measured one, since two stars have independent noise. tau
  keeps the measured stars: their noise is in the galaxies' PSF where that is fitted to every star.
- Every template is averaged with the one for the opposite sign of the true PSF ellipticity (`flipped`), since the
  PSF error does not know that sign. This cancels chance alignments of the PSF with its error."""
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
    """Columns of the held-out stars of a block with a good shape, each star of an exposure once."""
    parts = []
    for out in outs:
        with h5py.File(f"{out}/catalog.h5") as h:
            parts.append({k: v[:] for k, v in h["r0p/stars"].items()})
    s = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    s = {k: v[np.unique(np.stack([s["exposure"], s["ccd"], s["x"], s["y"]], 1), axis=0, return_index=True)[1]] for k, v in s.items()}
    star, model = star_and_model(s)
    ok = (s["HSM_FLAG_STAR"] == 0) & (s["HSM_FLAG_PSF"] == 0) & (np.abs(1 - model[:, 2] / star[:, 2]) < 0.3) & (np.abs(star - model)[:, :2] < 0.1).all(1)
    return {k: v[ok] for k, v in s.items()}


def star_and_model(s):
    """(g1, g2, T) of each star and of the PSF model at its place."""
    return tuple(np.stack([s[f"HSM_{q}_{w}"] for q in ("G1", "G2", "T")], 1) for w in ("STAR", "PSF"))


def star_quantities(star, model):
    """p, d and q of each star, (N, component, 3)."""
    return np.stack([model[:, :2], (star - model)[:, :2], star[:, :2] * (1 - model[:, 2] / star[:, 2])[:, None]], 2)


def cells(world, dec):
    return np.floor(np.stack([world[:, 0] * np.cos(np.radians(dec)), world[:, 1]], 1) / CELL).astype(int)


def read_block(n, config, remake=None):
    """Galaxies and held-out stars of a block; ``remake(galaxies, stars, outs)`` may change either."""
    truth = dict(np.load(f"{K}/truth/{n}.npz"))
    outs = [f"{K}/results/blocks/{n}{h}/{config}" for h in "ab"]
    parts = [matched(truth, o) for o in outs]
    g = dict(concatenate(parts), half=np.repeat([0, 1], [len(p["e"]) for p in parts]))
    g = {k: v[np.unique(g["id"], return_index=True)[1]] for k, v in g.items()}
    s = held_out_stars(outs)
    where, (star, model) = np.stack([s["RA"], s["DEC"]], 1), star_and_model(s)
    if remake:
        g, star, model = remake(g, s, outs)
    pdq, quiet = star_quantities(star, model), star_quantities(s["true"], model)
    dec = g["world"][:, 1].mean()
    of_gal, of_star = cells(g["world"], dec), cells(where, dec)
    used, index, n_gal = np.unique(of_gal, axis=0, return_inverse=True, return_counts=True)
    lookup = {tuple(c): m for c, m in zip(used, n_gal)}
    inside = np.array([lookup.get(tuple(c), 0) for c in of_star])
    n_star = np.unique(of_star, axis=0, return_inverse=True, return_counts=True)
    n_star = n_star[2][n_star[1].ravel()]
    keep = (inside > 0) & np.isfinite(quiet).all((1, 2))
    return dict(g, star_world=where[keep], pdq=pdq[keep], quiet=quiet[keep], star_weight=(inside / n_star)[keep])


def center(blocks):
    """Subtract survey means: of the shapes over galaxies, of p, d, q over stars and over galaxies."""
    mean, quiet = (np.concatenate([b[k] for b in blocks]).mean(0) for k in ("pdq", "quiet"))
    e = np.concatenate([b["e"] for b in blocks]).mean(0)
    x = np.concatenate([b["x"] for b in blocks]).mean(0)
    for b in blocks:
        b["pdq"], b["quiet"], b["e"], b["x"] = b["pdq"] - mean, b["quiet"] - quiet, b["e"] - e, b["x"] - x


def flipped(b):
    """The block with the true PSF ellipticity t reversed and the same PSF errors d: p = t - d becomes -t - d, and q changes sign."""

    def flip(v, error):
        return np.stack([-v[:, :, 0] - 2 * error, v[:, :, 1], -v[:, :, 2]], 2)

    error = b["quiet"][:, :, 1]
    return dict(b, x=flip(b["x"], b["x"][:, :, 1]), pdq=flip(b["pdq"], error), quiet=flip(b["quiet"], error))


def pair_sums(world1, g1, w1, world2, g2, w2):
    """Weighted sums over pairs and total pair weight in each separation bin of xi+."""
    cat = lambda w, g, wt: treecorr.Catalog(ra=w[:, 0], dec=w[:, 1], ra_units="deg", dec_units="deg", g1=g[:, 0], g2=g[:, 1], w=wt)
    gg = treecorr.GGCorrelation(THETA, bin_slop=0.05)
    gg.process(cat(world1, g1, w1), cat(world2, g2, w2))
    return np.stack([gg.xip * gg.weight, gg.weight])


def template_sums(b):
    """Pair sums of each template, (3 star quantities, 3 columns, 2, theta)."""
    sw, pdq, quiet, w = b["star_world"], b["pdq"], b["quiet"], b["star_weight"]
    one_s, one_g = np.ones(len(sw)), np.ones(len(b["e"]))
    rho = lambda weight: np.stack([[pair_sums(sw, quiet[:, :, j], weight, sw, quiet[:, :, i], one_s) for j in range(3)] for i in range(3)])
    at_gal = np.stack([[pair_sums(b["world"], b["x"][:, :, j], one_g, sw, pdq[:, :, i], one_s) for j in range(3)] for i in range(3)])
    return dict(plain=rho(one_s), weighted=rho(w), galaxies=at_gal)


def block_sums(b):
    """Pair sums of tau, (3 star quantities, 2, theta), and of the templates averaged with those of the flipped block."""
    one_s, one_g = np.ones(len(b["pdq"])), np.ones(len(b["e"]))
    tau = np.stack([pair_sums(b["world"], b["e"], one_g, b["star_world"], b["pdq"][:, :, i], one_s) for i in range(3)])
    one, other = template_sums(b), template_sums(flipped(b))
    return dict(tau=tau, **{k: (one[k] + other[k]) / 2 for k in one})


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


def ready(config):
    """Blocks with both halves collected."""
    halves = {os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(f"{K}/results/blocks/*/{config}/catalog.h5")}
    return sorted(h[:2] for h in halves if h.endswith("a") and h[:2] + "b" in halves)


def compare(blocks):
    """Each estimator's theta (measured, noiseless) with its jackknife samples over blocks, and the pair sums."""
    center(blocks)
    var = np.concatenate([b["pdq"] for b in blocks]).var(0).mean(0)
    sums = [block_sums(b) for b in blocks]

    def theta(use):
        t = regress(*(np.concatenate([blocks[i][k] for i in use]) for k in ("e", "x")), concatenate([blocks[i] for i in use])["cell"], n_boot=2)[0]
        return dict(estimate({k: sum(sums[i][k] for i in use) for k in sums[0]}, var, t), direct=np.stack([t, t]))

    n = len(blocks)
    samples = [theta([j for j in range(n) if j != i]) for i in range(n)] if n > 1 else []
    return theta(range(n)), {k: np.array([s[k] for s in samples]) for k in (samples[0] if samples else ())}, sums


def jackknife_error(samples):
    return np.sqrt((len(samples) - 1) / len(samples) * ((samples - samples.mean(0)) ** 2).sum(0))


if __name__ == "__main__":
    config, out = sys.argv[1:3]
    names = sys.argv[3:] or ready(config)
    blocks = [read_block(n, config) for n in names]
    full, samples, sums = compare(blocks)
    print(config, len(blocks), "blocks,", sum(len(b["e"]) for b in blocks), "galaxies,", sum(len(b["pdq"]) for b in blocks), "held-out stars")
    keep = dict(names=names, theta_bins=np.geomspace(THETA["min_sep"], THETA["max_sep"], THETA["nbins"] + 1), **{f"sum_{k}": np.stack([s[k] for s in sums]) for k in sums[0]})
    for k, v in full.items():
        err, derr = (jackknife_error(samples[k]), jackknife_error(samples[k] - samples["direct"])) if samples else (np.full((2, 3), np.nan),) * 2
        keep |= {k: v, f"{k}_err": err, f"{k}_minus_direct_err": derr}
        for i, shapes in enumerate(("measured", "noiseless")):
            print(f"{k:12s} {shapes:9s} " + "  ".join(f"{q} {v[i, j]:+.4f} +- {err[i, j]:.4f} (minus direct {(v - full['direct'])[i, j]:+.4f} +- {derr[i, j]:.4f})" for j, q in enumerate(("alpha", "beta", "eta"))))
    np.savez(out, **keep)
