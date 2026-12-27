"""Leakage read off directly, from the true and the fitted PSF each galaxy had.

    direct_leakage.py [--selected] TRUTH.npz OUT/every_star [TRUTH.npz OUT/every_star ...]

Regresses calibrated galaxy shapes, averaged over the four draws, on what the PSF did at the galaxy
itself (`collect.py`), averaged over its exposures with their weights:

    e = alpha g_fit + beta (g_true - g_fit) + eta g_fit (T_true - T_fit) / T_fit + a constant

No star enters, so this is the answer the star-based estimators should return. Galaxies are weighted
equally; errors come from a bootstrap over 6' cells. By default the galaxies are those selected in all
four draws, whose leakage is the response of their shapes alone; --selected takes every selected object
of every draw, where selection leaks too."""
import sys

import h5py
import numpy as np

from narcissus.observe.psf_leakage import leakage_terms
from pairing_scatter import read_arm
from narcissus.images.five_band.truth import ARMS, tangent_plane

NAMES = ("alpha", "beta", "eta")


def galaxy_psfs(out, arm, rows):
    """Exposure-averaged (g1, g2, T) of the true PSF and of the fitted one galaxies got, for catalog rows."""
    with h5py.File(f"{out}/catalog.h5") as h:
        fit = h.attrs["galaxies"]
        o = {k: h[f"{arm}/objects/{k}"][:] for k in ("row", "weight", "true", fit)}
    ok = np.isfinite(o["true"]).all(1) & np.isfinite(o[fit]).all(1)
    n = max(o["row"].max(), rows.max()) + 1
    total = np.bincount(o["row"][ok], o["weight"][ok], n)
    mean = lambda v: np.stack([np.bincount(o["row"][ok], (o["weight"] * v[:, j])[ok], n) for j in range(3)], 1)[rows] / total[rows, None]
    with np.errstate(invalid="ignore"):
        return mean(o["true"]), mean(o[fit])


def exposure_terms(out, arm, c):
    """`leakage_terms` of the catalog rows of an arm (`read_arm`), from the PSFs of each of their exposures."""
    with h5py.File(f"{out}/catalog.h5") as h:
        o = {k: h[f"{arm}/objects/{k}"][:] for k in ("row", "weight", "true", h.attrs["galaxies"])}
        fit = o.pop(h.attrs["galaxies"])
    index = np.full(max(o["row"].max(), c["row"].max()) + 1, -1)
    index[c["row"]] = np.arange(len(c["row"]))
    ok = np.isfinite(o["true"]).all(1) & np.isfinite(fit).all(1) & (index[o["row"]] >= 0)
    return np.asarray(leakage_terms(fit[ok], o["true"][ok], o["weight"][ok], index[o["row"][ok]], c["size"], c["snr"]))


def predictors(true, fit):
    d = true - fit
    return np.stack([fit[:, :2], d[:, :2], fit[:, :2] * (d[:, 2] / fit[:, 2])[:, None]], 2)  # (N, component, 3)


def matched(truth, out):
    """Galaxies selected in all four draws: input galaxy, row in `r0p/catalog`, position, shapes and predictors in each draw, their means, mean `leakage_terms`, response, S/N, size and 6' cell."""
    arms = {a: read_arm(out, a, truth) for a in ARMS}
    first = {a: np.unique(c["id"], return_index=True) for a, c in arms.items()}
    common = sorted(set.intersection(*(set(v[0]) for v in first.values())))
    pick = {a: first[a][1][np.searchsorted(first[a][0], common)] for a in ARMS}
    e_draws = np.stack([arms[a]["e"][pick[a]] for a in ARMS], 1)
    x_draws = np.stack([predictors(*galaxy_psfs(out, a, arms[a]["row"][pick[a]])) for a in ARMS], 1)
    e, x = e_draws.mean(1), x_draws.mean(1)
    mean = lambda k: np.mean([arms[a][k][pick[a]] for a in ARMS], 0)
    world = np.stack([mean("XWIN_WORLD"), mean("YWIN_WORLD")], 1)
    sky = tangent_plane(*truth["centre"]).all_world2pix(world, 0) * 10
    terms = np.mean([exposure_terms(out, a, arms[a])[pick[a]] for a in ARMS], 0)
    ok = np.isfinite(x).all((1, 2)) & np.isfinite(terms).all((1, 2))
    return dict(terms=terms[ok], response=np.full(ok.sum(), np.mean([arms[a]["response"] for a in ARMS])), id=np.array(common)[ok], row=arms["r0p"]["row"][pick["r0p"]][ok], world=world[ok], e=e[ok], e_draws=e_draws[ok], x=x[ok], x_draws=x_draws[ok], snr=np.mean([arms[a]["snr"][pick[a]] for a in ARMS], 0)[ok], size=(mean("NGMIX_T_NOSHEAR") / mean("NGMIX_T_PSF_RECONV_NOSHEAR"))[ok],
                cell=np.unique(np.floor(sky[ok]), axis=0, return_inverse=True)[1].ravel())


def selected(truth, out):
    """Every selected object of every draw, with its own size and S/N; adds what selection does to `matched`."""
    parts = []
    for a in ARMS:
        c = read_arm(out, a, truth)
        x = predictors(*galaxy_psfs(out, a, c["row"]))
        world = np.stack([c["XWIN_WORLD"], c["YWIN_WORLD"]], 1)
        terms = exposure_terms(out, a, c)
        ok = np.isfinite(x).all((1, 2)) & np.isfinite(terms).all((1, 2))
        parts.append(dict(terms=terms[ok], response=np.full(ok.sum(), c["response"].mean()), id=c["id"][ok], world=world[ok], e=c["e"][ok], x=x[ok], snr=c["snr"][ok], size=c["size"][ok]))
    g = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    sky = tangent_plane(*truth["centre"]).all_world2pix(g["world"], 0) * 10
    return dict(g, cell=np.unique(np.floor(sky), axis=0, return_inverse=True)[1].ravel())


def concatenate(parts):
    """Galaxies of several blocks, their cells kept apart."""
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["cell"] = np.concatenate([p["cell"] + sum(q["cell"].max() + 1 for q in parts[:i]) for i, p in enumerate(parts)])
    return out


def normal_equations(e, columns, group):
    """Normal equations of each group for coefficients common to both components, plus a constant for each."""
    n, m = len(e), group.max() + 1
    design = np.concatenate([np.concatenate([columns[:, k], np.eye(2)[np.full(n, k)]], 1) for k in (0, 1)])
    y, c = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([group, group])
    k = design.shape[1]
    ata = np.stack([np.stack([np.bincount(c, design[:, i] * design[:, j], m) for j in range(k)], 1) for i in range(k)], 1)
    return ata, np.stack([np.bincount(c, design[:, i] * y, m) for i in range(k)], 1)


def regress(e, x, cell, n_boot=500, seed=1):
    """Coefficients common to both components, each component with its own constant, and bootstrap errors."""
    ata, aty = normal_equations(e, x, cell)
    m = len(ata)
    draws = np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), n_boot)
    solve = lambda w: np.linalg.solve(np.tensordot(w, ata, 1), w @ aty)
    return solve(np.ones(m))[:3], np.std([solve(w) for w in draws], 0)[:3]


if __name__ == "__main__":
    every = sys.argv[1] == "--selected"
    paths = sys.argv[1 + every:]
    g = concatenate([(selected if every else matched)(dict(np.load(t)), o) for t, o in zip(paths[::2], paths[1::2])])
    print(len(g["e"]), "objects selected in any draw;" if every else "galaxies in all four draws;", "rms of fitted PSF g", g["x"][:, :, 0].std(0).round(4), "of true - fitted", g["x"][:, :, 1].std(0).round(5))

    def show(name, m):
        cell = np.unique(g["cell"][m], return_inverse=True)[1]
        c, s = regress(g["e"][m], g["x"][m], cell)
        print(f"{name:20s} {m.sum():7d}  " + "  ".join(f"{k} {v:+.3f} +- {u:.3f}" for k, v, u in zip(NAMES, c, s)))

    show("all", np.ones(len(g["e"]), bool))
    for key, edges in (("snr", (10, 15, 25, 50, 500)), ("size", (0.4, 0.7, 1, 1.5, 3, 9))):
        for lo, hi in zip(edges, edges[1:]):
            show(f"{key} {lo}-{hi}", (g[key] >= lo) & (g[key] < hi))
