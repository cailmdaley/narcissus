"""Does the PSF reach galaxies of every kind as it reaches stars? usage: by_kind.py OUT.json TABLE ... [--wide] [--pattern FULL ...]   (tables of leftover.py)

Four numbers, each a slope of what objects ask of the PSF model (g1 and g2 together, or the area dT/T), so that stars and galaxies share one unit:
  leak shape   on the model PSF's ellipticity: a leakage alpha
  leak size    on the model PSF's relative area
  error shape  on what the stars within a few arcminutes ask for: how much of the model's error arrives. The noise of those stars lowers it, for
  error size   stars and galaxies alike, so it is given relative to the slope of the stars themselves.
Each kind of galaxy is compared with the stars of the same tiles. Errors and their correlations come from leaving out patches of 5' x 5'.
"""
import json
import sys

from astropy.table import Table
import numpy as np
from scipy.stats import f as fisher

from narcissus.measure.shared_error import compare_slopes, neighborhood
from read_asks import FLOOR, patches

mag = lambda f: 23.9 - 2.5 * np.log10(np.where(f > 0, f, np.nan))
# The color avoids r, whose flux comes from the same fit as the size.
SPLITS = {
    "brightness (VIS)": ("mag", (20, 22, 23, 24)),
    "size (arcsec)": ("size", (0.05, 0.35, 0.6, 3.0)),
    "color (VIS - H)": ("color", (-1, 0.75, 1.4, 5)),
    "concentration (Sersic n)": ("n", (0.3, 1.0, 2.5, 5.6)),
    "neighbor (arcsec)": ("neighbour", (1.2, 2.5, 4.0, 60)),
}
NUMBERS = ("leak shape", "leak size", "error shape", "error size")
# Frozen before the five new tiles: 6 comparisons for each number, 24 in all.
DIFFERENT, HINT = 0.01 / 24, 0.01


def prepare(t, number, wide=False):
    """Objects of one tile, stars first: what they ask for, what it is compared with, weights, patches, and the columns that define the kinds.

    The frozen clip, 5 sigma of the measurement, also removes stars where the PSF error itself is large. ``wide`` adds the objects' real spread to it."""
    a = lambda k: np.asarray(t[k], float)
    c = dict(mag=a("mag"), size=a("SERSIC_SERSIC_VIS_RADIUS"), n=a("SERSIC_SERSIC_VIS_INDEX"), neighbour=a("neighbour"), color=mag(a("FLUX_DETECTION_TOTAL")) - mag(a("FLUX_H_TEMPLFIT")), point=a("POINT_LIKE_PROB"))
    star = (c["point"] > 0.9) & (c["mag"] > 18.5) & (c["mag"] < 22) & (c["neighbour"] > 2.5)
    galaxy = (c["point"] < 0.1) & (c["mag"] > 20) & (c["mag"] < 24) & (c["size"] > 0.05) & (c["size"] < 3) & (c["neighbour"] > 1.2)
    keys = ("g1", "g2") if number.endswith("shape") else ("dT",)
    x = np.column_stack([a(k) for k in keys])
    e = np.sqrt(np.mean([a(k + "_err") ** 2 + a(k + "_vis") ** 2 for k in keys], 0) + FLOOR[keys[0]] ** 2)
    keep = (star | galaxy) & np.isfinite(x).all(1) & np.isfinite(e)
    for s in (star, galaxy):
        off = np.abs(x - np.median(x[s & keep], 0))
        spread = 1.4826 * np.median(off[s & keep], 0) if wide else 0
        keep &= ~s | (off < 5 * np.hypot(e[:, None], spread)).all(1)
    if number.startswith("leak"):
        T = a("psf_T")
        p = np.column_stack([a("psf_e1"), a("psf_e2")]) if len(keys) == 2 else (T / T[keep].mean() - 1)[:, None]
    else:
        s = np.flatnonzero(star & keep & (e < 2 * FLOOR[keys[0]]))
        itself = np.full(len(t), -1)
        itself[s] = np.arange(len(s))
        p = neighborhood(a("x") / 600, a("y") / 600, x[s], a("x")[s] / 600, a("y")[s] / 600, itself=itself)
    out = dict(x=x, p=p, w=1 / e**2, part=patches(t), star=star, **c)
    out = {k: v[keep] for k, v in out.items()}
    return out


def kinds(d):
    """Masks: stars, all galaxies, then the kinds of each split. Only the split by neighbors takes galaxies with one inside 2.5"."""
    g = ~d["star"]
    alone = g & (d["neighbour"] > 2.5)
    yield "stars", d["star"]
    yield "all galaxies", alone
    for name, (key, edges) in SPLITS.items():
        for lo, hi in zip(edges[:-1], edges[1:]):
            yield f"{name} {lo} to {hi}", (g if key == "neighbour" else alone) & (d[key] > lo) & (d[key] < hi)


def measure(tables, number, wide=False):
    names, X, P, W, part, groups = None, [], [], [], [], []
    for i, t in enumerate(tables):
        d = prepare(t, number, wide)
        k = dict(kinds(d))
        names = list(k)
        x, p = np.full((len(k), *d["x"].shape), np.nan), np.full((len(k), *d["p"].shape), np.nan)
        # Each kind about its own mean in each tile, so that only the pattern across a tile counts.
        for j, m in enumerate(k.values()):
            for out, v in ((x, d["x"]), (p, d["p"])):
                out[j, m] = v[m] - np.average(v[m], axis=0, weights=d["w"][m])
        X.append(x), P.append(p), W.append(d["w"]), part.append(d["part"] + 36 * i), groups.append(np.array(list(k.values())))
    g = np.concatenate(groups, 1)
    x, p, w, part = np.concatenate(X, 1), np.concatenate(P, 1), np.concatenate(W), np.concatenate(part)
    j, i = np.nonzero(g)  # one row per object and kind
    v, C, m = compare_slopes(x[j, i], p[j, i], w[i], part[i], [np.flatnonzero(j == q) for q in range(len(g))], 36 * len(tables))
    return names, v, C, m, g.sum(1)


def against_stars(v, C, m, use, relative):
    """chi2 test that the kinds ``use`` have the slope of the stars (index 0), allowing for a covariance from ``m`` patches."""
    A = np.zeros((len(use), len(v)))
    A[np.arange(len(use)), use], A[:, 0] = 1, -1
    d, S = A @ v, A @ C @ A.T
    k = len(use)
    chi2 = d @ np.linalg.solve(S, d)
    scale = v[0] if relative else 1.0
    return d / scale, np.sqrt(np.diag(S)) / abs(scale), float(chi2), float(fisher.sf(chi2 * (m - k) / (k * (m - 1)), k, m - k))


def borrow(flat, full):
    """The PSF's true pattern, from the full model, for objects measured with a model that is the same everywhere: slopes of 1 should come back."""
    where = {r: i for i, r in enumerate(np.asarray(full["row"]))}
    flat = flat[[r in where for r in np.asarray(flat["row"])]]
    j = [where[r] for r in np.asarray(flat["row"])]
    for k in ("psf_e1", "psf_e2", "psf_T"):
        flat[k] = np.asarray(full[k])[j]
    return flat


def main(out, *files):
    wide, files = "--wide" in files, [f for f in files if f != "--wide"]
    k = files.index("--pattern") if "--pattern" in files else len(files)
    tables = [Table.read(f) for f in files[:k]]
    if k < len(files):
        tables = [borrow(t, Table.read(f)) for t, f in zip(tables, files[k + 1 :])]
    result = {}
    for number in NUMBERS:
        names, v, C, m, count = measure(tables, number, wide)
        relative = number.startswith("error")
        print(f"== {number}: stars {v[0]:+.3f} +- {C[0, 0]**0.5:.3f} ({count[0]}); galaxies minus stars" + (", over the stars' slope" if relative else ""))
        r = dict(stars=[v[0], C[0, 0] ** 0.5], tests={}, kinds={})
        for title, use in [("all galaxies", [1])] + [(s, [2 + 3 * i + q for q in range(3)]) for i, s in enumerate(SPLITS)]:
            d, e, chi2, p = against_stars(v, C, m, use, relative)
            r["tests"][title] = dict(chi2=chi2, p=p)
            for i, u in enumerate(use):
                r["kinds"][names[u]] = [d[i], e[i], int(count[u])]
            print(f"   {title:26s} p {p:7.4f}", "different" if p < DIFFERENT else "hint" if p < HINT else "", "  ", "  ".join(f"{a:+.3f}±{b:.3f}" for a, b in zip(d, e)), " n", [int(count[u]) for u in use])
        result[number] = r
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
