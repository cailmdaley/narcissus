"""The three tests on measured tiles. usage: tests.py REAL.fits ... [--control CONTROL.fits ...] [--sims NULL.fits ...] [--out OUT.json]

1 galaxies against stars: do both ask for the same change of PSF?
2 leakage: the slope of the leftover shear on the PSF's ellipticity.
3 what 3x2pt sees: the two-point function of the leftover shear, against what the stars' own residuals predict.
``--control`` and ``--flat`` hold the same tiles measured with a PSF spoiled on purpose, or one that is the same everywhere; galaxies there are compared with the stars of the real run,
because stars that were chosen or measured wrongly would agree with their own wrong PSF. ``--sims`` calibrates the noise bias of test 1.
"""
import argparse
import json

from astropy.table import Table
import numpy as np
from scipy.stats import chi2
import treecorr

from read_asks import FLOOR, clipped, patches
from tomography import source, weight

KEYS = ("g1", "g2", "dT")
SEP = dict(min_sep=1.0, max_sep=20.0, nbins=5, sep_units="arcmin", bin_slop=0.1, num_threads=1)


def pick(t, kind):
    a = lambda k: np.asarray(t[k], float)
    m, p, size = a("mag"), a("POINT_LIKE_PROB"), a("SERSIC_SERSIC_VIS_RADIUS")
    base = a("neighbour") > 2.5
    if kind == "stars":
        return base & (p > 0.9) & (m > 18.5) & (m < 22)
    color = -2.5 * np.log10(np.maximum(a("flux"), 1e-3))  # r - VIS
    s = base & (p < 0.1) & (m > 20) & (m < 23) & (size > 0.05) & (size < 0.6)
    middle = np.hypot(a("x") - 9600, a("y") - 9600) < 7600
    return {"all": s, "bright": s & (m < 22), "faint": s & (m > 22), "blue": s & (color < 0.25), "red": s & (color > 0.25),
            "small": s & (size < 0.35), "large": s & (size > 0.35), "tile middle": s & middle, "tile edge": s & ~middle}[kind]


GALAXIES = ("all", "bright", "faint", "blue", "red", "small", "large", "tile middle", "tile edge")


def ask(t, kind):
    s, part = pick(t, kind), patches(t)
    if s.sum() < 20:
        s = pick(t, "all")
    return np.array([clipped(np.asarray(t[k], float)[s], np.asarray(t[k + "_err"], float)[s], FLOOR[k], part[s])[:2] for k in KEYS])


def average(x):
    """Inverse-variance mean over tiles of ``(tiles, 3, [value, error])``."""
    x = np.array(x)
    w = 1 / x[..., 1] ** 2
    return np.stack([(w * x[..., 0]).sum(0) / w.sum(0), w.sum(0) ** -0.5], -1)


def galaxies_minus_stars(tiles, stars_from, bias):
    out = {}
    for kind in GALAXIES:
        d = []
        for t, u in zip(tiles, stars_from):
            g, s = ask(t, kind), ask(u, "stars")
            d.append(np.stack([g[:, 0] - s[:, 0] - bias.get(kind, np.zeros(3)), np.hypot(g[:, 1], s[:, 1])], -1))
        out[kind] = average(d)
    return out


def sources(t):
    s = source(t) & (np.asarray(t["neighbour"]) > 2.5)
    x = np.column_stack([np.asarray(t["s1"], float), np.asarray(t["s2"], float)])
    e = np.hypot(np.asarray(t["s1_err"], float), np.asarray(t["s1_vis"], float))
    return s & (np.abs(x - np.median(x[s], 0)).max(1) < 5 * np.hypot(e, 0.02)), x


def leakage(tiles):
    """alpha: the common slope of the leftover on the model's ellipticity about each tile's mean; error from delete-one patches."""
    num, den, mean = [], [], []
    for t in tiles:
        s, x = sources(t)
        w, p = weight(t)[s], np.column_stack([np.asarray(t["psf_e1"], float), np.asarray(t["psf_e2"], float)])[s]
        x, part = x[s], patches(t)[s]
        p = p - np.average(p, axis=0, weights=w)
        c = np.average(x, axis=0, weights=w)
        num += list(np.bincount(part, w * ((x - c) * p).sum(1), minlength=36))
        den += list(np.bincount(part, w * (p**2).sum(1), minlength=36))
        mean.append(np.concatenate([c, np.sqrt(np.sum((w[:, None] * (x - c)) ** 2, 0)) / w.sum()]))
    num, den = np.array(num), np.array(den)
    d = (num.sum() - num) / (den.sum() - den)
    return num.sum() / den.sum(), np.sqrt((len(d) - 1) / len(d) * ((d - d.mean()) ** 2).sum()), np.array(mean)


def two_point(tiles, stars_from, rng, turns=40):
    """xi+ of the leftover; what stars predict for it; its noise, from turning every shear at random; and the scatter between tiles."""
    X, W, S, V, N = [], [], [], [], []
    for t, u in zip(tiles, stars_from):
        s, x = sources(t)
        cat = lambda g: treecorr.Catalog(ra=np.asarray(t["RIGHT_ASCENSION"], float)[s], dec=np.asarray(t["DECLINATION"], float)[s], ra_units="deg", dec_units="deg", g1=g.real, g2=g.imag, w=weight(t)[s])
        run = lambda c: (lambda g: (g.process(c), g)[1])(treecorr.GGCorrelation(**SEP))
        g = x[s, 0] + 1j * x[s, 1]
        r = run(cat(g))
        X.append(r.xip), W.append(r.weight)
        N.append([run(cat(g * np.exp(2j * np.pi * rng.random(len(g))))).xip for _ in range(turns)])
        q = pick(u, "stars")
        z = np.asarray(u["g1"], float) + 1j * np.asarray(u["g2"], float)
        q &= np.abs(z - np.median(z[q].real) - 1j * np.median(z[q].imag)) < 0.05
        c = treecorr.Catalog(ra=np.asarray(u["RIGHT_ASCENSION"], float)[q], dec=np.asarray(u["DECLINATION"], float)[q], ra_units="deg", dec_units="deg", g1=z[q].real, g2=z[q].imag)
        p = run(c)
        R = np.average(np.asarray(t["R"])[s][:, 0, 0] + np.asarray(t["R"])[s][:, 1, 1], weights=weight(t)[s]) / 2
        S.append(R**2 * p.xip), V.append(R**4 * p.varxip)
    X, W, S, V, N = map(np.array, (X, W, S, V, N))
    w = W / W.sum(0)
    noise = np.sqrt((w**2 * N.var(1)).sum(0))
    return dict(theta=r.meanr, xi=(w * X).sum(0), noise=noise, stars=(w * S).sum(0), stars_err=np.sqrt((w**2 * V).sum(0)), tiles=X)


# Frozen on 25 Dec 2026, before any of the five pilot tiles was measured (pando .../galaxies-test-the-psf).
BAND = (0.0137, 0.0073)  # galaxies below 0.6" are this much broader in Subaru r than VIS predicts, in PSF area, against stars of the same tile
WRONG = np.array([0.01, 0.0, 0.03])  # what the spoiled PSF of the control was given


def paired(tiles, spoiled):
    """Mean change of what the same galaxies ask for when the PSF model is spoiled."""
    d = []
    for t, u in zip(tiles, spoiled):
        k = np.flatnonzero(pick(t, "all"))
        where = {r: i for i, r in enumerate(np.asarray(u["row"]))}
        k = np.array([i for i in k if t["row"][i] in where])
        j = np.array([where[t["row"][i]] for i in k])
        w = 1 / (np.asarray(t["dT_err"], float)[k] ** 2 + FLOOR["dT"] ** 2)
        d.append([np.average(np.asarray(u[q], float)[j] - np.asarray(t[q], float)[k], weights=w) for q in KEYS])
    return np.mean(d, 0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("real", nargs="+"), a.add_argument("--control", nargs="+", default=[]), a.add_argument("--flat", nargs="+", default=[])
    a.add_argument("--sims", nargs="+", default=[]), a.add_argument("--out")
    a = a.parse_args()
    read = lambda files: [Table.read(f) for f in files]
    real, spoiled, flat = read(a.real), read(a.control), read(a.flat)
    bias = {k: average([ask(t, k) for t in read(a.sims)])[:, 0] for k in GALAXIES} if a.sims else {}
    for k in ("blue", "red"):  # simulated galaxies have no colors
        if bias:
            bias[k] = bias["all"]
    # A PSF model without any variation leaves the PSF's true pattern in the galaxies; look for it with the pattern that the full model has.
    for t, u in zip(real, flat):
        e = {r: (x, y) for r, x, y in zip(t["row"], t["psf_e1"], t["psf_e2"])}
        u["psf_e1"], u["psf_e2"] = np.array([e.get(r, (np.nan, np.nan)) for r in u["row"]]).T
    flat = [u[np.isfinite(np.asarray(u["psf_e1"]))] for u in flat]
    out, verdict = {}, {}
    for name, tiles in (("real", real), ("spoiled PSF", spoiled), ("flat PSF", flat)):
        if not tiles:
            continue
        d = galaxies_minus_stars(tiles, real, bias)
        print(f"== {name}\n1 galaxies minus stars, 1e-3 (dT/T before the {1e3*BAND[0]:.1f}+-{1e3*BAND[1]:.1f} that galaxies are broader in r)")
        for k, v in d.items():
            print(f"   {k:12s}", "  ".join(f"{q} {1e3*m:+6.1f}±{1e3*e:4.1f} ({m/e:+.1f})" for q, (m, e) in zip(KEYS, v)))
        al, e, c = leakage(tiles)
        mean = (c[:, :2] / c[:, 2:] ** 2).sum(0) / (1 / c[:, 2:] ** 2).sum(0)
        me = (1 / c[:, 2:] ** 2).sum(0) ** -0.5
        print(f"2 alpha {al:+.3f}±{e:.3f} ({al/e:+.1f});  mean leftover {(1e3*mean).round(2)} +- {(1e3*me).round(2)} 1e-3; per tile", (1e3 * c[:, :2]).round(1).tolist())
        x = two_point(tiles, real, np.random.default_rng(4))
        err = np.hypot(x["noise"], x["stars_err"])
        p0, p = (float(chi2.sf(((x["xi"] - m) ** 2 / s**2).sum(), 5)) for m, s in ((0, x["noise"]), (x["stars"], err)))
        print("3 theta", x["theta"].round(1), "\n  xi+ 1e-5", (1e5 * x["xi"]).round(2), "+-", (1e5 * x["noise"]).round(2), "\n  from stars", (1e5 * x["stars"]).round(2), "+-", (1e5 * x["stars_err"]).round(2), f"\n  p against zero {p0:.2g}, against the stars' prediction {p:.2g}")
        out[name] = dict(asks={k: v.tolist() for k, v in d.items()}, alpha=[al, e], mean=[mean.tolist(), me.tolist()], xi={k: v.tolist() for k, v in x.items()}, p_zero=p0, p_stars=p)
        z = d["all"][:, 0] / d["all"][:, 1]
        zT = (d["all"][2, 0] - BAND[0]) / np.hypot(d["all"][2, 1], BAND[1])
        split = max(abs(v[q, 0] / v[q, 1]) for k, v in d.items() for q in (0, 1) if k != "all")
        if name == "real":
            verdict.update({"1a galaxies and stars ask for the same shape, 3 sigma": abs(z[:2]).max() < 3, "1b and the same area, 3 sigma": abs(zT) < 3, "1c in every split, shape, 3.5 sigma": split < 3.5,
                            "2a no leakage, 3 sigma": abs(al / e) < 3, "2b no mean shear, 3 sigma": abs(mean / me).max() < 3, "3 two-point function as stars predict, p > 0.01": p > 0.01})
        elif name == "spoiled PSF":
            q = paired(real, tiles)
            print("same galaxies, spoiled minus real, 1e-3:", (1e3 * q).round(2))
            verdict.update({"C1 spoiled PSF: test 1 sees its shape at 5 sigma": abs(z[0]) > 5, "C2 galaxies return it within 10%": bool((abs(q + WRONG)[[0, 2]] < 0.1 * WRONG[[0, 2]]).all()), "C3 test 3 sees it, p < 1e-6": p < 1e-6})
        else:
            verdict["C4 flat PSF: test 2 sees it at 4 sigma"] = al / e > 4
    print("== verdict")
    for k, v in verdict.items():
        print("  ", "pass" if v else "FAIL", k)
    if a.out:
        json.dump(dict(out, verdict={k: bool(v) for k, v in verdict.items()}), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
