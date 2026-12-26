"""How much of the PSF model's real error should a galaxy ask for, if a star asks for all of it? usage:
  blurred_error.py tile TILE TABLE.fits OUT.npz     reads one tile's images and prints no result
  blurred_error.py read ONE.json OUT.json TILE.npz ...     the expected difference, beside what one_number.py measured on the same tiles

The model's error isn't a pure shear of the PSF. A star shows all its detail, a galaxy blurs it, so the two fits read different amounts from one error.
Here a tile's bright stars give the error as an image: the star less the model that never saw it. The fit of a point and the fits of the tile's real
galaxies read that image. No galaxy's leftover enters. Products of neighboring stars, never of a star with itself, keep single stars' faults out.
"""
import json
import sys

from astropy.table import Table
import numpy as np
from scipy import fft

from narcissus.measure.leftover import CUT, DISC, FIT, LOW, N, PSF, GroundPSF, distort, no_edge, templates, transform
from refit import Retired

WIDTH = 2.0  # arcmin, as in by_kind.py
USE = [0, 1, 2, 4] + PSF


def readers(target, V, P):
    """Images ``(objects, 3, 49, 49)``: their product with an error of the ground's PSF is the (g1, g2, dT) that each object's fit asks for."""
    T = templates(target, 0 * target, V, P)
    G = transform(target)[:, 0] * np.where(LOW, 1 / np.where(LOW, V[0], 1), 0)
    out = []
    for t, g in zip(T, G):
        A = t[USE].reshape(len(USE), -1)[:, DISC].T.astype(float)
        size = np.sqrt((A**2).sum(0))
        to = np.linalg.pinv(A / size, rcond=1e-8)[4:] / size[4:, None]  # the flux is one by construction: the target is its own template
        full = np.zeros((3, FIT * FIT))
        full[:, DISC] = to
        h = FIT // 2
        big = np.zeros((3, N, N))
        big[:, :FIT, :FIT] = full.reshape(3, FIT, FIT)
        w = fft.irfft2(fft.rfft2(np.roll(big, (-h, -h), (1, 2))) * np.conj(g), s=(N, N))
        out.append(np.roll(w, (24, 24), (1, 2))[:, :49, :49])
    return np.array(out)


def tile(name, table, each=24):
    R, t = Retired(name), Table.read(table)
    t = t[[r in R.where for r in np.asarray(t["row"])]]
    a = lambda k: np.asarray(t[k], float)
    psfs, V, m, rng = GroundPSF(R.model), transform(R.vis_psf), R.model, np.random.default_rng(2)
    unit = lambda p: p / p.sum((1, 2))[:, None, None]
    model = unit(np.array([no_edge(m.of(r, p[None])) for r, p in zip(m.row, m.xy)]))
    error = unit(no_edge(m.stamps)) - model
    known = distort(model, 0.01, 0, 0.03) - model
    P = psfs.of(m.row, m.xy)
    point = np.pad(R.vis_psf, (CUT - len(R.vis_psf)) // 2)

    e = np.sqrt((a("g1_err") ** 2 + a("g2_err") ** 2 + a("g1_vis") ** 2 + a("g2_vis") ** 2) / 2 + 0.006**2)
    size = a("SERSIC_SERSIC_VIS_RADIUS")
    g = np.flatnonzero((a("POINT_LIKE_PROB") < 0.1) & (a("mag") > 20) & (a("mag") < 23) & (size > 0.05) & (size < 3) & np.isfinite(e))
    star, back, galaxies, mag, wide = [], [], [], [], []
    for k in range(len(m.row)):
        at = lambda images: readers(images, V, np.repeat(P[k : k + 1], len(images), 0))
        look = lambda w, image: np.einsum("gkyx,yx->gk", w, image)
        q = rng.choice(g, each, p=1 / e[g] ** 2 / (1 / e[g] ** 2).sum())
        seen = R.stamps(np.asarray(t["row"])[q])[0]
        w, noisier = at(seen), at(seen + rng.normal(0, t.meta["SKYV"], seen.shape) * (seen != 0))
        w = 2 * w - noisier  # noise in VIS makes a galaxy look sharper: take off what adding it once more does
        s = at(point[None])
        star.append(look(s, error[k])[0]), galaxies.append(look(w, error[k])), mag.append(a("mag")[q]), wide.append(size[q])
        back.append(np.r_[look(s, known[k])[0], np.median(look(w, known[k]), 0)])
    back = np.array(back)
    print(name, len(star), "stars; a known (0.01, 0, 0.03) read by points", back[:, :3].mean(0).round(4), "and by galaxies", back[:, 3:].mean(0).round(4), flush=True)
    return dict(xy=m.xy / 600, star=np.array(star), galaxies=np.array(galaxies), mag=np.array(mag), size=np.array(wide))


def products(d, use=None):
    """Sums over pairs of stars, one row per star: what galaxies at star i read, times what star j reads, and star times star, in shape and in size."""
    use = (np.ones(d["mag"].shape, bool) if use is None else use) & (np.abs(d["galaxies"]) < 1).all(2)
    g = (d["galaxies"] * use[..., None]).sum(1) / np.maximum(use.sum(1), 1)[:, None]
    s = d["star"]
    good = use.any(1) & (np.abs(s - np.median(s, 0)) < 5 * 1.4826 * np.median(np.abs(s - np.median(s, 0)), 0)).all(1)
    g, s, xy = g[good] - g[good].mean(0), s[good] - s[good].mean(0), d["xy"][good]
    K = np.exp(-0.5 * ((xy[:, None] - xy) ** 2).sum(-1) / WIDTH**2)
    np.fill_diagonal(K, 0)
    p = K @ s / K.sum(1)[:, None]
    part = (np.clip(xy[:, 0] / 32 * 6, 0, 5).astype(int) * 6 + np.clip(xy[:, 1] / 32 * 6, 0, 5).astype(int))
    sums = lambda v: np.bincount(part, v, minlength=36)
    return {k: (sums((g[:, c] * p[:, c]).sum(1)), sums((s[:, c] * p[:, c]).sum(1))) for k, c in (("shape", [0, 1]), ("size", [2]))}


def left_out(f, n):
    """``f`` of all ``n`` tiles, and its error from leaving out one tile at a time."""
    d = np.array([f(np.delete(np.arange(n), i)) for i in range(n)])
    return f(np.arange(n)), np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum())


def read(one, out, *files):
    one = json.load(open(one))
    tiles = [dict(np.load(f)) for f in files]
    assert [str(d["name"]) for d in tiles] == one["tiles"]
    u, S, n = np.array(one["weights"]), np.array(one["slopes"]), len(tiles)
    b = S[:, :, 0] / S[:, :, 1]
    measured = lambda k: (u[k] @ b[k, 0]) / (u[k] @ b[k, 1]) - 1 - np.mean(one["mocks"])
    kinds = {"all galaxies": lambda d: d["mag"] > 0, "VIS 20 to 22": lambda d: d["mag"] < 22, "VIS 22 to 23": lambda d: d["mag"] > 22,
             "< 0.35 arcsec": lambda d: d["size"] < 0.35, "0.35 to 0.6": lambda d: (d["size"] > 0.35) & (d["size"] < 0.6), "> 0.6 arcsec": lambda d: d["size"] > 0.6}
    result = {}
    for name, f in kinds.items():
        v = np.array([p[0].sum() / p[1].sum() - 1 for p in (products(d, f(d))["shape"] for d in tiles)])
        result[name] = [*left_out(lambda k: np.average(v[k], weights=u[k]), n), v.tolist()]
        print(f"{name:16s} galaxies minus stars in shape error, expected from stars alone {result[name][0]:+.3f} ± {result[name][1]:.3f}")
    v = np.array(result["all galaxies"][2])
    result["measured"], result["measured minus expected"] = left_out(measured, n), left_out(lambda k: measured(k) - np.average(v[k], weights=u[k]), n)
    for k in ("measured", "measured minus expected"):
        print(f"{k:24s} {result[k][0]:+.3f} ± {result[k][1]:.3f}")
    json.dump(result, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1] == "tile":
        name, table, out = sys.argv[2:]
        np.savez_compressed(out, name=name, **tile(name, table))
    else:
        read(*sys.argv[2:])
