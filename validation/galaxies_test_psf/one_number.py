"""One number: how much less of the PSF model's shape error do galaxies take than stars? usage: one_number.py N OUT.json TABLE ... [--length ARCMIN]

As "error shape, all galaxies" of by_kind.py, with three repairs. Weights and clip use the real scatter of objects with similar errors, so that one
failed fit can't count for much. Tiles count by their own precision, not by the square of their PSF error. The mocks let every star's own fault and
noise pass through the PSF model that it helped to make, as real ones do; their mean, with galaxies and stars alike, is taken off.
"""
import json
import sys

from astropy.table import Table
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from narcissus.measure.shared_error import neighborhood
from narcissus.survey.surveys.unions_conditions import psfex_terms

SIDE = np.linspace(0, 19200, 33)
FOLDS = 5  # of star_psf.StarPSF
spread = lambda v: 1.4826 * np.median(np.abs(v - np.median(v, 0)), 0)


def scatter(x, e, bins=10):
    """Real scatter per component of objects with similar errors ``e``: robust, in ``bins`` of equal number."""
    order = np.argsort(e)
    s = np.empty(len(e))
    for q in np.array_split(order, bins):
        s[q] = np.sqrt((spread(x[q]) ** 2).mean())
    return s


class Tile:
    """One tile's stars (first ``n``) and galaxies: places in arcmin, what they ask for, their scatter."""

    def __init__(self, t):
        a = lambda k: np.asarray(t[k], float)
        p, m, size, alone = a("POINT_LIKE_PROB"), a("mag"), a("SERSIC_SERSIC_VIS_RADIUS"), a("neighbour") > 2.5
        x = np.column_stack([a("g1"), a("g2")])
        e = np.sqrt((a("g1_err") ** 2 + a("g2_err") ** 2 + a("g1_vis") ** 2 + a("g2_vis") ** 2) / 2)
        ok = alone & np.isfinite(x).all(1) & np.isfinite(e)
        star = np.flatnonzero(ok & (p > 0.9) & (m > 18.5) & (m < 22))
        galaxy = np.flatnonzero(ok & (p < 0.1) & (m > 20) & (m < 23) & (size > 0.05) & (size < 3))
        i = np.r_[star, galaxy]
        self.name, self.n, self.x, self.e = str(t.meta.get("TILE")), len(star), x[i], e[i]
        self.xy = np.column_stack([a("x"), a("y")])[i] / 600
        self.mag, self.size, self.made = m[i], size[i], np.asarray(t["psf_star"])[i] & (np.arange(len(i)) < len(star))
        self.s = np.r_[scatter(x[star], e[star]), scatter(x[galaxy], e[galaxy])]

    def slopes(self, x, use=None):
        """Sums whose ratios are the slopes on what the stars within 2' ask for: (galaxies, stars) x (numerator, denominator)."""
        n, w = self.n, 1 / self.s**2
        star = np.arange(len(x)) < n
        middle = np.where(star[:, None], np.median(x[:n], 0), np.median(x[n:], 0))
        ok = (np.abs(x - middle) < 5 * self.s[:, None]).all(1)
        ref = np.flatnonzero(ok[:n] & (self.e[:n] < 0.012))
        itself = np.full(len(x), -1)
        itself[ref] = np.arange(len(ref))
        p = neighborhood(*self.xy.T, x[ref], *self.xy[ref].T, itself=itself)
        out = []
        for kind in (ok & ~star & (True if use is None else use), ok & star):
            v, q, u = x[kind], p[kind], w[kind] / w[kind].sum()
            q = q - u @ q
            out.append(((u * (v * q).sum(1)).sum(), (u * (q**2).sum(1)).sum()))
        return np.array(out)


def combine(S, u):
    """Galaxies minus stars, over the stars, from every tile's `slopes` ``(tiles, 2, 2)`` and weights ``u``."""
    b = S[:, :, 0] / S[:, :, 1]
    return (u @ b[:, 0]) / (u @ b[:, 1]) - 1


class Mock:
    """Draws in which a tile's stars and galaxies hold one patchy error, with correlations exp(-r / ``length``)."""

    def __init__(self, tile, root, rng, faults=True):
        self.t, self.root, self.faults = tile, root, faults
        x, y = tile.xy.T
        self.A = psfex_terms((x.mean(), np.ptp(x) / 2, y.mean(), np.ptp(y) / 2), x, y, 6)
        made = np.flatnonzero(tile.made)
        self.fold = np.full(len(x), -1)
        self.fold[made] = rng.permutation(len(made)) % FOLDS
        self.fits = [(k, np.linalg.pinv(self.A[k])) for k in [made] + [made[self.fold[made] != f] for f in range(FOLDS)]]
        n = tile.n
        cov = lambda x: self.t.slopes(x)[1, 0]
        zero = np.zeros((len(x), 2))
        noise = lambda: self.seen(zero, rng.normal(size=zero.shape) * tile.s[:, None])
        unit = np.mean([cov(self.seen(self.field(rng) * 1e-3, zero)) for _ in range(40)]) / 1e-6
        power = max((cov(tile.x) - np.mean([cov(noise()) for _ in range(40)])) / unit, 0)
        self.strength = np.sqrt(power)
        held = power * np.mean([(self.seen(self.field(rng), zero)[:n] ** 2).mean() for _ in range(10)])
        self.sd = np.sqrt(np.maximum(tile.s**2 - held, (0.3 * tile.s) ** 2))

    def field(self, rng):
        maps = (self.root @ rng.normal(size=(len(self.root), 2))).reshape(len(SIDE), len(SIDE), 2)
        return RegularGridInterpolator((SIDE, SIDE), maps, bounds_error=False, fill_value=None)(self.t.xy[:, ::-1] * 600)

    def seen(self, field, own):
        """What the objects ask for: their error and their own scatter, less the PSF model that the stars, with their own scatter, make."""
        made = field + (own if self.faults else 0)
        out = field + own
        for f, (k, inverse) in zip(range(-1, FOLDS), self.fits):
            i = self.fold == f
            out[i] -= self.A[i] @ (inverse @ made[k])
        return out

    def draw(self, rng, share=1.0):
        """``share`` of the stars' error arrives in galaxies."""
        star = (np.arange(len(self.t.x)) < self.t.n)[:, None]
        own = rng.normal(size=self.t.x.shape) * self.sd[:, None]
        x = self.seen(self.strength * self.field(rng), np.where(star, own, 0))
        return np.where(star, x, share * x + own)


def root(length):
    gx, gy = (v.ravel() / 600 for v in np.meshgrid(SIDE, SIDE))
    return np.linalg.cholesky(np.exp(-np.hypot(gx[:, None] - gx, gy[:, None] - gy) / length) + 1e-6 * np.eye(gx.size))


def weights(D):
    """Weights of the tiles, from the mocks' scatter ``D`` (mocks, tiles, 2, 2) of each tile's own difference of slopes."""
    b = D[..., 0] / D[..., 1]
    d = b[..., 0] - b[..., 1]
    return 1 / np.maximum(spread(d) ** 2, 1e-6)


def judge(tiles, N, length=4.0, seed=11, faults=True, share=1.0):
    rng = np.random.default_rng(seed)
    L = root(length)
    mocks = [Mock(t, L, rng, faults) for t in tiles]
    D = np.array([[t.slopes(m.draw(rng, share)) for t, m in zip(tiles, mocks)] for _ in range(N)])
    S = np.array([t.slopes(t.x) for t in tiles])
    return S, D, [m.strength for m in mocks]


def main(n, out, *files):
    length = 4.0
    if "--length" in files:
        k = files.index("--length")
        length, files = float(files[k + 1]), files[:k]
    tiles = [Tile(Table.read(f)) for f in files]
    S, D, strength = judge(tiles, int(n), length)
    u = weights(D)
    d, mocks = combine(S, u), np.array([combine(q, u) for q in D])
    alone = np.array([combine(np.delete(S, i, 0), np.delete(u, i)) for i in range(len(S))]) if len(S) > 1 else np.array([d])
    jack = np.sqrt((len(S) - 1) / len(S) * ((alone - alone.mean()) ** 2).sum())
    value, error = d - mocks.mean(), mocks.std()
    print(f"length {length}: galaxies minus stars {value:+.3f} ± {error:.3f} (mocks) ± {jack:.3f} (tiles left out); before the mocks' mean of {mocks.mean():+.3f} ± {error / len(mocks) ** 0.5:.3f}: {d:+.3f}")
    b = S[:, :, 0] / S[:, :, 1]
    for t, q, v, w, a in zip(tiles, b, strength, u / u.sum(), alone):
        print(f"   {t.name} stars {t.n:4d} galaxies {len(t.x) - t.n:5d} strength {v:.4f} weight {w:.2f} slopes galaxies {q[0]:.2f} stars {q[1]:.2f}; without it {a - mocks.mean():+.3f}")
    json.dump(dict(length=length, value=value, error=error, jackknife=jack, raw=d, mocks=mocks.tolist(), weights=(u / u.sum()).tolist(), strength=strength, tiles=[t.name for t in tiles], slopes=S.tolist()), open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
