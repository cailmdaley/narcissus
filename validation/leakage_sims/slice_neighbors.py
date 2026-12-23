"""How much of its shear a galaxy takes from a neighbor at another redshift, by separation and brightness; and each redshift bin's responses from that.

    slice_neighbors.py CATALOGUES OUT.npz BLOCK [BLOCK ...] [--counts cosmos2020_shift.npz]

`slice_responses.py` reads each entry of the table from its own bin. Nearly all of the signal comes from
neighbors within 1 arcsec, and nearly all of the noise from other galaxies, so this script is the quieter estimator and that one its check.

A detection is matched to itself in the + and - draws on each metacalibrated image. Its galaxy is the brightest
true one within 1 arcsec, and its neighbor the brightest galaxy of the sheared slice within 5 arcsec of that galaxy.
The change of the weighted shape, per unit shear and over the bin's metacalibration response, is averaged in cells of
(true separation, neighbor's minus own magnitude) over all bins and slices, times a factor for the range of the galaxy's
own magnitude, fitted along with the cells: the pooled response. A bin's entry for slice s is then its sum over the
bin's own neighbors. "Without the own magnitude" leaves the factor out. Errors are a jackknife over 5 x 5 cells of sky per tile.

``--counts`` predicts the entries for the same galaxies with a deep field's counts (`truth.py --counts`), from the
lists alone."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from slice_responses import N, SIGNAL, STEP, ramp
from truth import SHEAR, SLICES, like_deep_counts, tangent_plane

SEP = np.array([0, 0.3, 0.5, 0.75, 1.0, 1.4, 2.0, 3.0, 5.0])  # arcsec
DMAG = np.array([-20, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 20.0])
OWN = np.array([22, 23, 23.75, 24.5])  # r magnitude of the galaxy itself, edges of the ranges the response is split into
NS, NM = len(SEP) - 1, len(DMAG) - 1
NONE = NS * NM  # the cell of detections with no galaxy of the slice within SEP[-1]
GROWTH = SIGNAL - 1


def brightest(at, xy, mag, radius):
    """Index of the brightest of ``xy`` within ``radius`` of each point, -1 if there is none."""
    out = np.full(len(at), -1)
    m = cKDTree(at).sparse_distance_matrix(cKDTree(xy), radius, output_type="coo_matrix")
    order = np.lexsort((mag[m.col], m.row))
    row, col = m.row[order], m.col[order]
    first = np.r_[True, row[1:] != row[:-1]][: len(row)]
    out[row[first]] = col[first]
    return out


def cells(host, xy, mag, slices, s):
    """Cell of the neighbor in slice ``s`` of the galaxies with index ``host``."""
    of = np.flatnonzero(slices == s)
    n = brightest(xy[host], xy[of], mag[of], SEP[-1])
    out = np.full(len(host), NONE)
    j, i = of[n[n >= 0]], host[n >= 0]
    sep = np.hypot(*(xy[j] - xy[i]).T)
    out[n >= 0] = np.clip(np.digitize(sep, SEP) - 1, 0, NS - 1) * NM + np.digitize(mag[j] - mag[i], DMAG) - 1
    return out


def read(path, s, plane, keep=None):
    names = ["ra", "dec", "image", "g1", "g2", "T", "T_psf_reconv", "s2n", "flags", "z_brightest", f"sep_slice{s}"]
    t = {k: v.to_numpy() for k, v in zip(names, pq.read_table(path, columns=names).columns)}
    ok = (t["flags"] == 0) & np.isfinite(t["z_brightest"]) & np.isfinite(t["g1"] + t["g2"] + t["T"])
    if keep is not None:
        ok &= keep(path)
    t = {k: v[ok] for k, v in t.items()}
    t["w"] = ramp(t["s2n"], 7, 14) * ramp(t["T"] / t["T_psf_reconv"], 0.25, 0.65)
    t["xy"] = np.column_stack(plane.all_world2pix(t["ra"], t["dec"], 0)) * 3600
    t["bin"] = np.digitize(t["z_brightest"], SLICES)
    t["near"] = t[f"sep_slice{s}"] <= SEP[-1]
    return t


def one_tile(folder, truth, keep=None, n=5):
    """Sums per patch of sky, bin, sheared slice, near or far, own magnitude and cell: weight, and the change of w g1 and w g2. Also w, w g per bin and image.
    ``keep(path)`` may give a mask of the rows to use."""
    plane = tangent_plane(*truth["centre"])
    xy, mag, slices = np.column_stack([truth["gal_X0"], truth["gal_Y0"]]).astype(float), truth["gal_MAG"], truth["gal_SLICE"]
    out, shapes, corner = np.zeros((3, n * n, N, N, 2, len(OWN) + 1, NONE + 1)), np.zeros((3, N, 5)), None
    for s in range(N):
        p, m = (read(folder / f"z{s}{sign}.parquet", s, plane, keep) for sign in "pm")
        if corner is None:
            corner, size = p["xy"].min(0), np.ptp(p["xy"], 0) * (1 + 1e-6)
        for t in (p, m):
            for k, v in enumerate((1, t["g1"], t["g2"])):
                np.add.at(shapes[k], (t["bin"], t["image"]), t["w"] * v)
        for image in range(5):
            a, b = ({k: v[t["image"] == image] for k, v in t.items()} for t in (p, m))
            d, j = cKDTree(b["xy"]).query(a["xy"], distance_upper_bound=0.5)
            i = np.flatnonzero(np.isfinite(d))
            _, first = np.unique(j[i], return_index=True)
            i = i[first]
            j = j[i]
            only_a, only_b = np.setdiff1d(np.arange(len(a["w"])), i), np.setdiff1d(np.arange(len(b["w"])), j)
            for t, k, wa, wb, change in ((a, i, a["w"][i], b["w"][j], [a["w"][i] * a[g][i] - b["w"][j] * b[g][j] for g in ("g1", "g2")]),
                                         (a, only_a, a["w"][only_a], 0, [a["w"][only_a] * a[g][only_a] for g in ("g1", "g2")]),
                                         (b, only_b, 0, b["w"][only_b], [-b["w"][only_b] * b[g][only_b] for g in ("g1", "g2")])):
                at = t["xy"][k]
                host = brightest(at, xy, mag, 1.0)
                cell = np.full(len(k), NONE)
                cell[host >= 0] = cells(host[host >= 0], xy, mag, slices, s)
                u = np.clip(((at - corner) / size * n).astype(int), 0, n - 1)
                index = u[:, 0] * n + u[:, 1], t["bin"][k], np.full(len(k), s), t["near"][k].astype(int), np.digitize(np.where(host >= 0, mag[host], 99), OWN), cell
                for q, v in enumerate((0.5 * (wa + wb), *change)):
                    np.add.at(out[q], index, v)
    return out, shapes


def from_list(xy, mag, slices, inside, weight):
    """Share of each bin's weight in each range of own magnitude and cell, per slice, for a list of true galaxies: hosts are the brightest within 1 arcsec."""
    host = np.flatnonzero(inside(xy))
    host = host[brightest(xy[host], xy, mag, 1.0) == host]
    w, b = np.interp(mag[host], *weight), slices[host]
    out = np.zeros((N, N, len(OWN) + 1, NONE + 1))
    for s in range(N):
        np.add.at(out, (b, s, np.digitize(mag[host], OWN), cells(host, xy, mag, slices, s)), w)
    out[np.arange(N), np.arange(N)] = 0
    return out / np.bincount(b, w, N)[:, None, None, None]


class Table:
    """Everything as a function of the patches of sky kept, so that one jackknife serves all numbers."""

    def __init__(self, sums, shapes):
        mean = shapes[1:] / shapes[0]
        r = np.stack([mean[0, :, 1] - mean[0, :, 2], mean[1, :, 3] - mean[1, :, 4]]) / STEP  # component, bin
        self.calibration = r.mean(0)
        self.weight = sums[0]
        self.change = 0.5 * (sums[1] / r[0][:, None, None, None, None] + sums[2] / r[1][:, None, None, None, None]) / (2 * SHEAR)
        self.n = self.weight.shape[0]
        self.other = ~np.eye(N, dtype=bool)
        self.whole = self.weight.sum(0), self.change.sum(0)

    def kept(self, k):
        """Weight and change without patch ``k`` (-1: with all): bin, slice, far or near, own magnitude, cell."""
        return self.whole if k < 0 else (self.whole[0] - self.weight[k], self.whole[1] - self.change[k])

    def bins(self, w):
        return w.sum((2, 3, 4)).max(1)  # total weight of the bin (the same for every slice, to matching)

    def shares(self, k=-1):
        """Share of each bin's weight in each range of own magnitude and cell, per slice."""
        w, _ = self.kept(k)
        return w.sum(2) / self.bins(w)[:, None, None, None]

    def direct(self, k=-1, near=1):
        w, c = self.kept(k)
        return c[:, :, near].sum((-2, -1)) * self.other / self.bins(w)[:, None]

    def response(self, k=-1, by_own=True):
        """Pooled response per cell, and the factor per range of own magnitude, fitted within 1 arcsec."""
        w, c = (np.einsum("bsnmc,bs->mc", v, self.other)[:, :NONE] for v in self.kept(k))
        inner = np.arange(NONE) < np.searchsorted(SEP, 1.0) * NM
        factor = np.ones(len(w))
        for _ in range(20 if by_own else 1):
            seen = factor @ w
            r = np.divide(c.sum(0), seen, out=np.zeros(NONE), where=seen > 0)
            if by_own:
                factor = c[:, inner].sum(1) / (w[:, inner] @ r[inner])
                factor /= (factor @ w[:, inner].sum(1)) / w[:, inner].sum()  # mean one, so that the cells keep their meaning
        return r, factor

    def pooled(self, k=-1, share=None, by_own=True):
        share = self.shares(k) if share is None else share
        r, factor = self.response(k, by_own)
        return np.einsum("bsmc,m,c->bs", share[..., :NONE], factor, r) * self.other

    def jackknife(self, f):
        v = np.stack([f(k) for k in range(self.n)])
        return f(-1), np.sqrt((self.n - 1) / self.n) * (v - v.mean(0))


def error(d):
    return np.sqrt((d**2).sum(0))


def line(name, v, d):
    print(f"  {name:34s}" + "  ".join(f"{1e3 * a:6.2f}±{1e3 * e:4.2f}" for a, e in zip(np.atleast_1d(v), np.atleast_1d(error(d)))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogues", type=Path), p.add_argument("out"), p.add_argument("blocks", nargs="+"), p.add_argument("--counts")
    a = p.parse_args()
    sums, shapes, truths = [], 0, {}
    for block in a.blocks:
        truths[block] = truth = dict(np.load(a.catalogues / block / "truth.npz"))
        for f in sorted((a.catalogues / block).glob("*/z5m.parquet")):
            s, h = one_tile(f.parent, truth)
            sums.append(s), (shapes := shapes + h)
    t = Table(np.concatenate(sums, 1), shapes)
    growth, total = (lambda T: (T * GROWTH).sum(1)[1:5]), (lambda T: T.sum(1))
    number = t.weight.sum((0, 3, 4, 5)).max(1) / shapes.shape[2]
    mean = lambda T: (number @ T.sum(1) / number.sum())[None]
    save = {}
    for title, f in (("added to m by the signal's growth, bins 1 to 4, x1e-3", growth), ("response to all other slices, bins 0 to 5, x1e-3", total), ("the same, mean over bins", mean)):
        print(title)
        both = {"direct, within 5 arcsec": lambda k: f(t.direct(k)), "pooled": lambda k: f(t.pooled(k)), "pooled without the own magnitude": lambda k: f(t.pooled(k, by_own=False)), "direct minus pooled": lambda k: f(t.direct(k)) - f(t.pooled(k)),
                "farther than 5 arcsec (null)": lambda k: f(t.direct(k, 0))}
        for name, g in both.items():
            v, d = t.jackknife(g)
            line(name, v, d), save.update({f"{f is growth and 'growth' or f is total and 'total' or 'mean'}: {name}": [v.tolist(), error(d).tolist()]})
            if name == "direct minus pooled" and len(v) > 1:
                print(f"      chi2 {v @ np.linalg.solve(d.T @ d, v):.1f} for {len(v)}")
    r, dr = t.jackknife(lambda k: t.response(k)[0])
    w = np.einsum("bsnmc,bs->c", t.whole[0], t.other)[:NONE] / 5
    print("pooled response in percent; rows: separation in arcsec; columns: neighbor's minus own magnitude")
    print(" " * 11 + "".join(f"{f'{x:g} to {y:g}':>13}" for x, y in zip(DMAG, DMAG[1:])))
    for i in range(NS):
        print(f"{SEP[i]:4.2f}-{SEP[i + 1]:4.2f}  " + "".join(f"{100 * r[i * NM + j]:7.1f}±{100 * error(dr)[i * NM + j]:4.1f} " if w[i * NM + j] > 1 else f"{'.':>13}" for j in range(NM)))
    own, d_own = t.jackknife(lambda k: t.response(k)[1])
    print(f"factor by the galaxy's own r magnitude, edges {OWN}")
    print("  " + "  ".join(f"{x:5.2f}±{e:4.2f}" for x, e in zip(own, error(d_own))))
    T, dT = t.jackknife(t.pooled)
    D, dD = t.jackknife(t.direct)
    arrays = dict(response=r, response_deviations=dr, response_weight=w, own=OWN, own_factor=own, own_factor_deviations=d_own, separation=SEP, dmag=DMAG, pooled=T, pooled_deviations=dT, direct=D, direct_deviations=dD)
    if a.counts:
        old, new = [], []
        for block, truth in truths.items():
            xy, mag, z = np.column_stack([truth["gal_X0"], truth["gal_Y0"]]).astype(float), truth["gal_MAG"].astype(float), truth["gal_Z"].astype(float)
            seen, hosts = [], []
            for f in sorted((a.catalogues / block).glob("*/z0p.parquet")):
                c = read(f, 0, tangent_plane(*truth["centre"]))
                c = {k: v[c["image"] == 0] for k, v in c.items()}
                seen.append((c["xy"].min(0), c["xy"].max(0)))
                h = brightest(c["xy"], xy, mag, 1.0)
                hosts.append(np.column_stack([mag[h[h >= 0]], c["w"][h >= 0]]))
            inside = lambda q: np.any([((q > lo) & (q < hi)).all(1) for lo, hi in seen], 0)
            on = np.flatnonzero(inside(xy))
            on = on[brightest(xy[on], xy, mag, 1.0) == on]
            m = np.arange(15, 27.01, 0.25)
            hosts = np.concatenate(hosts)
            weight = 0.5 * (m[1:] + m[:-1]), np.histogram(hosts[:, 0], m, weights=hosts[:, 1])[0] / np.maximum(np.histogram(mag[on], m)[0], 1)
            g, x, y = like_deep_counts(dict(MAG=mag, Z=z, RE=mag, Q=mag, N=mag), *xy.T, np.load(a.counts), np.random.default_rng(1))
            old.append(from_list(xy, mag, np.digitize(z, SLICES), inside, weight))
            new.append(from_list(np.column_stack([x, y]), g["MAG"], np.digitize(g["Z"], SLICES), inside, weight))
        old, new = np.mean(old, 0), np.mean(new, 0)
        print("predicted from the lists of galaxies alone, x1e-3")
        for title, f in (("growth", growth), ("total", total)):
            for name, g in (("SKiLLS", lambda k: f(t.pooled(k, old))), ("deep counts", lambda k: f(t.pooled(k, new))), ("deep counts minus SKiLLS", lambda k: f(t.pooled(k, new)) - f(t.pooled(k, old)))):
                v, d = t.jackknife(g)
                line(f"{title}: {name}", v, d), save.update({f"{title} from list: {name}": [v.tolist(), error(d).tolist()]})
        arrays |= dict(from_skills=t.pooled(share=old), from_deep=t.pooled(share=new))
    np.savez(a.out, **arrays)
    Path(a.out).with_suffix(".json").write_text(json.dumps(save, indent=1))
