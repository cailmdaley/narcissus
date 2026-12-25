"""Do galaxies hold a PSF-like error that stars don't? xi+(galaxies) - 2 R xi+(galaxies, stars) + R^2 xi+(stars) is zero if both see one field.

usage: galaxies_only.py N OUT.json REAL.fits ... --control CONTROL.fits ...
Uncorrected shears, tile means removed, against the mocks of sampling.py. Proposed by a reviewer after the pilot was read, so it is exploratory.
Each tile's R is one number; mocks give every galaxy its own.
"""
import json
import sys

from astropy.table import Table
import numpy as np
import treecorr

from sampling import Tile
from tests import SEP, sources


def pair(x, y, g, w, u, v, z):
    c = lambda x, y, g, w=None: treecorr.Catalog(x=x / 600, y=y / 600, x_units="arcmin", y_units="arcmin", g1=g.real, g2=g.imag, w=w)
    a, b = c(x, y, g - np.average(g, weights=w), w), c(u, v, z - z.mean())
    out = []
    for q in ((a,), (a, b), (b,)):
        k = treecorr.GGCorrelation(**SEP)
        k.process(*q)
        out.append(k.xip)
    return np.array(out)


def statistic(t, g, z):
    a, b, c = pair(t.gx, t.gy, g, t.w, t.sx, t.sy, z)
    return a - 2 * t.R * b + t.R**2 * c


def main():
    k = sys.argv.index("--control")
    n, files, control = int(sys.argv[1]), sys.argv[3:k], sys.argv[k + 1 :]
    result = {}
    for length in (4.0,):
        for own in (False, True):
            rng = np.random.default_rng(11)
            tiles = []
            for f, u in zip(files, control):
                t = Tile(Table.read(f), Table.read(u), length, "raw")
                q = Table.read(f)
                s, _ = sources(q)
                r = np.asarray(q["R"], float)[s]
                t.each = (r[:, 0, 0] + r[:, 1, 1]) / 2 if own else t.R
                t.calibrate(rng)
                tiles.append(t)
            data = np.array([statistic(t, t.g, t.z) for t in tiles])
            mocks = []
            for _ in range(n):
                row = []
                for t in tiles:
                    s, g = t.field(rng)
                    s = np.sqrt(t.power) * s + t.sd * (rng.normal(size=(len(s), 2)) @ [1, 1j])
                    row.append(statistic(t, t.g * np.exp(2j * np.pi * rng.random(len(g))) + t.each * np.sqrt(t.power) * g, s))
                mocks.append(row)
            mocks = np.array(mocks)
            for by, w in (("least variance", 1 / mocks.var(0)), ("pairs", np.array([t.data[1] for t in tiles]))):
                w = w / w.sum(0)
                x, m = (w * data).sum(0), (w * mocks).sum(1)
                inv = np.linalg.inv(np.cov(m.T))
                chi = lambda v: np.einsum("...i,ij,...j->...", v - m.mean(0), inv, v - m.mean(0))
                p = (chi(m) >= chi(x)).mean()
                name = f"length {length}', R {'of each galaxy' if own else 'one per tile'}, tiles by {by}"
                result[name] = dict(data=x.tolist(), mean=m.mean(0).tolist(), sd=m.std(0).tolist(), chi2=float(chi(x)), p=float(p), tiles=data.tolist(), tile_sd=mocks.std(0).tolist())
                print(f"{name}: 1e-5: data {(1e5*x).round(2)}, mocks {(1e5*m.mean(0)).round(2)} +- {(1e5*m.std(0)).round(2)}; chi2 {chi(x):.1f} of 5, p {p:.4f}")
            print("   per tile, sigma:", ((data - mocks.mean(0)) / mocks.std(0)).round(1).tolist(), flush=True)
    json.dump(result, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
