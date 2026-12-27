"""Do galaxies hold a PSF-like error that stars don't? xi+(galaxies) - 2 R xi+(galaxies, stars) + R^2 xi+(stars) is zero if both see one field.

usage: galaxies_only.py N OUT.json REAL.fits ...
Uncorrected shears, tile means removed, against mocks. The line fixed for new tiles is one R per tile and tiles averaged for least variance.
"""
import json
import sys

from astropy.table import Table
import numpy as np

from sampling import tile_field


def main():
    n, files = int(sys.argv[1]), sys.argv[3:]
    result = {}
    for own in (False, True):
        rng = np.random.default_rng(11)
        tiles = [tile_field(Table.read(f), "raw", own=own) for f in files]
        for t in tiles:
            t.calibrate(rng)
        data = np.array([t.galaxies_only(t.g, t.z) for t in tiles])
        mocks = np.array([[t.galaxies_only(*t.mock(rng)) for t in tiles] for _ in range(n)])
        for by, w in (("least variance", 1 / mocks.var(0)), ("pairs", np.array([t.against_stars(t.g, t.z)[1] for t in tiles]))):
            w = w / w.sum(0)
            x, m = (w * data).sum(0), (w * mocks).sum(1)
            inv = np.linalg.inv(np.cov(m.T))
            chi = lambda v: np.einsum("...i,ij,...j->...", v - m.mean(0), inv, v - m.mean(0))
            p = (chi(m) >= chi(x)).mean()
            name = f"R {'of each galaxy' if own else 'one per tile'}, tiles by {by}"
            result[name] = dict(data=x.tolist(), mean=m.mean(0).tolist(), sd=m.std(0).tolist(), chi2=float(chi(x)), p=float(p), tiles=data.tolist(), tile_sd=mocks.std(0).tolist())
            print(f"{name}: 1e-5: data {(1e5*x).round(2)}, mocks {(1e5*m.mean(0)).round(2)} +- {(1e5*m.std(0)).round(2)}; chi2 {chi(x):.1f} of 5, p {p:.4f}")
        print("   per tile, sigma:", ((data - mocks.mean(0)) / mocks.std(0)).round(1).tolist(), flush=True)
    json.dump(result, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
