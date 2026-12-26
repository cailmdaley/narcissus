"""How far apart may the leftovers of galaxies and stars be in test 3 when both see the same PSF error?

usage: sampling.py N OUT.json REAL.fits ... --control CONTROL.fits ...
``R`` is the response of the fit before its correction for VIS noise, which raises the response by 10 to 30%. So the frozen test 3, corrected shears
with ``R``, predicts too little from the stars. Here both sides are alike: "raw" takes shears before that correction with ``R``; "corrected" scales ``R``
to the response that the spoiled PSF (0.01 in g1) measures in each tile; "frozen" is the test as it was.
"""
import json
import sys

from astropy.table import Table
import numpy as np

from narcissus.measure.shared_error import Field
from tests import WRONG, pick, sources
from tomography import weight


def gain(t, u):
    """Measured over linear response of the corrected shear to a PSF error."""
    s, _ = sources(t)
    where = {r: i for i, r in enumerate(np.asarray(u["row"]))}
    k = np.array([i for i in np.flatnonzero(s) if t["row"][i] in where])
    j = np.array([where[t["row"][i]] for i in k])
    d = np.asarray(t["s1"], float)[k] - np.asarray(u["s1"], float)[j]
    ok, w = np.abs(d) < 0.3, weight(t)[k]
    return np.average(d[ok], weights=w[ok]) / WRONG[0] / np.average(np.asarray(t["R"])[k][ok, 0, 0], weights=w[ok])


def star_shears(t):
    """Isolated stars without outliers, and the PSF shear each asks for."""
    z = np.asarray(t["g1"], float) + 1j * np.asarray(t["g2"], float)
    q = pick(t, "stars")
    return q & (np.abs(z - np.median(z[q].real) - 1j * np.median(z[q].imag)) < 0.05), z


def tile_field(t, mode, length=4.0, control=None, own=False):
    a = lambda k: np.asarray(t[k], float)
    s, x = sources(t)
    if mode == "raw":
        x = x + np.column_stack([a("s1_bias"), a("s2_bias")])
    q, z = star_shears(t)
    w, R = weight(t)[s], np.asarray(t["R"])[s]
    each = (R[:, 0, 0] + R[:, 1, 1]) / 2
    mean = np.average(R[:, 0, 0] + R[:, 1, 1], weights=w) / 2 * (gain(t, control) if mode == "corrected" else 1)
    return Field(a("x")[s] / 600, a("y")[s] / 600, (x[:, 0] + 1j * x[:, 1])[s], w, mean, a("x")[q] / 600, a("y")[q] / 600, z[q], np.asarray(t["psf_star"])[q], length, each if own else None)


def combine(tiles, draws):
    x, w, s, v = map(np.array, zip(*draws))
    w = w / w.sum(0)
    noise = (w**2 * [t.noise for t in tiles]).sum(0)
    return (w * x).sum(0), (w * s).sum(0), noise, (w**2 * v).sum(0)


def main():
    k = sys.argv.index("--control") if "--control" in sys.argv else len(sys.argv)
    n, out, files, control = int(sys.argv[1]), sys.argv[2], sys.argv[3:k], sys.argv[k + 1 :]
    result = {}
    for mode, length in (("frozen", 4.0), ("raw", 4.0), ("corrected", 4.0), ("raw", 2.0), ("raw", 8.0)):
        if mode == "corrected" and not control:
            continue
        rng = np.random.default_rng(7)
        tiles = [tile_field(Table.read(f), mode, length, Table.read(u) if u else None) for f, u in zip(files, control or [None] * len(files))]
        for t in tiles:
            t.calibrate(rng)
        chi = lambda x, s, a, b: ((x - s) ** 2 / (a + b)).sum()
        X, S, A, B = combine(tiles, [t.against_stars(t.g, t.z) for t in tiles])
        data = chi(X, S, A, B)
        mocks = [combine(tiles, [t.against_stars(*t.mock(rng)) for t in tiles]) for _ in range(n)]
        C = np.array([chi(*m) for m in mocks])
        x, s = np.array([m[0] for m in mocks]), np.array([m[1] for m in mocks])
        result[f"{mode} {length}"] = dict(chi2=data, mocks=np.percentile(C, [16, 50, 84, 95, 99]).tolist(), p=float((C >= data).mean()), galaxies=X.tolist(), stars=S.tolist(), noise=np.sqrt(A).tolist(),
                                          scatter=(x - s).std(0).tolist(), mock_galaxies=x.mean(0).tolist(), mock_stars=s.mean(0).tolist(), R=[t.R for t in tiles])
        print(f"{mode}, length {length}': chi2 {data:.1f}; mocks 16/50/84/95/99% {np.percentile(C, [16, 50, 84, 95, 99]).round(1)}; p {(C >= data).mean():.3f}; R", np.round([t.R for t in tiles], 2))
        for name, v in (("galaxies", X), ("stars", S), ("shape noise", np.sqrt(A)), ("scatter in mocks", (x - s).std(0)), ("mock galaxies", x.mean(0)), ("mock stars", s.mean(0))):
            print(f"   {name:17s}", (1e5 * v).round(2), flush=True)
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
