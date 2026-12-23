"""Response of each true-redshift bin's mean shape to shear in each redshift slice.

    slice_responses.py CATALOGUES OUT.npz [--z z_brightest] [--cells 5]

Entry (i, s) is the change of bin i's calibrated mean shear per unit shear of slice s alone, from the
+ and - draws and averaged over both shear components; row and column 0 are the galaxies outside the four
bins. The calibration is the bin's own metacalibration response: the difference of mean shapes
between sheared images, each over its own detections. Errors are a jackknife over square cells of the
sky, `--cells` on a side per tile."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from truth import SHEAR, SLICES

STEP = 0.02  # shear difference between metacalibration's p and m images
N = len(SLICES)
COLUMNS = ["ra", "dec", "image", "g1", "g2", "T", "T_psf_reconv", "s2n", "flags", "g1_err", "g2_err", "z_brightest", "z_nearest", "z_flux"]


def sums(path, z_column, cells, centre, cuts):
    """Per bin (the last is all of them), image and cell: summed weight, g1 and g2 of the selected rows."""
    t = {k: v.to_numpy() for k, v in zip(COLUMNS, pq.read_table(path, columns=COLUMNS).columns)}
    z = t[z_column]
    ok = (t["flags"] == 0) & np.isfinite(z) & np.isfinite(t["g1"] + t["g2"])
    if cuts:
        ok &= (t["s2n"] > 10) & (t["T"] > 0.4 * t["T_psf_reconv"])
        w = np.ones(len(z))
    else:
        w = 1 / (0.26**2 + 0.5 * (t["g1_err"] ** 2 + t["g2_err"] ** 2))
    bins = np.digitize(z, SLICES) % N
    half = 0.26  # degrees; a tile is 0.51 on a side
    u = (t["ra"] - centre[0]) * np.cos(np.radians(centre[1]))
    cell = [np.clip(((v + half) / (2 * half) * cells).astype(int), 0, cells - 1) for v in (u, t["dec"] - centre[1])]
    index = np.ravel_multi_index((bins[ok], t["image"][ok], cell[0][ok] * cells + cell[1][ok]), shape := (N, 5, cells**2))
    out = np.stack([np.bincount(index, w[ok] * v, np.prod(shape)).reshape(shape) for v in (1.0, t["g1"][ok], t["g2"][ok])])
    return np.concatenate([out, out.sum(1, keepdims=True)], 1)


def responses(s):
    """``{arm: sums}`` to the table (bins + all, slices + all sheared)."""
    mean = {arm: v[1:] / v[0] for arm, v in s.items()}  # component, bin, image
    table = np.empty((N + 1, N + 1))
    for k in range(N + 1):
        p, m = (mean[f"{'all' if k == N else f'z{k}'}{sign}"] for sign in "pm")
        both = 0.5 * (p + m)
        r = np.stack([both[c, :, 2 * c + 1] - both[c, :, 2 * c + 2] for c in (0, 1)]) / STEP
        table[:, k] = ((p[:, :, 0] - m[:, :, 0]) / (2 * SHEAR) / r).mean(0)
    return table


def main(catalogues, z_column="z_brightest", cells=5, cuts=True):
    """The table, its jackknife covariance (flattened) and the mean response of each bin."""
    total = {}
    for tile in sorted(p for p in Path(catalogues).iterdir() if p.is_dir()):
        t = pq.read_table(next(tile.glob("*.parquet")), columns=["ra", "dec"])
        centre = [0.5 * (v.to_numpy().min() + v.to_numpy().max()) for v in t.columns]
        for f in sorted(tile.glob("*.parquet")):
            total.setdefault(f.stem, []).append(sums(f, z_column, cells, centre, cuts))
    total = {arm: np.concatenate(v, -1) for arm, v in total.items()}
    n = next(iter(total.values())).shape[-1]
    table = responses({a: v.sum(-1) for a, v in total.items()})
    jack = np.stack([responses({a: v.sum(-1) - v[..., k] for a, v in total.items()}) for k in range(n)]).reshape(n, -1)
    cov = (n - 1) / n * (d := jack - jack.mean(0)).T @ d
    return table, cov, total["allp"].sum(-1)[0, :, 0] if "allp" in total else total["z0p"].sum(-1)[0, :, 0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogues"), p.add_argument("out")
    p.add_argument("--z", default="z_brightest"), p.add_argument("--cells", type=int, default=5)
    p.add_argument("--no-cuts", action="store_true")
    a = p.parse_args()
    table, cov, number = main(a.catalogues, a.z, a.cells, not a.no_cuts)
    np.savez(a.out, table=table, cov=cov, number=number)
    err = np.sqrt(np.diag(cov)).reshape(table.shape)
    names = ["outside", *(f"{lo}-{hi}" for lo, hi in zip(SLICES, SLICES[1:])), "all"]
    print("x 1e-3; rows: redshift bin; columns: sheared slice " + " ".join(names))
    for i, name in enumerate(names):
        print(f"{name:>10} {number[i]:8.0f} " + " ".join(f"{1e3 * t:8.2f}±{1e3 * e:5.2f}" for t, e in zip(table[i], err[i])))
    J = np.concatenate([np.ones(N), [-1]])
    others = np.ones((N + 1, N)) - np.eye(N + 1, N)
    C = cov.reshape(N + 1, N + 1, N + 1, N + 1)
    for i, name in enumerate(names):
        print(f"{name:>10} slices minus all sheared {1e3 * table[i] @ J:7.2f}±{1e3 * np.sqrt(J @ C[i, :, i] @ J):5.2f}" + (
            f"   all other slices {1e3 * table[i, :N] @ others[i]:7.2f}±{1e3 * np.sqrt(others[i] @ C[i, :N, i, :N] @ others[i]):5.2f}" if i < N else ""))
