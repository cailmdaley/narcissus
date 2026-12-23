"""Response of each true-redshift bin's mean shape to shear in each redshift slice.

    slice_responses.py CATALOGUES OUT.npz [--z z_brightest] [--cells 5] [--sample smooth]

Entry (i, s) is the change of bin i's calibrated mean shear per unit shear of slice s alone, from the
+ and - draws and averaged over both shear components; row and column 0 are the galaxies outside the four
bins. Tiles are found at any depth under CATALOGUES, and one that lacks a draw is left out; if every tile
has the draws with all galaxies sheared, the last column is their response. The calibration is the bin's
own metacalibration response: the difference of mean shapes between sheared images, each over its own
detections. Errors are a jackknife over square cells of the sky, `--cells` on a side per tile.

The samples: `hard` takes S/N > 10 and size > 0.4 of the PSF's. Most of the error on a bin that is not
sheared then comes from the few galaxies that cross a cut between the + and - draws. `smooth` lets the
weight rise from 0 to 1 over S/N 7 to 14 and size 0.25 to 0.65 instead, for nearly the same galaxies.
`all` cuts nothing and weights by shape noise."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from truth import SHEAR, SLICES

STEP = 0.02  # shear difference between metacalibration's p and m images
N = len(SLICES)
COLUMNS = ["ra", "dec", "image", "g1", "g2", "T", "T_psf_reconv", "s2n", "flags", "g1_err", "g2_err", "z_brightest", "z_nearest", "z_flux"]


def ramp(x, lo, hi):
    """0 below ``lo``, 1 above ``hi``, smooth in log x between."""
    t = np.clip(np.log(np.maximum(x, 1e-9) / lo) / np.log(hi / lo), 0, 1)
    return t * t * (3 - 2 * t)


def sums(path, z_column, cells, centre, sample):
    """Per bin (the last is all of them), image and cell: summed weight, g1 and g2 of the selected rows."""
    t = {k: v.to_numpy() for k, v in zip(COLUMNS, pq.read_table(path, columns=COLUMNS).columns)}
    z = t[z_column]
    ok = (t["flags"] == 0) & np.isfinite(z) & np.isfinite(t["g1"] + t["g2"] + t["T"])
    size = t["T"] / t["T_psf_reconv"]
    if sample == "hard":
        w = ((t["s2n"] > 10) & (size > 0.4)).astype(float)
    elif sample == "smooth":
        w = ramp(t["s2n"], 7, 14) * ramp(size, 0.25, 0.65)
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
    """``{arm: sums}`` to the table (bins + all, slices + all sheared if drawn)."""
    mean = {arm: v[1:] / v[0] for arm, v in s.items()}  # component, bin, image
    sheared = [f"z{k}" for k in range(N)] + ["all"] * ("allp" in s)
    table = np.empty((N + 1, len(sheared)))
    for k, name in enumerate(sheared):
        p, m = mean[name + "p"], mean[name + "m"]
        both = 0.5 * (p + m)
        r = np.stack([both[c, :, 2 * c + 1] - both[c, :, 2 * c + 2] for c in (0, 1)]) / STEP
        table[:, k] = ((p[:, :, 0] - m[:, :, 0]) / (2 * SHEAR) / r).mean(0)
    return table


def main(catalogues, z_column="z_brightest", cells=5, sample="smooth"):
    """The table, its jackknife covariance (flattened) and each bin's summed weight on the unsheared image."""
    slices = {f"z{k}{sign}" for k in range(N) for sign in "pm"}
    found = {}
    for f in sorted(Path(catalogues).rglob("*.parquet")):
        found.setdefault(f.parent, {})[f.stem] = f
    found = {tile: arms for tile, arms in found.items() if slices <= set(arms)}
    print(len(found), "tiles")
    arms = set.intersection(*(set(v) for v in found.values()))
    total = {arm: [] for arm in sorted(arms)}
    for tile, files in found.items():
        t = pq.read_table(files["z0p"], columns=["ra", "dec"])
        centre = [0.5 * (v.to_numpy().min() + v.to_numpy().max()) for v in t.columns]
        for arm, v in total.items():
            v.append(sums(files[arm], z_column, cells, centre, sample))
    total = {arm: np.concatenate(v, -1) for arm, v in total.items()}
    n = next(iter(total.values())).shape[-1]
    table = responses({a: v.sum(-1) for a, v in total.items()})
    jack = np.stack([responses({a: v.sum(-1) - v[..., k] for a, v in total.items()}) for k in range(n)]).reshape(n, -1)
    cov = (n - 1) / n * (d := jack - jack.mean(0)).T @ d
    return table, cov, total["z0p"].sum(-1)[0, :, 0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogues"), p.add_argument("out")
    p.add_argument("--z", default="z_brightest"), p.add_argument("--cells", type=int, default=5)
    p.add_argument("--sample", default="smooth", choices=("smooth", "hard", "all"))
    a = p.parse_args()
    table, cov, number = main(a.catalogues, a.z, a.cells, a.sample)
    np.savez(a.out, table=table, cov=cov, number=number)
    err = np.sqrt(np.diag(cov)).reshape(table.shape)
    columns = table.shape[1]
    names = ["outside", *(f"{lo}-{hi}" for lo, hi in zip(SLICES, SLICES[1:])), "all"]
    print("x 1e-3; rows: redshift bin; columns: sheared slice " + " ".join(names[:columns]))
    for i, name in enumerate(names):
        print(f"{name:>10} {number[i]:8.0f} " + " ".join(f"{1e3 * t:8.2f}±{1e3 * e:5.2f}" for t, e in zip(table[i], err[i])))
    C = cov.reshape(table.shape * 2)

    def combined(i, w):
        return f"{1e3 * table[i] @ w:7.2f}±{1e3 * np.sqrt(w @ C[i, :, i] @ w):5.2f}"

    for i, name in enumerate(names):
        others = (np.arange(columns) < N) & (np.arange(columns) != i)
        line = f"{name:>10}" + (f"   all other slices {combined(i, others.astype(float))}" if i < N else "")
        if columns > N:
            line += f"   slices minus all sheared {combined(i, np.where(np.arange(columns) < N, 1.0, -1.0))}"
        print(line)
