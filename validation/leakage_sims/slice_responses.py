"""Response of each true-redshift bin's mean shape to shear in each redshift slice.

    slice_responses.py CATALOGUES OUT.npz [--z z_brightest] [--cells 5] [--sample smooth] [--radius 5]

Entry (i, s) is the change of bin i's calibrated mean shear per unit shear of slice s alone, from the
+ and - draws, averaged over both shear components and over metacalibration's five images. Bins and
slices share their edges; bin 0 lies below them and bin 5 above. Tiles are found at any depth under
CATALOGUES, and one that lacks a slice's draw is left out; if every tile has the draws with all galaxies
sheared, the last column is their response. The calibration is the bin's own metacalibration response:
the difference of mean shapes between sheared images, each over its own detections. Where the bin itself
is sheared, by g in both components, its mean shape bends: for <e> = R0 g (1 + a |g|^2) the slope R11
is R0 (1 + 4 a g^2) but <e1>/g is R0 (1 + 2 a g^2), which (R11 + R22 - R12 - R21) / 2 / (1 + 2 g^2)
equals to second order. That is used there, and the plain slope printed beside it. Errors are a
jackknife over square cells of the sky, `--cells` on a side per tile.

Off the diagonal only the rows within `--radius` arcsec of a galaxy of the sheared slice are summed, and
still divided by the whole bin: the others cannot respond, and their scatter is most of the error. They
are printed as a null test.

The samples: `hard` takes S/N > 10 and size > 0.4 of the PSF's. `smooth` lets the weight rise from 0 to
1 over S/N 7 to 14 and size 0.25 to 0.65 instead, for nearly the same galaxies, so that few of them
enter or leave between the + and - draws. `all` cuts nothing and weights by shape noise.

The last lines give, for bins 1 to 4, what a cosmic-shear signal that grows with redshift adds to the
shear bias measured with one shear for all: the other slices' responses times (`SIGNAL` - 1)."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from truth import N_SLICES, SHEAR, SLICES

STEP = 0.02  # shear difference between metacalibration's p and m images
N = N_SLICES
COLUMNS = ["ra", "dec", "image", "g1", "g2", "T", "T_psf_reconv", "s2n", "flags", "g1_err", "g2_err"]
# Cosmic-shear power between slices, C_l(s, t) at l = 300 over that of slice 4 with itself (Limber, CAMB's
# nonlinear spectrum, redshifts of the pilot's galaxies above S/N 10).
POWER = np.array([[0.0023, 0.0056, 0.0061, 0.0063, 0.0064, 0.0065], [0.0056, 0.0843, 0.1333, 0.1505, 0.1641, 0.1766],
                  [0.0061, 0.1333, 0.2773, 0.3536, 0.4155, 0.4720], [0.0063, 0.1505, 0.3536, 0.5089, 0.6582, 0.7957],
                  [0.0064, 0.1641, 0.4155, 0.6582, 1.0, 1.3868], [0.0065, 0.1766, 0.4720, 0.7957, 1.3868, 2.4431]])
SIGNAL = POWER / np.diag(POWER)[:, None]  # signal of slice s (column) in a bin (row) over the bin's own
SHEARED = [f"z{k}" for k in range(N)]


def ramp(x, lo, hi):
    """0 below ``lo``, 1 above ``hi``, smooth in log x between."""
    t = np.clip(np.log(np.maximum(x, 1e-9) / lo) / np.log(hi / lo), 0, 1)
    return t * t * (3 - 2 * t)


def weights(t, sample):
    size = t["T"] / t["T_psf_reconv"]
    if sample == "hard":
        return ((t["s2n"] > 10) & (size > 0.4)).astype(float)
    if sample == "smooth":
        return ramp(t["s2n"], 7, 14) * ramp(size, 0.25, 0.65)
    return 1 / (0.26**2 + 0.5 * (t["g1_err"] ** 2 + t["g2_err"] ** 2))


def sums(path, z_column, cells, centre, sample, radius, keep=None):
    """Weight, g1 and g2, then g1 and g2 of the rows far from the sheared slice, summed per bin (the last is all of them),
    image and cell. ``keep(path)`` may give a mask of the rows to use."""
    names = COLUMNS + [z_column]
    sheared = int(path.stem[1]) if path.stem[0] == "z" else None
    if sheared is not None:
        names = names + [f"sep_slice{sheared}"]
    t = {k: v.to_numpy() for k, v in zip(names, pq.read_table(path, columns=names).columns)}
    ok = (t["flags"] == 0) & np.isfinite(t[z_column]) & np.isfinite(t["g1"] + t["g2"] + t["T"])
    if keep is not None:
        ok &= keep(path)
    t = {k: v[ok] for k, v in t.items()}
    w, bins = weights(t, sample), np.digitize(t[z_column], SLICES)
    far = np.zeros(len(w), bool) if sheared is None else (t[f"sep_slice{sheared}"] > radius) & (bins != sheared)
    half = 0.26  # degrees; a tile is 0.51 on a side
    u = (t["ra"] - centre[0]) * np.cos(np.radians(centre[1]))
    cell = [np.clip(((v + half) / (2 * half) * cells).astype(int), 0, cells - 1) for v in (u, t["dec"] - centre[1])]
    index = np.ravel_multi_index((bins, t["image"], cell[0] * cells + cell[1]), shape := (N, 5, cells**2))
    values = (1.0, t["g1"], t["g2"], t["g1"] * far, t["g2"] * far)
    out = np.stack([np.bincount(index, w * v, np.prod(shape)).reshape(shape) for v in values])
    return np.concatenate([out, out.sum(1, keepdims=True)], 1)


def responses(s):
    """``{arm: sums}`` to three tables (bins + all, slices + all sheared if drawn): the responses, those of
    the far rows alone, and the responses with the plain slope as calibration everywhere."""
    mean = {arm: v[1:] / v[0] for arm, v in s.items()}  # quantity, bin, image
    table = np.empty((3, N + 1, N + ("allp" in s)))
    for k, name in enumerate(SHEARED + ["all"] * ("allp" in s)):
        p, m = mean[name + "p"], mean[name + "m"]
        both = 0.5 * (p + m)[:2]
        r = (both[:, :, 1::2] - both[:, :, 2::2]) / STEP  # shape component, bin, sheared component
        plain = np.stack([r[0, :, 0], r[1, :, 1]])
        bent = (plain.sum(0) - r[0, :, 1] - r[1, :, 0]) / 2 / (1 + 2 * SHEAR**2)
        itself = np.full(N + 1, k == N) | (np.arange(N + 1) == k)
        change = (p - m).mean(-1) / (2 * SHEAR)
        near = change[:2] - change[2:]
        slope = (near / plain).mean(0)
        table[:, :, k] = np.where(itself, near.mean(0) / bent, slope), (change[2:] / plain).mean(0), slope
    return table


def load(catalogues, z_column="z_brightest", cells=5, sample="smooth", radius=5.0, keep=None):
    """``{arm: sums}`` with the cells of all tiles that have every slice, and their number."""
    found = {}
    for f in sorted(Path(catalogues).rglob("*.parquet")):
        found.setdefault(f.parent, {})[f.stem] = f
    slices = {name + sign for name in SHEARED for sign in "pm"}
    found = {tile: arms for tile, arms in found.items() if slices <= set(arms)}
    arms = set.intersection(*(set(v) for v in found.values()))
    total = {arm: [] for arm in sorted(arms)}
    for files in found.values():
        t = pq.read_table(files["z0p"], columns=["ra", "dec"])
        centre = [0.5 * (v.to_numpy().min() + v.to_numpy().max()) for v in t.columns]
        for arm, v in total.items():
            v.append(sums(files[arm], z_column, cells, centre, sample, radius, keep))
    return {arm: np.concatenate(v, -1) for arm, v in total.items()}, len(found)


def jackknife(total):
    """`responses` of everything, and its deviations with one cell left out, scaled so that their products sum to the covariance."""
    n = next(iter(total.values())).shape[-1]
    whole = {a: v.sum(-1) for a, v in total.items()}
    d = np.stack([responses({a: whole[a] - v[..., k] for a, v in total.items()}) for k in range(n)])
    return responses(whole), (d - d.mean(0)) * np.sqrt((n - 1) / n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogues"), p.add_argument("out")
    p.add_argument("--z", default="z_brightest"), p.add_argument("--cells", type=int, default=5)
    p.add_argument("--sample", default="smooth", choices=("smooth", "hard", "all"))
    p.add_argument("--radius", type=float, default=5.0)
    a = p.parse_args()
    total, tiles = load(a.catalogues, a.z, a.cells, a.sample, a.radius)
    (table, far, plain), dev = jackknife(total)
    number = total["z0p"].sum(-1)[0, :, 0]
    np.savez(a.out, table=table, far=far, plain=plain, deviations=dev, number=number, tiles=tiles)
    names = [f"<{SLICES[0]}", *(f"{lo}-{hi}" for lo, hi in zip(SLICES, SLICES[1:])), f">{SLICES[-1]}", "all"]
    print(f"{tiles} tiles, {a.sample} sample, {a.z}; x 1e-3; rows: redshift bin; columns: sheared slice")
    for title, t, d in (("response", table, dev[:, 0]), ("rows far from the sheared slice", far, dev[:, 1])):
        err = np.sqrt((d**2).sum(0))
        print(f"{title:>20} " + " ".join(f"{n:>14}" for n in names[: t.shape[1]]))
        for i, name in enumerate(names):
            print(f"{name:>10} {number[i]:9.0f} " + " ".join(f"{1e3 * v:8.2f}±{1e3 * e:5.2f}" for v, e in zip(t[i], err[i])))

    def combined(i, w):
        return f"{1e3 * table[i, : len(w)] @ w:7.2f}±{1e3 * np.sqrt(((dev[:, 0, i, : len(w)] @ w) ** 2).sum()):5.2f}"

    print("a bin's response to its own slice, and to everything sheared, with the plain slope as calibration")
    err = np.sqrt((dev[:, 2] ** 2).sum(0))
    for i, name in enumerate(names):
        print(f"{name:>10} " + " ".join(f"{1e3 * plain[i, k]:8.2f}±{1e3 * err[i, k]:5.2f}" for k in {i, table.shape[1] - 1} if k < table.shape[1]))
    for i, name in enumerate(names):
        line = f"{name:>10}" + (f"   all other slices {combined(i, 1.0 - np.eye(N)[i])}" if i < N else "")
        if 1 <= i <= 4:
            line += f"   added to m by the signal's growth {combined(i, SIGNAL[i] - 1)}"
        if table.shape[1] > N:
            line += f"   slices minus all sheared {combined(i, np.r_[np.ones(N), -1.0])}"
        print(line)
