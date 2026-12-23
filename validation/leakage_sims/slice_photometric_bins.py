"""Do blends enter photometric bins in proportion? A photometric bin's response to other slices, measured and averaged.

    slice_photometric_bins.py CATALOGUES 'SKILLS/*.feather' MODEL.pkl OUT.npz [-j 8]

The 3x2pt analysis averages the table of `slice_responses.py`, T[a, s], over the true slices a with a photometric
bin's shares. That holds if the bin takes the galaxies of a slice whatever their neighbors. Here every row gets
a photometric bin, T[i, a, s] is measured on the rows of bin i that are truly in slice a, and the two are compared.

Only r is drawn, so u, g, i and z are the true magnitudes of the galaxies nearest to the tile's object (within
1.5 arcsec, where they were drawn) with a real object's Tractor noise, which belongs to the brightest of them and
is the same in every arm. MODEL holds a network fitted to frostz on such photometry, the noise and the bin edges
(four equal bins in 0.1 < z < 1.2). The tile's object is stood in for by its row on the unsheared image, so all
rows of an object share one bin. The bins are kept beside the catalogues as <arm>.bins.npy."""
import argparse
import glob
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.feather as feather
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from slice_catalogues import drawn_positions
from slice_responses import N, POWER, SHEARED, STEP, load
from truth import SHEAR, tangent_plane

BANDS, N_BINS = "ugriz", 4
MAGNITUDES = []  # ugriz of every input galaxy, by SKILLS_INDEX; read before the workers fork


def predict(model, x):
    """The network's redshift, NaN where a feature is not finite."""
    z, ok = np.full(len(x), np.nan), np.isfinite(x).all(1)
    a, net = np.clip((x[ok] - model["mean"]) / model["std"], -8, 8), model["net"]
    for w, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
        a = np.maximum(a @ w + b, 0)
    z[ok] = (a @ net.coefs_[-1] + net.intercepts_[-1])[:, 0]
    return z


def photometric_bins(task):
    """Write the photometric bin (0 to 3, or 4 for none) of each row of one catalogue."""
    path, truth_path, model_path, seed = task
    out = path.with_suffix(".bins.npy")
    if out.exists():
        return
    truth, model = dict(np.load(truth_path)), pickle.load(open(model_path, "rb"))
    index = truth["gal_SKILLS_INDEX"]
    own = MAGNITUDES[0][index]
    flux = 10 ** (0.4 * (23.9 - own - (truth["gal_MAG"] - own[:, 2])[:, None]))  # the galaxy's colors at the r magnitude it was drawn with
    rng = np.random.default_rng(seed)  # one per block, so that a galaxy's noise is the same in every arm and tile
    near = np.searchsorted(model["mreal"], truth["gal_MAG"]) + rng.integers(-50, 50, len(index))
    error = model["ereal"][np.clip(near, 0, len(model["mreal"]) - 1)]
    noise = error * rng.standard_normal(error.shape)

    t = {k: v.to_numpy() for k, v in zip(names := ["ra", "dec", "flux", "flags", "image", "slot", "tile_row"], pq.read_table(path, columns=names).columns)}
    order = np.lexsort((t["slot"], t["image"], t["flags"] != 0, t["tile_row"]))  # an object's good row on the unsheared image first
    objects, first, row_object = np.unique(t["tile_row"][order], return_index=True, return_inverse=True)
    first, of_row = order[first], np.empty(len(order), int)
    of_row[order] = row_object
    at = tangent_plane(*truth["centre"]).all_world2pix(np.column_stack([t["ra"], t["dec"]])[first], 0) * 3600
    distance, o = cKDTree(at).query(drawn_positions(truth, path.stem), distance_upper_bound=1.5)
    g = np.flatnonzero(np.isfinite(distance))
    o, n = o[g], len(objects)
    f = np.stack([np.bincount(o, flux[g, b], n) for b in range(5)], 1)
    main = np.full(n, -1)
    faint_first = np.argsort(flux[g, 2])
    main[o[faint_first]] = g[faint_first]
    seen, true_r = main >= 0, f[:, 2].copy()
    f, e = f + noise[main], np.where(seen[:, None], error[main], np.nan)
    level = np.where(t["flags"][first] == 0, t["flux"][first], np.nan)
    with np.errstate(all="ignore"):
        bright = seen & (t["flux"][first] > 0) & (true_r > 10 ** (0.4 * (23.9 - 23)))
        level = level * np.nanmedian(true_r[bright] / level[bright])
        r = np.where(f[:, 2] > 0, f[:, 2], np.nan)[:, None]
        x = np.column_stack([np.arcsinh(f[:, [0, 1, 3, 4]] / r / 0.1), np.log(e / r), 23.9 - 2.5 * np.log10(np.where(level > 0, level, np.nan))])
    z = predict(model, x)
    edges = model["edges"][model["quantities"].index("frostz free tile")]
    bins = np.where((z >= 0.1) & (z < 1.2), np.searchsorted(edges, z, side="right"), N_BINS)
    np.save(out, bins[of_row].astype(np.int8))


def pieces(s):
    """Per true slice a (row): weight times response, and that times T[a, s] for each sheared slice s."""
    mean = {arm: v[1:, :N] / np.where(v[0, :N] > 0, v[0, :N], 1) for arm, v in s.items()}
    top, weight = np.empty((2, N, N)), np.empty((2, N, N))
    for k, name in enumerate(SHEARED):
        p, m = mean[name + "p"], mean[name + "m"]
        both = 0.5 * (p + m)[:2]
        w = 0.5 * (s[name + "p"][0, :N] + s[name + "m"][0, :N]).mean(-1)
        weight[:, :, k] = w * np.stack([both[0, :, 1] - both[0, :, 2], both[1, :, 3] - both[1, :, 4]]) / STEP
        change = (p - m).mean(-1) / (2 * SHEAR)
        top[:, :, k] = w * (change[:2] - change[2:])
    return weight, top


def compare(every, binned):
    """For each photometric bin: its response to other slices weighted by the signal's growth, measured, averaged, and the difference; and T[i, a, s] and the shares."""
    weight, top = pieces(every)
    table = top / weight  # component, slice a, sheared slice
    out, own, shares = np.empty((3, N_BINS)), np.empty((N_BINS, N, N)), np.empty((N_BINS, N))
    for i, s in enumerate(binned):
        w, t = pieces(s)
        share = w / w.sum(1, keepdims=True)
        shares[i] = share.mean((0, 2))
        signal = shares[i] @ POWER  # of each slice in this bin
        other = (signal / (signal @ shares[i]) - 1) * (1 - np.eye(N))  # rows a, sheared slice s, none for a = s
        measured = (t / w.sum(1, keepdims=True) * other).sum((1, 2)).mean()
        averaged = (share * table * other).sum((1, 2)).mean()
        out[:, i] = measured, averaged, measured - averaged
        with np.errstate(all="ignore"):
            own[i] = (t / w).mean(0)
    return out, own, shares


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogues", type=Path), p.add_argument("skills"), p.add_argument("model"), p.add_argument("out")
    p.add_argument("-j", type=int, default=8)
    a = p.parse_args()
    names = ["index", *(f"{b}_SDSS_apparent_corr" for b in BANDS)]
    parts = [[c.to_numpy() for c in feather.read_table(f, columns=names).columns] for f in sorted(glob.glob(a.skills))]
    magnitudes = np.full((max(q[0].max() for q in parts) + 1, 5), np.nan, "f4")
    for index, *m in parts:
        magnitudes[index] = np.column_stack(m)
    MAGNITUDES.append(magnitudes)
    paths = sorted(a.catalogues.rglob("z*.parquet"))
    with ProcessPoolExecutor(a.j) as pool:
        list(pool.map(photometric_bins, [(f, f.parents[1] / "truth.npz", a.model, int(f.parts[-3])) for f in paths]))

    every, tiles = load(a.catalogues)
    binned = [load(a.catalogues, keep=lambda f, i=i: np.load(f.with_suffix(".bins.npy")) == i)[0] for i in range(N_BINS)]
    whole = [{k: v.sum(-1) for k, v in s.items()} for s in (every, *binned)]
    result, own, shares = compare(whole[0], whole[1:])
    n = every["z0p"].shape[-1]
    left = [compare(*(lambda s: (s[0], s[1:]))([{k: w[k] - v[..., c] for k, v in s.items()} for w, s in zip(whole, (every, *binned))])) for c in range(n)]
    dev = [np.array([d[q] for d in left]) for q in range(3)]
    dev = [(d - d.mean(0)) * np.sqrt((n - 1) / n) for d in dev]
    np.savez(a.out, result=result, result_deviations=dev[0], table=own, table_deviations=dev[1], shares=shares, tiles=tiles)
    error = np.sqrt((dev[0] ** 2).sum(0))
    print(f"{tiles} tiles; shear at other redshifts than a galaxy's own, times the signal's growth, in 4 photometric bins; x 1e-3")
    for name, v, e in zip(("measured", "averaged from the slices", "difference"), result, error):
        print(f"{name:>26} " + " ".join(f"{1e3 * x:7.2f}±{1e3 * y:5.2f}" for x, y in zip(v, e)))
    print("share of each true slice (rows: photometric bins)\n", np.round(shares, 3))
