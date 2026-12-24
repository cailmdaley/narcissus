"""Photometric redshift bins of the detections in tiles that are drawn in r alone.

u, g, i and z are the true magnitudes of the galaxies nearest to the tile's object (within 1.5 arcsec, where they were
drawn) with a real object's Tractor noise, which belongs to the brightest of them and is the same in every arm. MODEL holds a
network fitted to frostz on such photometry, the noise and the bin edges (four equal bins in 0.1 < z < 1.2). The tile's
object is stood in for by its row on the unsheared image, so all rows of an object share one bin."""
import glob
import pickle

import numpy as np
import pyarrow.feather as feather
from scipy.spatial import cKDTree

from slice_catalogues import drawn_positions

BANDS, N_BINS = "ugriz", 4


def input_magnitudes(pattern):
    """ugriz of every SKiLLS galaxy, by its index."""
    names = ["index", *(f"{b}_SDSS_apparent_corr" for b in BANDS)]
    parts = [[c.to_numpy() for c in feather.read_table(f, columns=names).columns] for f in sorted(glob.glob(pattern))]
    out = np.full((max(q[0].max() for q in parts) + 1, 5), np.nan, "f4")
    for index, *m in parts:
        out[index] = np.column_stack(m)
    return out


def predict(model, x):
    """The network's redshift, NaN where a feature is not finite."""
    z, ok = np.full(len(x), np.nan), np.isfinite(x).all(1)
    a, net = np.clip((x[ok] - model["mean"]) / model["std"], -8, 8), model["net"]
    for w, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
        a = np.maximum(a @ w + b, 0)
    z[ok] = (a @ net.coefs_[-1] + net.intercepts_[-1])[:, 0]
    return z


def photometric_bins(t, arm, truth, magnitudes, model_path, seed):
    """Photometric bin (0 to 3, or 4 for none) of each row of one catalogue, with positions ``at`` in tangent-plane arcsec."""
    model, index = pickle.load(open(model_path, "rb")), truth["gal_SKILLS_INDEX"]
    own = magnitudes[index]
    flux = 10 ** (0.4 * (23.9 - own - (truth["gal_MAG"] - own[:, 2])[:, None]))  # the galaxy's colors at the r magnitude it was drawn with
    rng = np.random.default_rng(seed)  # one per block, so that a galaxy's noise is the same in every arm and tile
    near = np.searchsorted(model["mreal"], truth["gal_MAG"]) + rng.integers(-50, 50, len(index))
    error = model["ereal"][np.clip(near, 0, len(model["mreal"]) - 1)]
    noise = error * rng.standard_normal(error.shape)

    order = np.lexsort((t["slot"], t["image"], t["flags"] != 0, t["tile_row"]))  # an object's good row on the unsheared image first
    objects, first, row_object = np.unique(t["tile_row"][order], return_index=True, return_inverse=True)
    first, of_row = order[first], np.empty(len(order), int)
    of_row[order] = row_object
    distance, o = cKDTree(t["at"][first]).query(drawn_positions(truth, arm), distance_upper_bound=1.5)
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
    return np.where((z >= 0.1) & (z < 1.2), np.searchsorted(edges, z, side="right"), N_BINS)[of_row]
