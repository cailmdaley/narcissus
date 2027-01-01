"""Write the library that `narcissus.images.delivered.cosmic_rays` draws from, from the rays that ``find.py`` found.

    python library.py cosmic_rays.npz TILE.pkl [TILE.pkl ...]

The library holds light in units of a sky noise of 15 ADU, from exposures of any noise, because a ray's charge doesn't
depend on the sky. Chips with at least 40% of their pixels free of sources enter, and only their clean rays, weighted
by ``1 / free``. All rays of 12 pixels or more are kept, and 20,000 of the shorter ones.

A patch holds the ray's pixels and the two rings around them. Some of a ray's charge diffuses into the rings, below the
noise, so the rings take the light that their pixels' values make likely (`expected_light`), and so add no noise.
"""

import pickle
import sys

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d

from narcissus.images.delivered import COSMIC_RAY_DEAD_TIME, COSMIC_RAY_REF_EXPTIME

SQUARE = np.ones((3, 3), bool)
RMS, LONG, SHORT_KEPT = 15.0, 12, 20_000


def expected_light(v, width=0.1):
    """Mean light of pixels of value ``v``, which is light plus unit Gaussian noise (Tweedie's formula)."""
    edges = np.arange(-8, 12 + width, width)
    x = 0.5 * (edges[1:] + edges[:-1])
    density = gaussian_filter1d(np.histogram(v, edges)[0].astype(float), 4) + 1e-3
    slope = gaussian_filter1d(np.gradient(np.log(density), x), 2)
    return np.where(v > 8, v, np.where(v < -4, 0, v + 1.16 * np.interp(v, x, slope)))  # 1.16: variance after the smoothing


light, rings, shapes, units, weights, sizes, per_chip = [], [], [], [], [], [], []
for path in sys.argv[2:]:
    with open(path, "rb") as f:
        tile = pickle.load(f)
    for chip, rows, patches in tile["chips"]:
        if chip["free"] < 0.4 or chip["rms"] > 20:
            continue
        ray = dict(zip(tile["columns"], rows.T))
        clean = (ray["other"] == 0) & (ray["source"] == 0) & (ray["edge"] == 0) & (ray["peak"] > 10)
        weight = clean / np.maximum(ray["free"], 1 / 400)
        time = (chip["exptime"] + COSMIC_RAY_DEAD_TIME) / (COSMIC_RAY_REF_EXPTIME + COSMIC_RAY_DEAD_TIME)
        per_chip.append(weight.sum() / time)
        for i in np.flatnonzero(clean):
            v, core, _ = patches[i]
            near = binary_dilation(core, SQUARE)
            ring = np.select([core, near, binary_dilation(near, SQUARE)], [0, 1, 2], 3)
            y, x = np.nonzero(ring < 3)
            box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
            light.append(v[box].astype(float))
            rings.append(ring[box])
            shapes.append(ring[box].shape)
            units.append(np.full(ring[box].size, chip["rms"] / RMS))
            weights.append(weight[i] / time)
            sizes.append(core.sum())

rng = np.random.default_rng(1)
sizes, weights, shapes = np.array(sizes), np.array(weights), np.array(shapes)
short = np.flatnonzero(sizes < LONG)
p = weights[short] / weights[short].sum()
keep = np.r_[np.flatnonzero(sizes >= LONG), rng.choice(short, min(SHORT_KEPT, len(short)), replace=False, p=p)]
value, ring, unit = (np.concatenate([a[i].ravel() for i in keep]) for a in (light, rings, units))
for r in (1, 2):
    value[ring == r] = expected_light(value[ring == r])
value[ring == 3] = 0
np.savez_compressed(
    sys.argv[1],
    light=(value * unit).astype(np.float32),
    core=ring == 0,
    shape=shapes[keep],
    size_all=rng.choice(sizes, 200_000, p=weights / weights.sum()).astype(np.int32),
    n_per_ccd=np.round(per_chip).astype(int),
    good=np.full(len(per_chip), 4612 * 2048),
    rms=RMS,
)
print(f"{len(per_chip)} chips, {len(sizes)} clean rays, {len(keep)} kept")
print(f"rays per chip in {COSMIC_RAY_REF_EXPTIME:.0f} s: {np.mean(per_chip):.0f}, scatter between chips {np.std(per_chip):.0f}")
