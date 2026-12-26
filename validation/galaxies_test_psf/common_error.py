"""S8 shift that the leftover's two-point function can see when the additive error is the same for every galaxy, weighting each by its own noise.

usage: common_error.py TILE_TABLE[,TILE_TABLE...] THEORY.npz
forecast.py weights galaxies as the survey does, bin by bin. That is right for any error; the faint galaxies then set the noise.
"""
import sys

from astropy.table import Table, vstack
import numpy as np

from forecast import MIN2, optimal, shear_shear
from tomography import r_mag, source
from unions_numbers import AREA, MEASURED, SIGMA

tiles, T = [Table.read(f) for f in sys.argv[1].split(",")], np.load(sys.argv[2])
t = vstack(tiles, metadata_conflicts="silent")
tile_area = sum(np.ptp(q["x"]) * np.ptp(q["y"]) for q in tiles) / 600**2
_, s8, w, use = shear_shear(T, SIGMA, AREA)
edges = np.exp(np.linspace(0, np.log(250), 25))
ring = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)[use]
per_scale = w.reshape(-1, use.sum()).sum(0)  # a common xi+ enters all ten pairs of bins
r, vis = r_mag(t), np.asarray(t["s1_vis"], float)
for name, cut in (("r < 22", r < 22), ("r < 23", r < 23), ("all sources", r < 24.5)):
    i = np.flatnonzero(source(t) & cut)
    pixels = optimal(np.asarray(t["s1"], float)[i], np.asarray(t["s1_err"], float)[i])
    catalog = (2.8 / np.asarray(t["snr"], float)[i]) ** 2 + vis[i] ** 2
    for kind, v in (("pixels", pixels), ("catalog shapes", catalog)):
        info = np.sum(1 / v) / tile_area  # per arcmin2
        s = [np.sqrt(np.sum(per_scale**2 * 4 / (info**2 * ring * a * MIN2))) for a in (AREA, MEASURED)]
        print(f"{name:12s} {kind:15s} {len(i)/tile_area:.1f} per arcmin2: S8 shift of a common error +-{s[0]:.5f} over {AREA:.0f} deg2, +-{s[1]:.5f} over {MEASURED:.0f}; survey error {s8:.4f}")
