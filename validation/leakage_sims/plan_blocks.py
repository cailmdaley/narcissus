"""Plan the 400 simulated tiles: 20 contiguous blocks, each at one star density of the survey.

    plan_blocks.py DENSITIES.csv OUT_DIR

The densities are the 20 equal-probability quantiles of the held-out stars per chip of the survey's 75
patches (column `perchip`), converted to stars per square degree with the two-tile trial (11,000 gave
10.4 per chip). They are shuffled over the blocks, so star density does not follow the real PSFs.
Writes OUT_DIR/NN.json for `truth.py`, and its lower and upper halves NNa.json and NNb.json, which one
node draws and measures at a time."""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fclusterdata

from block import K, describe, part, sky_noise, tile_header

STARS_PER_HELD_OUT = 11000 / 10.4
SKILLS_CENTRES = [(ra, dec) for dec in (-2.5, -0.85, 0.85, 2.5) for ra in (213.6, 215.55, 217.5, 219.45, 221.4)]  # of a 12 x 9 deg footprint

if __name__ == "__main__":
    perchip = pd.read_csv(sys.argv[1]).perchip
    densities = np.random.default_rng(20).permutation(np.quantile(perchip, (np.arange(20) + 0.5) / 20)) * STARS_PER_HELD_OUT
    tiles = sorted(re.search(r"CFIS\.(\d+\.\d+)\.r", f)[1] for f in glob.glob(f"{K}/kit/dark/inputs/tiles/*.fits"))
    centre = np.array([[h["CRVAL1"], h["CRVAL2"]] for h in (tile_header(t)[0] for t in tiles)])
    xyz = np.stack([np.cos(np.radians(centre[:, 1])) * np.cos(np.radians(centre[:, 0])),
                    np.cos(np.radians(centre[:, 1])) * np.sin(np.radians(centre[:, 0])), np.sin(np.radians(centre[:, 1]))], 1)
    rms = sky_noise()
    label = fclusterdata(np.degrees(xyz), 0.62, criterion="distance", method="single")
    for n, l in enumerate(sorted(set(label))):
        mine = sorted((tiles[i] for i in np.flatnonzero(label == l)), key=lambda t: t.split(".")[::-1])  # by row, then along it
        missing = {e for t in mine for e in tile_header(t)[1] if not os.path.exists(f"{K}/kit/exp/{e}.npz")}
        if missing:
            print(f"{n:02d} waits for {len(missing)} exposures", flush=True)
            continue
        cfg = describe(mine, float(round(densities[n])), 1000 + n, SKILLS_CENTRES[n], rms)
        halves = {"": cfg, "a": part(cfg, mine[: len(mine) // 2]), "b": part(cfg, mine[len(mine) // 2 :])}
        for name, c in halves.items():
            json.dump(c, open(f"{sys.argv[2]}/{n:02d}{name}.json", "w"))
        print(f"{n:02d}", len(mine), "tiles", {k or "all": len(c["rms"]) for k, c in halves.items()}, "exposures, stars per deg2", densities[n].round(), flush=True)
