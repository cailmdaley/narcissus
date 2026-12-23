"""Describe the blocks the redshift slices are drawn on: pairs of neighbouring tiles.

    slice_blocks.py OUT [--number 80]

Each of the 20 areas of the kit gives eight pairs. Block n takes area n mod 20, so any first few blocks
are spread over the survey. Two tiles, because an exposure takes 9 GB per draw while ShapePipe works. An area's star density is one of 20 equally likely values of the survey, and
every block has a patch of the galaxy catalogue to itself. The patches lie at RA below 214 and above 221;
the simulations of 220 tiles that measured the shear bias with one shear for all lie between."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from block import K, describe, sky_noise

STARS_PER_CHIP = 1100  # stars per square degree for one held-out star per chip

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path), p.add_argument("--number", type=int, default=56)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    areas, rms = json.load(open(f"{K}/kit/dark/config/blocks.json")), sky_noise()
    held_out = pd.read_csv(f"{K}/results/dens-stack-4.csv").perchip
    for n in range(a.number):
        area, pair = n % 20, n // 20
        columns, rows = (sorted({t.split(".")[k] for t in areas[area]["tiles"]}) for k in (0, 1))
        c = 2 * (pair // 4)
        tiles = [f"{x}.{rows[pair % 4]}" for x in columns[c : c + 2]]
        density = STARS_PER_CHIP * float(np.quantile(held_out, (area + 0.5) / 20))
        patch = [(212.1, 213.3, 221.7, 222.9)[n % 4], -4.15 + 0.63 * (n // 4)]
        cfg = describe(tiles, density, 1000 + n, patch, rms)
        json.dump(cfg, open(a.out / f"{n:02d}.json", "w"))
        print(f"{n:02d}: {' '.join(tiles)}, {len(cfg['rms'])} exposures, {density:.0f} stars per square degree", flush=True)
