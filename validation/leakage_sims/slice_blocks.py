"""Describe the blocks the redshift slices are drawn on: squares of four neighbouring tiles.

    slice_blocks.py OUT [--number 80]

Each of the 20 areas of the kit gives four squares. Block n takes area n mod 20, so any first few blocks
are spread over the survey. An area's star density is one of 20 equally likely values of the survey, and
every block has a square degree of the galaxy catalogue to itself."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from block import K, describe, sky_noise

STARS_PER_CHIP = 1100  # stars per square degree for one held-out star per chip

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path), p.add_argument("--number", type=int, default=80)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    areas, rms = json.load(open(f"{K}/kit/dark/config/blocks.json")), sky_noise()
    held_out = pd.read_csv(f"{K}/results/dens-stack-4.csv").perchip
    for n in range(a.number):
        area, square = n % 20, n // 20
        columns, rows = (sorted({t.split(".")[k] for t in areas[area]["tiles"]}) for k in (0, 1))
        c, r = 2 * (square // 2), 2 * (square % 2)
        tiles = [f"{x}.{y}" for x in columns[c : c + 2] for y in rows[r : r + 2]]
        density = STARS_PER_CHIP * float(np.quantile(held_out, (area + 0.5) / 20))
        patch = [212.15 + 1.18 * (n % 10), -3.85 + 1.1 * (n // 10)]
        cfg = describe(tiles, density, 1000 + n, patch, rms)
        json.dump(cfg, open(a.out / f"{n:02d}.json", "w"))
        print(f"{n:02d}: {' '.join(tiles)}, {len(cfg['rms'])} exposures, {density:.0f} stars per square degree", flush=True)
