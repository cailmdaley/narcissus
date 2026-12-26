"""Describe the fixed set of simulated tiles: ten pairs of neighbours.

    blocks.py SET

The pairs lie in ten areas of the survey, so in different seeing, and take ten equally likely star
densities of the survey in shuffled order. Each has its own patch of the SKiLLS galaxies."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from block import K, describe, sky_noise

STARS_PER_CHIP = 1100  # stars per square degree for one held-out star per chip

if __name__ == "__main__":
    out = Path(sys.argv[1]) / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    areas, rms = json.load(open(f"{K}/kit/dark/config/blocks.json")), sky_noise()
    held_out = pd.read_csv(f"{K}/results/dens-stack-4.csv").perchip
    densities = STARS_PER_CHIP * np.random.default_rng(10).permutation(np.quantile(held_out, (np.arange(10) + 0.5) / 10))
    for n in range(10):
        tiles = sorted(areas[2 * n]["tiles"], key=lambda t: t.split(".")[::-1])[:2]
        cfg = describe(tiles, float(densities[n]), 2000 + n, [215.3 + 1.1 * (n % 5), -2.95 + 1.9 * (n // 5)], rms)
        json.dump(cfg, open(out / f"{n:02d}.json", "w"))
        print(f"{n:02d}: {' '.join(tiles)}, {len(cfg['rms'])} exposures, {densities[n]:.0f} stars per square degree", flush=True)
