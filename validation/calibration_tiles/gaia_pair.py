"""Write one pair's simulated stars as the Gaia files ShapePipe reads, as `default_shear_bias/gaia.py` does for a whole set.

    gaia_pair.py TRUTH.npz OUT_DIR       writes OUT_DIR/gaia_stars.npz (with bp_rp) and OUT_DIR/gaia_binaries.npz"""
import sys
from pathlib import Path

import numpy as np

from gaia import single_star_keep_fraction, stars

if __name__ == "__main__":
    truth, out = sys.argv[1], Path(sys.argv[2])
    every = stars(truth, mag_limit=22.5)
    gaia = every[:, every[2] < 21.0]
    np.savez(out / "gaia_stars.npz", ra=gaia[0], dec=gaia[1], phot_g_mean_mag=gaia[2], bp_rp=gaia[3])
    binary = np.random.default_rng(int(Path(truth).stem)).random(every.shape[1]) >= single_star_keep_fraction(every[2])
    np.savez(out / "gaia_binaries.npz", ra=every[0, binary], dec=every[1, binary])
    print(f"{gaia.shape[1]} stars brighter than 21; {binary.sum()} of {every.shape[1]} below 22.5 listed as binaries")
