"""The simulated stars as the two Gaia files ShapePipe asks for: SET/gaia_stars.npz and an empty SET/gaia_binaries.npz.

    gaia.py SET        (after the set is drawn; one pair of files for all its tiles)

A run config names them `gaia_star_cat` and `gaia_binary_cat`. Stars go down to 21, Gaia's limit; their
r magnitude stands for G, and their places are the true ones."""
import sys
from pathlib import Path

import numpy as np
from astropy.wcs import WCS


def stars(path):
    truth = np.load(path)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], truth["centre"], [1, 1], [-1, 1]
    bright = truth["star_MAG"] < 21
    x, y = (truth[k][bright].astype(float) / 3600 for k in ("star_X", "star_Y"))
    return np.array([*w.all_pix2world(np.stack([x, y], 1), 0).T, truth["star_MAG"][bright]])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ra, dec, mag = np.concatenate([stars(f) for f in sorted((root / "truth").glob("*.npz"))], 1)
    np.savez(root / "gaia_stars.npz", ra=ra, dec=dec, phot_g_mean_mag=mag)
    np.savez(root / "gaia_binaries.npz", ra=np.zeros(0), dec=np.zeros(0))
    print(f"{len(ra)} stars brighter than 21, from {mag.min():.1f}")
