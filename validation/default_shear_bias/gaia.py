"""The simulated stars as the two Gaia files ShapePipe asks for: SET/gaia_stars.npz and an empty SET/gaia_binaries.npz.

    gaia.py SET        (after the set is drawn; one pair of files for all its tiles)

A run config names them `gaia_star_cat` (and `gaia_colour_cat` when stars carry `bp_rp`) and `gaia_binary_cat`.
Stars go down to 21, Gaia's limit; their r magnitude stands for G, and their places are the true ones."""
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
    ra, dec = w.all_pix2world(np.stack([x, y], 1), 0).T
    out = [ra, dec, truth["star_MAG"][bright]]
    if "star_BP_RP" in truth.files:
        out.append(truth["star_BP_RP"][bright])
    return np.array(out)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = [stars(f) for f in sorted((root / "truth").glob("*.npz"))]
    stacked = np.concatenate(rows, 1)
    extra = dict(bp_rp=stacked[3]) if stacked.shape[0] > 3 else {}
    np.savez(root / "gaia_stars.npz", ra=stacked[0], dec=stacked[1], phot_g_mean_mag=stacked[2], **extra)
    np.savez(root / "gaia_binaries.npz", ra=np.zeros(0), dec=np.zeros(0))
    has_col = f", with bp_rp [{extra['bp_rp'].min():.2f}, {extra['bp_rp'].max():.2f}]" if extra else ""
    print(f"{stacked.shape[1]} stars brighter than 21, from {stacked[2].min():.1f}{has_col}")
