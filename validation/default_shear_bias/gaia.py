"""Write the simulated stars as the Gaia files ShapePipe reads: SET/gaia_stars.npz and SET/gaia_binaries.npz.

    gaia.py SET [--seed 0]        (after the set is drawn; one pair of files for all its tiles)

A run config names them `gaia_star_cat` (and `gaia_colour_cat` when stars carry `bp_rp`) and `gaia_binary_cat`.
`gaia_stars.npz` holds stars brighter than r = 21 (Gaia's limit, with r standing for G).
`gaia_binaries.npz` lists a random magnitude-dependent share of stars down to r = 22.5 matching the
real-sky fraction that Gaia does not certify as single (1 - p_single from 18 to 22.5), so simulated
tiles fit the PSF to the same brightness distribution of stars as real tiles."""
import argparse
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

# Real-sky share of stars certified single by Gaia across r = (<19, 19-20, 20-20.5, 20.5-21, 21-21.5, 21.5-22, 22-22.5).
SINGLE_STAR_EDGES = np.array([19.0, 20.0, 20.5, 21.0, 21.5, 22.0])
SINGLE_STAR_KEEP = np.array([0.98, 0.94, 0.88, 0.76, 0.38, 0.08, 0.01])


def stars(path, mag_limit=21.0):
    truth = np.load(path)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], truth["centre"], [1, 1], [-1, 1]
    bright = truth["star_MAG"] < mag_limit
    x, y = (truth[k][bright].astype(float) / 3600 for k in ("star_X", "star_Y"))
    ra, dec = w.all_pix2world(np.stack([x, y], 1), 0).T
    out = [ra, dec, truth["star_MAG"][bright]]
    if "star_BP_RP" in truth.files:
        out.append(truth["star_BP_RP"][bright])
    return np.array(out)


def single_star_keep_fraction(mag):
    return SINGLE_STAR_KEEP[np.searchsorted(SINGLE_STAR_EDGES, mag, side="right")]


def write_gaia_files(root, *, seed=0):
    root = Path(root)
    paths = sorted((root / "truth").glob("*.npz"))
    all_stars = np.concatenate([stars(f, mag_limit=22.5) for f in paths], 1)
    bright = all_stars[2] < 21.0
    gaia = all_stars[:, bright]
    extra = dict(bp_rp=gaia[3]) if gaia.shape[0] > 3 else {}
    np.savez(root / "gaia_stars.npz", ra=gaia[0], dec=gaia[1], phot_g_mean_mag=gaia[2], **extra)

    rng = np.random.default_rng(seed)
    dropped = rng.random(all_stars.shape[1]) >= single_star_keep_fraction(all_stars[2])
    np.savez(root / "gaia_binaries.npz", ra=all_stars[0, dropped], dec=all_stars[1, dropped])
    return gaia, all_stars[:, dropped]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    gaia, binaries = write_gaia_files(a.root, seed=a.seed)
    has_col = f", with bp_rp [{gaia[3].min():.2f}, {gaia[3].max():.2f}]" if gaia.shape[0] > 3 else ""
    print(f"{gaia.shape[1]} stars brighter than 21, from {gaia[2].min():.1f}{has_col}; {binaries.shape[1]} listed in gaia_binaries.npz (<22.5)")
