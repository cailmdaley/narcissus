"""Colors of simulated galaxies against real UNIONS ones: medians of band minus r, by r magnitude, and the mean photo-z.

    galaxy_colors.py --sim 'SET/runs/survey-4/out/*1p2z/products/tiles/*/*/final_cat-*.hdf5' --real 'REAL/shard_*/products/tiles/*/*/final_cat-*.hdf5'

Takes resolved galaxies (Tractor effective radius above 0.1 arcsec, no STAR_FLAG, outside the masks), because the real stars
beyond Gaia's limit are redder than the simulated ones, and removes the Milky Way's dust with the catalog's EXTINCTION.
A color is the median of a flux ratio, so that galaxies undetected in a band count. Both sets must be measured with the
same zero points. Prints the real mean and its scatter between tiles, the simulated mean, and the difference."""
import argparse
import glob

import h5py
import numpy as np

BANDS = ("u", "g", "i", "z", "z2")
EDGES = np.arange(19, 25)


def tile(path):
    """Median band minus r [mag] of each band, and in the last row the mean photo-z, in each bin of r."""
    with h5py.File(path) as f:
        keep = (f["NGMIX_DETECTED_NOSHEAR"][:] == 1) & (f["MASK_NATIVE"][:] == 0) & (f["STAR_FLAG"][:] == 0) & (f["TRACTOR_RE"][:] > 0.1)
        flux = {b: (f[f"FLUX_{b}"][:] * 10 ** (0.4 * f[f"EXTINCTION_{b}"][:]))[keep] for b in ("r", *BANDS)}
        photoz = f["Z_PHOT"][:][keep]
    out = np.full((len(BANDS) + 1, len(EDGES) - 1), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_of = np.digitize(23.9 - 2.5 * np.log10(flux["r"]), EDGES) - 1
        for j in range(len(EDGES) - 1):
            here = bin_of == j
            for i, b in enumerate(BANDS):
                ratio = (flux[b] / flux["r"])[here]
                ratio = ratio[np.isfinite(ratio) & (ratio != 0)]
                if len(ratio) > 0.8 * here.sum():
                    out[i, j] = -2.5 * np.log10(np.median(ratio))
            out[-1, j] = np.nanmean(photoz[here])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", required=True), p.add_argument("--real", required=True)
    a = p.parse_args()
    sim, real = (np.array([tile(path) for path in sorted(glob.glob(pattern))]) for pattern in (a.sim, a.real))
    row = lambda x, form: " ".join(form % v for v in x)
    print(f"{len(sim)} simulated and {len(real)} real tiles; r = {EDGES[0]} to {EDGES[-1]} in bins of 1 mag")
    for i, name in enumerate((*(f"{b} - r" for b in BANDS), "photo-z")):
        s, r = (x[np.isfinite(x[:, i, 0]), i] for x in (sim, real))
        if len(s) and len(r):
            print(f"{name:8s} real {row(r.mean(0), '%6.3f')}  scatter {row(r.std(0), '%5.3f')}  simulated {row(s.mean(0), '%6.3f')}  difference {row(s.mean(0) - r.mean(0), '%+6.3f')}")
