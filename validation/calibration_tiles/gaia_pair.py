"""Write one pair's simulated stars as the Gaia files ShapePipe reads, as `default_shear_bias/gaia.py` does for a whole set.

    gaia_pair.py TRUTH.npz OUT_DIR [--bright-stars STARS.npz]

Writes OUT_DIR/gaia_stars.npz (including any `r = 7-17.5` bright stars so `MASK_NATIVE` marks star bodies and halos,
plus `bp_rp` when truth stars carry colors) and OUT_DIR/gaia_binaries.npz (`ra`/`dec` for true Gaia binaries vetoed
from both `STAR_FLAG` and PSF fitting, and `single_ra`/`single_dec` for Gaia-certified single stars)."""
import argparse
from pathlib import Path

import numpy as np

from gaia import load_bright_stars, stars
from narcissus.survey.surveys.stars import write_gaia_catalogs

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("truth", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bright-stars", type=Path, default=None, help="bright_stars.py output for this pair (auto-detected beside truth if absent)")
    a = p.parse_args()

    every = stars(a.truth, mag_limit=22.5)
    bp_rp = every[3] if every.shape[0] > 3 else None

    bpath = a.bright_stars
    if bpath is None:
        candidate = a.truth.parents[1] / "bright_stars" / a.truth.name
        if candidate.is_file():
            bpath = candidate
    bra, bdec, bg, bcol = load_bright_stars([bpath]) if bpath else (None, None, None, None)

    seed = int(a.truth.stem) if a.truth.stem.isdigit() else 0
    star_path, bin_path = write_gaia_catalogs(
        a.out,
        every[0],
        every[1],
        every[2],
        bp_rp=bp_rp,
        bright_ra=bra,
        bright_dec=bdec,
        bright_g=bg,
        bright_bp_rp=bcol,
        seed=seed,
    )
    gaia, binaries = np.load(star_path), np.load(bin_path)
    in_range = (every[2] >= 17.5) & (every[2] < 22.5)
    ra, dec = every[0][in_range], every[1][in_range]
    single = np.isin(ra, binaries["single_ra"]) & np.isin(dec, binaries["single_dec"])
    np.savez(a.out / "gaia_binaries_survey1.npz", ra=ra[~single], dec=dec[~single])
    g = gaia["phot_g_mean_mag"]
    print(
        f"{len(g)} stars brighter than 21 ({(g <= 17.5).sum()} with G <= 17.5); "
        f"{len(binaries['ra'])} binaries and {len(binaries['single_ra'])} certified singles of {every.shape[1]} below 22.5; "
        f"{(~single).sum()} not single for survey-1"
    )
