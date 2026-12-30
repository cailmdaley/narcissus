"""Write one pair's simulated stars as the Gaia files ShapePipe reads, as `default_shear_bias/gaia.py` does for a whole set.

    gaia_pair.py TRUTH.npz OUT_DIR [--bright-stars STARS.npz]

Writes OUT_DIR/gaia_stars.npz (including any `r = 7-17.5` bright stars so `MASK_NATIVE` marks star bodies and halos,
plus `bp_rp` when truth stars carry colors) and OUT_DIR/gaia_binaries.npz (`ra`/`dec` for true Gaia binaries vetoed
from both `STAR_FLAG` and PSF fitting, and `single_ra`/`single_dec` for Gaia-certified single stars)."""
import argparse
from pathlib import Path

import numpy as np

from narcissus.survey.surveys.stars import (
    stars_as_gaia_lists_them,
    write_gaia_dr4_from_truth,
    write_gaia_from_truth,
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("truth", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bright-stars", type=Path, default=None, help="bright_stars.py output for this pair (auto-detected beside truth if absent)")
    a = p.parse_args()

    bpath = a.bright_stars
    if bpath is None:
        candidate = a.truth.parents[1] / "bright_stars" / a.truth.name
        if candidate.is_file():
            bpath = candidate
    seed = int(a.truth.stem) if a.truth.stem.isdigit() else 0
    b_paths = [bpath] if bpath else None
    star_path, bin_path = write_gaia_from_truth([a.truth], a.out, seed=seed, bright_stars_paths=b_paths)
    dr4_path = write_gaia_dr4_from_truth([a.truth], a.out / "gaia_dr4.h5", seed=seed, bright_stars_paths=b_paths)
    gaia, binaries, every = np.load(star_path), np.load(bin_path), stars_as_gaia_lists_them(a.truth)
    in_range = every["mag"] >= 17.5
    ra, dec = every["ra"][in_range], every["dec"][in_range]
    single = np.isin(ra, binaries["single_ra"]) & np.isin(dec, binaries["single_dec"])
    np.savez(a.out / "gaia_binaries_survey1.npz", ra=ra[~single], dec=dec[~single])
    g = gaia["phot_g_mean_mag"]
    print(
        f"{len(g)} stars brighter than 21 ({(g <= 17.5).sum()} with G <= 17.5); "
        f"{len(binaries['ra'])} binaries and {len(binaries['single_ra'])} certified singles of {len(every['ra'])} below 22.5; "
        f"{(~single).sum()} not single for survey-1"
    )
