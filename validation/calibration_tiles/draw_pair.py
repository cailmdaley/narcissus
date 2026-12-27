"""Draw one pair of calibration tiles with every effect Narcissus has, by `draw_five_band_block`.

    draw_pair.py SET PAIR WORK CORES      (K and SWARP from the environment; see draw_pair.sh)

The pair's row in SET/pairs.csv says whether it has Subaru z, and its row in SET/donors.csv names the donor tile whose
u, g, i and z noise, PSF and masks the coadds take (254.289 in $K/donor if it has none). Truth, bright stars, Gaia lists
and dust go to SET, the images to WORK."""
import csv
import os
import sys
from pathlib import Path

from narcissus.images.five_band import draw_five_band_block

if __name__ == "__main__":
    S, pair, work, cores = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    K = Path(os.environ["K"])
    row = next(r for r in csv.DictReader((S / "pairs.csv").open()) if r["pair"] == pair)
    donor = next((r["donor"] for r in csv.DictReader((S / "donors.csv").open()) if r["pair"] == pair), "254.289")
    real = K / "donor" if donor == "254.289" else K / "donors" / donor
    drawn = draw_five_band_block(
        S / "blocks" / f"{pair}.json", S, pair,
        prior_path=K / "results/residual_prior.npz", kit_dir=K, delivered=K / "kit/cosmic_rays.npz",
        gaia_cat=K / "kit/gaia_dr3_unions.h5", bands=("u", "g", "i", "z") if row["subaru_z"] == "1" else ("u", "g", "i"),
        donor=donor, real_dir=real, donor_catalogue=real / f"final_cat-{donor}.hdf5",
        swarp=os.environ["SWARP"], workers=cores, work_dir=work,
    )
    print(drawn)
