"""Draw one pair of calibration tiles with every effect Narcissus has, by `draw_five_band_block`.

    draw_pair.py SET PAIR WORK CORES      (K, SWARP and SHAPEPIPE_COMMIT from the environment; see draw_pair.sh)

SET/blocks/PAIR.json names the donor tile, whose bands, dust, noise, PSF and masks the pair takes; its coadds and final_cat
are in $K/donors/TILE. Truth, bright stars, Gaia lists and dust go to SET, the images to WORK."""
import json
import os
import sys
from pathlib import Path

from narcissus.images.five_band import draw_five_band_block

if __name__ == "__main__":
    S, pair, work, cores = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    K, block = Path(os.environ["K"]), S / "blocks" / f"{pair}.json"
    donor = json.loads(block.read_text())["donor"]
    print(draw_five_band_block(
        block, S, pair, prior_path=K / "results/residual_prior.npz", dust_map=K / "kit/sfd_ebv.fits",
        real_dir=K / "donors" / donor, donor_catalogue=K / "donors" / donor / f"final_cat-{donor}.hdf5",
        kit_dir=K, delivered=K / "kit/cosmic_rays.npz", gaia_cat=K / "kit/gaia_dr3_unions.h5",
        swarp=os.environ["SWARP"], workers=cores, work_dir=work,
    ))
