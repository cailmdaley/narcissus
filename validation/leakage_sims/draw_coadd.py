"""CLI wrapper for ``narcissus.images.five_band.draw_coadd``.

    draw_coadd.py BLOCK.json TRUTH.npz OUT --bands u g i z --donor 254.289 --real TILES --catalogue final_cat.hdf5 -j 16
"""

import argparse
import json
import os
from pathlib import Path

from block import K

from narcissus.images.five_band.draw_coadd import (
    CELL,
    HSC,
    MARGIN,
    PATCH,
    SATURATION,
    SKY_I,
    WING_JOIN,
    WING_REACH,
    HscPsf,
    N,
    StackedPsf,
    bright_star_magnitudes,
    correlated_noise,
    draw_coadd_bands,
    draw_light,
    galaxies_of,
    galaxy_magnitudes,
    patch,
    pixel_correlation,
    read_donor,
    star_magnitudes,
    star_wing,
    start,
    steepness,
)
from narcissus.images.five_band.draw_coadd import write_coadd as write

__all__ = [
    "CELL",
    "HSC",
    "MARGIN",
    "PATCH",
    "SATURATION",
    "SKY_I",
    "WING_JOIN",
    "WING_REACH",
    "HscPsf",
    "N",
    "StackedPsf",
    "bright_star_magnitudes",
    "correlated_noise",
    "draw_light",
    "galaxies_of",
    "galaxy_magnitudes",
    "patch",
    "pixel_correlation",
    "read_donor",
    "star_magnitudes",
    "star_wing",
    "start",
    "steepness",
    "write",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("out", type=Path)
    p.add_argument("--bands", nargs="+", default=["u", "g", "i", "z"])
    p.add_argument("--arms", nargs="+", help="draw only these")
    p.add_argument("--donor", required=True, help="real tile that gives PSF and noise")
    p.add_argument("--real", required=True, help="directory of the real tiles' coadds")
    p.add_argument("--catalogue", required=True, help="the donor's final_cat from ShapePipe, for its stars")
    p.add_argument("--bright-stars", default="", metavar="STARS.npz", help="add bright stars (r = 7 to 17.5) from bright_stars.py")
    p.add_argument("--single-component", action="store_true", help="draw single-Sérsic galaxies even if truth carries bulge+disk columns")
    p.add_argument("--achromatic", action="store_true", help="one PSF for every color in g and z, even if truth carries B_LN_HSC_G and B_LN_HSC_Z")
    p.add_argument("--no-star-light", action="store_true", help="leave out the light that Subaru stars have beyond the coadds' PSF model")
    p.add_argument("--position-errors", type=json.loads, default={}, metavar='{"g": MAS}', help="shift each coadd off its WCS at random, this rms per axis in each band")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    a = p.parse_args()
    with open(a.block) as fh:
        cfg = json.load(fh)
    draw_coadd_bands(
        cfg,
        a.truth,
        a.out,
        donor=a.donor,
        real_dir=a.real,
        catalogue=a.catalogue,
        bands=a.bands,
        arms=a.arms,
        bright_stars=a.bright_stars,
        single_component=a.single_component,
        achromatic=a.achromatic,
        star_light=not a.no_star_light,
        position_errors=a.position_errors,
        workers=a.j,
        kit_dir=K,
        skills_glob=os.environ.get("SKILLS"),
    )
