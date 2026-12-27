"""CLI wrapper for ``narcissus.images.five_band.draw_r``.

    draw.py BLOCK.json TRUTH.npz PRIOR.npz OUT -j 64 [--arms z1p z1m] [--delivered RAYS.npz] [--raw-wings]
            [--bright-stars STARS.npz] [--swarp PATH]
"""

import argparse
import json
import os
from pathlib import Path

from block import K

from narcissus.images.five_band.draw_r import (
    BRIGHT_MARGIN,
    STAR_MAG,
    STAR_RADIUS,
    arms_of,
    assemble,
    coadd,
    draw_chip,
    draw_r_band,
    exposure_psf,
    exposure_sky,
    make_psf,
    on_chip,
    replace,
    should_apply_chromatic,
    start_worker,
    swarp_command,
    zoom,
)

__all__ = [
    "BRIGHT_MARGIN",
    "STAR_MAG",
    "STAR_RADIUS",
    "arms_of",
    "assemble",
    "coadd",
    "draw_chip",
    "exposure_psf",
    "exposure_sky",
    "make_psf",
    "on_chip",
    "replace",
    "should_apply_chromatic",
    "start_worker",
    "swarp_command",
    "zoom",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("prior"), p.add_argument("out", type=Path)
    p.add_argument("-j", type=int, default=os.cpu_count())
    p.add_argument("--arms", nargs="+", help="draw only these")
    p.add_argument("--delivered", default="", metavar="RAYS.npz", help="exposures as CFHT delivers them; arms without and with these cosmic rays")
    p.add_argument("--exposures", nargs="+", help="draw only these, and coadd nothing")
    p.add_argument("--smooth-wings", dest="smooth_wings", action="store_true", default=True, help="draw with the PSFEx models' cores and noiseless wings (default)")
    p.add_argument("--raw-wings", dest="smooth_wings", action="store_false", help="keep the raw fitted PSFEx model wings with their pixel noise")
    p.add_argument("--bright-stars", default="", metavar="STARS.npz", help="add the stars of bright_stars.py")
    p.add_argument("--achromatic", action="store_true", help="disable chromatic PSF distortion even if truth carries B_LN/V_DCR")
    p.add_argument("--single-component", action="store_true", help="draw single-Sérsic galaxies even if truth carries bulge+disk columns")
    p.add_argument("--position-errors", type=float, default=0.0, metavar="MAS", help="shift each chip off its WCS at random, this rms per axis")
    p.add_argument("--swarp", default="", help="SWarp binary (defaults to $SWARP, PATH, or /softs/astromatic/bin/swarp)")
    a = p.parse_args()
    if a.bright_stars and not a.smooth_wings:
        p.error("--bright-stars cannot be combined with --raw-wings")
    with open(a.block) as fh:
        cfg = json.load(fh)
    draw_r_band(
        cfg,
        a.truth,
        a.prior,
        a.out,
        arms=a.arms,
        exposures=a.exposures,
        delivered=a.delivered,
        smooth_wings=a.smooth_wings,
        bright_stars=a.bright_stars,
        achromatic=a.achromatic,
        single_component=a.single_component,
        position_errors=a.position_errors,
        swarp=a.swarp,
        workers=a.j,
        kit_dir=K,
    )
