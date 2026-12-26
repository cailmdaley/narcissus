"""CLI wrapper for ``narcissus.images.five_band.bright_stars``.

    bright_stars.py BLOCK.json OUT.npz [--gaia PATH] [--measured NUMBERS.json] [--online | --synthetic]
"""

import argparse
import json

from block import K

from narcissus.images.five_band.bright_stars import (
    BORDER,
    BRIGHTEST,
    FAINTEST,
    build_bright_stars,
    load_block_stars,
    psf_wing,
)
from narcissus.images.five_band.bright_stars import (
    default_gaia_paths as _default_gaia_paths,
)

__all__ = [
    "BORDER",
    "BRIGHTEST",
    "FAINTEST",
    "_default_gaia_paths",
    "load_block_stars",
    "psf_wing",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("block"), p.add_argument("out")
    p.add_argument("--gaia", help="local Gaia HDF5 (.h5) or .npz catalog")
    p.add_argument("--measured", help="JSON of measured (wing, halo) per exposure")
    p.add_argument("--brightest", type=float, default=BRIGHTEST)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--online", action="store_true", help="query ESA Gaia DR3 TAP service")
    mode.add_argument("--synthetic", action="store_true", help="draw bright stars from the block's matching TRILEGAL field")
    a = p.parse_args()

    with open(a.block) as fh:
        cfg = json.load(fh)
    if a.measured:
        with open(a.measured) as fh:
            measured = json.load(fh)
    else:
        measured = None
    build_bright_stars(
        cfg,
        a.out,
        gaia=a.gaia,
        measured=measured,
        online=a.online,
        synthetic=a.synthetic,
        brightest=a.brightest,
        kit_dir=K,
    )
