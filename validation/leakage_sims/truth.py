"""CLI wrapper for ``narcissus.images.five_band.truth``.

    truth.py BLOCK.json OUT.npz --dust-map SFD.fits            galaxies at 0 and 90 degrees, noise sign + and -
    truth.py BLOCK.json OUT.npz --slices   one true-redshift slice sheared at a time, + and -
    truth.py BLOCK.json OUT.npz --shears   everything sheared by + and - 0.025 in one component at a time
"""

import argparse
import json

from narcissus.images.five_band.truth import build_truth, quarter_turns, resolve_counts_path, shears, slices


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("out")
    p.add_argument("--dust-map", required=True, help="HEALPix map of E(B-V) that ShapePipe will read; kit/no_dust.fits for none")
    p.add_argument("--slices", action="store_true"), p.add_argument("--shears", action="store_true")
    p.add_argument("--counts", help="table of deep_counts.py (defaults to $K/kit/deep_counts_and_colors.npz)")
    p.add_argument("--no-counts", action="store_true", help="keep raw SKiLLS counts without deep-field magnitude shifting")
    p.add_argument("--colors", help="COSMOS2020 color table from deep_counts.py --farmer")
    p.add_argument("--bulge-disk", action="store_true", help="decompose galaxies into a redder, rounder bulge and bluer, flatter disk")
    a = p.parse_args()
    with open(a.block) as fh:
        cfg = json.load(fh)
    counts = resolve_counts_path(cfg, counts=a.counts, no_counts=a.no_counts)
    make_arms = slices if a.slices else shears if a.shears else quarter_turns
    build_truth(cfg, a.out, dust_map=a.dust_map, make_arms=make_arms, counts=counts, colors=a.colors, bulge_disk=a.bulge_disk)
