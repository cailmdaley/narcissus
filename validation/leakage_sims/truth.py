"""CLI wrapper for ``narcissus.images.five_band.truth``.

    truth.py BLOCK.json OUT.npz            galaxies at 0 and 90 degrees, noise sign + and -
    truth.py BLOCK.json OUT.npz --slices   one true-redshift slice sheared at a time, + and -
    truth.py BLOCK.json OUT.npz --shears   everything sheared by + and - 0.025 in one component at a time
"""

import argparse
import json

from narcissus.images.five_band.truth import (
    ARMS,
    COLOR_MORPH_RHO,
    COLOR_R_EDGES,
    COLOR_Z_EDGES,
    DEFAULT_COUNTS_NAMES,
    DUST_BANDS,
    MAUNAKEA_AIR,
    N_SLICES,
    R_ANCHOR,
    R_MAX,
    SHEAR,
    SLICES,
    build_truth,
    like_deep_colors,
    like_deep_counts,
    milky_way_dust,
    near_exposures,
    quarter_turns,
    read_skills,
    resolve_counts_path,
    sample_stars,
    shears,
    slices,
    tangent_plane,
)

__all__ = [
    "ARMS",
    "COLOR_MORPH_RHO",
    "COLOR_R_EDGES",
    "COLOR_Z_EDGES",
    "DEFAULT_COUNTS_NAMES",
    "DUST_BANDS",
    "MAUNAKEA_AIR",
    "N_SLICES",
    "R_ANCHOR",
    "R_MAX",
    "SHEAR",
    "SLICES",
    "like_deep_colors",
    "like_deep_counts",
    "main",
    "milky_way_dust",
    "near_exposures",
    "quarter_turns",
    "read_skills",
    "resolve_counts_path",
    "sample_stars",
    "shears",
    "slices",
    "tangent_plane",
]


def main(cfg, out, make_arms, counts=None, colors=None, bulge_disk=False):
    return build_truth(cfg, out, make_arms=make_arms, counts=counts, colors=colors, bulge_disk=bulge_disk)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("out")
    p.add_argument("--slices", action="store_true"), p.add_argument("--shears", action="store_true")
    p.add_argument("--counts", help="table of deep_counts.py (defaults to $K/kit/cosmos2020_candels_colors.npz)")
    p.add_argument("--no-counts", action="store_true", help="keep raw SKiLLS counts without deep-field magnitude shifting")
    p.add_argument("--colors", help="COSMOS2020 color table from deep_counts.py --farmer")
    p.add_argument("--bulge-disk", action="store_true", help="decompose galaxies into a redder, rounder bulge and bluer, flatter disk")
    a = p.parse_args()
    with open(a.block) as fh:
        cfg = json.load(fh)
    counts = resolve_counts_path(cfg, counts=a.counts, no_counts=a.no_counts)
    main(
        cfg,
        a.out,
        slices if a.slices else shears if a.shears else quarter_turns,
        counts,
        a.colors,
        a.bulge_disk,
    )
