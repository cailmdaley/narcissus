"""CLI wrapper for ``narcissus.survey.surveys.stars.write_gaia_from_truth``.

    gaia.py SET [--seed 0] [--bright-stars DIR]
"""

import argparse
from pathlib import Path

import numpy as np

from narcissus.survey.surveys.stars import (
    load_bright_stars,
    write_gaia_from_truth,
)
from narcissus.survey.surveys.stars import truth_stars_radec as stars

__all__ = ["load_bright_stars", "stars", "write_gaia_files"]


def write_gaia_files(root, *, seed=0, bright_stars_dir=None):
    root = Path(root)
    paths = sorted((root / "truth").glob("*.npz"))
    bdir = Path(bright_stars_dir) if bright_stars_dir is not None else (root / "bright_stars")
    bpaths = sorted(bdir.glob("*.npz")) if bdir.is_dir() else ([bdir] if bdir.is_file() else [])
    star_path, bin_path = write_gaia_from_truth(paths, root, seed=seed, bright_stars_paths=bpaths)
    return np.load(star_path), np.load(bin_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bright-stars", type=Path, default=None, help="directory or file of bright_stars.py outputs (default: SET/bright_stars)")
    a = p.parse_args()
    gaia, binaries = write_gaia_files(a.root, seed=a.seed, bright_stars_dir=a.bright_stars)
    g = gaia["phot_g_mean_mag"]
    has_col = f", with bp_rp [{np.nanmin(gaia['bp_rp']):.2f}, {np.nanmax(gaia['bp_rp']):.2f}]" if "bp_rp" in gaia.files else ""
    print(
        f"{len(g)} stars brighter than 21 ({(g <= 17.5).sum()} with G <= 17.5, from {g.min():.1f}{has_col}); "
        f"{len(binaries['ra'])} binaries and {len(binaries['single_ra'])} certified singles (<22.5)"
    )
