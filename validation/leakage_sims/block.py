"""Describe one block to simulate: tiles, exposures, sky noise, star density.

    block.py OUT.json --tiles 183.277 184.277 --density 11000 --seed 100 --patch 215.3 -2.95

Everything the other scripts need is in OUT.json. Paths follow the layout under $K (see README.md)."""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.survey.surveys.unions_conditions import (
    CCD_NX as NX,
    CCD_NY as NY,
    parse_history_exposures,
    trim_megacam_header,
)

K = os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims")
FAINT_LIGHT = 1.02  # a block's "rms" is the scatter of real blank pixels over their white noise: undetected galaxies add to it


def chip_header(text):
    """A real chip's header, moved to the trimmed 2048 x 4612 pixels."""
    return trim_megacam_header(fits.Header.fromstring(str(text)))


def tile_header(tile):
    """Header cards of a real tile (the kit keeps the header alone) and the exposures it coadds."""
    h = fits.Header.fromstring(open(f"{K}/kit/dark/inputs/tiles/CFIS.{tile}.r.fits", "rb").read().decode("latin1"))
    exps = [str(e) for e in parse_history_exposures(h)]
    return h, exps


def prepare_shapepipe(out):
    """Create the empty Gaia star and binary catalogs shared by every arm in ``out``."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, arrays in (
        ("no_binaries.npz", dict(ra=np.empty(0), dec=np.empty(0))),
        ("no_stars.npz", dict(ra=np.empty(0), dec=np.empty(0), phot_g_mean_mag=np.empty(0))),
    ):
        path = out / name
        if not path.exists():
            tmp = out / f".{name}.{os.getpid()}.npz"
            np.savez(tmp, **arrays)
            os.replace(tmp, path)


def sky_noise():
    """Scatter of the blank pixels of every chip of every exposure. A campaign file holds it as RMS, or the white noise as WHITE_RMS."""
    import pandas as pd  # here alone: validate_shapepipe.py reads this module without pandas

    parts = []
    for f in glob.glob(f"{K}/../psf-leakage-break/sims/*/ccds.parquet"):
        white = "WHITE_RMS" in pq.read_schema(f).names
        t = pd.read_parquet(f, columns=["EXPOSURE", "CCD", "WHITE_RMS" if white else "RMS"])
        parts.append(t.assign(RMS=FAINT_LIGHT * t.WHITE_RMS) if white else t)
    return pd.concat(parts).groupby(["EXPOSURE", "CCD"]).RMS.first()


def describe(tiles, density, seed, patch, rms):
    heads = {t: tile_header(t) for t in tiles}
    exps = sorted({e for _, es in heads.values() for e in es})
    corners = {}
    for e in exps:
        h = np.load(f"{K}/kit/exp/{e}.npz")["heads"]
        corners[e] = np.concatenate([WCS(chip_header(x)).all_pix2world([[1, 1], [NX, 1], [1, NY], [NX, NY]], 1) for x in h[1:]]).round(6).tolist()
    return dict(tiles=tiles, tile_centres=[[t["CRVAL1"], t["CRVAL2"]] for t, _ in heads.values()],
                tile_exposures={t: es for t, (_, es) in heads.items()}, exposure_corners=corners,
                rms={e: [round(float(rms[int(e), c]), 4) for c in range(40)] for e in exps},
                star_density=density, seed=seed, patch_centre=patch,
                skills=f"{K}/kit/skills/skills_v07Ds_input_part*.feather", star_magnitudes=f"{K}/kit/trial/stars_r.npz")


def part(cfg, tiles):
    """The same block with only some of its tiles, to draw and measure apart: same seed, same galaxies."""
    exps = sorted({e for t in tiles for e in cfg["tile_exposures"][t]})
    keep = {k: {e: cfg[k][e] for e in exps} for k in ("exposure_corners", "rms")}
    return dict(cfg, tiles=list(tiles), tile_centres=[cfg["tile_centres"][cfg["tiles"].index(t)] for t in tiles],
                tile_exposures={t: cfg["tile_exposures"][t] for t in tiles}, **keep)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--tiles", nargs="+", required=True)
    p.add_argument("--density", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--patch", type=float, nargs=2, required=True)
    a = p.parse_args()
    cfg = describe(a.tiles, a.density, a.seed, a.patch, sky_noise())
    json.dump(cfg, open(a.out, "w"))
    print(len(cfg["rms"]), "exposures", *cfg["rms"])
