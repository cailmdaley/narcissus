"""Describe one block to simulate: tiles, exposures, sky noise, star density.

    block.py OUT.json --tiles 183.277 184.277 --density 11000 --seed 100 --patch 215.3 -2.95

Everything the other scripts need is in OUT.json. Paths follow the layout under $K (see README.md)."""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

K = os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims")
NX, NY, OVERSCAN = 2048, 4612, 32


def chip_header(text):
    """A real chip's header, moved to the trimmed 2048 x 4612 pixels."""
    h = fits.Header.fromstring(str(text))
    for key in ("BZERO", "BSCALE", "BLANK"):
        h.remove(key, ignore_missing=True)
    h["CRPIX1"] -= OVERSCAN
    h["NAXIS1"], h["NAXIS2"] = NX, NY
    h["DATASEC"] = h["TRIMSEC"] = f"[1:{NX},1:{NY}]"
    return h


def tile_header(tile):
    """Header cards of a real tile (the kit keeps the header alone) and the exposures it coadds."""
    h = fits.Header.fromstring(open(f"{K}/kit/dark/inputs/tiles/CFIS.{tile}.r.fits", "rb").read().decode("latin1"))
    exps = sorted({m.group(1) for line in h["HISTORY"] if (m := re.search(r"(\d{7})p\.fits", str(line)))})
    return h, exps


def sky_noise():
    """Sky rms of every chip of every exposure."""
    parts = [pd.read_parquet(f, columns=["EXPOSURE", "CCD", "RMS"]) for f in glob.glob(f"{K}/../psf-leakage-break/sims/*/ccds.parquet")]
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
