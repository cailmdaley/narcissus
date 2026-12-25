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
    """Create the empty binary catalog and empty survey mask shared by every arm in ``out``."""
    import healsparse

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    binaries = out / "no_binaries.npz"
    if not binaries.exists():
        tmp = out / f".no_binaries.{os.getpid()}.npz"
        np.savez(tmp, ra=np.empty(0), dec=np.empty(0))
        os.replace(tmp, binaries)
    masks = out / "no_masks"
    masks.mkdir(exist_ok=True)
    mask_path = masks / "mask_ugriz_nside131072_n8.hsp"
    if not mask_path.exists():
        empty = healsparse.HealSparseMap.make_empty(32, 131072, bool)
        empty[0] = True  # a map needs one pixel; this one is on the equator, outside the survey
        tmp = masks / f".mask.{os.getpid()}.hsp"
        empty.write(str(tmp), clobber=True)
        os.replace(tmp, mask_path)


def run_arm(block_path, out, arm, *, into="", held_out=False, shapepipe=None):
    """Run ShapePipe on one drawn arm via `narcissus.measure.shapepipe.run_shapepipe`."""
    from narcissus.measure.shapepipe import run_shapepipe

    cfg = json.loads(Path(block_path).read_text())
    out = Path(out).resolve()
    prepare_shapepipe(out)
    images = out / arm / "images"
    config = dict(
        machine="candide",
        inputs=dict(masks=str(out / "no_masks")),
        container=f"{K}/sif/sandbox",
        outputs=dict(run_dir=str(out / into / "work" / arm)),
        shards=dict(publish_exp=True),
        clean=True,
        persist_exp=["psf_model"],
        psf_model="psfex",
        psfex_reg_prior="rung2_nonaffine",
        gaia_binary_cat=str(out / "no_binaries.npz"),
        ngmix_backend="numba",
        pythonpath=f"{K}/kit/stack1-site:{K}/site",
        apptainer_args=f"--bind {out},{K} --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1",
    )
    if held_out:
        config["psf_galaxies_held_out"] = True
    return run_shapepipe(
        images / "SP_tiles",
        images / "SP_exp",
        cfg["tiles"],
        config,
        out / into / "runs" / arm,
        shapepipe=shapepipe or f"{K}/shapepipe",
    )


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
