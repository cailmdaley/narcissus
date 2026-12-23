"""Write one ShapePipe run config per arm for a drawn block.

    shapepipe_runs.py BLOCK.json OUT [--per-image] [--pixel-psf] [--into NAME] [--galaxies-held-out]

ShapePipe does everything from here: star selection with 10% held out, PSF fit, detection on the
coadd, metacalibration; with --per-image it detects again on each metacalibrated image. The PSF
settings are those of the v2.1.0 release candidate, or with --pixel-psf ShapePipe's fit of all 40 chips
at once to the stars' pixels. The galaxies get the fit to every star, the held-out ones included; with
--galaxies-held-out they get the fit without them, the model those stars' residuals refer to. Configs
and products go to OUT, or to OUT/NAME; ShapePipe's postage stamps go to
OUT/tile-store. The survey's manual mask, which vetoes PSF stars
near defects of the real sky, is replaced by an empty map: the simulated sky has none of them."""
import argparse
import json
from pathlib import Path

import healsparse
import numpy as np
import yaml

from block import K

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block", type=Path), p.add_argument("out", type=Path)
    p.add_argument("--per-image", action="store_true")
    p.add_argument("--pixel-psf", action="store_true")
    p.add_argument("--into", default="", metavar="NAME")
    p.add_argument("--galaxies-held-out", action="store_true")
    a = p.parse_args()
    cfg, out = json.loads(a.block.read_text()), a.out.resolve()
    options = dict(psfex_reg_prior="rung2_nonaffine", psf_backend="cpu") if a.pixel_psf else dict(
        psfex_reg_prior="joint_stars", psfex_reg_lambda=120, psfex_reg_lambda_lin=40)
    options |= dict(tile_detection="sextractor", native_detection_cols=True) if a.per_image else {}
    options |= dict(psf_galaxies_held_out=True) if a.galaxies_held_out else {}
    (out / a.into).mkdir(exist_ok=True)
    (out / "tiles.txt").write_text("".join(t + "\n" for t in cfg["tiles"]))
    np.savez(out / "no_binaries.npz", ra=np.empty(0), dec=np.empty(0))  # the simulated stars are single
    (out / "no_masks").mkdir(exist_ok=True)
    empty = healsparse.HealSparseMap.make_empty(32, 131072, bool)
    empty[0] = True  # a map needs one pixel; this one is on the equator, outside the survey
    empty.write(f"{out}/no_masks/mask_ugriz_nside131072_n8.hsp", clobber=True)
    for arm in (out / "arms.txt").read_text().split():
        images = f"{out}/{arm}/images"
        yaml.safe_dump(dict(
            run="_".join(filter(None, ("leak", a.block.stem, a.into, arm))), input_type="image_sims", machine="candide", tile_list=f"{out}/tiles.txt", retrieve="symlink",
            inputs=dict(tiles=f"{images}/SP_tiles", exposures=f"{images}/SP_exp", masks=f"{out}/no_masks"),
            container=f"{K}/sif/sandbox", tile_store_root=str(out / "tile-store"), outputs=dict(products_dir=str(out / a.into / "runs" / arm)), shards=dict(publish_exp=True),
            clean=True, clean_tiles=True, persist_exp=["psf_model", "psfex_cat"], single_epoch=False,
            psf_model="psfex", psf_star_selection="star_selection_hsm_gaia_90", gaia_binary_cat=f"{out}/no_binaries.npz",
            psf_reserve_ref_n=12, stamp_phase=True,
            metacal_noise="fusion", metacal_psf="fitgauss", ngmix_backend="numba", ngmix_chunks=16, pythonpath=f"{K}/kit/stack1-site" + f":{K}/site" * a.pixel_psf, **options,
            apptainer_args=f"--bind {out},{K} --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1"), open(out / a.into / f"{arm}.yaml", "w"), sort_keys=False)
