"""Write one ShapePipe run config per arm for a drawn block.

    shapepipe_runs.py BLOCK.json OUT [--into NAME] [--galaxies-held-out]

ShapePipe does everything from here: star selection with 10% held out, pixel PSF fit across all 40
chips, detection on each metacalibrated image, and metacalibration. The galaxies get the fit to every
star, the held-out ones included; with --galaxies-held-out they get the fit without them, the model
those stars' residuals refer to. Configs and products go to OUT, or to OUT/NAME. The survey's manual
mask, which vetoes PSF stars near defects of the real sky, is replaced by an empty map: the simulated
sky has none of them."""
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
    p.add_argument("--per-image", action="store_true", help="accepted for compatibility; ShapePipe always detects per metacalibrated image")
    p.add_argument("--pixel-psf", action="store_true", help="accepted for compatibility; ShapePipe fits the pixel PSF by default")
    p.add_argument("--into", default="", metavar="NAME")
    p.add_argument("--galaxies-held-out", action="store_true")
    a = p.parse_args()
    cfg, out = json.loads(a.block.read_text()), a.out.resolve()
    options = dict(psfex_reg_prior="rung2_nonaffine", psf_backend="cpu")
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
            run="_".join(filter(None, ("leak", a.block.stem, a.into, arm))), input_type="image_sims", machine="candide", tile_list=f"{out}/tiles.txt",
            inputs=dict(tiles=f"{images}/SP_tiles", exposures=f"{images}/SP_exp", masks=f"{out}/no_masks"),
            container=f"{K}/sif/sandbox",
            outputs=dict(run_dir=str(out / a.into / "work" / arm), products_dir=str(out / a.into / "runs" / arm)),
            shards=dict(publish_exp=True),
            clean=True, persist_exp=["psf_model"],
            psf_model="psfex", psf_star_selection="star_selection_hsm_gaia_90", gaia_binary_cat=f"{out}/no_binaries.npz",
            ngmix_backend="numba", ngmix_chunks=16, pythonpath=f"{K}/kit/stack1-site:{K}/site", **options,
            apptainer_args=f"--bind {out},{K} --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1"), open(out / a.into / f"{arm}.yaml", "w"), sort_keys=False)
