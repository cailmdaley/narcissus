"""Bright stars over a block, offline-first, for draw.py / draw_coadd.py --bright-stars and ShapePipe's star masks.

    bright_stars.py BLOCK.json OUT.npz [--gaia PATH] [--measured NUMBERS.json] [--online | --synthetic]

Gaia's stars of r = 7 to 17.5 take over where the block's own TRILEGAL stars end. OUT.npz holds
their positions (`ra`, `dec`, and `star_ra`, `star_dec`), `phot_g_mean_mag`, `bp_rp`, `star_r`,
and for each exposure the wing and halo of its stars' light. NUMBERS.json, from
validate_bright_stars.py, holds exposures whose real image has been measured; any other exposure
takes a halo at random from `HALOS`, and the wing that brings its light at 30 pixels to that of
its own smooth PSF model.

By default this runs offline on Slurm compute nodes: it reads `--gaia`, `$GAIA_DR3_CAT`, or any
local HEALPix-indexed UNIONS Gaia table (`$K/kit/gaia_dr3_unions.h5`,
`/n23data1/cdaley/unions-pipeline/aux/gaia_dr3_colours_unions.h5`, `gaia_dr4_unions.h5`), and falls
back to reproducible TRILEGAL bright stars from the block's matching stellar population when no
local Gaia table covers the block. Pass `--online` to query ESA's Gaia DR3 TAP service instead."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from astropy.io import fits

from block import K
from narcissus.images.bright_stars import HALOS, wing_of
from narcissus.images.psf.wings import smooth_wings
from narcissus.survey.surveys.stars import (
    fetch_gaia_dr3,
    gaia_r_mag,
    read_gaia_hdf5,
    read_gaia_npz,
    synthetic_bright_stars,
)
from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips

BRIGHTEST, FAINTEST, BORDER = 7.0, 17.5, 0.1  # r, r, degrees


def psf_wing(exposure):
    """Light at 30 pixels of an exposure's smooth PSF, in 1e-8 of the flux: the median of its chips."""
    kit, wings = np.load(f"{K}/kit/exp/{exposure}.npz"), []
    y, x = np.mgrid[:65, :65] - 32
    ring = abs(np.hypot(x, y) - 30) < 1
    models = {c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes())) for c in range(40) if f"psf{c}" in kit.files and kit[f"psf{c}"].size}
    for c in usable_chips(models):
        image = smooth_wings(models[c].basis)[0]
        wings.append(image[ring].mean() / image.sum() * 1e8)
    return float(np.median(wings))


def _default_gaia_paths():
    candidates = []
    for env in ("GAIA_DR3_CAT", "GAIA_CAT"):
        if val := os.environ.get(env):
            candidates.append(Path(val))
    for base in (Path(K) / "kit", Path("/n23data1/cdaley/unions-pipeline/aux")):
        for name in ("gaia_dr3_unions.h5", "gaia_dr3_colours_unions.h5", "gaia_dr4_unions.h5", "gaia_bright_unions.npz"):
            candidates.append(base / name)
    return [p for p in candidates if p.is_file()]


def _trilegal_feather(cfg):
    pops = np.load(cfg["star_magnitudes"])
    pop = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    return Path(cfg["star_magnitudes"]).parents[1] / "skills/stars" / f"trilegal_9band_{pop}_10deg2_default.feather"


def load_block_stars(cfg, ra0, ra1, dec0, dec1, rng, *, gaia=None, online=False, synthetic=False, brightest=BRIGHTEST):
    """Load bright stars in ``[brightest, FAINTEST)`` for a block from local Gaia, TAP, or TRILEGAL."""
    if online:
        table = fetch_gaia_dr3(ra0, ra1, dec0, dec1, 19.0)
        g = {k: table[k].to_numpy().astype(np.float64) for k in ("ra", "dec", "phot_g_mean_mag", "bp_rp")}
        source = "gaia_dr3_tap"
    elif synthetic:
        tri = _trilegal_feather(cfg)
        return synthetic_bright_stars(ra0, ra1, dec0, dec1, cfg["star_density"], tri, rng, r_min=brightest, r_max=FAINTEST), f"trilegal:{tri.name}"
    else:
        paths = [Path(gaia)] if gaia else _default_gaia_paths()
        g, source = None, ""
        for path in paths:
            try:
                if path.suffix in (".h5", ".hdf5"):
                    g = read_gaia_hdf5(path, ra0, ra1, dec0, dec1, 19.0)
                else:
                    g = read_gaia_npz(path, ra0, ra1, dec0, dec1, 19.0)
                source = str(path)
                break
            except ValueError:
                if gaia:
                    raise
        if g is None:
            tri = _trilegal_feather(cfg)
            return synthetic_bright_stars(ra0, ra1, dec0, dec1, cfg["star_density"], tri, rng, r_min=brightest, r_max=FAINTEST), f"trilegal:{tri.name}"

    r = gaia_r_mag(g["phot_g_mean_mag"], g["bp_rp"])
    keep = np.isfinite(r) & (r >= brightest) & (r < FAINTEST)
    return {k: v[keep] for k, v in g.items()} | {"star_r": r[keep]}, source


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

    cfg = json.load(open(a.block))
    measured = json.load(open(a.measured)) if a.measured else {}
    corners = np.concatenate([np.array(c) for c in cfg["exposure_corners"].values()])
    (ra0, dec0), (ra1, dec1) = corners.min(0), corners.max(0)
    pad = BORDER / np.cos(np.radians(dec1))
    rng = np.random.default_rng([cfg["seed"], 3])
    stars, source = load_block_stars(
        cfg, ra0 - pad, ra1 + pad, dec0 - BORDER, dec1 + BORDER, rng,
        gaia=a.gaia, online=a.online, synthetic=a.synthetic, brightest=a.brightest,
    )
    light = []
    for e in cfg["rms"]:
        halo = float(rng.choice(HALOS))
        light.append(measured.get(e) or (wing_of(psf_wing(e), halo), halo))
        print(e, "wing %.0f halo %.1f" % tuple(light[-1]), "measured" if e in measured else "drawn")

    extra = {k: stars[k] for k in ("star_u", "star_g", "star_i", "star_z") if k in stars}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out,
        ra=stars["ra"],
        dec=stars["dec"],
        star_ra=stars["ra"],
        star_dec=stars["dec"],
        phot_g_mean_mag=stars["phot_g_mean_mag"],
        bp_rp=stars["bp_rp"],
        star_r=stars["star_r"],
        exposure=np.array(list(cfg["rms"])),
        light=np.array(light),
        source=source,
        **extra,
    )
    r = stars["star_r"]
    r_lo = f"{r.min():.1f}" if len(r) else "none"
    print(f"{len(r)} stars of r = {r_lo} to {FAINTEST} (source: {source})")
