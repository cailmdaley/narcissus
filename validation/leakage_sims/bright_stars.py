"""The real sky's bright stars over a block, for draw.py --bright-stars and as ShapePipe's star list.

    bright_stars.py BLOCK.json OUT.npz [--measured NUMBERS.json]

Gaia's stars of r = 7 to 17.5 take over where the block's own stars end. OUT.npz has their places at
Gaia's epoch, `phot_g_mean_mag`, and `star_r`, and for each exposure the wing and halo of its stars'
light. NUMBERS.json, from validate_bright_stars.py, holds the exposures whose real image has been
measured. Any other exposure takes a halo at random from the measured ones, and the wing that brings
its light at 30 pixels to that of its own PSF model.

Give OUT.npz to ShapePipe as `gaia_star_cat`, with `native_detection_cols`: MASK_NATIVE then marks the
objects inside each star's body (bit 2) and halo (bit 1) by the survey's radius law. It needs the
internet, so run it on a login node."""
import argparse
import json

import numpy as np
from astropy.io import fits

from block import K
from narcissus.images.bright_stars import HALOS, wing_of
from narcissus.images.psf.wings import smooth_wings
from narcissus.survey.surveys.stars import fetch_gaia_dr3, gaia_r_mag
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("out"), p.add_argument("--measured")
    a = p.parse_args()
    cfg = json.load(open(a.block))
    measured = json.load(open(a.measured)) if a.measured else {}
    corners = np.concatenate([np.array(c) for c in cfg["exposure_corners"].values()])
    (ra0, dec0), (ra1, dec1) = corners.min(0), corners.max(0)
    pad = BORDER / np.cos(np.radians(dec1))
    table = fetch_gaia_dr3(ra0 - pad, ra1 + pad, dec0 - BORDER, dec1 + BORDER, 19.0)
    g = {k: table[k].to_numpy() for k in ("ra", "dec", "phot_g_mean_mag", "bp_rp")}
    r = gaia_r_mag(g["phot_g_mean_mag"], g["bp_rp"])
    keep = (r >= BRIGHTEST) & (r < FAINTEST)
    rng, light = np.random.default_rng([cfg["seed"], 3]), []
    for e in cfg["rms"]:
        halo = float(rng.choice(HALOS))
        light.append(measured.get(e) or (wing_of(psf_wing(e), halo), halo))
        print(e, "wing %.0f halo %.1f" % tuple(light[-1]), "measured" if e in measured else "drawn")
    np.savez(a.out, star_ra=g["ra"][keep], star_dec=g["dec"][keep], phot_g_mean_mag=g["phot_g_mean_mag"][keep],
             bp_rp=g["bp_rp"][keep], star_r=r[keep], exposure=np.array(list(cfg["rms"])), light=np.array(light))
    print(f"{keep.sum()} stars of r = {r[keep].min():.1f} to {FAINTEST}")
