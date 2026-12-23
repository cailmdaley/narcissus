"""Input galaxies and stars of one simulated block, in both orientations.

    truth.py BLOCK.json OUT.npz

SKiLLS galaxies (r < 27) keep their own clustering: their patch is moved onto the block's tiles.
Each galaxy brighter than r = 24.5 gathers those within 2.5" into a group that the second orientation
turns by 90 degrees about its flux-weighted centre; the rest turn in place. Positions are arcsec toward West and North on
the tangent plane at ``centre``, good to 1 mas. Stars are uniform at the block's density, with TRILEGAL magnitudes."""
import glob
import json
import sys

import numpy as np
from astropy.wcs import WCS

from narcissus.images.pairing import friends_of_friends, quarter_turn

LINK_ARCSEC, R_ANCHOR, R_MAX = 2.5, 24.5, 27.0


def tangent_plane(ra, dec):
    """Plane centred on (ra, dec) with x toward West and y toward North, in degrees; use origin 0."""
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra, dec], [1, 1], [-1, 1]
    return w


def near_exposures(plane, x, y, chips, margin=30 / 3600):
    """Which points of the plane fall on, or within ``margin`` degrees of, any exposure's focal plane."""
    keep = np.zeros(len(x), bool)
    for corners in chips:
        cx, cy = plane.all_world2pix(corners, 0).T
        keep |= (x > cx.min() - margin) & (x < cx.max() + margin) & (y > cy.min() - margin) & (y < cy.max() + margin)
    return keep


def read_skills(pattern, patch, half):
    import pyarrow.feather as feather

    cols = {"index": "SKILLS_INDEX", "ra": "ra", "dec": "dec", "r_SDSS_apparent_corr": "MAG", "zobs": "Z", "Re_arcsec": "RE",
            "BA": "Q", "shape/sersic_n": "N", "PA_random": "PA"}
    parts = []
    for path in sorted(glob.glob(pattern)):
        t = feather.read_table(path, columns=list(cols))
        t = {v: t[k].to_numpy() for k, v in cols.items()}
        ok = (np.abs(t["dec"] - patch[1]) < half) & (np.abs(t["ra"] - patch[0]) * np.cos(np.radians(patch[1])) < half)
        ok &= (t["MAG"] >= 15) & (t["MAG"] < R_MAX)
        parts.append({k: v[ok] for k, v in t.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main(cfg, out):
    centre = np.mean(cfg["tile_centres"], 0)
    plane, patch = tangent_plane(*centre), tangent_plane(*cfg["patch_centre"])
    chips = [np.array(c) for c in cfg["exposure_corners"].values()]
    half = max(np.abs(plane.all_world2pix(c, 0)).max() for c in chips) + 0.05

    g = read_skills(cfg["skills"], cfg["patch_centre"], half)
    x, y = patch.all_world2pix(np.stack([g.pop("ra"), g.pop("dec")], 1), 0).T
    keep = near_exposures(plane, x, y, chips)
    g = {k: v[keep] for k, v in g.items()}
    x, y = x[keep] * 3600, y[keep] * 3600
    q = np.clip(g["Q"], 0.05, 1.0)
    e = (1 - q) / (1 + q)
    flux = 10 ** (-0.4 * (g["MAG"] - 30))
    group = friends_of_friends(x, y, LINK_ARCSEC, anchor=g["MAG"] < R_ANCHOR)
    x90, y90 = quarter_turn(x, y, flux, group)
    size = np.bincount(group)[group]
    seen = (g["MAG"] < R_ANCHOR) & (size > 1)
    f4 = lambda v: v.astype("f4")
    gal = dict(X0=f4(x), Y0=f4(y), X90=f4(x90), Y90=f4(y90), MAG=f4(g["MAG"]), Z=f4(g["Z"]), HLR=f4(g["RE"] * np.sqrt(q)),
               N=f4(np.clip(g["N"], 0.3, 6.2)), G1=f4(e * np.cos(np.radians(2 * g["PA"]))), G2=f4(e * np.sin(np.radians(2 * g["PA"]))),
               GROUP_SIZE=size.astype("i4"), SKILLS_INDEX=g["SKILLS_INDEX"].astype("i4"))

    rng = np.random.default_rng([cfg["seed"], 1])
    n = rng.poisson(cfg["star_density"] * (2 * half) ** 2)
    sx, sy = rng.uniform(-half, half, (2, n))
    on = near_exposures(plane, sx, sy, chips)
    pops = np.load(cfg["star_magnitudes"])  # r magnitudes of 10 deg^2 of each TRILEGAL field
    pop = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    np.savez(out, **{f"gal_{k}": v for k, v in gal.items()}, centre=centre, star_X=f4(sx[on] * 3600), star_Y=f4(sy[on] * 3600), star_MAG=rng.choice(pops[pop], on.sum()))
    print(f"{len(x)} galaxies ({(size > 1).mean():.2f} in groups, largest {size.max()}), r < {R_ANCHOR} blends moved by "
          f"{np.percentile(np.hypot(x90 - x, y90 - y)[seen], [50, 95]).round(2)} arcsec (50, 95%); {on.sum()} stars from {pop}")


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])), sys.argv[2])
