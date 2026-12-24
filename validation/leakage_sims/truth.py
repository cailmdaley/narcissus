"""Input galaxies and stars of one simulated block, and the arms to draw them in.

    truth.py BLOCK.json OUT.npz            galaxies at 0 and 90 degrees, noise sign + and -
    truth.py BLOCK.json OUT.npz --slices   one true-redshift slice sheared at a time, + and -
    truth.py BLOCK.json OUT.npz --shears   everything sheared by + and - 0.025 in one component at a time

SKiLLS galaxies (r < 27) keep their own clustering: their patch is moved onto the block's tiles.
``--counts TABLE`` shifts their magnitudes to the counts of deep fields in each redshift slice (`deep_counts.py`).
Each galaxy brighter than r = 24.5 gathers those within 2.5" into a group that the second orientation
turns by 90 degrees about its flux-weighted centre; the rest turn in place. For the slices the link is
4" and 0.01 in redshift, and a slice's galaxies are sheared in shape and in position about their group's
centre while its other members stay put. Positions are arcsec toward West and North on
the tangent plane at ``centre``, good to 1 mas. Stars are uniform at the block's density, with TRILEGAL magnitudes."""
import argparse
import glob
import json

import numpy as np
from astropy.wcs import WCS

from narcissus.images.pairing import friends_of_friends, quarter_turn, shear_in_groups

R_ANCHOR, R_MAX = 24.5, 27.0
SLICES = (0.10, 0.38, 0.55, 0.75, 1.20)  # true-redshift edges; slice 0 lies below them, slice 5 above
N_SLICES = len(SLICES) + 1
SHEAR = 0.025  # per component
ARMS = {"r0p": ("0", 1), "r0m": ("0", -1), "r9p": ("90", 1), "r9m": ("90", -1)}  # turn angle, noise sign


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


def like_deep_counts(g, x, y, table, rng):
    """SKiLLS galaxies with the number of deep fields at each r magnitude and redshift.

    In a redshift slice the n-th brightest galaxy keeps its position and takes the magnitude at which the deep fields
    have as many (``table``, from `deep_counts.py`), with the size and profile of the SKiLLS galaxy of the slice nearest
    to that magnitude. So the clustering stays, and galaxies pushed beyond SKiLLS's limit drop out. SKiLLS ends at
    z = 2.5: galaxies beyond are copies of its z = 1.5 to 2.5 ones, turned by 180 degrees about the patch's centre."""
    far = (g["Z"] > 1.5) & (rng.uniform(size=len(x)) < np.interp(g["MAG"], table["mag"], table["far"]))
    beyond = {k: v[far] for k, v in g.items()} | {"Z": rng.choice(table["far_z"], far.sum())}
    own, donor = [], []
    slices = np.digitize(g["Z"], table["z"][1:-1])
    for k in range(len(table["z"]) - 1):
        i = np.flatnonzero(slices == k)
        i = i[np.argsort(g["MAG"][i])]
        nearest = np.searchsorted(g["MAG"][i], g["MAG"][i] + np.interp(g["MAG"][i], table["mag"], table["shift"][:, k]))
        keep = nearest < len(i)
        own.append(i[keep]), donor.append(i[nearest[keep]])
    own, donor = np.concatenate(own), np.concatenate(donor)
    out = {k: np.concatenate([v[donor if k in ("MAG", "RE", "Q", "N") else own], beyond[k]]) for k, v in g.items()}
    return out, np.concatenate([x[own], -x[far]]), np.concatenate([y[own], -y[far]])


def quarter_turns(x, y, e1, e2, flux, mag, z):
    """Galaxies as catalogued and turned by 90 degrees, each under sky noise and its negative."""
    group = friends_of_friends(x, y, 2.5, anchor=mag < R_ANCHOR)
    x90, y90 = quarter_turn(x, y, flux, group)
    columns = dict(X90=x90, Y90=y90, G1_90=-e1, G2_90=-e2)
    layers = {"0": (["X0", "Y0", "G1", "G2"], None), "90": (["X90", "Y90", "G1_90", "G2_90"], None)}
    return group, columns, layers, {arm: ([angle], sign) for arm, (angle, sign) in ARMS.items()}


def slices(x, y, e1, e2, flux, mag, z):
    """One redshift slice sheared at a time (`z0p`, `z0m`, ... `z5m`) and all of them (`allp`, `allm`)."""
    group = friends_of_friends(x, y, 4.0, anchor=mag < R_ANCHOR, z=z)
    columns = dict(SLICE=np.digitize(z, SLICES))
    layers, n = {}, range(N_SLICES)
    for name, g in (("p", SHEAR), ("m", -SHEAR)):
        moved = shear_in_groups(x, y, e1, e2, flux, group, g, g)
        columns |= {f"{k}_{name}": v for k, v in zip(("X", "Y", "G1", "G2"), moved)}
        layers |= {f"{s}{name}": ([f"X_{name}", f"Y_{name}", f"G1_{name}", f"G2_{name}"], s) for s in n}
    layers |= {f"{s}0": (["X0", "Y0", "G1", "G2"], s) for s in n}
    arms = {f"z{s}{name}": ([f"{t}{name if t == s else 0}" for t in n], 1) for s in n for name in "pm"}
    return group, columns, layers, arms | {f"all{name}": ([f"{t}{name}" for t in n], 1) for name in "pm"}


def shears(x, y, e1, e2, flux, mag, z):
    """Every galaxy sheared by +-0.025 in one component (`1p2z`, `1m2z`, `1z2p`, `1z2m`), each close group about its centre."""
    group = friends_of_friends(x, y, 4.0, anchor=mag < R_ANCHOR)
    columns, layers = {}, {}
    for arm, g in {"1p2z": (SHEAR, 0.0), "1m2z": (-SHEAR, 0.0), "1z2p": (0.0, SHEAR), "1z2m": (0.0, -SHEAR)}.items():
        names = [f"{k}_{arm}" for k in ("X", "Y", "G1", "G2")]
        columns |= dict(zip(names, shear_in_groups(x, y, e1, e2, flux, group, *g)))
        layers[arm] = (names, None)
    return group, columns, layers, {arm: ([arm], 1) for arm in layers}


def main(cfg, out, make_arms, counts=None):
    centre = np.mean(cfg["tile_centres"], 0)
    plane, patch = tangent_plane(*centre), tangent_plane(*cfg["patch_centre"])
    chips = [np.array(c) for c in cfg["exposure_corners"].values()]
    half = max(np.abs(plane.all_world2pix(c, 0)).max() for c in chips) + 0.05

    g = read_skills(cfg["skills"], cfg["patch_centre"], half)
    x, y = patch.all_world2pix(np.stack([g.pop("ra"), g.pop("dec")], 1), 0).T
    if counts:
        g, x, y = like_deep_counts(g, x, y, np.load(counts), np.random.default_rng([cfg["seed"], 2]))
    keep = near_exposures(plane, x, y, chips)
    g = {k: v[keep] for k, v in g.items()}
    x, y = x[keep] * 3600, y[keep] * 3600
    q = np.clip(g["Q"], 0.05, 1.0)
    e = (1 - q) / (1 + q)
    e1, e2 = e * np.cos(np.radians(2 * g["PA"])), e * np.sin(np.radians(2 * g["PA"]))
    group, columns, layers, arms = make_arms(x, y, e1, e2, 10 ** (-0.4 * (g["MAG"] - 30)), g["MAG"], g["Z"])
    size = np.bincount(group)[group]
    gal = dict(X0=x, Y0=y, MAG=g["MAG"], Z=g["Z"], HLR=g["RE"] * np.sqrt(q), N=np.clip(g["N"], 0.3, 6.2), G1=e1, G2=e2,
               GROUP_SIZE=size, SKILLS_INDEX=g["SKILLS_INDEX"]) | columns
    gal = {k: v.astype("i4" if v.dtype.kind == "i" else "f4") for k, v in gal.items()}

    rng = np.random.default_rng([cfg["seed"], 1])
    n = rng.poisson(cfg["star_density"] * (2 * half) ** 2)
    sx, sy = rng.uniform(-half, half, (2, n))
    on = near_exposures(plane, sx, sy, chips)
    pops = np.load(cfg["star_magnitudes"])  # r magnitudes of 10 deg^2 of each TRILEGAL field
    pop = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    np.savez(out, **{f"gal_{k}": v for k, v in gal.items()}, arms=json.dumps(dict(layers=layers, arms=arms)), centre=centre,
             star_X=(sx[on] * 3600).astype("f4"), star_Y=(sy[on] * 3600).astype("f4"), star_MAG=rng.choice(pops[pop], on.sum()))
    print(f"{len(x)} galaxies ({(size > 1).mean():.2f} in groups, largest {size.max()}); {on.sum()} stars from {pop}; arms {' '.join(arms)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("out")
    p.add_argument("--slices", action="store_true"), p.add_argument("--shears", action="store_true")
    p.add_argument("--counts", help="table of deep_counts.py")
    a = p.parse_args()
    main(json.load(open(a.block)), a.out, slices if a.slices else shears if a.shears else quarter_turns, a.counts)
