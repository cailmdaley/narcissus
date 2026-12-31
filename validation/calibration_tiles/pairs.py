"""Choose the pairs of neighboring tiles that calibrate the shear bias of the survey, as a sample of the survey.

    pairs.py OUT --tiles all_tiles.txt --exposures tile_exposures.txt.gz --seeing cfis.r.sum --dust sfd_ebv.fits \
        --gaia gaia_dr3_unions.h5 [--draws 2000]

A pair is two tiles side by side (x.yyy and x+1.yyy) that the survey has in the same bands, z from either telescope
counting once where Subaru's is there. It is drawn from its own place on the sky: its *r* exposures with their PSF
models, its coadds' depth and PSF, its dust and its stars. So the pairs hold the survey's conditions in the right shares
if they are a fair sample of it.

Each set of bands gets its share of the pairs (`SHARES`). Within it the pairs are laid along the sky (HEALPix, nested),
cut into as many equal stretches as pairs are wanted, and one is taken from each stretch. Of ``--draws`` such samples the
one is kept whose tiles follow the survey's most closely (sum over `FACTS` of the Kolmogorov-Smirnov distances, in
all tiles and within the two large sets of bands).

Writes OUT/pairs.yaml (``pairs:`` of `sp_validation.image_sims.stage`), OUT/tiles.txt (the tile list of the ShapePipe
run that fits the exposures' PSFs), and OUT/pairs.csv, and prints how the sample compares with the survey.
"""
import argparse
import csv
import gzip
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
from astropy.coordinates import SkyCoord

SHARES = {"g and Subaru z": 64, "g and Pan-STARRS z": 25, "u and r alone": 8, "other sets without g": 2, "g without z": 1}
FACTS = ("dec", "ebv", "seeing", "stars", "exposures")


def kind(bands):
    """Which of `SHARES` a set of bands belongs to."""
    if "g" in bands:
        return "g and Subaru z" if "z" in bands else "g and Pan-STARRS z" if "z2" in bands else "g without z"
    return "u and r alone" if bands == {"u", "r"} else "other sets without g"


def survey_tiles(a):
    """Every tile of the survey with its bands, exposures, place, and conditions."""
    rows = [line.split() for line in open(a.tiles) if line.strip() and line[0] != "#"]
    tile = np.array([r[0] for r in rows])
    x, y = np.array([t.split(".") for t in tile]).astype(int).T
    dec = y / 2 - 90
    ra = x / 2 / np.cos(np.radians(dec))
    galactic = SkyCoord(ra, dec, unit="deg").galactic
    dust = hp.read_map(a.dust, nest=True)
    with h5py.File(a.gaia) as f:
        bright = f["phot_g_mean_mag"][:] < 20
        g_ra, g_dec = f["ra"][:][bright].astype(float), f["dec"][:][bright].astype(float)
    g_y = np.rint((g_dec + 90) * 2).astype(int)
    g_x = np.rint(g_ra * 2 * np.cos(np.radians(g_y / 2 - 90))).astype(int)
    count = dict(zip(*np.unique(1000 * g_y + g_x, return_counts=True)))
    of = {k: e for k, *e in (line.split() for line in gzip.open(a.exposures, "rt"))}
    iq = {p[0]: float(p[5]) for p in (line.split() for line in open(a.seeing).read().splitlines()[1:])}
    bands = [set(r[1].split(",")) for r in rows]
    return {
        "tile": tile,
        "bands": np.array([r[1] for r in rows]),
        "kind": np.array([kind(b) for b in bands]),
        "place": hp.ang2pix(2**10, ra, dec, nest=True, lonlat=True),
        "dec": dec,
        "ebv": dust[hp.ang2pix(hp.npix2nside(len(dust)), galactic.l.deg, galactic.b.deg, nest=True, lonlat=True)],
        "seeing": np.array([np.median([iq[e] for e in of[t] if e in iq]) for t in tile]),
        "stars": np.array([4.0 * count.get(1000 * j + i, 0) for i, j in zip(x, y)]),  # G < 20, per square degree
        "exposures": np.array([len(of[t]) for t in tile]),
    }


def distance(sample, whole):
    """Kolmogorov-Smirnov distance of a sample from the sorted values of the whole."""
    s = np.sort(sample)
    at = np.arange(len(s) + 1) / len(s)
    return max(np.abs(np.searchsorted(whole, s, "right") / len(whole) - at[1:]).max(), np.abs(np.searchsorted(whole, s, "left") / len(whole) - at[:-1]).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    for name in ("tiles", "exposures", "seeing", "dust", "gaia"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    t = survey_tiles(a)
    row = {name: i for i, name in enumerate(t["tile"])}
    right = np.array([row.get(f"{int(n[:3]) + 1:03d}{n[3:]}", -1) for n in t["tile"]])
    seen = np.array([b.replace("z,z2", "z") for b in t["bands"]])
    left = np.flatnonzero((right >= 0) & (seen == seen[right]))
    pools = {k: (p := left[t["kind"][left] == k])[np.argsort(t["place"][p], kind="stable")] for k in SHARES}

    groups = [np.ones(len(t["tile"]), bool)] + [t["kind"] == k for k in list(SHARES)[:2]]
    whole = [{f: np.sort(t[f][g]) for f in FACTS} for g in groups]

    def draw(seed):
        rng = np.random.default_rng(seed)
        return np.concatenate([p[((np.arange(SHARES[k]) + rng.random(SHARES[k])) * len(p) / SHARES[k]).astype(int)] for k, p in pools.items()])

    def score(first):
        both = np.concatenate([first, right[first]])
        return sum(distance(t[f][both[g[both]]], w[f]) for g, w in zip(groups, whole) for f in FACTS)

    ok = [s for s in range(a.draws) if len(np.unique(np.concatenate([draw(s), right[draw(s)]]))) == 2 * sum(SHARES.values())]
    first = draw(min(ok, key=lambda s: score(draw(s))))
    first = first[np.random.default_rng(1).permutation(len(first))]  # any part of the list is a sample too

    a.out.mkdir(parents=True, exist_ok=True)
    pairs = {f"{n:03d}": (i, right[i]) for n, i in enumerate(first)}
    names = {p: [str(t["tile"][i]) for i in both] for p, both in pairs.items()}
    (a.out / "pairs.yaml").write_text("pairs:\n" + "".join(f'  "{p}": ["{l}", "{r}"]\n' for p, (l, r) in names.items()))
    (a.out / "tiles.txt").write_text("".join(f"{t['tile'][i]} {t['bands'][i]}\n" for both in pairs.values() for i in both))
    with open(a.out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "tiles", "bands", *FACTS])
        for p, both in pairs.items():
            w.writerow([p, " ".join(names[p]), t["bands"][both[0]], *(round(float(np.mean(t[k][list(both)])), 4) for k in FACTS)])

    chosen = np.array(list(pairs.values())).ravel()
    for name, g in zip(("all", *list(SHARES)[:2]), groups):
        for k in FACTS:
            show = lambda v: " ".join(f"{q:9.3f}" for q in np.percentile(v, [5, 25, 50, 75, 95]))
            print(f"{name:20s} {k:10s} survey {show(t[k][g])}   pairs {show(t[k][chosen[g[chosen]]])}")


if __name__ == "__main__":
    main()
