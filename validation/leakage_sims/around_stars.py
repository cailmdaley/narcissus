"""False rows and completeness around the stars of a drawn block, from ShapePipe's final catalogues.

    around_stars.py TRUTH.npz ARM STARS.npz CAT.hdf5 [CAT.hdf5 ...]

The catalogues are per-image-detection runs of one arm drawn in different ways, one per run, and share
their galaxies and noise. STARS.npz is the list of bright_stars.py. A row counts when its image detected
it with a good fit, S/N of 10 to 500, and a size of 0.4 to 9 PSF sizes. It is false when no true galaxy or
star of r < 25.5 lies within 1". Everything is averaged over the five metacalibrated images. It prints

- false rows at 2" to 4.5" from the truth file's stars, per star, and the same around random places;
- by distance from the bright stars, in units of the survey's mask radius: false rows per square arcmin,
  and the share of true galaxies of r = 20 to 24 with a row within 1".
"""
import argparse

import h5py
import numpy as np
from scipy.spatial import cKDTree
from shapepipe.modules.detection_package.native_detection import gaia_star_body_radius, gaia_star_halo_radius

from narcissus.images.five_band.truth import tangent_plane

IMAGES = ("NOSHEAR", "1M", "1P", "2M", "2P")
FAINT, NEAR = 25.5, 1.0  # r of the faintest object a row can belong to, arcsec
RATIOS = np.array([0, 0.5, 1, 1.5, 2, 3, 5])  # edges in mask radii
GROUPS = ((7, 10.8), (10.8, 13), (13, 15), (15, 17.5))  # G magnitudes; stars of the first also have a halo mask


def read(path, plane):
    """Positions of the counted rows of each image in the truth file's plane, and the catalogue's limits."""
    with h5py.File(path) as f:
        found = []
        f.visititems(lambda name, item: found.append(item) if isinstance(item, h5py.Dataset) and item.dtype.names else None)
        tables = [d[()] for d in found if "NGMIX_SLOT" in d.dtype.names]
    rows, tiles = [], []
    for t in tables:
        x, y = plane.all_world2pix(np.stack([t["XWIN_WORLD"], t["YWIN_WORLD"]], 1), 0).T * 3600
        tiles.append((x.min() + 10, x.max() - 10, y.min() + 10, y.max() - 10))
    for image in IMAGES:
        parts = []
        for t in tables:
            size = t[f"NGMIX_T_{image}"] / t[f"NGMIX_T_PSF_RECONV_{image}"]
            snr = t[f"NGMIX_SNR_{image}"]
            k = (t[f"NGMIX_DETECTED_{image}"] != 0) & (t[f"NGMIX_FLAGS_{image}"] == 0) & (snr > 10) & (snr < 500) & (size > 0.4) & (size < 9)
            parts.append(plane.all_world2pix(np.stack([t[f"NGMIX_RA_{image}"][k], t[f"NGMIX_DEC_{image}"][k]], 1), 0) * 3600)
        rows.append(np.concatenate(parts))
    return rows, tiles


def inside(xy, tiles):
    return np.any([(xy[:, 0] > a) & (xy[:, 0] < b) & (xy[:, 1] > c) & (xy[:, 1] < d) for a, b, c, d in tiles], 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("truth"), p.add_argument("arm"), p.add_argument("stars"), p.add_argument("catalogues", nargs="+")
    a = p.parse_args()
    t, b, rng = np.load(a.truth), np.load(a.stars), np.random.default_rng(0)
    plane = tangent_plane(*t["centre"])
    galaxies, mag = np.stack([t[f"gal_X_{a.arm}"], t[f"gal_Y_{a.arm}"]], 1).astype(float), t["gal_MAG"]
    stars, star_mag = np.stack([t["star_X"], t["star_Y"]], 1).astype(float), t["star_MAG"]
    bright = plane.all_world2pix(np.stack([b["star_ra"], b["star_dec"]], 1), 0) * 3600
    g = b["phot_g_mean_mag"]
    radius = np.maximum(gaia_star_body_radius(g), 1.0)
    true = cKDTree(np.concatenate([galaxies[mag < FAINT], stars[star_mag < FAINT], bright]))
    for path in a.catalogues:
        rows, tiles = read(path, plane)
        false = [cKDTree(r[true.query(r)[0] > NEAR]) for r in rows]
        print(f"\n{path}\n{np.mean([len(r) for r in rows]):.0f} rows per image, {100 * np.mean([f.n for f in false]) / np.mean([len(r) for r in rows]):.3f}% false")
        ring = lambda at: np.mean([[len(o) - len(i) for o, i in zip(f.query_ball_point(at, 4.5), f.query_ball_point(at, 2.0))] for f in false], 0)
        box = np.array(tiles)
        random = rng.uniform((box[:, 0].min(), box[:, 2].min()), (box[:, 1].max(), box[:, 3].max()), (100000, 2))
        random = random[inside(random, tiles) & (cKDTree(bright).query(random)[0] > 120)]
        n = ring(random)
        print("false rows at 2 to 4.5 arcsec, per place and image\n  random places     %.4f" % n.mean())
        for low, high in ((17.5, 18), (18, 19), (19, 20), (20, 21)):
            at = stars[(star_mag >= low) & (star_mag < high) & inside(stars, tiles)]
            at = at[cKDTree(bright).query(at)[0] > 60]
            n = ring(at)
            print(f"  r = {low} to {high}: {n.mean():.4f} +- {n.std() / max(len(n), 1) ** 0.5:.4f} ({len(n)} stars)")
        # nearest bright star in mask radii, for places, false rows and galaxies
        reach = 5 * radius.max()

        def ratio(xy):
            best, which = np.full(len(xy), np.inf), np.zeros(len(xy), int)
            tree = cKDTree(xy)
            for i, near in enumerate(tree.query_ball_point(bright, np.minimum(5 * radius, reach))):
                near = np.array(near, int)
                q = np.hypot(*(xy[near] - bright[i]).T) / radius[i]
                closer = q < best[near]
                best[near[closer]], which[near[closer]] = q[closer], i
            return best, which

        area = np.prod(box[:, 1::2] - box[:, ::2], 1).sum() / 3600  # arcmin^2, overlap of tiles included
        overlap = len(tiles) > 1 and inside(random, tiles[:1]) & inside(random, tiles[1:2])
        area *= 1 / (1 + np.mean(overlap))
        place = rng.uniform((box[:, 0].min(), box[:, 2].min()), (box[:, 1].max(), box[:, 3].max()), (400000, 2))
        place = place[inside(place, tiles)]
        k = (mag > 20) & (mag < 24) & inside(galaxies, tiles)
        found = np.mean([cKDTree(r).query(galaxies[k])[0] < NEAR for r in rows], 0)
        (pq, pi), (gq, gi), fs = ratio(place), ratio(galaxies[k]), [ratio(f.data) for f in false]
        for low, high in GROUPS:
            of = lambda i: (g[i] >= low) & (g[i] < high)
            print(f"G = {low} to {high}, mask radius {np.median(radius[(g >= low) & (g < high)]):.0f} arcsec: mask radii | arcmin^2 | false rows per arcmin^2 | galaxies | share with a row")
            for lo, hi in zip(RATIOS[:-1], RATIOS[1:]):
                bin_ = lambda q, i: (q >= lo) & (q < hi) & of(i)
                sky, count, m = bin_(pq, pi).mean() * area, np.mean([bin_(*f).sum() for f in fs]), bin_(gq, gi)
                print(f"  {lo:3.1f} to {hi:3.1f} | {sky:6.1f} | {count / max(sky, 1e-9):7.3f} +- {(count / 2) ** 0.5 / max(sky, 1e-9):.3f} | {m.sum():5d} | {found[m].mean() if m.any() else np.nan:.3f}")
        far, sky = gq >= 5, (pq >= 5).mean() * area
        print(f"  beyond 5 radii of all | {sky:6.1f} | {np.mean([(f[0] >= 5).sum() for f in fs]) / sky:7.3f} | {far.sum():5d} | {found[far].mean():.3f}")
        halo = cKDTree(place).query_ball_point(bright[g <= 10.8], gaia_star_halo_radius(g[g <= 10.8]))
        print(f"inside the star masks: bodies {100 * (pq < 1).mean():.1f}% of the sky, halos {100 * len(set(sum(halo, []))) / len(place):.1f}%")


if __name__ == "__main__":
    main()
