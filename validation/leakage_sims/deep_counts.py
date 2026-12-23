"""How many more galaxies a deep field has than SKiLLS, by r magnitude and redshift: the table of ``truth.py --counts``.

    deep_counts.py 'skills/skills*.feather' COSMOS2020_CLASSIC_R1_v2.2.fits OUT.npz

Counts per square degree in dust-corrected r, over the unmasked area of COSMOS2020 without its stars.
OUT holds ``mag``, ``z`` (redshift edges), ``shift`` (magnitude, redshift): what to add to a SKiLLS magnitude so that
as many galaxies of its slice lie between r = 22.5 and it as in the deep field; ``far``: galaxies at z > 2.5 over
SKiLLS galaxies at 1.5 < z < 2.5; ``far_z``: a sample of their redshifts. Galaxies brighter than 22.5 stay as they are,
and beyond r = 26, where COSMOS2020 is incomplete, the last values hold."""
import argparse
import glob

import numpy as np
import pyarrow.feather as feather
from astropy.io import fits
from scipy.spatial import cKDTree

MAG = np.arange(22.5, 26.01, 0.25)
Z = np.array([0, 0.38, 0.55, 0.75, 1.2, 2.5, 99])
FAR_PARENTS = (1.5, 2.5)
R_EXTINCTION = 2.285  # HSC r, A / E(B-V)


def area(ra, dec, good, n=2_000_000):
    """Square degrees nearest to a good object, and within 20 arcsec of it."""
    scale = np.array([np.cos(np.radians(dec.mean())), 1])
    p = np.stack([ra, dec], 1) * scale
    lo, hi = p.min(0), p.max(0)
    r, i = cKDTree(p).query(np.random.default_rng(1).uniform(lo, hi, (n, 2)))
    return np.prod(hi - lo) * (good[i] & (r < 20 / 3600)).mean()


def shifts(r, z, area, r_deep, z_deep, area_deep):
    """Magnitude shift per slice at MAG, and galaxies beyond z = 2.5 over their parents."""
    shift = []
    for lo, hi in zip(Z[:-2], Z[1:-1]):
        ours, deep = (np.sort(m[(m > MAG[0]) & (q >= lo) & (q < hi)]) for m, q in ((r, z), (r_deep, z_deep)))
        rank = np.searchsorted(ours, MAG) / area * area_deep
        shift.append(np.interp(rank, np.arange(len(deep) + 1), np.r_[MAG[0], deep]) - MAG)
    count = lambda m, a: np.histogram(m, MAG)[0] / a
    parents = (z > FAR_PARENTS[0]) & (z < FAR_PARENTS[1])
    far = count(r_deep[z_deep > Z[-2]], area_deep) / count(r[parents], area)
    return np.array(shift).T, np.interp(MAG, MAG[:-1] + 0.125, far, left=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("skills"), p.add_argument("cosmos"), p.add_argument("out")
    a = p.parse_args()
    names = ["ra", "dec", "r_SDSS_apparent_corr", "zobs"]
    t = [feather.read_table(f, columns=names) for f in sorted(glob.glob(a.skills))]
    ra, dec, r, z = (np.concatenate([x[c].to_numpy() for x in t]) for c in names)
    d = fits.open(a.cosmos, memmap=True)[1].data
    c = {k: np.array(d[k]) for k in ("ALPHA_J2000", "DELTA_J2000", "FLAG_COMBINED", "lp_type", "lp_zBEST", "EBV_MW", "HSC_r_MAG_AUTO")}
    clean = c["FLAG_COMBINED"] == 0
    gal = clean & (c["lp_type"] != 1)
    r_deep, z_deep = (c["HSC_r_MAG_AUTO"] - R_EXTINCTION * c["EBV_MW"])[gal], np.nan_to_num(c["lp_zBEST"][gal], nan=0.01)
    some = r < 25
    areas = area(ra[some], dec[some], np.ones(some.sum(), bool)), area(c["ALPHA_J2000"], c["DELTA_J2000"], clean)
    shift, far = shifts(r, z, areas[0], r_deep, z_deep, areas[1])
    q = (z_deep > Z[-2]) & (r_deep > 23.5) & (r_deep < 25.5)
    np.savez(a.out, mag=MAG, z=Z[:-1], shift=shift, far=far, far_z=np.sort(np.random.default_rng(0).choice(z_deep[q], 2000, replace=False)))
    np.set_printoptions(precision=2, suppress=True)
    print("square degrees", areas, "\n", np.c_[MAG, shift, far])
