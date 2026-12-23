"""How many more galaxies deep fields have than SKiLLS, by r magnitude and redshift: the table of ``truth.py --counts``.

    deep_counts.py 'skills/skills*.feather' COSMOS2020_CLASSIC_R1_v2.2.fits 'candels/*.tsv' OUT.npz

Counts are per square degree in dust-corrected r, without stars or masked area: COSMOS2020 down to r = 24.5, where its
near-infrared detection starts to miss galaxies, and beyond it 3D-HST's catalogs of the CANDELS fields (VizieR
J/ApJS/214/24, one tab-separated file per field), whose r is F606W - 0.131 (F606W - F814W).
OUT holds ``mag``, ``z`` (redshift edges), ``shift`` (magnitude, redshift): what to add to a SKiLLS magnitude so that
as many galaxies of its slice lie between r = 22.5 and it as in the deep fields; ``far``: galaxies at z > 2.5 over
SKiLLS galaxies at 1.5 < z < 2.5; ``far_z``: a sample of their redshifts. Galaxies brighter than 22.5 stay as they are,
and beyond r = 26.5 the last values hold."""
import argparse
import glob

import numpy as np
import pyarrow.feather as feather
from astropy.io import fits
from scipy.spatial import cKDTree

MAG = np.arange(22.5, 26.51, 0.25)
COSMOS_LIMIT = 24.5
Z = np.array([0, 0.38, 0.55, 0.75, 1.2, 2.5, 99])
FAR_PARENTS = (1.5, 2.5)
R_EXTINCTION = 2.285  # HSC r, A / E(B-V)


def area(ra, dec, good, reach=20, n=2_000_000):
    """Square degrees nearest to a good object, and within ``reach`` arcsec of it."""
    scale = np.array([np.cos(np.radians(dec.mean())), 1])
    p = np.stack([ra, dec], 1) * scale
    lo, hi = p.min(0), p.max(0)
    r, i = cKDTree(p).query(np.random.default_rng(1).uniform(lo, hi, (n, 2)))
    return np.prod(hi - lo) * (good[i] & (r < reach / 3600)).mean()


def shifts(r, z, area, r_deep, z_deep, area_deep):
    """Magnitude shift per slice at MAG, and galaxies beyond z = 2.5 over their parents; ``area_deep`` is each galaxy's."""
    shift = []
    for lo, hi in zip(Z[:-2], Z[1:-1]):
        ours = np.sort(r[(r > MAG[0]) & (z >= lo) & (z < hi)])
        q = np.flatnonzero((r_deep > MAG[0]) & (z_deep >= lo) & (z_deep < hi))
        q = q[np.argsort(r_deep[q])]
        shift.append(np.interp(np.searchsorted(ours, MAG) / area, np.r_[0, np.cumsum(1 / area_deep[q])], np.r_[MAG[0], r_deep[q]]) - MAG)
    q, parents = z_deep > Z[-2], (z > FAR_PARENTS[0]) & (z < FAR_PARENTS[1])
    far = np.histogram(r_deep[q], MAG, weights=1 / area_deep[q])[0] / (np.histogram(r[parents], MAG)[0] / area)
    return np.array(shift).T, np.interp(MAG, MAG[:-1] + 0.125, far, left=0)


def read_cosmos(path):
    d = fits.open(path, memmap=True)[1].data
    c = {k: np.array(d[k]) for k in ("ALPHA_J2000", "DELTA_J2000", "FLAG_COMBINED", "lp_type", "lp_zBEST", "EBV_MW", "HSC_r_MAG_AUTO")}
    clean = c["FLAG_COMBINED"] == 0
    gal = clean & (c["lp_type"] != 1)
    r = c["HSC_r_MAG_AUTO"] - R_EXTINCTION * c["EBV_MW"]
    return r[gal], np.nan_to_num(c["lp_zBEST"][gal], nan=0.01), area(c["ALPHA_J2000"], c["DELTA_J2000"], clean)


def read_candels(path):
    lines = [x.rstrip("\n").split("\t") for x in open(path) if x.strip() and x[0] != "#"]
    names = ("RAJ2000", "DEJ2000", "F606W", "F814W", "S/G", "Use", "zpk")
    t = {k: np.array([x[lines[0].index(k)].strip() or "nan" for x in lines[3:]], float) for k in names}
    use = (t["Use"] == 1) & (t["F606W"] > 0) & (t["F814W"] > 0)
    gal = use & (t["S/G"] != 1)
    v, i = (25 - 2.5 * np.log10(t[k][gal]) for k in ("F606W", "F814W"))
    return v - 0.131 * (v - i), t["zpk"][gal], area(t["RAJ2000"], t["DEJ2000"], use, reach=8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("skills"), p.add_argument("cosmos"), p.add_argument("candels"), p.add_argument("out")
    a = p.parse_args()
    names = ["ra", "dec", "r_SDSS_apparent_corr", "zobs"]
    t = [feather.read_table(f, columns=names) for f in sorted(glob.glob(a.skills))]
    ra, dec, r, z = (np.concatenate([x[c].to_numpy() for x in t]) for c in names)
    some = r < 25
    ours = area(ra[some], dec[some], np.ones(some.sum(), bool))
    r_cosmos, z_cosmos, a_cosmos = read_cosmos(a.cosmos)
    fields = [read_candels(f) for f in sorted(glob.glob(a.candels))]
    a_candels = sum(f[2] for f in fields)
    r_deep, z_deep = np.concatenate([r_cosmos, *(f[0] for f in fields)]), np.concatenate([z_cosmos, *(f[1] for f in fields)])
    a_deep = np.repeat([a_cosmos, a_candels], [len(r_cosmos), len(r_deep) - len(r_cosmos)])
    k = (r_deep < COSMOS_LIMIT) == (a_deep == a_cosmos)
    shift, far = shifts(r, z, ours, r_deep[k], z_deep[k], a_deep[k])
    q = (z_cosmos > Z[-2]) & (r_cosmos > 23.5) & (r_cosmos < 25.5)
    np.savez(a.out, mag=MAG, z=Z[:-1], shift=shift, far=far, far_z=np.sort(np.random.default_rng(0).choice(z_cosmos[q], 2000, replace=False)))
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    print("square degrees: SKiLLS %.2f, COSMOS2020 %.3f, CANDELS %.3f" % (ours, a_cosmos, a_candels))
    print("magnitude, shift per redshift slice, share beyond z = 2.5\n", np.c_[MAG, shift, far])
