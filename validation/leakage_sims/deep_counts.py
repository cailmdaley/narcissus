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
# @sc [decision:images_and_psf.five_band_galaxy_colors]
# Official COSMOS2020 R1_v2.2 Milky Way A_lambda / EBV_MW (COSMOS2020_prepare_apertures.txt;
# EBV_MW already carries the 0.86 Schlafly & Finkbeiner 2011 recalibration of SFD98).
COSMOS_EXTINCTION = {"CFHT_u": 4.807, "HSC_g": 3.690, "HSC_r": 2.715, "HSC_i": 2.000, "HSC_z": 1.515}
# @sc [decision:images_and_psf.five_band_galaxy_colors]
# Effective wavelengths [nm] for log-lambda linear passband shifts from HSC to UNIONS.
HSC_R_NM = 617.0
# @sc [decision:images_and_psf.five_band_galaxy_colors]
CFIS_R_NM = 640.0
# @sc [decision:images_and_psf.five_band_galaxy_colors]
HSC_I_NM = 770.0
# @sc [decision:images_and_psf.five_band_galaxy_colors]
PS1_I_NM = 752.0
_CR_HSC_TO_CFIS = np.log(CFIS_R_NM / HSC_R_NM) / np.log(HSC_I_NM / HSC_R_NM)
_CI_HSC_TO_PS1 = np.log(HSC_I_NM / PS1_I_NM) / np.log(HSC_I_NM / HSC_R_NM)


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
    r = c["HSC_r_MAG_AUTO"] - COSMOS_EXTINCTION["HSC_r"] * c["EBV_MW"]
    return r[gal], np.nan_to_num(c["lp_zBEST"][gal], nan=0.01), area(c["ALPHA_J2000"], c["DELTA_J2000"], clean)


def read_candels(path):
    lines = [x.rstrip("\n").split("\t") for x in open(path) if x.strip() and x[0] != "#"]
    names = ("RAJ2000", "DEJ2000", "F606W", "F814W", "S/G", "Use", "zpk")
    t = {k: np.array([x[lines[0].index(k)].strip() or "nan" for x in lines[3:]], float) for k in names}
    use = (t["Use"] == 1) & (t["F606W"] > 0) & (t["F814W"] > 0)
    gal = use & (t["S/G"] != 1)
    v, i = (25 - 2.5 * np.log10(t[k][gal]) for k in ("F606W", "F814W"))
    return v - 0.131 * (v - i), t["zpk"][gal], area(t["RAJ2000"], t["DEJ2000"], use, reach=8)


def read_cosmos_colors(farmer_path, frostz_bundle=None, n_workers=4):
    """Five-band UNIONS colors and MegaCam r spectral moments from COSMOS2020 FARMER.

    Transforms dust-corrected COSMOS2020 ``(CFHT_u, HSC_g, HSC_r, HSC_i, HSC_z)`` onto UNIONS
    ``(CFIS_u, HSC_g, CFIS_r, PS1_i, HSC_z)`` and evaluates each galaxy's noiseless MegaCam r-band
    ``(b_ln, v_dcr_45)`` with ``frostz`` when a bundle is given (or power-law color moments otherwise).
    """
    d = fits.open(farmer_path, memmap=True)[1].data
    flag, lpt, ebv, z = (np.array(d[k]) for k in ("FLAG_COMBINED", "lp_type", "EBV_MW", "lp_zBEST"))
    m = {b: np.array(d[f"{b}_MAG"], dtype=np.float64) - a * ebv for b, a in COSMOS_EXTINCTION.items()}
    ok = (flag == 0) & (lpt != 1) & np.isfinite(z) & (z > 0.005) & (z < 6.0)
    for b in COSMOS_EXTINCTION:
        ok &= np.isfinite(m[b]) & (m[b] > 10.0) & (m[b] < 35.0)
    ri_hsc = np.clip(m["HSC_r"][ok] - m["HSC_i"][ok], -0.5, 2.5)
    u = m["CFHT_u"][ok]
    g = m["HSC_g"][ok]
    r = m["HSC_r"][ok] - _CR_HSC_TO_CFIS * ri_hsc
    i = m["HSC_i"][ok] + _CI_HSC_TO_PS1 * ri_hsc
    zb = m["HSC_z"][ok]
    zz = z[ok]
    ur, gr, ri, rz = u - r, g - r, r - i, r - zb
    keep = (
        (r > 16.0) & (r < 26.5)
        & (ur > -1.0) & (ur < 5.5)
        & (gr > -0.5) & (gr < 3.5)
        & (ri > -0.5) & (ri < 2.5)
        & (rz > -0.5) & (rz < 3.5)
    )
    r, zz, ur, gr, ri, rz = (arr[keep] for arr in (r, zz, ur, gr, ri, rz))
    if frostz_bundle:
        from shapepipe.modules.frostz_package.frostz import load_bundle

        fz = load_bundle(frostz_bundle)
        mags = np.column_stack([r + ur, r + gr, r, r - ri, r - rz])
        flux = 10.0 ** (0.4 * (23.9 - mags))
        f6 = np.column_stack([flux, np.zeros(len(r))])
        fe6 = np.column_stack([flux * 0.02, np.zeros(len(r))])
        ok6 = np.column_stack([np.ones((len(r), 5), bool), np.zeros(len(r), bool)])
        res = fz.fit(f6, fe6, ok6, r, n_workers=n_workers, backend="numba")
        b_ln = np.asarray(res["B_LN"], dtype=np.float32)
        v_dcr = np.asarray(res["V_DCR"], dtype=np.float32)
    else:
        from shapepipe.modules.jax_psf_package.chromatic import spectral_moments_from_powerlaw_gi

        sm = spectral_moments_from_powerlaw_gi(gr + ri)
        b_ln = np.asarray(sm["b_ln"], dtype=np.float32)
        v_dcr = np.asarray(sm["v_dcr_45"], dtype=np.float32)
    return dict(
        col_r=r.astype("f4"), col_z=zz.astype("f4"),
        col_ur=ur.astype("f4"), col_gr=gr.astype("f4"), col_ri=ri.astype("f4"), col_rz=rz.astype("f4"),
        col_bln=b_ln, col_vdcr=v_dcr,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("skills"), p.add_argument("cosmos"), p.add_argument("candels"), p.add_argument("out")
    p.add_argument("--farmer", help="COSMOS2020 FARMER FITS catalogue, to add five-band UNIONS colors")
    p.add_argument("--frostz-bundle", help="frostz bundle .npz, to compute noiseless galaxy (b_ln, V_DCR)")
    p.add_argument("-j", type=int, default=4, help="worker threads for frostz")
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
    extra = read_cosmos_colors(a.farmer, a.frostz_bundle, n_workers=a.j) if a.farmer else {}
    np.savez(a.out, mag=MAG, z=Z[:-1], shift=shift, far=far,
             far_z=np.sort(np.random.default_rng(0).choice(z_cosmos[q], 2000, replace=False)), **extra)
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    print("square degrees: SKiLLS %.2f, COSMOS2020 %.3f, CANDELS %.3f" % (ours, a_cosmos, a_candels))
    if extra:
        print(f"added {len(extra['col_r'])} COSMOS2020 FARMER color templates")
    print("magnitude, shift per redshift slice, share beyond z = 2.5\n", np.c_[MAG, shift, far])
