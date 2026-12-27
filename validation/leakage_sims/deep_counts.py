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
COSMOS_BANDS = ("cfht_megacam-u", "hsc2017-g", "hsc2017-r", "hsc2017-i", "hsc2017-z")
UNIONS_R, UNIONS_I = "cfht_megacam-r", "panstarrs-i"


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


# @sc [decision:images_and_psf.five_band_galaxy_colors]
def unions_r_and_i(mags, z):
    """CFIS r and Pan-STARRS i of galaxies with dust-corrected ``mags`` in COSMOS_BANDS (galaxy, band) at redshift ``z``.

    Each galaxy is fitted at its redshift by a non-negative sum of the five kcorrect templates, with equal weight for each band.
    The fit gives r minus HSC r and i minus HSC i, which are added to the measured magnitudes. The 4000 Angstrom break
    passes these filters at z = 0.4 to 1, where a red galaxy's r - i is up to 0.12 mag redder than between two wavelengths on a straight line.
    Not finite where no template has light in r or i. Also returns measured minus fitted magnitudes, relative to HSC r.
    """
    from narcissus.galaxies.population import sed_tables
    from scipy.optimize import nnls

    tables = sed_tables((*COSMOS_BANDS, UNIONS_R, UNIONS_I), dz=0.01)
    flux = 10 ** (-0.4 * (mags - mags[:, 2:3]))
    templates = np.asarray(tables.galaxy, float)[:, np.clip(np.searchsorted(np.asarray(tables.z), z), 0, len(tables.z) - 1)]
    fit = np.empty((len(mags), 7))
    for k, f in enumerate(flux):
        fit[k] = nnls((templates[:, k, :5] / f).T, np.ones(5))[0] @ templates[:, k]
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = -2.5 * np.log10(fit)
        return mags[:, 2] + fit[:, 5] - fit[:, 2], mags[:, 3] + fit[:, 6] - fit[:, 3], mags - mags[:, 2:3] - fit[:, :5]


def r_moments(r, ur, gr, ri, rz, frostz_bundle=None, n_workers=4):
    """Noiseless MegaCam r ``(b_ln, v_dcr_45)`` of galaxies with these UNIONS colors, by ``frostz`` or a power law in g - i."""
    if frostz_bundle:
        from shapepipe.modules.frostz_package.frostz import load_bundle

        mags = np.column_stack([r + ur, r + gr, r, r - ri, r - rz])
        flux = 10.0 ** (0.4 * (23.9 - mags))
        none = np.zeros((len(r), 1))
        used = np.column_stack([np.ones((len(r), 5), bool), none.astype(bool)])
        res = load_bundle(frostz_bundle).fit(np.hstack([flux, none]), np.hstack([flux * 0.02, none]), used, r, n_workers=n_workers, backend="numba")
        return np.asarray(res["B_LN"], np.float32), np.asarray(res["V_DCR"], np.float32)
    from shapepipe.modules.jax_psf_package.chromatic import spectral_moments_from_powerlaw_gi

    sm = spectral_moments_from_powerlaw_gi(gr + ri)
    return np.asarray(sm["b_ln"], np.float32), np.asarray(sm["v_dcr_45"], np.float32)


def read_cosmos_colors(farmer_path, frostz_bundle=None, n_workers=4):
    """Five-band UNIONS colors and MegaCam r spectral moments from COSMOS2020 FARMER.

    Transforms dust-corrected COSMOS2020 ``(CFHT_u, HSC_g, HSC_r, HSC_i, HSC_z)`` onto UNIONS
    ``(CFIS_u, HSC_g, CFIS_r, PS1_i, HSC_z)`` (`unions_r_and_i`) and evaluates each galaxy's noiseless MegaCam r-band
    ``(b_ln, v_dcr_45)`` with ``frostz`` when a bundle is given (or power-law color moments otherwise).
    """
    d = fits.open(farmer_path, memmap=True)[1].data
    flag, lpt, ebv, z = (np.array(d[k]) for k in ("FLAG_COMBINED", "lp_type", "EBV_MW", "lp_zBEST"))
    m = {b: np.array(d[f"{b}_MAG"], dtype=np.float64) - a * ebv for b, a in COSMOS_EXTINCTION.items()}
    ok = (flag == 0) & (lpt != 1) & np.isfinite(z) & (z > 0.005) & (z < 6.0)
    for b in COSMOS_EXTINCTION:
        ok &= np.isfinite(m[b]) & (m[b] > 10.0) & (m[b] < 35.0)
    u, g, _, _, zb = hsc = np.stack([m[b][ok] for b in COSMOS_EXTINCTION])
    r, i, _ = unions_r_and_i(hsc.T, z[ok])
    zz = z[ok]
    ur, gr, ri, rz = u - r, g - r, r - i, r - zb
    keep = (
        np.isfinite(r) & np.isfinite(i)
        & (r > 16.0) & (r < 26.5)
        & (ur > -1.0) & (ur < 5.5)
        & (gr > -0.5) & (gr < 3.5)
        & (ri > -0.5) & (ri < 2.5)
        & (rz > -0.5) & (rz < 3.5)
    )
    r, zz, ur, gr, ri, rz = (arr[keep] for arr in (r, zz, ur, gr, ri, rz))
    b_ln, v_dcr = r_moments(r, ur, gr, ri, rz, frostz_bundle, n_workers)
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
