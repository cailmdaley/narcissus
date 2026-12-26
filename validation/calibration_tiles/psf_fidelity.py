"""ShapePipe's fitted PSF against the drawn one, at galaxy positions in every r exposure of a pair.

    psf_fidelity.py SET PAIR RUN_DIR [--per-chip 40]          (in the ShapePipe image, inside a Slurm job)

RUN_DIR is a run whose final_cat has the per-exposure PSF columns (HSM_T_PSF_n, HSM_G1_PSF_n, HSM_G2_PSF_n, EXP_ID_n,
CCD_n). For up to PER_CHIP galaxies on each chip of each exposure (shear 1p2z), the drawn PSF is SET/images/PAIR/truepsf
(the PSFEx model and its error draw, as draw.py draws stars, without the chromatic term) rendered at the galaxy's pixel,
and measured as ShapePipe measures its model: HSM adaptive moments in sky coordinates, T = 2 sigma^2. Prints, per
exposure, the drawn FWHM and the median of T_fitted / T_drawn - 1, g1_fitted - g1_drawn and g2_fitted - g2_drawn, with
their errors."""
import argparse
import glob
import sys
from pathlib import Path

import galsim
import h5py
import numpy as np
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).parents[1] / "leakage_sims"))
from block import K, chip_header  # noqa: E402
from narcissus.images.chip import ChipDrawer  # noqa: E402
from narcissus.images.psf.star_residuals import interp_grid  # noqa: E402


def drawn_moments(exp, ccd, x, y, truepsf):
    """HSM g1, g2 and T [arcsec^2] of the drawn PSF at 1-based pixels x, y of one chip."""
    from shapepipe.modules.psfex_interp_package.psfex_interp import compute_psf_shapes_batch, local_wcs_list

    header = chip_header(np.load(f"{K}/kit/exp/{exp}.npz")["heads"][ccd + 1])
    drawer = ChipDrawer(header, truepsf["basis"][ccd], truepsf["frame"][ccd])
    gwcs = galsim.GSFitsWCS(header=header)
    out = np.full((len(x), 3), np.nan)
    stamps = drawer.stamps(x, y, np.ones(len(x)), np.zeros(len(x), int), distortion=interp_grid(truepsf["grids"][ccd], x, y))
    keep = [(i, np.asarray(light, float)) for i, _, light in stamps if light.shape == (65, 65)]
    if not keep:
        return out
    idx = np.array([i for i, _ in keep], int)
    batch = np.stack([light for _, light in keep])
    res = compute_psf_shapes_batch(batch, local_wcs_list(gwcs, np.column_stack([x[idx], y[idx]])))
    ok = res[:, 3] == 0
    out[idx[ok]] = np.column_stack([res[ok, 0], res[ok, 1], 2 * res[ok, 2] ** 2])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("pair"), p.add_argument("run", type=Path)
    p.add_argument("--per-chip", type=int, default=40)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for path in sorted(glob.glob(f"{a.run}/out/{a.pair}_*_1p2z/products/tiles/*/*/final_cat-*.hdf5")):
        with h5py.File(path) as f:
            gal = (f["NGMIX_DETECTED_NOSHEAR"][:] == 1) & (f["STAR_FLAG"][:] == 0) & (f["MASK_NATIVE"][:] == 0)
            n = sum(k.startswith("EXP_ID_") for k in f)
            c = {k: f[k][:][gal] for k in ("XWIN_WORLD", "YWIN_WORLD")}
            for i in range(1, n + 1):
                c |= {f"{k}_{i}": f[f"{k}_{i}"][:][gal] for k in ("EXP_ID", "CCD", "HSM_T_PSF", "HSM_G1_PSF", "HSM_G2_PSF", "HSM_FLAG_PSF")}
        for i in range(1, n + 1):
            ok = (c[f"EXP_ID_{i}"] > 0) & (c[f"HSM_FLAG_PSF_{i}"] == 0)
            rows.append(np.stack([c["XWIN_WORLD"][ok], c["YWIN_WORLD"][ok], c[f"EXP_ID_{i}"][ok], c[f"CCD_{i}"][ok],
                                  c[f"HSM_G1_PSF_{i}"][ok], c[f"HSM_G2_PSF_{i}"][ok], c[f"HSM_T_PSF_{i}"][ok]], 1))
    rows = np.concatenate(rows)
    print(f"{a.set.name} pair {a.pair}, fitted PSF from {a.run}")
    print(f"{'exposure':>9s} {'FWHM':>6s} {'galaxies':>8s} {'T fit/drawn - 1':>17s} {'g1 fit - drawn':>17s} {'g2 fit - drawn':>17s}")
    for exp in np.unique(rows[:, 2]).astype(int):
        truepsf = dict(np.load(a.set / "images" / a.pair / "truepsf" / f"{exp}.npz"))
        fit, drawn = [], []
        for ccd in np.unique(rows[rows[:, 2] == exp, 3]).astype(int):
            r = rows[(rows[:, 2] == exp) & (rows[:, 3] == ccd)]
            r = r[rng.permutation(len(r))[: a.per_chip]]
            header = chip_header(np.load(f"{K}/kit/exp/{exp}.npz")["heads"][ccd + 1])
            x, y = WCS(header).all_world2pix(r[:, 0], r[:, 1], 1)
            on = (x > 33) & (x < header["NAXIS1"] - 33) & (y > 33) & (y < header["NAXIS2"] - 33)
            if not on.any():
                continue
            fit.append(r[on, 4:7]), drawn.append(drawn_moments(str(exp), ccd, x[on], y[on], truepsf))
        fit, drawn = np.concatenate(fit), np.concatenate(drawn)
        ok = np.isfinite(drawn).all(1)
        dT, dg = fit[ok, 2] / drawn[ok, 2] - 1, fit[ok, :2] - drawn[ok, :2]
        e = lambda v: np.std(v) / np.sqrt(len(v))
        print(f"{exp:>9d} {2.3548 * np.sqrt(np.median(drawn[ok, 2]) / 2):6.3f} {ok.sum():8d} "
              f"{np.median(dT):+8.4f} +- {e(dT):.4f} {np.mean(dg[:, 0]):+8.4f} +- {e(dg[:, 0]):.4f} {np.mean(dg[:, 1]):+8.4f} +- {e(dg[:, 1]):.4f}")
