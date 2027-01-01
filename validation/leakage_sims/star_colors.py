"""Add the colors of real stars to the table of `deep_counts.py`.

    star_colors.py TABLE.npz OUT.npz 'RUN/*/products/tiles/*/*/final_cat-*.hdf5'

Stars are ShapePipe's (``STAR_FLAG``, which needs Gaia and ends at r = 22), outside the star masks, with a size of zero in the
shape fit and a flux in all five bands. Reads star-weighted aperture fluxes (``FLUX_SW_*``, falling back to ``FLUX_*``) so bright
stars carry no brighter-fatter color slope, restores observed magnitudes behind each star's SFD extinction, and records
``star_ebv`` and ``star_locus_external_tie=True`` for ``gaia_zp``-calibrated catalogs.
"""
import glob
import sys

import h5py
import numpy as np

BANDS = "ugriz"
EXT_COEFF_R = 2.285


def stars(path):
    with h5py.File(path) as f:
        use_sw = all(f"FLUX_SW_{b}" in f for b in BANDS)
        flux_prefix = "FLUX_SW" if use_sw else "FLUX"
        c = {
            k: f[k][:]
            for k in (
                "STAR_FLAG",
                "MASK_NATIVE",
                "NGMIX_DETECTED_NOSHEAR",
                "NGMIX_T_NOSHEAR",
                "NGMIX_T_PSF_RECONV_NOSHEAR",
                *(f"{flux_prefix}_{b}" for b in BANDS),
                *(f"EXTINCTION_{b}" for b in BANDS),
            )
        }
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.stack([23.9 - 2.5 * np.log10(c[f"{flux_prefix}_{b}"]) + c[f"EXTINCTION_{b}"] for b in BANDS])
        ebv = c["EXTINCTION_r"] / EXT_COEFF_R
        point = np.abs(c["NGMIX_T_NOSHEAR"] / c["NGMIX_T_PSF_RECONV_NOSHEAR"]) < 0.15
    keep = (c["STAR_FLAG"] == 1) & (c["MASK_NATIVE"] == 0) & (c["NGMIX_DETECTED_NOSHEAR"] == 1) & point & np.isfinite(m).all(0) & np.isfinite(ebv)
    return m[:, keep], ebv[keep]


if __name__ == "__main__":
    table, out, pattern = sys.argv[1:]
    found = [stars(p) for p in sorted(glob.glob(pattern))]
    m = np.concatenate([x[0] for x in found], 1)
    ebv = np.concatenate([x[1] for x in found])
    order = np.argsort(m[2])
    u, g, r, i, z = m[:, order]
    ebv = ebv[order]
    np.savez(
        out,
        **np.load(table),
        star_r=r.astype("f4"),
        star_ebv=ebv.astype("f4"),
        star_locus_external_tie=np.array(True),
        **{f"star_{k}": v.astype("f4") for k, v in dict(ur=u - r, gr=g - r, ri=r - i, rz=r - z).items()},
    )
    print(f"{len(r)} stars of {sum(x[0].shape[1] > 0 for x in found)} tiles, r = {r[0]:.1f} to {r[-1]:.1f}, med E(B-V) = {np.median(ebv):.4f}")
    for lo, hi in ((17.5, 19), (19, 20), (20, 21), (21, 22)):
        q = (r > lo) & (r < hi)
        print(f"r = {lo} to {hi}: {q.sum()} stars, r - i at 10, 25, 50, 75, 90%: {np.round(np.percentile((r - i)[q], (10, 25, 50, 75, 90)), 2)}")
