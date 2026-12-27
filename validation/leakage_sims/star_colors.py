"""Add the colors of real stars to the table of `deep_counts.py`.

    star_colors.py TABLE.npz OUT.npz 'RUN/*/products/tiles/*/*/final_cat-*.hdf5'

Stars are ShapePipe's (``STAR_FLAG``, which needs Gaia and ends at r = 22), outside the star masks, with a size of zero in the
shape fit and a flux in all five bands. Colors are as observed, behind the Milky Way's dust, because the drawing puts no dust on
its stars. OUT is TABLE with ``star_r`` (sorted) and ``star_ur``, ``star_gr``, ``star_ri``, ``star_rz``."""
import glob
import sys

import h5py
import numpy as np

BANDS = "ugriz"


def stars(path):
    with h5py.File(path) as f:
        c = {k: f[k][:] for k in ("STAR_FLAG", "MASK_NATIVE", "NGMIX_DETECTED_NOSHEAR", "NGMIX_T_NOSHEAR", "NGMIX_T_PSF_RECONV_NOSHEAR", *(f"{k}_{b}" for k in ("FLUX", "EXTINCTION") for b in BANDS))}
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.stack([23.9 - 2.5 * np.log10(c[f"FLUX_{b}"]) + c[f"EXTINCTION_{b}"] for b in BANDS])
        point = np.abs(c["NGMIX_T_NOSHEAR"] / c["NGMIX_T_PSF_RECONV_NOSHEAR"]) < 0.15
    return m[:, (c["STAR_FLAG"] == 1) & (c["MASK_NATIVE"] == 0) & (c["NGMIX_DETECTED_NOSHEAR"] == 1) & point & np.isfinite(m).all(0)]


if __name__ == "__main__":
    table, out, pattern = sys.argv[1:]
    found = [stars(p) for p in sorted(glob.glob(pattern))]
    u, g, r, i, z = m = np.concatenate(found, 1)
    m = m[:, np.argsort(r)]
    u, g, r, i, z = m
    np.savez(out, **np.load(table), star_r=r.astype("f4"), **{f"star_{k}": v.astype("f4") for k, v in dict(ur=u - r, gr=g - r, ri=r - i, rz=r - z).items()})
    print(f"{len(r)} stars of {sum(f.shape[1] > 0 for f in found)} tiles, r = {r[0]:.1f} to {r[-1]:.1f}")
    for lo, hi in ((17.5, 19), (19, 20), (20, 21), (21, 22)):
        q = (r > lo) & (r < hi)
        print(f"r = {lo} to {hi}: {q.sum()} stars, r - i at 10, 25, 50, 75, 90%: {np.round(np.percentile((r - i)[q], (10, 25, 50, 75, 90)), 2)}")
