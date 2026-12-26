"""What sets a pair's response to shear: z PSF over r PSF, the S/N that z adds, r exposures, and the spread of seeing among them.

    pair_facts.py SET PAIR

For each run, tile and shear, over the galaxies on the unsheared image (STAR_FLAG = 0, unmasked):
- r exposures: the mean of N_EPOCH;
- r seeing spread: the median over galaxies of the harmonic over the arithmetic mean of T_PSF in the galaxy's r exposures
  (HSM_T_PSF_1, HSM_T_PSF_2, ..., slots with 0.01 < T < 2), 1 where all exposures are alike; and the median of the harmonic
  mean over NGMIX_T_PSF_ORIG_NOSHEAR, the PSF ngmix fits. Both need the per-epoch PSF columns (SAVE_PSF_DATA in ShapePipe's
  make_cat config); without them the line says so;
- where z was fitted: the median of NGMIX_T_PSF_ORIG_Z / NGMIX_T_PSF_ORIG_NOSHEAR, and the median of NGMIX_SNR / NGMIX_SNR_R
  (the S/N of r and z together over that of r alone) at r-band S/N 10 to 15."""
import glob
import sys

import h5py
import numpy as np

if __name__ == "__main__":
    s, pair = sys.argv[1:3]
    for path in sorted(glob.glob(f"{s}/runs/*/out/{pair}_*/products/tiles/*/*/final_cat-*.hdf5")):
        with h5py.File(path) as f:
            c = {k: f[k][:] for k in ("NGMIX_DETECTED_NOSHEAR", "STAR_FLAG", "MASK_NATIVE", "NGMIX_T_PSF_ORIG_NOSHEAR", "N_EPOCH")}
            gal = (c["NGMIX_DETECTED_NOSHEAR"] == 1) & (c["STAR_FLAG"] == 0) & (c["MASK_NATIVE"] == 0)
            run, arm = path.split("/runs/")[1].split("/out/")
            line = f"{run} {arm.split('/')[0]} {path.rsplit('-', 1)[1][:-5]}: r exposures {np.mean(c['N_EPOCH'][gal]):.2f}"
            slots = sorted((k for k in f if k.startswith("HSM_T_PSF_")), key=lambda k: int(k.rsplit("_", 1)[1]))
            if slots:
                t = np.stack([f[k][:][gal] for k in slots]).astype(float)
                t[~((t > 0.01) & (t < 2))] = np.nan
                harm = 1 / np.nanmean(1 / t, axis=0)
                line += (f", harmonic/arithmetic T_PSF over r exposures {np.nanmedian(harm / np.nanmean(t, axis=0)):.3f}"
                         f", harmonic/ngmix T_PSF {np.nanmedian(harm / c['NGMIX_T_PSF_ORIG_NOSHEAR'][gal]):.3f}")
            else:
                line += ", no per-exposure PSF columns"
            if "NGMIX_T_PSF_ORIG_Z" in f:
                snr, snr_r = f["NGMIX_SNR_NOSHEAR"][:], f["NGMIX_SNR_R_NOSHEAR"][:]
                mid = gal & (snr_r > 10) & (snr_r < 15)
                line += (f", T_PSF z/r {np.nanmedian(f['NGMIX_T_PSF_ORIG_Z'][:][gal] / c['NGMIX_T_PSF_ORIG_NOSHEAR'][gal]):.3f}"
                         f", joint/r S/N at S/N_r 10-15 {np.nanmedian(snr[mid] / snr_r[mid]):.3f} ({mid.sum()} galaxies)")
        print(line)
