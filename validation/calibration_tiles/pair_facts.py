"""What sets a pair's response to shear, from its r-and-z catalogues: z PSF over r PSF, the S/N that z adds, and r exposures.

    pair_facts.py SET PAIR

For each tile and shear: the median of NGMIX_T_PSF_ORIG_Z / NGMIX_T_PSF_ORIG_NOSHEAR, the median of NGMIX_SNR / NGMIX_SNR_R
(the S/N of r and z together over that of r alone) at r-band S/N 10 to 15, and the mean number of r exposures (N_EPOCH)
of the galaxies on the unsheared image (STAR_FLAG = 0, unmasked)."""
import glob
import sys

import h5py
import numpy as np

if __name__ == "__main__":
    s, pair = sys.argv[1:3]
    for path in sorted(glob.glob(f"{s}/runs/r-and-z/out/{pair}_*/products/tiles/*/*/final_cat-*.hdf5")):
        with h5py.File(path) as f:
            c = {k: f[k][:] for k in ("NGMIX_DETECTED_NOSHEAR", "STAR_FLAG", "MASK_NATIVE", "NGMIX_T_PSF_ORIG_Z", "NGMIX_T_PSF_ORIG_NOSHEAR",
                                      "NGMIX_SNR_NOSHEAR", "NGMIX_SNR_R_NOSHEAR", "N_EPOCH")}
        gal = (c["NGMIX_DETECTED_NOSHEAR"] == 1) & (c["STAR_FLAG"] == 0) & (c["MASK_NATIVE"] == 0)
        snr_r = c["NGMIX_SNR_R_NOSHEAR"]
        mid = gal & (snr_r > 10) & (snr_r < 15)
        print(f"{path.split('/out/')[1].split('/')[0]} {path.rsplit('-', 1)[1][:-5]}: T_PSF z/r {np.nanmedian(c['NGMIX_T_PSF_ORIG_Z'][gal] / c['NGMIX_T_PSF_ORIG_NOSHEAR'][gal]):.3f}, "
              f"joint/r S/N at S/N_r 10-15 {np.nanmedian(c['NGMIX_SNR_NOSHEAR'][mid] / snr_r[mid]):.3f} ({mid.sum()} galaxies), "
              f"r exposures {np.mean(c['N_EPOCH'][gal]):.2f}")
