"""Hold simulated calibration tiles against real UNIONS tiles measured by the same pipeline, tile by tile.

    against_real.py OUT.png --sim 'SET/runs/r-and-z/out/000_*/products/tiles/*/*/final_cat-*.hdf5' --real 'REAL/**/final_cat-*.hdf5'

Each tile is summed up by what sets its galaxies and its shapes: the r-band noise (median Tractor FLUXERR_r of galaxies
at r = 24 to 25, in flux at zero point 30), the Subaru z noise (FLUXERR_z the same way), the galaxies and the stars
(STAR_FLAG) per square degree, the median r - z of galaxies at r = 22 to 24, and the S/N that Subaru z adds where it is
fitted, at r-band S/N 10 to 15 (NGMIX_SNR over NGMIX_SNR_R). Real tiles differ in depth and star density, so the plot sets
each quantity against the one that drives it, and a simulated tile should sit among the real ones at its own depth.
Counts count the rows of the unsheared image, leave out masked objects, and take the area of the tile scaled down by the
share of faint detections the masks remove. Real tiles' star masks hold more faint detections than open sky does, so
this overstates their galaxies per square degree: at the same depth, compare the unmasked counts of whole tiles too.
A simulated tile measured in several shears appears once per shear."""
import argparse
import glob

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TILE_DEG2 = (10000 * 0.1857 / 3600) ** 2  # a CFIS tile: 10,000 pixels of 0.1857" on a side
EDGES = np.arange(18.0, 25.51, 0.5)
COLUMNS = ("MAG_AUTO", "STAR_FLAG", "MASK_NATIVE", "NGMIX_DETECTED_NOSHEAR", "FLUX_r", "FLUX_z", "FLUXERR_r", "FLUXERR_z",
           "NGMIX_SNR_NOSHEAR", "NGMIX_SNR_R_NOSHEAR", "NGMIX_HSC_Z_NOSHEAR")


def tile(path):
    with h5py.File(path) as f:
        c = {k: np.asarray(f[k]) for k in COLUMNS if k in f}
    rows = c["NGMIX_DETECTED_NOSHEAR"] == 1
    mag = c["MAG_AUTO"]
    area = TILE_DEG2 * np.mean(c["MASK_NATIVE"][rows & (mag > 22) & (mag < 25)] == 0)
    c = {k: v[rows & (c["MASK_NATIVE"] == 0)] for k, v in c.items()}
    mag, gal, star = c["MAG_AUTO"], c["STAR_FLAG"] == 0, c["STAR_FLAG"] == 1
    faint = gal & (mag > 24) & (mag < 25)
    out = dict(name=path.rsplit("final_cat-", 1)[1].removesuffix(".hdf5"), area=area,
               galaxies=np.histogram(mag[gal], EDGES)[0] / area, stars=np.histogram(mag[star], EDGES)[0] / area,
               noise_r=np.nanmedian(c["FLUXERR_r"][faint]), noise_z=np.nan, r_z=np.nan, z_gain=np.nan)
    if "NGMIX_HSC_Z_NOSHEAR" in c and np.mean(c["NGMIX_HSC_Z_NOSHEAR"][gal] == 1) > 0.5:
        out["noise_z"] = np.nanmedian(c["FLUXERR_z"][faint])
        mid = gal & (mag > 22) & (mag < 24) & (c["FLUX_z"] > 0) & (c["FLUX_r"] > 0)
        out["r_z"] = np.nanmedian(-2.5 * np.log10(c["FLUX_r"][mid] / c["FLUX_z"][mid]))
        snr_r = c["NGMIX_SNR_R_NOSHEAR"]
        fitted = gal & (c["NGMIX_HSC_Z_NOSHEAR"] == 1) & (snr_r > 10) & (snr_r < 15)
        out["z_gain"] = np.median(c["NGMIX_SNR_NOSHEAR"][fitted] / snr_r[fitted]) - 1
    return out


def summed(tiles, k, lo, hi):
    """Per square degree in r = lo to hi, tile by tile."""
    sel = (EDGES[:-1] >= lo) & (EDGES[1:] <= hi)
    return np.array([t[k][sel].sum() for t in tiles])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out"), p.add_argument("--sim", required=True), p.add_argument("--real", required=True, nargs="+")
    a = p.parse_args()
    sim = [tile(f) for f in sorted(glob.glob(a.sim, recursive=True))]
    real = [tile(f) for pattern in a.real for f in sorted(glob.glob(pattern, recursive=True))]
    print(f"{'tile':>16} {'noise r':>8} {'noise z':>8} {'gal 22.5-24':>11} {'gal 24-25.5':>11} {'stars 19-21.5':>13} {'r-z':>6} {'z gain':>7}")
    for label, tiles in (("sim", sim), ("real", real)):
        for t in tiles:
            print(f"{label:>4} {t['name']:>11} {t['noise_r']:8.3f} {t['noise_z']:8.3f} {summed([t], 'galaxies', 22.5, 24)[0]:11.0f} "
                  f"{summed([t], 'galaxies', 24, 25.5)[0]:11.0f} {summed([t], 'stars', 19, 21.5)[0]:13.0f} {t['r_z']:+6.3f} {100 * t['z_gain']:+6.1f}%")

    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    style = dict(sim=dict(color="C3", zorder=3, s=30, label="simulated"), real=dict(color="0.5", s=12, label="real"))
    for label, tiles in (("real", real), ("sim", sim)):
        q = lambda k: np.array([t[k] for t in tiles])
        ax[0, 0].scatter(q("noise_r"), summed(tiles, "galaxies", 22.5, 24), **style[label])
        ax[0, 1].scatter(q("noise_r"), summed(tiles, "galaxies", 24, 25.5), **style[label])
        ax[0, 2].scatter(summed(tiles, "stars", 19, 21.5), summed(tiles, "galaxies", 18, 21), **style[label])
        ax[1, 0].scatter(q("noise_r") / q("noise_z"), 100 * q("z_gain"), **style[label])
        ax[1, 1].scatter(q("noise_z"), q("r_z"), **style[label])
    mid = (EDGES[1:] + EDGES[:-1]) / 2
    for label, tiles, ls in (("real", real, "--"), ("sim", sim, "-")):
        ax[1, 2].step(mid, np.median([t["galaxies"] for t in tiles], 0), ls, where="mid", color=style[label]["color"], label=f"{label} galaxies")
        ax[1, 2].step(mid, np.median([t["stars"] for t in tiles], 0), ls, where="mid", color=style[label]["color"], alpha=0.5, label=f"{label} stars")
    ax[0, 0].set(xlabel="r noise (FLUXERR_r at r = 24–25)", ylabel="galaxies per deg², r = 22.5–24")
    ax[0, 1].set(xlabel="r noise (FLUXERR_r at r = 24–25)", ylabel="galaxies per deg², r = 24–25.5")
    ax[0, 2].set(xlabel="stars per deg², r = 19–21.5", ylabel="STAR_FLAG = 0 per deg², r = 18–21")
    ax[1, 0].set(xlabel="r noise / z noise", ylabel="S/N added by z at r-band S/N 10–15 (%)")
    ax[1, 1].set(xlabel="z noise (FLUXERR_z at r = 24–25)", ylabel="median r − z of galaxies, r = 22–24")
    ax[1, 2].set(yscale="log", xlabel="r (MAG_AUTO)", ylabel="median per deg² per 0.5 mag")
    ax[0, 0].legend(fontsize=8), ax[1, 2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
