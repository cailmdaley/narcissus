"""Hold simulated calibration tiles against real UNIONS tiles measured by the same pipeline.

    against_real.py OUT.png --sim 'SET/runs/r-and-z/out/000_*/products/tiles/*/*/final_cat-*.hdf5' --real 'REAL/**/final_cat-*.hdf5'

Prints, for each side: detections per square degree in half magnitudes of r (MAG_AUTO, 18 to 25.5) for galaxies and for
stars (STAR_FLAG, 18 to 22.5); the median r - z of galaxies (Tractor's fluxes) in magnitudes of r; the S/N that Subaru z
adds where it is fitted, at r-band S/N 10 to 15 (NGMIX_SNR over NGMIX_SNR_R); and the sky noise per pixel of the r and z
coadds (Tractor's SKYSIG). Counts take the whole area of each tile, count the rows of its unsheared image, and leave out masked objects, with the area
scaled down by the share of faint detections the masks remove. A simulated tile in several shears counts once per shear."""
import argparse
import glob

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TILE_DEG2 = (10000 * 0.1857 / 3600) ** 2  # a CFIS tile: 10,000 pixels of 0.1857" on a side
EDGES = np.arange(18.0, 25.51, 0.5)
STAR_EDGES = np.arange(18.0, 22.51, 0.5)
COLUMNS = ("MAG_AUTO", "STAR_FLAG", "MASK_NATIVE", "NGMIX_DETECTED_NOSHEAR", "FLUX_r", "FLUX_z",
           "NGMIX_SNR_NOSHEAR", "NGMIX_SNR_R_NOSHEAR", "NGMIX_HSC_Z_NOSHEAR", "SKYSIG_r", "SKYSIG_z")


def read(path):
    with h5py.File(path) as f:
        c = {k: np.asarray(f[k]) for k in COLUMNS if k in f}
    rows = c["NGMIX_DETECTED_NOSHEAR"] == 1
    faint = rows & (c["MAG_AUTO"] > 22) & (c["MAG_AUTO"] < 25)
    area = TILE_DEG2 * np.mean(c["MASK_NATIVE"][faint] == 0)
    return {k: v[rows & (c["MASK_NATIVE"] == 0)] for k, v in c.items()}, area


def side(pattern):
    cats = [read(p) for p in sorted(glob.glob(pattern, recursive=True))]
    area = sum(a for _, a in cats)
    c = {k: np.concatenate([x[k] for x, _ in cats]) for k in cats[0][0]}
    gal, star = c["STAR_FLAG"] == 0, c["STAR_FLAG"] == 1
    out = dict(n=len(cats), area=area, galaxies=np.histogram(c["MAG_AUTO"][gal], EDGES)[0] / area,
               stars=np.histogram(c["MAG_AUTO"][star], STAR_EDGES)[0] / area)
    with np.errstate(all="ignore"):
        rz = -2.5 * np.log10(c["FLUX_r"] / c["FLUX_z"])
    ok = gal & np.isfinite(rz) & (c["FLUX_z"] > 0)
    bins = np.digitize(c["MAG_AUTO"], EDGES)
    out["r_z"] = np.array([np.median(rz[ok & (bins == k)]) if (ok & (bins == k)).sum() > 20 else np.nan for k in range(1, len(EDGES))])
    fitted = gal & (c["NGMIX_HSC_Z_NOSHEAR"] == 1) & (c["NGMIX_SNR_R_NOSHEAR"] > 10) & (c["NGMIX_SNR_R_NOSHEAR"] < 15)
    ratio = c["NGMIX_SNR_NOSHEAR"][fitted] / c["NGMIX_SNR_R_NOSHEAR"][fitted]
    out["z_gain"] = (np.median(ratio) - 1, np.std(ratio) / np.sqrt(max(len(ratio), 1)) * 1.25, len(ratio))
    out["z_share"] = np.mean(c["NGMIX_HSC_Z_NOSHEAR"][gal] == 1)
    out["sky"] = {b: np.nanmedian(c[f"SKYSIG_{b}"]) for b in "rz"}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out"), p.add_argument("--sim", required=True), p.add_argument("--real", required=True)
    a = p.parse_args()
    sim, real = side(a.sim), side(a.real)
    mid, smid = (EDGES[1:] + EDGES[:-1]) / 2, (STAR_EDGES[1:] + STAR_EDGES[:-1]) / 2
    for name, s in (("simulated", sim), ("real", real)):
        print(f"{name}: {s['n']} tile catalogues, {s['area']:.2f} deg2 unmasked; galaxies with z fitted {s['z_share']:.2f}; "
              f"S/N added by z at r-band S/N 10-15: {100 * s['z_gain'][0]:+.1f} +- {100 * s['z_gain'][1]:.1f}% ({s['z_gain'][2]} galaxies); "
              f"sky noise r {s['sky']['r']:.4g}, z {s['sky']['z']:.4g}")
    print("\n r     galaxies/deg2 sim  real  ratio   median r-z sim  real  diff")
    for k, m in enumerate(mid):
        g_s, g_r = sim["galaxies"][k], real["galaxies"][k]
        print(f"{m:5.2f}  {g_s:9.0f} {g_r:9.0f}  {g_s / g_r if g_r else np.nan:5.2f}   {sim['r_z'][k]:+6.3f} {real['r_z'][k]:+6.3f} {sim['r_z'][k] - real['r_z'][k]:+6.3f}")
    print("\n r     stars/deg2 sim  real")
    for k, m in enumerate(smid):
        print(f"{m:5.2f}  {sim['stars'][k]:9.0f} {real['stars'][k]:9.0f}")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, s, style in (("simulated", sim, "-"), ("real", real, "--")):
        ax[0].step(mid, s["galaxies"], style, where="mid", label=f"{name} galaxies")
        ax[0].step(smid, s["stars"], style, where="mid", label=f"{name} stars")
        ax[1].plot(mid, s["r_z"], style + "o", ms=3, label=name)
    ax[0].set(yscale="log", xlabel="r (MAG_AUTO)", ylabel="per deg² per 0.5 mag")
    ax[0].legend(fontsize=7)
    ax[1].set(xlabel="r (MAG_AUTO)", ylabel="median r − z of galaxies")
    ax[1].legend(fontsize=7)
    values = [100 * sim["z_gain"][0], sim["sky"]["r"] / real["sky"]["r"], sim["sky"]["z"] / real["sky"]["z"]]
    ax[2].axis("off")
    ax[2].text(0, 0.9, f"z S/N gain at r S/N 10–15:\n  sim {100 * sim['z_gain'][0]:+.1f}%, real {100 * real['z_gain'][0]:+.1f}%\n"
               f"sky noise sim/real: r {values[1]:.2f}, z {values[2]:.2f}\n"
               f"tiles: sim {sim['n']}, real {real['n']}", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
