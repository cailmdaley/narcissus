"""Hold simulated five-band tiles against real UNIONS tiles of the same depth and seeing, measured by the same pipeline.

    against_real.py OUT --sim 'SET/runs/r-g-z/out/*/products/tiles/*/*/final_cat-*.hdf5' --real 'REAL/*/products/tiles/*/*/final_cat-*.hdf5'

Real tiles differ in depth, seeing and star density, so each simulated tile (the mean over its shears) is compared with the
NEAR real tiles that are closest to it in what the drawing takes as given: the noise in r, g and z, the size of the
PSF in r, g and z, and the stars per square degree. What is compared is what the drawing has to get right: counts, colors, sizes,
ellipticities, the S/N that g and z add, photo-z, close neighbors, and the size of stars in the shape fit.

Writes OUT.png (distributions; the band holds 16 to 84% of the matched real tiles) and OUT.txt (one number per quantity, with the
difference in units of the scatter of one matched real tile). Fluxes are in uJy, corrected for the Milky Way's dust; the noise is
the median Tractor FLUXERR of galaxies at r = 24 to 25. Counts leave out masked objects and take the area of the tile
scaled down by the share of faint detections the masks remove. The masks of real tiles hold more faint detections than open sky does,
which overstates their galaxies per square degree by up to 10%."""
import argparse
import glob
import re
from concurrent.futures import ProcessPoolExecutor

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

NEAR = 6
TILE_DEG2 = (10000 * 0.1857 / 3600) ** 2  # a CFIS tile: 10,000 pixels of 0.1857" on a side
BANDS = "ugriz"
GIVEN = ("noise r", "noise g", "noise z", "FWHM r", "FWHM g", "FWHM z", "stars r 19-21")
MAG = np.arange(17.0, 26.01, 0.5)
# histogram: (edges, label, normalized)
HISTS = {
    "galaxies": (MAG, "galaxies per deg² per 0.5 mag, against r", False),
    "stars": (MAG[:12], "stars (STAR_FLAG) per deg² per 0.5 mag, against r", False),
    "u-g": (np.arange(-0.5, 2.51, 0.15), "u − g of galaxies, r = 22 to 23.5", True),
    "g-r": (np.arange(-0.3, 1.91, 0.1), "g − r of galaxies, r = 22 to 24", True),
    "r-i": (np.arange(-0.4, 1.41, 0.1), "r − i of galaxies, r = 22 to 24", True),
    "i-z": (np.arange(-0.6, 1.01, 0.08), "i − z of galaxies, r = 22 to 24", True),
    "size": (np.arange(0.5, 6.01, 0.25), "T / T_PSF, shear sample", True),
    "e": (np.arange(0, 1.01, 0.05), "|g|, shear sample", True),
    "photo-z": (np.arange(0, 2.51, 0.1), "photo-z, shear sample", True),
    "g/r": (np.arange(0, 3.01, 0.15), "S/N in g over r, shear sample", True),
    "z/r": (np.arange(0, 3.01, 0.15), "S/N in z over r, shear sample", True),
    "neighbor": (np.arange(0, 8.01, 0.5), "nearest detection of a galaxy of r < 24 (arcsec)", True),
}


def tile(path):
    """Scalars and histograms of one catalog, or None if it lacks Subaru g or z in the shape fit."""
    with h5py.File(path) as f:
        if "NGMIX_HSC_G_NOSHEAR" not in f or "NGMIX_HSC_Z_NOSHEAR" not in f:
            return None
        names = ["RA", "DEC", "MAG_AUTO", "STAR_FLAG", "MASK_NATIVE", "NGMIX_DETECTED_NOSHEAR", "Z_PHOT", "NGMIX_FLAGS_NOSHEAR", "NGMIX_HSC_G_NOSHEAR", "NGMIX_HSC_Z_NOSHEAR",
                 *(f"NGMIX_{k}_NOSHEAR" for k in ("SNR_R", "SNR_G", "SNR_Z", "T", "G1", "G2", "T_PSF_ORIG", "T_PSF_RECONV")), "NGMIX_T_PSF_ORIG_G", "NGMIX_T_PSF_ORIG_Z",
                 *(f"{k}_{b}" for b in BANDS for k in ("FLUX", "FLUXERR"))]
        c = {k: f[k][:] for k in names}
    c = {k: v[c["NGMIX_DETECTED_NOSHEAR"] == 1] for k, v in c.items()}
    mag, open_sky = c["MAG_AUTO"], c["MASK_NATIVE"] == 0
    share = np.mean(open_sky[(mag > 22) & (mag < 25)])
    area = TILE_DEG2 * share
    gal, star = open_sky & (c["STAR_FLAG"] == 0), open_sky & (c["STAR_FLAG"] == 1)
    between = lambda lo, hi, who=gal: who & (mag >= lo) & (mag < hi)
    if min(np.mean(c[f"NGMIX_HSC_{b}_NOSHEAR"][between(22, 24)] == 1) for b in "GZ") < 0.8:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        m = {b: 23.9 - 2.5 * np.log10(c[f"FLUX_{b}"]) for b in BANDS}
        size = c["NGMIX_T_NOSHEAR"] / c["NGMIX_T_PSF_RECONV_NOSHEAR"]
        snr = c["NGMIX_SNR_R_NOSHEAR"]
        shear = gal & (c["NGMIX_FLAGS_NOSHEAR"] == 0) & (snr > 10) & (snr < 500) & (size > 0.5) & (c["NGMIX_HSC_G_NOSHEAR"] == 1) & (c["NGMIX_HSC_Z_NOSHEAR"] == 1)
        e = np.hypot(c["NGMIX_G1_NOSHEAR"], c["NGMIX_G2_NOSHEAR"])
        ratio = {b: c[f"NGMIX_SNR_{b.upper()}_NOSHEAR"] / snr for b in "gz"}
        color = {pair: m[pair[0]] - m[pair[2]] for pair in ("u-g", "g-r", "r-i", "i-z")}

    s = {}
    for b in BANDS:
        s[f"noise {b}"] = np.nanmedian(c[f"FLUXERR_{b}"][between(24, 25)])
    for b, k in dict(r="NGMIX_T_PSF_ORIG_NOSHEAR", g="NGMIX_T_PSF_ORIG_G", z="NGMIX_T_PSF_ORIG_Z").items():
        s[f"FWHM {b}"] = 2.355 * np.sqrt(np.nanmedian(c[k][shear]) / 2)
    for lo, hi in ((19, 21), (21, 22)):
        s[f"stars r {lo}-{hi}"] = between(lo, hi, star).sum() / area
    s["masked share"] = 1 - share
    for lo, hi in ((18, 21), (21, 22.5), (22.5, 24), (24, 25.5)):
        s[f"galaxies r {lo}-{hi}"] = between(lo, hi).sum() / area
    for pair, x in color.items():
        x = x[between(22, 23.5 if pair == "u-g" else 24)]
        lo, mid, hi = np.nanpercentile(x, (16, 50, 84))
        s[f"{pair} median"], s[f"{pair} width"] = mid, (hi - lo) / 2
    s["shear sample per deg²"] = shear.sum() / area
    s["T/T_PSF median"], s["rms of |g|"] = np.median(size[shear]), np.sqrt(np.mean(e[shear] ** 2))
    faint = shear & (snr < 15)
    for b in "gz":
        s[f"S/N {b} over r, S/N r 10-15"] = np.median(ratio[b][faint])
    s["mean photo-z"] = np.nanmean(c["Z_PHOT"][shear])

    # stars in the joint fit of r, g and z: zero size if every band's PSF is right for their color
    with np.errstate(invalid="ignore"):
        good = between(18.5, 20.5, star) & (c["NGMIX_FLAGS_NOSHEAR"] == 0) & np.isfinite(color["g-r"]) & (np.abs(size) < 0.3)
    x, y = color["g-r"][good], size[good]
    s["stars: T/T_PSF"] = np.median(y)
    red = x > np.median(x)
    s["stars: red minus blue half"] = np.median(y[red]) - np.median(y[~red])

    ra, dec = (c["RA"] - np.median(c["RA"])) * np.cos(np.radians(np.median(c["DEC"]))) * 3600, c["DEC"] * 3600
    tree = cKDTree(np.c_[ra, dec])
    bright = between(18, 24)
    d = tree.query(np.c_[ra, dec][bright], k=2)[0][:, 1]
    s["share with a neighbor < 2 arcsec"], s["share with a neighbor 2-4 arcsec"] = np.mean(d < 2), np.mean((d >= 2) & (d < 4))

    values = {"galaxies": mag[gal], "stars": mag[star], "u-g": color["u-g"][between(22, 23.5)], **{p: color[p][between(22, 24)] for p in ("g-r", "r-i", "i-z")},
              "size": size[shear], "e": e[shear], "photo-z": c["Z_PHOT"][shear], "g/r": ratio["g"][shear], "z/r": ratio["z"][shear], "neighbor": d}
    h = {k: np.histogram(v[np.isfinite(v)], HISTS[k][0])[0] / (np.isfinite(v).sum() * np.diff(HISTS[k][0]) if HISTS[k][2] else area) for k, v in values.items()}
    return dict(name=re.search(r"final_cat-(\S+)\.hdf5", path)[1], **s), h


def read(patterns, pool):
    paths = sorted({p for pattern in patterns for p in glob.glob(pattern, recursive=True)})
    out = [t for t in pool.map(tile, paths) if t is not None]
    print(f"{len(out)} of {len(paths)} catalogs have g and z in the shape fit")
    return out


def by_name(tiles):
    """The mean over the shears of each tile."""
    out = []
    for name in sorted({s["name"] for s, _ in tiles}):
        same = [(s, h) for s, h in tiles if s["name"] == name]
        out.append((dict(name=name, **{k: np.mean([s[k] for s, _ in same]) for k in same[0][0] if k != "name"}), {k: np.mean([h[k] for _, h in same], 0) for k in HISTS}))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out"), p.add_argument("--sim", required=True, nargs="+"), p.add_argument("--real", required=True, nargs="+"), p.add_argument("--cores", type=int, default=8)
    a = p.parse_args()
    with ProcessPoolExecutor(a.cores) as pool:
        sim, real = by_name(read(a.sim, pool)), by_name(read(a.real, pool))
    given = lambda tiles: np.log([[s[k] for k in GIVEN] for s, _ in tiles])
    scale = given(real).std(0)
    near = cKDTree(given(real) / scale).query(given(sim) / scale, k=NEAR)[1]

    lines = [f"{len(sim)} simulated tiles, each against the {NEAR} nearest of {len(real)} real ones in {', '.join(GIVEN)}",
             f"{'':34s} {'simulated':>10s} {'real':>10s} {'difference':>11s} {'+-':>8s} {'in scatter of one tile':>23s}"]
    for k in sim[0][0]:
        if k == "name":
            continue
        ours, theirs = np.array([s[k] for s, _ in sim]), np.array([s[k] for s, _ in real])[near]
        d = ours - theirs.mean(1)
        scatter = np.sqrt(np.mean(theirs.var(1, ddof=1)))
        lines.append(f"{k:34s} {ours.mean():10.4g} {theirs.mean():10.4g} {d.mean():+11.3g} {d.std(ddof=1) / len(d) ** 0.5:8.2g} {d.mean() / scatter:+23.2f}")
    print("\n".join(lines))
    open(a.out + ".txt", "w").write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, (k, (edges, label, _)) in zip(axes.flat, HISTS.items()):
        mid = (edges[1:] + edges[:-1]) / 2
        theirs = np.array([h[k] for _, h in real])[near].reshape(-1, len(mid))
        lo, med, hi = np.percentile(theirs, (16, 50, 84), axis=0)
        ax.fill_between(mid, lo, hi, step="mid", color="0.8", label="real tiles, 16 to 84%")
        ax.step(mid, med, where="mid", color="0.35", label="real, median")
        ax.step(mid, np.median([h[k] for _, h in sim], 0), where="mid", color="C3", label="simulated, median")
        ax.set_xlabel(label)
        if k in ("galaxies", "stars"):
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=120)
