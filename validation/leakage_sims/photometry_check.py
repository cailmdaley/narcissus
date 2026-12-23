"""Tractor photometry and photo-z of one tile drawn in five bands at two opposite shears, against what was drawn.

    photometry_check.py BLOCK.json TRUTH.npz RUNS BUNDLE.npz REAL_TABLE_DIR OUT.png

RUNS/<arm> is where ShapePipe published the arm's products. The shortcut it is compared with gives each detection the
true magnitudes of the galaxies nearest to it (within 1.5"), plus noise that is the same in both arms. OUT.png shows the
color errors of isolated galaxies, those of blends, how many galaxies change bin, and the shear bias this causes where it
follows the galaxies' orientation; the galaxies go to OUT.parquet.
The photo-z of the shortcut use as many cores as NUMBA_NUM_THREADS allows."""
import glob
import json
import os
import sys
from functools import partial
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from draw import arms_of
from draw_coadd import galaxies_of, galaxy_magnitudes
from shapepipe.modules.frostz_package.frostz import load_bundle
from truth import tangent_plane

matplotlib.use("Agg")
import matplotlib.pyplot as plt

print = partial(print, flush=True)
B, ARMS, G = "ugriz", ("allp", "allm"), 0.025
block, truth, runs, bundle, real, out = sys.argv[1:]
cfg, t = json.load(open(block)), dict(np.load(truth))
tile, plane = cfg["tiles"][0], tangent_plane(*t["centre"])
layers, arms = arms_of(t, ARMS)
c = plane.all_world2pix([cfg["tile_centres"][0]], 0)[0] * 3600
near = np.flatnonzero((abs(t["gal_X0"] - c[0]) < 960) & (abs(t["gal_Y0"] - c[1]) < 960))
mags = galaxy_magnitudes(t["gal_SKILLS_INDEX"][near], "ugiz") | {"r": t["gal_MAG"][near]}
flux = np.stack([10 ** (0.4 * (23.9 - mags[b])) for b in B], 1).astype(float)  # uJy
nmad = lambda v: 1.4826 * np.nanmedian(abs(v - np.nanmedian(v)))
SW, ERR = [f"FLUX_SW_{b}" for b in B], [f"FLUXERR_SW_{b}" for b in B]


def catalogue(arm):
    d = f"{runs}/{arm}/products/tiles/{tile[:2]}/{tile}"
    with h5py.File(f"{d}/final_cat-{tile}.hdf5") as f:
        cat = pd.DataFrame({k: f[k][:].astype(f[k].dtype.newbyteorder("=")) for k in (
            "OBJECT_ID", "NGMIX_SLOT", "XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "STAR_FLAG", "FLUX_RADIUS", "NGMIX_SNR_NOSHEAR", "NGMIX_T_NOSHEAR", "NGMIX_T_PSF_ORIG_NOSHEAR",
            "NGMIX_FLAGS_NOSHEAR", "NGMIX_DETECTED_NOSHEAR", "NGMIX_G1_NOSHEAR", "NGMIX_G2_NOSHEAR", "FLUX_GAAP_r", *SW, *ERR, *(f"FLUX_{b}" for b in B), *(f"FLUXERR_{b}" for b in B), *(f"OK_{b}" for b in B), *(f"EXTINCTION_{b}" for b in B), "TRACTOR_RE", "Z_PHOT", "TRACTOR_FLAGS")})
    cat = cat[cat.NGMIX_SLOT == 0].reset_index(drop=True)
    x, y, _, _ = galaxies_of(t, layers, arms[arm][0])[:, near]
    xy, at = np.stack([x, y], 1), plane.all_world2pix(cat[["XWIN_WORLD", "YWIN_WORLD"]].to_numpy(), 0) * 3600
    # the brightest galaxy within 1" is the object; its neighbors are galaxies and stars brighter than r = 25
    tree, r = cKDTree(xy), t["gal_MAG"][near]
    main = np.array([min(i, key=r.__getitem__) if i else -1 for i in tree.query_ball_point(at, 1.0)])
    stars = np.stack([t["star_X"], t["star_Y"]], 1)
    everything, bright = np.concatenate([xy, stars]), np.concatenate([r, t["star_MAG"]]) < 25
    who = np.flatnonzero(bright)
    d2, i2 = cKDTree(everything[who]).query(xy[main], k=2)
    other = np.where(who[i2[:, 0]] == main, 1, 0)
    k = np.arange(len(cat))
    cat["main"], cat["nn"], cat["other"] = main, d2[k, other], who[i2[k, other]]
    cat["star"] = cKDTree(stars).query(at)[0] < 1.0
    # shortcut: every galaxy's light goes to the nearest object
    d, o = cKDTree(at).query(xy, distance_upper_bound=1.5)
    ok = np.isfinite(d)
    cat[[f"T_{b}" for b in B]] = np.stack([np.bincount(o[ok], flux[ok, b], minlength=len(cat)) for b in range(5)], 1)
    cat["good"] = (cat.main >= 0) & ~cat.star & cat[[f"OK_{b}" for b in B]].all(axis=1) & (cat.NGMIX_DETECTED_NOSHEAR == 1) & (cat.NGMIX_FLAGS_NOSHEAR == 0) & (
        cat.NGMIX_SNR_NOSHEAR > 10) & (cat.NGMIX_T_NOSHEAR > 0.4 * cat.NGMIX_T_PSF_ORIG_NOSHEAR)
    return cat


cats = {arm: catalogue(arm) for arm in ARMS}
p = cats["allp"]
print({a: (len(c), int(c.good.sum())) for a, c in cats.items()}, "detections, galaxies used")

# 1. isolated galaxies: colors against the truth
iso = p[p.good & (p.nn > 4)]
m, T = iso.main.to_numpy(), flux[iso.main]
rmag = mags["r"][m]
print("\nIsolated galaxies: measured minus true color (mag), median | scatter | scatter over the quoted error, by true r")
colors = {b: [] for b in B if b != "r"}
for lo, hi in ((19, 21), (21, 22), (22, 23), (23, 24), (24, 25)):
    k = (rmag >= lo) & (rmag < hi)
    row = []
    for j, b in enumerate(B):
        if b == "r":
            continue
        ratio = iso[f"FLUX_SW_{b}"].to_numpy() / iso["FLUX_SW_r"].to_numpy() / (T[:, j] / T[:, 2])
        e = np.hypot(iso[f"FLUXERR_SW_{b}"] / iso[f"FLUX_SW_r"] / (T[:, j] / T[:, 2]), iso["FLUXERR_SW_r"] / iso["FLUX_SW_r"] * ratio).to_numpy()
        colors[b].append(((lo + hi) / 2, -2.5 * np.log10(np.median(ratio[k])), 1.25 * 1.086 * nmad(ratio[k]) / k.sum() ** 0.5))
        row.append(f"{b}-r {-2.5 * np.log10(np.median(ratio[k])):+.3f} {1.086 * nmad(ratio[k]):.3f} {nmad(((ratio - 1) / e)[k]):.2f}")
    print(f"  {lo}-{hi} n={k.sum():5d}  " + "   ".join(row))
print("Total fluxes, median measured/true:", {b: round(float(np.median((iso[f'FLUX_{b}'].to_numpy() / T[:, j])[rmag < 22.5])), 3) for j, b in enumerate(B)})

# 2. errors against a real tile's
q = pd.read_parquet(glob.glob(f"{real}/tractor_phot-*.parquet")[0])
print("\nMedian error (uJy) at equal r magnitude before extinction correction, extended objects, simulated / real")
for lo in (20, 21, 22, 23, 24):
    cell = []
    for b in B:
        v = [np.median((c[f"FLUXERR_SW_{b}"] * 10 ** (-0.4 * c[f"EXTINCTION_{b}"]))[
            (abs(23.9 - 2.5 * np.log10(c.FLUX_SW_r.clip(1e-9)) - lo - 0.5) < 0.5) & c[f"OK_{b}"] & (c.TRACTOR_RE > 0.25)]) for c in (p, q)]
        cell.append(f"{b} {v[0]:.3f}/{v[1]:.3f}={v[0] / v[1]:.2f}")
    print(f"  {lo}-{lo + 1}  " + "  ".join(cell))

# 3. blends: color error by distance of the neighbor and its color
allmag = {b: np.concatenate([mags[b], np.full(len(t["star_MAG"]), np.nan)]) for b in B}
v = p[p.good & (mags["r"][p.main] < 24)]
m = v.main.to_numpy()
redder = (allmag["g"] - allmag["i"])[v.other] - (mags["g"] - mags["i"])[m]
near_mag = np.concatenate([mags["r"], t["star_MAG"]])[v.other] < mags["r"][m] + 1
err = -2.5 * np.log10((v.FLUX_SW_g / v.FLUX_SW_i).clip(1e-9).to_numpy()) - (mags["g"] - mags["i"])[m]
print("\ng-i error (mag) of galaxies r < 24 whose neighbor is at most 1 mag fainter: median +- error (n), by distance and the neighbor's g-i relative to theirs")
blends = {}
for a, b_ in ((0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 8)):
    row = []
    for name, k in (("bluer by > 0.5", redder < -0.5), ("alike", abs(redder) <= 0.5), ("redder by > 0.5", redder > 0.5)):
        e = err[k & near_mag & (v.nn > a).to_numpy() & (v.nn <= b_).to_numpy()]
        if len(e) > 4:
            blends.setdefault(name, []).append((a, b_, np.median(e), 1.25 * nmad(e) / len(e) ** 0.5))
        row.append(f"{name}: {np.median(e):+.3f} +- {1.25 * nmad(e) / max(len(e), 1) ** 0.5:.3f} ({len(e)})" if len(e) > 4 else f"{name}: -")
    print(f'  {a}-{b_}"  ' + "   ".join(row))

# 4. bins: drawn photometry against the shortcut, on the same objects
rng = np.random.default_rng(5)
unit = rng.standard_normal((len(near), 5))
have = p[SW].gt(0).all(axis=1) & p.good
order = p[have].assign(m=23.9 - 2.5 * np.log10(p.FLUX_SW_r[have])).sort_values("m")
pick = np.clip(np.searchsorted(order.m.to_numpy(), mags["r"]) + rng.integers(-50, 50, len(near)), 0, len(order) - 1)
noise = order[ERR].to_numpy()[pick]
fz = load_bundle(bundle)


def photoz(f, e, prior):
    f6, e6 = np.column_stack([f, np.zeros(len(f))]), np.column_stack([e, np.zeros(len(e))])
    return np.asarray(fz.fit(f6, e6, e6 > 0, 23.9 - 2.5 * np.log10(np.where(prior > 0, prior, 1e-3)), n_workers=int(os.environ.get("NUMBA_NUM_THREADS", 1)), backend="numba")["Z_PHOT"], float)


for c_ in cats.values():
    c_["Z_drawn"] = c_["Z_PHOT"]
    f = c_[[f"T_{b}" for b in B]].to_numpy() + noise[c_.main] * unit[c_.main]
    c_["Z_shortcut"] = photoz(f, noise[c_.main], f[:, 2])
    f = c_[[f"T_{b}" for b in B]].to_numpy()
    c_["Z_noiseless"] = photoz(f, noise[c_.main], f[:, 2])
a, b = (c_[c_.good].sort_values("FLUX_SW_r").drop_duplicates("main", keep="last").set_index("main") for c_ in cats.values())
j = a.add_suffix("_p").join(b.add_suffix("_m"), how="inner")
near2 = (np.minimum(j.nn_p, j.nn_m) < 2).to_numpy()
ztrue = t["gal_Z"][near][j.index]
print(f"\n{len(j)} galaxies used in both arms, {near2.mean():.3f} with a neighbor within 2 arcsec")
moved = {}
for name in ("drawn", "shortcut", "noiseless"):
    zp, zm = j[f"Z_{name}_p"].to_numpy(), j[f"Z_{name}_m"].to_numpy()
    edges = np.nanpercentile(zp[(zp >= 0.1) & (zp < 1.2)], (25, 50, 75))
    bin_ = lambda z: np.where((z >= 0.1) & (z < 1.2), np.searchsorted(edges, z, side="right"), 4)
    bp, bm = bin_(zp), bin_(zm)
    ch = bp != bm
    moved[name] = [(100 * ch[k].mean(), 100 * (ch[k].mean() / k.sum()) ** 0.5) for k in (near2, ~near2)]
    s = lambda k: f"{100 * ch[k].mean():.2f} +- {100 * (ch[k].mean() / k.sum()) ** 0.5:.2f}%"
    print(f"  {name:9s} edges {edges.round(3)}  change bin: all {s(np.ones(len(j), bool))}  neighbor < 2 arcsec {s(near2)}  others {s(~near2)}"
          f"  |dz| > 0.01: {np.mean(abs(zp - zm) > 0.01):.3f}  scatter of z+ - z- {nmad(zp - zm):.4f}  z - true: median {np.nanmedian(zp - ztrue):+.3f}")

# 5. shear bias of the bins. A galaxy that changes bin at random adds none; the shear is on both components, so what counts is
# the change that follows e, the sum of the measured shape's components (mean of the arms, over its response to the true shape).
shapes = []
for i in "12":
    g, true = (j[f"NGMIX_G{i}_NOSHEAR_p"] + j[f"NGMIX_G{i}_NOSHEAR_m"]).to_numpy() / 2, t[f"gal_G{i}"][near][j.index]
    shapes.append(g * (true[~near2] ** 2).sum() / (g * true)[~near2].sum())
e = np.sum(shapes, 0)
boot = [np.random.default_rng(i).integers(0, len(j), len(j)) for i in range(300)]
with_error = lambda f: (f(np.arange(len(j))), np.std([f(i) for i in boot], 0))
groups = (("neighbor < 2", near2), ("others", ~near2))
print("\nShear bias from all changes of bin, x1e-3, at the three inner edges, averaged over edges within 0.06")
for label, k in groups:
    for name in ("drawn", "shortcut"):
        zp, zm = j[f"Z_{name}_p"].to_numpy(), j[f"Z_{name}_m"].to_numpy()
        edges = np.nanpercentile(zp[(zp >= 0.1) & (zp < 1.2)], (25, 50, 75))
        v = np.stack([e * k * np.nan_to_num(np.clip(zp, q - 0.06, q + 0.06) - np.clip(zm, q - 0.06, q + 0.06)) / 0.12 for q in edges], 1)
        m, d = with_error(lambda i: 1e3 * v[i].sum(0) / (k[i].sum() / 4) / (4 * G))
        print(f"  {label:14s} {name:9s} " + "  ".join(f"{x:+6.1f} +- {s:4.1f}" for x, s in zip(m, d)))

# The part that follows e: the slope on e of each log flux ratio between the arms, put through the photo-z LARGER times over.
LARGER = 8
flux_p, err_p, gaap = j[[f"{b}_p" for b in SW]].to_numpy(), j[[f"{b}_p" for b in ERR]].to_numpy(), j.FLUX_GAAP_r_p.to_numpy()
with np.errstate(all="ignore"):
    log = np.log(np.column_stack([flux_p, gaap]) / j[[f"{b}_m" for b in (*SW, "FLUX_GAAP_r")]].to_numpy())
parts = np.column_stack([log[:, 2], *(log[:, i] - log[:, 2] for i in (0, 1, 3, 4)), log[:, 5]])
bands_of = np.array([[1, 1, 1, 1, 1, 0], *np.eye(6)[[0, 1, 3, 4, 5]]])  # the fluxes each part moves: r moves all but the prior's
edges = np.nanpercentile(j.Z_drawn_p[j.Z_drawn_p.between(0.1, 1.2)], (25, 50, 75))
bin_ = lambda z: np.where((z >= 0.1) & (z < 1.2), np.searchsorted(edges, z, side="right"), 4)


def slope(d, x):
    ok = np.isfinite(d)
    ok &= abs(d - np.median(d[ok])) < 5 * nmad(d[ok])
    s = (x * d)[ok].sum() / (x[ok] ** 2).sum()
    return s / (2 * G), np.std(d[ok] - s * x[ok]) / (x[ok] ** 2).sum() ** 0.5 / (2 * G)


print("\nThe part that follows the orientation: slopes d ln(flux) / d(e g), and the shear bias of the four bins, x1e-3")
follows = {}
for label, k in groups:
    s, ds = np.array([slope(parts[k, i], e[k]) for i in range(6)]).T

    def bias(v, n_boot=300):
        bins = []
        for sign in (1, -1):
            f = np.exp(sign * LARGER * G * e[k, None] * (v @ bands_of))
            bins.append(bin_(photoz(flux_p[k] * f[:, :5], err_p[k], gaap[k] * f[:, 5])))
        of = lambda i: np.array([e[k][i][bins[0][i] == q].mean() - e[k][i][bins[1][i] == q].mean() for q in range(4)]) / (4 * G * LARGER) * 1e3
        return of(np.arange(k.sum())), np.std([of(np.random.default_rng(i).integers(0, k.sum(), k.sum())) for i in range(n_boot)], 0)

    m, d = bias(s)
    d = np.sqrt(d**2 + sum((bias(s + ds * np.eye(6)[i], 2)[0] - m) ** 2 for i in range(6)))
    follows[label] = m, d
    print(f"  {label:14s} " + "  ".join(f"{n} {x:+.3f}({y:.3f})" for n, x, y in zip(("r", "u/r", "g/r", "i/r", "z/r", "prior"), s, ds)))
    print(f"  {label:14s} " + "  ".join(f"{x:+6.1f} +- {y:4.1f}" for x, y in zip(m, d)))
j.to_parquet(out.replace(".png", ".parquet"))

plt.style.use(Path(__file__).parents[2] / "docs/assets/narcissus.mplstyle")
fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.6), layout="constrained")
ax = ax.ravel()
for i, (b, v) in enumerate(colors.items()):
    x, y, e = np.array(v).T
    ax[0].errorbar(x + 0.08 * (i - 1.5), y, e, fmt="o", color=f"C{i}", label=f"{b} − r")
ax[0].set(xlabel="true r magnitude", ylabel="measured − true color (mag)", title="Isolated galaxies")
for i, (name, color, label) in enumerate((("bluer by > 0.5", "C2", "neighbor bluer by over 0.5"), ("alike", "0.45", "neighbor of similar color"), ("redder by > 0.5", "C1", "neighbor redder by over 0.5"))):
    lo, hi, y, e = np.array(blends[name]).T
    ax[1].errorbar((lo + hi) / 2 + 0.06 * (i - 1), y, e, fmt="o", color=color, label=label)
ax[1].set(xlabel="distance to the neighbor (arcsec)", ylabel="measured − true g − i (mag)", title="Galaxies beside another, r < 24")
for i, (name, label) in enumerate((("drawn", "photometry of the drawn tile"), ("shortcut", "shortcut: true fluxes plus noise"))):
    y, e = np.array(moved[name]).T
    ax[2].errorbar(np.arange(2) + 0.12 * (i - 0.5), y, e, fmt="o", color=f"C{i}", label=label)
ax[2].set(xticks=(0, 1), xticklabels=("neighbor within 2″", "no neighbor within 2″"), xlim=(-0.5, 1.5), ylabel="galaxies that change bin (%)", title="Between shears of ±0.025")
ax[2].set_ylim(0, None)
for i, (label, name) in enumerate((("others", "no neighbor within 2″"), ("neighbor < 2", "neighbor within 2″"))):
    ax[3].errorbar(np.arange(4) + 0.12 * (i - 0.5), *follows[label], fmt="o", color=f"C{i}", label=name)
ax[3].set(xticks=range(4), xticklabels=[f"{lo:.2f}–{hi:.2f}" for lo, hi in zip((0.1, *edges), (*edges, 1.2))], xlabel="photometric redshift bin", ylabel="shear bias (10⁻³)", title="From changes that follow the orientation")
for v in ax:
    v.legend(fontsize=8)
for v in ax[[0, 1, 3]]:
    v.axhline(0, color="0.35", lw=1)
fig.savefig(out)
