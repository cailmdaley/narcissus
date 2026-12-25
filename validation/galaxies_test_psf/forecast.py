"""What the leftover of UNIONS minus Euclid can detect over the whole overlap, beside what stars and the survey already give.

usage: forecast.py TILE_TABLE[,TILE_TABLE...] THEORY LENS_THEORY [OUT.json]
Each TILE_TABLE is a real tile measured by leftover.py, with redshifts; several are averaged. Everything is scaled from its galaxies: noise per galaxy from
the scatter of the leftover itself, and the response to PSF errors from the fit.
"""
import json
import sys

from astropy.table import Table, vstack
import numpy as np

from tomography import NEFF, SIGMA, bins, r_mag, source, weight

AREA, RC2, SURVEY = 384.0, 308.0, 4582.0  # deg2: Euclid DR1 wide in UNIONS's tomographic footprint, the part v2.1.0-rc.2 has, and the footprint (overlap_area.py)
# Scatter per component of UNIONS's PSF ellipticity at 12-83 arcmin: v2.0.1's alpha = 0.028 in bin 4 adds 3.38% of xi+, so rho_0 = 5.0e-4
# (pando unions/psf/leakage/bin-4-leakage-is-alpha).
E_RMS = 0.0158
MIN2 = 3600.0
NEAR = 5.0  # clip of the leftover, in robust sigma


def robust(x, w):
    """Weighted scatter with tails clipped at ``NEAR`` robust sigmas, and the share clipped."""
    m = np.median(x)
    s = 1.4826 * np.median(np.abs(x - m))
    k = np.abs(x - m) < NEAR * s
    mean = np.average(x[k], weights=w[k])
    return np.sqrt(np.average((x[k] - mean) ** 2, weights=w[k])), 1 - k.mean()


def optimal(x, e):
    """Error of the mean per root galaxy when each is weighted by its own leftover noise, with the floor its scatter shows."""
    order = np.argsort(e)
    var = np.zeros(len(e))
    for i in np.array_split(order, max(4, len(e) // 400)):
        var[i] = robust(x[i], np.ones(len(i)))[0] ** 2
    return var


def shift(d, C):
    """Weights that turn a data vector into a shift of S8 at fixed other parameters, and the error of S8."""
    w = np.linalg.solve(C, d)
    f = 1 / (d @ w)
    return f * w, np.sqrt(f)


def shear_shear(T, left, area, lo=12, hi=83):
    """Error of the S8 shift that a two-point function with shape noise ``left`` (four bins) over ``area`` returns, no lensing signal."""
    th = T["theta"]
    edges = np.exp(np.linspace(0, np.log(250), 25))
    use = (th > lo) & (th < hi)
    pairs = [tuple(int(q) - 1 for q in p.split("-")) for p in T["pairs"]]
    d = T["dxip"][:, use].ravel()
    C = T["cov"][:, use][:, :, :, use].reshape(d.size, d.size)
    w, s8 = shift(d, C)
    ring = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)[use]
    # A catalog paired with itself has half as many different pairs, so twice the variance: 4 s^4 / (n^2 ring area), against 2 for two catalogs.
    var = np.array([[2 * left[a] ** 2 * left[b] ** 2 * (1 + (a == b)) / (NEFF[a] * NEFF[b] * r * area * MIN2) for r in ring] for a, b in pairs])
    return np.sqrt(w**2 @ var.ravel()), s8, w, use


def shear_lens(G, left, area):
    """The same for the mean leftover around lens galaxies, beyond 8 Mpc/h, with galaxy bias fixed."""
    out, tot, rest = [], 0.0, 0.0
    for d in range(5):
        use = np.flatnonzero((G["lo"] > G["rmin"][d]) & (G["hi"] < 251))
        D = G["dgammat"][d][:, use].ravel()
        C = G["cov"][d][:, use][:, :, :, use].reshape(D.size, D.size)
        w = np.linalg.solve(C, D)
        ring = np.pi * (G["hi"] ** 2 - G["lo"] ** 2)[use]
        var = np.array([left[b] ** 2 / (G["nlens"][d] * NEFF[b] * ring * area * MIN2) for b in range(4)]).ravel()
        tot += D @ w
        rest += w**2 @ var
    return np.sqrt(rest) / tot, tot**-0.5


if __name__ == "__main__":
    tiles, T, G = [Table.read(f) for f in sys.argv[1].split(",")], np.load(sys.argv[2]), np.load(sys.argv[3])
    t = vstack(tiles, metadata_conflicts="silent")
    s, b, w = source(t), bins(t), weight(t)
    tile_area = sum(np.ptp(q["x"]) * np.ptp(q["y"]) for q in tiles) / 600**2
    out = dict(tile_area_arcmin2=tile_area, bins=[])
    left = np.zeros(4)
    print("bin  sources/arcmin2  z med  r med  leftover noise s1 s2 (clipped share)  of which UNIONS sky, VIS sky  sigma_e  ratio   response to PSF e, dT")
    for k in range(4):
        i = np.flatnonzero(s & (b == k))
        s1, c1 = robust(np.asarray(t["s1"], float)[i], w[i])
        s2, c2 = robust(np.asarray(t["s2"], float)[i], w[i])
        left[k] = np.sqrt((s1**2 + s2**2) / 2)
        R = np.average(t["R"][i], weights=w[i], axis=0)
        r = r_mag(t)[i]
        eu, ev = (np.sqrt(np.average(np.asarray(t[c], float)[i] ** 2, weights=w[i])) for c in ("s1_err", "s1_vis"))
        print(f"{k+1}  {len(i)/tile_area:6.2f}  {np.median(t['z'][i]):.2f}  {np.median(r):.2f}   {s1:.3f} {s2:.3f} ({(c1+c2)/2:.3f})   {eu:.3f} {ev:.3f}   {SIGMA[k]:.3f}  {left[k]/SIGMA[k]:.2f}   {(R[0,0]+R[1,1])/2:.2f} {R[2,2]:.2f}")
        out["bins"].append(dict(density=len(i) / tile_area, left=left[k], sigma_e=SIGMA[k], response=float((R[0, 0] + R[1, 1]) / 2), clipped=float((c1 + c2) / 2)))
    # The catalog's shapes are noisier than the best fit with a known profile: ngmix with metacalibration gives 2.8 / (S/N) per component on
    # 1,200 real galaxies (validation/euclid_truth/paired_shapes.py). Euclid's noise is added.
    cat = np.zeros(4)
    for k in range(4):
        i = np.flatnonzero(s & (b == k))
        cat[k] = np.sqrt(np.average((2.8 / np.asarray(t["snr"], float)[i]) ** 2 + np.asarray(t["s1_vis"], float)[i] ** 2, weights=w[i]))
    bmode, s8 = shear_shear(T, SIGMA, SURVEY)[:2]
    out.update(xi_s8_error=s8, bmode_s8=bmode, catalog_noise=cat.tolist(), rows=[])
    print(f"noise of catalog shapes per bin {cat.round(3)}; survey: S8 error {s8:.4f} from xi+, its B modes see a shift of {bmode:.4f} if the error is as strong in E as in B")
    for name, noise in (("pixels", left), ("catalog shapes", cat)):
        for area in (AREA, RC2):
            x, (g, s8g) = shear_shear(T, noise, area)[0], shear_lens(G, noise, area)
            alpha = noise / E_RMS / np.sqrt(2 * NEFF * area * MIN2)
            out["rows"].append(dict(noise=name, area=area, xi=x, lens=g, lens_error=s8g, alpha=alpha.tolist()))
            print(f"{name:15s} {area:.0f} deg2: S8 shift from xi+ +-{x:.4f}, from shear around lenses +-{g:.4f} (survey error {s8g:.4f}), alpha per bin {alpha.round(4)}")
    m = np.asarray(t["mag"])
    for name, cut in (("r < 23, all sizes", r_mag(t) < 23), ("r < 23, below 0.6 arcsec", (r_mag(t) < 23) & (t["SERSIC_SERSIC_VIS_RADIUS"] < 0.6))):
        i = np.flatnonzero(s & cut)
        v = optimal(np.asarray(t["s1"], float)[i], np.asarray(t["s1_err"], float)[i])
        N = len(i) / tile_area * AREA * MIN2
        e = 1 / np.sqrt(np.mean(1 / v)) / E_RMS / np.sqrt(2 * N)
        print(f"alpha from {name}: {len(i)/tile_area:.2f} per arcmin2, noise {robust(np.asarray(t['s1'], float)[i], np.ones(len(i)))[0]:.3f}, alpha to {e:.4f}")
        out["alpha " + name] = dict(density=len(i) / tile_area, noise=float(robust(np.asarray(t["s1"], float)[i], np.ones(len(i)))[0]), alpha=float(e))
    print("PSF asked for by galaxies, per", round(tile_area), "arcmin2 and over the overlap:")
    g = (np.asarray(t["POINT_LIKE_PROB"]) < 0.1) & (t["neighbour"] > 2.5)
    st = (np.asarray(t["POINT_LIKE_PROB"]) > 0.9) & (t["neighbour"] > 2.5) & (t["mag"] < 22)
    for name, i in (("stars < 22", st), *((f"galaxies {lo}-{hi}", g & (m > lo) & (m < hi)) for lo, hi in ((18.5, 21), (21, 22), (22, 23), (23, 24), (24, 24.5)))):
        i = np.flatnonzero(i)
        row = [1 / np.sqrt(np.sum(1 / optimal(np.asarray(t[c], float)[i], np.asarray(t[c + "_err"], float)[i]))) for c in ("g1", "g2", "dT")]
        big = np.sqrt(tile_area / (AREA * MIN2))
        print(f"   {name:18s} {len(i):6d}  g1 {row[0]:.5f} g2 {row[1]:.5f} dT/T {row[2]:.5f}   overlap: {row[0]*big:.1e} {row[2]*big:.1e}")
        out["psf " + name] = [float(x) for x in row]
    if len(sys.argv) > 4:
        json.dump(out, open(sys.argv[4], "w"), indent=1, default=float)
