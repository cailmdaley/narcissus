"""Leftover shears over the real Euclid x UNIONS overlap, with errors put in on purpose: which of them does each statistic find?

usage: overlap_mock.py FORECAST.json THEORY.npz FOOTPRINT.npz TILES.fits OUT.json [REALISATIONS]
Galaxies are averaged in healpix cells of 1.7'. Each cell gets the noise that forecast.py measured on real tiles, from fitting pixels
and from catalog shapes (these with nothing put in, to give the scatter). UNIONS's exposures are
1 degree fields, three deep, each with its own PSF ellipticity; a pattern locked to the camera repeats in every one.
"""
import json
import sys

from astropy.table import Table
import healpy as hp
import numpy as np
import treecorr

from forecast import E_RMS, shear_shear
from tomography import NEFF, SIGMA

NSIDE = 2048
F, T = json.load(open(sys.argv[1])), np.load(sys.argv[2])
LEFT, CATALOG = np.array([b["left"] for b in F["bins"]]), np.array(F["catalog_noise"])
CELL = hp.nside2pixarea(NSIDE, degrees=True)
rng = np.random.default_rng(5)


def overlap():
    f = np.load(sys.argv[3])["fraction"]
    t = Table.read(sys.argv[4])
    ra, dec = np.array(t["RA_AVERAGE"], float), np.array(t["DEC_AVERAGE"], float)
    keep = []
    for a, d, w in zip(ra, dec, np.array(t["FILLING_FACTOR"], float)):
        if w < 0.5:
            continue
        p = hp.query_disc(NSIDE, hp.ang2vec(a, d, lonlat=True), np.radians(0.4))
        lon, lat = hp.pix2ang(NSIDE, p, lonlat=True)
        keep.append(p[(abs(((lon - a + 180) % 360 - 180) * np.cos(np.radians(d))) < 0.267) & (abs(lat - d) < 0.267)])
    p = np.unique(np.concatenate(keep))
    g = f[hp.vec2pix(512, *hp.pix2vec(NSIDE, p))]
    p, g = p[g > 0.2], g[g > 0.2]
    return p, g, *hp.pix2ang(NSIDE, p, lonlat=True)


def exposures(ra, dec):
    """For each cell and each of three layers: the exposure it is in and its place (u, v) in degrees from the field's center."""
    out = []
    for layer in range(3):
        d0 = 0.31 * layer
        row = np.floor((dec + d0) / 0.96).astype(int)
        mid = (row + 0.5) * 0.96 - d0
        step = 0.98 / np.cos(np.radians(mid))
        col = np.floor(ra / step + 0.33 * layer).astype(int)
        u = (ra - (col + 0.5 - 0.33 * layer) * step) * np.cos(np.radians(dec))
        out.append((np.unique(row * 100000 + col, return_inverse=True)[1], u, dec - mid))
    return out


def psf_field(exp):
    """Mean PSF ellipticity of the three exposures: one direction per exposure plus an astigmatic pattern that grows outward."""
    e = 0
    for name, u, v in exp:
        n = name.max() + 1
        a, b = (rng.normal(size=n) + 1j * rng.normal(size=n) for _ in range(2))
        r2 = (u + 1j * v) ** 2 / 0.25
        e = e + a[name] + b[name].real * r2
    e = e - e.mean()
    return e / np.sqrt(np.mean(np.abs(e) ** 2) / 2) * E_RMS


def camera(exp, amplitude):
    """A spurious shear locked to the camera's 9 x 4 chips: e1 along columns that repeats on every chip, rms ``amplitude`` in one exposure."""
    s = sum(np.sin(2 * np.pi * 9 * u) + 1j * np.cos(2 * np.pi * 4 * v) for _, u, v in exp) / 3
    return amplitude * s


def smooth(share):
    """A shear of unknown origin with the shape of the cosmic-shear spectrum of bins 4-4 and ``share`` of its power, pure E."""
    th, xi = T["theta"], T["xip"][9]
    ell = np.arange(3 * 512)
    k = np.maximum(ell, 2)
    cl = 2.6e-9 * share * (k / 100.0) ** -1.05 / (1 + (k / 2500.0) ** 1.0)
    cl[:2] = 0
    np.random.seed(int(rng.integers(2**31)))
    alm = hp.synalm(cl, lmax=len(ell) - 1)
    q, u = hp.alm2map_spin([alm, 0 * alm], NSIDE, 2, len(ell) - 1)
    return q, u


def xi(ra, dec, fields, w):
    """xi+ of four bins, ten pairs, in the theory's bins of 12 to 83'."""
    edges = np.exp(np.linspace(0, np.log(250), 25))
    use = np.flatnonzero((T["theta"] > 12) & (T["theta"] < 83))
    c = dict(min_sep=edges[use[0]], max_sep=edges[use[-1] + 1], nbins=len(use), sep_units="arcmin", bin_slop=0.5, num_threads=1)
    cat = [treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=np.real(f), g2=np.imag(f), w=w) for f in fields]
    out = []
    for a in range(4):
        for b in range(a, 4):
            g = treecorr.GGCorrelation(c)
            g.process(cat[a], cat[b]) if a != b else g.process(cat[a])
            out.append(g.xip)
    return np.array(out)


def main():
    pix, frac, ra, dec = overlap()
    print(len(pix), "cells,", frac.sum() * CELL, "deg2", flush=True)
    area = frac.sum() * CELL
    exp = exposures(ra, dec)
    e = psf_field(exp)
    q, u = smooth(1.0)
    base = (q + 1j * u)[pix]
    target = T["xip"][9][(T["theta"] > 12) & (T["theta"] < 83)].mean()
    base *= np.sqrt(target / xi(ra, dec, [base] * 4, frac)[0].mean())  # same mean xi+ as bins 4-4
    cases = {
        "nothing": [0 * e] * 4,
        "alpha 0.01 in every bin": [0.01 * e] * 4,
        "alpha 0.03 in bin 4": [0 * e, 0 * e, 0 * e, 0.03 * e],
        "shear 0.001 locked to the camera": [camera(exp, 0.001)] * 4,
        "unknown shear, 5% of xi+ of bins 4-4": [np.sqrt(0.05) * base] * 4,
        "unknown shear, 20% of xi+ of bins 4-4": [np.sqrt(0.20) * base] * 4,
    }
    predicted, s8, W, use = shear_shear(T, LEFT, area)
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 20
    noise = LEFT[:, None] / np.sqrt(NEFF[:, None] * CELL * 3600 * frac)
    cat = [W @ xi(ra, dec, [c / l * s * (rng.normal(size=len(pix)) + 1j * rng.normal(size=len(pix))) for s, c, l in zip(noise, CATALOG, LEFT)], frac).ravel() for _ in range(n)]
    catsig = np.std(cat, ddof=1)
    catformula = shear_shear(T, CATALOG, area)[0]
    print(f"catalog shapes: scatter of the S8 shift with nothing put in {catsig:.4f}, formula {catformula:.4f}", flush=True)
    out = dict(catalog=dict(s8=catsig, formula=catformula))
    draws = [[s * (rng.normal(size=len(pix)) + 1j * rng.normal(size=len(pix))) for s in noise] for _ in range(n)]
    for name, fields in cases.items():
        true = W @ xi(ra, dec, fields, frac).ravel() if np.any(fields[3]) else 0.0
        S, A = [], []
        m = n if name == "nothing" else max(4, n // 4)
        for d in draws[:m]:
            x = [f + g for f, g in zip(fields, d)]
            S.append(W @ xi(ra, dec, x, frac).ravel())
            A.append([np.sum(frac * (f * e.conj()).real) / np.sum(frac * np.abs(e) ** 2) for f in x])
        S, A = np.array(S), np.array(A)
        if name == "nothing":
            sig, asig = S.std(ddof=1), A.std(0, ddof=1)
            print(f"scatter of the S8 shift with nothing put in: {sig:.4f}, formula {predicted:.4f}; alpha {asig.round(4)}")
            out["scatter"] = dict(s8=sig, formula=predicted, alpha=asig.tolist(), alpha_formula=(LEFT / E_RMS / np.sqrt(2 * NEFF * area * 3600)).tolist())
        out[name] = dict(true=float(true), found=float(S.mean()), err=float(S.std(ddof=1) / np.sqrt(m)), sigma=float(true / sig), catalog_sigma=float(true / catsig), alpha=A.mean(0).tolist(), alpha_sigma=(A.mean(0) / asig).tolist())
        print(f"{name:42s} S8 shift put in {true:+.4f} ({true/s8:+.2f} of the survey's error), found {S.mean():+.4f} +- {S.std(ddof=1)/np.sqrt(m):.4f}: {true/sig:.1f} sigma in one overlap ({true/catsig:.1f} with catalog shapes); alpha found {A.mean(0).round(4)}", flush=True)
    json.dump(out, open(sys.argv[5], "w"), indent=1)


if __name__ == "__main__":
    main()
