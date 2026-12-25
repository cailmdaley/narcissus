"""Fit how wrong UNIONS' chip-wise PSF model is, from the held-out stars of real exposures.

    fit_residual_prior.py val.npz OUT.npz [n_exposures]

val.npz holds one row per held-out star (moments of the star and of the model at its position, in the
sky frame). OUT.npz holds the two `ResidualPrior`s, the chip pattern common to all exposures, the
binned covariances with their fits, and the clip applied to outliers."""
import json
import sys
from dataclasses import asdict
from functools import partial
from multiprocessing import Pool

import numpy as np

from narcissus.images.psf.residual_draw import fit_residual_prior, residual_pairs
from narcissus.images.psf.star_residuals import interp_grid, static_residual_grids
from narcissus.survey.surveys.unions_conditions import OVERSCAN_X


def load(path):
    """Usable held-out stars with residuals ``d = (de1, de2, dT/T)``, pixels on the trimmed chip."""
    c = dict(np.load(path))
    d = np.stack([c["HSM_G1_STAR"] - c["HSM_G1_PSF"], c["HSM_G2_STAR"] - c["HSM_G2_PSF"],
              c["HSM_T_STAR"] / c["HSM_T_PSF"] - 1.0], 1).astype(float)
    ok = (c["HSM_FLAG_PSF"] == 0) & (c["HSM_FLAG_STAR"] == 0) & (c["ACCEPTED"] == 1)
    ok &= (np.abs(d[:, :2]) < 0.05).all(1) & (np.abs(d[:, 2]) < 0.15)
    s = dict(exposure=c["EXPOSURE"], ccd=c["CCD"], x1=c["X"].astype(float) - OVERSCAN_X, y1=c["Y"].astype(float),
         ra=c["RA"], dec=c["DEC"], snr=c["SNR"].astype(float), d=d)
    print(f"{len(ok)} stars, {ok.mean():.3f} kept; x {s['x1'][ok].min():.0f}..{s['x1'][ok].max():.0f}")
    return {k: v[ok] for k, v in s.items()}


def affine_chips(s):
    """Focal-plane map of each chip fitted to its own stars (affine is good to 0.01' over a chip)."""
    ra0, dec0 = np.median(s["ra"]), np.median(s["dec"])
    u = (s["ra"] - ra0) * np.cos(np.radians(s["dec"])) * 60.0
    uv = np.stack([u, (s["dec"] - dec0) * 60.0], 1)
    a = np.stack([np.ones(len(u)), s["x1"], s["y1"]], 1)
    out = {}
    for c in np.unique(s["ccd"]):
        m = s["ccd"] == c
        if m.sum() >= 4:
            coef = np.linalg.lstsq(a[m], uv[m], rcond=None)[0]
            out[int(c)] = partial(affine, coef)
    return out


def affine(coef, x, y):
    return np.stack([np.ones(np.size(x)), x, y], 1) @ coef


def exposures(s, static, ids):
    """The stars of each exposure as `residual_pairs` takes them, the common chip pattern subtracted."""
    out = []
    for i in ids:
        e = {k: v[s["exposure"] == i] for k, v in s.items()}
        chips = affine_chips(e)
        m = np.isin(e["ccd"], list(chips))
        e = {k: v[m] for k, v in e.items()}
        for c in chips:
            j = e["ccd"] == c
            e["d"][j] -= interp_grid(static[c], e["x1"][j], e["y1"][j])
        out.append(dict(e, chip_uv=chips))
    return out


def pairs(e):
    return residual_pairs(dict(e, d=e["d"][:, :2])), residual_pairs(dict(e, d=e["d"][:, 2:]))


if __name__ == "__main__":
    s = load(sys.argv[1])
    n_exp = int(sys.argv[3]) if len(sys.argv) > 3 else 849
    ids, which = np.unique(s["exposure"], return_inverse=True)
    mean = np.stack([np.bincount(which, s["d"][:, k]) / np.bincount(which) for k in range(3)], 1)
    static = static_residual_grids(s["x1"], s["y1"], s["ccd"], s["d"] - mean[which])
    print("static pattern rms e, dT/T:", np.std([g[:2] for g in static.values()]), np.std([g[2] for g in static.values()]))
    exps = exposures(s, static, np.random.default_rng(1).choice(ids, min(n_exp, len(ids)), replace=False))
    out = {}
    with Pool() as p:
        both = p.map(pairs, exps, chunksize=1)
    for name, one in zip(("e", "t"), zip(*both)):
        prior, curve = fit_residual_prior(one)
        print(name, prior, "\n  chi2 by length", [(l, round(c, 1)) for l, c in curve["chi2_by_length"]], "zero lag", curve["zero_lag"])
        for j in range(len(curve["data"])):
            print("  %5.2f-%5.2f  data %8.3f +- %6.3f  model %8.3f (field %8.3f, polynomial %8.3f) x1e-6" % (
                *curve["bins"][j:j + 2], *(1e6 * curve[k][j] for k in ("data", "err", "model", "field", "poly"))))
        out[f"prior_{name}"] = json.dumps(asdict(prior))
        out |= {f"{name}_{k}": curve[k] for k in ("bins", "data", "err", "model", "field", "poly")}
    np.savez(sys.argv[2], static=np.stack([static[c] for c in range(40)]), **out)
