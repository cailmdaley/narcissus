"""Held-out star residuals of the simulations beside the real ones, exposure by exposure.

    residual_check.py CONFIG OUT.npz [NN<a|b> ...]     half-blocks (default: all in $K/results/blocks)

Runs `narcissus.images.psf.residual_draw` on the simulated held-out stars as `fit_residual_prior.py` does
on the real ones, for each half-block, and prints the two parts of the PSF model's error against the
number of held-out stars per chip. The real pattern common to all exposures is subtracted from both."""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from block import K
from fit_residual_prior import affine_chips, pairs
from narcissus.images.psf.residual_draw import fit_residual_prior
from narcissus.images.psf.star_residuals import interp_grid
from star_estimators import held_out_stars, star_and_model


def exposures(folder, static):
    """The held-out stars of each exposure, as `residual_pairs` takes them."""
    s = held_out_stars([folder])
    star, model = star_and_model(s)
    d = np.stack([*(star - model)[:, :2].T, star[:, 2] / model[:, 2] - 1], 1).astype(float)
    ok = (np.abs(d[:, :2]) < 0.05).all(1) & (np.abs(d[:, 2]) < 0.15)
    s = {k: v[ok] for k, v in dict(exposure=s["exposure"], ccd=s["ccd"], x1=s["x"].astype(float), y1=s["y"].astype(float),
                                   ra=s["RA"], dec=s["DEC"], snr=s["SNR"].astype(float), d=d).items()}
    out = []
    for i in np.unique(s["exposure"]):
        e = {k: v[s["exposure"] == i] for k, v in s.items()}
        chips = affine_chips(e)
        m = np.isin(e["ccd"], list(chips))
        e = {k: v[m] for k, v in e.items()}
        for c in chips:
            j = e["ccd"] == c
            e["d"][j] -= interp_grid(static[c], e["x1"][j], e["y1"][j])
        out.append(dict(e, chip_uv=chips))
    return out


if __name__ == "__main__":
    config, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    folders = [f"{K}/results/blocks/{n}/{config}" for n in names] or sorted(os.path.dirname(p) for p in glob.glob(f"{K}/results/blocks/*/{config}/catalog.h5"))
    real = dict(np.load(f"{K}/results/residual_prior.npz"))
    keep, per_chip, rows = {}, [], {"e": [], "t": []}
    everything = {"e": [], "t": []}
    with ProcessPoolExecutor(min(32, len(os.sched_getaffinity(0))), mp_context=get_context("spawn")) as pool:
        for f in folders:
            exps = exposures(f, real["static"])
            per_chip.append(np.mean([len(e["ccd"]) / len(e["chip_uv"]) for e in exps]))
            for name, one in zip(("e", "t"), zip(*pool.map(pairs, exps))):
                everything[name] += one
                rows[name].append(fit_residual_prior(one)[1]["zero_lag"])
            print(f.split("/")[-2], len(exps), "exposures,", f"{per_chip[-1]:.1f} held-out stars per chip; model error rms, e {rows['e'][-1]**0.5:.5f}, dT/T {rows['t'][-1]**0.5:.5f}", flush=True)
    for name in ("e", "t"):
        prior, curve = fit_residual_prior(everything[name])
        print(name, prior)
        for j in range(len(curve["data"])):
            print("  %5.2f-%5.2f  simulated %8.3f +- %6.3f   real %8.3f +- %6.3f  x1e-6" % (
                *curve["bins"][j:j + 2], *(1e6 * v[j] for v in (curve["data"], curve["err"], real[f"{name}_data"], real[f"{name}_err"]))))
        keep |= {f"{name}_{k}": curve[k] for k in ("bins", "data", "err", "model", "field", "poly")} | {f"{name}_zero_lag": rows[name]}
    np.savez(out, per_chip=per_chip, **keep)
