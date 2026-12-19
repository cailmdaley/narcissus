"""Which ingredient makes the uniform-population emulator trends differ from Balrog's own?

Run (validation/results/transfer_sp_extinction_diagnostic.json) with a model whose inputs still included the per-band
extinction ext_g..ext_z, which the validation script's inputs exclude.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "validation")
import healpy as hp
from validate_transfer import *
from validate_transfer import (
    _blend,
    _chunked,
    _gold_index,
    _jax,
    _mm,
    _reddening_coefficients,
    _trend,
    _uniform_randoms,
)

rng = np.random.default_rng(3)
ra, dec, mask = _uniform_randoms(6_000_000, rng)
maps = load_sp_maps(); cond = conditions(ra, dec, maps)
ok = np.all([np.isfinite(v) for v in cond.values()], axis=0); ra, dec = ra[ok], dec[ok]; cond = {k: v[ok] for k, v in cond.items()}
tr = np.load(WORK / "train.npz")
r_b = _reddening_coefficients({k: tr[k] for k in [f"ext_{b}" for b in BANDS] + ["ebv"]})
# Balrog's applied extinction, averaged per nside-1024 pixel
inj = _mm("fiducial_injections"); ira, idec = np.asarray(inj["ra"]), np.asarray(inj["dec"]); iext = np.asarray(inj["ext"])
ipix = hp.ang2pix(NSIDE_SP, ira, idec, lonlat=True); npx = hp.nside2npix(NSIDE_SP)
cnt = np.bincount(ipix, minlength=npx)
ext_map = np.stack([np.bincount(ipix, iext[:, i], minlength=npx) / np.maximum(cnt, 1) for i in range(4)], -1)
# fall back to nside-256 averages where a 1024 pixel has no injections
pix = hp.ang2pix(NSIDE_SP, ra, dec, lonlat=True)
has = cnt[pix] > 0
print("randoms with Balrog ext available", has.mean(), flush=True)
gold = _gold_index()
pops = {"tier0": np.nonzero(tr["tier"] == 0)[0], "all": np.arange(len(tr["tier"]))}
variants = {}
for popname, pop in pops.items():
    draw = pop[rng.integers(0, len(pop), len(ra))]
    base = {k: tr[k][draw] for k in TRUTH_INPUTS}
    base.update(cond)
    for extname in ("csfd", "balrog"):
        cols = dict(base)
        if extname == "csfd":
            cols.update({f"ext_{b}": r_b[b] * cond["ebv"] for b in BANDS})
        else:
            cols.update({f"ext_{b}": np.where(has, ext_map[pix, i], r_b[b] * cond["ebv"]) for i, b in enumerate(BANDS)})
        add_margins(cols)
        variants[(popname, extname)] = cols
blend = _blend(ra, dec, variants[("tier0", "csfd")]["mag_i"], gold)
blend_all = _blend(ra, dec, variants[("all", "csfd")]["mag_i"], gold)
jax = _jax()
from narcissus.observe import transfer

pixT = hp.ang2pix(NSIDE_TREND, ra, dec, lonlat=True); nT = hp.nside2npix(NSIDE_TREND)
n_rand = np.bincount(pixT, minlength=nT).astype(float)
theta, phi = hp.pix2ang(NSIDE_TREND, np.arange(nT)); regions = hp.ang2pix(NSIDE_JK, theta, phi)
sp_pix = {k: np.bincount(pixT, cond[k], minlength=nT) / np.maximum(n_rand, 1) for k in ("ebv", "depth_r", "depth_i", "stars")}
models = [transfer.load(str(MAGLIM_PATH).format(b)).detection for b in range(N_MAGLIM_BINS)]
out = {}
for (popname, extname), cols in variants.items():
    cols.update(blend if popname == "tier0" else blend_all)
    inp = {k: np.asarray(cols[k], np.float32) for k in INPUTS}
    tot = np.zeros(nT)
    for det in models:
        fn = jax.jit(lambda x, det=det: transfer.detection_probability(det, x))
        p = _chunked(lambda s: np.asarray(fn({k: v[s] for k, v in inp.items()})), len(ra))
        tot += np.bincount(pixT, p, minlength=nT)
    out[f"{popname}_{extname}"] = {k: _trend(sp_pix[k], n_rand, tot, n_rand, regions)[1].round(3).tolist() for k in sp_pix}
    print(popname, extname, json.dumps(out[f"{popname}_{extname}"]), flush=True)
