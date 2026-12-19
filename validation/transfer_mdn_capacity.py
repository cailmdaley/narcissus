"""Faint-end fidelity of the mixture density network against its size and training length (validation/results/transfer_mdn_capacity.json)."""
import json
import sys
import time

import jax
import numpy as np

sys.path.insert(0, "validation")
from validate_transfer import *
from validate_transfer import _chunked, _columns, conditional_quantiles

from narcissus.observe import transfer

tr = np.load(WORK / "train.npz"); te = np.load(WORK / "test.npz")
det, ydet = tr["detected"], te["detected"]
xin = {k: v[det] for k, v in _columns(tr, INPUTS).items()}
out = {k: tr[f"out_{k}"] for k in OUTPUTS}
xte = {k: v[ydet] for k, v in _columns(te, INPUTS).items()}
ote = {k: te[f"out_{k}"] for k in OUTPUTS}
mag = te["mag_i"][ydet]
edges = np.arange(18.0, 25.51, 0.5)
for comps, hidden, steps, bs in [(8, (128,)*3, 80000, 8192), (16, (256,)*3, 160000, 8192), (16, (256,)*3, 320000, 16384)]:
    t = time.time()
    m = transfer.fit_measurement(xin, out, key=jax.random.key(1), n_components=comps, hidden=hidden, steps=steps, batch_size=bs)
    jax.block_until_ready(m.params); fit_s = time.time() - t
    f = jax.jit(lambda i, k: transfer.sample_measurement(m, i, key=k))
    s = _chunked(lambda sl: {k: np.asarray(v) for k, v in f({c: v[sl] for c, v in xte.items()}, jax.random.key(sl.start)).items()}, len(mag))
    g = jax.jit(lambda i, o: transfer.measurement_marginal_cdf(m, i, o))
    pit = _chunked(lambda sl: {k: np.asarray(v) for k, v in g({c: v[sl] for c, v in xte.items()}, {c: v[sl] for c, v in ote.items()}).items()}, len(mag))
    res = {"components": comps, "hidden": hidden, "steps": steps, "batch": bs, "fit_s": fit_s}
    faint = mag > 23.5
    for k in ("dmag_i", "dmag_z", "log_T_ratio", "log_flux_err_i"):
        qo, qe = conditional_quantiles(mag, ote[k], edges), conditional_quantiles(mag, s[k], edges)
        ok = np.all(np.isfinite(qo) & np.isfinite(qe), 1) & (edges[:-1] >= 23.5)
        p = np.sort(pit[k][faint]); n = len(p)
        res[k] = {"max_median_diff_faint": float(np.max(np.abs(qo[ok, 1] - qe[ok, 1]))),
                  "max_width_err_faint": float(np.max(np.abs((qe[ok, 2] - qe[ok, 0]) / (qo[ok, 2] - qo[ok, 0]) - 1))),
                  "pit_ks_faint": float(np.max(np.abs(p - (np.arange(n) + 0.5) / n))),
                  "pit_ks_all": float(np.max(np.abs(np.sort(pit[k]) - (np.arange(len(pit[k])) + 0.5) / len(pit[k]))))}
    print(json.dumps(res), flush=True)
