"""m1 and m2 of noiseless galaxies with each run's fitted PSFs. Errors: bootstrap over exposures.

    psf_only_summary.py FILE.npz ...      files of psf_only.py"""
import sys

import numpy as np
f = [np.load(p) for p in sys.argv[1:]]
exp = np.concatenate([np.full(len(q["ccd"]), i) for i, q in enumerate(f)])
fit, mom = (np.concatenate([q[k] for q in f]) for k in ("fit", "moments"))
ok = (fit[..., 2] == 0).all((1, 2, 3, 4)) & np.isfinite(mom).all((1, 2))
print(len(f), "exposures,", len(ok), "galaxies,", ok.sum(), "used; chips left out", sum(len(q["left"]) for q in f))
exp, fit, mom = exp[ok], fit[ok], mom[ok]
g, r = fit[..., 0], fit[..., 1]
sig = (g[..., 0] - g[..., 1]).mean(-1) / 0.05  # galaxy, psf, comp
res = r.mean((-1, -2))
n = len(f)
draws = np.vstack([np.ones(n), np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), 4000)])
tot = lambda v: np.tensordot(draws, np.array([v[exp == i].sum(0) for i in range(n)]), 1)
m = 1e3 * (tot(sig) / tot(res) - 1)
show = lambda v: f"{v[0]:+7.2f} +- {v[1:].std():.2f}"
for v, name in enumerate(("true", "older", "new")):
    d = m[:, v] - m[:, 0] * (v > 0)
    print(f"{name:6s} {'m' if v == 0 else 'm - m(true)'}: m1 {show(d[:, 0])}  m2 {show(d[:, 1])}  m1-m2 {show(d[:, 0] - d[:, 1])}")
d = m[:, 2] - m[:, 1]
print(f"new - older: m1 {show(d[:, 0])}  m2 {show(d[:, 1])}  mean {show(d.mean(1))}  m1-m2 {show(d[:, 0] - d[:, 1])}")
N = tot(np.ones(len(mom)))[:, None]
T = 100 * (mom[:, 1:, 2] / mom[:, :1, 2] - 1)
de = 1e3 * (mom[:, 1:, :2] - mom[:, :1, :2])
t = tot(T) / N
print("PSF area - true, %: older", show(t[:, 0]), " new", show(t[:, 1]), " new - older", show(t[:, 1] - t[:, 0]))
e = tot(de.reshape(len(de), -1)) / N
print("PSF ellipticity - true, 1e-3: older e1", show(e[:, 0]), "e2", show(e[:, 1]), " new e1", show(e[:, 2]), "e2", show(e[:, 3]))
p2 = tot(mom[:, 0, :2] ** 2) / N
print("mean square ellipticity of the true PSF, 1e-3:", 1e3 * p2[0])
