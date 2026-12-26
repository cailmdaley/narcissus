"""Pairs split, and detections that hide a companion, on the sky and by the rule: ``figure.py OUT.png logs/A.npz logs/B.npz ...``"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pool import shares

plt.style.use("docs/assets/narcissus.mplstyle")
T = [np.load(p) for p in sys.argv[2:]]
cat = lambda f: np.concatenate([f(t) for t in T])
near, s, p = cat(lambda t: t["mag"][t["c"]] < 24.5), cat(lambda t: t["s"]), cat(lambda t: t["model"])
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
edges = np.array([0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
x = 0.5 * (edges[1:] + edges[:-1])
bins = [near & (s >= lo) & (s < hi) for lo, hi in zip(edges, edges[1:])]
for q, label, marker, dx in (("sky", "UNIONS images", "o", -0.01), ("drawn", "images drawn by Narcissus", "s", 0.01)):
    one, two = cat(lambda t: t[q][t["b"]] | t[q][t["c"]]), cat(lambda t: t[q][t["b"]] & t[q][t["c"]])
    f, n = np.array([two[k & one].mean() for k in bins]), np.array([(k & one).sum() for k in bins])
    a.errorbar(x + dx, f, np.sqrt(np.maximum(f * (1 - f), 1 / n) / n), fmt=marker, ms=5, capsize=2, label=label, mfc="none" if q == "drawn" else None)
a.plot(x, [p[k].mean() for k in bins], color="k", label="rule")
a.set(xlabel="separation [arcsec]", ylabel="pairs detected as two galaxies", ylim=(-0.03, 1))
a.legend(loc="upper left")
r = np.array([shares(t, False) for t in T], float)
seeing = np.array([float(t["seeing"]) for t in T])
f = r[:, 0] / r[:, 1]
b.errorbar(seeing, 100 * f, 100 * np.sqrt(f * (1 - f) / r[:, 1]), fmt="o", ms=5, capsize=2, label="UNIONS images")
b.plot(seeing + 0.004, 100 * r[:, 4] / r[:, 5], "kD", ms=5, mfc="none", label="rule, on Euclid's catalog of the field")
b.set(xlabel="seeing [arcsec]", ylabel="detections that hide a companion [%]", ylim=(0, None))
b.legend(loc="lower right")
fig.savefig(sys.argv[1], dpi=160)
