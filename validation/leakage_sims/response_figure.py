"""How far a galaxy's shape follows an error of its PSF model, by size and S/N.

    response_figure.py COEFFICIENTS.json OUT.png     COEFFICIENTS.json from `response_fit.py`"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(Path(__file__).parents[2] / "docs/assets/narcissus.mplstyle")
r = json.load(open(sys.argv[1]))
size, snr = np.array((0.4, 0.55, 0.7, 0.9, 1.2, 1.7, 2.4, 3.6, 9.0)), np.array((10, 13, 17, 25, 40, 80, 500))
c, e, f = (np.array(r[k]).reshape(len(size) - 1, len(snr) - 1) for k in ("cells", "cells_err", "cells_fit"))
mid = np.sqrt(size[1:] * size[:-1])
fig, ax = plt.subplots(figsize=(6.6, 4.1))
for k, col, lab in ((0, "C1", "S/N 10–13"), (2, "C3", "S/N 17–25"), (5, "C0", "S/N above 80")):
    ax.errorbar(mid * (1 + 0.012 * (k - 2)), c[:, k], e[:, k], fmt="o", color=col, label=lab)
    ax.plot(mid, f[:, k], color=col, lw=1.2, alpha=0.7)
ax.set(xscale="log", xlabel=r"galaxy size, $T/T_{\rm PSF}$", ylabel="shape change per unit PSF error, β", ylim=(0, 3.4))
ax.set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"]); ax.minorticks_off()
ax.legend()
fig.savefig(sys.argv[2], dpi=150)
