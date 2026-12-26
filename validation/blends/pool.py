"""Pool the fields of `sky.py`: ``python validation/blends/pool.py logs/A.npz logs/B.npz ...``"""
import sys

import numpy as np


def shares(t, faint):
    out = []
    keep = np.ones(len(t["b"]), bool) if faint else t["mag"][t["c"]] < 24.5
    n = len(t["primary"])
    for q in ("sky", "drawn"):
        saw, hid = t[q], np.zeros(n, bool)
        hid[t["b"][keep & (saw[t["b"]] != saw[t["c"]])]] = True  # with no detection of either, nothing is hidden in one
        use = t["primary"] & (saw | hid)
        out += [hid[use].sum(), use.sum()]
    own, hid = t["primary"] & (t["host"] == np.arange(n)), np.zeros(n, bool)
    hid[t["b"][keep & (t["host"][t["c"]] == t["b"])]] = True
    return out + [hid[own].sum(), own.sum()]


if __name__ == "__main__":
    T = [np.load(p) for p in sys.argv[1:]]
    cat = lambda f: np.concatenate([f(t) for t in T])
    near = cat(lambda t: t["mag"][t["c"]] < 24.5)
    s, p = cat(lambda t: t["s"]), cat(lambda t: t["model"])
    print("sep       n    " + "  ".join(f"{q:>15}" for q in ("sky", "drawn", "model")))
    for lo, hi in zip((0.5, 1.0, 1.2, 1.4, 1.6, 1.8), (1.0, 1.2, 1.4, 1.6, 1.8, 2.0)):
        k = near & (s >= lo) & (s < hi)
        out = []
        for q in ("sky", "drawn"):
            use = k & cat(lambda t: t[q][t["b"]] | t[q][t["c"]])
            v = cat(lambda t: t[q][t["b"]] & t[q][t["c"]])[use]
            out.append(f"{v.mean():.3f} +- {(v.mean() * (1 - v.mean()) / len(v)) ** 0.5:.3f}")
        print(f"{lo:.1f}-{hi:.1f} {k.sum():5d}   " + "  ".join(out) + f"  {p[k].mean():.3f}")

    for faint, label in ((False, "companion brighter than r = 24.5"), (True, "any companion with a tenth of the light")):
        a = np.array([shares(t, faint) for t in T], float)
        f = a[:, ::2].sum(0) / a[:, 1::2].sum(0)
        e = (f * (1 - f) / a[:, 1::2].sum(0)) ** 0.5
        print("share that hides a", label + ":", "sky %.4f +- %.4f, drawn %.4f +- %.4f, model %.4f; model/sky %.3f, drawn/sky %.3f" % (f[0], e[0], f[1], e[1], f[2], f[2] / f[0], f[1] / f[0]))
        print("   per field model/sky", np.round(a[:, 4] / a[:, 5] / (a[:, 0] / a[:, 1]), 2), "drawn/sky", np.round(a[:, 2] / a[:, 3] / (a[:, 0] / a[:, 1]), 2), "seeing", [round(float(t["seeing"]), 2) for t in T])
