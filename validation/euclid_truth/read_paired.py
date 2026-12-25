"""Shear bias and measured properties of the five versions of each galaxy in `paired_shapes.py`'s table, compared galaxy by galaxy."""
import sys

from astropy.table import Table
import numpy as np

ARMS = ("real", "scene", "sersic", "bulgedisk", "control")
SHEAR = 0.02
t = Table.read(sys.argv[1])
r = np.array(t["result"], float)  # galaxy, noise, arm, orientation, shear, (g1, g2, R11, T, s2n, flux, Tpsf)
rng = np.random.default_rng(0)
boot = [rng.integers(len(t), size=len(t)) for _ in range(500)]


def sums(x, keep):
    """Per galaxy and arm: the shear signal, the metacalibration response, and the number kept, over both turns."""
    g, R = np.where(keep, x[..., 0], 0), np.where(keep, x[..., 2], 0)
    return g[..., 0].sum(2), g[..., 1].sum(2), R.sum((2, 3)), keep[..., 0].sum(2), keep[..., 1].sum(2)


def bias(parts, i):
    gp, gm, R, np_, nm = (p[i].sum(0) for p in parts)
    return (gp / np_ - gm / nm) / (2 * SHEAR) / (R / (np_ + nm)) - 1


def report(name, x, keep, select):
    parts = [p[select] for p in sums(x, keep)]
    n = select.sum()
    m = bias(parts, np.arange(n))
    b = np.array([bias(parts, i[i < n] if n == len(t) else np.random.default_rng(k).integers(n, size=n)) for k, i in enumerate(boot)])
    err = b.std(0)
    line = "  ".join(f"{a} {v*1e3:+6.1f}±{e*1e3:4.1f}" for a, v, e in zip(ARMS, m, err))
    d = lambda a, c: f"{ARMS[a]}-{ARMS[c]} {(m[a]-m[c])*1e3:+6.1f}±{(b[:,a]-b[:,c]).std()*1e3:4.1f}"
    print(f"{name} (n={n})\n   m [1e-3]: {line}\n   {d(0,4)}   {d(4,2)}   {d(0,2)}   {d(3,2)}   {d(1,0)}")


ok = np.isfinite(r).all(-1)
print("fits that failed, per arm:", (~ok).sum((0, 1, 3, 4)))
every = ok.all((1, 2, 3, 4))
size = r[..., 3] / r[..., 6]
lonely = np.array(t["neighbour"]) > 4
print("\nwithout noise, all galaxies whose fits worked in every version")
clean, noisy = r[:, 0], r[:, 1]
yes = np.ones(clean.shape[:-1], bool)
for name, s in (("all", every), ("mag < 22.5", every & (t["mag"] < 22.5)), ("22.5-24.5", every & (t["mag"] > 22.5)), ("no neighbour in 4\"", every & lonely)):
    report(name, clean, yes, np.asarray(s))
print("\nwith UNIONS noise, S/N > 10 and T/Tpsf > 0.5")
cut = ok[:, 1] & (noisy[..., 4] > 10) & (size[:, 1] > 0.5)
report("all", noisy, cut, np.ones(len(t), bool))
print("\nfrom noiseless images, medians per arm; ratios are medians over galaxies")
c = clean[every].mean((2, 3))
for k, n in ((3, "T"), (2, "R11"), (5, "flux")):
    print(n, dict(zip(ARMS, np.median(c[..., k], 0).round(4))), "real/sersic", np.median(c[:, 0, k] / c[:, 2, k]).round(4), "real/control", np.median(c[:, 0, k] / c[:, 4, k]).round(4), "bulgedisk/sersic", np.median(c[:, 3, k] / c[:, 2, k]).round(4))
e = np.hypot(*(clean[every][:, :, 0, :, k].mean(-1) for k in (0, 1)))
print("rms |e|", dict(zip(ARMS, np.sqrt((e**2).mean(0) / 2).round(4))))
de = clean[every][:, :, 0, :, :2].mean(2)
for a, b_ in ((0, 2), (4, 2), (3, 2), (1, 0)):
    d = de[:, a] - de[:, b_]
    print(f"shape change per component {ARMS[a]}-{ARMS[b_]}: 68% {np.percentile(np.abs(d), 68):.4f}")
print("kept by the cuts, share of draws:", dict(zip(ARMS, cut.mean((0, 2, 3)).round(3))))
