"""What hidden blends do to redshift bins, counts and magnification, from Euclid Q1's galaxies merged at UNIONS's seeing.

Each photometric bin's mean redshift is found three ways: with the light-weighted redshift of everything a detection holds, with that
of its brightest galaxy (what a spectrum gives), and from unblended galaxies of the same colors (what a calibration sample without
blends gives)."""
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from fields import DATA
from narcissus.observe.blends import merge_unresolved, merged_mean, merged_sum

EDGES = np.array([0.10, 0.38, 0.55, 0.75, 1.20])
DEPTH = np.array([23.6, 24.5, 24.2, 23.3, 23.4])  # u g r i z, 5 sigma
ZBINS = np.arange(0, 6.01, 0.1)

a = pq.read_table(DATA / "q1/edfn_mer_ugrizYJH.parquet").to_pandas().drop_duplicates("object_id")
z = pq.read_table(DATA / "q1/edfn_phz.parquet", columns=["object_id", "phz_median"]).to_pandas()
m = pq.read_table(DATA / "q1/edfn_mer_morph.parquet", columns=["object_id", "sersic_re", "sersic_q"]).to_pandas()
a = a.merge(z, on="object_id").merge(m, on="object_id", how="left")
F = a[["fu", "fg", "fr", "fi", "fz"]].to_numpy(float)
ok = np.isfinite(F).all(1) & (F[:, 2] > 0) & (a.phz_median > 0) & (a.phz_median < 6) & (a.point_like_prob.fillna(0) < 0.9)
a, F = a[ok].reset_index(drop=True), F[ok]
ra, dec, zt = a.ra.to_numpy(), a.dec.to_numpy(), a.phz_median.to_numpy()
hlr = np.clip(np.nan_to_num(a.sersic_re * np.sqrt(a.sersic_q), nan=0.25), 0.05, 1.5)
mag = 23.9 - 2.5 * np.log10(F[:, 2])
xy = np.column_stack([(ra - 270) * np.cos(np.radians(66)), dec - 66]) * 3600
patch = np.unique(np.floor(xy / 300).astype(int), axis=0, return_inverse=True)[1].ravel()
sigma = 10 ** (-0.4 * (DEPTH - 23.9)) / 5
print(len(a), "galaxies with r <", mag.max().round(2), "in", patch.max() + 1, "patches of 5 arcmin")


def colors(flux, noise):
    f = flux + sigma * noise
    s = np.arcsinh(f / (2 * sigma))
    return np.column_stack([s[:, [0, 1, 3, 4]] - s[:, [2]], 0.5 * s[:, 2]])


def run(seeing, seed=0, spread=0.0, light=True):
    """``spread`` [arcsec] moves every galaxy at random, which leaves only chance pairs. Without ``light``, the same pairs are flagged
    and nothing is merged: what remains belongs to the galaxies of close pairs, or to Euclid's photometry of them, not to blending."""
    rng = np.random.default_rng(seed)
    move = spread / 3600 * np.random.default_rng(100 + seed).standard_normal((2, len(ra)))
    host = merge_unresolved(ra + move[0] / np.cos(np.radians(dec)), dec + move[1], mag, hlr, seeing, rng)
    own = host == np.arange(len(host))
    flux = merged_sum(host, F) if light else F
    members = merged_sum(host, np.ones(len(host)))
    z_light = np.where(own, np.nan_to_num(merged_mean(host, F[:, 2], zt)), np.nan)
    noise = rng.standard_normal(F.shape)
    C, C0 = colors(flux, noise), colors(F, noise)
    r = 23.9 - 2.5 * np.log10(np.maximum(flux[:, 2] + sigma[2] * noise[:, 2], 1e-3))
    sample = own & (r > 20) & (r < 24.2)
    # Photo-z: the median redshift of the 25 nearest unblended galaxies in color, never the galaxy itself or its own patch.
    clean = np.flatnonzero(sample & (members == 1))
    tree = cKDTree(C[clean])
    rows = np.flatnonzero(sample)
    near = clean[tree.query(C[rows], 60)[1]]
    other = patch[near] != patch[rows][:, None]
    zp, same, like = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros((len(rows), 25), int)
    for i in range(len(rows)):
        n = near[i][other[i]][:25]
        zp[i], same[i] = np.median(zt[n]), zt[n].mean()
        like[i, : len(n)] = n
    zp0 = np.zeros(len(rows))
    near0 = clean[tree.query(C0[rows], 60)[1]]
    for i in range(len(rows)):
        zp0[i] = np.median(zt[near0[i][patch[near0[i]] != patch[rows[i]]][:25]])
    return dict(rows=rows, zp=zp, zp0=zp0, same=same, z1=zt[rows], zl=z_light[rows], blend=members[rows] > 1, host=host, own=own, like=like)


def nz_change(d, times=None):
    """Change of each bin's n(z), as fractions of the bin per 0.1 in redshift: light against brightest, and blends against unblended.

    ``times`` is how often each patch of sky counts, for a bootstrap."""
    r, host = d["rows"], d["host"]
    times = np.ones(patch.max() + 1) if times is None else times
    W, Wall = times[patch[r]].astype(float), times[patch].astype(float)
    b, h = np.digitize(d["zp"], EDGES) - 1, lambda v, w: np.histogram(v, ZBINS, weights=w)[0]
    f, tot = F[:, 2], merged_sum(d["host"], F[:, 2])
    which = np.full(len(host), -1)
    which[r] = b
    out = np.zeros((2, 4, len(ZBINS) - 1))
    for i in range(4):
        k = b == i
        held = which[host] == i
        out[0, i] = (h(zt[held], Wall[host[held]] * f[held] / tot[host[held]]) - h(d["z1"][k], W[k])) / W[k].sum()
        gap = lambda q: (h(d["z1"][q], W[q]) - h(zt[d["like"][q]].ravel(), np.repeat(W[q], 25)) / 25) / W[q].sum()
        out[1, i] = W[k & d["blend"]].sum() / W[k].sum() * (gap(k & d["blend"]) - gap(k & ~d["blend"]))
    return out


def summary(d):
    b = np.digitize(d["zp"], EDGES) - 1
    p = patch[d["rows"]]
    n_patch = patch.max() + 1

    def stats(w):
        out = []
        for i in range(4):
            k = b == i
            W, B = w[k], d["blend"][k]
            mean = lambda v: (W * v[k]).sum() / W.sum()
            hide = (W * B).sum() / W.sum()
            light = mean(d["zl"]) - mean(d["z1"])
            # Blends' own redshift against unblended galaxies of their colors, with what unblended galaxies show against theirs taken off.
            gap = d["z1"][k] - d["same"][k]
            lack = hide * ((W * B * gap).sum() / (W * B).sum() - (W * ~B * gap).sum() / (W * ~B).sum())
            out.append([hide, light, lack])
        return np.array(out)

    full = stats(np.ones(len(p)))
    rng = np.random.default_rng(1)
    boot = np.array([stats(np.bincount(rng.integers(0, n_patch, n_patch), minlength=n_patch)[p].astype(float)) for _ in range(200)])
    return full, boot


changes = {}
for seeing in (0.6, 0.7, 0.9):
    runs = [run(seeing, k) for k in range(4)]
    S = [summary(d) for d in runs]
    full, boot = np.mean([s[0] for s in S], 0), np.mean([s[1] for s in S], 0)
    err = boot.std(0)
    print(f"\nseeing {seeing}: bin, share hiding a companion, shift of mean z: light against brightest; blends against unblended of the same colors")
    for i in range(4):
        print("  %d  %.3f   %+.4f +- %.4f   %+.4f +- %.4f" % (i + 1, full[i, 0], full[i, 1], err[i, 1], full[i, 2], err[i, 2]))
    apart = [run(seeing, k, spread=10.0) for k in range(4)]
    draws = np.random.default_rng(2).multinomial(patch.max() + 1, np.full(patch.max() + 1, 1 / (patch.max() + 1)), size=40)
    for name, R in ((str(seeing), runs), (f"{seeing} same pairs, not merged", [run(seeing, k, light=False) for k in range(4)]), (f"{seeing} chance pairs", apart)):
        changes[name] = np.mean([nz_change(d) for d in R], 0)
        changes[f"{name} bootstrap"] = np.array([np.mean([nz_change(d, w) for d in R], 0) for w in draws])
    share = lambda R: np.mean([[d["blend"][np.digitize(d["zp"], EDGES) - 1 == i].mean() for i in range(4)] for d in R], 0)
    print("  share hiding a companion by bin", share(runs).round(4), "; with chance pairs only", share(apart).round(4))
    d = runs[0]
    moved = np.digitize(d["zp"], EDGES) != np.digitize(d["zp0"], EDGES)
    print("  blends that change bin because of the hidden light: %.2f (noise is the same)" % moved[d["blend"]].mean())
    lost = ~d["own"] & (mag > 20) & (mag < 24.2)
    front = lost & (zt[d["host"]] < zt - 0.1)
    n = ((mag > 20) & (mag < 24.2)).sum()
    print("  galaxies of r 20-24.2 with no detection of their own: %.4f, of which behind a galaxy in front %.4f" % (lost.sum() / n, front.sum() / n))
    # Number counts under a magnification of everything beyond z = 0.5 by 1 +- 2 kappa, kappa = 0.05.
    kappa, count = 0.05, {}
    for merged in (True, False):
        for s in (1, -1):
            mu = np.where(zt > 0.5, 1 + 2 * s * kappa, 1.0)
            M = mag - 2.5 * np.log10(mu)
            h = merge_unresolved(ra, dec, M, hlr, seeing, np.random.default_rng(5)) if merged else np.arange(len(M))
            f = merged_sum(h, 10 ** (-0.4 * M))
            own = h == np.arange(len(M))
            faint = -2.5 * np.log10(np.maximum(f, 1e-30))
            count[merged, s] = (own & (zt > 0.5) & (faint < 24.2)).sum()
    slope = lambda q: np.log(count[q, 1] / count[q, -1]) / (2 * kappa)
    print("  dlnN/dkappa beyond z 0.5: %.3f with merging, %.3f without" % (slope(True), slope(False)))

np.savez("logs/nz_changes.npz", zbins=ZBINS, **changes)
