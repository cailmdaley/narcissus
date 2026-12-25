"""The part of a bin's shear bias that comes from the r noise, by giving the bins another r noise.

    other_noise.py OBJECTS BINS.json BUNDLE.npz OUT.json --draws 4 -j 16

The shapes and the r flux on the tile hold the same noise. Here the r flux of each galaxy is replaced by what its g, i and z fluxes and its true
colors predict, plus noise drawn from the quoted error, the same under both shears; then photo-z and bins are made again. Nothing else
differs, so the bias with the galaxies' own noise minus that with the other noise is what the shared noise does. Two parts are given, whose sum
is the bias: "crossing", galaxies that change bin with the shear, and "response", what the shapes of the galaxies in a bin do under the
sky's shear and not between the metacalibrated images. The mean of all galaxies is taken off the second.
OBJECTS and BINS.json are those of `bin_bias.py`; it uses the galaxies found under both opposite shears."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from bin_bias import NEAR_EDGE, PAIRS, load, membership, nmad, with_photoz
from objects import BANDS, photoz
from score import CELLS, G, error
from shapepipe.modules.frostz_package.frostz import load_bundle

COLUMNS = [f"{q}_{b}" for q in ("FLUX_SW", "FLUXERR_SW", "OK") for b in BANDS] + ["FLUX_GAAP_r"]


def predicted(d, side, prefix="FLUX_SW"):
    """r flux from the g, i and z fluxes and the true colors, weighted by their errors."""
    top = below = 0
    for b in "giz":
        color = 10 ** (0.4 * (d[f"true_{b}"] - d["true_MAG"])).to_numpy()
        flux, err = (d[f"{q}_{b}{side}"].to_numpy() * color for q in (prefix, prefix.replace("FLUX", "FLUXERR")))
        w = np.where((d[f"OK_{b}{side}"] == 1) & (err > 0), 1 / err**2, 0)
        top, below = top + w * np.nan_to_num(flux), below + w
    return top / np.where(below > 0, below, np.nan)


def redshifts(d, bundle, workers, noise=None):
    """Photo-z under each of the two shears, with the r flux as measured or with other ``noise`` in units of its error."""
    out = []
    for side in ("", "_other"):
        e = d[[c + side for c in COLUMNS]].set_axis(COLUMNS, axis=1)
        if noise is not None:
            r = predicted(d, side) + noise * e["FLUXERR_SW_r"]
            e["FLUX_GAAP_r"] *= r / e["FLUX_SW_r"]
            e["FLUX_SW_r"] = r
        e["Z_PHOT"] = photoz(bundle, e, "FLUX_SW", workers)
        out.append(with_photoz(e, "Z_PHOT"))
    return out


def parts(d, z, edges, R, clip):
    """Sums over each bin: crossing, response, and the weight they are divided by."""
    first = (d["shear"] == PAIRS[0][0]).to_numpy()
    pick = lambda k: np.where(first, d[f"{k[0]}1{k[1:]}"], d[f"{k[0]}2{k[1:]}"])
    P, P_other, W = pick("P"), pick("P_other"), ((d["W"] + d["W_other"]) / 2).to_numpy()
    y = (P - P_other) / (2 * G) - (pick("M") + pick("M_other")) / 2
    y -= W * y.sum() / W.sum()
    here, there = (membership(v, edges, NEAR_EDGE) for v in z)
    middle, change = (z[0] + z[1]) / 2, z[0] - z[1]
    limited = np.zeros((len(d), 5))
    for e, edge in enumerate(edges):
        m = np.isfinite(middle) & (abs(middle - edge) < NEAR_EDGE)
        limited[m, e] = np.clip(change[m], -clip * nmad(change[m]), clip * nmad(change[m])) / (2 * NEAR_EDGE)
    m = (here + there) / 2
    return np.stack([((P + P_other) / 2)[:, None] * (limited[:, :-1] - limited[:, 1:]) / (2 * G), y[:, None] * m, W[:, None] * m * R])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", type=Path), p.add_argument("bins", type=Path), p.add_argument("bundle"), p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--clip", type=float, nargs="+", default=[5, 20])
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    bundle, found = load_bundle(a.bundle), json.loads(a.bins.read_text())
    edges, R, n = np.array(found["edges"]), np.array(found["responses"]), len(found["tiles"]) * CELLS**2
    d = load(a.objects, found["tiles"], "Z_PHOT", also=[*COLUMNS, "M1", "M2"])
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0) & np.isfinite(d["true_i"])].reset_index(drop=True)
    near, cell = (np.fmin(d["neighbor"], d["neighbor_other"]) < 2).to_numpy(), d["cell"].to_numpy()
    own = redshifts(d, bundle, a.j)
    others = [redshifts(d, bundle, a.j, np.random.default_rng(k).standard_normal(len(d))) for k in range(a.draws)]
    used, record = np.bincount(cell, minlength=n) > 0, {}
    print(f"{len(found['tiles'])} tiles, {len(d)} pairs of objects")

    def biases(table):
        """Crossing, response and their sum, x1000, in full and with each patch of sky deleted."""
        s = np.stack([np.stack([np.bincount(cell, v, n) for v in part.T], 1) for part in table])  # part, patch, bin
        f = lambda t: 1e3 * np.stack([t[0], t[1], t[0] + t[1]]) / t[2]
        return f(s.sum(1)), np.stack([f(s.sum(1) - s[:, i]) for i in range(n)], 1)

    for clip in a.clip:
        with_own, with_other = parts(d, own, edges, R, clip), np.mean([parts(d, z, edges, R, clip) for z in others], 0)
        for label, on in (("all", np.ones(len(d), bool)), ("no neighbor within 2 arcsec", ~near), ("neighbor within 2 arcsec", near)):
            cut = np.where(on, 1, 0)[:, None] * np.array([1, 1, 0])[:, None, None] + np.array([0, 0, 1])[:, None, None]
            x, y = biases(with_own * cut), biases(with_other * cut)
            print(f"\n{label}, changes of photo-z pulled in to {clip:g} sigma")
            for name, v, left in (("own noise", *x), ("another noise", *y), ("own - another", x[0] - y[0], x[1] - y[1])):
                for i, part in enumerate(("crossing", "response", "both")):
                    e = error(left[i], used)
                    record[f"{label} | {clip:g} | {part} | {name}"] = [v[i].tolist(), e.tolist()]
                    print(f"  {part + ', ' + name:28s}" + "  ".join(f"{q:+6.2f} +- {r:4.2f}" for q, r in zip(v[i], e)))
    a.out.write_text(json.dumps(record, indent=1))
