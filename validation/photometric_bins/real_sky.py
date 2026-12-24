"""The shear bias of photometric bins on the real sky, from simulated galaxies with other colors.

    real_sky.py OBJECTS BINS.json FROSTZ.py BUNDLE.npz OUT.json --real SAMPLE RUNDIR -j 16

A galaxy's photo-z follows its fluxes and errors in five bands, and the r magnitude of the prior. The bias of a bin is a sum of L x A over these
inputs and over cells of S/N, size and photo-z, one slice of photo-z around each edge of a bin:

A, how an input follows the shear: sum of (weighted shape x relative change of the input per unit shear) over sum of weights, from the simulated
   tiles. Changes beyond ``--clip`` sigma of their cell are pulled in to that.
L, how a bin's weight follows an input: change of the bin's weight per relative change of the input, over the bin's weight and response, from
   the galaxies that are binned. Each input of every galaxy moves by 5% either way and goes through frostz.

A second A holds what the r noise does to the response of a bin that nobody leaves (`noise_response`); the bias of a bin is the sum of both.

With L from the simulated galaxies the sum must agree with `bin_bias.py`; with L from real ones it is the bias on the sky. SAMPLE is a
calibrated run of sp_validation (`binned/`), RUNDIR the ShapePipe run it comes from. Errors are those of A."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree

from bin_bias import NEAR_EDGE, PAIRS, crossing, jackknife, load, membership, nmad, quantile_edges, with_photoz
from objects import BANDS, frostz, photoz
from score import CELLS, G, error, plane

STEP = 0.05


def inputs(prefix):
    """The inputs of the photo-z made from the fluxes called ``prefix``."""
    return [f"{prefix}_{b}" for b in BANDS] + [f"{prefix.replace('FLUX', 'FLUXERR')}_{b}" for b in BANDS] + ["FLUX_GAAP_r"] * (prefix != "FLUX_GAAP")


def scale(d, name, side=""):
    """What an input's change is relative to: the flux, or its error where that is larger; an error itself."""
    return np.maximum(d[name + side].to_numpy(), d[name.replace("FLUX_", "FLUXERR_") + side].to_numpy())


def cells(d, z, q):
    """4 x 4 cells of S/N and size, for each slice of photo-z."""
    i, j, k = (np.searchsorted(q[name], v) for name, v in (("snr", d["snr"]), ("size", d["size"]), ("z", np.nan_to_num(z))))
    return 5 * (4 * i + j) + k


def coupling(d, names, q, n, clip):
    """A for each cell and input, and the same with each patch of sky deleted."""
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0)]
    first = d["shear"] == PAIRS[0][0]
    P = np.where(first, d["P1"] + d["P1_other"], d["P2"] + d["P2_other"]) / 2
    W, cell = ((d["W"] + d["W_other"]) / 2).to_numpy(), cells(d, d["fixed"], q)
    at = d["cell"].to_numpy() * 80 + cell
    top = np.zeros((n * 80, len(names)))
    for j, name in enumerate(names):
        change = (d[name] - d[f"{name}_other"]).to_numpy() / ((scale(d, name) + scale(d, name, "_other")) / 2) / (2 * G)
        change = np.nan_to_num(change, posinf=0, neginf=0)
        for c in range(80):
            m = cell == c
            change[m] = np.clip(change[m], -clip * nmad(change[m]), clip * nmad(change[m]))
        top[:, j] = np.bincount(at, P * change, n * 80)
    ratio = lambda t, w: t / np.where(w > 0, w, 1)[:, None]
    return with_deletions(ratio, top.reshape(n, 80, -1), np.bincount(at, W, n * 80).reshape(n, 80))


def with_deletions(f, *sums):
    """``f`` of sums over patches of sky, and the same with each patch deleted."""
    totals = [v.sum(0) for v in sums]
    return f(*totals), np.array([f(*(t - v[i] for t, v in zip(totals, sums))) for i in range(len(sums[0]))])


def noise_response(d, names, q, n):
    """What the r noise does to the response inside a bin, as a second A.

    Metacalibration shears the noise with the image and cancels that, on average, by noise sheared the other way. In a bin that knows
    the noise of r, and not the added one, the average is broken. For a quantity y that follows a galaxy's inputs, the mean of y in a bin
    changes by L x mean of (y x noise of the input) (Stein's lemma). Here y is the change of the weighted shape per unit shear of the
    sky, less that between the metacalibrated images. The noise of an r flux is what it differs from the i flux by, given the true color;
    the noise of i is not in the shapes. The mean of y x noise is one number times the variance of the r flux, from its quoted error."""
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0)]
    first = d["shear"] == PAIRS[0][0]
    pick = lambda k: np.where(first, d[f"{k[0]}1{k[1:]}"], d[f"{k[0]}2{k[1:]}"])
    W, cell, patch = ((d["W"] + d["W_other"]) / 2).to_numpy(), cells(d, d["fixed"], q), d["cell"].to_numpy()
    y = (pick("P") - pick("P_other")) / (2 * G) - (pick("M") + pick("M_other")) / 2
    y -= W * y.sum() / W.sum()
    color = 10 ** (0.4 * (d["true_i"] - d["true_MAG"])).to_numpy()
    A, left = np.zeros((80, len(names))), np.zeros((n, 80, len(names)))
    for j, name in enumerate(names):
        if name[-1] == "r" and "ERR" not in name:
            noise = np.nan_to_num(np.mean([(d[name + s] - d[name[:-1] + "i" + s] * color) / scale(d, name, s) for s in ("", "_other")], 0)).clip(-1, 1)
            variance = np.nan_to_num((d[name.replace("FLUX_", "FLUXERR_")] / scale(d, name)).to_numpy()) ** 2
            slope = with_deletions(lambda a, b: a / b, np.bincount(patch, y * noise, n), np.bincount(patch, W * variance, n))
            by_cell = np.bincount(cell, W * variance, 80) / np.bincount(cell, W, 80).clip(1e-9)
            A[:, j], left[..., j] = slope[0] * by_cell, slope[1][:, None] * by_cell
            used = np.bincount(patch, minlength=n) > 0
            print(f"  {name}: true minus metacalibrated response changes by {slope[0]:+.2f} +- {error(slope[1], used):.2f} times the noise of the flux")
    return (A, left), y


def follow(d, names, prefix, bundle, edges, R, q, workers, most):
    """L for each bin, cell and input."""
    d = d.iloc[:: -(-len(d) // most)].reset_index(drop=True)
    z = "Z_GAAP" if prefix == "FLUX_GAAP" else "Z_PHOT"

    def bins(d):
        d[z] = photoz(bundle, d, prefix, workers)
        return membership(with_photoz(d, z), edges, NEAR_EDGE)

    W, base = d["W"].to_numpy(), bins(d)
    cell, total = cells(d, d[z], q), W @ base
    L = np.zeros((4, 80, len(names)))
    for j, name in enumerate(names):
        both = []
        for sign in (1, -1):
            moved = d.copy()
            for column in [name] + [name + "2"] * (name[-1] == "z" and name + "2" in d):  # both z bands move together
                moved[column] = d[column] + sign * STEP * scale(d, column)
            both.append(bins(moved))
        for k, v in enumerate((both[0] - both[1]).T):
            L[k, :, j] = np.bincount(cell, W * v, 80) / (2 * STEP * R[k] * total[k])
    return L


def real(sample, run):
    """One row per object of the calibrated real catalogue: photometry, summed weight, S/N and size."""
    d = ds.dataset(sorted((sample / "binned/catalogs/calibrated/dataset").rglob("Npix=*.parquet"))).to_table(columns=["OBJECT_ID", "w_score", "SNR", "SIZE_RATIO"]).to_pandas()
    d = d.groupby("OBJECT_ID").agg(W=("w_score", "sum"), snr=("SNR", "first"), size=("SIZE_RATIO", "first")).reset_index()
    columns = ["OBJECT_ID"] + [f"{q}_{b}" for q in ("FLUX_SW", "FLUXERR_SW", "FLUX_GAAP", "FLUXERR_GAAP", "OK") for b in (*BANDS, "z2")]
    tables = [pd.read_parquet(p, columns=columns) for p in sorted(run.glob("shard_*/products/tiles/*/*/tractor_phot-*.parquet"))]
    return d.merge(pd.concat(tables), on="OBJECT_ID", validate="1:1")


def held(d, y, edges, R, n):
    """The same as ``noise_response`` directly: sum of y over the galaxies of a bin that nobody leaves."""
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0)]
    m, W = membership(d["fixed"], edges, NEAR_EDGE), ((d["W"] + d["W_other"]) / 2).to_numpy()[:, None]
    return jackknife(np.hstack([y[:, None] * m, W * m]), d["cell"].to_numpy(), n, lambda s: 1e3 * s[:4] / (R * s[4:]))


def report(label, names, L, A, used, direct=None):
    """Bias of each bin and its error over patches of sky, in all and by input, x1000; its difference from ``direct`` if given."""
    full, left = 1e3 * np.einsum("kcj,cj->kj", L, A[0]), 1e3 * np.einsum("kcj,pcj->pkj", L, A[1])
    record = {}

    def line(name, v, e):
        print(f"  {name:28s}" + "  ".join(f"{x:+6.2f} +- {y:4.2f}" for x, y in zip(v, e)), flush=True)
        record[name] = [v.tolist(), e.tolist()]

    print(f"\n{label}, bias of the four bins x1000 (positive: the shear comes out high)")
    line("sum", full.sum(1), error(left.sum(2), used))
    groups = {"r flux": lambda s: s[-1] == "r" and "ERR" not in s, "other fluxes": lambda s: s[-1] != "r" and "ERR" not in s, "errors": lambda s: "ERR" in s}
    for name, belongs in groups.items():
        js = [j for j, s in enumerate(names) if belongs(s)]
        line(name, full[:, js].sum(1), error(left[..., js].sum(2), used))
    if direct:
        line("directly", *direct[:2])
        line("sum minus that, paired", full.sum(1) - direct[0], error(left.sum(2) - direct[2], used))
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", type=Path), p.add_argument("bins", type=Path, help="what bin_bias.py wrote for them")
    p.add_argument("frostz"), p.add_argument("bundle"), p.add_argument("out", type=Path)
    p.add_argument("--real", type=Path, nargs=2, metavar=("SAMPLE", "RUNDIR"))
    p.add_argument("--clip", type=float, nargs="+", default=[5, 20])
    p.add_argument("--most", type=int, default=250_000, help="move the inputs of at most so many objects, evenly drawn")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    bundle, found = frostz(a.frostz, a.bundle), json.loads(a.bins.read_text())
    prefix, edges, R = "FLUX_GAAP" if found["z"] == "Z_GAAP" else "FLUX_SW", np.array(found["edges"]), np.array(found["responses"])
    names = inputs(prefix)
    d = load(a.objects, found["tiles"], found["z"], also=dict.fromkeys([*names, "FLUXERR_GAAP_r", "FLUX_GAAP_i", "M1", "M2"]))
    n = len(found["tiles"]) * CELLS**2
    q = {k: np.quantile(d[k][d["W"] > 0], (0.25, 0.5, 0.75)) for k in ("snr", "size")} | {"z": (edges[1:] + edges[:-1]) / 2}
    s = d[(d["shear"] == PAIRS[0][0]) & (d["W"] > 0)]
    L = {"simulated": follow(s, names, prefix, bundle, edges, R, q, a.j, a.most)}
    r = real(*a.real)
    z = photoz(bundle, r, prefix, a.j)
    edges = quantile_edges(with_photoz(r.assign(**{found["z"]: z}), found["z"]), r["W"].to_numpy())
    print(f"{len(r)} real objects, edges {edges.round(3)}")
    q_real = q | {"z": (edges[1:] + edges[:-1]) / 2}
    L["real"] = follow(r, names, prefix, bundle, edges, R, q_real, a.j, a.most)
    record, direct = {}, crossing(d, np.array(found["edges"]), R, n, a.clip)
    used = np.bincount(d["cell"], minlength=n) > 0
    response, y = noise_response(d, names, q, n)
    for which in L:
        label = f"{which} galaxies, response inside the bins"
        record[label] = report(label, names, L[which], response, used, held(d, y, np.array(found["edges"]), R, n) if which == "simulated" else None)
    for clip in a.clip:
        A = coupling(d, names, q, n, clip)
        for which in L:
            label = f"{which} galaxies, changes pulled in to {clip:g} sigma"
            record[label] = report(label, names, L[which], A, used, direct[f"all | pulled in to {clip:g} sigma | sum"] if which == "simulated" else None)
            label += ", and response inside the bins"
            record[label] = report(label, names, L[which], tuple(x + y for x, y in zip(A, response)), used)
        np.savez(a.out.with_name(f"{a.out.stem}-{clip:g}.npz"), A=A[0], A_left=A[1], response=response[0], response_left=response[1], used=used, **L)
    a.out.write_text(json.dumps(record, indent=1))
