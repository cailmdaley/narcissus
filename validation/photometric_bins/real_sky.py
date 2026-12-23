"""The bias that galaxies changing bin cause on the real sky, from simulated galaxies with other colors.

    real_sky.py OBJECTS BINS.json BUNDLE.npz OUT.json --real SAMPLE RUNDIR --frostz frostz.py -j 16

A galaxy's photo-z has twelve inputs: the flux and error in five bands, and the r magnitude of the prior. How an input follows the
shear depends on a galaxy's size and S/N and hardly on its color, so it is measured on the simulated tiles, in cells of S/N, size
and whether another object lies within 3": A = sum of (weighted shape x relative change of the input per unit shear) / sum of weights.
Changes beyond 5 sigma are pulled in to that. How a bin's weight follows an input depends on the colors, so it is measured on the
galaxies that are binned: L = change of the bin's weight in a cell per relative change of the input, by moving that input of every
galaxy by 5% either way through frostz, over the bin's weight and response. The bias of a bin is the sum of L x A.

First for the simulated galaxies themselves, where it must agree with `bin_bias.py`, then for the real ones. SAMPLE is a
calibrated run of sp_validation (`binned/`, `sample/`), RUNDIR the ShapePipe run it comes from. Errors are those of A."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree

from bin_bias import NEAR_EDGE, PAIRS, load, membership, nmad, quantile_edges, with_photoz
from measure import SHEARS
from score import CELLS, G, error, plane

INPUTS = [f"FLUX_SW_{b}" for b in "ugriz"] + [f"FLUXERR_SW_{b}" for b in "ugriz"] + ["FLUX_GAAP_r"]
STEP, CLOSE = 0.05, 3.0
PHOTOMETRY = [f"{q}_{b}" for q in ("FLUX_SW", "FLUXERR_SW", "FLUX_GAAP", "OK") for b in ("u", "g", "r", "i", "z", "z2")]


def scale(d, name, side=""):
    """What an input's change is relative to: the flux, or its error where that is larger; an error itself."""
    return np.maximum(d[name + side].to_numpy(), d[name.replace("FLUX_", "FLUXERR_") + side].to_numpy())


def cells(d, q):
    """5 x 5 cells of S/N and size, for objects without and with another object close by."""
    i, j = (np.searchsorted(q[k], d[k]) for k in ("snr", "size"))
    return i * 5 + j + 25 * (d["next_object"].to_numpy() < CLOSE)


def coupling(d, q, n):
    """A for each patch of sky, cell and input, as numerators and weights: ``(patch, cell, input)`` and ``(patch, cell)``."""
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0)]
    first = d["shear"] == PAIRS[0][0]
    P = np.where(first, d["P1"] + d["P1_other"], d["P2"] + d["P2_other"]) / 2
    W, cell = ((d["W"] + d["W_other"]) / 2).to_numpy(), cells(d, q)
    at = d["cell"].to_numpy() * 50 + cell
    top = np.zeros((n * 50, len(INPUTS)))
    for j, name in enumerate(INPUTS):
        b = name.split("_")[-1]
        change = (d[name] - d[f"{name}_other"]).to_numpy() / ((scale(d, name) + scale(d, name, "_other")) / 2) / (2 * G)
        change[~((d[f"OK_{b}"] == 1) & (d[f"OK_{b}_other"] == 1) & np.isfinite(change))] = 0
        for c in range(50):
            m = cell == c
            change[m] = np.clip(change[m], -5 * nmad(change[m]), 5 * nmad(change[m]))
        top[:, j] = np.bincount(at, P * change, n * 50)
    return top.reshape(n, 50, -1), np.bincount(at, W, n * 50).reshape(n, 50)


def follow(d, bundle, edges, R, q, workers, most):
    """L for each bin, cell and input, and the share of the weight that each bin holds."""
    d = d.iloc[:: -(-len(d) // most)].reset_index(drop=True)
    flux, err, ok = (np.stack([d[f"{k}_{b}"].to_numpy(float) for b in ("u", "g", "r", "i", "z", "z2")], 1) for k in ("FLUX_SW", "FLUXERR_SW", "OK"))
    mag = 23.9 - 2.5 * np.log10(np.where((ok[:, 2] == 1) & (d["FLUX_GAAP_r"] > 0), d["FLUX_GAAP_r"], np.nan))
    W, cell = d["W"].to_numpy(), cells(d, q)

    def bins(flux, err, mag):
        z = bundle.fit(flux, err, ok == 1, mag, n_workers=workers, backend="numba")["Z_PHOT"]
        moved = pd.DataFrame({"z": z} | {f"{k}_{b}": v[:, i] for k, v in (("FLUX_SW", flux), ("FLUXERR_SW", err), ("OK", ok == 1)) for i, b in enumerate("ugriz")})
        return membership(with_photoz(moved, "z"), edges, NEAR_EDGE)

    base = W @ bins(flux, err, mag)
    L = np.zeros((4, 50, len(INPUTS)))
    for j, name in enumerate(INPUTS):
        both = []
        for sign in (1, -1):
            f, e, m = flux.copy(), err.copy(), mag
            if name == "FLUX_GAAP_r":
                m = mag - 2.5 * np.log10(1 + sign * STEP)
            else:
                i = "ugriz".index(name[-1])
                for i in [i] + [5] * (i == 4):  # both z bands move together
                    if name.startswith("FLUXERR"):
                        e[:, i] *= 1 + sign * STEP
                    else:
                        f[:, i] += sign * STEP * np.maximum(flux[:, i], err[:, i])
            both.append(bins(f, e, m))
        for k, v in enumerate((both[0] - both[1]).T):
            L[k, :, j] = np.bincount(cell, W * v, 50) / (2 * STEP * R[k] * base[k])
        print(f"    {name} moved", flush=True)
    return L, base / W.sum()


def real(sample, run):
    """One row per object of the calibrated real catalogue: photometry, summed weight, S/N, size, distance to the next object."""
    d = ds.dataset(sorted((sample / "binned/catalogs/calibrated/dataset").rglob("Npix=*.parquet"))).to_table(columns=["OBJECT_ID", "w_score", "SNR", "SIZE_RATIO", "TOM_BIN_ID"]).to_pandas()
    d = d.groupby("OBJECT_ID").agg(W=("w_score", "sum"), snr=("SNR", "first"), size=("SIZE_RATIO", "first"), bin=("TOM_BIN_ID", "first")).reset_index()
    tables = []
    for path in sorted(run.glob("shard_*/products/tiles/*/*/final_cat-*.hdf5")):
        tile = path.parent.name
        with h5py.File(path) as f:
            i = np.unique(f["NUMBER"][:], return_index=True)[1]
            o, ra, dec = (f[k][:][i] for k in ("OBJECT_ID", "XWIN_WORLD", "YWIN_WORLD"))
        xy = plane(np.median(ra), np.median(dec)).all_world2pix(np.stack([ra, dec], 1), 0) * 3600
        t = pd.DataFrame(dict(OBJECT_ID=o, next_object=cKDTree(xy).query(xy, k=2)[0][:, 1]))
        for kind, columns in (("tractor_phot", PHOTOMETRY + ["FLUXERR_GAAP_r"]), ("frostz_sed", ["Z_PHOT"])):
            t = t.merge(pd.read_parquet(path.parent / f"{kind}-{tile}.parquet", columns=["OBJECT_ID", *columns]), on="OBJECT_ID", validate="1:1")
        tables.append(t)
    return d.merge(pd.concat(tables), on="OBJECT_ID", validate="1:1")


def report(label, L, A, weights, n):
    """Bias of each bin and its error over patches of sky, in all and by input, x1000."""
    total = lambda t, w: 1e3 * np.einsum("kcj,cj->kj", L, t / np.where(w > 0, w, 1)[:, None])
    full, used = total(A.sum(0), weights.sum(0)), weights.sum(1) > 0
    left = np.array([total(A.sum(0) - A[i], weights.sum(0) - weights[i]) for i in range(n)])
    line = lambda name, v, e: print(f"  {name:28s}" + "  ".join(f"{x:+6.2f} +- {y:4.2f}" for x, y in zip(v, e)))
    print(f"\n{label}, bias of the four bins x1000 (not corrected: positive means the shear comes out high)")
    groups = {"sum": range(11), "r flux": [2], "r error": [7], "r magnitude of the prior": [10], "fluxes in u, g, i, z": [0, 1, 3, 4], "errors in u, g, i, z": [5, 6, 8, 9]}
    record = {}
    for name, js in groups.items():
        v, e = full[:, list(js)].sum(1), error(left[..., list(js)].sum(2), used)
        line(name, v, e)
        record[name] = [v.tolist(), e.tolist()]
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", type=Path), p.add_argument("bins", type=Path, help="what bin_bias.py wrote for them"), p.add_argument("bundle"), p.add_argument("out", type=Path)
    p.add_argument("--real", type=Path, nargs=2, metavar=("SAMPLE", "RUNDIR")), p.add_argument("--frostz", type=Path, help="ShapePipe's frostz.py")
    p.add_argument("--most", type=int, default=250_000, help="move the inputs of at most so many objects, evenly drawn")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("frostz", a.frostz)
    frostz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frostz)
    bundle = frostz.load_bundle(a.bundle)
    found = json.loads(a.bins.read_text())
    tiles = found["tiles"]
    d = load(a.objects, tiles, "Z_PHOT", also=[*INPUTS, "FLUXERR_GAAP_r", *(f"OK_{b}" for b in "ugriz")])
    n = len(tiles) * CELLS**2
    q = {k: np.quantile(d[k][d["W"] > 0], np.linspace(0, 1, 6)[1:-1]) for k in ("snr", "size")}
    A, weights = coupling(d, q, n)
    print("A, all cells together:", dict(zip(INPUTS, (A.sum((0, 1)) / weights.sum()).round(3))))

    s = d[(d["shear"] == SHEARS[0]) & (d["W"] > 0)]
    for k in ("FLUX_SW_z2", "FLUXERR_SW_z2", "FLUX_GAAP_z2", "OK_z2"):
        s[k] = 0.0
    L, share = follow(s, bundle, found["edges"], found["responses"], q, a.j, a.most)
    record = {"simulated": report("Simulated galaxies", L, A, weights, n), "simulated, direct": found["all | pulled in to 5 sigma | sum"]}
    print("  bin_bias.py, pulled in     " + "  ".join(f"{v:+6.2f} +- {e:4.2f}" for v, e in zip(*record["simulated, direct"])))

    r = real(*a.real)
    edges = quantile_edges(with_photoz(r, "Z_PHOT"), r["W"].to_numpy())
    responses = json.loads((a.real[0].parents[1] / "results/sky50-bins.json").read_text())["cron"]["R"]
    print(f"\n{len(r)} real objects, edges {edges.round(3)}")
    L, share = follow(r, bundle, edges, [responses[str(k)] for k in (1, 2, 3, 4)], q, a.j, a.most)
    record["real"] = report("Real galaxies", L, A, weights, n)
    a.out.write_text(json.dumps(record, indent=1))
