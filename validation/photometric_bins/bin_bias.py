"""Shear bias of the four photometric bins, and how much of it comes from galaxies that change bin with the shear.

    bin_bias.py SET RUN OBJECTS OUT.json [--z Z_PHOT] -j 16

OBJECTS are the tables of `objects.py`. Two assignments of the same galaxies are compared: "own", the photo-z that ShapePipe
gives an object in each simulation, as on the sky; and "fixed", the mean of the two photo-z it gets at opposite shears, which
no galaxy can change with the shear. The bias of the first minus that of the second is what crossing the edges costs.
Bins and their rule are the survey's: equal shear weight between 0.1 and 1.2, S/N of 1 in g, r, i and z.

1. m of each bin from sp_validation's `shear_bias(across=True)`, every row of an object included, and the paired difference.
2. The same difference averaged over edges within 0.05 of the real ones: less noise, the same expectation where the bias
   varies slowly with redshift. Then with every change of photo-z beyond 5 or 20 sigma pulled in to that: less noise again, and
   biased by what the large changes do. Split into the part that follows the galaxy's true shape and the part that follows
   the noise in its measured shape, and into galaxies with and without a neighbor within 2".
Errors delete one 5' cell of sky at a time from all simulations at once."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import pandas as pd

from measure import SHEARS, tasks
from objects import catalogue, selected
from score import CELLS, G, SELECTION, error, read
from sp_validation import response
from sp_validation.nz.calibration import quantile_edges as sp_quantile_edges

RANGE, NEAR_EDGE = (0.1, 1.2), 0.05
PAIRS = (("1p2z", "1m2z"), ("1z2p", "1z2m"))  # opposite shears, along component 1 and along component 2
nmad = lambda v: 1.4826 * np.median(abs(v - np.median(v)))


def with_photoz(d, z):
    """Column ``z`` where the survey's rule lets an object into a bin, NaN elsewhere."""
    flux = "FLUX_GAAP" if z == "Z_GAAP" else "FLUX_SW"
    ok = d[[f"OK_{b}" for b in "ugriz"]].all(axis=1) & np.isfinite(d[z])
    for b in "griz":
        ok &= d[f"{flux}_{b}"] >= d[f"{flux.replace('FLUX', 'FLUXERR')}_{b}"]
    return np.where(ok, d[z], np.nan)


def load(folder, tiles, z, also=()):
    """Every object under every shear, with its photo-z, and the columns ``also``, in the simulation of opposite shear."""
    pieces = []
    for tile in tiles:
        for pair in PAIRS:
            a, b = (pd.read_parquet(folder / f"{tile}_{s}.parquet").assign(tile=tile, shear=s) for s in pair)
            for d in (a, b):
                d["z"] = with_photoz(d, z)
                d["order"] = d.sort_values("FLUX_SW_r", ascending=False).groupby("main").cumcount()
                d.loc[d["main"] < 0, "order"] = -1
            for d, other in ((a, b), (b, a)):
                there = other[other["order"] == 0].set_index("main")
                i = there.index.get_indexer(d["main"])
                matched = (d["order"] == 0).to_numpy() & (i >= 0)
                for k in ("z", "P1", "P2", "W", "neighbor", "snr", "size", *also):
                    d[f"{k}_other"] = np.where(matched, there[k].to_numpy()[i], np.nan)
                d["matched"] = matched
                d["fixed"] = np.where(matched, (d["z"] + d["z_other"]) / 2, d["z"])  # in a bin in both, or in none
                pieces.append(d)
    return pd.concat(pieces, ignore_index=True)


def quantile_edges(z, w):
    z_arr = np.asarray(z, float)
    return sp_quantile_edges(np.full((len(z_arr), 5), 20.0), z_arr, np.asarray(w, float), range=RANGE, count=4, offset=0.0)


def membership(z, edges, width):
    """Share of the edges within ``width`` that put each object in each bin; 0 or 1 for ``width`` 0."""
    z = np.nan_to_num(np.asarray(z), nan=-9)[:, None]
    above = (z >= edges) * 1.0 if width == 0 else np.clip((z - edges + width) / (2 * width), 0, 1)
    return above[:, :-1] - above[:, 1:]


def sums(job):
    """sp_validation's sums over each bin of one tile under one shear, for both assignments."""
    path, truth, cfg, tile, tiles, bins = job
    rows = read(path)
    keep, cell = selected(rows, dict(np.load(truth)), json.loads(Path(cfg).read_text()), tile, tiles)
    weighting = response.Weighting.from_config(SELECTION["metacal"])
    at = pd.Index(bins["OBJECT_ID"]).get_indexer(rows["OBJECT_ID"])
    return {(name, k): weighting.accumulate(rows, preselection=keep & (bins[name].to_numpy()[at] == k), groups=cell) for name in ("own", "fixed") for k in range(4)}


def measured(sims, table):
    """m averaged over the two components, and the response the bin's shear is divided by."""
    b = response.shear_bias({0: sims[:2], 1: sims[2:]}, G, table, across=True)
    return np.array([(b["m1"] + b["m2"]) / 2, np.mean([np.trace(response.estimate(s, table)["joint"]) / 2 for s in sims]) / (1 + G**2)])


def bin_scores(jobs, tiles, pool):
    table = response.Weighting.from_config(SELECTION["metacal"]).fixed
    done, labels = list(pool.map(sums, [j for _, j in jobs])), np.arange(len(tiles) * CELLS**2)
    out = {}
    for name in ("own", "fixed"):
        for k in range(4):
            sims = [response.Sums.gather([d[name, k] for (s, _), d in zip(jobs, done) if s == shear], labels) for shear in SHEARS]
            occupied = sum(s.arrays["count"].sum((0, 2)) for s in sims) > 0
            full = measured([s.total() for s in sims], table)
            left = [measured(four, table) if on else full for on, four in zip(occupied, zip(*(s.deletions() for s in sims)))]
            out[name, k] = full, np.array(left), occupied
    return out


def jackknife(values, cell, n, f):
    """``f`` of the summed columns of ``values``, its error over cells, and what it is with each cell deleted."""
    per_cell = np.stack([np.bincount(cell, v, n) for v in values.T], 1)
    used = np.bincount(cell, minlength=n) > 0
    total = per_cell.sum(0)
    left = np.array([f(total - c) for c in per_cell])
    return f(total), error(left, used), left


def crossing(d, edges, R, n_cells, clips=(5, 20)):
    """The bias from changes of bin, by galaxies and part, x1000: ``{(galaxies, how, part): (four bins, errors, cells deleted)}``."""
    d = d[d["W"] > 0]
    own, fixed = (membership(d[k], edges, NEAR_EDGE) for k in ("z", "fixed"))
    sign = np.where(d["shear"].isin([p[0] for p in PAIRS]), 1, -1)[:, None]
    P = np.where(d["shear"].isin(PAIRS[0]), d["P1"], d["P2"])[:, None]
    P_other = np.where(d["shear"].isin(PAIRS[0]), d["P1_other"], d["P2_other"])[:, None]
    true = np.where(d["shear"].isin(PAIRS[0]), d["true_G1"], d["true_G2"])[:, None]
    W, cell = d["W"].to_numpy()[:, None], d["cell"].to_numpy()
    both = (d["matched"] & np.isfinite(d["z"]) & np.isfinite(d["z_other"]) & np.isfinite(d["true_G1"]) & ~d["star"]).to_numpy()
    near = (np.fmin(d["neighbor"], d["neighbor_other"]) < 2).to_numpy()

    # The mean of the shapes at the two shears, over what follows the true shape in 5 x 5 cells of S/N and size.
    mean = np.where(both[:, None], (P + np.nan_to_num(P_other)) / 2, 0)
    follows = np.zeros_like(mean)
    where = [np.nanmean(d[[k, f"{k}_other"]].to_numpy(), 1) for k in ("snr", "size")]
    q = [np.searchsorted(np.nanquantile(v[both], np.linspace(0, 1, 6)[1:-1]), v) for v in where]
    for group in (near, ~near):
        for i in range(5):
            for j in range(5):
                m = both & group & (q[0] == i) & (q[1] == j)
                follows[m] = true[m] * (mean[m] * true[m]).sum() / (true[m] ** 2).sum()

    # Changes of photo-z through each edge, pulled in to so many sigma.
    middle, change = ((d["z"] + d["z_other"]) / 2).to_numpy(), ((d["z"] - d["z_other"]) * sign[:, 0]).to_numpy()
    changes = {}
    for clip in clips:
        limited = np.zeros((len(d), 5))
        for e, edge in enumerate(edges):
            m = both & (abs(middle - edge) < NEAR_EDGE)
            limited[m, e] = np.clip(change[m], -clip * nmad(change[m]), clip * nmad(change[m])) / (2 * NEAR_EDGE)
        changes[f"pulled in to {clip:g} sigma"] = limited[:, :-1] - limited[:, 1:]
    changes["every change"] = np.where(both[:, None], sign * (own - membership(d["z_other"], edges, NEAR_EDGE)), 0)

    # Each pair of objects enters once from either side, so half of a pair's change belongs to each row.
    out = {}
    for label, on in (("all", np.ones(len(d), bool)), ("no neighbor within 2 arcsec", ~near), ("neighbor within 2 arcsec", near)):
        half = on[:, None]
        columns = {"every change, direct": (sign * P - G * R * W) * (own - fixed)}  # without the bin's own mean shear
        for how, moved in changes.items():
            columns |= {(how, part): v * moved / 2 for part, v in (("sum", mean), ("true shape", follows), ("noise", mean - follows))}
        for name, v in columns.items():
            f = lambda s: 1e3 * s[:4] / (2 * G * R * s[4:])  # s[4:] is a bin's weight in two simulations, one for each component
            out[" | ".join((label, *([name] if isinstance(name, str) else name)))] = jackknife(np.hstack([half * v, half * W * fixed / 2]), cell, n_cells, f)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("run"), p.add_argument("objects", type=Path), p.add_argument("out", type=Path)
    p.add_argument("--z", default="Z_PHOT", help="column with the photo-z: Z_PHOT, or Z_GAAP from Gaussian-aperture fluxes")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    run = a.set / "runs" / a.run
    work = {(t, task[2]): task for task in tasks(run) for t in task[1]}
    tiles = sorted(t for t in {t for t, _ in work} if all((a.objects / f"{t}_{s}.parquet").exists() for s in SHEARS))
    d = load(a.objects, tiles, a.z)
    edges = quantile_edges(d["fixed"].to_numpy(), d["W"].to_numpy())
    d["own"], d["fixed_bin"] = (np.where(m.any(1), m.argmax(1), -1) for m in (membership(d[k], edges, 0) > 0 for k in ("z", "fixed")))
    moved = d["matched"] & (d["W"] > 0) & np.isfinite(d["fixed"])
    there = membership(d["z_other"], edges, 0)
    changed = (membership(d["z"], edges, 0) != there).any(1)
    print(f"{len(tiles)} tiles, edges {edges.round(3)}, {int((d['own'] >= 0)[d['W'] > 0].sum() / 4)} objects in bins per simulation; "
          f"{100 * changed[moved].mean():.2f}% of objects with a photo-z at both shears change bin")
    record = dict(tiles=tiles, edges=edges.tolist(), z=a.z)
    with ProcessPoolExecutor(a.j) as pool:
        jobs = []
        for (tile, shear), task in work.items():
            if tile in tiles:
                m = (d["tile"] == tile) & (d["shear"] == shear)
                bins = d.loc[m, ["OBJECT_ID", "own", "fixed_bin"]].rename(columns={"fixed_bin": "fixed"})
                jobs.append((shear, (catalogue(run, task, tile), a.set / f"truth/{task[0]}.npz", a.set / f"blocks/{task[0]}.json", tile, tiles, bins)))
        s = bin_scores(jobs, tiles, pool)
    print("\nm of each bin x1000, sp_validation's estimator with the survey's cuts and weights")
    line = lambda name, v, e: print(f"  {name:66s}" + "  ".join(f"{x:+6.2f} +- {y:4.2f}" for x, y in zip(v, e)))
    for name in ("own", "fixed", "own - fixed"):
        if name == "own - fixed":
            v = [s["own", k][0][0] - s["fixed", k][0][0] for k in range(4)]
            e = [error(s["own", k][1] - s["fixed", k][1], s["own", k][2] | s["fixed", k][2])[0] for k in range(4)]
        else:
            v, e = [s[name, k][0][0] for k in range(4)], [error(s[name, k][1], s[name, k][2])[0] for k in range(4)]
        v, e = 1e3 * np.array(v), 1e3 * np.array(e)
        line({"own": "bins from each simulation's photo-z", "fixed": "bins from the mean of the two photo-z"}.get(name, "difference: what crossing costs"), v, e)
        record[name] = [v.tolist(), e.tolist()]
    R = np.array([s["fixed", k][0][1] for k in range(4)])
    record["responses"] = R.tolist()
    print(f"  responses {R.round(3)}\n\nThe same difference, edges averaged within {NEAR_EDGE}")
    for name, (v, e, _) in crossing(d, edges, R, len(tiles) * CELLS**2).items():
        line(name, v, e)
        record[name] = [v.tolist(), e.tolist()]
    a.out.write_text(json.dumps(record, indent=1))
