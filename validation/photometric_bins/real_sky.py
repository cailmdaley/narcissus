"""The shear bias of photometric bins on the real sky.

    real_sky.py OBJECTS BINS.json FROSTZ.py BUNDLE.npz OUT.json --real SAMPLE RUNDIR -j 16

Simulated galaxies are bluer than real ones, so their bins are others. But how fluxes and errors follow the shear depends on size and S/N, not
on color. So this is measured on the simulated tiles, in a few numbers, and applied to the photometry of real galaxies. The bias has three parts:

- shape: every flux and error changes with the shear by (a x the galaxy's true shape), relative to itself. Galaxies change bin, and their shapes
  with them;
- noise: likewise by (b x the noise in its measured shape), because the r noise in the shape also sets the size and the r flux;
- response: the shape of a galaxy responds to the sky's shear by s x (the relative noise of its r flux) more than to the shear between the
  metacalibrated images. That averages out over all galaxies, but not in a bin that knows the noise.

a and b are quadratic in the logs of S/N and size, for each flux and error; s is linear in the log of size. Each real galaxy borrows the true shape and the shape noise of a
simulated one of like S/N and size. The same for simulated galaxies must agree with `bin_bias.py` (shape, noise) and `other_noise.py` (response).
SAMPLE is a calibrated run of sp_validation (`binned/`), RUNDIR the ShapePipe run it comes from. Errors leave out one tenth of the simulated sky at a time."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree

from bin_bias import NEAR_EDGE, PAIRS, load, membership, nmad, quantile_edges, with_photoz
from objects import BANDS, frostz, photoz
from other_noise import COLUMNS, predicted
from score import CELLS, G

FLUXES = [c for c in COLUMNS if not c.startswith("OK")]
GROUPS = 10
LEVELS = np.log([[7, 200], [0.4, 5]])  # S/N and size where the quadratics are used; beyond, the values at the border


def simulated(folder, tiles):
    """One row per galaxy found under both opposite shears: its true shape, shape noise, and mean photometry with its changes."""
    d = load(folder, tiles, "Z_PHOT", also=dict.fromkeys([*COLUMNS, "FLUXERR_GAAP_r", "M1", "M2"]))
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0) & np.isfinite(d["true_i"]) & np.isfinite(d["fixed"])].reset_index(drop=True)
    first = (d["shear"] == PAIRS[0][0]).to_numpy()
    pick = lambda k: np.where(first, d[f"{k[0]}1{k[1:]}"], d[f"{k[0]}2{k[1:]}"])
    s = pd.DataFrame(dict(cell=d["cell"], w=(d["W"] + d["W_other"]) / 2, true=np.where(first, d["true_G1"], d["true_G2"]), z=d["fixed"]))
    for k in ("snr", "size"):
        s[k] = d[[k, f"{k}_other"]].where(lambda v: v > 0).mean(axis=1)
    s["shape"] = (pick("P") + pick("P_other")) / 2 / s["w"]
    y = (pick("P") - pick("P_other")) / (2 * G) - (pick("M") + pick("M_other")) / 2
    s["excess"] = y / s["w"] - y.sum() / s["w"].sum()
    s["r_noise"] = np.nan_to_num(np.mean([(d[f"FLUX_SW_r{k}"] - predicted(d, k)) / d[f"FLUXERR_SW_r{k}"] for k in ("", "_other")], 0))
    for c in [*FLUXES, "FLUXERR_GAAP_r"]:
        s[c], s[f"change_{c}"] = (d[c] + d[f"{c}_other"]) / 2, (d[c] - d[f"{c}_other"]) / 2
    for b in BANDS:
        s[f"OK_{b}"] = d[f"OK_{b}"]
    s = s[np.isfinite(s["snr"]) & np.isfinite(s["size"])].reset_index(drop=True)
    level = s.groupby([pd.qcut(s["snr"], 10, labels=False), pd.qcut(s["size"], 5, labels=False)])["r_noise"].transform("median")
    s["r_noise"] = (s["r_noise"] - level).clip(-4, 4)
    return s


def real(sample, run):
    """One row per object of the calibrated real catalog: photometry, summed weight, S/N and size."""
    d = ds.dataset(sorted((sample / "binned/catalogs/calibrated/dataset").rglob("Npix=*.parquet"))).to_table(columns=["OBJECT_ID", "w_score", "SNR", "SIZE_RATIO"]).to_pandas()
    d = d.groupby("OBJECT_ID").agg(w=("w_score", "sum"), snr=("SNR", "first"), size=("SIZE_RATIO", "first")).reset_index()
    columns = ["OBJECT_ID", "FLUX_GAAP_r"] + [f"{q}_{b}" for q in ("FLUX_SW", "FLUXERR_SW", "OK") for b in (*BANDS, "z2")]
    tables = [pd.read_parquet(p, columns=columns) for p in sorted(run.glob("shard_*/products/tiles/*/*/tractor_phot-*.parquet"))]
    return d.merge(pd.concat(tables), on="OBJECT_ID", validate="1:1")


def quadratic(d):
    x, y = (2 * (np.log(d[k]).clip(*lim) - lim.mean()) / np.ptp(lim) for k, lim in zip(("snr", "size"), LEVELS))
    return np.stack([np.ones(len(d)), x, y, x * x, x * y, y * y], 1)


def slopes(value, error, change, terms, clip):
    """Least-squares coefficients of change / value on ``terms``, with changes beyond ``clip`` sigma of the fit pulled in to that."""
    size = np.hypot(error, 0.05 * value)
    X, Y = terms * (value / size)[:, None], change / size
    fit, y = np.zeros(X.shape[1]), Y
    for _ in range(5):
        rest = Y - X @ fit
        width = clip * nmad(rest)
        y = X @ fit + np.clip(rest, -width, width)
        fit = np.linalg.lstsq(X, y, rcond=None)[0]
    return fit


def measure(s, clip):
    """a, b and s, and how the measured shape follows the true one."""
    q = quadratic(s)
    follows = np.linalg.lstsq(q * s[["true"]].to_numpy(), s["shape"], rcond=None)[0]
    noise = s["shape"].to_numpy() - s["true"].to_numpy() * (q @ follows)
    terms = np.hstack([q * s[["true"]].to_numpy(), q * noise[:, None]])
    ab = {}
    for c in FLUXES:
        error = s[c] if "ERR" in c else s[c.replace("FLUX_", "FLUXERR_")]
        ab[c] = slopes(s[c].to_numpy(), error.to_numpy(), s[f"change_{c}"].to_numpy(), terms, clip).reshape(2, 6)
    relative = (s["FLUXERR_SW_r"] / np.fmax(s["FLUX_SW_r"], s["FLUXERR_SW_r"])).to_numpy()
    by_size, w = q[:, [0, 2]], s["w"].to_numpy()[:, None]
    y = (s["excess"] * s["r_noise"] * relative).to_numpy()
    response = np.linalg.solve((w * by_size * relative[:, None] ** 2).T @ by_size, (w * by_size).T @ y)
    return dict(follows=follows, ab=ab, response=response)


def bias(m, d, like, bundle, edges, R, workers):
    """The three parts in each bin, x1000, for galaxies ``d`` with the true shapes and shape noise of the simulated galaxies ``like``."""
    q, w = quadratic(d), d["w"].to_numpy()[:, None]
    true = like["true"].to_numpy() * (quadratic(like) @ m["follows"])
    noise = like["shape"].to_numpy() - true

    def bins(relative):
        e = d.copy()
        for c, change in relative.items():
            for column in [c] + [f"{c}2"] * (f"{c}2" in e):  # both z bands move together
                e[column] *= 1 + change
        e["Z_PHOT"] = photoz(bundle, e, "FLUX_SW", workers)
        return membership(with_photoz(e, "Z_PHOT"), edges, NEAR_EDGE)

    r_noise = np.random.default_rng(0).standard_normal(len(d)) * (d["FLUXERR_SW_r"] / np.fmax(d["FLUX_SW_r"], d["FLUXERR_SW_r"])).to_numpy()
    moves = [(true / (2 * G), {c: like["true"].to_numpy() * (q @ v[0]) for c, v in m["ab"].items()}), (noise / (2 * G), {c: noise * (q @ v[1]) for c, v in m["ab"].items()}),
             (q[:, [0, 2]] @ m["response"] * r_noise / 2, {"FLUX_SW_r": r_noise, "FLUX_GAAP_r": r_noise})]
    out = []
    for shape, relative in moves:
        up, down = bins(relative), bins({c: -v for c, v in relative.items()})
        out.append(1e3 * (w * shape[:, None] * (up - down)).sum(0) / (R * (w * (up + down) / 2).sum(0)))
    return np.array([*out, np.sum(out, 0)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", type=Path), p.add_argument("bins", type=Path, help="what bin_bias.py wrote for them")
    p.add_argument("frostz"), p.add_argument("bundle"), p.add_argument("out", type=Path)
    p.add_argument("--real", type=Path, nargs=2, metavar=("SAMPLE", "RUNDIR"))
    p.add_argument("--clip", type=float, nargs="+", default=[5, 20], help="pull changes of a flux beyond so many sigma in to that")
    p.add_argument("--most", type=int, default=100_000, help="use at most so many simulated and so many real galaxies, evenly drawn")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    bundle, found = frostz(a.frostz, a.bundle), json.loads(a.bins.read_text())
    edges, R = np.array(found["edges"]), np.array(found["responses"])
    s = simulated(a.objects, found["tiles"])
    group = s["cell"].to_numpy() * GROUPS // (len(found["tiles"]) * CELLS**2)
    drawn = lambda d, most=a.most: d.iloc[:: -(-len(d) // most)].reset_index(drop=True)
    r = drawn(real(*a.real))
    r["Z_PHOT"] = photoz(bundle, r, "FLUX_SW", a.j)
    r["z"] = with_photoz(r, "Z_PHOT")
    real_edges = quantile_edges(r["z"].to_numpy(), r["w"].to_numpy())
    r = r[np.isfinite(r["z"])].reset_index(drop=True)
    print(f"{len(s)} simulated galaxies, {len(r)} real ones with edges {real_edges.round(3)}")
    at = lambda d: np.log(d[["snr", "size"]].to_numpy())
    tree, record = cKDTree(at(s)), {}
    for clip in a.clip:
        full, left = measure(s, clip), [measure(s[group != g], clip) for g in range(GROUPS)]
        spread = lambda v: np.sqrt((GROUPS - 1) / GROUPS * ((v - v.mean(0)) ** 2).sum(0))
        ends = np.array([[1, -1], [1, 1]]) @ np.array([full["response"], *(m["response"] for m in left)]).T
        print(f"\nchanges of fluxes pulled in to {clip:g} sigma; the response follows the r noise by "
              + ", ".join(f"{v[0]:+.2f} +- {spread(v[1:]):.2f} at size {z:g}" for v, z in zip(ends, np.exp(LEVELS[1]))))
        for which, d, e in (("simulated", drawn(s), edges), ("real", r, real_edges)):
            like = s.iloc[tree.query(at(d), k=20, workers=-1)[1][np.arange(len(d)), np.random.default_rng(1).integers(20, size=len(d))]].reset_index(drop=True)
            v = bias(full, d, like, bundle, e, R, a.j)
            few = np.arange(0, len(d), 4)
            err = spread(np.array([bias(m, d.iloc[few].reset_index(drop=True), like.iloc[few].reset_index(drop=True), bundle, e, R, a.j) for m in left]))
            print(f"{which} galaxies, bias of the four bins x1000 (positive: the shear comes out high)")
            for part, x, y in zip(("shape", "noise", "response", "sum"), v, err):
                record[f"{which} | {clip:g} | {part}"] = [x.tolist(), y.tolist()]
                print(f"  {part:10s}" + "  ".join(f"{i:+6.2f} +- {j:4.2f}" for i, j in zip(x, y)), flush=True)
    a.out.write_text(json.dumps(record, indent=1))
