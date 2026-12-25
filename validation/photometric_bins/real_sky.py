"""The shear bias of photometric bins on the real sky.

    real_sky.py OBJECTS BUNDLE.npz OUT.json --real SAMPLE RUNDIR [--release PHOTOMETRY] [--cuts 10 0.707] [--edges 0.38 0.55 0.75] -j 16

Simulated galaxies are bluer than real ones, so their bins are others. But how fluxes and errors follow the shear depends on size and S/N, not
on color. So this is measured on the simulated tiles, in a few numbers, and applied to the photometry of real galaxies. The bias has three parts:

- shape: every flux and error changes with the shear by (a x the galaxy's true shape), relative to itself. Galaxies change bin, and their shapes
  with them;
- noise: likewise by (b x the noise in its measured shape), because the r noise in the shape also sets the size and the r flux;
- response: the shape of a galaxy responds to the sky's shear by s x (the relative noise of its r flux) more than to the shear between the
  metacalibrated images. That averages out over all galaxies, but not in a bin that knows the noise.

a and b are quadratic in the logs of S/N and size and differ between photo-z, for each flux and error; s is linear in the log of size. Each real galaxy borrows the true shape and the shape noise of a
simulated one of like S/N and size. The same for simulated galaxies must agree with `bin_bias.py` (shape, noise) and `other_noise.py` (response).
SAMPLE is a calibrated run of sp_validation (`binned/`), RUNDIR the ShapePipe run it comes from. With `--release`, the real galaxies have the fluxes of
the UNIONS photometry release, and OBJECTS are the tables of `release.py`.
Errors leave out one tenth of the simulated sky at a time."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from astropy.io import fits
from scipy.spatial import cKDTree

from bin_bias import NEAR_EDGE, PAIRS, RANGE, load, membership, nmad, quantile_edges, with_photoz
from objects import BANDS, photoz
from other_noise import predicted
from score import CELLS, G
from shapepipe.modules.frostz_package.frostz import load_bundle

GROUPS = 10
KNOTS = np.array([0.3, 0.5, 0.65, 0.9, 1.2])  # photo-z between which the slopes change linearly
LEVELS = np.log([[7, 200], [0.4, 5]])  # S/N and size where the quadratics are used; beyond, the values at the border


def names(flux):
    return list(dict.fromkeys([f"{q}_{b}" for q in (flux, flux.replace("FLUX", "FLUXERR")) for b in BANDS] + ["FLUX_GAAP_r"]))


def simulated(folder, tiles, flux, z):
    """One row per galaxy found under both opposite shears: its true shape, shape noise, and mean photometry with its changes."""
    d = load(folder, tiles, z, also=[*dict.fromkeys([*names(flux), "FLUXERR_GAAP_r"]), *(f"OK_{b}" for b in BANDS), "M1", "M2"])
    d = d[d["matched"] & d["shear"].isin([p[0] for p in PAIRS]) & (d["W"] + d["W_other"] > 0) & np.isfinite(d["true_i"]) & np.isfinite(d["fixed"])].reset_index(drop=True)
    first = (d["shear"] == PAIRS[0][0]).to_numpy()
    pick = lambda k: np.where(first, d[f"{k[0]}1{k[1:]}"], d[f"{k[0]}2{k[1:]}"])
    s = pd.DataFrame(dict(cell=d["cell"], w=(d["W"] + d["W_other"]) / 2, true=np.where(first, d["true_G1"], d["true_G2"]), z=d["fixed"], M=(pick("M") + pick("M_other")) / 2))
    for k in ("snr", "size"):
        s[k] = d[[k, f"{k}_other"]].where(lambda v: v > 0).mean(axis=1)
    s["shape"] = (pick("P") + pick("P_other")) / 2 / s["w"]
    y = (pick("P") - pick("P_other")) / (2 * G) - (pick("M") + pick("M_other")) / 2
    s["excess"] = y / s["w"] - y.sum() / s["w"].sum()
    s["r_noise"] = np.nan_to_num(np.mean([(d[f"{flux}_r{k}"] - predicted(d, k, flux)) / d[f"{flux.replace('FLUX', 'FLUXERR')}_r{k}"] for k in ("", "_other")], 0))
    for c in dict.fromkeys([*names(flux), "FLUXERR_GAAP_r"]):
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


def released(sample, folder, cuts, weight):
    """The same with the photometry of the release's object within 1", for rows of the sample beyond ``cuts`` in S/N and size, of weight ``weight``."""
    d = ds.dataset(sorted((sample / "binned/catalogs/calibrated/dataset").rglob("Npix=*.parquet"))).to_table(columns=["TILE_ID", "RA", "Dec", "SNR", "SIZE_RATIO"]).to_pandas()
    d = d[(d["SNR"] > cuts[0]) & (d["SIZE_RATIO"] > cuts[1])].rename(columns={"SNR": "snr", "SIZE_RATIO": "size"})
    out = []
    for tile, rows in d.groupby("TILE_ID"):
        t = fits.getdata(folder / f"UNIONS.{tile:07.3f}_SP_ugriz_photoz_ext.cat", "OBJECTS")
        flat = lambda ra, dec: 3600 * np.stack([(ra - rows["RA"].median()) * np.cos(np.deg2rad(rows["Dec"].median())), dec - rows["Dec"].median()], 1)
        far, k = cKDTree(flat(t["ALPHA_J2000"].astype(float), t["DELTA_J2000"].astype(float))).query(flat(rows["RA"].to_numpy(), rows["Dec"].to_numpy()))
        e, k = rows[far < 1].reset_index(drop=True), k[far < 1]
        for b in (*BANDS, "z2"):
            mag, f, ferr = (t[f"{q}_GAAP_{b}"][k].astype(float) for q in ("MAG", "FLUX", "FLUXERR"))
            good = (f > 0) & (mag < 90)
            unit = np.median(10 ** (0.4 * (23.9 - mag[good])) / f[good]) if good.any() else 0  # to microjansky, without extinction
            e[f"FLUX_GAAP_{b}"], e[f"FLUXERR_GAAP_{b}"], e[f"OK_{b}"] = f * unit, ferr * unit, (t[f"FLAG_GAAP_{b}"][k] == 0) & (ferr > 0) & (unit > 0) & np.isfinite(f)
        out.append(e.assign(Z_B=t["Z_B"][k].astype(float)))
    d = pd.concat(out, ignore_index=True)
    return d.assign(w=weight(d["snr"].to_numpy(), d["size"].to_numpy()))


def terms_of(d):
    """What the slopes are linear in: a quadratic in the logs of S/N and size, and steps in photo-z, alone and times the size."""
    x, y = (2 * (np.log(d[k]).clip(*lim) - lim.mean()) / np.ptp(lim) for k, lim in zip(("snr", "size"), LEVELS))
    z = np.nan_to_num(d["z"].to_numpy(), nan=KNOTS[2]).clip(KNOTS[0], KNOTS[-1])
    at = np.stack([np.interp(z, KNOTS, row) for row in np.eye(len(KNOTS))[1:]], 1)
    return np.hstack([np.stack([np.ones(len(d)), x, y, x * x, x * y, y * y], 1), at, at * np.asarray(y)[:, None]])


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


def relative_noise(d, flux):
    error = d[f"{flux.replace('FLUX', 'FLUXERR')}_r"]
    return (error / np.fmax(d[f"{flux}_r"], error)).to_numpy()


def measure(s, clip, flux):
    """a, b and s, and how the measured shape follows the true one."""
    q = terms_of(s)
    follows = np.linalg.lstsq(q * s[["true"]].to_numpy(), s["shape"], rcond=None)[0]
    noise = s["shape"].to_numpy() - s["true"].to_numpy() * (q @ follows)
    terms = np.hstack([q * s[["true"]].to_numpy(), q * noise[:, None]])
    ab = {}
    for c in names(flux):
        error = s[c] if "ERR" in c else s[c.replace("FLUX_", "FLUXERR_")]
        ab[c] = slopes(s[c].to_numpy(), error.to_numpy(), s[f"change_{c}"].to_numpy(), terms, clip).reshape(2, -1)
    relative = relative_noise(s, flux)
    by_size, w = q[:, [0, 2]], s["w"].to_numpy()[:, None]
    y = (s["excess"] * s["r_noise"] * relative).to_numpy()
    response = np.linalg.solve((w * by_size * relative[:, None] ** 2).T @ by_size, (w * by_size).T @ y)
    return dict(follows=follows, ab=ab, response=response)


def bias(m, d, like, bundle, edges, R, workers, flux, zname):
    """The three parts in each bin, x1000, for galaxies ``d`` with the true shapes and shape noise of the simulated galaxies ``like``."""
    q, w = terms_of(d), d["w"].to_numpy()[:, None]
    true = like["true"].to_numpy() * (terms_of(like) @ m["follows"])
    noise = like["shape"].to_numpy() - true

    def bins(relative):
        e = d.copy()
        for c, change in relative.items():
            for column in [c] + [f"{c}2"] * (f"{c}2" in e):  # both z bands move together
                e[column] *= 1 + change
        e[zname] = photoz(bundle, e, flux, workers)
        return membership(with_photoz(e, zname), edges, NEAR_EDGE)

    r_noise = np.random.default_rng(0).standard_normal(len(d)) * relative_noise(d, flux)
    moves = [(true / (2 * G), {c: like["true"].to_numpy() * (q @ v[0]) for c, v in m["ab"].items()}), (noise / (2 * G), {c: noise * (q @ v[1]) for c, v in m["ab"].items()}),
             (q[:, [0, 2]] @ m["response"] * r_noise / 2, {c: r_noise for c in dict.fromkeys([f"{flux}_r", "FLUX_GAAP_r"])})]
    out = []
    for shape, relative in moves:
        up, down = bins(relative), bins({c: -v for c, v in relative.items()})
        out.append(1e3 * (w * shape[:, None] * (up - down)).sum(0) / (R * (w * (up + down) / 2).sum(0)))
    return np.array([*out, np.sum(out, 0)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", type=Path), p.add_argument("bundle"), p.add_argument("out", type=Path)
    p.add_argument("--real", type=Path, nargs=2, metavar=("SAMPLE", "RUNDIR"))
    p.add_argument("--release", type=Path, help="folder with the tiles of the UNIONS photometry release")
    p.add_argument("--cuts", type=float, nargs=2, default=(0, 0), help="lowest S/N and size of the real galaxies with it: 10 0.707 in v2.0.1")
    p.add_argument("--edges", type=float, nargs=3, help="inner edges of the bins; without them, bins of equal weight")
    p.add_argument("--clip", type=float, nargs="+", default=[20], help="pull changes of a flux beyond so many sigma in to that")
    p.add_argument("--most", type=int, default=60_000, help="use at most so many simulated and so many real galaxies, evenly drawn")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    flux, zname = ("FLUX_GAAP", "Z_GAAP") if a.release else ("FLUX_SW", "Z_PHOT")
    bundle, tiles = load_bundle(a.bundle), sorted({f.stem.split("_")[0] for f in a.objects.glob("*.parquet")})
    s = simulated(a.objects, tiles, flux, zname)
    group = s["cell"].to_numpy() * GROUPS // (len(tiles) * CELLS**2)
    drawn = lambda d, most=a.most: d.iloc[:: -(-len(d) // most)].reset_index(drop=True)
    if a.release:  # with the weight of a simulated galaxy of like S/N and size
        near = cKDTree(np.log(s[["snr", "size"]].to_numpy()))
        r = released(a.real[0], a.release, a.cuts, lambda snr, size: s["w"].to_numpy()[near.query(np.log(np.stack([snr, size], 1)), workers=-1)[1]])
    else:
        r = real(*a.real)
    r = drawn(r)
    r[zname] = photoz(bundle, r, flux, a.j)
    r["z"] = with_photoz(r, zname)
    if a.release:
        both = np.isfinite(r["z"]) & (r["Z_B"] > 0)
        print(f"frostz less BPZ on the release's fluxes: median {np.median((r['z'] - r['Z_B'])[both]):+.3f}, scatter {nmad((r['z'] - r['Z_B'])[both]):.3f}")
    r = r[np.isfinite(r["z"])].reset_index(drop=True)
    R0, tree, record = s["M"].sum() / s["w"].sum(), cKDTree(np.log(s[["snr", "size"]].to_numpy())), {}
    edges = {k: np.array([RANGE[0], *a.edges, RANGE[1]]) if a.edges else quantile_edges(d["z"].to_numpy(), d["w"].to_numpy()) for k, d in (("simulated", s), ("real", r))}
    in_bins = membership(s["z"], edges["simulated"], NEAR_EDGE)
    R = (s["M"].to_numpy()[:, None] * in_bins).sum(0) / (s["w"].to_numpy()[:, None] * in_bins).sum(0)
    print(f"{len(tiles)} tiles, {len(s)} simulated galaxies with edges {edges['simulated'].round(3)}, {len(r)} real ones with edges {edges['real'].round(3)}; response of the bins {R.round(3)}, of all {R0:.3f}")
    for clip in a.clip:
        full, left = measure(s, clip, flux), [measure(s[group != g], clip, flux) for g in range(GROUPS)]
        spread = lambda v: np.sqrt((GROUPS - 1) / GROUPS * ((v - v.mean(0)) ** 2).sum(0))
        ends = np.array([[1, -1], [1, 1]]) @ np.array([full["response"], *(m["response"] for m in left)]).T
        print(f"\nchanges of fluxes pulled in to {clip:g} sigma; the response follows the r noise by "
              + ", ".join(f"{v[0]:+.2f} +- {spread(v[1:]):.2f} at size {z:g}" for v, z in zip(ends, np.exp(LEVELS[1]))))
        for which, d in (("simulated", drawn(s[np.isfinite(s["z"])])), ("real", r)):
            like = s.iloc[tree.query(np.log(d[["snr", "size"]].to_numpy()), k=20, workers=-1)[1][np.arange(len(d)), np.random.default_rng(1).integers(20, size=len(d))]].reset_index(drop=True)
            v = bias(full, d, like, bundle, edges[which], R, a.j, flux, zname)
            few = np.arange(0, len(d), 4)
            err = spread(np.array([bias(m, d.iloc[few].reset_index(drop=True), like.iloc[few].reset_index(drop=True), bundle, edges[which], R, a.j, flux, zname) for m in left]))
            print(f"{which} galaxies, bias of the four bins x1000 (positive: the shear comes out high)")
            for part, x, y in zip(("shape", "noise", "response", "sum"), v, err):
                record[f"{which} | {clip:g} | {part}"] = [x.tolist(), y.tolist()]
                print(f"  {part:10s}" + "  ".join(f"{i:+6.2f} +- {j:4.2f}" for i, j in zip(x, y)), flush=True)
    a.out.write_text(json.dumps(record, indent=1))
