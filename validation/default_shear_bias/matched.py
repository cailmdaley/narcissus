"""The change of m1 and m2 for the objects both runs keep, and for the ones only one of them keeps.

    matched.py SET NEW OLD [--r-limit R] [--snr-min X] [--snr-band r|both]

On every sky and metacalibrated image, rows with a good fit are matched between the runs (mutually nearest, within 0.4 arcsec).
'same objects' compares the two runs on the matched rows that pass the cuts in both; the rest of the change is made by the other rows.
'chosen by RUN' compares them on the matched rows that pass the cuts in that run, whether or not they do in the other: no object
is left out because of the other run's noise, so what remains there comes from the shapes and weights and not from the choice.
The cuts are those of the sp_validation that is imported; --r-limit adds the survey's limit in r magnitude on each metacalibrated
image, --snr-min moves the lower S/N cut, and --snr-band says whether it acts on the S/N in r or in all fitted bands.
'RUN, same objects' is that run's own m on them, not a difference. An error that choosing the objects makes in both runs shows there.
The same objects are then split by the true r magnitude and the true half-light radius of the brightest drawn galaxy within
1 arcsec, which no shear changes."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import score as S
from sp_validation import response
from sp_validation.image_sims.score import cut_on_r
from sp_validation.image_sims.truth import apply_star_mask, match_truth
from sp_validation.sample import pipeline

cli = argparse.ArgumentParser()
cli.add_argument("set", type=Path), cli.add_argument("new"), cli.add_argument("old"), cli.add_argument("--r-limit", type=float)
cli.add_argument("--snr-min", type=float), cli.add_argument("--snr-band", choices=["r", "both"])
args = cli.parse_args()
root, NEW, OLD = args.set, args.new, args.old
for cuts in (S.SELECTION["metacal"], S.PLAIN):
    if args.snr_min:
        cuts["gal_snr_min"] = args.snr_min
    if args.snr_band:
        cuts["gal_snr_min_band"] = args.snr_band
runs = [root / "runs" / n for n in (NEW, OLD)]
BR = ("ns", "p1", "m1", "p2", "m2")
MAG, SIZE = (18.0, 22.0, 23.0, 23.75, 26.0), (0.0, 0.25, 0.35, 0.5, 9.0)  # r magnitude; half-light radius in arcsec
BINS = [("r", lo, hi) for lo, hi in zip(MAG, MAG[1:])] + [("radius", lo, hi) for lo, hi in zip(SIZE, SIZE[1:])]
FIRST = 4  # samples before BINS: all, same objects, chosen by NEW, chosen by OLD


def one(job):
    """Sums of one tile under one shear: (weighting, run, sample, branch, (w, w g1, w g2), cell); samples: all, same objects, chosen by NEW, chosen by OLD, BINS of the same objects."""
    block, tile, shear, paths, tiles = job
    truth = np.load(root / f"truth/{block}.npz")
    cfg = json.loads((root / f"blocks/{block}.json").read_text())
    centre = cfg["tile_centres"][cfg["tiles"].index(tile)]
    sky, here = S.plane(*truth["centre"]), S.plane(*centre)
    radec = lambda x, y: sky.all_pix2world(np.stack([truth[x], truth[y]], 1).astype(float) / 3600, 0).T
    star = radec("star_X", "star_Y")
    index = np.arange(len(truth["gal_MAG"]))
    galaxies = np.array([*radec(f"gal_X_{shear}", f"gal_Y_{shear}"), index, 10 ** (-0.4 * (truth["gal_MAG"] - 30.0))])
    galaxies = galaxies[:, (np.abs(here.all_world2pix(galaxies[:2].T, 0)) < 0.3).all(1)]
    data = []
    for p in paths:
        rows = S.read(p)
        derived, kept = pipeline.preselect(rows, S.SELECTION, tiles)
        good = {b: rows[f"NGMIX_FLAGS_{s}"] == 0 for b, s in response.SUFFIX.items()}
        if args.r_limit:
            cut_on_r(rows, p, args.r_limit)
        data.append((
            rows,
            kept[-1]
            & S.in_tile(derived["RA"], derived["Dec"], centre)
            & apply_star_mask(derived["RA"], derived["Dec"], *star, truth["star_MAG"])
            & (rows["MASK_NATIVE"] & 2 == 0),  # bodies of stars brighter than G = 17.5, cut from data too
            derived,
            good,
        ))
    out = np.zeros((2, 2, FIRST + len(BINS), 5, 3, S.CELLS**2))
    count = np.zeros((2, 2, FIRST + len(BINS)))
    for wi, (weighting, table) in enumerate(S.weightings().values()):
        for bi, b in enumerate(BR):
            r = []
            for rows, keep, derived, good in data:
                c = weighting.branch(rows, b)
                s = response.SUFFIX[b]
                on = keep & good[b] & np.all([np.isfinite(c[k]) for k in ("g1", "g2", "snr", "snr_cut", "size")], 0)
                ra, dec = (rows[f"NGMIX_RA_{s}"], rows[f"NGMIX_DEC_{s}"]) if "NGMIX_SLOT" in rows else (derived["RA"], derived["Dec"])
                w = response.weights(table, {k: v[on] for k, v in c.items()}, weighting.sigma_e)
                xy = here.all_world2pix(np.stack([ra[on], dec[on]], 1), 0)
                cxy = here.all_world2pix(np.stack([derived["RA"][on], derived["Dec"][on]], 1), 0)
                i, j = np.clip((cxy + 0.25) * 2 * S.CELLS, 0, S.CELLS - 1).astype(int).T
                r.append((xy * 3600, w, c["g1"][on], c["g2"][on], i * S.CELLS + j, ra[on], dec[on], response.select(c, weighting.cuts)[on]))
            d, j = cKDTree(r[1][0]).query(r[0][0])
            _, back = cKDTree(r[0][0]).query(r[1][0])
            new = np.flatnonzero((d < 0.4) & (back[j] == np.arange(len(d))))
            match = [new, j[new]]  # rows of the same objects, in one order
            passes = [r[run][7][match[run]] for run in range(2)]
            both = passes[0] & passes[1]
            new = new[both]
            drawn = match_truth(r[0][5][new], r[0][6][new], *galaxies)["z_brightest"]  # the galaxy's number, given in the redshift's place
            found = np.isfinite(drawn)
            value = {k: np.where(found, truth[t][np.where(found, drawn, 0).astype(int)], np.nan) for k, t in (("r", "gal_MAG"), ("radius", "gal_HLR"))}
            inside = [(value[k] >= lo) & (value[k] < hi) for k, lo, hi in BINS]
            for run in range(2):
                _, w, g1, g2, cell, *_, on = r[run]
                same = match[run][both]
                for k, rows in enumerate([np.flatnonzero(on), same, *(match[run][p] for p in passes), *(same[q] for q in inside)]):
                    for q, v in enumerate((w, w * g1, w * g2)):
                        out[wi, run, k, bi, q] = np.bincount(cell[rows], v[rows], S.CELLS**2)
                    if bi == 0:
                        count[wi, run, k] = len(w[rows])
    return tile, shear, out, count


def m12(x):
    """(sky, branch, (w, wg1, wg2)) -> m1, m2, mean, m1 - m2, S1, S2, R1, R2; response from the skies sheared across"""
    e = x[..., 1:] / x[..., :1]
    s = np.array([(e[0, 0, 0] - e[1, 0, 0]), (e[2, 0, 1] - e[3, 0, 1])]) / (2 * S.G)
    R = np.array([(e[2:, 1, 0] - e[2:, 2, 0]).mean(), (e[:2, 3, 1] - e[:2, 4, 1]).mean()]) / 0.02 / (1 + S.G**2)
    m = 1e3 * (s / R - 1)
    return np.array([*m, m.mean(), m[0] - m[1], *(1e3 * s), *(1e3 * R)])


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    tiles = sorted(set.intersection(*map(S.finished, runs)))
    jobs = [(b, t, s, [S.outdir(r, (b, p, s)) / f"products/tiles/{t[:2]}/{t}/final_cat-{t}.hdf5" for r in runs], tiles) for b, p, s in S.tasks(runs[0]) for t in p if t in tiles]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        done = list(pool.map(one, jobs))
    X = np.stack([np.concatenate([next(o for t, s, o, _ in done if t == tile and s == shear) for tile in tiles], -1) for shear in S.SHEARS])  # sky, weighting, run, sample, branch, 3, cell
    N = sum(c for *_, c in done) / 4
    used = X[:, 0, 0, 0, 0, 0].sum(0) > 0
    n = used.sum()
    err = lambda d: np.sqrt((n - 1) / n * ((d - d.mean(0)) ** 2).sum(0))
    line = lambda name, pair, rows="": print(f"  {name:34s}", pair[0], "+-", err(pair[1]), rows)
    cuts = S.SELECTION["metacal"]
    print(f"cuts from {S.ROOT}: S/N > {cuts['gal_snr_min']} in {cuts.get('gal_snr_min_band', 'r')}, r < {args.r_limit}; equal weights: S/N > {S.PLAIN['gal_snr_min']} in {S.PLAIN.get('gal_snr_min_band', 'r')}")
    print(f"{NEW} minus {OLD}, {len(tiles)} tiles. columns: m1 m2 mean m1-m2 S1 S2 R1 R2, 1e-3")
    for wi, name in enumerate(S.weightings()):
        print(name, "rows per sky: new", N[wi, 0, :FIRST], "older", N[wi, 1, :FIRST], "(all, same objects, chosen by new, chosen by older)")
        V = {}
        for run in range(2):
            for k in range(X.shape[3]):
                x = X[:, wi, run, k]
                tot = x.sum(-1)
                V[run, k] = (m12(tot), np.array([m12(tot - x[..., c]) for c in np.flatnonzero(used)]))
        less = lambda a, b: (a[0] - b[0], a[1] - b[1])
        d = [less(V[0, k], V[1, k]) for k in range(X.shape[3])]
        line("everything", d[0]), line("same objects", d[1]), line("unmatched rows' part", less(d[0], d[1]))
        line(f"chosen by {NEW}", d[2]), line(f"chosen by {OLD}", d[3])
        for run, lab in enumerate((NEW, OLD)):
            line(f"{lab}, same objects", V[run, 1])
            line(f"{lab}, all minus same objects", less(V[run, 0], V[run, 1]))
        for k, (what, lo, hi) in enumerate(BINS, FIRST):
            line(f"same objects, {what} {lo:g}-{hi:g}", d[k], f"rows {N[wi, 0, k]:.0f}; own mean m {V[0, k][0][2]:+.1f} and {V[1, k][0][2]:+.1f}")
