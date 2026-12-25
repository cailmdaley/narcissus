"""Shear bias of a run of the fixed simulated tiles, and its paired difference from another run.

    score.py SET RUN [--against RUN2] [--by magnitude|redshift|snr|depth] [--tiles TILE ...]

m is sp_validation's `shear_bias(across=True)`: the response of each shear component comes from the
simulations sheared along the other one. "m, one response" divides by the mean response of all four instead:
it is off by about 0.5e-3, the same for every run, and its difference between two runs is less noisy. Every number is given with the cuts and weights of
sp_validation's image-simulation config, and again with S/N 10 to 500, size 0.4 to 9 PSF sizes and equal weights.
Where a run fitted z with r, the cuts act on the S/N in r, and in a third version the lower cut acts on that of both bands.
All leave out the surroundings of simulated stars and count each galaxy in one tile only.
The sample is also split by the true r magnitude or redshift: a bin holds, on each metacalibrated image, the rows
whose brightest true galaxy within 1" lies in it. Split by S/N, a bin holds the rows whose own S/N on that image
(NGMIX_SNR: of r and z together where z was fitted) lies in it. Split by depth, a row's r depth is 1.25 log10 of the summed
1/rms^2 of the CCDs over its position on that image (seeing left out), and the halves are the shallower and the deeper
half of the scored tiles' area, each also split by true redshift. --tiles scores only those tiles.

Errors delete one 5' cell of sky at a time from all simulations. The two runs measured the same images, so
the error of the difference is that of the deleted differences. Only tiles that both runs finished count."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")  # the workers share the node

import h5py
import numpy as np
import yaml
from astropy.wcs import WCS

from measure import SHEARS, outdir, tasks
from sp_validation import response
from sp_validation.image_sims.truth import apply_star_mask, match_truth
from sp_validation.sample import pipeline

G = 0.025
BINS = dict(magnitude=(18.0, 22.0, 23.0, 23.75, 26.0), redshift=(0.10, 0.38, 0.55, 0.75, 1.20),  # true, of the drawn galaxy
            snr=(7.0, 10.0, 15.0, 30.0, 500.0))  # measured, on each image
TRUTH = dict(magnitude="gal_MAG", redshift="gal_Z")
DEPTH_GRID = np.mgrid[-14.5:15, -14.5:15] / 60  # one arcminute, over a tile
CELLS = 6  # jackknife cells along a tile's side
ROOT = Path(response.__file__).parents[2]
SELECTION = yaml.safe_load((ROOT / "config/calibration/mask_per_image_detection_im_sim.yaml").read_text())
PLAIN = dict(gal_snr="NGMIX_SNR", gal_snr_min=10, gal_snr_max=500, gal_rel_size_min=0.4, gal_rel_size_max=9, gal_size_corr_ell=False, weight_scheme="des")


BOTH = "survey cuts and weights, lower S/N cut on r and z together"


def samples(by, split=None):
    """[(name, [(quantity, low, high), ...])]: all rows, then the bins of ``by``; for depth, the halves on either side of
    ``split``, and each half by true redshift."""
    bins = lambda q: [(q, lo, hi) for lo, hi in zip(BINS[q], BINS[q][1:])]
    if by != "depth":
        return [("all", []), *((f"{q} {lo:.2f}-{hi:.2f}", [(q, lo, hi)]) for q, lo, hi in bins(by))]
    halves = [("shallow", ("depth", -np.inf, split)), ("deep", ("depth", split, np.inf))]
    return [("all", []), *((f"depth {h}", [c]) for h, c in halves),
            *((f"depth {h}, redshift {lo:.2f}-{hi:.2f}", [c, (q, lo, hi)]) for h, c in halves for q, lo, hi in bins("redshift"))]


def depth(ra, dec, cfg, tile):
    """r depth at each point: 1.25 log10 of the summed 1/rms^2 of the CCDs (their boxes in RA and Dec) that cover it."""
    ivar = np.zeros(np.shape(ra))
    for x in cfg["tile_exposures"][tile]:
        for box, rms in zip(np.array(cfg["exposure_corners"][x]).reshape(-1, 4, 2), cfg["rms"][x]):
            (r0, d0), (r1, d1) = box.min(0), box.max(0)
            ivar += ((ra > r0) & (ra < r1) & (dec > d0) & (dec < d1)) / rms**2
    with np.errstate(divide="ignore"):
        return np.where(ivar > 0, 1.25 * np.log10(ivar), np.nan)


def median_depth(root, tiles):
    """The depth that halves the area of the tiles, on a grid of one arcminute."""
    found = []
    for path in sorted((root / "blocks").glob("*.json")):
        cfg = json.loads(path.read_text())
        for tile, (ra, dec) in zip(cfg["tiles"], cfg["tile_centres"]):
            if tile in tiles:
                y, x = DEPTH_GRID
                found.append(depth(ra + x / np.cos(np.radians(dec)), dec + y, cfg, tile).ravel())
    d = np.concatenate(found)
    return float(np.median(d[np.isfinite(d)]))


def weightings(z=False):
    """{name: (weighting, table)}; ``z`` says that a run fitted z too."""
    survey, plain = response.Weighting.from_config(SELECTION["metacal"]), response.Weighting.from_config(PLAIN)
    out = {"survey cuts and weights": (survey, survey.fixed), "S/N > 10, equal weights": (plain, response.unit_table(plain.edges)._replace(snr=plain.cuts.snr))}
    if z:
        both = response.Weighting.from_config(SELECTION["metacal"] | dict(gal_snr_min_band="both"))
        out[BOTH] = (both, both.fixed)
    return out


def plane(ra, dec):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra, dec], [1, 1], [-1, 1]
    return w


def read(path):
    with h5py.File(path) as f:
        rows = {k: f[k][:] for k in f if f[k].ndim == 1}
    rows.pop("PRIMARY", None)  # only some versions write it; without it every run gets the same tile borders
    return rows


def one(job):
    """Sums of one tile under one shear, for every weighting and sample, and what the leakage and S/N need."""
    root, block, tile, shear, path, tiles, by, z, split = job
    rows, truth = read(path), np.load(root / f"truth/{block}.npz")
    cfg = json.loads((root / f"blocks/{block}.json").read_text())
    derived, kept = pipeline.preselect(rows, SELECTION, tiles)
    sky = plane(*truth["centre"])
    radec = lambda x, y: sky.all_pix2world(np.stack([truth[x], truth[y]], 1).astype(float) / 3600, 0).T
    keep = kept[-1] & apply_star_mask(derived["RA"], derived["Dec"], *radec("star_X", "star_Y"), truth["star_MAG"])
    centre = cfg["tile_centres"][cfg["tiles"].index(tile)]
    xy = plane(*centre).all_world2pix(np.stack([derived["RA"], derived["Dec"]], 1), 0)
    i, j = np.clip((xy + 0.25) * 2 * CELLS, 0, CELLS - 1).astype(int).T
    cell = tiles.index(tile) * CELLS**2 + i * CELLS + j

    def galaxies(q):
        g = np.array([*radec(f"gal_X_{shear}", f"gal_Y_{shear}"), truth[TRUTH[q]], 10 ** (-0.4 * (truth["gal_MAG"] - 30.0))])
        return g[:, (np.abs(plane(*centre).all_world2pix(g[:2].T, 0)) < 0.3).all(1)]  # around this tile

    wanted = samples(by, split)
    per_image = "NGMIX_SLOT" in rows
    value = {q: {} for q in {c[0] for _, conds in wanted for c in conds}}
    for b, s in response.SUFFIX.items():
        at = (rows[f"NGMIX_RA_{s}"], rows[f"NGMIX_DEC_{s}"]) if per_image else (derived["RA"], derived["Dec"])
        seen = keep & np.isfinite(at[0]) & np.isfinite(at[1])
        for q, v in value.items():
            if q == "snr":
                v[b] = rows[f"NGMIX_SNR_{s}"]
            elif q == "depth":
                v[b] = depth(at[0], at[1], cfg, tile)
            elif per_image or not v:
                v[b] = np.full(len(keep), np.nan)
                v[b][seen] = match_truth(at[0][seen], at[1][seen], *galaxies(q))["z_brightest"]  # the value given in the redshift's place
            else:
                v[b] = v["ns"]
    out = {}
    for name, (weighting, table) in weightings(z).items():
        for sample, conds in wanted:
            cut = dict(rows)
            for b, s in response.SUFFIX.items():  # a row outside the bin on one image leaves that image only
                inside = np.ones(len(keep), bool)
                for q, lo, hi in conds:
                    inside &= (value[q][b] >= lo) & (value[q][b] < hi)
                cut[f"NGMIX_FLAGS_{s}"] = np.where(inside, rows[f"NGMIX_FLAGS_{s}"], 1)
            out[name, sample] = weighting.accumulate(cut, preselection=keep, groups=cell)
        c = weighting.branch(rows, "ns")
        on = keep & response.select(c, weighting.cuts)
        w = table.evaluate(c["snr"][on], c["size"][on])
        e, p = np.stack([c["g1"], c["g2"]])[:, on], np.stack([derived["e1_PSF"], derived["e2_PSF"]])[:, on]
        terms = [np.ones(len(w)), *e, *p, *(e * p), *(p * p)]
        out[name, "psf"] = np.stack([np.bincount(cell[on], w * t, len(tiles) * CELLS**2) for t in terms], 1)
        out[name, "snr"] = np.stack([np.bincount(cell[on], t, len(tiles) * CELLS**2) for t in (np.ones(len(w)), c["snr"][on], (w * e[0]) ** 2 + (w * e[1]) ** 2)], 1)
    return tile, shear, out


def numbers(sims, extra, table):
    """All the scored numbers from the sums of the four simulations."""
    out = response.shear_bias({0: sims[:2], 1: sims[2:]}, G, table, across=True)
    est = [response.estimate(s, table) for s in sims]
    shared = np.mean([e["joint"] for e in est], 0)
    g = [np.linalg.solve(shared, e["c_e"]) for e in est]
    quiet = ((g[0] - g[1])[0] + (g[2] - g[3])[1]) / (4 * G) - 1
    out = {"m": (out["m1"] + out["m2"]) / 2, "m, one response": quiet} | out
    R = np.trace(shared) / 2
    out |= {"response": R, "galaxies": sum(e["counts"]["ns"] for e in est) / 4}
    if extra is not None:
        psf, snr = extra
        w, e, p, ep, pp = psf[:, :1], psf[:, 1:3], psf[:, 3:5], psf[:, 5:7], psf[:, 7:9]
        alpha = (ep - e * p / w).sum(0) / (pp - p * p / w).sum(0) / R  # one mean shape per simulation
        out |= {"PSF leakage 1": alpha[0], "PSF leakage 2": alpha[1], "mean S/N": snr[:, 1].sum() / snr[:, 0].sum()}
        out["shear information"] = (R * w.sum()) ** 2 / (snr[:, 2].sum() / 2) / 4  # 1 / variance of a component's mean shear, per simulation
    return out


def score(sums, extra, table):
    """The numbers, and the same with each cell deleted."""
    full = numbers([s.total() for s in sims_list(sums)], None if extra is None else [x.sum(1) for x in extra], table)
    sims, occupied = sims_list(sums), sum(s.arrays["count"].sum((0, 2)) for s in sims_list(sums)) > 0
    deleted = []
    for k, left in enumerate(zip(*(s.deletions() for s in sims))):
        if occupied[k]:
            deleted.append([*numbers(left, None if extra is None else [x.sum(1) - x[:, k] for x in extra], table).values()])
        else:
            deleted.append([*full.values()])
    return full, np.array(deleted), occupied


def sims_list(sums):
    return [sums[s] for s in SHEARS]


def error(deleted, used):
    d, n = deleted[used], used.sum()
    return np.sqrt((n - 1) / n * ((d - d.mean(0)) ** 2).sum(0))


def load(run, tiles, pool, by="magnitude", z=False, split=None):
    """{(weighting, sample): {shear: Sums}}, {weighting: arrays (simulation, cell, term)}"""
    jobs = []
    for task in tasks(run):
        block, pair, shear = task
        for t in pair:
            if t in tiles:
                jobs.append((run.parents[1], block, t, shear, outdir(run, task) / f"products/tiles/{t[:2]}/{t}/final_cat-{t}.hdf5", tiles, by, z, split))
    done = list(pool.map(one, jobs))
    labels, sums, extra = np.arange(len(tiles) * CELLS**2), {}, {}
    for name in weightings(z):
        for sample, _ in samples(by, split):
            sums[name, sample] = {s: response.Sums.gather([o[name, sample] for _, shear, o in done if shear == s], labels) for s in SHEARS}
        extra[name] = [np.stack([sum(o[name, k] for _, shear, o in done if shear == s) for s in SHEARS]) for k in ("psf", "snr")]
    return sums, extra


def finished(run):
    ok = {}
    for task in tasks(run):
        for t in task[1]:
            ok[t] = ok.get(t, True) and (outdir(run, task) / "COMPLETE.json").exists()
    return {t for t, v in ok.items() if v}


def core_hours(run, tiles):
    """Allocated core-hours per tile and simulation."""
    status = [json.loads((outdir(run, t) / "COMPLETE.json").read_text()) for t in tasks(run) if set(t[1]) & tiles]
    return sum(s["seconds"] * s["cores"] for s in status) / 3600 / sum(s["n_tiles"] for s in status)


FORMAT = {"response": (1, "", 4), "galaxies": (1, "", 0), "mean S/N": (1, "", 2), "PSF leakage 1": (1, "", 4), "PSF leakage 2": (1, "", 4), "shear information": (1, "", 0)}


def main(root, names, by, only=None):
    runs = [root / "runs" / n for n in names]
    tiles = sorted(set.intersection(*map(finished, runs)) & set(only or finished(runs[0])))
    n_variants = sum(1 for d in (root / "runs").iterdir() if d.is_dir() and (d / "run.json").exists())
    print(f"{len(tiles)} tiles, four simulations each ({n_variants} tested variants in {root / 'runs'}). m and c in units of 0.001.")
    if len(tiles) == 0:
        return
    record = dict(tiles=tiles, n_variants=n_variants, runs={})
    z = any("hsc_z_dir" in (yaml.safe_load((r / "config.yaml").read_text()) or {}) for r in runs)
    for r in runs:
        facts = json.loads((r / "run.json").read_text())
        cost = core_hours(r, set(tiles))
        print(f"  {r.name}: ShapePipe {facts['commit'][:9]}{' (edited)' if facts['edited'] else ''}, {cost:.2f} core-hours per tile and simulation, "
              f"settings {json.dumps(yaml.safe_load((r / 'config.yaml').read_text()))}")
        record["runs"][r.name] = facts | dict(core_hours=cost)
    split = None
    if by == "depth":
        split = median_depth(root, set(tiles))
        print(f"  depth halves split at r depth {split:.3f} (the median over the tiles' area)")
        record["depth split"] = split
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        loaded = [load(r, tiles, pool, by, z, split) for r in runs]
        for name, (_, table) in weightings(z).items():
            scored = {s: [pool.submit(score, sums[name, s], extra[name] if s == "all" else None, table) for sums, extra in loaded] for s, _ in samples(by, split)}
            for sample, futures in scored.items():
                if any(f.exception() for f in futures):  # a bin the weighting's cuts leave empty, as joint S/N 7-10 under a joint cut of 10
                    print(f"\n{name}, {sample}: no galaxies in some run ({next(f.exception() for f in futures if f.exception())})")
                    continue
                results = [f.result() for f in futures]
                print(f"\n{name}, {sample}\n  {'':18s}" + "".join(f"{r.name:>24s}" for r in runs) + (f"{'difference':>24s}" if len(runs) > 1 else ""))
                errors = [error(d, used) for _, d, used in results]
                for k, key in enumerate(results[0][0]):
                    unit, _, digits = FORMAT.get(key, (1e3, "", 2))
                    cols = [(full[key], e[k]) for (full, _, _), e in zip(results, errors)]
                    if len(runs) > 1:
                        (a, da, ua), (b, db, ub) = results
                        cols.append((a[key] - b[key], error(da - db, ua | ub)[k]))
                    print(f"  {key:18s}" + "".join(f"{v * unit:>+13.{digits}f} +- {e * unit:<7.{digits}f}" for v, e in cols))
                    record.setdefault(name, {}).setdefault(sample, {})[key] = [[float(v), float(e)] for v, e in cols]
    (runs[0] / "score.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("set", type=Path), p.add_argument("run"), p.add_argument("--against")
    p.add_argument("--by", choices=[*BINS, "depth"], default="magnitude")
    p.add_argument("--tiles", nargs="+")
    a = p.parse_args()
    main(a.set, [a.run] + ([a.against] if a.against else []), a.by, a.tiles)
