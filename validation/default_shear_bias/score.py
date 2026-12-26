"""Shear bias of a run of the fixed simulated tiles, and its paired difference from another run.

    score.py SET RUN [--against RUN2] [--by magnitude|redshift|snr|depth] [--tiles TILE ...] [--json PATH]

m is sp_validation's `shear_bias(across=True)`: the response of each shear component comes from the
simulations sheared along the other one, divided by 1 + g^2 ("response, across"). "m, one response"
divides by the mean response of all four simulations instead ("response, 4-sim mean"): it is off by
a few 10^-3, similar across runs, and its difference between two runs is less noisy. Every number is
given with the cuts and weights of sp_validation's image-simulation config, and again with S/N 10 to
500, size 0.4 to 9 PSF sizes and equal weights. Where a run fitted z with r, the cuts act on the S/N
in r, and in a third version the lower cut acts on that of both bands. All leave out the surroundings
of simulated stars and cut every simulated tile to its own 0.5 deg x 0.5 deg cell in RA and Dec.
The sample is also split by the true r magnitude or redshift: a bin holds, on each metacalibrated
image, the rows whose brightest true galaxy within 1" lies in it. Split by S/N, a bin holds the rows
whose own r-band S/N on that image (NGMIX_SNR_R where z was fitted, else NGMIX_SNR) lies in it. Split
by depth, a row's r depth is 1.25 log10 of the summed 1/rms^2 of the CCDs over its position on that
image (seeing left out), and the halves are the shallower and the deeper half of the scored tiles'
area, each also split by true redshift. --tiles scores only those tiles. --json writes the JSON
record to PATH instead of RUN/score.json.

Every table prints two errors: delete-one-pair jackknife across tile pairs and delete-one-5'-cell
jackknife across all tiles in parentheses. The two runs measured the same images, so the error of the
difference is that of the deleted differences. When comparing two runs (--against), every table not
split by S/N also prints `m (13 S/N cuts)` right under `m`: the mean of m and its jackknife
replicates over thirteen lower S/N cuts spaced by 1% from 0.94 to 1.06 times that table's lower S/N
cut (6.58 to 7.42 for the survey cuts, 9.4 to 10.6 for S/N > 10), so a difference at the nominal cut
can be read beside its cut-averaged value. Limits use the larger error.
Only tiles that both runs finished count."""
import argparse
from dataclasses import replace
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
            snr=(7.0, 10.0, 15.0, 30.0, 500.0))  # measured r-band S/N, on each image
TRUTH = dict(magnitude="gal_MAG", redshift="gal_Z")
DEPTH_GRID = np.mgrid[-14.5:15, -14.5:15] / 60  # one arcminute, over a tile
CELLS = 6  # jackknife cells along a tile's side
ROOT = Path(response.__file__).parents[2]
SELECTION = yaml.safe_load((ROOT / "config/calibration/mask_per_image_detection_im_sim.yaml").read_text())
PLAIN = dict(gal_snr="NGMIX_SNR", gal_snr_min=10, gal_snr_max=500, gal_rel_size_min=0.4, gal_rel_size_max=9, gal_size_corr_ell=False, weight_scheme="des", des_num_bins=1)


SURVEY = "survey cuts and weights"
PLAIN_NAME = "S/N > 10, equal weights"
BOTH = "survey cuts and weights, lower S/N cut on r and z together"
SNR_CUT_FACTORS = tuple(float(f) for f in np.round(np.arange(0.94, 1.061, 0.01), 3))
SNR_CUT_KEY = "m (13 S/N cuts)"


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
    out = {SURVEY: (survey, survey.fixed), PLAIN_NAME: (plain, response.unit_table(plain.edges)._replace(snr=plain.cuts.snr))}
    if z:
        both = response.Weighting.from_config(SELECTION["metacal"] | dict(gal_snr_min_band="both"))
        out[BOTH] = (both, both.fixed)
    return out


def snr_cut_weightings(z=False):
    """Off-center (f != 1.0) weightings scaling ``gal_snr_min`` by ``SNR_CUT_FACTORS``."""
    base = SELECTION["metacal"]
    cfgs = [(SURVEY, base, False), (PLAIN_NAME, PLAIN, True)]
    if z:
        cfgs.append((BOTH, base | {"gal_snr_min_band": "both"}, False))
    out = {}
    for name, cfg, unit in cfgs:
        for f in SNR_CUT_FACTORS:
            if f == 1.0:
                continue
            w = response.Weighting.from_config(cfg | {"gal_snr_min": cfg["gal_snr_min"] * f})
            t = response.unit_table(w.edges)._replace(snr=w.cuts.snr) if unit else w.fixed
            out[name, f] = (w, t)
    return out


def _sample_uses_snr_scan(conds):
    return not any(q == "snr" for q, _, _ in conds)


def plane(ra, dec):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra, dec], [1, 1], [-1, 1]
    return w


def in_tile(ra, dec, centre):
    """Whether each (RA, Dec) lies in this tile's own 0.5 deg x 0.5 deg cell."""
    dra = ((np.asarray(ra) - centre[0] + 180) % 360 - 180) * np.cos(np.radians(centre[1]))
    ddec = np.asarray(dec) - centre[1]
    return (dra >= -0.25) & (dra < 0.25) & (ddec >= -0.25) & (ddec < 0.25)


def snr_r(rows, suffix):
    """r-band S/N of one metacal branch (NGMIX_SNR_R where z was fitted, else NGMIX_SNR)."""
    col = f"NGMIX_SNR_R_{suffix}"
    return rows[col] if col in rows else rows[f"NGMIX_SNR_{suffix}"]


def read(path):
    with h5py.File(path) as f:
        rows = {k: f[k][:] for k in f if f[k].ndim == 1}
    rows.pop("PRIMARY", None)  # only some versions write it; without it every run gets the same tile borders
    return rows


def one(job):
    """Sums of one tile under one shear, for every weighting and sample, and what the leakage and S/N need."""
    root, block, tile, shear, path, tiles, by, z, split, scan_cuts = job
    rows, truth = read(path), np.load(root / f"truth/{block}.npz")
    cfg = json.loads((root / f"blocks/{block}.json").read_text())
    derived, kept = pipeline.preselect(rows, SELECTION, tiles)
    sky = plane(*truth["centre"])
    radec = lambda x, y: sky.all_pix2world(np.stack([truth[x], truth[y]], 1).astype(float) / 3600, 0).T
    centre = cfg["tile_centres"][cfg["tiles"].index(tile)]
    keep = (
        kept[-1]
        & in_tile(derived["RA"], derived["Dec"], centre)
        & apply_star_mask(derived["RA"], derived["Dec"], *radec("star_X", "star_Y"), truth["star_MAG"])
        & (rows["MASK_NATIVE"] & 2 == 0)  # bodies of stars brighter than G = 17.5, cut from data too
    )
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
                v[b] = snr_r(rows, s)
            elif q == "depth":
                v[b] = depth(at[0], at[1], cfg, tile)
            elif per_image or not v:
                v[b] = np.full(len(keep), np.nan)
                v[b][seen] = match_truth(at[0][seen], at[1][seen], *galaxies(q))["z_brightest"]  # the value given in the redshift's place
            else:
                v[b] = v["ns"]
    sample_cuts = {}
    for sample, conds in wanted:
        cut = dict(rows)
        for b, s in response.SUFFIX.items():  # a row outside the bin on one image leaves that image only
            inside = np.ones(len(keep), bool)
            for q, lo, hi in conds:
                inside &= (value[q][b] >= lo) & (value[q][b] < hi)
            cut[f"NGMIX_FLAGS_{s}"] = np.where(inside, rows[f"NGMIX_FLAGS_{s}"], 1)
        sample_cuts[sample] = cut

    out = {}
    for name, (weighting, table) in weightings(z).items():
        for sample, _ in wanted:
            out[name, sample] = weighting.accumulate(sample_cuts[sample], preselection=keep, groups=cell)
        c = weighting.branch(rows, "ns")
        on = keep & response.select(c, weighting.cuts)
        w = table.evaluate(c["snr"][on], c["size"][on])
        e, p = np.stack([c["g1"], c["g2"]])[:, on], np.stack([derived["e1_PSF"], derived["e2_PSF"]])[:, on]
        terms = [np.ones(len(w)), *e, *p, *(e * p), *(p * p)]
        out[name, "psf"] = np.stack([np.bincount(cell[on], w * t, len(tiles) * CELLS**2) for t in terms], 1)
        out[name, "snr"] = np.stack([np.bincount(cell[on], t, len(tiles) * CELLS**2) for t in (np.ones(len(w)), c["snr"][on], (w * e[0]) ** 2 + (w * e[1]) ** 2)], 1)
    if scan_cuts:
        for (name, f), (weighting, _) in snr_cut_weightings(z).items():
            for sample, conds in wanted:
                if _sample_uses_snr_scan(conds):
                    out[(name, f), sample] = weighting.accumulate(sample_cuts[sample], preselection=keep, groups=cell)
    return tile, shear, out


def numbers(sims, extra, table):
    """All the scored numbers from the sums of the four simulations."""
    out = response.shear_bias({0: sims[:2], 1: sims[2:]}, G, table, across=True)
    est = [response.estimate(s, table) for s in sims]
    shared = np.mean([e["joint"] for e in est], 0)
    g = [np.linalg.solve(shared, e["c_e"]) for e in est]
    quiet = ((g[0] - g[1])[0] + (g[2] - g[3])[1]) / (4 * G) - 1
    out = {"m": (out["m1"] + out["m2"]) / 2, "m, one response": quiet} | out
    R_across = (est[2]["joint"][0, 0] + est[3]["joint"][0, 0] + est[0]["joint"][1, 1] + est[1]["joint"][1, 1]) / (4 * (1 + G**2))
    R_mean = np.trace(shared) / 2
    out |= {"response, across": R_across, "response, 4-sim mean": R_mean, "galaxies": sum(e["counts"]["ns"] for e in est) / 4}
    if extra is not None:
        psf, snr = extra
        w, e, p, ep, pp = psf[:, :1], psf[:, 1:3], psf[:, 3:5], psf[:, 5:7], psf[:, 7:9]
        alpha = (ep - e * p / w).sum(0) / (pp - p * p / w).sum(0) / R_across  # one mean shape per simulation
        out |= {"PSF leakage 1": alpha[0], "PSF leakage 2": alpha[1], "mean S/N": snr[:, 1].sum() / snr[:, 0].sum()}
        out["shear information"] = (R_across * w.sum()) ** 2 / (snr[:, 2].sum() / 2) / 4  # 1 / variance of a component's mean shear, per simulation
    return out


def score(sums, extra, table):
    """The numbers, and the same with each group deleted."""
    sims = sims_list(sums)
    full = numbers([s.total() for s in sims], None if extra is None else [x.sum(1) for x in extra], table)
    occupied = sum(s.arrays["count"].sum((0, 2)) for s in sims) > 0
    if occupied.sum() < 2:
        return full, np.full((len(occupied), len(full)), np.nan), occupied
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
    d, n = deleted[used], int(used.sum())
    if n < 2:
        return np.full(deleted.shape[1], np.nan)
    return np.sqrt((n - 1) / n * ((d - d.mean(0)) ** 2).sum(0))


def _error_1d(deleted, used):
    d, n = deleted[used], int(used.sum())
    if n < 2:
        return float("nan")
    return float(np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum()))


def average_m_cuts(cut_results):
    """Average m and its cell/pair jackknife replicates across SNR_CUT_FACTORS for each run (and difference if 2 runs)."""
    runs_avg = []
    for by_f in cut_results:
        ms, dcs, dps = [], [], []
        for f in SNR_CUT_FACTORS:
            (full, dc, _), (_, dp, _) = by_f[f]
            im = list(full).index("m")
            ms.append(full["m"])
            dcs.append(dc[:, im])
            dps.append(dp[:, im])
        (_, _, uc_ref), (_, _, up_ref) = by_f[1.0]
        runs_avg.append((float(np.mean(ms)), np.mean(dps, axis=0), up_ref, np.mean(dcs, axis=0), uc_ref))
    cols = [(m, _error_1d(dp, up), _error_1d(dc, uc)) for m, dp, up, dc, uc in runs_avg]
    if len(runs_avg) > 1:
        (ma, dap, uap, dac, uac), (mb, dbp, ubp, dbc, ubc) = runs_avg[:2]
        cols.append((ma - mb, _error_1d(dap - dbp, uap | ubp), _error_1d(dac - dbc, uac | ubc)))
    return cols


def tile_pairs(run, tiles):
    """Cell-index arrays for each scored tile pair, in task order."""
    seen, cells = set(), []
    for block, pair, _ in tasks(run):
        key = (block, tuple(pair))
        if key not in seen:
            seen.add(key)
            present = [t for t in pair if t in tiles]
            if present:
                cells.append(np.concatenate([np.arange(CELLS**2) + tiles.index(t) * CELLS**2 for t in present]))
    return cells


def group_by_pair(sums, extra, pair_cells):
    """Collapse cell-grouped sums and extras into one group per tile pair."""
    labels = np.arange(len(pair_cells))
    grouped = {
        shear: replace(
            s,
            arrays={k: np.stack([a[..., c, :].sum(axis=-2) for c in pair_cells], axis=-2) for k, a in s.arrays.items()},
            labels=labels,
        )
        for shear, s in sums.items()
    }
    grouped_extra = None if extra is None else [np.stack([x[:, c, :].sum(axis=1) for c in pair_cells], axis=1) for x in extra]
    return grouped, grouped_extra


def score_with_pairs(sums, extra, table, pair_cells):
    """Score with both 5' cell jackknife and tile-pair jackknife."""
    cell = score(sums, extra, table)
    pair_sums, pair_extra = group_by_pair(sums, extra, pair_cells)
    pair = score(pair_sums, pair_extra, table)
    return cell, pair


def pair_error_uncertainty(n_pairs):
    """Fractional standard uncertainty 1 / sqrt(2 (K - 1)) on a standard error from K independent pairs."""
    return float(1 / np.sqrt(2 * (n_pairs - 1))) if n_pairs >= 2 else np.nan


def load(run, tiles, pool, by="magnitude", z=False, split=None, scan_cuts=False):
    """{(weighting, sample): {shear: Sums}}, {weighting: arrays (simulation, cell, term)}"""
    jobs = []
    for task in tasks(run):
        block, pair, shear = task
        for t in pair:
            if t in tiles:
                jobs.append((run.parents[1], block, t, shear, outdir(run, task) / f"products/tiles/{t[:2]}/{t}/final_cat-{t}.hdf5", tiles, by, z, split, scan_cuts))
    done = list(pool.map(one, jobs))
    labels, sums, extra = np.arange(len(tiles) * CELLS**2), {}, {}
    wanted = samples(by, split)
    for name in weightings(z):
        for sample, _ in wanted:
            sums[name, sample] = {s: response.Sums.gather([o[name, sample] for _, shear, o in done if shear == s], labels) for s in SHEARS}
        extra[name] = [np.stack([sum(o[name, k] for _, shear, o in done if shear == s) for s in SHEARS]) for k in ("psf", "snr")]
    if scan_cuts:
        for key in snr_cut_weightings(z):
            for sample, conds in wanted:
                if _sample_uses_snr_scan(conds):
                    sums[key, sample] = {s: response.Sums.gather([o[key, sample] for _, shear, o in done if shear == s], labels) for s in SHEARS}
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


FORMAT = {
    "response, across": (1, "", 4),
    "response, 4-sim mean": (1, "", 4),
    "galaxies": (1, "", 0),
    "mean S/N": (1, "", 2),
    "PSF leakage 1": (1, "", 4),
    "PSF leakage 2": (1, "", 4),
    "shear information": (1, "", 0),
}


def _json_num(x):
    return None if not np.isfinite(x) else float(x)


def _fmt_col(v, ep, ec, unit, digits, show_pair):
    if not show_pair:
        return f"{v * unit:>+13.{digits}f} +- {ec * unit:<7.{digits}f}"
    p = f"{ep * unit:<7.{digits}f}" if np.isfinite(ep) else f"{'—':<7s}"
    c = f"({ec * unit:.{digits}f})" if np.isfinite(ec) else "(—)"
    return f"{v * unit:>+10.{digits}f} +- {p} {c:<9s}"


def main(root, names, by, only=None, json_out=None):
    runs = [root / "runs" / n for n in names]
    tiles = sorted(set.intersection(*map(finished, runs)) & set(only or finished(runs[0])))
    n_variants = sum(1 for d in (root / "runs").iterdir() if d.is_dir() and (d / "run.json").exists())
    if len(tiles) == 0:
        print(f"0 tiles, four simulations each ({n_variants} tested variants in {root / 'runs'}). m and c in units of 0.001.")
        return
    pair_cells = tile_pairs(runs[0], tiles)
    n_pairs = len(pair_cells)
    rel_unc = pair_error_uncertainty(n_pairs)
    show_pair = n_pairs >= 2
    print(f"{len(tiles)} tiles in {n_pairs} pairs, four simulations each ({n_variants} tested variants in {root / 'runs'}). m and c in units of 0.001.")
    if show_pair:
        print(f"Errors: +- pair ({n_pairs}-pair delete-one jackknife, itself uncertain to ~{100 * rel_unc:.0f}% = 1/sqrt(2(K-1))) and (5' cell jackknife). Limits use the larger.")
    else:
        print(f"Errors: +- 5' cell jackknife (only {n_pairs} pair; pair scatter needs at least 2 pairs).")
    print("response, across is R_across / (1 + g^2), used by m; response, 4-sim mean is the mean over all four simulations, used by m, one response.")
    record = dict(
        tiles=tiles,
        n_pairs=n_pairs,
        pair_error_rel_unc=_json_num(rel_unc),
        error_columns=["value", "pair_jk", "cell_jk"],
        n_variants=n_variants,
        runs={},
    )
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
    col_w = 31 if show_pair else 24
    headers = [r.name for r in runs] + (["difference"] if len(runs) > 1 else [])
    scan_cuts = len(runs) > 1
    scan_wts = snr_cut_weightings(z) if scan_cuts else {}
    wanted = samples(by, split)
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        loaded = [load(r, tiles, pool, by, z, split, scan_cuts=scan_cuts) for r in runs]
        for name, (_, table) in weightings(z).items():
            scored = {s: [pool.submit(score_with_pairs, sums[name, s], extra[name] if s == "all" else None, table, pair_cells) for sums, extra in loaded] for s, _ in wanted}
            scan_scored = {}
            if scan_cuts and any(k[0] == name for k in scan_wts):
                for s, conds in wanted:
                    if _sample_uses_snr_scan(conds):
                        scan_scored[s] = {
                            f: [pool.submit(score_with_pairs, sums[(name, f), s], None, scan_wts[name, f][1], pair_cells) for sums, _ in loaded]
                            for f in SNR_CUT_FACTORS if f != 1.0
                        }
            for sample, futures in scored.items():
                if any(f.exception() for f in futures):  # a bin the weighting's cuts leave empty, as joint S/N 7-10 under a joint cut of 10
                    print(f"\n{name}, {sample}: no galaxies in some run ({next(f.exception() for f in futures if f.exception())})")
                    continue
                results = [f.result() for f in futures]
                scan_cols = None
                if sample in scan_scored:
                    futs_by_f = scan_scored[sample]
                    if not any(fut.exception() for futs in futs_by_f.values() for fut in futs):
                        by_run = [{1.0: results[r], **{f: futs_by_f[f][r].result() for f in futs_by_f}} for r in range(len(runs))]
                        scan_cols = average_m_cuts(by_run)
                print(f"\n{name}, {sample}\n  {'':22s}" + "".join(f"{h:>{col_w}s}" for h in headers))
                if show_pair:
                    print(f"  {'':22s}" + "".join(f"{'val +- pair (cell)':>{col_w}s}" for _ in headers))
                cell_errs = [error(dc, uc) for (_, dc, uc), _ in results]
                pair_errs = [error(dp, up) for _, (_, dp, up) in results]
                for k, key in enumerate(results[0][0][0]):
                    unit, _, digits = FORMAT.get(key, (1e3, "", 2))
                    cols = [(full[key], ep[k], ec[k]) for ((full, _, _), _), ep, ec in zip(results, pair_errs, cell_errs)]
                    if len(runs) > 1:
                        ((a, dac, uac), (_, dap, uap)), ((b, dbc, ubc), (_, dbp, ubp)) = results
                        cols.append((a[key] - b[key], error(dap - dbp, uap | ubp)[k], error(dac - dbc, uac | ubc)[k]))
                    print(f"  {key:22s}" + "".join(_fmt_col(v, ep, ec, unit, digits, show_pair) for v, ep, ec in cols))
                    record.setdefault(name, {}).setdefault(sample, {})[key] = [[_json_num(v), _json_num(ep), _json_num(ec)] for v, ep, ec in cols]
                    if key == "m" and scan_cols is not None:
                        print(f"  {SNR_CUT_KEY:22s}" + "".join(_fmt_col(v, ep, ec, 1e3, 2, show_pair) for v, ep, ec in scan_cols))
                        record.setdefault(name, {}).setdefault(sample, {})[SNR_CUT_KEY] = [[_json_num(v), _json_num(ep), _json_num(ec)] for v, ep, ec in scan_cols]
    out_path = json_out or (runs[0] / "score.json")
    out_path.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("set", type=Path), p.add_argument("run"), p.add_argument("--against")
    p.add_argument("--by", choices=[*BINS, "depth"], default="magnitude")
    p.add_argument("--tiles", nargs="+")
    p.add_argument("--json", type=Path, help="write JSON output to this path instead of RUN/score.json")
    a = p.parse_args()
    main(a.set, [a.run] + ([a.against] if a.against else []), a.by, a.tiles, a.json)
