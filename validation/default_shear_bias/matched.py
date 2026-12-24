"""The change of m1 and m2 for the objects both runs keep, and for the ones only one of them keeps.

    matched.py SET NEW OLD

On every sky and metacalibrated image, rows that pass the cuts are matched between the runs (mutually nearest, within 0.4 arcsec).
'same objects' compares the two runs on matched rows only; the rest of the change is made by unmatched rows."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import score as S
from sp_validation import response
from sp_validation.image_sims.truth import apply_star_mask
from sp_validation.sample import pipeline
root, NEW, OLD = Path(sys.argv[1]), *sys.argv[2:4]
runs = [root / "runs" / n for n in (NEW, OLD)]
BR = ("ns", "p1", "m1", "p2", "m2")

def one(job):
    block, tile, shear, paths, tiles = job
    truth = np.load(root / f"truth/{block}.npz"); cfg = json.loads((root / f"blocks/{block}.json").read_text())
    centre = cfg["tile_centres"][cfg["tiles"].index(tile)]
    sky, here = S.plane(*truth["centre"]), S.plane(*centre)
    star = sky.all_pix2world(np.stack([truth["star_X"], truth["star_Y"]], 1).astype(float) / 3600, 0).T
    data = []
    for p in paths:
        rows = S.read(p)
        derived, kept = pipeline.preselect(rows, S.SELECTION, tiles)
        data.append((rows, kept[-1] & apply_star_mask(derived["RA"], derived["Dec"], *star, truth["star_MAG"]), derived))
    out = np.zeros((2, 2, 2, 5, 3, S.CELLS**2))  # weighting, run, (all, common), branch, (w, w g1, w g2), cell
    count = np.zeros((2, 2, 2))
    for wi, (name, (weighting, table)) in enumerate(S.weightings().items()):
        for bi, b in enumerate(BR):
            r = []
            for rows, keep, derived in data:
                c = weighting.branch(rows, b)
                s = response.SUFFIX[b]
                on = keep & response.select(c, weighting.cuts)
                ra, dec = (rows[f"NGMIX_RA_{s}"], rows[f"NGMIX_DEC_{s}"]) if "NGMIX_SLOT" in rows else (derived["RA"], derived["Dec"])
                w = response.weights(table, {k: v[on] for k, v in c.items()}, weighting.sigma_e)
                xy = here.all_world2pix(np.stack([ra[on], dec[on]], 1), 0)
                cxy = here.all_world2pix(np.stack([derived["RA"][on], derived["Dec"][on]], 1), 0)
                i, j = np.clip((cxy + 0.25) * 2 * S.CELLS, 0, S.CELLS - 1).astype(int).T
                r.append((xy * 3600, w, c["g1"][on], c["g2"][on], i * S.CELLS + j))
            trees = [cKDTree(q[0]) for q in r]
            d, j = trees[1].query(r[0][0]); _, back = trees[0].query(r[1][0])
            common = (d < 0.4) & (back[j] == np.arange(len(d)))
            masks = [common, np.isin(np.arange(len(r[1][0])), j[common])]
            for run in range(2):
                _, w, g1, g2, cell = r[run]
                for k, m in enumerate((np.ones(len(w), bool), masks[run])):
                    for q, v in enumerate((w, w * g1, w * g2)):
                        out[wi, run, k, bi, q] = np.bincount(cell[m], v[m], S.CELLS**2)
                    if bi == 0:
                        count[wi, run, k] = m.sum()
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
    X = np.stack([np.concatenate([next(o for t, s, o, _ in done if t == tile and s == shear) for tile in tiles], -1) for shear in S.SHEARS])  # sky, weighting, run, kind, branch, 3, cell
    N = sum(c for *_, c in done) / 4
    used = X[:, 0, 0, 0, 0, 0].sum(0) > 0
    n = used.sum()
    err = lambda d: np.sqrt((n - 1) / n * ((d - d.mean(0)) ** 2).sum(0))
    print(f"{NEW} minus {OLD}, {len(tiles)} tiles. columns: m1 m2 mean m1-m2 S1 S2 R1 R2, 1e-3")
    for wi, name in enumerate(S.weightings()):
        print(name, "rows per sky: new", N[wi, 0], "older", N[wi, 1])
        V = {}
        for run in range(2):
            for k in range(2):
                x = X[:, wi, run, k]
                tot = x.sum(-1)
                V[run, k] = (m12(tot), np.array([m12(tot - x[..., c]) for c in np.flatnonzero(used)]))
        d = [(V[0, k][0] - V[1, k][0], V[0, k][1] - V[1, k][1]) for k in range(2)]
        for lab, (f, l) in (("everything", d[0]), ("same objects", d[1]), ("unmatched rows' part", (d[0][0] - d[1][0], d[0][1] - d[1][1]))):
            print(f"  {lab:22s}", f, "+-", err(l))
        for run, lab in enumerate((NEW, OLD)):
            print(f"  {lab}, all minus same objects", V[run, 0][0] - V[run, 1][0], "+-", err(V[run, 0][1] - V[run, 1][1]))
