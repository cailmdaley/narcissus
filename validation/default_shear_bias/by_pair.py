"""m of every pair of tiles, and whether the pairs scatter as their jackknife errors say.

    by_pair.py SET RUN [RUN2 ...]

A column for each run, then RUN minus each other run, for the survey's cuts and weights and for equal weights.
The last lines give chi^2 per degree of freedom around the mean of the pairs, and the error of the mean
from their scatter, to set beside the jackknife error in score.txt: an error common to a whole tile, such as that of
a coadd's PSF, shows only there."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

import score as S


def one(sums, table, cells):
    part = {shear: replace(s, arrays={k: a[..., cells, :] for k, a in s.arrays.items()}, labels=s.labels[cells]) for shear, s in sums.items()}
    full, deleted, used = S.score(part, None, table)
    return 1e3 * full["m"], 1e3 * deleted[:, 0], used


if __name__ == "__main__":
    root, names = Path(sys.argv[1]), sys.argv[2:]
    runs = [root / "runs" / n for n in names]
    tiles, size = sorted(set.intersection(*map(S.finished, runs))), S.CELLS**2
    pairs = sorted({(block, *pair) for block, pair, _ in S.tasks(runs[0]) if set(pair) <= set(tiles)})
    cells = [np.concatenate([np.arange(size) + tiles.index(t) * size for t in p[1:]]) for p in pairs]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        loaded = [S.load(r, tiles, pool)[0] for r in runs]
        for name, (_, table) in S.weightings().items():
            jobs = [[pool.submit(one, sums[name, "all"], table, c) for c in cells] for sums in loaded]
            results = [[j.result() for j in js] for js in jobs]
            print(f"\n{name}: m in units of 0.001\n{'':12s}" + "".join(f"{n:>26s}" for n in names + [f"minus {n}" for n in names[1:]]))
            table = []
            for i, p in enumerate(pairs):
                m, d, used = zip(*(r[i] for r in results))
                row = [(a, S.error(b, u)) for a, b, u in zip(m, d, used)]
                row += [(m[0] - m[k], S.error(d[0] - d[k], used[0] | used[k])) for k in range(1, len(runs))]
                table.append(row)
                print(f"{p[0]} {p[1]:9s}" + "".join(f"{v:>+16.1f} +- {e:<6.1f}" for v, e in row))
            v, e = np.moveaxis(np.array(table), -1, 0)
            mean = (v / e**2).sum(0) / (1 / e**2).sum(0)
            print(f"{'chi2 / dof':12s}" + "".join(f"{x:>26.2f}" for x in (((v - mean) / e) ** 2).sum(0) / (len(v) - 1)))
            print(f"{'error':12s}" + "".join(f"{x:>26.2f}" for x in v.std(0, ddof=1) / len(v) ** 0.5), flush=True)
