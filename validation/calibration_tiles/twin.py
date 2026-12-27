"""Make the mixed-seeing twin of a calibration pair: the same truth, noise and z donor, with each r exposure zoomed (draw.py psf_zoom) to a sharp or a blurry seeing, measured as ShapePipe measures its PSF.

    twin.py SET PAIR TWIN [--psf-run RUN_DIR] [--sharp-exposures E ...] [--sharp 0.43] [--blurry 0.81]          (in the ShapePipe image)

RUN_DIR (default SET/runs/r-alone) is a run whose final_cat has the per-exposure PSF columns (HSM_T_PSF_n, EXP_ID_n) for PAIR. Each exposure's
native FWHM is the median over the pair's galaxies of its HSM_T_PSF; the sharp exposures are the subset that brings the
median over galaxies of harmonic over arithmetic mean T_PSF closest to 0.7 (real tile 439.239), with the fewest galaxies
left without spread, and among those the smallest zoom. Writes TWIN/{pairs.csv, donors.csv, blocks/PAIR.json (with
psf_zoom), truth/PAIR.npz, configs/*.yaml}, and links TWIN/runs/PAIR-<run> to SET's runs, so that
score.sh TWIN r-and-z --against PAIR-r-and-z --tiles ... compares the twins. Then: run_draw.sh TWIN 1 PAIR, measure.py
TWIN <run> --config TWIN/configs/<run>.yaml --shapepipe CHECKOUT (once), run_measure.sh TWIN <run> 48 PAIR."""
import argparse
import csv
import glob
import itertools
import json
import shutil
import sys
from pathlib import Path

import galsim
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "leakage_sims"))
from narcissus.images.five_band.draw_r import zoom as zoom_basis  # noqa: E402

FWHM = lambda T: 2.3548 * np.sqrt(np.asarray(T) / 2)  # HSM T = 2 sigma^2, arcsec^2


def size(image):
    return galsim.hsm.FindAdaptiveMom(galsim.Image(np.asarray(image, float))).moments_sigma


def zoom_for(truepsf, ratio):
    """The zoom s of draw.zoom that grows the HSM size of an exposure's PSF by ``ratio`` (s differs from ratio because
    the pixel response stays one pixel), from the constant term of its models on five chips."""
    basis = np.load(truepsf)["basis"][[0, 10, 20, 30, 39], :1]
    s = ratio
    for _ in range(4):
        got = np.mean([size(zoom_basis(b, s)[0]) / size(b[0]) for b in basis])
        s *= ratio / got
    return s

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("pair"), p.add_argument("twin", type=Path)
    p.add_argument("--psf-run", type=Path)
    p.add_argument("--sharp-exposures", nargs="+", help="these exposures sharp, instead of the subset chosen")
    p.add_argument("--sharp", type=float, default=0.43), p.add_argument("--blurry", type=float, default=0.81)
    a = p.parse_args()

    T, X = {}, []
    for path in glob.glob(f"{a.psf_run or a.set / 'runs/r-alone'}/out/{a.pair}_*_1p2z/products/tiles/*/*/final_cat-*.hdf5"):
        with h5py.File(path) as f:
            gal = (f["NGMIX_DETECTED_NOSHEAR"][:] == 1) & (f["STAR_FLAG"][:] == 0) & (f["MASK_NATIVE"][:] == 0)
            n = sum(k.startswith("EXP_ID_") for k in f)
            t = np.stack([f[f"HSM_T_PSF_{i}"][:][gal] for i in range(1, n + 1)], 1)
            x = np.stack([f[f"EXP_ID_{i}"][:][gal] for i in range(1, n + 1)], 1)
        for e in np.unique(x[x > 0]):
            T.setdefault(str(e), []).append(t[x == e])
        X.append(np.pad(x, ((0, 0), (0, 12 - n)), constant_values=-1))
    native = {e: float(FWHM(np.median(np.concatenate(v)))) for e, v in T.items()}
    X = np.concatenate(X).astype(str)
    exps = sorted(native)
    ts, tb = 2 * (a.sharp / 2.3548) ** 2, 2 * (a.blurry / 2.3548) ** 2
    best = None
    for k in range(1, len(exps)):
        for sub in [tuple(a.sharp_exposures)] if a.sharp_exposures else itertools.combinations(exps, k):
            t = np.where(np.isin(X, sub), ts, tb)
            t[X == "-1"] = np.nan
            r = (1 / np.nanmean(1 / t, 1)) / np.nanmean(t, 1)
            zoom = [(a.sharp if e in sub else a.blurry) / native[e] for e in exps]
            score = (round(abs(np.median(r) - 0.7), 3), round(np.mean(r > 0.95), 2), -min(zoom))
            if best is None or score < best[0]:
                best = (score, sub, np.median(r), np.mean(r > 0.95))
    _, sharp, med, flat = best
    zoom = {e: float(round(zoom_for(a.set / "images" / a.pair / "truepsf" / f"{e}.npz", (a.sharp if e in sharp else a.blurry) / native[e]), 4)) for e in exps}
    print("native FWHM", {e: round(v, 3) for e, v in native.items()})
    print(f"sharp {sharp}: median harmonic/arithmetic {med:.3f}, galaxies without spread {flat:.2f}; zoom {zoom}")

    for d in ("blocks", "truth", "logs", "configs", "runs"):
        (a.twin / d).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.set / "pairs.csv")))
    with open(a.twin / "pairs.csv", "w") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader(), w.writerow(next(r for r in rows if r["pair"] == a.pair))
    donors = {r["pair"]: r["donor"] for r in csv.DictReader(open(a.set / "donors.csv"))}
    (a.twin / "donors.csv").write_text(f"pair,donor\n{a.pair},{donors.get(a.pair, '254.289')}\n")
    block = json.load(open(a.set / "blocks" / f"{a.pair}.json")) | {"psf_zoom": zoom}
    assert set(zoom) == {e for v in block["tile_exposures"].values() for e in v}, "every exposure of the block needs a zoom"
    json.dump(block, open(a.twin / "blocks" / f"{a.pair}.json", "w"))
    shutil.copy(a.set / "truth" / f"{a.pair}.npz", a.twin / "truth" / f"{a.pair}.npz")
    for c in (a.set / "configs").glob("r-*.yaml"):
        (a.twin / "configs" / c.name).write_text(f"# The mixed-seeing twin of {a.set.name} pair {a.pair}.\n"
                                                 + c.read_text().replace(f"/{a.set.name}/", f"/{a.twin.name}/"))
    for r in (a.set / "runs").iterdir():
        if (r / "run.json").exists() and not (a.twin / "runs" / f"{a.pair}-{r.name}").exists():
            (a.twin / "runs" / f"{a.pair}-{r.name}").symlink_to(r.resolve())
