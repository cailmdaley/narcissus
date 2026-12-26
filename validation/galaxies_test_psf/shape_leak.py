"""A wrong PSF model and a leak of the shape measurement are different faults. Which of them can the Euclid test see? usage: shape_leak.py TILE N OUT.json

Euclid's Sersic fits of N galaxies, drawn on MegaCam pixels through a PSF of ellipticity +-0.05 and measured as ShapePipe does (ngmix, one Gaussian,
metacalibration with a round Gaussian PSF), each at two orientations 90 degrees apart. The prediction is drawn with the PSF model and measured alike:
  alone           the shape, no Euclid: its slope on the PSF's ellipticity is the measurement's own leak
  minus clean     less the shape of the prediction without noise
  minus noisy     less the shape of the prediction with noise of the same level
  PSF error       response to a true PSF that differs from the model by a shear of 0.01, without noise
The pixel fit of `leftover.py` measures no shape, so it sees PSF errors only.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "euclid_truth"))
from euclid import catalog, magnitude
from paired_shapes import PIX, fit

E, WRONG = 0.05, 0.01
DEPTH = 24.9  # UNIONS r, 10 sigma, point source
BINS = ((20, 22), (22, 23), (23, 24))


def main(tile, n, out):
    import galsim

    c = catalog(tile)
    mag, col = magnitude(c["FLUX_DETECTION_TOTAL"]), lambda k: np.array(c["SERSIC_SERSIC_VIS_" + k], float)
    nser, re, q = col("INDEX"), col("RADIUS"), np.clip(col("AXIS_RATIO"), 0.1, 1)
    good = (np.array(c["POINT_LIKE_PROB"]) < 0.1) & (np.array(c["SPURIOUS_FLAG"]) == 0) & (nser > 0.31) & (nser < 5.4) & (re * np.sqrt(q) > 0.12) & (re < 1.5) & (mag > 20) & (mag < 24)
    rng = np.random.default_rng(6)
    rows = np.sort(np.concatenate([rng.permutation(np.flatnonzero(good & (mag > lo) & (mag < hi)))[: n // 3] for lo, hi in BINS]))
    base = galsim.Convolve(galsim.Moffat(beta=3.5, fwhm=0.66), galsim.Pixel(PIX))
    draw = lambda o, side: o.drawImage(nx=side, ny=side, scale=PIX, method="no_pixel", dtype=float).array
    star = draw(base, 51)
    sigma = 10 ** (-0.4 * (DEPTH - 23.9)) / 10 / np.sqrt((star**2).sum()) * (star**2).sum()
    shapes = np.full((len(rows), 2, 2, 4, 7), np.nan)
    for i, r in enumerate(rows):
        g = galsim.Sersic(n=nser[r], half_light_radius=re[r] * np.sqrt(q[r]), flux=10 ** (-0.4 * (mag[r] - 23.9))).shear(q=q[r], beta=rng.uniform(0, 180) * galsim.degrees)
        noise = rng.normal(size=(2, 51, 51)) * sigma
        for s, e in enumerate((E, -E)):
            psf = base.shear(g1=e)
            for turn in (0, 1):
                o = g.rotate(90 * turn * galsim.degrees)
                clean, wrong = (draw(galsim.Convolve(o, p), 51) for p in (psf, psf.shear(g1=WRONG)))
                shapes[i, s, turn] = fit((np.array([clean, wrong, clean + noise[0], clean + noise[1]]), draw(psf, 51), sigma, 100 + i))
        if i % 100 == 0:
            print(i, len(rows), flush=True)
    ok = np.isfinite(shapes).all((1, 2, 3, 4)) & (shapes[:, 0, 0, 2, 4] > 10)
    a, m, result = shapes[ok].mean(2), mag[rows][ok], {}
    print(ok.sum(), "of", len(rows), "galaxies measured in every version, S/N above 10")
    for lo, hi in ((20, 24), *BINS):
        k = (m > lo) & (m < hi)
        R = a[k][:, :, :, 2].mean((0, 1))  # clean, clean with wrong PSF, noisy, noisy again
        x = a[k][..., 0] / R
        slope = lambda v: (v[:, 0] - v[:, 1]) / (2 * E)
        lines = {"alone": slope(x[..., 2:].mean(-1)), "alone, no noise": slope(x[..., 0]), "minus clean": slope(x[..., 2:].mean(-1) - x[..., 0]), "minus noisy": slope(x[..., 2] - x[..., 3]),
                 "PSF error": (x[..., 1] - x[..., 0]).mean(1) / WRONG}
        result[f"{lo}-{hi}"] = {key: [float(v.mean()), float(v.std() / np.sqrt(k.sum()))] for key, v in lines.items()} | dict(n=int(k.sum()), R=R.tolist())
        print(f"VIS {lo} to {hi}, {k.sum()}:", "; ".join(f"{key} {v.mean():+.4f}±{v.std() / np.sqrt(k.sum()):.4f}" for key, v in lines.items()))
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
