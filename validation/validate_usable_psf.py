"""Which PSFEx model a drawn chip should have, judged by the real stars on that chip.

    validate_usable_psf.py KIT_EXP_DIR STARS_DIR OUT.png [--workers 2]

KIT_EXP_DIR holds one archive per exposure with its 40 PSFEx models; STARS_DIR the star tables
(`stars.parquet`) of a later run of ShapePipe on the same images, v2.1.0-rc.2, with other models and
another choice of stars. For each star the script takes the adaptive-moment size and ellipticity of the
PSF that a drawn star would have there, by three rules: the chip's own model, the nearest model that
passes ShapePipe's star count and chi2 (22 stars, 2), and the nearest of `usable_chips`."""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import galsim
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.survey.surveys.unions_conditions import CCD_NX, CCD_NY, LIGHT_SHARE_TOLERANCE, OVERSCAN_X, PsfExModel, trim_megacam_header, usable_chips

COLUMNS = ["EXPOSURE", "CCD_NB", "X", "Y", "HSM_T_STAR", "HSM_G1_STAR", "HSM_G2_STAR"]


def moments(stamp):
    """T [arcsec^2], g1, g2 of a PSF on the chip's pixels."""
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(stamp), scale=0.187), strict=False)
    return (np.nan,) * 3 if m.error_message else (2 * (m.moments_sigma * 0.187) ** 2, m.observed_shape.g1, m.observed_shape.g2)


def exposure(stars, path):
    """Rows of star T, g1, g2, then the same of the PSF by each rule; the source chips by rule; the light shares."""
    warnings.simplefilter("ignore")
    kit = np.load(path)
    hduls = {c: fits.HDUList.fromstring(kit[f"psf{c}"].tobytes()) for c in range(40) if f"psf{c}" in kit.files and kit[f"psf{c}"].size}
    models = {c: PsfExModel.from_hdul(h) for c, h in hduls.items()}
    center = np.array([WCS(trim_megacam_header(fits.Header.fromstring(str(t)))).all_pix2world([[CCD_NX / 2, CCD_NY / 2]], 1)[0] for t in kit["heads"][1:]])
    at = (center - center.mean(0)) * [np.cos(np.radians(center[:, 1].mean())), 1]
    distance = np.hypot(*(at[:, None] - at).transpose(2, 0, 1))
    passing = [c for c, h in hduls.items() if h[1].header["ACCEPTED"] >= 22 and h[1].header["CHI2"] <= 2]
    source = np.stack([np.array(ok)[distance[:, ok].argmin(1)] for ok in (list(models), passing, usable_chips(models))])
    s = stars.get(int(path.stem), np.zeros((0, len(COLUMNS))))
    chip, x, y = s[:, 1].astype(int), s[:, 2] - OVERSCAN_X - 1, s[:, 3] - 1
    psf = np.full((3, len(s), 3), np.nan)
    for rule, chosen in enumerate(source[:, chip]):
        new = np.ones(len(s), bool) if rule == 0 else chosen != chip
        psf[rule] = psf[0]
        for c in np.unique(chosen[new]):
            i = np.flatnonzero(new & (chosen == c))
            psf[rule, i] = [moments(p) for p in models[c].evaluate(x[i], y[i])]
    return s[:, 4:7], psf, source, np.array([models[c].light_share() for c in sorted(models)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exposures", type=Path), p.add_argument("stars", type=Path), p.add_argument("out"), p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    paths = sorted(a.exposures.glob("*.npz"))
    stars = []
    for f in sorted(a.stars.rglob("stars.parquet")):
        t = pq.read_table(f, columns=[*COLUMNS, "HSM_FLAG_STAR", "HSM_FLAG_PSF"])
        t = np.stack([t[c].to_numpy().astype(float) for c in t.column_names], 1)
        stars.append(t[(t[:, -1] == 0) & (t[:, -2] == 0) & np.isin(t[:, 0], [int(q.stem) for q in paths]), :-2])
    stars = np.unique(np.concatenate(stars), axis=0)  # patches overlap
    ids, first = np.unique(stars[:, 0], return_index=True)
    stars = dict(zip(ids.astype(int), np.split(stars, first[1:])))
    with ProcessPoolExecutor(a.workers) as pool:
        out = list(pool.map(partial(exposure, stars), paths, chunksize=4))

    source, share = np.stack([o[2] for o in out]), np.stack([o[3] for o in out])
    star = np.concatenate([o[0] for o in out])
    psf = np.concatenate([o[1] for o in out], 1)
    scale = np.nanmedian(star[:, 0] / psf[0, :, 0])  # a star between pixels is not quite its samples
    wrong = ~(np.abs(star[:, 0] / (scale * psf[..., 0]) - 1) < 0.1)
    shape = np.sqrt(np.nanmean(np.clip(star[:, 1:] - psf[..., 1:], -0.1, 0.1) ** 2, (1, 2)))
    size = np.repeat([np.nanmedian(o[1][0, :, 0]) if len(o[0]) else np.nan for o in out], [len(o[0]) for o in out])
    sharp = size < 0.1
    print(f"{len(paths)} exposures, {len(star)} stars, {sharp.sum()} of them in exposures with T below 0.1 arcsec^2")
    for rule, name in enumerate(("its own model", "nearest passing ShapePipe's gate", "nearest usable")):
        borrowed = source[:, rule] != np.arange(40)
        print(f"{name}: {borrowed.sum()} of {borrowed.size} chips borrow; PSF size off by over 10% for {wrong[rule].mean():.3f} of the stars, "
              f"{wrong[rule][sharp].mean():.3f} in the sharp exposures; ellipticity residual {shape[rule]:.4f} rms")
    print("fewest usable chips in an exposure:", min(len(set(s[2])) for s in source))

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    departure = share - np.median(share, (1, 2))[:, None, None]
    worst = np.take_along_axis(departure, np.abs(departure).argmax(2)[..., None], 2)[..., 0]
    left.hist(np.clip(worst, -0.6, 0.6).ravel(), np.linspace(-0.6, 0.6, 61))
    left.set(yscale="log", xlabel="largest departure of a chip's light share\nfrom its exposure's median", ylabel="PSFEx models")
    [left.axvline(v, color="k", lw=1, ls=":") for v in (-LIGHT_SHARE_TOLERANCE, LIGHT_SHARE_TOLERANCE)]
    bins = np.linspace(-1, 0.6, 81)
    for rule, name in ((1, "nearest passing ShapePipe's gate"), (2, "nearest usable model")):
        right.hist(np.clip(star[sharp, 0] / (scale * psf[rule][sharp, 0]) - 1, -1, 0.6), bins, histtype="step", label=name)
    right.set(yscale="log", xlabel="size of the real star over that of the drawn PSF, minus 1", ylabel="stars in the sharpest exposures")
    right.legend(frameon=False)
    fig.savefig(a.out, dpi=150)
