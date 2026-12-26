"""Score ShapePipe's fit to the stars' pixels (`stack5`) against the true PSF of simulated MegaCam exposures.

Draws 40-chip exposures with `narcissus.images.psf.pixel_sim` (atmosphere $\lambda^{-1.2}$ so the whole
PSF scales as $\lambda^{-0.95}$), fits their training stars with ShapePipe's fit to the stars' pixels
(`stack5`, `rung2_nonaffine` via `jax_psf_package.narcissus_adapter.fit_predict`), and compares its PSF
with the truth at the held-out stars and at random galaxy positions with galaxy colors
(g - i = 0.55 +- 0.45, against 1.15 +- 0.35 for the stars). Two fits: `default` receives exact colors
and the simulator's own spectra, as ShapePipe's `stack5` does, and `no_color` leaves colors out.

`--chips-as-drawn` leaves out the turn of the top chips (see `camera_frame`): a control, whose score
must be much worse.

Needs ShapePipe's `src` on PYTHONPATH and its imports `cs_util` and `sqlitedict`. An exposure takes about
45 s on 8 cores:

    PYTHONPATH=src:SHAPEPIPE/src python validation/validate_shapepipe_psf.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from shapepipe.modules.psfex_reg_package.psfex_reg import is_top_ccd

from narcissus.images.psf.pixel_sim import (
    PixelExposure,
    measure_higher_moments_batch,
    score_pixel_model_on_exposure,
    simulate_pixel_exposure,
)

# Puts the simulated stars at r = 18.7 to 22: inside ShapePipe's cuts on training stars (18 to 22.5)
# and on the stars that measure the brighter-fatter effect (18.3 to 22.3).
ZEROPOINT = 31.0
STAR_GI = 1.15  # color of the true PSF at the held-out stars
FITS = ("default", "no_color")
TARGETS = ("held_out_stars", "galaxies")


def camera_frame(exp: PixelExposure, ccd, x, y, dx, dy, turn_top: bool = True):
    """Positions and sub-pixel offsets as the camera reads them out, and the function that turns stamps.

    `pixel_sim` draws every chip aligned with the focal plane, x and y from 0 to the chip's size.
    ShapePipe gets the pixels of the camera, whose top half is mounted upside down, counts them from
    1, and turns the top chips back itself. Turning a stamp twice gives the stamp."""
    nx, ny = exp.layout.ccd_shape_px
    top = np.array([turn_top and is_top_ccd(c) for c in ccd])
    sign = np.where(top, -1.0, 1.0)

    def turn(stamps):
        return np.where(top[:, None, None], stamps[:, ::-1, ::-1], stamps)

    return (np.where(top, nx - x, x) + 0.5, np.where(top, ny - y, y) + 0.5, sign * dx, sign * dy), turn


def centroids(stamps, scale, badpix=None):
    """Adaptive centroid of each stamp, which stands for SExtractor's windowed position."""
    m = measure_higher_moments_batch(stamps, scale, badpix=badpix)
    return np.nan_to_num(m["cx"]), np.nan_to_num(m["cy"]), m["status"] == 0


def fit_shapepipe(exp: PixelExposure, targets: dict, *, color: bool, turn_top: bool = True) -> dict:
    """ShapePipe's fit to the training stars of `exp`, evaluated at `targets` (ccd, x, y, gi, true stamps)."""
    from shapepipe.modules.jax_psf_package.narcissus_adapter import fit_predict

    cfg = exp.config
    dx, dy, measured = centroids(exp.stamps_noisy, cfg.pixel_scale_arcsec, exp.badpix)
    (x, y, dx, dy), turn = camera_frame(exp, exp.ccd, exp.x_px, exp.y_px, dx, dy, turn_top)
    zu, zv = exp._field_state["zdir"]
    stars = SimpleNamespace(
        stamps=turn(exp.stamps_noisy),
        masks=turn(~exp.badpix),
        ccd=exp.ccd,
        x_px=x,
        y_px=y,
        dx_px=dx,
        dy_px=dy,
        sky_sigma=cfg.sky_rms_adu,
        gain=cfg.gain_e_per_adu,
        snr=exp.snr,
        mag=ZEROPOINT - 2.5 * np.log10(exp.flux),
        g_i=exp.gi_color if color else None,
        obs_geom={
            "tan2_z": exp.conditions["airmass"] ** 2 - 1.0,
            "dcr_u1": zu**2 - zv**2,
            "dcr_u2": 2.0 * zu * zv,
        },
    )
    tdx, tdy, _ = centroids(targets["stamps"], cfg.pixel_scale_arcsec)
    at, turn = camera_frame(exp, targets["ccd"], targets["x"], targets["y"], tdx, tdy, turn_top)
    out = fit_predict(
        stars,
        targets["ccd"],
        *at,
        train_mask=~exp.is_reserve & measured,
        target_gi=targets["gi"] if color else None,
    )
    return {**out, "stamps": turn(out["stamps"])}


def score_exposure(seed: int, n_gal: int, turn_top: bool) -> dict:
    exp = simulate_pixel_exposure(seed, measure_hsm=False)
    held_out = np.flatnonzero(exp.is_reserve)

    rng = np.random.default_rng(seed + 99991)
    nx, ny = exp.layout.ccd_shape_px
    margin = exp.config.stamp_size // 2 + 4
    ccd = rng.integers(0, exp.layout.n_ccd, size=n_gal)
    x, y = rng.uniform(margin, nx - margin, size=n_gal), rng.uniform(margin, ny - margin, size=n_gal)
    dx, dy = rng.uniform(-0.5, 0.5, size=(2, n_gal))
    gi = np.clip(rng.normal(0.55, 0.45, size=n_gal), -0.2, 2.0)
    galaxies = exp.eval_true_psf_at(ccd, x, y, gi_color=gi, dx_px=dx, dy_px=dy)

    n = len(held_out)
    targets = {
        "ccd": np.concatenate([exp.ccd[held_out], ccd]),
        "x": np.concatenate([exp.x_px[held_out], x]),
        "y": np.concatenate([exp.y_px[held_out], y]),
        "gi": np.concatenate([np.full(n, STAR_GI), gi]),
        "stamps": np.concatenate([exp.stamps_true_psf[held_out], galaxies["stamps"]]),
    }
    row = {"seed": seed, "seeing_arcsec": exp.conditions["seeing_fwhm_arcsec"]}
    for fit in FITS:
        out = fit_shapepipe(exp, targets, color=fit == "default", turn_top=turn_top)
        stamps, var = out["stamps"], out["post_var_tgt"]
        row[fit] = {
            "fit_seconds": out["seconds"],
            "held_out_stars": score_pixel_model_on_exposure(exp, stamps[:n], held_out, post_var=var[:n]),
            "galaxies": score_pixel_model_on_exposure(exp, stamps[n:], truth=galaxies, post_var=var[n:]),
        }
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-exp", type=int, default=16)
    ap.add_argument("--n-gal", type=int, default=320)
    ap.add_argument("--seed", type=int, default=8000)
    ap.add_argument("--chips-as-drawn", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("validation/results/shapepipe_psf.json"))
    args = ap.parse_args()

    rows = []
    for seed in range(args.seed, args.seed + args.n_exp):
        t0 = time.time()
        rows.append(score_exposure(seed, args.n_gal, not args.chips_as_drawn))
        var = [f"{rows[-1][f][t]['true_var_e_per_comp'] * 1e6:.2f}" for f in FITS for t in TARGETS]
        print(seed, f"{time.time() - t0:.0f} s, ellipticity error variance [1e-6]:", *var, flush=True)

    summary = {}
    for fit in FITS:
        summary[fit] = {}
        for target in TARGETS:
            summary[fit][target] = {}
            for key in rows[0][fit][target]:
                v = np.array([r[fit][target][key] for r in rows], dtype=float)
                mean, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
                summary[fit][target][key] = {"mean": mean, "se": se}
                print(f"{fit:9s} {target:15s} {key:24s} {mean:.4g} +- {se:.2g}")
    args.out.write_text(json.dumps({"summary": summary, "per_exposure": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
