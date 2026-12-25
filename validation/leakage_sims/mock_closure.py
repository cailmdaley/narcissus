"""The catalog-level mock against the image simulations: do the leakage estimators return the same numbers?

    mock_closure.py CONFIG COEFFICIENTS.json SEED OUT.npz [--fitted-truth] [NN ...]

Each block is remade without images from its galaxies, held-out stars, chips and true PSFs
(`narcissus.observe.psf_leakage`): every exposure's PSF is fitted again to stars with new noise, by
ShapePipe's own interpolation (`star_field`, which with `joint_stars` sets the moments of the model
everywhere), each exposure of a galaxy leaks that model and its error into the shape with the
coefficients of `response_fit.py`, and the scatter of the simulated shapes is added, shuffled.
`star_estimators.run` then gives what it gives on the images, one file per SEED. The stars that train
the PSF are not in `catalog.h5`: they are drawn uniformly over each chip, nine to each held-out star,
with the held-out stars' S/N and the true PSF of their place.

The PSFs the images are drawn with vary across a chip more than the sky's: they are PSFEx models of single chips, whose
fit noise is part of the drawing. With --fitted-truth the mock's true PSF is what ShapePipe fitted to the images without the
held-out stars, whose variation across a chip is that of real stars."""
import json
import sys

import h5py
import jax
import numpy as np
from scipy.spatial import cKDTree
from shapepipe.modules.jax_psf_package import gp_kernel
from shapepipe.modules.psfex_reg_package import star_field
from shapepipe.modules.psfex_reg_package.psfex_reg import ccd_coordinates

from block import NX, NY
from direct_leakage import predictors
from narcissus.observe.psf_leakage import average_exposures, fit_chips, leakage, leakage_terms
from star_estimators import run, star_and_model

jax.config.update("jax_enable_x64", True)
TRAINING = 9  # stars that train the PSF for each one held out


def star_noise(stars):
    """Scatter of (g1, g2, T / T_true) about the truth as a function of S/N, from the held-out stars."""
    off = star_and_model(stars)[0] - stars["true"]
    off[:, 2] /= stars["true"][:, 2]
    ok = np.isfinite(off).all(1)
    snr, off = stars["SNR"][ok], off[ok]
    edges = np.quantile(snr, np.linspace(0, 1, 13))
    rows = [(snr >= a) & (snr <= b) for a, b in zip(edges, edges[1:])]
    centre = np.log([np.median(snr[m]) for m in rows])
    g, t = (np.log([1.4826 * np.median(np.abs(off[m][:, c])) for m in rows]) for c in (slice(0, 2), 2))
    return lambda s: np.exp(np.stack([np.interp(np.log(s), centre, v) for v in (g, g, t)], 1))


def shapepipe_fit(chip, xy, psf, snr, at_chip, at):
    """ShapePipe's PSF model (g1, g2, T) at pixels ``at`` of ``at_chip``, from stars with measured ``psf`` and ``snr``.

    A chip is 100 times its exposure plus its CCD. A chip without stars takes its model from the exposure's others."""
    out = np.full((len(at), 3), np.nan)
    for exposure in np.unique(at_chip // 100):
        stars, wanted = chip // 100 == exposure, at_chip // 100 == exposure
        geometry = [star_field.points(c, *ccd_coordinates(xy[stars & (chip == exposure * 100 + c)])) for c in range(40)]
        order = np.concatenate([np.flatnonzero(stars & (chip == exposure * 100 + c)) for c in range(40)])
        geom_tr = {k: np.concatenate([g[k] for g in geometry]) for k in geometry[0]}
        mean = psf[order].mean(0)
        values = psf[order] - mean[None]
        values[:, 2] /= mean[2]
        ccds = np.unique(at_chip[wanted] % 100)
        node_parts = [star_field.points(c, *star_field.grid_nodes()) for c in ccds]
        geom_te = {k: np.concatenate([g[k] for g in node_parts]) for k in node_parts[0]}
        s = np.maximum(snr[order], 1.0)
        inv_var = np.column_stack([(s / 0.985) ** 2, (s / 0.985) ** 2, (s / 2.35) ** 2])
        F3 = np.zeros((len(order), 3, 3), dtype=np.float64)
        F3[:, 0, 0], F3[:, 1, 1], F3[:, 2, 2] = inv_var[:, 0], inv_var[:, 1], inv_var[:, 2]
        res = gp_kernel.solve_stage2_fisher_gp(
            geom_tr_raw=geom_tr,
            geom_te_raw=geom_te,
            F3_tr=F3,
            h3_tr=inv_var * values,
            base_theta_tr=np.zeros((len(order), 3), dtype=np.float64),
            chi2_tr=np.ones(len(order), dtype=np.float64),
            mag_tr=np.full(len(order), 20.0, dtype=np.float64),
            cov_idx=np.empty(0, dtype=np.int32),
            kernel="exp",
            fit_gp_hyper=False,
            fit_gp_noise=False,
            use_brighter_fatter=False,
            n_irls=1,
            return_loo=False,
        )
        n_nodes = star_field.GRID_NY * star_field.GRID_NX
        for k, ccd in enumerate(ccds):
            on = at_chip == exposure * 100 + ccd
            grid = res["pred_mean"][k * n_nodes : (k + 1) * n_nodes].T.reshape(3, star_field.GRID_NY, star_field.GRID_NX)
            out[on] = mean + star_field.on_ccd_grid(grid, at[on]) * [1, 1, mean[2]]
    return out


def remade(coefficients, seed, truth="true"):
    """A function for `read_block` that replaces fitted PSFs, star shapes and galaxy shapes by mock ones; ``truth`` names the column of `catalog.h5` taken as the true PSF."""

    def remake(g, s, outs):
        rng = np.random.default_rng([seed, int(s["exposure"][0])])
        scatter, s = star_noise(s), dict(s, true=s[truth])
        objects = []
        for half, out in enumerate(outs):
            with h5py.File(f"{out}/catalog.h5") as h:
                config = h.attrs["galaxies"]
                o = {k: h[f"r0p/objects/{k}"][:] for k in ("exposure", "ccd", "x", "y", "row", "weight", truth)}
            o["true"] = o.pop(truth)
            index = np.full(max(o["row"].max(), g["row"].max()) + 1, -1)
            mine = np.flatnonzero(g["half"] == half)
            index[g["row"][mine]] = mine
            o["galaxy"] = index[o.pop("row")]
            ok = np.isfinite(o["true"]).all(1)
            objects.append({k: v[ok] for k, v in o.items()})
        o = {k: np.concatenate([p[k] for p in objects]) for k in objects[0]}
        chip = lambda d: d["exposure"].astype(int) * 100 + d["ccd"].astype(int)
        pixel = lambda d: np.stack([d["x"], d["y"]], 1).astype(float)
        chip_o, chip_s, xy_o, xy_s = chip(o), chip(s), pixel(o), pixel(s)
        finite = np.isfinite(s["true"]).all(1)

        # The true PSF anywhere on a chip: a polynomial through the known places, plus what it misses at the nearest one.
        known_chip, known_xy, known = (np.concatenate([a, b[finite]]) for a, b in ((chip_o, chip_s), (xy_o, xy_s), (o["true"], s["true"])))
        chips, index, count = np.unique(known_chip, return_inverse=True, return_counts=True)
        unit = lambda xy: xy / [NX / 2, NY / 2] - 1
        smooth = lambda at, c: np.asarray(fit_chips(unit(known_xy), index, known, np.ones(len(known)), unit(at), c, len(chips)))
        rough, apart = known - smooth(known_xy, index), 10.0 * NY
        place = np.searchsorted(chips, chip_s).clip(0, len(chips) - 1)
        on = finite & (chips[place] == chip_s) & (count[place] >= 10)
        n_train = TRAINING * np.bincount(place[on], minlength=len(chips))
        c = np.repeat(np.arange(len(chips)), np.where(n_train, np.maximum(n_train, 22), 0))
        xy_t = rng.uniform([1, 1], [NX, NY], (len(c), 2))
        near = cKDTree(np.c_[known_xy, apart * index]).query(np.c_[xy_t, apart * c])[1]
        true_t = smooth(xy_t, c) + rough[near]

        size = np.median(o["true"][:, 2])
        snr = np.concatenate([rng.choice(s["SNR"][on], len(c)), s["SNR"]]).astype(float)
        z = rng.standard_normal((len(snr), 3)) * scatter(snr) * [1, 1, size]
        star_chip, star_xy, star = np.concatenate([chips[c], chip_s]), np.concatenate([xy_t, xy_s]), np.concatenate([true_t, s["true"]]) + z
        training = np.arange(len(snr)) < len(c)
        at = np.concatenate([chip_o, chip_s]), np.concatenate([xy_o, xy_s])
        fitted = lambda use: np.split(shapepipe_fit(star_chip[use], star_xy[use], star[use], snr[use], *at), [len(chip_o)])
        psf, model = fitted(training)  # at the galaxies and at the held-out stars
        if config == "fit":
            psf = fitted(training | np.concatenate([np.zeros(len(c), bool), on]))[0]

        used, count = o["galaxy"] >= 0, len(g["e"])
        psf, galaxy, w, c = psf[used], o["galaxy"][used], o["weight"][used], coefficients
        alpha = c["alpha"][0] + c["alpha"][1] * np.log(g["size"]) + c["alpha"][2] * 10 / g["snr"]
        per_galaxy = np.stack([alpha, np.full(count, c["beta"]), np.full(count, c["eta"])], 1)
        leaked = np.asarray(leakage(leakage_terms(psf, o["true"][used], w, galaxy, g["size"], g["snr"]), per_galaxy, g["response"][:, None]))
        x = predictors(*(np.asarray(average_exposures(v, w, galaxy, count)) for v in (o["true"][used], psf)))
        rest = g["e"] - np.einsum("nkj,j->nk", g["x"], c["mean"])
        star, model = (np.where(on[:, None], a, b) for a, b in zip((star[~training], model), star_and_model(s)))
        return dict(g, x=x, e=leaked + rng.permutation(rest)), star, model, s["true"]

    return remake


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--fitted-truth"]
    config, path, seed, out = args[:4]
    fit = json.load(open(path))
    value = fit[f"matched_{config}"]["value"]
    coefficients = dict(alpha=value[:3], beta=value[3] * fit["beta"], eta=value[4], mean=fit[f"direct_{config}"])
    run(config, out, args[4:], remade(coefficients, int(seed), "true" if len(args) == len(sys.argv) - 1 else "fit_heldout"))
