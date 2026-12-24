"""The catalog-level mock against the image simulations: do the leakage estimators return the same numbers?

    mock_closure.py CONFIG COEFFICIENTS.json SEED OUT.npz [NN ...]

Each block is remade without images from its galaxies, held-out stars, chips and true PSFs
(`narcissus.observe.psf_leakage`): every chip's PSF is fitted again to stars with new noise, each
exposure of a galaxy leaks that model and its error into the shape with the coefficients of
`response_fit.py`, and the scatter of the simulated shapes is added, shuffled. `star_estimators.run`
then gives what it gives on the images, one file per SEED. The stars that train the PSF are not in `catalog.h5`: their positions are drawn uniformly, nine
to each held-out star, with the held-out stars' S/N."""
import json
import sys

import h5py
import jax
import numpy as np

from block import NX, NY
from direct_leakage import predictors
from narcissus.observe.psf_leakage import average_exposures, fit_chips, leakage, leakage_terms
from star_estimators import run, star_and_model

jax.config.update("jax_enable_x64", True)
FLOOR = 0.006  # ellipticity noise below which PSFEx gives a star no more weight; matches how its errors correlate between galaxies 1.6 to 4 arcmin apart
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


def remade(coefficients, seed):
    """A function for `read_block` that replaces fitted PSFs, star shapes and galaxy shapes by mock ones."""

    def remake(g, s, outs):
        rng = np.random.default_rng([seed, int(s["exposure"][0])])
        objects = []
        for half, out in enumerate(outs):
            with h5py.File(f"{out}/catalog.h5") as h:
                config = h.attrs["galaxies"]
                o = {k: h[f"r0p/objects/{k}"][:] for k in ("exposure", "ccd", "x", "y", "row", "weight", "true")}
            index = np.full(max(o["row"].max(), g["row"].max()) + 1, -1)
            mine = np.flatnonzero(g["half"] == half)
            index[g["row"][mine]] = mine
            o["galaxy"] = index[o.pop("row")]
            ok = np.isfinite(o["true"]).all(1)
            objects.append({k: v[ok] for k, v in o.items()})
        o = {k: np.concatenate([p[k] for p in objects]) for k in objects[0]}
        key = lambda d: d["exposure"].astype(int) * 100 + d["ccd"]
        xy = lambda d: np.stack([d["x"] / (NX / 2) - 1, d["y"] / (NY / 2) - 1], 1)
        chips = np.unique(key(o))
        n, on = len(chips), np.isin(key(s), chips) & np.isfinite(s["true"]).all(1)
        chip_o, chip_s = np.searchsorted(chips, key(o)), np.searchsorted(chips, key(s)).clip(0, n - 1)

        # What a chip polynomial can follow of the truth, then the noise of a fit to stars. Every galaxy and held-out
        # star counts alike: more weight on the few held-out stars would bend the polynomial to them, and the PSF
        # error there would come out smaller than at the galaxies.
        known = [np.concatenate([a, b[on]]) for a, b in ((xy(o), xy(s)), (chip_o, chip_s), (o["true"], s["true"]), (np.ones(len(chip_o)), np.ones(len(chip_s))))]
        smooth = lambda at, chip: np.asarray(fit_chips(*known, at, chip, n))
        noise, size = star_noise({k: v[on] for k, v in s.items()}), np.median(o["true"][:, 2])
        n_train = np.maximum(TRAINING * np.bincount(chip_s[on], minlength=n), 22)
        chip_t = np.repeat(np.arange(n), n_train)
        xy_all, chip_all = np.concatenate([rng.uniform(-1, 1, (len(chip_t), 2)), xy(s)]), np.concatenate([chip_t, chip_s])
        sigma = noise(np.concatenate([rng.choice(s["SNR"][on], len(chip_t)), s["SNR"]]))
        z = rng.standard_normal(sigma.shape) * sigma * [1, 1, size]
        weight = 1 / (sigma[:, 0] ** 2 + FLOOR**2) * np.concatenate([np.ones(len(chip_t), bool), on])
        training = weight * (np.arange(len(weight)) < len(chip_t))
        fitted = lambda w, at, chip: smooth(at, chip) + np.asarray(fit_chips(xy_all, chip_all, z, w, at, chip, n))

        used, count = o["galaxy"] >= 0, len(g["e"])
        psf, galaxy, w, c = fitted(weight if config == "fit" else training, xy(o), chip_o)[used], o["galaxy"][used], o["weight"][used], coefficients
        alpha = c["alpha"][0] + c["alpha"][1] * np.log(g["size"]) + c["alpha"][2] * 10 / g["snr"]
        per_galaxy = np.stack([alpha, np.full(count, c["beta"]), np.full(count, c["eta"])], 1)
        leaked = np.asarray(leakage(leakage_terms(psf, o["true"][used], w, galaxy, g["size"], g["snr"]), per_galaxy, g["response"][:, None]))
        x = predictors(*(np.asarray(average_exposures(v, w, galaxy, count)) for v in (o["true"][used], psf)))
        rest = g["e"] - np.einsum("nkj,j->nk", g["x"], c["mean"])
        star, model = s["true"] + z[len(chip_t):], fitted(training, xy(s), chip_s)
        star, model = (np.where(on[:, None], a, b) for a, b in zip((star, model), star_and_model(s)))
        return dict(g, x=x, e=leaked + rng.permutation(rest)), star, model

    return remake


if __name__ == "__main__":
    config, path, seed, out = sys.argv[1:5]
    fit = json.load(open(path))
    value = fit[f"matched_{config}"]["value"]
    coefficients = dict(alpha=value[:3], beta=value[3] * fit["beta"], eta=value[4], mean=fit[f"direct_{config}"])
    run(config, out, sys.argv[5:], remade(coefficients, int(seed)))
