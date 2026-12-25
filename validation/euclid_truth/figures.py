"""Figures: predicted against real UNIONS images, the PSF error stars and galaxies ask for, and real against smooth galaxies."""
import sys

from astropy.table import Table
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from cfis_psf import StarPSF
from predict_cfis import FIT_RADIUS, S_FIT, S_VIS, TURN, split, templates
from read_psf_errors import FLOOR, mean, samples
from sky import SCALE, catalog, cfis, vis
from star_stack import vis_psf_stack

plt.style.use("docs/assets/narcissus.mplstyle")
TEAL, ORANGE, GREY = "#008c99", "#d2691e", "#5b6470"
out = sys.argv[1]


def examples():
    V, C, c = vis(), cfis(), catalog()
    xy, cxy = (np.column_stack(m.pixel(c["RIGHT_ASCENSION"], c["DECLINATION"])) for m in (V, C))
    mag = 23.9 - 2.5 * np.log10(np.array(c["FLUX_DETECTION_TOTAL"]))
    index = np.flatnonzero((np.array(c["SPURIOUS_FLAG"]) == 0) & (mag < 27))
    tree, stack, own = cKDTree(xy[index]), vis_psf_stack(V, c), StarPSF(C, c, 3)
    t = Table.read("logs/own.fits")
    size, near, p = (np.asarray(t[k], float) for k in ("SERSIC_SERSIC_VIS_RADIUS", "neighbour", "POINT_LIKE_PROB"))
    rng = np.random.default_rng(4)
    # Drawn at random from each kind, not chosen by eye.
    kinds = (("double star, 20–21", (p > 0.9) & (t["mag"] > 20) & (t["mag"] < 21)), ("large, 19.5–20.5", (p < 0.1) & (t["mag"] > 19.5) & (t["mag"] < 20.5) & (size > 0.8)),
             ("21–22", (p < 0.1) & (t["mag"] > 21) & (t["mag"] < 22) & (near > 2.5)), ("pair under 1.2″, 21–22.5", (p < 0.1) & (t["mag"] > 21) & (t["mag"] < 22.5) & (near < 1.2)),
             ("22.5–23.5", (p < 0.1) & (t["mag"] > 22.5) & (t["mag"] < 23.5)))
    fig, axes = plt.subplots(len(kinds), 4, figsize=(8.2, 10.4))
    half = S_FIT // 2
    w = (np.hypot(*np.mgrid[-half : half + 1, -half : half + 1]) <= FIT_RADIUS).ravel()
    for row, (name, pick) in zip(axes, kinds):
        i = int(t["row"][rng.choice(np.flatnonzero(pick))])
        a, o = V.cut(*xy[i], S_VIS)
        d, q = C.cut(*cxy[i], S_FIT)
        ix, iy = np.rint(xy[i]).astype(int)
        target, rest = split(a, ix, iy, xy[index], tree, int(np.flatnonzero(index == i)[0]))
        f = lambda x: np.asarray(x, np.float32)[None]
        T = np.asarray(templates(f(target), f(rest), f(stack), f(own.of(i, cxy[i])), f(q[0] - o[0]), f(q[1] - o[1]), f(TURN)), float)[0]
        A = T[[0, 1, 2, 6, 7]].reshape(5, -1).T
        norm = np.sqrt((A[w] ** 2).sum(0)) + 1e-12
        x = np.linalg.lstsq(A[w] / norm, d.ravel()[w], rcond=1e-6)[0] / norm
        model = (A @ x).reshape(d.shape)
        k = S_VIS // 2 - half
        noise, peak = 0.0014, model.max()
        show = lambda ax, im, s: ax.imshow(np.arcsinh(im / s), origin="lower", cmap="cividis", vmin=-1, vmax=np.arcsinh(peak_of / s))
        peak_of = a[k:-k, k:-k].max(); show(row[0], a[k:-k, k:-k], 0.0015)
        peak_of = peak; show(row[1], model, 2 * noise); show(row[2], d, 2 * noise)
        row[3].imshow((d - model) / noise, origin="lower", cmap="RdBu_r", vmin=-6, vmax=6)
        row[0].set_ylabel(name)
    for ax, title in zip(axes[0], ("Euclid VIS", "UNIONS r, predicted", "UNIONS r, real", "real − predicted, ±6σ")):
        ax.set_title(title)
    for ax in axes.ravel():
        ax.set(xticks=[], yticks=[]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    fig.savefig(f"{out}/fig_predicted_unions.png")


def psf_errors():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    runs = ((axes[0], "Simulated: known PSF error put in", (("null", "none put in", TEAL, 0.0), ("known", "+5% put in", ORANGE, 5.0))),
            (axes[1], "Real UNIONS pixels", (("own", "PSF built from this field's stars", TEAL, None), ("shipped", "PSF stamps shipped with Euclid Q1", ORANGE, None))))
    for ax, title, lines in runs:
        for (name, label, color, truth), shift in zip(lines, (-0.09, 0.09)):
            res = [(n, *mean(np.asarray(t["dT"], float)[s], np.asarray(t["dT_err"], float)[s], FLOOR["dT"])) for t in [Table.read(f"logs/{name}.fits")] for n, s in samples(t)]
            y = np.array([r[1] for r in res]) * 100
            ax.errorbar(np.arange(5) + shift, y, [r[2] * 100 for r in res], fmt="o", ms=7, color=color, label=label)
            if truth is not None:
                ax.axhline(truth, color=color, lw=0.8, ls=":")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_title(title), ax.set_xticks(range(5), ["stars", "<0.35″", "0.35–0.6″", "0.6–1″", ">1″"]), ax.set_xlabel("galaxies, by Euclid half-light radius")
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.42) if ax is axes[1] else (0, 0.32))
    axes[0].set_ylabel("PSF area the images ask for,\nminus the PSF used [%]")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_psf_from_galaxies.png")


def paired():
    t = Table.read("logs/paired.fits")
    r = np.array(t["result"], float)[:, 0]  # without noise: galaxy, arm, turn, shear, column
    e = r[:, :, 0, :, 0].mean(-1)
    bright = np.asarray(t["mag"]) < 22.5
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, a, title in ((axes[0], 0, "Euclid's image against its Sérsic fit"), (axes[1], 4, "Control: the Sérsic fit seen by Euclid, against itself")):
        d = e[:, a] - e[:, 2]
        ax.hist(np.clip(d, -0.15, 0.15), np.linspace(-0.15, 0.15, 61), color=TEAL)
        ax.set_title(title), ax.set_xlabel("change of measured ellipticity $e_1$")
        ax.text(0.03, 0.93, f"68% within ±{np.percentile(np.abs(d), 68):.3f}\n(±{np.percentile(np.abs(d[bright]), 68):.3f} brighter than 22.5)", transform=ax.transAxes, va="top")
    axes[0].set_ylabel("galaxies"), axes[0].set_ylim(axes[1].get_ylim())
    fig.tight_layout()
    fig.savefig(f"{out}/fig_real_against_sersic.png")


psf_errors(), paired(), examples()
