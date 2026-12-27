"""Leakage from the star-based estimators, against the answer read off at the galaxies.

    star_estimators.py CONFIG OUT.npz [NN ...]

CONFIG is `every_star` or `training_stars`; NN are blocks (default: all with both halves in
$K/results/blocks). For each block, tau correlates the galaxies' shapes with three quantities at
the held-out stars of the same draw, summed over the four draws: p (model ellipticity), d (star minus model), and
q = g_star (T_star - T_model) / T_star; the fit solves tau = rho theta, theta = (alpha, beta, eta),
with one of six templates rho:

- `plain`: star pairs, every star alike.
- `weighted`: one star of each pair weighted by the survey's `star_sky_weights` (shear_psf_leakage#63).
- `overlaps`: the same, with each star also divided by the number of exposures there. A star is listed once for each
  exposure, a galaxy once in all, so star pairs come too often from places with many exposures, where two stars are
  less likely to share one. `star_sky_weights` averages over 27', more than the pattern of the overlaps.
- `overlaps chips`: the same, with each pair of stars on one chip of one exposure counted k / (k - 1) times, k being
  the stars held out there. ShapePipe holds out a fixed share of each chip's stars, so two held-out stars are on one
  chip more rarely than a galaxy and a star are, and most of the PSF model's error is private to a chip.
- `per chip`: one star of each pair weighted by 1 / (exposures there x k), and the same count of same-chip pairs. Each
  chip then counts by its galaxies. Under the weights above, a chip with many held-out stars counts by the square of
  their number, and its PSF, fitted to many stars, has a small error.
- `at galaxies`: the alpha column from the PSF model at the galaxies, the others from plain star pairs.

The fit and the covariance it weighs tau with are the survey's (`sp_validation.leakage_fit.fit`, `CovTauTh`), and
`survey plain` and `survey weighted` are its whole estimator, `leakage_fit.measure_sample_inputs`, on the same
catalogs of the first draw, noise and all, with the errors of its fit. The covariance is that of one draw too, whose
shape noise is the survey's.

Only held-out stars among the galaxies count. Exposures reach beyond a block, more than half of their stars lie
outside it, and there pairs share an exposure more often than galaxies and stars do, which lowers beta.

`direct` is `direct_leakage.regress` on the same galaxies. Blocks are added pair by pair, as one survey
would be, and jackknifed. `estimate` gives what each template does to theta whatever the shapes are (`M_plain`,
`M_weighted`, `M_overlaps`, `M_overlaps_chips`, `M_per_chip`, `M_at_galaxies`), what the stars' own noise does (`M_noise`), and theta on the measured shapes.

Twenty blocks are a small survey: noise in rho pulls beta toward zero, which it does not do over thousands of
square degrees. Two exact symmetries remove most of that noise and leave every expectation as it is:

- rho uses the true shape of each star in place of the measured one, since two stars have independent noise. tau
  keeps the measured stars: their noise is in the galaxies' PSF where that is fitted to every star. It enters
  to first order and with a mean of zero in T: the second order, and the bias of a noisy star's T, add a multiple of
  g_star to q, which the survey's tau and rho share, so it moves nothing; against a rho without noise it would.
- Every template is averaged with the one for the opposite sign of the true PSF ellipticity (`flipped`), since the
  PSF error does not know that sign. This cancels chance alignments of the PSF with its error."""
import glob
import os
import sys

import h5py
import healpy as hp
import numpy as np
import treecorr
from scipy.spatial import cKDTree
from shear_psf_leakage.rho_tau_cov import CovTauTh, residual_cov, star_sky_weights
from sp_validation import leakage_fit

from block import K
from direct_leakage import concatenate, matched, regress
from narcissus.images.five_band.truth import ARMS

THETA = dict(min_sep=1.0, max_sep=100.0, nbins=10, sep_units="arcmin")
SURVEY = dict(THETA, ra_units="deg", dec_units="deg", bin_slop=0.05, num_threads=int(os.environ.get("OMP_NUM_THREADS", 1)))
FIELDS = {"HSM_G1": 0, "HSM_G2": 1, "HSM_T": 2}
ZERO = lambda r: np.zeros_like(r)  # the galaxies are drawn without shear


def held_out_stars(outs, draw="r0p"):
    """Columns of the held-out stars of a block in one draw with a good shape, each star of an exposure once."""
    parts = []
    for out in outs:
        with h5py.File(f"{out}/catalog.h5") as h:
            parts.append({k: v[:] for k, v in h[f"{draw}/stars"].items()})
    s = {k: np.concatenate([p[k] for p in parts]) for k in set.intersection(*map(set, parts))}
    s = {k: v[np.unique(np.stack([s["exposure"], s["ccd"], s["x"], s["y"]], 1), axis=0, return_index=True)[1]] for k, v in s.items()}
    star, model = star_and_model(s)
    ok = (s["HSM_FLAG_STAR"] == 0) & (s["HSM_FLAG_PSF"] == 0) & (np.abs(1 - model[:, 2] / star[:, 2]) < 0.3) & (np.abs(star - model)[:, :2] < 0.1).all(1)
    return {k: v[ok] for k, v in s.items()}


def star_and_model(s):
    """(g1, g2, T) of each star and of the PSF model at its place."""
    return tuple(np.stack([s[f"HSM_{q}_{w}"] for q in ("G1", "G2", "T")], 1) for w in ("STAR", "PSF"))


def star_quantities(star, model):
    """p, d and q of each star, (N, component, 3)."""
    return np.stack([model[:, :2], (star - model)[:, :2], star[:, :2] * (1 - model[:, 2] / star[:, 2])[:, None]], 2)


def noisy_quantities(true, star, model):
    """`star_quantities` of the measured stars, to first order in noise that is zero on average."""
    noise, ratio = star - true, model[:, 2] / true[:, 2]
    size = ratio * noise[:, 2] / true[:, 2]
    q = noise[:, :2] * (1 - ratio)[:, None] + true[:, :2] * (size - size.mean())[:, None]
    return star_quantities(true, model) + np.stack([np.zeros_like(q), noise[:, :2], q], 2)


def among(where, world, reach=0.5):
    """Stars within ``reach`` arcmin of a galaxy."""
    flat = [1 / 60, 1 / 60] / np.array([np.cos(np.radians(world[:, 1].mean())), 1])
    return cKDTree(world / flat).query(where / flat)[0] < reach


def exposures_at(where, g, outs):
    """Number of exposures at each star, from its five nearest galaxies: the harmonic mean, as the stars are divided by it."""
    count = np.zeros(len(g["row"]))
    for half, out in enumerate(outs):
        mine = g["half"] == half
        with h5py.File(f"{out}/catalog.h5") as h:
            count[mine] = np.bincount(h["r0p/objects/row"][:], minlength=g["row"].max() + 1)[g["row"][mine]]
    flat = [1, 1] / np.array([np.cos(np.radians(g["world"][:, 1].mean())), 1])
    return 1 / (1 / count[cKDTree(g["world"] / flat).query(where / flat, 5)[1]]).mean(1)


def overlap_weights(weight, exposures, where):
    """`star_sky_weights` of each star, times 1 / exposures, with the sum over each of its pixels kept."""
    pixel = np.unique(hp.ang2pix(128, *where.T, lonlat=True), return_inverse=True)[1]
    return weight / exposures * (np.bincount(pixel) / np.bincount(pixel, 1 / exposures))[pixel]


def read_block(n, config, remake=None):
    """The draws of a block, or of the half there is, each with its galaxies and its held-out stars.

    ShapePipe holds out different stars in each draw, while a star's noise is the same in all four, so a star must
    only meet the PSF models of its own draw. ``remake(galaxies, stars, outs)`` replaces the draws by one mock.
    Blocks are turned in RA to lie 18 degrees apart, so that none pairs with another."""
    truth = dict(np.load(f"{K}/truth/{n}.npz"))
    outs = [o for o in (f"{K}/results/blocks/{n}{h}/{config}" for h in "ab") if os.path.exists(f"{o}/catalog.h5")]
    parts = [matched(truth, o) for o in outs]
    g = dict(concatenate(parts), half=np.repeat([0, 1], [len(p["e"]) for p in parts]))
    g = {k: v[np.unique(g["id"], return_index=True)[1]] for k, v in g.items()}
    turn, draws = [18 * int(n) + 5 - g["world"][:, 0].mean(), 0], []
    for i, draw in enumerate(ARMS):
        s = held_out_stars(outs, draw)
        star, model = star_and_model(s)
        true = s["true"]
        d = dict(world=g["world"], cell=g["cell"], e=g["e_draws"][:, i], x=g["x_draws"][:, i])
        if remake:
            mock, star, model, true = remake(g, s, outs)
            d |= {k: mock[k] for k in ("e", "x")}
        where = np.stack([s["RA"], s["DEC"]], 1)
        chip = np.unique(s["exposure"].astype(int) * 100 + s["ccd"].astype(int), return_inverse=True)[1].ravel()
        keep = among(where, g["world"]) & np.isfinite(true).all(1)
        star, model, true = star[keep], model[keep], true[keep]
        draws.append(dict(d, world=g["world"] + turn, exposures=exposures_at(where[keep], g, outs), star_world=where[keep] + turn, star=star, model=model, true=true, chip=chip[keep], per_chip=np.bincount(chip)[chip][keep],
                          pdq=noisy_quantities(true, star, model), quiet=star_quantities(true, model)))
        if remake:
            break
    return draws


def center(draws):
    """Subtract survey means: of the shapes over galaxies, of p, d, q over stars and over galaxies."""
    for k in ("pdq", "quiet", "e", "x"):
        mean = np.concatenate([d[k] for d in draws]).mean(0)
        for d in draws:
            d[k] = d[k] - mean


def flipped(b):
    """The draw with the true PSF ellipticity t reversed and the same PSF errors d: p = t - d becomes -t - d, and q changes sign."""

    def flip(v, error):
        return np.stack([-v[:, :, 0] - 2 * error, v[:, :, 1], -v[:, :, 2]], 2)

    error = b["quiet"][:, :, 1]
    return dict(b, x=flip(b["x"], b["x"][:, :, 1]), pdq=flip(b["pdq"], error), quiet=flip(b["quiet"], error))


def pair_sums(world1, g1, w1, world2, g2, w2):
    """Weighted sums over pairs and total pair weight in each separation bin of xi+."""
    cat = lambda w, g, wt: treecorr.Catalog(ra=w[:, 0], dec=w[:, 1], ra_units="deg", dec_units="deg", g1=g[:, 0], g2=g[:, 1], w=wt)
    gg = treecorr.GGCorrelation(THETA, bin_slop=0.05)
    gg.process(cat(world1, g1, w1), cat(world2, g2, w2))
    return np.stack([gg.xip * gg.weight, gg.weight])


def chip_pairs(b, weight):
    """What star pairs with ``weight`` on one star lack because two held-out stars are too rarely on one chip: the sums of
    `template_sums` over the pairs that are, times 1 / (k - 1)."""
    edges = np.geomspace(THETA["min_sep"], THETA["max_sep"], THETA["nbins"] + 1) / 60
    out, order = np.zeros((3, 3, 2, THETA["nbins"])), np.argsort(b["chip"])
    flat = b["star_world"] * [np.cos(np.radians(b["star_world"][:, 1].mean())), 1]
    for m in np.split(order, np.flatnonzero(np.diff(b["chip"][order])) + 1):
        i, j = np.nonzero(~np.eye(len(m), dtype=bool))
        i, j = m[i], m[j]
        theta = np.digitize(np.hypot(*(flat[i] - flat[j]).T), edges) - 1
        ok = (theta >= 0) & (theta < THETA["nbins"])
        i, j, theta = i[ok], j[ok], theta[ok]
        w = weight[j] / (b["per_chip"][j] - 1)
        for q, p in np.ndindex(3, 3):
            xi = (b["quiet"][i, :, q] * b["quiet"][j, :, p]).sum(1)
            out[q, p] += [np.bincount(theta, w * xi, THETA["nbins"]), np.bincount(theta, w, THETA["nbins"])]
    return out


def template_sums(b):
    """Pair sums of each template, (3 star quantities, 3 columns, 2, theta)."""
    sw, pdq, quiet, w = b["star_world"], b["pdq"], b["quiet"], b["star_weight"]
    one_s, one_g = np.ones(len(sw)), np.ones(len(b["e"]))
    rho = lambda weight: np.stack([[pair_sums(sw, quiet[:, :, j], weight, sw, quiet[:, :, i], one_s) for j in range(3)] for i in range(3)])
    at_gal = lambda stars: np.stack([[pair_sums(b["world"], b["x"][:, :, j], one_g, sw, stars[:, :, i], one_s) for j in range(3)] for i in range(3)])
    overlaps, per_chip = b["overlap_weight"], 1 / (b["exposures"] * b["per_chip"])
    counted = rho(overlaps)
    return dict(plain=rho(one_s), weighted=rho(w), overlaps=counted, overlaps_chips=counted + chip_pairs(b, overlaps), per_chip=rho(per_chip) + chip_pairs(b, per_chip), galaxies=at_gal(pdq), galaxies_quiet=at_gal(quiet))


def draw_sums(b):
    """Pair sums of tau, (3 star quantities, 2, theta), and of the templates averaged with those of the flipped draw."""
    one_s, one_g = np.ones(len(b["pdq"])), np.ones(len(b["e"]))
    tau = np.stack([pair_sums(b["world"], b["e"], one_g, b["star_world"], b["pdq"][:, :, i], one_s) for i in range(3)])
    one, other = template_sums(b), template_sums(flipped(b))
    return dict(tau=tau, **{k: (one[k] + other[k]) / 2 for k in one})


def survey_catalogs(draws, shapes="e", stars="star"):
    """One draw of every block as one galaxy and one star catalog with the survey's column names."""
    join = lambda k: np.concatenate([b[k] for b in draws])
    (e, world), where = (join(shapes), join("world")), join("star_world")
    galaxies = dict(e1=e[:, 0], e2=e[:, 1], w=np.ones(len(e)), RA=world[:, 0], Dec=world[:, 1])
    values = {"STAR": join(stars), "PSF": join("model")}
    return galaxies, dict(RA=where[:, 0], Dec=where[:, 1], **{f"{q}_{k}": v[:, i] for k, v in values.items() for q, i in FIELDS.items()})


def covariances(draws):
    """V0 of tau, and W of the plain and the weighted template from true star shapes (`leakage_fit`)."""
    terms = lambda stars, match: CovTauTh(*survey_catalogs(draws, stars=stars), 1, SURVEY, xi_plus=ZERO, xi_minus=ZERO, match_rho_sky=match).residual_cov_terms()
    v0, plain = terms("star", False)[0], terms("true", False)[1]
    galaxies, weighted = plain.copy(), terms("true", True)[1]
    galaxies[0], galaxies[:, 0] = 0, 0  # the alpha column does not come from star pairs
    return v0, dict(plain=plain, weighted=weighted, overlaps=weighted, overlaps_chips=weighted, per_chip=weighted, at_galaxies=galaxies)


def survey_fits(draws, theta):
    """The survey's own estimator on one draw of every block, with its measured and with noiseless shapes, both with the measured covariance."""
    for d in draws:
        d["noiseless"] = d["x"] @ theta
    out = {}
    for name, match in (("survey_plain", False), ("survey_weighted", True)):
        two = [leakage_fit.measure_sample_inputs(*survey_catalogs(draws, k), SURVEY, xi_plus=ZERO, xi_minus=ZERO, match_rho_sky=match) for k in ("e", "noiseless")]
        fits = [leakage_fit.fit(m["tau"], m["design"], two[0]["v0"], two[0]["w"]) for m in two]
        out |= {name: np.stack([f["theta"][:3] for f in fits]), f"{name}_sigma": np.stack([f["sigma"][:3] for f in fits])}
    return out


def estimate(sums, everything, cov, theta):
    """What each template does to theta, to first order in its difference from the PSF at the galaxies.

    The survey fits tau with weights set by its covariance. Where a template R differs from the true one G, that fit
    returns theta + M theta with M = P (G - R), P the fit's linear map. M depends on no galaxy shape, and noise in R
    averages out of it, where it biases a fit on a small area. The part from the stars' own measurement noise, which G
    holds and R does not, is kept apart as `noise`: zero unless the galaxies' PSF was fitted to these stars.
    Returns each M (3, 3) and theta on the measured shapes."""
    ratio = lambda k, s: s[k][..., 0, :] / s[k][..., 1, :]
    columns = lambda rho: np.moveaxis(rho, 1, 2).reshape(-1, 3)
    truth, g, plain = columns(ratio("galaxies_quiet", everything)), columns(ratio("galaxies_quiet", sums)), columns(ratio("plain", sums))
    noise = columns(ratio("galaxies", sums)) - g
    out = {}
    for k, w in cov[1].items():
        r = plain.copy() if k == "at_galaxies" else columns(ratio(k, sums))
        if k == "at_galaxies":
            r[:, 0] = g[:, 0]
        inverse = np.linalg.inv(residual_cov(theta, cov[0], w))
        p = np.linalg.solve(truth.T @ inverse @ truth, truth.T @ inverse)
        out |= {f"M_{k}": p @ (g - r), k: p @ (ratio("tau", sums).ravel() + (truth - r) @ theta)}
        out["M_noise"] = p @ noise
    return out


def ready(config):
    """Blocks with both halves collected."""
    halves = {os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(f"{K}/results/blocks/*/{config}/catalog.h5")}
    return sorted(h[:2] for h in halves if h.endswith("a") and h[:2] + "b" in halves)


def compare(blocks):
    """What `estimate` and `survey_fits` give, the jackknife samples of the first over blocks, and the pair sums."""
    center([d for b in blocks for d in b])
    for draws in zip(*blocks):
        galaxies, stars = survey_catalogs(draws)
        weight = star_sky_weights(*(galaxies[k] for k in ("RA", "Dec", "w")), stars["RA"], stars["Dec"])
        for d, w in zip(draws, np.split(weight, np.cumsum([len(d["pdq"]) for d in draws])[:-1])):
            d |= dict(star_weight=w, overlap_weight=overlap_weights(w, d["exposures"], d["star_world"]))
    first, everyone = [b[0] for b in blocks], range(len(blocks))
    total = lambda parts: {k: sum(p[k] for p in parts) for k in parts[0]}
    sums = [total([draw_sums(d) for d in b]) for b in blocks]
    means = [dict(cell=b[0]["cell"], **{k: np.mean([d[k] for d in b], 0) for k in ("e", "x")}) for b in blocks]

    def direct(use):
        g = concatenate([means[i] for i in use])
        return regress(g["e"], g["x"], g["cell"], n_boot=2)[0]

    cov, answer = covariances(first), direct(everyone)
    theta = lambda use: dict(estimate(total([sums[i] for i in use]), total(sums), cov, answer), direct=direct(use))
    samples = [theta([j for j in everyone if j != i]) for i in everyone] if len(blocks) > 1 else []
    return theta(everyone) | survey_fits(first, answer), {k: np.array([s[k] for s in samples]) for k in (samples[0] if samples else ())}, sums


def jackknife_error(samples):
    return np.sqrt((len(samples) - 1) / len(samples) * ((samples - samples.mean(0)) ** 2).sum(0))


def report(z, names=("alpha", "beta", "eta")):
    err = lambda k: jackknife_error(z[f"{k}_samples"]) if f"{k}_samples" in z else np.full(np.shape(z[k]), np.nan)
    line = lambda v, e: "  ".join(f"{q} {a:+.4f} +- {b:.4f}" for q, a, b in zip(names, v, e))
    for k in ("direct", "plain", "weighted", "overlaps", "overlaps_chips", "per_chip", "at_galaxies"):
        print(f"{k:16s} measured shapes    {line(z[k], err(k))}")
    for k in ("survey_plain", "survey_weighted"):
        for i, shapes in enumerate(("measured", "noiseless")):
            print(f"{k:16s} {shapes:9s} shapes   {line(z[k][i], z[f'{k}_sigma'][i])}")
    for k in ("plain", "weighted", "overlaps", "overlaps_chips", "per_chip", "at_galaxies", "noise"):
        for i in (0, 1):
            print(f"{k:16s} shift of {names[i]:5s} per unit {line(z[f'M_{k}'][i], err(f'M_{k}')[i])}")


def run(config, out, names=(), remake=None):
    """Compare the estimators on blocks and keep everything `verdict_figure.py` needs, jackknife samples included."""
    names = list(names) or ready(config)
    blocks = [read_block(n, config, remake) for n in names]
    full, samples, sums = compare(blocks)
    print(config, len(blocks), "blocks,", sum(len(b[0]["e"]) for b in blocks), "galaxies,", sum(len(d["pdq"]) for b in blocks for d in b), "held-out stars in all draws")
    keep = dict(names=names, theta_bins=np.geomspace(THETA["min_sep"], THETA["max_sep"], THETA["nbins"] + 1), **{f"sum_{k}": np.stack([s[k] for s in sums]) for k in sums[0]})
    keep |= full | {f"{k}_samples": v for k, v in samples.items()}
    np.savez(out, **keep)
    report(keep)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3:])
