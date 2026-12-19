"""The neighbour mask and the companion census on simulated images.

1. Draws blends and a crowded random field with GalSim, detects sources with SEP (SExtractor's
   algorithms) and checks `neighbours.uberseg_labels` against a brute-force search for the nearest
   segmented pixel.
2. Compares the pairs of `neighbours.companion_census` with astropy's `search_around_sky`, and the
   fraction of objects with a companion in an unclustered field with `expected_companions`.
3. Measures the fraction of companions SEP deblends against separation and flux ratio, and compares
   the census with the `MERGED` blend flag of `measure.match`.

Writes `validation/results/neighbours_validation.json` and `docs/figures/neighbours_validation.png`.
Needs `galsim`, `astropy` and `sep`.
"""

from __future__ import annotations

import json
import time

import astropy.units as u
import galsim
import matplotlib.pyplot as plt
import numpy as np
import sep
from astropy.coordinates import SkyCoord, search_around_sky

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MeasuredCatalog,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.measure import neighbours
from narcissus.measure.match import BlendFlag, match

BAND = "r"
META = CatalogMetadata(
    spin2=Spin2Convention.IAU, ellipticity_type=EllipticityType.SHEAR,
    reddening=Reddening.EXTINCTED, bands=(BAND,),
)
PIXEL = 0.2  # arcsec
SEEING = 0.7  # arcsec, FWHM
HLR = 0.3  # arcsec
NOISE = 1.0  # per pixel
PSF = galsim.Moffat(beta=3.5, fwhm=SEEING)
DETECT = dict(thresh=1.5, err=NOISE, minarea=5, deblend_nthresh=32, deblend_cont=0.005,
              filter_kernel=np.array([[1.0, 2, 1], [2, 4, 2], [1, 2, 1]]))
MATCH_RADIUS = 1.0  # arcsec; a blend of equal sources is detected half their separation away from both
rng = np.random.default_rng(20)


def to_sky(x, y):
    """Pixel coordinates to degrees near (ra, dec) = (10, 0), with x along RA."""
    return 10.0 + np.asarray(x) * PIXEL / 3600, np.asarray(y) * PIXEL / 3600


def truth_catalog(x, y, flux):
    n = len(x)
    ra, dec = to_sky(x, y)
    zeros = np.zeros(n)
    return TruthCatalog.from_arrays(
        {
            "object_id": np.arange(n), "object_type": np.full(n, int(ObjectType.GALAXY)), "ra": ra, "dec": dec,
            "z_true": zeros, "e1_int": zeros, "e2_int": zeros, "gamma1": zeros, "gamma2": zeros, "kappa": zeros,
            "weight": zeros + 1, "sed_id": zeros, "morph_type": np.full(n, int(MorphType.SERSIC)),
            "hlr": zeros + HLR, "sersic_n": zeros + 1, "bulge_frac": zeros, "bulge_hlr": zeros + HLR,
            "tomo_bin": zeros, "inj_tier": zeros, "inj_weight": zeros + 1, "pair_id": zeros, "rot_angle": zeros,
            f"flux_{BAND}": flux,
        },
        META,
    )


def observe(x, y, flux, shape):
    """Image of round exponential galaxies with white noise; SEP catalogue and segmentation map."""
    image = galsim.ImageD(shape[1], shape[0], scale=PIXEL, xmin=0, ymin=0)
    profile = galsim.Convolve(galsim.Exponential(half_light_radius=HLR), PSF)
    for xi, yi, f in zip(x, y, flux):
        stamp = (profile * f).drawImage(nx=48, ny=48, scale=PIXEL, center=galsim.PositionD(xi, yi))
        overlap = stamp.bounds & image.bounds
        image[overlap] += stamp[overlap]
    pixels = image.array + rng.normal(0.0, NOISE, shape)
    objects, segmap = sep.extract(pixels, segmentation_map=True, **DETECT)
    ra, dec = to_sky(objects["x"], objects["y"])
    n = len(objects)
    nan = np.full(n, np.nan)
    measured = MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(1, n + 1), "ra": ra, "dec": dec, "e1": nan, "e2": nan, "weight": nan,
            "hlr_obs": nan, "snr": nan, "flags": objects["flag"].astype(int),
            f"flux_{BAND}": objects["flux"], f"flux_err_{BAND}": nan,
        },
        META,
    )
    return pixels, measured, segmap


def perfect_detection(truth):
    """A measured catalogue with one detection at the place of every truth object."""
    n = len(truth)
    nan = np.full(n, np.nan)
    return MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(n), "ra": truth["ra"], "dec": truth["dec"], "e1": nan, "e2": nan, "weight": nan,
            "hlr_obs": nan, "snr": nan, "flags": np.zeros(n, int),
            f"flux_{BAND}": truth[f"flux_{BAND}"], f"flux_err_{BAND}": nan,
        },
        META,
    )


def check_uberseg(segmap, n_stamps=200, size=48):
    """Compare with the nearest segmented pixel found by exhaustive search, in stamps around sources.

    The search covers segments up to 60 pixels outside a stamp, farther than any sky pixel is from a segment.
    """
    t0 = time.perf_counter()
    labels = neighbours.uberseg_labels(segmap)
    seconds = time.perf_counter() - t0
    seg_y, seg_x = np.nonzero(segmap)
    seg_label = segmap[seg_y, seg_x]
    wrong = ties = total = masked = 0
    for label in rng.choice(np.unique(seg_label), n_stamps, replace=False):
        cy, cx = (int(np.median(v[seg_label == label])) for v in (seg_y, seg_x))
        y0 = np.clip(cy - size // 2, 0, segmap.shape[0] - size)
        x0 = np.clip(cx - size // 2, 0, segmap.shape[1] - size)
        yy, xx = np.mgrid[y0:y0 + size, x0:x0 + size].reshape(2, -1)
        near = (np.abs(seg_y - y0 - size / 2) < size / 2 + 60) & (np.abs(seg_x - x0 - size / 2) < size / 2 + 60)
        d2 = (yy[:, None] - seg_y[near]) ** 2 + (xx[:, None] - seg_x[near]) ** 2
        own = seg_label[near] == label
        d_own, d_other = d2[:, own].min(1), d2[:, ~own].min(1)
        assert np.minimum(d_own, d_other).max() < 60**2
        mask = labels[yy, xx] != label
        tied = d_own == d_other
        wrong += int(np.sum((mask != (d_other < d_own)) & ~tied))
        ties += int(tied.sum())
        total += mask.size
        masked += int(mask.sum())
    return dict(pixels=total, wrong=wrong, equidistant=ties, masked_fraction=masked / total,
                seconds=seconds, megapixels=segmap.size / 1e6)


def power_law_flux(n, f_min, slope=0.75, f_max=50.0):
    """Fluxes with cumulative counts N(>f) ~ f^-slope between f_min and f_max * f_min."""
    v = rng.uniform(f_max**-slope, 1.0, n)
    return f_min * v ** (-1 / slope)


results = {"setup": dict(pixel_arcsec=PIXEL, seeing_arcsec=SEEING, hlr_arcsec=HLR, match_radius_arcsec=MATCH_RADIUS,
                         sep_version=sep.__version__, detection={k: v for k, v in DETECT.items() if k != "filter_kernel"})}

# --- Pair finding and the Poisson baseline: 200,000 unclustered sources, all of them "detected"
side = 18000  # pixels, one degree
n = 200_000
x, y = rng.uniform(0, side, (2, n))
flux = power_law_flux(n, 1.0)
truth = truth_catalog(x, y, flux)
ra, dec = truth["ra"], truth["dec"]
flux = truth[f"flux_{BAND}"].astype(float)
matched = match(truth, perfect_detection(truth), match_radius_arcsec=0.01)
pair_cut = dict(max_sep_arcsec=3.0, min_flux_ratio=1.0)
census = neighbours.companion_census(truth, matched, band=BAND, **pair_cut)
sky = SkyCoord(ra * u.deg, dec * u.deg)
i, j, sep2d, _ = search_around_sky(sky, sky, 3.0 * u.arcsec)
keep = (i != j) & (flux[j] >= flux[i])
i, j, sep2d = i[keep], j[keep], sep2d[keep].arcsec
ours, ref = np.lexsort((census.companion, census.primary)), np.lexsort((j, i))
same = np.array_equal(census.primary[ours], i[ref]) and np.array_equal(census.companion[ours], j[ref])
results["pairs"] = dict(
    n_pairs=len(i), identical_to_astropy=bool(same),
    max_separation_difference_arcsec=float(np.abs(census.separation[ours] - sep2d[ref]).max()) if same else None)

inner = np.all((np.stack([x, y]) > 20) & (np.stack([x, y]) < side - 20), axis=0)
lam = neighbours.expected_companions(flux, flux, (side * PIXEL) ** 2, **pair_cut)
count = np.bincount(census.primary, minlength=n)
bright = np.digitize(flux, np.quantile(flux, [0.25, 0.5, 0.75]))
results["poisson"] = []
for q in range(4):
    s = inner & (bright == q)
    p = 1 - np.exp(-lam[s])
    frac, err = np.mean(count[s] > 0), np.sqrt(np.sum(p * (1 - p))) / s.sum()
    results["poisson"].append(dict(flux_quartile=q, measured=float(frac), expected=float(p.mean()), pull=float((frac - p.mean()) / err)))
print(json.dumps(results, indent=1), flush=True)

# --- Isolated pairs: deblended fraction against separation and flux ratio
cell = 64
n_side = 50
F1 = 2000.0
rows = []
merged_flag, undeblended_flag = [], []
for k in range(8):
    cy, cx = np.mgrid[:n_side, :n_side].reshape(2, -1) * cell + cell / 2 + rng.uniform(-0.5, 0.5, (2, n_side**2))
    sep_arc, phi = rng.uniform(0.2, 4.0, n_side**2), rng.uniform(0, 2 * np.pi, n_side**2)
    ratio = 10 ** rng.uniform(-1, 0, n_side**2)
    x = np.concatenate([cx, cx + sep_arc / PIXEL * np.cos(phi)])
    y = np.concatenate([cy, cy + sep_arc / PIXEL * np.sin(phi)])
    f = F1 * np.concatenate([np.ones(n_side**2), ratio])
    pixels, measured, segmap = observe(x, y, f, (n_side * cell, n_side * cell))
    truth = truth_catalog(x, y, f)
    matched = match(truth, measured, match_radius_arcsec=MATCH_RADIUS, fof_radius_arcsec=4.2)
    census = neighbours.companion_census(truth, matched, band=BAND, max_sep_arcsec=4.2, min_flux_ratio=0.0)
    m = n_side**2
    main = census.primary < m  # pairs listed from the brighter object
    rows.append(np.stack([census.separation[main], census.flux_ratio[main], census.deblended[main]]))
    undeblended = np.zeros(m, bool)
    undeblended[census.primary[~census.deblended] % m] = True
    detected = matched["detected"][:m] | matched["detected"][m:]
    merged = (matched["blend_flag"][:m] & int(BlendFlag.MERGED)) > 0
    merged_flag.append(merged[detected])
    undeblended_flag.append(undeblended[detected])
    if k == 0:
        example = (pixels, segmap, cx, cy)
        results["detected_pairs_fraction"] = float(detected.mean())
sep_arc, ratio, deblended = np.concatenate(rows, axis=1)
merged_flag, undeblended_flag = np.concatenate(merged_flag), np.concatenate(undeblended_flag)
results["isolated_pairs_against_merged_flag"] = dict(
    n=len(merged_flag), agree=float(np.mean(merged_flag == undeblended_flag)))
sep_edges = np.linspace(0.2, 4.0, 20)
ratio_edges = [0.1, 0.2, 0.45, 1.0]
curves = []
for lo, hi in zip(ratio_edges[:-1], ratio_edges[1:]):
    s = (ratio >= lo) & (ratio < hi)
    tot, hit = (np.histogram(sep_arc[s], sep_edges, weights=w)[0] for w in (None, deblended[s]))
    frac = hit / tot
    cen = 0.5 * (sep_edges[1:] + sep_edges[:-1])
    above = np.flatnonzero(frac > 0.5)[0]
    half = np.interp(0.5, frac[above - 1:above + 1], cen[above - 1:above + 1])
    curves.append(dict(flux_ratio=[lo, hi], separation=cen.tolist(), deblended=frac.tolist(),
                       err=np.sqrt(frac * (1 - frac) / tot).tolist(), half_separation_arcsec=float(half)))
results["deblended_fraction"] = curves
print(json.dumps(results["isolated_pairs_against_merged_flag"]), [c["half_separation_arcsec"] for c in curves], flush=True)

# --- Crowded random field: census against the friends-of-friends flag
side = 3000
area_arcmin2 = (side * PIXEL / 60) ** 2
n = int(100 * area_arcmin2)
x, y = rng.uniform(0, side, (2, n))
f = power_law_flux(n, 40.0, f_max=400.0)
pixels, measured, segmap = observe(x, y, f, (side, side))
results["uberseg"] = check_uberseg(segmap)
truth = truth_catalog(x, y, f)
field_cut = dict(max_sep_arcsec=2.0, min_flux_ratio=0.1)
results["crowded_field"] = dict(sources_per_arcmin2=100, detections_per_arcmin2=len(measured) / area_arcmin2, fof=[], **field_cut)
for fof in (0.5, 1.0, 2.0):
    matched = match(truth, measured, match_radius_arcsec=MATCH_RADIUS, fof_radius_arcsec=fof)
    census = neighbours.companion_census(truth, matched, band=BAND, **field_cut)
    detected = matched["detected"]
    undeblended = np.zeros(n, bool)
    undeblended[census.primary[~census.deblended]] = True
    merged = (matched["blend_flag"] & int(BlendFlag.MERGED)) > 0
    results["crowded_field"]["fof"].append(dict(
        linking_arcsec=fof, merged_fraction=float(merged[detected].mean()),
        merged_without_undeblended=float(np.mean(~undeblended[detected & merged])),
        undeblended_not_merged=float(np.mean(~merged[detected & undeblended]))))
any_companion = np.zeros(n, bool)
any_companion[census.primary] = True
lam = neighbours.expected_companions(f, f, (side * PIXEL) ** 2, **field_cut)
all_pairs = neighbours.companion_census(
    truth, match(truth, perfect_detection(truth), match_radius_arcsec=0.01), band=BAND, **field_cut)
has_companion = np.zeros(n, bool)
has_companion[all_pairs.primary] = True
brighter = np.zeros(n, bool)
brighter[all_pairs.primary[all_pairs.flux_ratio > 1]] = True
results["crowded_field"] |= dict(
    detection_rate_with_brighter_companion=float(detected[brighter].mean()),
    detection_rate_without=float(detected[~brighter].mean()),
    any_companion_fraction_all_sources=float(has_companion.mean()),
    expected_any_all_sources=float(np.mean(1 - np.exp(-lam))),
    detected_objects=int(detected.sum()), undeblended_fraction=float(undeblended[detected].mean()),
    any_companion_fraction=float(any_companion[detected].mean()), expected_any=float(np.mean(1 - np.exp(-lam[detected]))))
print(json.dumps(results["uberseg"]), json.dumps(results["crowded_field"], indent=1), flush=True)

with open("validation/results/neighbours_validation.json", "w") as fh:
    json.dump(results, fh, indent=1)

plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
# a stamp of the crowded field centred on a source with a close neighbour
labels = neighbours.uberseg_labels(segmap)
objs = np.stack([measured["ra"], measured["dec"]]).T
xm, ym = (measured["ra"] - 10) * 3600 / PIXEL, measured["dec"] * 3600 / PIXEL
d = np.hypot(xm[:, None] - xm, ym[:, None] - ym)
crowd = np.where((measured[f"flux_{BAND}"] > 300) & (xm > 40) & (xm < side - 40) & (ym > 40) & (ym < side - 40),
                 np.sum(d < 22, axis=1), 0)
t = int(np.argmax(crowd))
cx, cy, h = int(round(xm[t])), int(round(ym[t])), 24
box = np.s_[cy - h:cy + h + 1, cx - h:cx + h + 1]
ext = np.array([-h - 0.5, h + 0.5] * 2) * PIXEL
ax = axes[0]
ax.imshow(np.arcsinh(pixels[box] / 2), origin="lower", extent=ext, cmap="Greys")
mask = labels[box] != t + 1
ax.imshow(np.where(mask, 1.0, np.nan), origin="lower", extent=ext, cmap="autumn", alpha=0.28, vmin=0, vmax=2)
grid = np.arange(-h, h + 1) * PIXEL
ax.contour(grid, grid, segmap[box] > 0, levels=[0.5], colors="C0", linewidths=1)
ax.grid(False)
ax.set(xlabel="x [arcsec]", ylabel="y [arcsec]", title="neighbour mask (shaded) of the central source")
ax = axes[1]
for i, c in enumerate(curves):
    ax.errorbar(c["separation"], c["deblended"], c["err"], color=f"C{i}", marker="o", ms=3,
                label=f"{c['flux_ratio'][0]}–{c['flux_ratio'][1]}")
ax.axvline(SEEING, color="k", ls=":", lw=1, label="seeing FWHM")
ax.legend(title="flux ratio")
ax.set(xlabel="separation [arcsec]", ylabel="fraction of companions deblended", title="isolated pairs detected with SEP")
ax = axes[2]
poisson = results["poisson"]
ax.plot(range(4), [p["expected"] for p in poisson], color="C1", label="expected, random positions")
ax.plot(range(4), [p["measured"] for p in poisson], "o", color="C0", label="census")
ax.set_xticks(range(4), ["faintest", "2", "3", "brightest"])
ax.set(xlabel="flux quartile of the primary", ylabel="fraction with a companion", ylim=(0, None),
       title='brighter companions within 3"')
ax.legend()
fig.savefig("docs/figures/neighbours_validation.png", dpi=150)
print("done", flush=True)
