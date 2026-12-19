"""The split of a shear response into shear and selection parts, and the neighbour mask in shape measurement.

1. `measure.response.response_split` on Gaussian ellipticities, where a cut on |e| and a Gaussian
   weight in |e| have closed-form selection responses; 200 independent samples test the jackknife errors.
2. Image simulations of a galaxy alone, with a companion sheared with it (same redshift), and with a
   companion that is not sheared (another redshift). Companions are placed by
   `TruthCatalog.with_added_shear` with each pair's own centre. Shapes are GalSim REGAUSS on each
   galaxy's stamp, with and without the neighbour mask of `measure.neighbours.uberseg_labels` on a
   SEP segmentation map; objects are selected on signal to noise and resolution.

Writes `validation/results/response_validation.json` and `docs/figures/response_validation.png`.
Needs `galsim` and `sep`.
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool

import galsim
import matplotlib.pyplot as plt
import numpy as np
import sep

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.measure.neighbours import uberseg_labels
from narcissus.measure.response import response_split

DG = 0.04
SIGMA_E = 0.25
TERMS = ("total", "shear", "selection", "residual")

# --- Closed-form selection responses -------------------------------------------------------------


def gaussian_arms(rng, n):
    """Intrinsic ellipticity N(0, SIGMA_E^2) per component, sheared linearly along the first."""
    e = rng.normal(0.0, SIGMA_E, (2, n))
    e1 = e[0] + DG * np.array([-0.5, 0.0, 0.5])[:, None]
    return e1, np.hypot(e1, e[1])


def closed_forms():
    rng = np.random.default_rng(5)
    s2 = SIGMA_E**2
    cases = {}
    for x in np.linspace(0.6, 3.0, 9):  # cut in units of SIGMA_E
        t = x**2 / 2
        cases[f"cut |e| < {x:.1f} sigma"] = (lambda m, c=x * SIGMA_E: m < c, -t / np.expm1(t))
    for x in (0.5, 1.0, 2.0):  # width of a Gaussian weight in units of SIGMA_E
        cases[f"weight of width {x:.1f} sigma"] = (
            lambda m, w2=x**2 * s2: np.exp(-(m**2) / (2 * w2)), -1.0 / (1.0 + x**2))
    out = {}
    for name, (weight, expected) in cases.items():
        e1, modulus = gaussian_arms(rng, 2_000_000)
        split = response_split(e1, weight(modulus), DG, patch=np.arange(2_000_000) % 100)
        err = np.sqrt(np.diag(split.cov))
        out[name] = dict(expected=float(expected), selection=float(split.selection), selection_err=float(err[2]),
                         total_minus_shear=float(split.total - split.shear), residual=float(split.residual),
                         residual_err=float(err[3]))
    cut = 1.5 * SIGMA_E
    expected = -(1.125) / np.expm1(1.125)
    pulls = []
    for _ in range(200):
        e1, modulus = gaussian_arms(rng, 20_000)
        split = response_split(e1, modulus < cut, DG, patch=np.arange(20_000) % 50)
        err = np.sqrt(np.diag(split.cov))
        pulls.append([(split.total - 1 - expected) / err[0], (split.selection - expected) / err[2]])
    pulls = np.array(pulls)
    return out, dict(total=dict(mean=float(pulls[:, 0].mean()), std=float(pulls[:, 0].std())),
                     selection=dict(mean=float(pulls[:, 1].mean()), std=float(pulls[:, 1].std())))


# --- Image simulations ---------------------------------------------------------------------------

PIXEL, SIZE = 0.2, 64  # arcsec, pixels
PSF = galsim.Moffat(beta=3.5, fwhm=0.7)
PSF_IMAGE = PSF.drawImage(nx=SIZE, ny=SIZE, scale=PIXEL)
N_PAIR, N_PATCH = int(os.environ.get("N_PAIR", 20_000)), 100
SNR_MIN, RESOLUTION_MIN, DISTORTION_MAX = 12.0, 0.35, 0.9
SCENES = ("alone", "sheared companion", "unsheared companion")
MASKS = ("no mask", "neighbour mask")
META = CatalogMetadata(spin2=Spin2Convention.IAU, ellipticity_type=EllipticityType.SHEAR,
                       reddening=Reddening.EXTINCTED, bands=("r",))


def pair_catalog(rng):
    """Rows 2i and 2i+1 are a galaxy and its companion, on a lattice so that pairs do not meet."""
    n = 2 * N_PAIR
    side = int(np.ceil(np.sqrt(N_PAIR)))
    ra = 10.0 + (np.arange(N_PAIR) % side) / 100
    dec = (np.arange(N_PAIR) // side) / 100
    separation = rng.uniform(1.5, 4.0, N_PAIR) / 3600
    phi = rng.uniform(0, 2 * np.pi, N_PAIR)
    flux = 80 * rng.uniform(0.15, 1.0, N_PAIR) ** (-1 / 1.2)
    snr_ratio = 10 ** rng.uniform(-0.6, 0.3, N_PAIR)
    e = np.clip(np.abs(rng.normal(0, SIGMA_E, n)), 0, 0.7)
    beta = rng.uniform(0, 2 * np.pi, n)
    zeros = np.zeros(n)
    cat = TruthCatalog.from_arrays(
        {
            "object_id": np.arange(n), "object_type": np.full(n, int(ObjectType.GALAXY)),
            "ra": np.stack([ra, ra + separation * np.cos(phi) / np.cos(np.radians(dec))], 1).ravel(),
            "dec": np.stack([dec, dec + separation * np.sin(phi)], 1).ravel(),
            "z_true": zeros, "e1_int": e * np.cos(beta), "e2_int": e * np.sin(beta), "gamma1": zeros, "gamma2": zeros,
            "kappa": zeros, "weight": zeros + 1, "sed_id": zeros, "morph_type": np.full(n, int(MorphType.SERSIC)),
            "hlr": 10 ** rng.normal(np.log10(0.4), 0.12, n), "sersic_n": zeros + 1, "bulge_frac": zeros,
            "bulge_hlr": zeros + 1, "tomo_bin": zeros, "inj_tier": zeros, "inj_weight": zeros + 1,
            "pair_id": np.arange(n) // 2, "rot_angle": zeros,
            "flux_r": np.stack([flux, flux * snr_ratio], 1).ravel(),
        },
        META,
    )
    return cat, (np.repeat(ra, 2), np.repeat(dec, 2))


def arm(cat, centres, g, shear_companion):
    """Offsets (West, North) of the companions [arcsec] and the shear of each row."""
    mask = np.ones(len(cat), bool) if shear_companion else np.arange(len(cat)) % 2 == 0
    out = cat.with_added_shear(g, 0.0, shear_positions=True, tangent_center=centres, mask=mask)
    west = -(out["ra"][1::2] - out["ra"][::2]) * np.cos(np.radians(out["dec"][::2])) * 3600
    north = (out["dec"][1::2] - out["dec"][::2]) * 3600
    return west, north, out["gamma1"].astype(float)


def measure(pixels, usable):
    """REGAUSS ellipticity (first component) on the usable pixels, and whether the galaxy passes the cuts.

    Galaxies that fail the cuts keep their shape: the selection part needs the unsheared shape of
    every galaxy that passes in another arm.
    """
    res = galsim.hsm.EstimateShear(
        galsim.Image(pixels, scale=PIXEL), PSF_IMAGE, badpix=galsim.Image((~usable).astype(np.int32), scale=PIXEL),
        sky_var=1.0, shear_est="REGAUSS", strict=False)
    distortion = np.hypot(res.corrected_e1, res.corrected_e2)
    if res.error_message or distortion >= 1:
        return np.nan, False
    snr = res.moments_amp / np.sqrt(4 * np.pi) / res.moments_sigma
    return (galsim.Shear(e1=res.corrected_e1, e2=res.corrected_e2).g1,
            snr > SNR_MIN and res.resolution_factor > RESOLUTION_MIN and distortion < DISTORTION_MAX)


def simulate(index):
    """Ellipticities and selections of one pair and its 90-degree twin: (twin, scene, mask, arm)."""
    noise = np.random.default_rng([8, index]).normal(size=(SIZE, SIZE))
    e = np.full((2, len(SCENES), len(MASKS), 3), np.nan)
    chosen = np.zeros(e.shape, bool)
    for twin in range(2):
        for s, scene in enumerate(SCENES):
            for a in range(3):
                west, north, gamma = ARMS[twin][scene == "unsheared companion"][a]
                image = np.zeros((SIZE, SIZE))
                for member in range(1 if scene == "alone" else 2):
                    row = 2 * index + member
                    angle = 90 * twin
                    gal = galsim.Exponential(half_light_radius=COLS["hlr"][row], flux=COLS["flux"][row])
                    gal = gal.shear(g1=COLS["e1"][row], g2=COLS["e2"][row]).rotate(angle * galsim.degrees)
                    gal = gal.shear(g1=gamma[row])
                    if member:
                        gal = gal.shift(west[index], north[index])
                    image += galsim.Convolve(gal, PSF).drawImage(nx=SIZE, ny=SIZE, scale=PIXEL).array
                pixels = image + (np.rot90(noise) if twin else noise)
                _, segmap = sep.extract(pixels, 1.5, err=1.0, minarea=5, segmentation_map=True,
                                        filter_kernel=np.array([[1.0, 2, 1], [2, 4, 2], [1, 2, 1]]))
                labels, count = np.unique(segmap[SIZE // 2 - 2:SIZE // 2 + 2, SIZE // 2 - 2:SIZE // 2 + 2],
                                          return_counts=True)
                label = labels[np.argmax(np.where(labels > 0, count, 0))]
                if label == 0:
                    continue
                for k, usable in enumerate((np.ones_like(segmap, bool), uberseg_labels(segmap) == label)):
                    e[twin, s, k, a], chosen[twin, s, k, a] = measure(pixels, usable)
    return e, chosen


def twin_catalog(cat):
    """The same pairs with every offset rotated by 90 degrees (the profiles rotate in `simulate`)."""
    cols = {name: cat[name].copy() for name in cat.column_names}
    cosd = np.cos(np.radians(cols["dec"][::2]))
    west = -(cols["ra"][1::2] - cols["ra"][::2]) * cosd
    north = cols["dec"][1::2] - cols["dec"][::2]
    cols["ra"][1::2] = cols["ra"][::2] + north / cosd  # (west, north) -> (-north, west)
    cols["dec"][1::2] = cols["dec"][::2] + west
    return TruthCatalog.from_arrays(cols, META)


if __name__ == "__main__":
    closed, pulls = closed_forms()
    for name, r in closed.items():
        print(f"{name:26s} expected {r['expected']:+.5f}  selection {r['selection']:+.5f} +- {r['selection_err']:.5f}"
              f"  residual {r['residual']:+.1e} +- {r['residual_err']:.1e}")
    print("jackknife pulls", pulls, flush=True)

    base, centres = pair_catalog(np.random.default_rng(6))
    COLS = dict(hlr=base["hlr"].astype(float), flux=base["flux_r"].astype(float), e1=base["e1_int"].astype(float),
                e2=base["e2_int"].astype(float))
    # ARMS[twin][companion unsheared?][arm]
    ARMS = [[[arm(cat, centres, g, shear_companion) for g in (-DG / 2, 0.0, DG / 2)]
             for shear_companion in (True, False)] for cat in (base, twin_catalog(base))]

    # A pair sheared as one GalSim scene against its members sheared and placed separately
    west0, north0, _ = ARMS[0][0][1]
    west, north, gamma = ARMS[0][0][2]
    scene_error = 0.0
    for i in range(50):
        members = [galsim.Exponential(half_light_radius=COLS["hlr"][r], flux=COLS["flux"][r]).shear(
            g1=COLS["e1"][r], g2=COLS["e2"][r]) for r in (2 * i, 2 * i + 1)]
        whole = (members[0] + members[1].shift(west0[i], north0[i])).shear(g1=DG / 2)
        parts = members[0].shear(g1=gamma[2 * i]) + members[1].shear(g1=gamma[2 * i + 1]).shift(west[i], north[i])
        a, b = (galsim.Convolve(x, PSF).drawImage(nx=SIZE, ny=SIZE, scale=PIXEL).array for x in (whole, parts))
        scene_error = max(scene_error, float(np.abs(a - b).max() / a.max()))
    print("whole scene against separate members, max difference over peak:", scene_error, flush=True)

    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        parts = pool.map(simulate, range(N_PAIR), chunksize=50)
    e = np.stack([p[0] for p in parts])  # (pair, twin, scene, mask, arm)
    chosen = np.stack([p[1] for p in parts])
    patch = np.repeat(np.arange(N_PAIR) * N_PATCH // N_PAIR, 2)
    results = dict(setup=dict(dg=DG, sigma_e=SIGMA_E, n_pairs=N_PAIR, pixel_arcsec=PIXEL, seeing_arcsec=0.7,
                              snr_min=SNR_MIN, resolution_min=RESOLUTION_MIN, distortion_max=DISTORTION_MAX, separation_arcsec=[1.5, 4.0]),
                   closed_form=closed, jackknife_pulls=pulls, coshear_scene_max_error=scene_error, images={})
    splits = {}
    for s, scene in enumerate(SCENES):
        for k, mask in enumerate(MASKS):
            args = [np.moveaxis(x[:, :, s, k], -1, 0).reshape(3, -1) for x in (e, chosen)]
            splits[scene, mask] = split = response_split(*args, DG, patch=patch)
            err = np.sqrt(np.diag(split.cov))
            entry = {t: [float(v), float(x)] for t, v, x in zip(TERMS, split[:4], err)}
            entry["selected_fraction"] = float(args[1][1].mean())
            alone = splits["alone", mask]
            d = split.samples - alone.samples
            d_err = np.sqrt((N_PATCH - 1) / N_PATCH * np.sum((d - d.mean(0)) ** 2, 0))
            entry["minus_alone"] = {t: [float(v - v0), float(x)] for t, v, v0, x in zip(TERMS, split[:4], alone[:4], d_err)}
            results["images"][f"{scene}, {mask}"] = entry
            print(f"{scene:20s} {mask:15s}", " ".join(f"{t} {entry[t][0]:+.4f}+-{entry[t][1]:.4f}" for t in TERMS),
                  f"selected {entry['selected_fraction']:.3f} | minus alone",
                  " ".join(f"{t} {entry['minus_alone'][t][0]:+.4f}+-{entry['minus_alone'][t][1]:.4f}" for t in TERMS), flush=True)
    ell, sel = (np.moveaxis(x[:, :, 0, 0], -1, 0).reshape(3, -1) for x in (e, chosen))
    partial = response_split(np.where(sel, ell, np.nan), sel, DG, patch=patch)
    results["shapes_of_selected_galaxies_only"] = {
        t: [float(v), float(x)] for t, v, x in zip(TERMS, partial[:4], np.sqrt(np.diag(partial.cov)))}
    print("shapes of selected galaxies only", results["shapes_of_selected_galaxies_only"], flush=True)
    with open("validation/results/response_validation.json", "w") as fh:
        json.dump(results, fh, indent=1)

    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    ax = axes[0]
    cuts = [(float(n.split("<")[1].split()[0]), r) for n, r in closed.items() if n.startswith("cut")]
    xx = np.linspace(0.4, 3.2, 200)
    ax.plot(xx, -(xx**2 / 2) / np.expm1(xx**2 / 2), color="C1", label="closed form")
    ax.errorbar([c for c, _ in cuts], [r["selection"] for _, r in cuts], [r["selection_err"] for _, r in cuts],
                fmt="o", color="C0", label="response_split")
    ax.set(xlabel=r"cut $|e|_{\rm max}/\sigma_e$", ylabel="selection response",
           title="Gaussian ellipticities with a cut on $|e|$")
    ax.legend()
    ax = axes[1]
    names = [(s, m) for s in SCENES[1:] for m in MASKS]
    for j, t in enumerate(TERMS[:3]):
        val = np.array([results["images"][f"{s}, {m}"]["minus_alone"][t] for s, m in names])
        ax.errorbar(np.arange(4) + 0.15 * (j - 1), 100 * val[:, 0], 100 * val[:, 1], fmt="o", color=f"C{j}", label=t)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(4), [f"{s.split()[0]}\ncompanion,\n{m}" for s, m in names])
    ax.set(ylabel="change of response [0.01]", title="image simulations: with a companion minus alone")
    ax.legend()
    fig.savefig("docs/figures/response_validation.png", dpi=150)
    print("done", flush=True)
