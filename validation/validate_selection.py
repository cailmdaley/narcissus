"""Validate `narcissus.observe.selection` against closed forms, mock ensembles and DESI imaging data.

Subcommands (run from the repository root through `validation/slurm/run.sh`):

- `stage`: extract the COSMOS2020 population (HSC griz, HST size, photo-z) and
  the DESI Legacy Imaging DR9 survey-property maps into compact `.npz` files.
- `closed-form`: expected pseudo-spectra of template-contaminated samples
  against ensembles of narcissus mocks over the DR9 footprint, and against
  the NaMaster mode-coupling matrix.
- `trend`: DESI DR9 ELG target density versus imaging depth, extinction and
  seeing, against the density a physically derived selection predicts from
  the COSMOS2020 population.
- `variable-depth`: spatially varying n(z) from depth variations; expected
  clustering and convergence cross-spectra against shell mocks.
- `randoms`: uniform, truth and organised randoms on a contaminated mock,
  through TreeCorr's Landy-Szalay estimator.

Numbers go to `validation/results/selection_*.json` and `.npz`; figures to `docs/figures/`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lognormal, sht
from narcissus.galaxies import clustering
from narcissus.observe import selection

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("SELECTION_SCRATCH", "/scratch/cdaley/narcissus-campaign/selection"))
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
NTHREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

COSMOS = Path("/scratch/cdaley/desy6/raw/COSMOS2020_CLASSIC_R1_v2.2_p3.fits.gz")
PIXWEIGHT = SCRATCH / "data" / "pixweight-1-dark.fits"
POPULATION = SCRATCH / "data" / "cosmos2020_population.npz"
DR9_MAPS = SCRATCH / "data" / "dr9_maps_nside256.npz"
DR9_REGIONS = SCRATCH / "pkgs" / "regressis" / "data" / "Legacy_Imaging_DR9_footprint_256.fits"

# DECam extinction coefficients A_b / E(B-V) used by Legacy Surveys DR9 (g, r, z).
R_DECAM = np.array([3.214, 2.165, 1.211])
# HSC extinction coefficients for dereddening COSMOS2020 photometry (g, r, i, z).
R_HSC = np.array([3.24, 2.276, 1.633, 1.263])


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(ROOT / "docs" / "assets" / "narcissus.mplstyle")
    return plt


def _dump(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1)[:4000])


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------


def stage() -> None:
    import fitsio

    cols = [
        "ALPHA_J2000", "DELTA_J2000", "FLAG_COMBINED", "EBV_MW", "lp_zBEST", "lp_type",
        "ACS_FWHM_WORLD", "ACS_MU_CLASS", "IRAC_CH1_MAG",
        "HSC_g_MAG_AUTO", "HSC_r_MAG_AUTO", "HSC_i_MAG_AUTO", "HSC_z_MAG_AUTO",
    ]
    t0 = time.time()
    cat = fitsio.read(str(COSMOS), columns=cols, ext=1)
    print(f"read {len(cat)} rows in {time.time() - t0:.0f} s")
    mag = np.stack([cat[f"HSC_{b}_MAG_AUTO"] for b in "griz"], axis=1).astype(np.float64)
    ok = (
        (cat["FLAG_COMBINED"] == 0)
        & np.all(np.isfinite(mag) & (mag > 10) & (mag < 40), axis=1)
        & np.isfinite(cat["ACS_FWHM_WORLD"]) & (cat["ACS_FWHM_WORLD"] > 0)
        & np.isfinite(cat["lp_zBEST"])
        & (mag[:, 3] < 26.5)
    )
    cat, mag = cat[ok], mag[ok]
    mag = mag - cat["EBV_MW"][:, None] * R_HSC[None]
    np.savez(
        POPULATION,
        ra=cat["ALPHA_J2000"], dec=cat["DELTA_J2000"], mag_griz=mag,
        hlr=0.5 * 3600.0 * cat["ACS_FWHM_WORLD"], z=cat["lp_zBEST"],
        star=(cat["ACS_MU_CLASS"] == 2) | (cat["lp_type"] == 1), w1=cat["IRAC_CH1_MAG"],
    )
    print(f"kept {ok.sum()} objects -> {POPULATION}")

    pw = fitsio.read(str(PIXWEIGHT), ext=1)
    nside = 256
    ring = hp.nest2ring(nside, pw["HPXPIXEL"])
    out = {}
    for name in ["FRACAREA", "STARDENS", "EBV", "PSFDEPTH_G", "PSFDEPTH_R", "PSFDEPTH_Z",
                 "GALDEPTH_G", "GALDEPTH_R", "GALDEPTH_Z", "PSFSIZE_G", "PSFSIZE_R", "PSFSIZE_Z",
                 "ELG", "LRG", "QSO", "BGS_ANY"]:
        m = np.zeros(12 * nside**2)
        m[ring] = pw[name]
        out[name.lower()] = m
    np.savez(DR9_MAPS, **out)
    print(f"staged DR9 maps -> {DR9_MAPS}")


# ---------------------------------------------------------------------------
# Shared survey geometry
# ---------------------------------------------------------------------------


def ivar_to_depth(ivar: np.ndarray, snr: float = 5.0) -> np.ndarray:
    """Limiting magnitude at `snr` from a flux inverse variance in nanomaggies^-2."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 22.5 - 2.5 * np.log10(snr / np.sqrt(ivar))


def dr9_south(nside_out: int = 256) -> dict:
    """DR9 south (DECaLS + DES) footprint and its survey-property maps, RING order."""
    d = dict(np.load(DR9_MAPS))
    nside = 256
    theta, phi = hp.pix2ang(nside, np.arange(12 * nside**2))
    dec = 90.0 - np.degrees(theta)
    gal_b = hp.Rotator(coord=["C", "G"])(theta, phi)[0]
    north = (dec > 32.375) & (np.pi / 2 - gal_b > 0)
    depth = np.stack([ivar_to_depth(d[f"psfdepth_{b}"]) for b in "grz"])
    gdepth = np.stack([ivar_to_depth(d[f"galdepth_{b}"]) for b in "grz"])
    psf = np.stack([d[f"psfsize_{b}"] for b in "grz"])
    mask = (
        (d["fracarea"] > 0.95) & ~north & np.all(np.isfinite(depth), axis=0) & np.all(np.isfinite(gdepth), axis=0)
        & np.all(psf > 0, axis=0) & (d["ebv"] < 0.15) & (d["stardens"] > 0)
    )
    import fitsio

    des = np.zeros(12 * nside**2)
    des[hp.nest2ring(nside, np.arange(12 * nside**2))] = fitsio.read(str(DR9_REGIONS), columns=["ISDES"])["ISDES"]
    out = dict(mask=mask.astype(np.float64), depth=depth, galdepth=gdepth, psf=psf, ebv=d["ebv"],
               stardens=d["stardens"], elg=d["elg"], lrg=d["lrg"], fracarea=d["fracarea"], des=des)
    if nside_out != nside:
        for k, v in out.items():
            out[k] = hp.ud_grade(v, nside_out) if v.ndim == 1 else np.stack([hp.ud_grade(x, nside_out) for x in v])
        out["mask"] = (out["mask"] > 0.999).astype(np.float64)
        out["des"] = out["des"] > 0.5
    else:
        out["des"] = out["des"] > 0.5
    return out


def dust_maps(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """SFD and CSFD (Chiang 2023) reddening in equatorial RING order, averaged onto `nside`.

    The maps (Zenodo record 8207175) are HEALPix nside 2048 in Galactic
    coordinates; they are sampled at the centres of equatorial nside 1024
    pixels and averaged down.
    """
    theta, phi = hp.pix2ang(1024, np.arange(12 * 1024**2))
    tg, pg = hp.Rotator(coord=["C", "G"])(theta, phi)
    ipix = hp.ang2pix(2048, tg, pg)
    out = []
    for name in ("sfd_ebv.fits", "csfd_ebv.fits"):
        m = hp.read_map(str(SCRATCH / "data" / name), dtype=np.float64)
        out.append(hp.ud_grade(m[ipix], nside))
    return out[0], out[1]


def noise_radius_factor(geo: dict) -> float:
    """Ratio of the Gaussian-equivalent noise radius to the half-light radius of an exponential galaxy.

    DR9 GALDEPTH is the depth for a round exponential galaxy with half-light
    radius 0.45 arcsec; solving `sigma_gal / sigma_psf = sqrt(1 + (2 r / FWHM)^2)`
    for `r` over the footprint calibrates the size `selection.flux_error` needs.
    """
    pix = geo["mask"] > 0
    ratio = 10 ** (0.4 * (geo["depth"][:, pix] - geo["galdepth"][:, pix]))
    r_eff = np.sqrt(np.maximum(ratio**2 - 1, 0)) * geo["psf"][:, pix] / 2
    return float(np.median(r_eff) / 0.45)


def dr9_templates(geo: dict) -> tuple[np.ndarray, list[str]]:
    names = ["E(B-V)", "log n_star", "depth g", "depth r", "depth z", "seeing g", "seeing r", "seeing z"]
    raw = np.vstack([geo["ebv"], np.log(np.maximum(geo["stardens"], 1.0)), geo["depth"], geo["psf"]])
    raw = np.where(geo["mask"] > 0, raw, 0.0)
    return np.asarray(selection.standardize_templates(raw, geo["mask"])), names


# ---------------------------------------------------------------------------
# closed-form
# ---------------------------------------------------------------------------


def _galaxy_cl(lmax: int) -> np.ndarray:
    """Smooth galaxy-like angular power spectrum (amplitude and slope of a z ~ 0.8 bin)."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl = 1.0e-5 * (1.0 + ell / 40.0) ** -1.3 / (1.0 + (ell / 600.0) ** 2) ** 0.3
    cl[0] = 0.0
    return cl


def _sample_map(delta, ngal, key, vis):
    """Poisson galaxies `(ra, dec)` in each pixel of `vis * (1 + delta)`, uniform within the pixel."""
    return clustering.sample_uniform_randoms(ngal, key, visibility=vis * np.maximum(1.0 + delta, 0.0))[:2]


def _counts_from_mock(delta, vis, ngal, key, star_rate=None):
    """Galaxy counts per pixel from narcissus Poisson sampling of a selected field."""
    nside = hp.npix2nside(delta.size)
    k1, k2 = jax.random.split(key)
    ra, dec = _sample_map(delta, ngal, k1, vis)
    counts = np.bincount(selection._pixel_index(nside, ra, dec), minlength=delta.size).astype(np.float64)
    if star_rate is not None:
        rs, ds, _ = clustering.sample_uniform_randoms(1.0, k2, visibility=star_rate)
        counts += np.bincount(selection._pixel_index(nside, rs, ds), minlength=delta.size)
    return counts


def closed_form() -> None:
    import pymaster as nmt

    plt = _plt()
    nside, lmax = 256, 512
    npix = 12 * nside**2
    geo = dr9_south(nside)
    mask = geo["mask"]
    t, names = dr9_templates(geo)
    cl = _galaxy_cl(3 * nside - 1)
    ngal = 0.3  # arcmin^-2 before selection
    pix_arcmin2 = clustering.ARCMIN2_SPHERE / npix

    a_lin = np.array([-0.04, -0.03, 0.03, 0.02, 0.03, -0.02, -0.01, -0.01])
    star_frac = 0.03 / np.mean(geo["stardens"][mask > 0])  # stars = 3 per cent of galaxies on average
    cases = {
        "linear": dict(sel=selection.template_selection(t, a_lin)),
        "nonlinear": dict(
            sel=selection.template_selection(t, a_lin, quadratic=0.5 * np.abs(a_lin), form="product")
            * selection.stellar_obscuration(geo["stardens"], 2.0e-5),
            stars=star_frac * geo["stardens"] * selection.stellar_obscuration(geo["stardens"], 2.0e-5),
        ),
    }

    n_sims = int(os.environ.get("N_SIMS", "100"))
    lmax_sim = 3 * nside - 1
    results = {"nside": nside, "lmax": lmax, "n_sims": n_sims, "ngal_arcmin2": ngal, "cases": {}}
    ell = np.arange(lmax + 1)
    bins = np.unique(np.geomspace(2, lmax, 25).astype(int))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    for ci, (case, spec) in enumerate(cases.items()):
        sel = np.asarray(spec["sel"]) * mask
        stars = spec.get("stars")
        additive = None if stars is None else np.asarray(stars) * mask / (ngal * 3600.0)
        w, c = selection.overdensity_weights(jnp.asarray(sel)[None], jnp.asarray(mask), additive=additive)

        t0 = time.time()
        theory_cl = np.asarray(selection.expected_cls(cl[None, None], w, lmax=lmax, offset_a=c, nthreads=NTHREADS))
        t_ours = time.time() - t0
        # Poisson shot noise of the normalised count map: Omega_pix^2 / 4pi * sum mask * lambda / Nbar^2
        lam = pix_arcmin2 * ngal * (sel + (0 if additive is None else additive))
        nbar = np.sum(mask * lam) / np.sum(mask)
        shot = (4 * np.pi / npix) ** 2 / (4 * np.pi) * np.sum(mask * lam) / nbar**2

        # NaMaster: couple C^gg with the multiplicative window, add the template spectrum.
        t0 = time.time()
        f_w = nmt.NmtField(np.asarray(w[0]), None, spin=0, lmax=lmax_sim, lmax_mask=lmax_sim)
        wsp = nmt.NmtWorkspace.from_fields(f_w, f_w, nmt.NmtBin.from_nside_linear(nside, 1))
        nmt_cl = wsp.couple_cell(cl[None])[0]
        t_nmt = time.time() - t0
        off_cl = hp.anafast(np.asarray(c), lmax=lmax, iter=3)
        nmt_total = nmt_cl[: lmax + 1] + off_cl

        # Naive model: no multiplicative cross-term, C~ = f_sky C^gg + C~^{offset}.
        fsky = np.mean(mask**2)
        naive = fsky * cl[: lmax + 1] + off_cl

        sims = np.zeros((n_sims, lmax + 1))
        t0 = time.time()
        for i in range(n_sims):
            delta = hp.synfast(cl, nside, lmax=lmax_sim, pixwin=False)
            vis = sel
            star_rate = None if stars is None else np.asarray(stars) * mask / 3600.0
            counts = _counts_from_mock(delta, vis, ngal, jax.random.key(1000 * ci + i), star_rate)
            dobs = mask * (counts / (np.sum(counts * mask) / np.sum(mask)) - 1.0)
            sims[i] = hp.anafast(dobs, lmax=lmax, iter=3)
        t_sims = time.time() - t0

        mean, err = sims.mean(0), sims.std(0) / math.sqrt(n_sims)
        model = theory_cl + shot
        sl = slice(2, lmax + 1)
        resid = (mean[sl] - model[sl]) / err[sl]
        frac_cross = (theory_cl - naive)[sl] / theory_cl[sl]
        ref = np.asarray(theory_cl)
        results["cases"][case] = {
            "chi2_per_ell": float(np.mean(resid**2)),
            "chi2_per_ell_no_cross_term": float(np.mean(((mean - naive - shot)[sl] / err[sl]) ** 2)),
            "n_ell": int(resid.size),
            "mean_ratio_2_512": float(np.mean(mean[sl] / model[sl])),
            "max_abs_binned_ratio_minus_1": float(np.max(np.abs(
                [mean[a:b].sum() / model[a:b].sum() - 1 for a, b in zip(bins[:-1], bins[1:])]))),
            "cross_term_fraction_ell_lt_50": float(np.mean(np.abs(frac_cross[:48]))),
            "cross_term_fraction_ell_50_512": float(np.mean(np.abs(frac_cross[48:]))),
            "vs_namaster_max_rel": float(np.max(np.abs(nmt_total[sl] / ref[sl] - 1))),
            "time_expected_cls_s": t_ours,
            "time_namaster_mcm_s": t_nmt,
            "time_per_sim_s": t_sims / n_sims,
            "shot_noise": shot,
        }

        ax, axr = axes[0, ci], axes[1, ci]
        lb = 0.5 * (bins[:-1] + bins[1:])
        bm = np.array([mean[a:b].mean() for a, b in zip(bins[:-1], bins[1:])])
        be = np.array([np.sqrt(np.sum(err[a:b] ** 2)) / (b - a) for a, b in zip(bins[:-1], bins[1:])])
        bt = np.array([model[a:b].mean() for a, b in zip(bins[:-1], bins[1:])])
        bn = np.array([(naive + shot)[a:b].mean() for a, b in zip(bins[:-1], bins[1:])])
        ax.errorbar(lb, bm, be, fmt="o", ms=3, label=f"{n_sims} narcissus mocks")
        ax.loglog(lb, bt, label="selection.expected_cls")
        ax.loglog(lb, bn, ls="--", label="no multiplicative cross-term")
        ax.loglog(lb, [fsky * cl[a:b].mean() + shot for a, b in zip(bins[:-1], bins[1:])], ls=":", label="uncontaminated")
        ax.set_title(f"{case} contamination")
        ax.set_ylabel(r"pseudo-$C_\ell$")
        axr.axhline(0, color="k", lw=0.5)
        axr.errorbar(lb, bm / bt - 1, be / bt, fmt="o", ms=3)
        axr.plot(lb, bn / bt - 1, ls="--", color="C2")
        axr.set_xscale("log")
        axr.set_ylim(-0.03, 0.03)
        axr.set_xlabel(r"multipole $\ell$")
        axr.set_ylabel("mocks / expected - 1")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_closed_form.png", dpi=130)
    _dump("selection_closed_form.json", results)


# ---------------------------------------------------------------------------
# trend: DESI DR9 ELG density against a physically derived selection
# ---------------------------------------------------------------------------


def _fiber_fraction(hlr: np.ndarray) -> np.ndarray:
    """Flux fraction of a Gaussian galaxy in a 1.5" fibre under 1" Gaussian seeing (Legacy FIBERFLUX)."""
    sigma2 = (hlr / math.sqrt(2 * math.log(2))) ** 2 + (1.0 / 2.3548) ** 2
    return 1.0 - np.exp(-(0.75**2) / (2 * sigma2))


def population() -> dict:
    """COSMOS2020 objects as an intrinsic population in DECam-like g, r, z."""
    p = {k: np.asarray(v, dtype=np.float64) for k, v in np.load(POPULATION).items()}
    mag = p["mag_griz"][:, [0, 1, 3]]
    pix = np.unique(hp.ang2pix(2048, p["ra"], p["dec"], lonlat=True))
    area = pix.size * hp.nside2pixarea(2048, degrees=True)
    return dict(mag=mag, hlr=np.clip(p["hlr"], 0.02, 3.0), z=p["z"], area=area, star=p["star"] > 0,
                ra=p["ra"], dec=p["dec"])


def dr9_conditions(geo: dict, pix: np.ndarray, ebv_sky: np.ndarray | None = None) -> dict:
    """Per-pixel observing conditions for `selection.observe_photometry` (DR9 g, r, z).

    The sky is reddened by `ebv_sky` (default: the DR9 SFD map) and the
    photometry is dereddened with the DR9 SFD map, as the DESI selection is.
    """
    ebv = geo["ebv"][pix]
    sky = ebv if ebv_sky is None else ebv_sky[pix]
    return {"depth": jnp.asarray(geo["depth"][:, pix].T), "psf_fwhm": jnp.asarray(geo["psf"][:, pix].T),
            "extinction": jnp.asarray(sky[:, None] * R_DECAM), "dereddening": jnp.asarray(ebv[:, None] * R_DECAM)}


def elg_cut(fib: jax.Array) -> selection.Cut:
    """DESI main ELG (LOP + VLO) selection on dereddened g, r, z fluxes (Raichoor et al. 2023)."""

    def cut(measured):
        flux = measured["flux"]
        g, r, z = (selection.magnitude(flux[..., i]) for i in range(3))
        gfib = selection.magnitude(flux[..., 0] * fib)
        rz, gr = r - z, g - r
        keep = (g > 20.0) & (gfib < 24.1) & (rz > 0.15) & (gr < 0.5 * rz + 0.1) & (gr < -1.2 * rz + 1.6)
        return keep.astype(flux.dtype)

    return cut


def trend() -> None:
    plt = _plt()
    nside = 128
    geo = dr9_south(nside)
    pix = np.flatnonzero(geo["mask"] > 0)
    des = geo["des"][pix]
    pop = population()
    fib = _fiber_fraction(pop["hlr"])
    gfib_true = pop["mag"][:, 0] - 2.5 * np.log10(fib)
    keep = (gfib_true < 25.0) & ~pop["star"]
    stars = (gfib_true < 25.0) & pop["star"]
    mag, hlr, z = pop["mag"][keep], pop["hlr"][keep], pop["z"][keep]
    geo256 = dr9_south(256)
    rfac = noise_radius_factor(geo256)
    # Stars are an unclustered population whose density scales with the local Gaia stellar density.
    stardens_cosmos = float(np.median(geo256["stardens"][hp.ang2pix(256, pop["ra"], pop["dec"], lonlat=True)]))
    noiseless = elg_cut(jnp.asarray(fib[keep]))({"flux": jnp.asarray(10 ** (-0.4 * (mag - 22.5)))})
    print(f"population: {keep.sum()} of {keep.size} objects with true gfib < 25, area {pop['area']:.3f} deg^2, "
          f"noise radius factor {rfac:.3f}")

    z_edges = np.linspace(0.0, 2.0, 41)
    t0 = time.time()
    conditions = dr9_conditions(geo, pix)
    lat_gal = jax.random.normal(jax.random.key(0), (8, *mag.shape))
    frac, nz = selection.selection_function(
        elg_cut(jnp.asarray(fib[keep])), {"mag": jnp.asarray(mag), "size": jnp.asarray(rfac * hlr)}, jnp.asarray(z),
        lat_gal, z_edges=jnp.asarray(z_edges), conditions=conditions, batch_size=8,
    )
    frac, nz = np.asarray(frac), np.asarray(nz)
    t_sel = time.time() - t0
    lat_star = jax.random.normal(jax.random.key(1), (8, *pop["mag"][stars].shape))
    frac_star, _ = selection.selection_function(
        elg_cut(jnp.asarray(fib[stars])), {"mag": jnp.asarray(pop["mag"][stars]), "size": jnp.asarray(rfac * pop["hlr"][stars])},
        jnp.zeros(stars.sum()), lat_star, z_edges=jnp.asarray(z_edges), conditions=conditions,
        batch_size=8,
    )
    star_density = np.asarray(frac_star) * stars.sum() / pop["area"] * geo["stardens"][pix] / stardens_cosmos
    density_gal = frac * keep.sum() / pop["area"]
    density_pred = density_gal + star_density

    # Dust-map error: the sky is reddened by CSFD, the selection dereddens with SFD (as DR9 does).
    sfd, csfd = dust_maps(nside)
    frac_dust, _ = selection.selection_function(
        elg_cut(jnp.asarray(fib[keep])), {"mag": jnp.asarray(mag), "size": jnp.asarray(rfac * hlr)}, jnp.asarray(z),
        lat_gal, z_edges=jnp.asarray(z_edges), conditions=dr9_conditions(geo, pix, ebv_sky=csfd),
        batch_size=8,
    )
    density_dust = np.asarray(frac_dust) * keep.sum() / pop["area"] + star_density
    density_obs = geo["elg"][pix]
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    zmean = (nz @ zc) / nz.sum(1)
    print(f"selection_function on {pix.size} pixels x {keep.sum()} objects x 8 draws: {t_sel:.0f} s")

    gdepth_ext = geo["galdepth"][0, pix] - R_DECAM[0] * geo["ebv"][pix]
    sps = {
        "PSF depth g [mag]": geo["depth"][0, pix],
        "PSF depth r [mag]": geo["depth"][1, pix],
        "PSF depth z [mag]": geo["depth"][2, pix],
        "galaxy depth g - A_g [mag]": gdepth_ext,
        "E(B-V) [mag]": geo["ebv"][pix],
        "seeing g [arcsec]": geo["psf"][0, pix],
        "stellar density [deg^-2]": geo["stardens"][pix],
    }
    out = {"n_pixels": int(pix.size), "n_pixels_des": int(des.sum()), "nside": nside,
           "population_objects": int(keep.sum()), "population_area_deg2": pop["area"],
           "noise_radius_factor": rfac, "time_selection_function_s": t_sel,
           "density_noiseless_cosmos_deg2": float(np.sum(noiseless) / pop["area"]),
           "stellar_density_cosmos_deg2": stardens_cosmos, "population_stars": int(stars.sum()),
           "mean_star_contamination_deg2": float(star_density.mean()),
           "sfd_file_vs_dr9_ebv_corr": float(np.corrcoef(sfd[pix], geo["ebv"][pix])[0, 1]),
           "sfd_file_vs_dr9_ebv_median_ratio": float(np.median(sfd[pix] / geo["ebv"][pix])),
           "regions": {}}
    regions = {"DECaLS": ~des, "DES": des}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for rname, sel in regions.items():
        obs_r, pred_r = density_obs[sel], density_pred[sel]
        rel_obs, rel_pred = obs_r / obs_r.mean(), pred_r / pred_r.mean()
        rel_dust = density_dust[sel] / density_dust[sel].mean()
        shot = 1.0 / (obs_r.mean() * hp.nside2pixarea(nside, degrees=True))
        res = {"n_pixels": int(sel.sum()), "mean_density_obs_deg2": float(obs_r.mean()),
               "mean_density_pred_deg2": float(pred_r.mean()),
               "pixel_correlation": float(np.corrcoef(rel_obs, rel_pred)[0, 1]),
               "slope_obs_on_pred": float(np.polyfit(rel_pred - 1, rel_obs - 1, 1)[0]),
               "rms_pred": float(np.std(rel_pred)),
               "rms_obs_minus_shot": float(np.sqrt(max(np.var(rel_obs) - shot, 0.0))),
               "var_explained": float(1 - np.var(rel_obs - rel_pred) / np.var(rel_obs)),
               "pixel_correlation_dust_error": float(np.corrcoef(rel_obs, rel_dust)[0, 1]),
               "slope_obs_on_pred_dust_error": float(np.polyfit(rel_dust - 1, rel_obs - 1, 1)[0]), "trends": {}}
        for ax, (name, sp_all) in zip(axes.flat, sps.items()):
            sp = sp_all[sel]
            edges = np.percentile(sp, np.linspace(1, 99, 11))
            idx = np.digitize(sp, edges) - 1
            cen, mo, eo, mp, zp, md = [], [], [], [], [], []
            for b in range(10):
                s_ = idx == b
                md.append(rel_dust[s_].mean())
                cen.append(sp[s_].mean())
                mo.append(rel_obs[s_].mean())
                eo.append(rel_obs[s_].std() / math.sqrt(s_.sum()))
                mp.append(rel_pred[s_].mean())
                zp.append(zmean[sel][s_].mean())
            cen, mo, eo, mp = map(np.asarray, (cen, mo, eo, mp))
            res["trends"][name] = {"sp": cen.tolist(), "obs": mo.tolist(), "obs_err": eo.tolist(), "pred": mp.tolist(),
                                   "pred_dust_error": md, "chi2_10bins_dust_error": float(np.sum(((mo - np.asarray(md)) / eo) ** 2)),
                                   "mean_z_pred": zp, "range_obs": float(mo.max() - mo.min()),
                                   "range_pred": float(mp.max() - mp.min()),
                                   "chi2_10bins": float(np.sum(((mo - mp) / eo) ** 2))}
            c = "C0" if rname == "DECaLS" else "C1"
            mk = "o" if rname == "DECaLS" else "s"
            ax.errorbar(cen, mo, eo, fmt=mk, ms=4, color=c, mfc="none" if rname == "DES" else c,
                        label=f"DESI DR9 ELG targets, {rname}")
            ax.plot(cen, mp, "-", color=c, label=f"narcissus, exact dust map ({rname})")
            ax.plot(cen, md, ":", color=c, label=f"narcissus, sky CSFD, dereddened SFD ({rname})")
            ax.axhline(1, color="k", lw=0.5)
            ax.set_xlabel(name)
            ax.set_ylabel(r"$n / \bar n$")
        out["regions"][rname] = res
    ax = axes.flat[-1]
    order = np.argsort(gdepth_ext[~des])
    nz_dec = nz[~des]
    ax.plot(zc, nz_dec[order[: order.size // 10]].mean(0) / frac[~des].mean(), label="shallowest 10% in g (DECaLS)")
    ax.plot(zc, nz_dec[order[-order.size // 10:]].mean(0) / frac[~des].mean(), label="deepest 10% in g (DECaLS)")
    ax.set_xlabel("redshift $z$")
    ax.set_ylabel(r"predicted $n(z)$ / mean selected fraction")
    ax.set_ylim(0, 1.25 * ax.get_ylim()[1])
    ax.legend(fontsize=7, loc="upper left")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "selection_desi_elg_trends.png", dpi=130)
    np.savez(RESULTS / "selection_desi_elg_trend.npz", pix=pix, frac=frac, nz=nz, z_edges=z_edges, obs=density_obs,
             star_rel=star_density / (keep.sum() / pop["area"]))
    _dump("selection_desi_elg_trend.json", out)


# ---------------------------------------------------------------------------
# variable-depth: spatially varying n(z) in clustering and lensing
# ---------------------------------------------------------------------------


def _dense_windows(shells, n: int = 41) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shell windows resampled on `n` points each, as CAMB's splined source windows require."""
    out = []
    for s in shells:
        za = np.linspace(s.za[0], s.za[-1], n)
        out.append((za, np.interp(za, s.za, s.wa)))
    return out


def _shell_setup(lmax: int, zmax: float = 2.0, nshell: int = 20) -> dict:
    """Matter shells, their CAMB spectra and Born lensing geometry (Planck 2018 flat LCDM)."""
    import camb

    shells = theory.linear_windows(np.r_[0.0, 0.05, np.linspace(0.1, zmax, nshell)])
    path = SCRATCH / "data" / f"shell_cls_{len(shells)}_{zmax}_{lmax}.npy"
    if path.exists():
        cls = np.load(path)
    else:
        pars = camb.CAMBparams()
        pars.set_cosmology(H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.0)
        pars.InitPower.set_params(As=2.105e-9, ns=0.9665)
        pars.NonLinear = camb.model.NonLinear_both
        from narcissus.fields import lensing

        cls = lensing.camb_matter_shell_cls(pars, lmax, _dense_windows(shells), target="delta_tot")
        np.save(path, cls)
    from narcissus.fields import lensing

    om0 = (0.02242 + 0.11933) / 0.6766**2
    zeff = np.array([s.zeff for s in shells])
    chi, hz = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(zeff))
    w_lens = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells])

    def source_weights(nz_shell):
        return np.asarray(lensing.born_source_weights(jnp.asarray(nz_shell), jnp.asarray(zeff), jnp.asarray(w_lens),
                                                      chi, hz, om0))

    def born_at(z):
        """Born weights `(len(z), S)` of sources at redshifts `z`."""
        chi_z, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(z))
        return np.asarray(lensing.born_weights(chi_z, jnp.asarray(zeff), jnp.asarray(w_lens), chi, hz, om0))

    return dict(shells=shells, cls=cls, source_weights=source_weights, born_at=born_at)


def _upgrade_rows(values: np.ndarray, nside_in: int, pix_in: np.ndarray, nside_out: int) -> np.ndarray:
    """Per-pixel rows on a coarse footprint, repeated onto every child pixel at `nside_out`."""
    full = np.zeros((12 * nside_in**2,) + values.shape[1:])
    full[pix_in] = values
    parent = hp.nest2ring(nside_in, hp.ring2nest(nside_out, np.arange(12 * nside_out**2)) // (nside_out // nside_in) ** 2)
    return full[parent]


def variable_depth() -> None:
    plt = _plt()
    nside, lmax = 256, 512
    lmax_sim = 3 * nside - 1
    setup = _shell_setup(lmax_sim)
    shells, cls = setup["shells"], setup["cls"]
    nshell = len(shells)
    tr = np.load(RESULTS / "selection_desi_elg_trend.npz")
    z_edges = tr["z_edges"]
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    pop = population()
    fib = _fiber_fraction(pop["hlr"])
    gal = (pop["mag"][:, 0] - 2.5 * np.log10(fib) < 25.0) & ~pop["star"]
    nz_parent = np.histogram(pop["z"][gal], z_edges)[0] / gal.sum() / np.diff(z_edges)

    geo = dr9_south(nside)
    mask = geo["mask"] * (_upgrade_rows(np.ones(tr["pix"].size), 128, tr["pix"], nside) > 0)
    nz = _upgrade_rows(tr["nz"], 128, tr["pix"], nside) * mask[:, None]
    nz_mean = np.sum(nz * mask[:, None], 0) / np.sum(mask)
    frac = nz @ np.diff(z_edges)
    star_rel = _upgrade_rows(tr["star_rel"], 128, tr["pix"], nside) * mask
    vis_var = np.asarray(selection.shell_visibility(nz, nz_parent, z_edges, shells)) * mask
    nz_iso = frac[:, None] * nz_mean[None] / (nz_mean @ np.diff(z_edges))
    vis_iso = np.asarray(selection.shell_visibility(nz_iso, nz_parent, z_edges, shells)) * mask
    restricted = [clustering.restrict_nz(zc, nz_parent, s) for s in shells]
    f_s = np.array([np.trapezoid(n, z) for z, n in restricted])
    f_s /= f_s.sum()

    # Lensing sources: the same selection model run as a source sample (S/N > 10 in DR9 r band).
    src = np.load(RESULTS / "selection_sources_nz.npz")
    nz_src = _upgrade_rows(src["nz"], 128, src["pix"], nside) * mask[:, None]
    kmat = selection._shell_bin_matrix(z_edges, shells)
    q_var = setup["source_weights"](nz_src @ kmat.T + 1e-30)
    q_iso = np.broadcast_to(setup["source_weights"](np.sum(nz_src * mask[:, None], 0) @ kmat.T), q_var.shape)
    wsrc = mask * (nz_src @ np.diff(z_edges))
    wsrc = wsrc / np.mean(wsrc[mask > 0])

    lens = {k: selection.overdensity_weights(jnp.asarray(v), jnp.asarray(mask), shell_fractions=jnp.asarray(f_s),
                                             additive=jnp.asarray(star_rel))
            for k, v in [("var", vis_var), ("iso", vis_iso)]}
    kap = {"var": wsrc[None] * q_var.T, "iso": wsrc[None] * q_iso.T}
    cl_in = jnp.asarray(cls)
    pred = {}
    t0 = time.time()
    for k in ("var", "iso"):
        w_l, c_l = lens[k]
        pred[f"gg_{k}"] = np.asarray(selection.expected_cls(cl_in, w_l, lmax=lmax, offset_a=c_l, nthreads=NTHREADS))
        pred[f"gk_{k}"] = np.asarray(selection.expected_cls(cl_in, w_l, jnp.asarray(kap[k]), lmax=lmax, nthreads=NTHREADS))
        pred[f"kk_{k}"] = np.asarray(selection.expected_cls(cl_in, jnp.asarray(kap[k]), lmax=lmax, nthreads=NTHREADS))
    t_pred = (time.time() - t0) / 6

    npix = mask.size
    lam_rel = np.tensordot(f_s, vis_var, axes=(0, 0)) + star_rel
    ngal = 0.6 / (np.sum(mask * lam_rel) / np.sum(mask))  # parent density giving 0.6 selected galaxies per arcmin^2
    lam = mask * lam_rel * ngal * clustering.ARCMIN2_SPHERE / npix
    shot = (4 * np.pi / npix) ** 2 / (4 * np.pi) * np.sum(lam) / (np.sum(lam) / np.sum(mask)) ** 2

    n_sims = int(os.environ.get("N_SIMS", "40"))
    n_real = 2 * sht.nalm(lmax_sim) - lmax_sim - 1
    sims = {"gg": [], "gk": [], "kk": []}
    t0 = time.time()
    for i in range(n_sims):
        key = jax.random.key(500 + i)
        kd, ks = jax.random.split(key)
        lat = jax.random.normal(kd, (nshell, n_real))
        deltas = np.asarray(lognormal.lognormal_shells(cl_in, lat, nside, nthreads=NTHREADS))
        cat = clustering.sample_galaxies(deltas, shells, zc, nz_parent, ngal, ks,
                                       visibility=vis_var, bias=1.0)
        rs, ds, _ = clustering.sample_uniform_randoms(ngal, jax.random.fold_in(ks, 1), visibility=star_rel)
        counts = np.bincount(selection._pixel_index(nside, np.r_[cat.ra, rs], np.r_[cat.dec, ds]),
                             minlength=npix).astype(float)
        dg = mask * (counts / (np.sum(counts * mask) / np.sum(mask)) - 1.0)
        kappa = np.sum(kap["var"] * deltas, axis=0)
        sims["gg"].append(hp.anafast(dg, lmax=lmax, iter=3))
        sims["gk"].append(hp.anafast(dg, kappa, lmax=lmax, iter=3))
        sims["kk"].append(hp.anafast(kappa, lmax=lmax, iter=3))
    t_sims = (time.time() - t0) / n_sims

    bins = np.unique(np.geomspace(2, lmax + 1, 21).astype(int))
    lb = 0.5 * (bins[:-1] + bins[1:])

    def binned(x):
        return np.array([x[a:b].mean() for a, b in zip(bins[:-1], bins[1:])])

    out = {"n_sims": n_sims, "nside": nside, "lmax": lmax, "time_expected_cls_s": t_pred, "time_per_sim_s": t_sims,
           "mean_z_selected_range": [float(x) for x in np.percentile((nz[mask > 0] @ (zc * np.diff(z_edges)))
                                                                     / frac[mask > 0], [5, 95])],
           "star_fraction_mean": float(np.sum(mask * star_rel) / np.sum(mask * lam_rel)),
           "spectra": {}}
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for j, (name, label) in enumerate([("gg", "lens auto"), ("gk", "lens x convergence"), ("kk", "convergence auto")]):
        s = np.asarray(sims[name])
        mean, err = s.mean(0), s.std(0) / math.sqrt(n_sims)
        model = pred[f"{name}_var"] + (shot if name == "gg" else 0.0)
        iso = pred[f"{name}_iso"] + (shot if name == "gg" else 0.0)
        mb, eb, tb, ib = binned(mean), np.sqrt(binned(err**2) / np.diff(bins)), binned(model), binned(iso)
        sl = slice(2, lmax + 1)
        out["spectra"][name] = {
            "chi2_per_ell": float(np.mean(((mean - model)[sl] / err[sl]) ** 2)),
            "binned_ratio_mocks_over_expected": (mb / tb).tolist(),
            "binned_err": (eb / tb).tolist(),
            "variable_nz_effect_binned": (tb / ib - 1).tolist(),
            "max_abs_variable_nz_effect": float(np.max(np.abs(tb / ib - 1))),
            "ell": lb.tolist(),
        }
        ax, axr = axes[0, j], axes[1, j]
        ax.errorbar(lb, mb, eb, fmt="o", ms=3, label=f"{n_sims} narcissus shell mocks")
        ax.loglog(lb, tb, label="expected, varying $n(z)$")
        ax.loglog(lb, ib, ls="--", label="expected, mean $n(z)$")
        ax.set_title(label)
        ax.set_ylabel(r"pseudo-$C_\ell$")
        axr.axhline(0, color="k", lw=0.5)
        axr.errorbar(lb, mb / tb - 1, eb / tb, fmt="o", ms=3, label="mocks / expected - 1")
        axr.plot(lb, ib / tb - 1, ls="--", color="C2", label="mean $n(z)$ / varying - 1")
        axr.set_xscale("log")
        axr.set_ylim(-0.1, 0.1)
        axr.set_xlabel(r"multipole $\ell$")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_variable_depth.png", dpi=130)
    _dump("selection_variable_depth.json", out)


def sources_nz() -> None:
    """Selected n(z) per pixel of a source-like sample: S/N > 10 in DR9 r, r < 23.5, resolved."""
    nside = 128
    geo = dr9_south(nside)
    pix = np.flatnonzero(geo["mask"] > 0)
    pop = population()
    keep = (pop["mag"][:, 1] < 25.0) & ~pop["star"]
    z_edges = np.linspace(0.0, 2.0, 41)

    def cut(measured):
        flux, flux_err = measured["flux"], measured["flux_err"]
        snr = flux[..., 1] / flux_err[..., 1]
        return ((snr > 10.0) & (flux[..., 1] > 10 ** (-0.4 * (23.5 - 22.5))) & (measured["resolution"] > 0.3)).astype(flux.dtype)

    truth = {"mag": jnp.asarray(pop["mag"][keep]), "size": jnp.asarray(noise_radius_factor(dr9_south(256)) * pop["hlr"][keep])}
    lat_src = jax.random.normal(jax.random.key(1), (4, *truth["mag"].shape))
    frac, nz = selection.selection_function(
        cut, truth, jnp.asarray(pop["z"][keep]), lat_src, z_edges=jnp.asarray(z_edges),
        conditions=dr9_conditions(geo, pix), batch_size=8,
    )
    np.savez(RESULTS / "selection_sources_nz.npz", pix=pix, frac=np.asarray(frac), nz=np.asarray(nz), z_edges=z_edges)


# ---------------------------------------------------------------------------
# randoms: uniform, truth and organised randoms through TreeCorr
# ---------------------------------------------------------------------------


def randoms() -> None:
    import treecorr

    plt = _plt()
    nside = 256
    geo = dr9_south(nside)
    mask = geo["mask"]
    t, _ = dr9_templates(geo)
    a = np.array([-0.04, -0.03, 0.03, 0.02, 0.03, -0.02, -0.01, -0.01])
    sel = np.asarray(selection.template_selection(t, a)) * mask
    cl = _galaxy_cl(3 * nside - 1)
    ngal, nrand = 0.05, 0.15
    cfg = dict(min_sep=0.05, max_sep=5.0, nbins=16, sep_units="deg", bin_slop=0.05, num_threads=NTHREADS)
    n_mocks = int(os.environ.get("N_SIMS", "4"))
    res = {k: [] for k in ["clean", "uniform", "truth", "organised", "organised_coarse"]}
    t_org = 0.0
    for i in range(n_mocks):
        key = jax.random.key(900 + i)
        kd, kc, kr = jax.random.split(key, 3)
        np.random.seed(900 + i)
        delta = hp.synfast(cl, nside, pixwin=False)
        ra0, dec0 = _sample_map(delta, ngal, kc, mask)
        ra1, dec1 = _sample_map(delta, ngal, kc, sel)
        counts = np.bincount(selection._pixel_index(nside, ra1, dec1), minlength=mask.size)
        t0 = time.time()
        org = selection.organised_visibility(counts, t, mask, n_groups=100, key=kr)
        org_coarse = selection.organised_visibility(counts, t, mask, n_groups=10, key=kr)
        t_org += time.time() - t0
        rands = {
            "uniform": selection.sample_randoms(nrand, kr, visibility=mask),
            "truth": selection.sample_randoms(nrand, kr, visibility=sel),
            "organised": selection.sample_randoms(nrand, kr, visibility=org),
            "organised_coarse": selection.sample_randoms(nrand, kr, visibility=org_coarse),
        }

        def ls(ra, dec, rr):
            d = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg")
            r = treecorr.Catalog(ra=rr[0], dec=rr[1], ra_units="deg", dec_units="deg")
            dd, dr, rrc = (treecorr.NNCorrelation(**cfg) for _ in range(3))
            dd.process(d)
            dr.process(d, r)
            rrc.process(r)
            return dd.calculateXi(rr=rrc, dr=dr)[0], np.exp(dd.meanlogr)

        res["clean"].append(ls(ra0, dec0, rands["uniform"])[0])
        for k, rr in rands.items():
            xi, theta = ls(ra1, dec1, rr)
            res[k].append(xi)
        print(f"mock {i} done", flush=True)
    clean = np.asarray(res["clean"])
    out = {"n_mocks": n_mocks, "theta_deg": theta.tolist(), "time_organised_visibility_s": t_org / n_mocks / 2,
           "w_clean_mean": clean.mean(0).tolist(), "methods": {}}
    labels = {"uniform": "uniform randoms", "truth": "truth randoms (forward-model selection)",
              "organised": "organised randoms, 100 groups", "organised_coarse": "organised randoms, 10 groups"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(theta, clean.mean(0), "k-", label="clean mock, uniform randoms")
    for i, k in enumerate(["uniform", "truth", "organised", "organised_coarse"]):
        d = np.asarray(res[k]) - clean
        out["methods"][k] = {"mean_diff": d.mean(0).tolist(), "err_diff": (d.std(0) / math.sqrt(n_mocks)).tolist(),
                             "mean_frac_bias_theta_gt_0p5": float(np.mean((d.mean(0) / clean.mean(0))[theta > 0.5])),
                             "mean_frac_bias_theta_lt_0p5": float(np.mean((d.mean(0) / clean.mean(0))[theta < 0.5]))}
        axes[0].plot(theta, np.asarray(res[k]).mean(0), "o-", ms=3, color=f"C{i}", label=f"contaminated, {labels[k]}")
        if k != "uniform":
            axes[1].errorbar(theta, d.mean(0) / clean.mean(0), d.std(0) / math.sqrt(n_mocks) / clean.mean(0),
                             fmt="o-", ms=3, color=f"C{i}", label=labels[k])
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$w(\theta)$")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xscale("log")
    axes[1].set_ylabel(r"$(w - w_{\rm clean}) / w_{\rm clean}$")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel(r"separation $\theta$ [deg]")
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_randoms.png", dpi=130)
    _dump("selection_randoms.json", out)


# ---------------------------------------------------------------------------
# cardiac: variable-n(z) clustering bias against CARDiAC (Baleato Lizancos & White 2023)
# ---------------------------------------------------------------------------


class _LinearInterp2d:
    """SciPy's removed linear `interp2d`: `z[j, i]` at `(x[i], y[j])`, evaluated on sorted query grids."""

    def __init__(self, x, y, z, kind="linear", bounds_error=False, fill_value=0.0):
        from scipy.interpolate import RegularGridInterpolator

        self.f = RegularGridInterpolator((np.asarray(y), np.asarray(x)), np.asarray(z), bounds_error=False,
                                         fill_value=fill_value)

    def __call__(self, xnew, ynew):
        yy, xx = np.meshgrid(np.sort(np.atleast_1d(ynew)), np.sort(np.atleast_1d(xnew)), indexing="ij")
        return self.f((yy, xx))


def _cardiac_import():
    """Import CARDiAC under SciPy 1.18 and NumPy 2.5 (no `quadrature`, no `ndimage.filters`, no Numba)."""
    import scipy.integrate
    import scipy.interpolate
    import scipy.ndimage

    def quadrature(func, a, b, args=(), tol=None, rtol=None, maxiter=50, vec_func=True, miniter=1):
        x, w = np.polynomial.legendre.leggauss(max(int(miniter), 64))
        xs = 0.5 * (b - a) * x + 0.5 * (b + a)
        return 0.5 * (b - a) * np.sum(w * func(xs, *args)), 0.0

    scipy.integrate.quadrature = quadrature

    scipy.interpolate.interp2d = _LinearInterp2d
    sys.modules.setdefault("scipy.ndimage.filters", scipy.ndimage)
    # Numba (used only for the cosmic-shear kernels) does not support NumPy 2.5; run those kernels as Python.
    numba_stub = types.ModuleType("numba")
    numba_stub.jit = lambda *args, **kwargs: (lambda f: f)
    sys.modules.setdefault("numba", numba_stub)
    from cardiac import fields, spectrum, templates

    return fields, spectrum, templates


def cardiac() -> None:
    plt = _plt()
    fields, spectrum, templates = _cardiac_import()
    nside, lmax = 128, 256
    sigma_z, z_mean, bias, shift_rms = 0.06, 0.59, 1.6, 0.01
    np.random.seed(7)
    tmpl = templates.MockTemplate(shift_rms, nside, -2, 100, mask=np.ones(12 * nside**2))
    grid = fields.grid(nside, 2**8, z_max_int=z_mean + 10 * sigma_z)
    gal = fields.GalDelta(grid, sigma_z, z_mean, bias, template_zmean_shifts=tmpl)
    ells = np.unique(np.geomspace(50, lmax, 10).astype(int))
    t0 = time.time()
    spec = spectrum.Spec(gal, gbias_mode="linear")
    spec.get_contributions(ells=ells, num_processes=1, miniter=256)
    t_cardiac = time.time() - t0
    d_cardiac = (np.asarray(spec.conv_bias) + np.asarray(spec.additive_bias)) / np.asarray(spec.unbiased_cls)

    # The same per-pixel selection function phi(chi | p), binned in redshift.
    chi, zc_chi = grid.chi_array, grid.z_array[0]
    z_edges = np.linspace(0.18, 1.0, 165)
    jbin = np.digitize(zc_chi, z_edges) - 1
    ok = (jbin >= 0) & (jbin < z_edges.size - 1)
    dchi = np.gradient(chi)
    binmat = np.zeros((chi.size, z_edges.size - 1))
    binmat[np.flatnonzero(ok), jbin[ok]] = dchi[ok]
    nz = (gal.delta_p_maps + gal.p_fid_array) @ binmat / np.diff(z_edges)
    nz_parent = gal.p_fid_array @ binmat / np.diff(z_edges)
    zmid = 0.5 * (z_edges[1:] + z_edges[:-1])

    shells = theory.linear_windows(np.arange(0.18, 1.0001, 0.02))
    path = SCRATCH / "data" / f"cardiac_shell_cls_{len(shells)}.npy"
    if path.exists():
        cls = np.load(path)
    else:
        import camb
        from narcissus.fields import lensing

        pars = camb.CAMBparams()
        pars.set_cosmology(H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.0)
        pars.InitPower.set_params(As=2.105e-9, ns=0.9665)
        pars.NonLinear = camb.model.NonLinear_both
        cls = lensing.camb_matter_shell_cls(pars, 3 * nside - 1, _dense_windows(shells), target="delta_tot")
        np.save(path, cls)
    restricted = [clustering.restrict_nz(zmid, nz_parent, s) for s in shells]
    f_s = np.array([np.trapezoid(n, z) for z, n in restricted])
    f_s /= f_s.sum()
    mask = np.ones(12 * nside**2)
    t0 = time.time()
    out_cl = {}
    for name, nzp in [("var", nz), ("iso", np.broadcast_to(nz_parent, nz.shape))]:
        vis = selection.shell_visibility(jnp.asarray(nzp), jnp.asarray(nz_parent), z_edges, shells)
        w, c = selection.overdensity_weights(vis, jnp.asarray(mask), shell_fractions=jnp.asarray(f_s),
                                             bias=jnp.full(len(shells), bias))
        out_cl[name] = np.asarray(selection.expected_cls(jnp.asarray(cls), w, lmax=lmax, offset_a=c, nthreads=NTHREADS))
    t_ours = (time.time() - t0) / 2
    d_ours = out_cl["var"][ells] / out_cl["iso"][ells] - 1

    res = {"nside": nside, "ells": ells.tolist(), "shift_rms": shift_rms, "sigma_z": sigma_z, "z_mean": z_mean,
           "cardiac_delta_over_c": d_cardiac.tolist(), "narcissus_delta_over_c": d_ours.tolist(),
           "cardiac_unbiased_over_narcissus_iso": (np.asarray(spec.unbiased_cls) / out_cl["iso"][ells]).tolist(),
           "time_cardiac_s": t_cardiac, "time_narcissus_s": t_ours, "n_shells": len(shells)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ells, 100 * d_cardiac, "o-", label="CARDiAC (Limber, mode coupling + additive)")
    axes[0].plot(ells, 100 * d_ours, "s--", label=f"narcissus expected_cls ({len(shells)} shells, exact coupling)")
    axes[0].set_xlabel(r"multipole $\ell$")
    axes[0].set_ylabel(r"$\Delta C_\ell / C_\ell$ [%]")
    axes[0].set_title(rf"mean-redshift shifts, rms {shift_rms}, $\sigma_z$ = {sigma_z}")
    axes[0].legend(fontsize=8)
    axes[1].plot(ells, np.asarray(spec.unbiased_cls) / out_cl["iso"][ells], "o-")
    axes[1].set_xlabel(r"multipole $\ell$")
    axes[1].set_ylabel("CARDiAC / narcissus, mean $n(z)$ spectrum")
    for ax in axes:
        ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_vs_cardiac.png", dpi=130)
    _dump("selection_vs_cardiac.json", res)


# ---------------------------------------------------------------------------
# shear: spin-2 pseudo-spectra of a variable-depth source sample
# ---------------------------------------------------------------------------


def shear() -> None:
    """Shear EE/BB and lens-shear cross pseudo-spectra under varying source n(z), against NaMaster and shell mocks.

    Sources are drawn as unclustered randoms with redshifts from the per-pixel
    n(z) of the S/N > 10 DR9 sample; each carries the shear of every matter
    shell weighted by its own Born weights; the pixel sum of their shears is the
    observed field. Its expectation is `sum_s lambda_p qbar_s(p) gamma_s(p)`.
    """
    import pymaster as nmt
    from narcissus.fields import lensing

    plt = _plt()
    nside, lmax = int(os.environ.get("SHEAR_NSIDE", "256")), 512
    lmax_sim = 3 * nside - 1
    npix = 12 * nside**2
    setup = _shell_setup(lmax_sim)
    shells, cls = setup["shells"], setup["cls"]
    nshell = len(shells)
    fl = np.asarray(lensing.kappa_to_shear_factor(lmax_sim))
    cls_ee, cls_ge = cls * fl**2, cls * fl

    # Lenses: the DESI-ELG selection with varying n(z) and stars, as in `variable-depth`.
    tr = np.load(RESULTS / "selection_desi_elg_trend.npz")
    z_edges = tr["z_edges"]
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    pop = population()
    fib = _fiber_fraction(pop["hlr"])
    gal = (pop["mag"][:, 0] - 2.5 * np.log10(fib) < 25.0) & ~pop["star"]
    nz_parent = np.histogram(pop["z"][gal], z_edges)[0] / gal.sum() / np.diff(z_edges)
    geo = dr9_south(nside)
    mask = geo["mask"] * (_upgrade_rows(np.ones(tr["pix"].size), 128, tr["pix"], nside) > 0)
    nz_lens = _upgrade_rows(tr["nz"], 128, tr["pix"], nside) * mask[:, None]
    star_rel = _upgrade_rows(tr["star_rel"], 128, tr["pix"], nside) * mask
    vis = np.asarray(selection.shell_visibility(nz_lens, nz_parent, z_edges, shells)) * mask
    f_s = np.array([np.trapezoid(n, z) for z, n in (clustering.restrict_nz(zc, nz_parent, s) for s in shells)])
    f_s /= f_s.sum()
    w_lens, c_lens = selection.overdensity_weights(jnp.asarray(vis), jnp.asarray(mask), shell_fractions=jnp.asarray(f_s),
                                                   additive=jnp.asarray(star_rel))
    ngal_lens = 0.6 / (np.sum(mask * (f_s @ vis + star_rel)) / np.sum(mask))

    # Sources: per-pixel n(z); Born weights averaged within each redshift bin.
    src = np.load(RESULTS / "selection_sources_nz.npz")
    nz_src = _upgrade_rows(src["nz"], 128, src["pix"], nside) * mask[:, None]
    frac_src = nz_src @ np.diff(z_edges)
    sub = z_edges[:-1, None] + np.diff(z_edges)[:, None] * (np.arange(16) + 0.5)[None] / 16
    qbin = setup["born_at"](sub.ravel()).reshape(sub.shape + (nshell,)).mean(1)  # (Z, S)
    ngal_src = 0.3  # arcmin^-2 where frac_src = 1
    lam = ngal_src * clustering.ARCMIN2_SPHERE / npix
    w_src = (lam * (nz_src * np.diff(z_edges)) @ qbin).T  # (S, npix)
    ztab = np.linspace(0.0, 2.0, 2001)
    qtab = setup["born_at"](ztab)

    t0 = time.time()
    exp_ee = np.asarray(selection.expected_cls(jnp.asarray(cls_ee), jnp.asarray(w_src), lmax=lmax, spins=(2, 2),
                                               nthreads=NTHREADS))
    exp_ge = np.asarray(selection.expected_cls(jnp.asarray(cls_ge), w_lens, jnp.asarray(w_src), lmax=lmax,
                                               spins=(0, 2), nthreads=NTHREADS))
    t_exp = time.time() - t0
    mean_q = np.full_like(w_src, 0.0)
    pix_in = mask > 0
    q_mean_nz = (np.sum(nz_src[pix_in] * np.diff(z_edges), 0) @ qbin) / np.sum(frac_src[pix_in])
    mean_q[:, pix_in] = lam * frac_src[pix_in][None] * q_mean_nz[:, None]
    iso_ee = np.asarray(selection.expected_cls(jnp.asarray(cls_ee), jnp.asarray(mean_q), lmax=lmax, spins=(2, 2),
                                               nthreads=NTHREADS))
    iso_ge = np.asarray(selection.expected_cls(jnp.asarray(cls_ge), w_lens, jnp.asarray(mean_q), lmax=lmax,
                                               spins=(0, 2), nthreads=NTHREADS))

    # NaMaster spin-2 and spin-0 x spin-2 coupling for one pair of shell windows.
    s1, s2 = 9, 14
    one_ee = np.asarray(selection.expected_cls(jnp.asarray(cls_ee[[s1]][:, [s2]]), jnp.asarray(w_src[[s1]]),
                                               jnp.asarray(w_src[[s2]]), lmax=lmax, spins=(2, 2), nthreads=NTHREADS))
    one_ge = np.asarray(selection.expected_cls(jnp.asarray(cls_ge[[s1]][:, [s2]]), w_lens[s1:s1 + 1],
                                               jnp.asarray(w_src[[s2]]), lmax=lmax, spins=(0, 2), nthreads=NTHREADS))
    b1 = nmt.NmtBin.from_nside_linear(nside, 1)
    f2a = nmt.NmtField(w_src[s1], None, spin=2, lmax=lmax_sim, lmax_mask=lmax_sim)
    f2b = nmt.NmtField(w_src[s2], None, spin=2, lmax=lmax_sim, lmax_mask=lmax_sim)
    f0 = nmt.NmtField(np.asarray(w_lens[s1]), None, spin=0, lmax=lmax_sim, lmax_mask=lmax_sim)
    t0 = time.time()
    c22 = nmt.NmtWorkspace.from_fields(f2a, f2b, b1).couple_cell([cls_ee[s1, s2], 0 * fl, 0 * fl, 0 * fl])
    c02 = nmt.NmtWorkspace.from_fields(f0, f2b, b1).couple_cell([cls_ge[s1, s2], 0 * fl])
    t_nmt = time.time() - t0
    sl = slice(2, lmax + 1)
    nmt_diff = {"EE": float(np.max(np.abs(one_ee[0, sl] / c22[0, sl] - 1))),
                "BB": float(np.max(np.abs(one_ee[1, sl] - c22[3, sl])) / np.max(np.abs(c22[3, sl]))),
                "gE": float(np.max(np.abs(one_ge[sl] / c02[0, sl] - 1)))}
    print("NaMaster comparison", nmt_diff, flush=True)

    n_sims = int(os.environ.get("N_SIMS", "20"))
    n_real = 2 * sht.nalm(lmax_sim) - lmax_sim - 1
    meas = {"ee": [], "bb": [], "ge": [], "gb": [], "noise_ee": [], "noise_bb": []}
    t0 = time.time()
    for i in range(n_sims):
        key = jax.random.key(700 + i)
        kd, kl, ks, kr = jax.random.split(key, 4)
        deltas = np.asarray(lognormal.lognormal_shells(jnp.asarray(cls), jax.random.normal(kd, (nshell, n_real)),
                                                       nside, nthreads=NTHREADS))
        gamma = np.stack([np.asarray(lensing.kappa_to_shear(jnp.asarray(d), lmax=lmax_sim, nthreads=NTHREADS))
                          for d in deltas])  # (S, 2, npix)
        cat = clustering.sample_galaxies(deltas, shells, zc, nz_parent, ngal_lens, kl, visibility=vis)
        rs, ds, _ = clustering.sample_uniform_randoms(ngal_lens, jax.random.fold_in(kl, 1), visibility=star_rel)
        counts = np.bincount(selection._pixel_index(nside, np.r_[cat.ra, rs], np.r_[cat.dec, ds]), minlength=npix)
        dg = mask * (counts / (np.sum(counts * mask) / np.sum(mask)) - 1.0)
        ra, dec, zs = selection.sample_randoms(ngal_src, ks, visibility=frac_src, nz=nz_src, z_edges=z_edges)
        ip = selection._pixel_index(nside, ra, dec)
        g = np.zeros((2, npix))
        gn = np.zeros((2, npix))
        phase = np.asarray(jax.random.uniform(kr, (ra.size,), maxval=2 * np.pi))
        for a in range(0, ra.size, 2_000_000):
            sl_ = slice(a, a + 2_000_000)
            q = np.stack([np.interp(zs[sl_], ztab, qtab[:, k]) for k in range(nshell)])  # (S, n)
            g1 = np.einsum("sn,sn->n", q, gamma[:, 0, ip[sl_]])
            g2 = np.einsum("sn,sn->n", q, gamma[:, 1, ip[sl_]])
            c, s_ = np.cos(phase[sl_]), np.sin(phase[sl_])
            for comp, val in enumerate((g1, g2)):
                g[comp] += np.bincount(ip[sl_], weights=val, minlength=npix)
            gn[0] += np.bincount(ip[sl_], weights=c * g1 - s_ * g2, minlength=npix)
            gn[1] += np.bincount(ip[sl_], weights=s_ * g1 + c * g2, minlength=npix)
        cl = hp.anafast([dg, g[0], g[1]], lmax=lmax, iter=3, pol=True)
        cln = hp.anafast([dg, gn[0], gn[1]], lmax=lmax, iter=3, pol=True)
        meas["ee"].append(cl[1]), meas["bb"].append(cl[2]), meas["ge"].append(cl[3]), meas["gb"].append(cl[5])
        meas["noise_ee"].append(cln[1]), meas["noise_bb"].append(cln[2])
        print(f"sim {i}: {ra.size} sources", flush=True)
    t_sim = (time.time() - t0) / n_sims
    m = {k: np.asarray(v) for k, v in meas.items()}
    tag = "" if nside == 256 else f"_nside{nside}"
    np.savez(RESULTS / f"selection_shear_mocks{tag}.npz", exp_ee=exp_ee, exp_ge=exp_ge, iso_ee=iso_ee, iso_ge=iso_ge, **m)
    noise = 0.5 * (m["noise_ee"].mean(0) + m["noise_bb"].mean(0))

    bins = np.unique(np.geomspace(2, lmax + 1, 21).astype(int))
    lb = 0.5 * (bins[:-1] + bins[1:])

    def binned(x):
        return np.array([x[a:b].mean() for a, b in zip(bins[:-1], bins[1:])])

    out = {"n_sims": n_sims, "nside": nside, "lmax": lmax, "time_expected_cls_s": t_exp, "time_namaster_one_pair_s": t_nmt,
           "time_per_sim_s": t_sim, "namaster_one_pair_max_rel_diff": nmt_diff, "spectra": {}}
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for j, (name, model, iso, label) in enumerate([
        ("ee", exp_ee[0] + noise, iso_ee[0] + noise, "shear EE"),
        ("bb", exp_ee[1] + noise, iso_ee[1] + noise, "shear BB (E-to-B leakage)"),
        ("ge", exp_ge, iso_ge, "lens density x shear E"),
    ]):
        x = m[name]
        mean, err = x.mean(0), x.std(0) / math.sqrt(n_sims)
        sl2 = slice(2, lmax + 1)
        mb, eb, tb, ib = binned(mean), np.sqrt(binned(err**2) / np.diff(bins)), binned(model), binned(iso)
        out["spectra"][name] = {"chi2_per_ell": float(np.mean(((mean - model)[sl2] / err[sl2]) ** 2)),
                                "ell": lb.tolist(), "binned_mocks": mb.tolist(), "binned_err": eb.tolist(),
                                "binned_expected": tb.tolist(), "binned_mean_nz": ib.tolist()}
        ax, axr = axes[0, j], axes[1, j]
        sign = -1.0 if name == "ge" else 1.0
        ax.errorbar(lb, sign * mb, eb, fmt="o", ms=3, label=f"{n_sims} shell mocks, shear at source positions")
        ax.loglog(lb, sign * tb, label="expected, varying source $n(z)$")
        ax.loglog(lb, sign * ib, ls="--", label="expected, mean source $n(z)$")
        if name != "ge":
            ax.loglog(lb, binned(noise + 0 * mean), ls=":", color="0.5", label="noise (randomised orientations)")
        ax.set_title(label + (" (sign flipped)" if name == "ge" else ""))
        ax.set_ylabel(r"pseudo-$C_\ell$")
        axr.axhline(0, color="k", lw=0.5)
        ref = np.abs(tb if name != "bb" else binned(exp_ee[0] + noise))
        axr.errorbar(lb, (mb - tb) / ref, eb / ref, fmt="o", ms=3)
        axr.plot(lb, (ib - tb) / ref, ls="--", color="C2")
        axr.set_xscale("log")
        axr.set_ylim(-0.1, 0.1)
        axr.set_xlabel(r"multipole $\ell$")
        axr.set_ylabel("(x - expected) / " + ("expected" if name != "bb" else "EE"))
    gb = m["gb"]
    out["spectra"]["gb_mean_over_err"] = float(np.mean(gb.mean(0)[2:] / (gb.std(0)[2:] / math.sqrt(n_sims))))
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / f"selection_shear{tag}.png", dpi=130)
    _dump(f"selection_shear{tag}.json", out)


def main() -> None:
    p = argparse.ArgumentParser()
    commands = {"stage": stage, "closed-form": closed_form, "trend": trend, "sources-nz": sources_nz,
                "variable-depth": variable_depth, "randoms": randoms, "cardiac": cardiac, "shear": shear}
    p.add_argument("command", choices=list(commands))
    commands[p.parse_args().command]()


if __name__ == "__main__":
    main()
