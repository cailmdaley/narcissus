"""Tune and validate narcissus.galaxies.population against UNIONS DR6 photometry and its spectroscopic subsample.

Stages (``--part``):
  - prep   : extract a compact UNIONS DR6 table (five-band GAaP photometry, errors,
             FLUX_RADIUS, morphology) for every five-band detection with 17 < r < 25,
             and cross-match the clean spectroscopic redshifts within 1 arcsec.
  - noise  : fit the photometric noise and measured-radius model to the catalogue's
             own flux errors and stellar locus.
  - tune   : fit the galaxy, star and spectroscopic-selection parameters by gradient
             descent on importance-weighted expected histograms.
  - plots  : figures and ``validation/results/population_validation.json``.
  - all    : every stage in order.

Data are read from ``$SCRATCH/unions-nz/staged`` (see docs/validation/unions-photometry.md);
intermediate products go to ``$SCRATCH/narcissus-campaign/population/work``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "validation" / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/cdaley"))
STAGED = SCRATCH / "unions-nz" / "staged"
WORK = SCRATCH / "narcissus-campaign" / "population" / "work"

BANDS = ("u", "g", "r", "i", "z")
Z2_OFFSET = -0.1104888916015625
RA_MIN, RA_MAX = 202.0, 226.0
DEC_MIN, DEC_MAX = 42.0, 54.5
AREA_DEG2 = (RA_MAX - RA_MIN) * (math.sin(math.radians(DEC_MAX)) - math.sin(math.radians(DEC_MIN))) * 180.0 / math.pi
PIXEL_SCALE = 0.187  # arcsec per MegaCam pixel, the unit of FLUX_RADIUS

UNIONS_BANDS = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z")
R_BAND = 2
RADIUS_CUT = 2.2 * PIXEL_SCALE  # extended objects: FLUX_RADIUS > 2.2 pixels
MAG_RANGE = (18.0, 24.5)
SIM_AREA = 10.0  # deg^2 simulated per proposal
SIM_MAG_LIMIT = 25.5
PROGRAMME_BANDS = (2, 4, 1, 2)  # spectroscopic programmes: bright r, LRG-like z, ELG-like g, deep r

_R = np.linspace(18.0, 24.5, 27)
_GR = np.linspace(-0.5, 2.0, 51)
_UG = np.linspace(-1.0, 3.0, 41)
_RI = np.linspace(-0.5, 1.5, 41)
_IZ = np.linspace(-0.6, 1.0, 33)
_Z = np.linspace(0.0, 1.6, 41)
HISTOGRAMS = {
    "ext_r": ("ext", ("r",), (np.linspace(18.0, 24.5, 66),)),
    "ext_r_gr": ("ext", ("r", "gr"), (_R, _GR)),
    "ext_gr_ug": ("ext", ("gr", "ug"), (_GR, _UG)),
    "ext_gr_ri": ("ext", ("gr", "ri"), (_GR, _RI)),
    "ext_ri_iz": ("ext", ("ri", "iz"), (_RI, _IZ)),
    "ext_r_size": ("ext", ("r", "log_radius"), (_R, np.linspace(np.log10(RADIUS_CUT), 0.4, 31))),
    "point_r_gr": ("point", ("r", "gr"), (_R, _GR)),
    "point_gr_ug": ("point", ("gr", "ug"), (_GR, _UG)),
    "spec_z_gr": ("spec", ("z", "gr"), (_Z, _GR)),
    "spec_z_ri": ("spec", ("z", "ri"), (_Z, _RI)),
    "spec_z_r": ("spec", ("z", "r"), (_Z, _R)),
    "spec_gr_ug": ("spec", ("gr", "ug"), (_GR, _UG)),
}


def _sph2xyz(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def run_prep() -> None:
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    cols = (
        ["ALPHA_J2000", "DELTA_J2000", "MAG_AUTO", "FLUX_RADIUS", "MU_MAX", "Flag"]
        + [f"{k}_GAAP_{b}" for k in ("MAG", "FLUX", "FLUXERR", "FLAG") for b in BANDS + ("z2",)]
    )
    pf = pq.ParquetFile(STAGED / "unions_dr6_patch.parquet")
    parts: list[dict[str, np.ndarray]] = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        c = {k: t[k].to_numpy() for k in cols}
        flux = np.column_stack([c[f"FLUX_GAAP_{b}"] for b in BANDS]).astype(np.float64)
        ferr = np.column_stack([c[f"FLUXERR_GAAP_{b}"] for b in BANDS]).astype(np.float64)
        mag = np.column_stack([c[f"MAG_GAAP_{b}"] for b in BANDS]).astype(np.float64)
        flag = np.column_stack([c[f"FLAG_GAAP_{b}"] for b in BANDS])
        z_ok = np.isfinite(mag[:, 4]) & (mag[:, 4] > 0) & (mag[:, 4] < 50) & (flag[:, 4] == 0)
        z2_ok = (
            np.isfinite(c["MAG_GAAP_z2"]) & (c["MAG_GAAP_z2"] > 0) & (c["MAG_GAAP_z2"] < 50)
            & (c["FLAG_GAAP_z2"] == 0)
        )
        use_z2 = ~z_ok & z2_ok
        scale = 10.0 ** (-0.4 * Z2_OFFSET)
        mag[use_z2, 4] = c["MAG_GAAP_z2"][use_z2] + Z2_OFFSET
        flux[use_z2, 4] = c["FLUX_GAAP_z2"][use_z2] * scale
        ferr[use_z2, 4] = c["FLUXERR_GAAP_z2"][use_z2] * scale
        flag[use_z2, 4] = 0
        det5 = np.all(np.isfinite(mag) & (mag > 0) & (mag < 50) & (flag == 0), axis=1)
        ok = (
            det5
            & np.all(np.isfinite(flux) & np.isfinite(ferr) & (ferr > 0), axis=1)
            & (c["Flag"] == 0)
            & (c["FLUX_RADIUS"] > 0) & np.isfinite(c["MU_MAX"]) & np.isfinite(c["MAG_AUTO"])
            & (mag[:, 2] > 17.0) & (mag[:, 2] < 25.0)
        )
        # GAaP fluxes are in units with zero point 30 (MAG = 30 - 2.5 log10 FLUX); convert to nanomaggies.
        zp = np.nanmedian(mag[ok] + 2.5 * np.log10(np.where(flux[ok] > 0, flux[ok], np.nan)), axis=0)
        to_nmgy = 10.0 ** (-0.4 * (zp - 22.5))
        parts.append(
            {
                "ra": c["ALPHA_J2000"][ok],
                "dec": c["DELTA_J2000"][ok],
                "mag": mag[ok].astype(np.float32),
                "flux": (flux[ok] * to_nmgy).astype(np.float32),
                "flux_err": (ferr[ok] * to_nmgy).astype(np.float32),
                "flux_radius": (c["FLUX_RADIUS"][ok] * PIXEL_SCALE).astype(np.float32),
                "mu_minus_mag": (c["MU_MAX"][ok] - c["MAG_AUTO"][ok]).astype(np.float32),
                "mag_auto": c["MAG_AUTO"][ok].astype(np.float32),
                "zp": np.broadcast_to(zp.astype(np.float32), (ok.sum(), 5)),
            }
        )
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(f"five-band detections with 17 < r < 25: {len(cat['ra']):,}", flush=True)
    print(f"GAaP flux zero points per band: {np.median(cat['zp'], axis=0)}", flush=True)

    tz = pq.read_table(STAGED / "zensus_20261122_specz_patch.parquet")
    zspec = tz["zspec"].to_numpy().astype(np.float64)
    wspec = tz["wspec"].to_numpy()
    pgal = tz["prob_gal"].to_numpy()
    conf = tz["conflict_zspec"].to_numpy().astype(bool)
    refs = np.array(tz["spec_refs"].to_pylist(), dtype=object)
    good = np.isfinite(zspec) & (zspec > 0.002) & (zspec < 4.5) & (wspec >= 0.95) & ~conf & (pgal >= 0.5)
    survey = np.full(len(zspec), -1, dtype=np.int8)
    for code, tag in enumerate(("desi_dr1", "sdss_specobj", "deep2_final", "deep3_final")):
        hit = good & (survey < 0) & np.array([tag in str(r) for r in refs])
        survey[hit] = min(code, 2)
    good &= survey >= 0
    tree = cKDTree(_sph2xyz(cat["ra"], cat["dec"]))
    d, nn = tree.query(
        _sph2xyz(tz["ra"].to_numpy()[good], tz["dec"].to_numpy()[good]),
        distance_upper_bound=np.radians(1.0 / 3600.0),
    )
    hit = np.isfinite(d)
    order = np.argsort(d[hit])
    _, first = np.unique(nn[hit][order], return_index=True)
    idx_cat = nn[hit][order][first]
    idx_spec = np.flatnonzero(good)[hit][order][first]
    cat_zspec = np.full(len(cat["ra"]), np.nan, dtype=np.float32)
    cat_survey = np.full(len(cat["ra"]), -1, dtype=np.int8)
    cat_zspec[idx_cat] = zspec[idx_spec]
    cat_survey[idx_cat] = survey[idx_spec]
    print(f"spectroscopic matches: {np.isfinite(cat_zspec).sum():,} (DESI, SDSS, DEEP2/3 = "
          f"{[(cat_survey == s).sum() for s in range(3)]})", flush=True)
    cat.pop("zp")
    np.savez(WORK / "unions_population_catalog.npz", zspec=cat_zspec, spec_survey=cat_survey, **cat)
    print(f"prep done in {time.perf_counter() - t0:.0f} s", flush=True)


def _robust_std(x: np.ndarray) -> float:
    q16, q84 = np.percentile(x, [16, 84])
    return 0.5 * float(q84 - q16)


def run_noise() -> dict:
    """Fit the aperture, Poisson term, PSF and radius noise; save per-object sky-noise samples."""
    d = np.load(WORK / "unions_population_catalog.npz")
    flux, err, fr, mu = d["flux"].astype(np.float64), d["flux_err"].astype(np.float64), d["flux_radius"], d["mu_minus_mag"]
    r = d["mag"][:, 2]

    # PSF and radius noise from point sources selected by peak surface brightness, independently of radius.
    point = mu < -0.8
    bright = point & (r > 17.5) & (r < 20.0)
    ln_fr = np.log(fr[bright])
    psf_hlr = float(np.exp(np.median(ln_fr)))
    psf_scatter = _robust_std(ln_fr)
    snr_r = flux[:, 2] / err[:, 2]
    snr_mid, width = [], []
    for lo in np.arange(20.0, 23.0, 0.25):
        m = point & (r >= lo) & (r < lo + 0.25)
        snr_mid.append(np.median(snr_r[m]))
        width.append(_robust_std(np.log(fr[m])))
    snr_mid, width = np.array(snr_mid), np.array(width)
    excess = np.maximum(width**2 - psf_scatter**2, 0.0) * (1.0 + snr_mid**2)
    radius_noise = float(np.sqrt(np.median(excess)))

    # Aperture photometry: Poisson term from compact objects, aperture from the size dependence of faint objects.
    hlr = np.sqrt(np.maximum(fr**2 - psf_hlr**2, 0.0))
    compact = fr < 0.5
    poisson, aperture = [], []
    for b in range(5):
        lf = np.log10(np.maximum(flux[:, b], 1e-6))
        edges = np.percentile(lf[compact], np.linspace(5, 99.9, 40))
        idx = np.digitize(lf, edges) - 1
        ok = compact & (idx >= 0) & (idx < len(edges) - 1)
        med_f = np.array([np.median(flux[ok & (idx == k), b]) for k in range(len(edges) - 1)])
        med_v = np.array([np.median(err[ok & (idx == k), b] ** 2) for k in range(len(edges) - 1)])
        a_mat = np.column_stack([np.ones_like(med_f), med_f])
        coef, *_ = np.linalg.lstsq(a_mat / med_v[:, None], np.ones_like(med_v), rcond=None)
        q = max(float(coef[1]), 0.0)
        faint = flux[:, b] < np.percentile(flux[:, b], 30)
        sky2 = err[:, b] ** 2 - q * np.maximum(flux[:, b], 0.0)
        x_edges = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8])
        xb = np.digitize(hlr, x_edges) - 1
        sg = 0.5 * (x_edges[:-1] + x_edges[1:]) / 1.1774
        v = np.array([np.median(sky2[faint & (xb == k)]) for k in range(len(x_edges) - 1)])
        ratio = v / v[0] - 1.0
        good = (sg > 0.1) & (ratio > 0)
        inv_a2 = float(np.sum(ratio[good] * (sg[good] ** 2 - sg[0] ** 2)) / np.sum((sg[good] ** 2 - sg[0] ** 2) ** 2)) if good.any() else 0.0
        poisson.append(q)
        aperture.append(float(1.0 / np.sqrt(inv_a2)) if inv_a2 > 0 else 1e3)

    poisson = np.array(poisson)
    aperture = np.array(aperture)
    x = (hlr[:, None] / (1.1774 * aperture)) ** 2
    sky = np.sqrt(np.maximum(err**2 - poisson * np.maximum(flux, 0.0), 0.25 * err**2) / (1.0 + x))
    rng = np.random.default_rng(3)
    pick = rng.choice(len(sky), 2_000_000, replace=False)
    np.save(WORK / "sky_noise_samples.npy", sky[pick].astype(np.float32))
    import healpy as hp

    nside = 1024
    counts = np.bincount(hp.ang2pix(nside, d["ra"], d["dec"], lonlat=True), minlength=hp.nside2npix(nside))
    occupied = counts[counts > 0]
    effective_area = float(np.sum(occupied >= 0.5 * np.median(occupied)) * hp.nside2pixarea(nside, degrees=True))
    model = {
        "effective_area_deg2": effective_area,
        "psf_hlr_arcsec": psf_hlr,
        "psf_scatter": psf_scatter,
        "radius_noise": radius_noise,
        "radius_scale": 1.0,
        "aperture_arcsec": aperture.tolist(),
        "poisson_scale_nmgy": poisson.tolist(),
        "sky_noise_median_nmgy": np.median(sky, axis=0).tolist(),
        "sky_noise_p16_p84_nmgy": np.percentile(sky, [16, 84], axis=0).tolist(),
        "m5_point_source_median": (22.5 - 2.5 * np.log10(5.0 * np.median(sky, axis=0))).tolist(),
        "point_locus": {"snr": snr_mid.tolist(), "ln_radius_width": width.tolist()},
    }
    (WORK / "noise_model.json").write_text(json.dumps(model, indent=2))
    print(json.dumps(model, indent=2), flush=True)
    return model


def _features(mag: np.ndarray, radius: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "r": mag[:, 2], "ug": mag[:, 0] - mag[:, 1], "gr": mag[:, 1] - mag[:, 2],
        "ri": mag[:, 2] - mag[:, 3], "iz": mag[:, 3] - mag[:, 4],
        "log_radius": np.log10(radius), "z": z,
    }


def _bin_indices(mag: np.ndarray, radius: np.ndarray, z: np.ndarray, samples: dict[str, np.ndarray]) -> np.ndarray:
    """Flat bin index of every object in every histogram (-1 when outside), shape ``(H, N)``."""
    feat = _features(mag, radius, z)
    out = np.full((len(HISTOGRAMS), len(radius)), -1, dtype=np.int32)
    for h, (sample, names, edges) in enumerate(HISTOGRAMS.values()):
        ok = samples[sample].copy()
        coords = []
        for name, e in zip(names, edges):
            k = np.digitize(feat[name], e) - 1
            ok &= (k >= 0) & (k < len(e) - 1) & np.isfinite(feat[name])
            coords.append(np.clip(k, 0, len(e) - 2))
        flat = np.ravel_multi_index(coords, [len(e) - 1 for e in edges])
        out[h, ok] = flat[ok]
    return out


def _n_bins() -> list[int]:
    return [int(np.prod([len(e) - 1 for e in edges])) for _, _, edges in HISTOGRAMS.values()]


def _samples(mag: np.ndarray, radius: np.ndarray, spec: np.ndarray) -> dict[str, np.ndarray]:
    base = np.all(np.isfinite(mag), axis=1) & (mag[:, 2] > MAG_RANGE[0]) & (mag[:, 2] < MAG_RANGE[1])
    ext = base & (radius > RADIUS_CUT)
    return {"ext": ext, "point": base & (radius <= RADIUS_CUT), "spec": ext & spec}


def data_histograms() -> list[np.ndarray]:
    d = np.load(WORK / "unions_population_catalog.npz")
    mag, radius, zspec = d["mag"].astype(np.float64), d["flux_radius"].astype(np.float64), d["zspec"].astype(np.float64)
    idx = _bin_indices(mag, radius, zspec, _samples(mag, radius, np.isfinite(zspec)))
    return [np.bincount(i[i >= 0], minlength=n).astype(np.float64) for i, n in zip(idx, _n_bins())]


def _noise_model(sky: np.ndarray, model: dict):
    from narcissus.galaxies import population as pop

    return pop.NoiseModel(
        sky_noise=sky,
        aperture=np.asarray(model["aperture_arcsec"]),
        poisson_scale=np.asarray(model["poisson_scale_nmgy"]),
        depth_scatter=np.zeros(5),
        psf_hlr=model["psf_hlr_arcsec"],
        psf_scatter=model["psf_scatter"],
        radius_scale=model["radius_scale"],
        radius_noise=model["radius_noise"],
    )


def _broadened(params):
    g = params.galaxies._replace(
        log_sed_concentration=params.galaxies.log_sed_concentration - math.log(3.0),
        r50_scatter=params.galaxies.r50_scatter * 1.5,
    )
    s = params.stars._replace(type_scatter=params.stars.type_scatter * 1.5)
    return params._replace(galaxies=g, stars=s)


def simulate_draws(params, tables, key, area: float = SIM_AREA) -> dict[str, np.ndarray]:
    """Draw a proposal population at broadened ``params``, observe it, and keep what the histograms need."""
    import jax
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    model = json.loads((WORK / "noise_model.json").read_text())
    sky_pool = np.load(WORK / "sky_noise_samples.npy")
    proposal = _broadened(params)
    k_pop, k_obs, k_sky = jax.random.split(key, 3)
    p = pop.sample_population(proposal, tables, area, k_pop, mag_limit=SIM_MAG_LIMIT, band=UNIONS_BANDS[R_BAND])
    rng = np.random.default_rng(np.asarray(jax.random.bits(k_sky, (4,), jnp.uint32)))
    sky = sky_pool[rng.integers(0, len(sky_pool), len(p.z))].astype(np.float64)
    obs = pop.observe(jnp.asarray(p.flux), jnp.asarray(p.hlr), k_obs, _noise_model(jnp.asarray(sky), model), detection_band=R_BAND)
    flux_obs = np.asarray(obs.flux)
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = np.where(flux_obs > 0, 22.5 - 2.5 * np.log10(flux_obs), np.nan)
    radius = np.asarray(obs.radius)
    galaxy = p.object_type == 0
    idx = _bin_indices(mag, radius, p.z, _samples(mag, radius, galaxy))
    keep = np.any(idx >= 0, axis=0)
    gal, star = galaxy & keep, (p.object_type == 1) & keep
    qso = (p.object_type == 2) & keep
    order = np.concatenate([np.flatnonzero(gal), np.flatnonzero(star), np.flatnonzero(qso)])
    log_q_gal = pop.galaxy_log_density(
        proposal.galaxies, tables, jnp.asarray(p.z[gal]), jnp.asarray(p.abs_mag[gal]),
        jnp.asarray(p.log_sed[gal]), jnp.asarray(p.log_r50[gal]), jnp.asarray(p.population[gal].astype(int)),
    )
    log_q_star = pop.star_log_density(proposal.stars, jnp.asarray(p.abs_mag[star]), jnp.asarray(p.star_type[star]))
    return {
        "idx": idx[:, order],
        "snr": (flux_obs[order, R_BAND] / np.asarray(obs.flux_err)[order, R_BAND]),
        "mag": np.nan_to_num(mag[order], nan=40.0),
        "z": p.z[order],
        "n_gal": int(gal.sum()),
        "n_star": int(star.sum()),
        "gal_z": p.z[gal], "gal_abs_mag": p.abs_mag[gal], "gal_log_sed": p.log_sed[gal],
        "gal_log_r50": p.log_r50[gal], "gal_population": p.population[gal].astype(np.int32),
        "star_v": p.abs_mag[star], "star_type": p.star_type[star],
        "log_q_gal": np.asarray(log_q_gal), "log_q_star": np.asarray(log_q_star),
        "area": area,
    }


def initial_population_params():
    """GalSBI-based starting parameters before UNIONS tuning."""
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    base = pop.default_params()
    galaxies = pop.GalaxyParams(
        m_star=jnp.array([-20.00, -21.25]),
        m_star_slope=jnp.array([-3.14, 0.11]),
        z_const=jnp.array([4.47, 2.38]),
        log10_phi_star=jnp.array([-2.23, -2.40]),
        phi_star_exp=jnp.array([-0.073, -0.754]),
        alpha=jnp.array([-1.157, -0.555]),
        sed_logits=jnp.array([
            [[-3.248, -1.997, -2.842, -1.377, -0.664], [-3.408, -3.192, -3.36, -0.86, -0.76]],
            [[-2.04, -6.908, -2.345, -0.351, -2.656], [-3.141, -2.68, -2.845, -0.424, -1.738]],
        ]),
        log_sed_concentration=jnp.array([[2.4, 2.4], [4.6, 4.6]]),
        log_r50=jnp.array([1.165, 0.684]),
        r50_slope=jnp.array([-0.150, -0.272]),
        r50_evolution=jnp.array([-0.68, -0.94]),
        r50_scatter=jnp.array([0.22, 0.71]),
        sersic_median=jnp.array([1.40, 3.13]),
        sersic_scatter=jnp.array([0.4, 0.4]),
        ellipticity_mode=jnp.array([0.3, 0.2]),
        ellipticity_concentration=jnp.array([6.0, 6.0]),
    )
    stars = pop.StarParams(
        log10_density=jnp.array([2.0, 1.8]),
        count_slope=jnp.array([0.15, 0.25]),
        type_mean=jnp.array([2.0, -1.0]),
        type_scatter=jnp.array([1.0, 1.0]),
    )
    return base._replace(galaxies=galaxies, stars=stars)


def initial_tuning_params(params):
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    selection = pop.SpectroscopicSelection(
        mag_limit=jnp.array([19.5, 20.5, 23.5, 24.1]),
        colour_weight=jnp.array([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        colour_threshold=jnp.array([-10.0, 1.6, -0.8, -10.0]),
        logit_rate=jnp.array([1.4, 0.0, -1.4, -4.6]),
        z_max=jnp.array(1.6),
        softness=jnp.array(0.15),
        z_softness=jnp.array(0.1),
    )
    return {"galaxies": params.galaxies, "stars": params.stars, "detection": jnp.array([5.0, 1.0]), "selection": selection}


_FROZEN_GALAXY = ("z_const", "sersic_median", "sersic_scatter", "ellipticity_mode", "ellipticity_concentration")


def _constrained(theta):
    import jax.numpy as jnp

    g = theta["galaxies"]
    g = g._replace(
        r50_scatter=jnp.maximum(g.r50_scatter, 0.05),
        log_sed_concentration=jnp.clip(g.log_sed_concentration, -1.0, 6.0),
        alpha=jnp.clip(g.alpha, -2.2, 1.5),
        phi_star_exp=jnp.clip(g.phi_star_exp, -3.0, 1.5),
        m_star=jnp.clip(g.m_star, -25.0, -16.0),
        log10_phi_star=jnp.clip(g.log10_phi_star, -5.0, 0.0),
    )
    s = theta["stars"]
    s = s._replace(
        type_scatter=jnp.maximum(s.type_scatter, 0.15),
        count_slope=jnp.clip(s.count_slope, 0.02, 1.0),
    )
    det = jnp.array([theta["detection"][0], jnp.maximum(jnp.abs(theta["detection"][1]), 0.1)])
    return {"galaxies": g, "stars": s, "detection": det, "selection": theta["selection"]}


def tuning_loss(theta, draws, tables, observed, n_bins, area_ratio):
    import jax
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    theta = _constrained(theta)
    g = theta["galaxies"]._replace(**{f: jax.lax.stop_gradient(getattr(theta["galaxies"], f)) for f in _FROZEN_GALAXY})
    sel = theta["selection"]._replace(
        softness=jax.lax.stop_gradient(theta["selection"].softness),
        z_softness=jax.lax.stop_gradient(theta["selection"].z_softness),
    )
    lw_gal = pop.galaxy_log_density(
        g, tables, draws["gal_z"], draws["gal_abs_mag"], draws["gal_log_sed"], draws["gal_log_r50"], draws["gal_population"]
    ) - draws["log_q_gal"]
    lw_star = pop.star_log_density(theta["stars"], draws["star_v"], draws["star_type"]) - draws["log_q_star"]
    n_qso = draws["snr"].shape[0] - lw_gal.shape[0] - lw_star.shape[0]
    log_w = jnp.minimum(jnp.concatenate([lw_gal, lw_star, jnp.zeros(n_qso)]), 12.0)
    det = jax.nn.sigmoid((draws["snr"] - theta["detection"][0]) / theta["detection"][1])
    w = jnp.exp(log_w) * det * area_ratio
    p_spec = pop.spectroscopic_selection(draws["mag"], draws["z"], sel, programme_bands=PROGRAMME_BANDS)
    total = 0.0
    for h, (name, nb) in enumerate(zip(HISTOGRAMS, n_bins)):
        wh = w * p_spec if HISTOGRAMS[name][0] == "spec" else w
        i = draws["idx"][h]
        e = jax.ops.segment_sum(jnp.where(i >= 0, wh, 0.0), jnp.maximum(i, 0), num_segments=nb) + 1e-3
        o = observed[h]
        o_safe = jnp.where(o > 0, o, 1.0)
        total = total + jnp.sum(2.0 * (e - o + jnp.where(o > 0, o * jnp.log(o_safe / e), 0.0))) / nb
    return total


def _draw_arrays(draws):
    import jax.numpy as jnp

    keys = ("idx", "snr", "mag", "z", "gal_z", "gal_abs_mag", "gal_log_sed", "gal_log_r50", "gal_population",
            "star_v", "star_type", "log_q_gal", "log_q_star")
    return {k: jnp.asarray(draws[k]) for k in keys}


def run_tune(rounds: int = 6, steps: int = 200, learning_rate: float = 0.01) -> dict:
    import jax
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    jax.config.update("jax_enable_x64", True)
    tables = pop.sed_tables(UNIONS_BANDS)
    observed = [jnp.asarray(o) for o in data_histograms()]
    n_bins = _n_bins()
    theta = initial_tuning_params(initial_population_params())
    base = initial_population_params()
    history = []
    snapshots = {}
    t0 = time.perf_counter()
    for k in range(rounds):
        params = base._replace(galaxies=theta["galaxies"], stars=theta["stars"])
        draws = simulate_draws(params, tables, jax.random.key(100 + k))
        arrays = _draw_arrays(draws)
        area_ratio = json.loads((WORK / "noise_model.json").read_text())["effective_area_deg2"] / draws["area"]
        if k == 0:
            snapshots["initial"] = expected_histograms(theta, arrays, tables, n_bins, area_ratio)
        theta, hist = pop.fit(
            lambda t, a: tuning_loss(t, a, tables, observed, tuple(n_bins), area_ratio),
            theta, arrays, steps=steps, learning_rate=learning_rate,
        )
        theta = _constrained(theta)
        lw = np.asarray(pop.galaxy_log_density(
            theta["galaxies"], tables, arrays["gal_z"], arrays["gal_abs_mag"], arrays["gal_log_sed"],
            arrays["gal_log_r50"], arrays["gal_population"]) - arrays["log_q_gal"])
        w = np.exp(lw - lw.max())
        ess = float(w.sum() ** 2 / (w**2).sum())
        history.append({"round": k, "loss_start": float(hist[0]), "loss_end": float(hist[-1]),
                        "n_draws": int(len(arrays["snr"])), "ess_galaxies": ess, "seconds": time.perf_counter() - t0})
        print(json.dumps(history[-1]), flush=True)
        np.save(WORK / f"tune_loss_round{k}.npy", hist)
    snapshots["final"] = expected_histograms(theta, arrays, tables, n_bins, area_ratio)
    np.savez(WORK / "tune_histograms.npz", observed=np.concatenate([np.asarray(o) for o in observed]),
             initial=snapshots["initial"], final=snapshots["final"], n_bins=np.array(n_bins))
    out = {"history": history, "theta": jax.tree.map(lambda a: np.asarray(a).tolist(), theta)}
    (WORK / "tuned_params.json").write_text(json.dumps(out, indent=1, default=lambda o: o._asdict() if hasattr(o, "_asdict") else str(o)))
    return out


def expected_histograms(theta, arrays, tables, n_bins, area_ratio) -> np.ndarray:
    """Concatenated expected histograms at ``theta`` (same estimator as the loss)."""
    import jax
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    theta = _constrained(theta)
    lw_gal = pop.galaxy_log_density(theta["galaxies"], tables, arrays["gal_z"], arrays["gal_abs_mag"],
                                    arrays["gal_log_sed"], arrays["gal_log_r50"], arrays["gal_population"]) - arrays["log_q_gal"]
    lw_star = pop.star_log_density(theta["stars"], arrays["star_v"], arrays["star_type"]) - arrays["log_q_star"]
    n_qso = arrays["snr"].shape[0] - lw_gal.shape[0] - lw_star.shape[0]
    w = jnp.exp(jnp.minimum(jnp.concatenate([lw_gal, lw_star, jnp.zeros(n_qso)]), 12.0))
    w = w * jax.nn.sigmoid((arrays["snr"] - theta["detection"][0]) / theta["detection"][1]) * area_ratio
    p_spec = pop.spectroscopic_selection(arrays["mag"], arrays["z"], theta["selection"], programme_bands=PROGRAMME_BANDS)
    out = []
    for h, (name, nb) in enumerate(zip(HISTOGRAMS, n_bins)):
        wh = w * p_spec if HISTOGRAMS[name][0] == "spec" else w
        i = arrays["idx"][h]
        out.append(np.asarray(jax.ops.segment_sum(jnp.where(i >= 0, wh, 0.0), jnp.maximum(i, 0), num_segments=nb)))
    return np.concatenate(out)


COMPETITORS = SCRATCH / "narcissus-campaign" / "population" / "competitors"
COMPARED = {
    "narcissus (tuned)": None,
    "narcissus (initial)": None,
    "GalSBI": "galsbi_1deg2.npz",
    "SkyPy": "skypy_1deg2.npz",
    "Diffsky": "dsps_1deg2.npz",
    "pop-cosmos": "popcosmos_1deg2.npz",
}
COLOUR_HISTOGRAMS = ("ext_gr_ug", "ext_gr_ri", "ext_ri_iz", "ext_r_gr")


def _observe_catalogue(mag_true: np.ndarray, hlr: np.ndarray | None, key) -> tuple[np.ndarray, np.ndarray]:
    """Push intrinsic magnitudes through the fitted UNIONS noise model; returns observed magnitudes and radii."""
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    model = json.loads((WORK / "noise_model.json").read_text())
    sky_pool = np.load(WORK / "sky_noise_samples.npy")
    rng = np.random.default_rng(11)
    sky = sky_pool[rng.integers(0, len(sky_pool), len(mag_true))].astype(np.float64)
    size = np.zeros(len(mag_true)) if hlr is None else hlr
    obs = pop.observe(jnp.asarray(10.0 ** (-0.4 * (mag_true - 22.5))), jnp.asarray(size), key,
                      _noise_model(jnp.asarray(sky), model), detection_band=R_BAND)
    f = np.asarray(obs.flux)
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = np.where(f > 0, 22.5 - 2.5 * np.log10(f), np.nan)
    radius = np.asarray(obs.radius) if hlr is not None else np.full(len(mag_true), 10.0)
    return mag, radius


def run_compare() -> dict:
    """Distances between UNIONS and each code's galaxies after the same noise and selection."""
    import jax

    from narcissus.galaxies import population as pop

    jax.config.update("jax_enable_x64", True)
    observed = dict(zip(HISTOGRAMS, data_histograms()))
    data_area = json.loads((WORK / "noise_model.json").read_text())["effective_area_deg2"]
    tuned = json.loads((WORK / "tuned_params.json").read_text())["theta"]
    tables = pop.sed_tables(UNIONS_BANDS)
    out = {}
    for name, fname in COMPARED.items():
        if fname is None:
            params = pop.default_params() if "tuned" in name else initial_population_params()
            if "tuned" in name and (WORK / "tuned_params.json").exists():
                params = params._replace(
                    galaxies=pop.GalaxyParams(**{k: np.asarray(v) for k, v in zip(pop.GalaxyParams._fields, tuned["galaxies"])}))
            p = pop.sample_population(params, tables, 4.0, jax.random.key(7), mag_limit=SIM_MAG_LIMIT, band=UNIONS_BANDS[R_BAND])
            g = p.object_type == 0
            mag_true = 22.5 - 2.5 * np.log10(np.maximum(p.flux[g], 1e-30))
            hlr, area = p.hlr[g], 4.0
        else:
            c = np.load(COMPETITORS / fname)
            mag_true = np.column_stack([c[f"mag_{b}"] for b in "ugriz"]).astype(np.float64)
            hlr = c["hlr"].astype(np.float64) if "hlr" in c.files else None
            area = 1.0
        mag, radius = _observe_catalogue(mag_true, hlr, jax.random.key(8))
        idx = _bin_indices(mag, radius, np.zeros(len(radius)), _samples(mag, radius, np.zeros(len(radius), bool)))
        res = {"has_sizes": hlr is not None}
        n_bins = dict(zip(HISTOGRAMS, _n_bins()))
        for h, hname in enumerate(HISTOGRAMS):
            if hname not in COLOUR_HISTOGRAMS + ("ext_r",):
                continue
            sim = np.bincount(idx[h][idx[h] >= 0], minlength=n_bins[hname]).astype(np.float64)
            obs = observed[hname]
            if hname == "ext_r":
                res["ext_r_counts_ratio_22_24"] = float(sim[40:60].sum() / area / (obs[40:60].sum() / data_area))
                res["ext_r_per_deg2"] = (sim / area).tolist()
                continue
            ps, po = sim / sim.sum(), obs / obs.sum()
            res[f"{hname}_total_variation"] = float(0.5 * np.abs(ps - po).sum())
        out[name] = res
        print(name, {k: v for k, v in res.items() if not isinstance(v, list)}, flush=True)
    (WORK / "compare.json").write_text(json.dumps(out, indent=1))
    return out


def run_desy6() -> dict:
    """Zero-refit cross-survey check of UNIONS-tuned parameters on DES Y3/Y6 deep fields (DECam griz)."""
    import jax
    import jax.numpy as jnp

    from narcissus.galaxies import population as pop

    jax.config.update("jax_enable_x64", True)
    deep_path = SCRATCH / "desy6" / "staged" / "deep_y3.npz"
    if not deep_path.exists():
        print(f"DES deep catalogue not found at {deep_path}; skipping.", flush=True)
        return {}
    d = np.load(deep_path)
    # Columns in deep_y3.npz: U, G, R, I, Z, J, H, KS (indices 1..4 are DECam g, r, i, z; ZP = 30 -> nmgy = 1e-3 * flux).
    flux_obs = d["flux"][:, 1:5].astype(np.float64) * 1e-3
    ferr_obs = d["flux_err"][:, 1:5].astype(np.float64) * 1e-3
    ok_data = np.all((flux_obs > 0) & (ferr_obs > 0) & (flux_obs / ferr_obs > 5.0), axis=1)
    mag_data = 22.5 - 2.5 * np.log10(flux_obs[ok_data])
    sel_data = (mag_data[:, 2] > 19.0) & (mag_data[:, 2] < 24.5)
    mag_data = mag_data[sel_data]
    sky_med = np.median(ferr_obs[ok_data], axis=0)
    des_area = 5.88  # deg^2 across COSMOS, SN-C3, SN-E2, SN-X3 (Hartley+22 Table 1)

    edges_i = np.linspace(19.0, 24.5, 23)
    edges_gr = np.linspace(-0.4, 2.0, 49)
    edges_ri = np.linspace(-0.4, 1.6, 41)
    edges_iz = np.linspace(-0.4, 1.0, 29)

    def _hists(m):
        gr, ri, iz = m[:, 0] - m[:, 1], m[:, 1] - m[:, 2], m[:, 2] - m[:, 3]
        return {
            "i_counts": np.histogram(m[:, 2], edges_i)[0].astype(np.float64),
            "i_gr": np.histogram2d(m[:, 2], gr, (edges_i, edges_gr))[0].astype(np.float64),
            "gr_ri": np.histogram2d(gr, ri, (edges_gr, edges_ri))[0].astype(np.float64),
            "ri_iz": np.histogram2d(ri, iz, (edges_ri, edges_iz))[0].astype(np.float64),
        }

    obs_h = _hists(mag_data)
    decam_bands = ("decam2014-g", "decam2014-r", "decam2014-i", "decam2014-z")
    tables = pop.sed_tables(decam_bands)
    noise = pop.NoiseModel(
        sky_noise=jnp.asarray(sky_med), aperture=jnp.full(4, 1e3), poisson_scale=jnp.zeros(4),
        depth_scatter=jnp.full(4, 0.2), psf_hlr=jnp.array(0.5), psf_scatter=jnp.array(0.05),
        radius_scale=jnp.array(1.0), radius_noise=jnp.array(0.0),
    )
    out = {"area_deg2": des_area, "n_observed": int(len(mag_data)), "bands": list(decam_bands), "models": {}}
    sim_area = 4.0
    for label, params in (("narcissus (UNIONS-tuned)", pop.default_params()), ("narcissus (initial)", initial_population_params())):
        p = pop.sample_population(params, tables, sim_area, jax.random.key(42), mag_limit=25.5, band="decam2014-i")
        obs = pop.observe(jnp.asarray(p.flux), jnp.asarray(p.hlr), jax.random.key(43), noise, detection_band=2)
        f, fe = np.asarray(obs.flux), np.asarray(obs.flux_err)
        ok = np.all((f > 0) & (f / fe > 5.0), axis=1)
        m = 22.5 - 2.5 * np.log10(f[ok])
        m = m[(m[:, 2] > 19.0) & (m[:, 2] < 24.5)]
        sim_h = _hists(m)
        res = {
            "n_sim_per_deg2": float(len(m) / sim_area),
            "n_obs_per_deg2": float(len(mag_data) / des_area),
            "counts_ratio_19_24p5": float((len(m) / sim_area) / (len(mag_data) / des_area)),
        }
        for k in ("i_counts", "i_gr", "gr_ri", "ri_iz"):
            ps, po = sim_h[k] / sim_h[k].sum(), obs_h[k] / obs_h[k].sum()
            res[f"{k}_total_variation"] = float(0.5 * np.abs(ps - po).sum())
        out["models"][label] = res
        print("DES Y6 deep:", label, res, flush=True)
    (WORK / "desy6_deep.json").write_text(json.dumps(out, indent=1))
    return out


def _unflatten(flat: np.ndarray) -> dict[str, np.ndarray]:
    out, start = {}, 0
    for (name, (_, _, edges)), n in zip(HISTOGRAMS.items(), _n_bins()):
        out[name] = flat[start : start + n].reshape([len(e) - 1 for e in edges])
        start += n
    return out


def run_plots() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    h = np.load(WORK / "tune_histograms.npz")
    obs, ini, fin = (_unflatten(h[k]) for k in ("observed", "initial", "final"))
    tuned = json.loads((WORK / "tuned_params.json").read_text())
    noise = json.loads((WORK / "noise_model.json").read_text())
    compare = json.loads((WORK / "compare.json").read_text()) if (WORK / "compare.json").exists() else {}
    desy6 = json.loads((WORK / "desy6_deep.json").read_text()) if (WORK / "desy6_deep.json").exists() else {}

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    ax = axes[0, 0]
    edges = HISTOGRAMS["ext_r"][2][0]
    centre = 0.5 * (edges[1:] + edges[:-1])
    per = noise["effective_area_deg2"] * np.diff(edges)
    ax.semilogy(centre, obs["ext_r"] / per, "k.", label="UNIONS DR6")
    ax.semilogy(centre, ini["ext_r"] / per, label="initial (GalSBI-based)")
    ax.semilogy(centre, fin["ext_r"] / per, label="tuned")
    ax.set_xlabel("r (GAaP, AB)")
    ax.set_ylabel(r"extended objects [deg$^{-2}$ mag$^{-1}$]")
    ax.legend()
    ax.set_title("Number counts")

    def median_curve(hist, xe, ye):
        c = np.cumsum(hist, axis=1)
        tot = c[:, -1]
        yc = 0.5 * (ye[1:] + ye[:-1])
        med = np.array([np.interp(0.5 * t, cc, yc) if t > 50 else np.nan for cc, t in zip(c, tot)])
        return 0.5 * (xe[1:] + xe[:-1]), med

    for ax, name, ylab, title in (
        (axes[0, 1], "ext_r_gr", "median g - r", "Colour-magnitude"),
        (axes[0, 2], "ext_r_size", r"median log$_{10}$ FLUX_RADIUS [arcsec]", "Size-magnitude"),
    ):
        xe, ye = HISTOGRAMS[name][2]
        for hist, style, lab in ((obs[name], "k.", "UNIONS DR6"), (ini[name], "-", "initial"), (fin[name], "-", "tuned")):
            x, m = median_curve(hist, xe, ye)
            ax.plot(x, m, style, label=lab)
        ax.set_xlabel("r (GAaP, AB)")
        ax.set_ylabel(ylab)
        ax.set_title(title)

    ax = axes[1, 0]
    xe, ye = HISTOGRAMS["ext_gr_ug"][2]
    levels = None
    for hist, colour, lab in ((obs["ext_gr_ug"], "k", "UNIONS DR6"), (fin["ext_gr_ug"], "C1", "tuned")):
        p = hist.T / hist.sum()
        if levels is None:
            srt = np.sort(p.ravel())[::-1]
            cum = np.cumsum(srt)
            levels = sorted(srt[np.searchsorted(cum, [0.9, 0.6, 0.3])])
        ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), p, levels=levels, colors=colour, linewidths=1)
        ax.plot([], [], color=colour, label=lab)
    ax.set_xlabel("g - r")
    ax.set_ylabel("u - g")
    ax.set_title("Colour-colour (30, 60, 90% contours)")
    ax.legend()

    for ax, name, ylab, title in (
        (axes[1, 1], "spec_z_gr", "median g - r", "Colour-redshift, spectroscopic subsample"),
        (axes[1, 2], "spec_z_r", "median r", "Magnitude-redshift, spectroscopic subsample"),
    ):
        xe, ye = HISTOGRAMS[name][2]
        for hist, style, lab in ((obs[name], "k.", "UNIONS x spec-z"), (ini[name], "-", "initial"), (fin[name], "-", "tuned")):
            x, m = median_curve(hist, xe, ye)
            ax.plot(x, m, style, label=lab)
        ax.set_xlabel("spectroscopic redshift")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axes[1, 1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "population_tuning.png")
    plt.close(fig)

    totals = {name: {"observed": float(obs[name].sum()), "initial": float(ini[name].sum()), "tuned": float(fin[name].sum())} for name in HISTOGRAMS}
    tv = {
        name: {k: float(0.5 * np.abs(v[name] / v[name].sum() - obs[name] / obs[name].sum()).sum()) for k, v in (("initial", ini), ("tuned", fin))}
        for name in HISTOGRAMS
    }
    result = {
        "data": {"box_area_deg2": AREA_DEG2, "effective_area_deg2": noise["effective_area_deg2"], "bands": UNIONS_BANDS, "radius_cut_arcsec": RADIUS_CUT, "mag_range": MAG_RANGE},
        "noise_model": noise,
        "tuning": tuned,
        "histogram_totals": totals,
        "total_variation": tv,
        "comparison": compare,
        "des_y6_deep": desy6,
    }
    (RESULTS_DIR / "population_validation.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"totals": totals, "tv": tv}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", default="all", choices=["prep", "noise", "tune", "compare", "desy6", "plots", "all"])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args()
    if args.part in ("prep", "all"):
        run_prep()
    if args.part in ("noise", "all"):
        run_noise()
    if args.part in ("tune", "all"):
        run_tune(rounds=args.rounds, steps=args.steps, learning_rate=args.learning_rate)
    if args.part in ("compare", "all"):
        run_compare()
    if args.part in ("desy6", "all"):
        run_desy6()
    if args.part in ("plots", "all"):
        run_plots()


if __name__ == "__main__":
    main()
