"""Benchmark galaxy-population simulators on a common intrinsic-catalogue problem.

The problem: draw every galaxy with true CFHT MegaCam r < 24.5 (AB) and
0 < z < 6 over a sky area ``A``, with intrinsic (noise-free, unextincted)
magnitudes in the five UNIONS bands u (CFHT MegaCam), g (HSC), r (CFHT MegaCam),
i (Pan-STARRS), z (HSC).  Each run measures one ``(code, area)`` pair in a fresh
process: import and first-call set-up are timed apart from the steady-state
generation, peak RSS is read from the kernel, and the catalogue is saved as a
compact ``.npz``.

Codes
-----
galsbi
    GalSBI ``Fischbacher+24`` intrinsic model (``galsbi``/``ufig``), with the
    UNIONS filters supplied through template-integral tables built here.
skypy
    SkyPy Schechter luminosity functions for red and blue galaxies with kcorrect
    template spectra and Herbel et al. Dirichlet coefficients.
dsps
    DSPS photometry of diffstar star-formation histories for halos drawn from the
    diffsky default mass function.
photerr
    ``photerr`` LSST and UNIONS-depth error models applied to 10^6 magnitudes.
pzflow
    ``pzflow`` normalizing flow trained on a 10^5-row table and sampled 10^6 times.
popcosmos
    pop-cosmos availability check.

Output
------
``<out>/<code>_<area>deg2.json`` holds a list of row objects with keys ``stage``,
``code``, ``version``, ``problem``, ``metric``, ``value``, ``units``, ``hardware``,
``command``, ``note``; ``<out>/<code>_<area>deg2.npz`` holds the catalogue.

Environment
-----------
Run through ``validation/slurm/run.sh`` with ``PYTHONPATH`` extended by the package
directories of the chosen code.  Compute nodes have no internet: data files are
staged beforehand (see the per-code functions for what they read).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import socket
import sys
import time
from collections import namedtuple
from pathlib import Path

import numpy as np

BANDS = ("u", "g", "r", "i", "z")
FILTERS = {
    "u": "cfht_megacam-u",
    "g": "hsc2017-g",
    "r": "cfht_megacam-r",
    "i": "panstarrs-i",
    "z": "hsc2017-z",
}
R_MAX = 24.5
Z_MAX = 6.0
SCRATCH = Path("/scratch/cdaley/narcissus-campaign/population")
FULL_SKY_DEG2 = 4.0 * np.pi * (180.0 / np.pi) ** 2


def _peak_rss_mb() -> float:
    """Return the peak resident set size of this process and its children in MB."""
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(own, children) / 1024.0


def _hardware() -> str:
    model = "unknown cpu"
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    cpus = os.environ.get("SLURM_CPUS_PER_TASK", str(os.cpu_count()))
    return f"{socket.gethostname()}: {cpus} cpus allocated, {model}"


def _filter_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return ``{band: (wavelength [Angstrom], response)}`` for the five UNIONS filters."""
    import speclite.filters as sf

    curves = {}
    for band, name in FILTERS.items():
        filt = sf.load_filter(name)
        curves[band] = (np.asarray(filt.wavelength), np.asarray(filt.response))
    return curves


# ---------------------------------------------------------------------------
# GalSBI
# ---------------------------------------------------------------------------

GALSBI_MODEL = "Fischbacher+24"
GALSBI_NSIDE = 512
GALSBI_FULL_NAMES = {
    "B": "SuprimeCam_B",
    "u": "CFHT_u",
    "g": "HSC_g",
    "r": "CFHT_r",
    "i": "PS1_i",
    "z": "HSC_z",
}


def _galsbi_cache() -> Path:
    """Return the cosmo-torrent cache directory (``$HOME/_cache/cosmo-torrent``)."""
    return Path(os.path.expanduser("~")) / "_cache" / "cosmo-torrent"


def _galsbi_tables(workdir: Path) -> Path:
    """Build, once, the UNIONS filter file and the template-integral tables for GalSBI.

    GalSBI's published tables cover HSC grizy only.  Its own direct magnitude
    calculator is evaluated for the kcorrect-v4 templates on the published redshift
    grid at zero extinction, for the five UNIONS filters plus the Suprime-Cam B band
    that anchors the luminosity function.  Returns the integrals file.
    """
    import h5py
    from galsbi.ucat import filters_util, sed_templates_util
    from galsbi.ucat.magnitude_calculator import MagCalculatorDirect

    integrals_file = workdir / "unions_template_integrals.h5"
    if integrals_file.exists():
        return integrals_file
    cache = _galsbi_cache()
    filters_file = workdir / "unions_filters.h5"
    with h5py.File(cache / "HSC_tables" / "HSC_filters_collection_yfix.h5") as src:
        suprime_b = {k: np.array(src["SuprimeCam_B"][k]) for k in ("lam", "amp")}
    with h5py.File(filters_file, "w") as out:
        for band, (lam, amp) in _filter_curves().items():
            grp = out.create_group(GALSBI_FULL_NAMES[band])
            grp["lam"], grp["amp"] = lam, amp
        grp = out.create_group("SuprimeCam_B")
        grp["lam"], grp["amp"] = suprime_b["lam"], suprime_b["amp"]
    with h5py.File(cache / "HSC_tables" / "HSC_template_integrals_yfix.h5") as src:
        z_grid = np.array(src["z"])
    templates = sed_templates_util.load_template_spectra(
        str(cache / "template_BlantonRoweis07" / "template_spectra_BlantonRoweis07.h5"),
        lam_scale=1e-4,
        amp_scale=1e4,
    )
    names = list(GALSBI_FULL_NAMES.values())
    filters = filters_util.load_filters(str(filters_file), filter_names=names, lam_scale=1e-4)
    e_grid = np.array([0.0, 0.4])
    z_cross, e_cross = np.repeat(z_grid, e_grid.size), np.tile(e_grid, z_grid.size)
    integrals = {name: {} for name in names}
    for i in range(templates["amp"].shape[0]):
        single = {"lam": templates["lam"], "amp": templates["amp"][[i]]}
        fluxes = MagCalculatorDirect(filters, single)(
            redshifts=z_cross,
            excess_b_v=e_cross,
            coeffs=np.ones(z_cross.size),
            filter_names=names,
            return_fluxes=True,
        )
        for name, flux in fluxes.items():
            integrals[name][i] = flux.reshape(z_grid.size, e_grid.size)
    sed_templates_util.store_sed_integrals(str(integrals_file), integrals, e_grid, z_grid)
    return integrals_file


def _galsbi_pixels(area_deg2: float) -> np.ndarray:
    """Return the HEALPix map selecting the pixels inside an equatorial disc of ``area_deg2``.

    The disc is centred on (ra, dec) = (90, 0) deg and always includes its central pixel.
    """
    import healpy as hp

    centre = hp.ang2vec(90.0, 0.0, lonlat=True)
    cos_radius = 1.0 - np.deg2rad(1.0) ** 2 * area_deg2 / (2.0 * np.pi)
    healpix_map = np.zeros(12 * GALSBI_NSIDE**2)
    healpix_map[hp.query_disc(GALSBI_NSIDE, centre, np.arccos(cos_radius))] = 1.0
    healpix_map[hp.vec2pix(GALSBI_NSIDE, *centre)] = 1.0
    return healpix_map


def run_galsbi(area: float, out: Path) -> dict:
    """Generate the intrinsic catalogue with GalSBI ``Fischbacher+24`` (ABC posterior row 0).

    Reads the cosmo-torrent datasets ``Fischbacher+24_abc_posterior``,
    ``template_BlantonRoweis07`` and ``HSC_tables`` from ``$HOME/_cache/cosmo-torrent``
    (staged beforehand with ``cosmo_torrent.data_path`` on a login node) and compiles
    PyCosmo on first use.
    """
    import galsbi
    import PyCosmo
    from galsbi import GalSBI

    workdir = out / "galsbi_work"
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)

    t0 = time.perf_counter()
    integrals_file = _galsbi_tables(workdir)
    tables_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    PyCosmo.build()
    pycosmo_s = time.perf_counter() - t0

    def generate(healpix_map: np.ndarray) -> tuple[np.ndarray, float]:
        model = GalSBI(GALSBI_MODEL, verbosity="error")
        t = time.perf_counter()
        model.generate_catalog(
            mode="intrinsic",
            file_name="unions",
            filters=list(BANDS),
            filters_full_names=GALSBI_FULL_NAMES,
            reference_band="r",
            gals_mag_min=0.0,
            gals_mag_max=R_MAX,
            lum_fct_z_max=Z_MAX,
            healpix_map=healpix_map,
            nside_sampling=GALSBI_NSIDE,
            extinction_map_file_name=None,
            templates_int_tables_file_name=str(integrals_file),
            magnitude_calculation="table",
            catalog_precision=np.float64,
        )
        elapsed = time.perf_counter() - t
        return model.load_catalogs(combine=True)["ucat galaxies"], elapsed

    _, first_s = generate(_galsbi_pixels(0.0))
    _, overhead_s = generate(_galsbi_pixels(0.0))
    cat, wall_s = generate(_galsbi_pixels(area))
    area_used = int(np.count_nonzero(_galsbi_pixels(area))) * FULL_SKY_DEG2 / (12 * GALSBI_NSIDE**2)
    columns = {name: cat[name] for name in cat.dtype.names}
    catalog = {"z": columns["z"], "red": (columns["galaxy_type"] == 0).astype(np.int8)}
    for band in BANDS:
        catalog[f"mag_{band}"] = columns[f"int_mag {band}"]
    for key, name in (
        ("hlr", "int_r50_arcsec"),
        ("sersic_n", "sersic_n"),
        ("e1", "int_e1"),
        ("e2", "int_e2"),
    ):
        if name in columns:
            catalog[key] = columns[name]
    if "e1" in catalog:
        catalog["ellipticity"] = np.hypot(catalog["e1"], catalog["e2"])
    return {
        "version": f"galsbi {galsbi.__version__}",
        "wall_s": wall_s,
        "compile_s": first_s - overhead_s + pycosmo_s,
        "setup_s": tables_s,
        "threads": 1,
        "extra": [("per_call_overhead", overhead_s, "s")],
        "area": area_used,
        "catalog": catalog,
        "note": (
            f"Fischbacher+24 intrinsic, ABC posterior row 0, HEALPix nside {GALSBI_NSIDE} patch "
            "of whole pixels; unextincted; filters via self-built template-integral tables; "
            "wall time includes writing five per-band .cat files and the fixed per-call set-up "
            "(per_call_overhead, a one-pixel call); compile_time is first-call excess plus "
            "the cached PyCosmo.build; setup_time is the one-time table build; GalSBI warns that "
            "lum_fct_m_max=-4 truncates galaxies fainter than M=-2 (z < 0.01, negligible)."
        ),
        "columns": sorted(columns),
    }


# ---------------------------------------------------------------------------
# SkyPy
# ---------------------------------------------------------------------------

SKYPY_M_LIM = 26.5
SKYPY_CONFIG = """
cosmology: !astropy.cosmology.FlatLambdaCDM
  H0: 70
  Om0: 0.3
z_range: !numpy.linspace [0.0, {z_max}, 121]
tables:
  blue:
    z, M: !skypy.galaxies.schechter_lf
      redshift: $z_range
      M_star: !astropy.modeling.models.Linear1D [-0.9408582, -20.40492365]
      phi_star: !astropy.modeling.models.Exponential1D [0.00370253, -9.73804053]
      alpha: -1.3
      m_lim: {m_lim}
      sky_area: $sky_area
      cosmology: $cosmology
    coeff: !skypy.galaxies.spectrum.dirichlet_coefficients
      redshift: $blue.z
      alpha0: [2.079, 3.524, 1.917, 1.992, 2.536]
      alpha1: [2.265, 3.862, 1.921, 1.685, 2.480]
      weight: [3.47e+09, 3.31e+06, 2.13e+09, 1.64e+10, 1.01e+09]
    stellar_mass: !skypy.galaxies.spectrum.kcorrect.stellar_mass
      coefficients: $blue.coeff
      magnitudes: $blue.M
      filter: bessell-B
    mag_u, mag_g, mag_r, mag_i, mag_z: !skypy.galaxies.spectrum.kcorrect.apparent_magnitudes
      coefficients: $blue.coeff
      redshift: $blue.z
      filters: {filters}
      cosmology: $cosmology
      stellar_mass: $blue.stellar_mass
    physical_size: !skypy.galaxies.morphology.late_type_lognormal_size
      magnitude: $blue.M
      alpha: 0.21
      beta: 0.53
      gamma: -1.31
      M0: -20.52
      sigma1: 0.48
      sigma2: 0.25
    angular_size: !skypy.galaxies.morphology.angular_size
      physical_size: $blue.physical_size
      redshift: $blue.z
      cosmology: $cosmology
    ellipticity: !skypy.galaxies.morphology.beta_ellipticity
      e_ratio: 0.5
      e_sum: 1.0
      size: !numpy.size [$blue.z]
  red:
    z, M: !skypy.galaxies.schechter_lf
      redshift: $z_range
      M_star: !astropy.modeling.models.Linear1D [-0.70798041, -20.37196157]
      phi_star: !astropy.modeling.models.Exponential1D [0.0035097, -1.41649625]
      alpha: -0.5
      m_lim: {m_lim}
      sky_area: $sky_area
      cosmology: $cosmology
    coeff: !skypy.galaxies.spectrum.dirichlet_coefficients
      redshift: $red.z
      alpha0: [2.461, 2.358, 2.568, 2.268, 2.402]
      alpha1: [2.410, 2.340, 2.200, 2.540, 2.464]
      weight: [3.84e+09, 1.57e+06, 3.91e+08, 4.66e+10, 3.03e+07]
    stellar_mass: !skypy.galaxies.spectrum.kcorrect.stellar_mass
      coefficients: $red.coeff
      magnitudes: $red.M
      filter: bessell-B
    mag_u, mag_g, mag_r, mag_i, mag_z: !skypy.galaxies.spectrum.kcorrect.apparent_magnitudes
      coefficients: $red.coeff
      redshift: $red.z
      filters: {filters}
      cosmology: $cosmology
      stellar_mass: $red.stellar_mass
    physical_size: !skypy.galaxies.morphology.early_type_lognormal_size
      magnitude: $red.M
      a: 0.6
      b: -4.63
      M0: -20.52
      sigma1: 0.48
      sigma2: 0.25
    angular_size: !skypy.galaxies.morphology.angular_size
      physical_size: $red.physical_size
      redshift: $red.z
      cosmology: $cosmology
    ellipticity: !skypy.galaxies.morphology.beta_ellipticity
      e_ratio: 0.5
      e_sum: 1.0
      size: !numpy.size [$red.z]
"""


def run_skypy(area: float, out: Path) -> dict:
    """Generate the catalogue with a SkyPy pipeline of Herbel et al. red and blue populations.

    Schechter luminosity functions (absolute-magnitude band: Bessell B) sampled to a
    deep apparent limit, kcorrect-v4 template spectra with Dirichlet coefficients,
    stellar masses matched to the sampled B-band absolute magnitudes, and apparent
    magnitudes in the five UNIONS speclite filters; the r < 24.5 cut is applied
    afterwards.  Reads only data shipped with ``skypy`` and ``speclite``.
    """
    import astropy.units as u
    import skypy
    from skypy.galaxies.spectrum import kcorrect
    from skypy.pipeline import Pipeline
    from skypy.pipeline._config import SkyPyLoader

    # The kcorrect templates start at ~91 A; below that the filter convolution is
    # undefined for u at z > 2.3.  Zero flux there stands in for the Lyman limit.
    wave = kcorrect.wavelength
    kcorrect.wavelength = np.concatenate([[1.0, wave[0].value - 1e-3] * wave.unit, wave])
    kcorrect.templates = np.concatenate([np.zeros((kcorrect.templates.shape[0], 2)) * kcorrect.templates.unit, kcorrect.templates], axis=1)

    text = SKYPY_CONFIG.format(z_max=Z_MAX, m_lim=SKYPY_M_LIM, filters=json.dumps(list(FILTERS.values())))
    (out / "skypy_pipeline.yml").write_text(text)

    def generate(sky_area: float) -> tuple[dict, float]:
        config = SkyPyLoader.load(text)
        config["parameters"] = {"sky_area": sky_area * u.deg**2}
        pipe = Pipeline(config)
        t = time.perf_counter()
        pipe.execute()
        elapsed = time.perf_counter() - t
        return pipe.state, elapsed

    _, first_s = generate(0.01)
    state, wall_s = generate(area)
    tables = [state["red"], state["blue"]]
    keep = np.concatenate([np.asarray(t["mag_r"]) < R_MAX for t in tables])

    def column(name: str) -> np.ndarray:
        return np.concatenate([np.asarray(t[name], dtype=float) for t in tables])[keep]

    distmod = state["cosmology"].distmod
    max_b_apparent = float(max(
        (np.asarray(t["M"]) + distmod(np.asarray(t["z"])).value)[np.asarray(t["mag_r"]) < R_MAX].max()
        for t in tables
    ))
    catalog = {"z": column("z"), "red": np.concatenate([np.ones(len(state["red"])), np.zeros(len(state["blue"]))])[keep].astype(np.int8)}
    for band in BANDS:
        catalog[f"mag_{band}"] = column(f"mag_{band}")
    catalog["hlr"] = np.rad2deg(column("angular_size")) * 3600.0
    catalog["ellipticity"] = column("ellipticity")
    return {
        "version": f"skypy {skypy.__version__}",
        "wall_s": wall_s,
        "compile_s": first_s,
        "area": area,
        "catalog": catalog,
        "threads": 1,
        "note": (
            f"Herbel+17 red/blue Schechter LFs (Bessell B), kcorrect-v4 templates with Dirichlet "
            f"coefficients, sampled to B_apparent < {SKYPY_M_LIM} (no k-correction) then cut at "
            f"mag_r < {R_MAX}; wall time covers the whole pipeline including the "
            f"{int(sum(len(t) for t in tables))} galaxies sampled before the r cut; "
            "M*(z) and phi*(z) are the linear/exponential Herbel+17 fits extrapolated to z=6; "
            "ellipticity from beta(e_ratio=0.5, e_sum=1); no Sersic index; compile_time is a "
            "0.01 deg2 first call."
        ),
        "extra": [
            ("n_sampled_before_r_cut", int(sum(len(t) for t in tables)), "galaxies"),
            ("max_B_apparent_among_selected", max_b_apparent, "mag"),
        ],
    }

# ---------------------------------------------------------------------------
# DSPS / diffsky
# ---------------------------------------------------------------------------

DSPS_SSP_FILE = SCRATCH / "data" / "dsps" / "ssp_data_fsps_v3.2_lgmet_age.h5"
DSPS_N_Z_PHOT = 40
DSPS_BLOCK = 8192
DSPS_MAX_HALOS_PER_LIGHTCONE = 150_000
DSPS_CALIBRATION_AREA = 0.001
# (z_min, z_max, log10 of minimum halo mass): the r < 24.5 sample needs deeper halos at low z.
DSPS_SLICES = ((0.01, 0.3, 9.5), (0.3, 0.6, 10.2), (0.6, 1.0, 10.5), (1.0, Z_MAX, 11.0))
DSPS_HALO_FIELDS = (
    "z_obs", "t_obs", "mah_params", "logmp_obs", "sat_weight", "t_infall",
    "logmp_infall", "logmhost_infall", "is_central", "halo_indx",
)


def _dsps_blocks(lc_data, block: int):
    """Yield ``(padded_lc_data, n_real, index)`` blocks of exactly ``block`` halos.

    Halos are sorted by host so each host and its satellites stay together;
    blocks end on host boundaries and are padded with self-hosted copies of the
    first halo, so every block has the same shape and JAX compiles once.
    """
    import jax

    host = np.asarray(lc_data.halo_indx)
    order = np.argsort(host, kind="stable")
    position = np.empty_like(order)
    position[order] = np.arange(order.size)
    starts = np.flatnonzero(np.diff(host[order], prepend=-1))
    start = 0
    while start < order.size:
        end = starts[np.searchsorted(starts, start + block, side="right") - 1] if start + block < order.size else order.size
        if end <= start:
            raise RuntimeError("a host and its satellites exceed one block")
        idx = order[start:end]
        n_pad = block - idx.size
        take = np.concatenate([idx, np.full(n_pad, idx[0])])
        local_host = np.concatenate([position[host[idx]] - start, idx.size + np.arange(n_pad)])
        fields = {f: jax.tree_util.tree_map(lambda x: x[take], getattr(lc_data, f)) for f in DSPS_HALO_FIELDS}
        fields["halo_indx"] = local_host
        fields["is_central"] = np.where(np.arange(block) < idx.size, fields["is_central"], 1)
        yield lc_data._replace(**fields), idx.size, idx
        start = end


def _dsps_pass(area: float, calibration: list[float], ssp_data, tcurves, z_phot_table) -> dict:
    """Run every redshift slice over ``area`` deg2 and return the stacked galaxies.

    Each slice is split into lightcones of at most ``DSPS_MAX_HALOS_PER_LIGHTCONE``
    halos (area per lightcone from the calibration halo density), and each lightcone
    goes through diffsky ``mc_lc_phot`` in fixed-size blocks.
    """
    import jax
    from diffsky.experimental import mc_phot
    from diffsky.lc_generators import lc_data_phot
    from jax import random as jran

    key = jran.key(0)
    out = {"z": [], "mags": [], "is_central": [], "logmp": [], "slice": []}
    for i, ((z_lo, z_hi, lgmp_min), density) in enumerate(zip(DSPS_SLICES, calibration)):
        n_chunks = int(np.ceil(area * density / (0.7 * DSPS_MAX_HALOS_PER_LIGHTCONE)))
        for j in range(n_chunks):
            key_chunk = jran.fold_in(key, 1000 * i + j)
            lc_data = lc_data_phot.mc_lc_data_phot(
                key_chunk, z_lo, z_hi, lgmp_min, lgmp_min, area / n_chunks, ssp_data, tcurves, z_phot_table
            )
            for block_data, n_real, idx in _dsps_blocks(lc_data, DSPS_BLOCK):
                results, _, _ = mc_phot.mc_lc_phot(key_chunk, block_data, 1)
                mags = np.asarray(jax.block_until_ready(results.obs_mags))[:n_real]
                out["mags"].append(mags)
                out["z"].append(np.asarray(lc_data.z_obs)[idx])
                out["is_central"].append(np.asarray(lc_data.is_central)[idx])
                out["logmp"].append(np.asarray(lc_data.logmp_obs)[idx])
                out["slice"].append(np.full(n_real, i))
    return {k: np.concatenate(v) for k, v in out.items()}


def run_dsps(area: float, out: Path) -> dict:
    """Generate the catalogue with diffsky's Monte Carlo halo lightcone and DSPS photometry.

    ``mc_lc_data_phot`` draws host and sub halos with diffmah assembly histories on a
    lightcone and tabulates SSP magnitudes in the UNIONS transmission curves;
    ``mc_lc_phot`` assigns diffstar star-formation histories, metallicities, dust and
    burst components, merges satellites, and returns observed-frame AB magnitudes.
    The lightcone is cut into redshift slices with a halo-mass floor that rises
    with redshift.  Reads the DSPS SSP file ``ssp_data_fsps_v3.2_lgmet_age.h5``
    (NERSC download).  Runs on the default JAX backend.
    """
    import diffsky
    import dsps
    import jax
    from diffsky.lc_generators import lc_data_phot
    from dsps.data_loaders.defaults import TransmissionCurve
    from jax import random as jran

    jax.config.update("jax_compilation_cache_dir", str(out / "jax_cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    ssp_data = dsps.load_ssp_templates(fn=str(DSPS_SSP_FILE))
    curves = _filter_curves()
    tcurves = namedtuple("TransmissionCurves", BANDS)(*[TransmissionCurve(*curves[b]) for b in BANDS])
    z_phot_table = np.linspace(DSPS_SLICES[0][0], Z_MAX, DSPS_N_Z_PHOT)
    calibration = []
    for i, (z_lo, z_hi, lgmp_min) in enumerate(DSPS_SLICES):
        lc = lc_data_phot.mc_lc_data_phot(
            jran.key(i), z_lo, z_hi, lgmp_min, lgmp_min, DSPS_CALIBRATION_AREA, ssp_data, tcurves, z_phot_table
        )
        calibration.append(lc.z_obs.size / DSPS_CALIBRATION_AREA)

    t = time.perf_counter()
    _dsps_pass(area, calibration, ssp_data, tcurves, z_phot_table)
    first_s = time.perf_counter() - t
    t = time.perf_counter()
    galaxies = _dsps_pass(area, calibration, ssp_data, tcurves, z_phot_table)
    wall_s = time.perf_counter() - t

    mags = galaxies["mags"]
    keep = mags[:, BANDS.index("r")] < R_MAX
    catalog = {"z": galaxies["z"][keep], "is_central": galaxies["is_central"][keep].astype(np.int8)}
    for j, band in enumerate(BANDS):
        catalog[f"mag_{band}"] = mags[keep, j]
    margins = {
        i: float(galaxies["logmp"][keep & (galaxies["slice"] == i)].min()) - lgmp_min
        for i, (_, _, lgmp_min) in enumerate(DSPS_SLICES)
        if np.any(keep & (galaxies["slice"] == i))
    }
    return {
        "version": f"diffsky {diffsky.__version__}, dsps {dsps.__version__}",
        "wall_s": wall_s,
        "compile_s": first_s - wall_s,
        "area": area,
        "catalog": catalog,
        "threads": int(os.environ.get("OMP_NUM_THREADS", 1)),
        "note": (
            f"diffsky mc_lc_data_phot + mc_lc_phot on backend {jax.default_backend()}, default "
            f"parameters, PLANCK15, FSPS v3.2 SSPs, redshift slices (z_min, z_max, log10 Mp_min) "
            f"{DSPS_SLICES}, {mags.shape[0]} galaxies simulated before the r cut; wall time is the "
            "second of two identical-key passes (same array shapes, programs read back from a run-local "
            f"persistent compilation cache), compile_time is first minus second "
            f"(lightcone draws recompile for every new halo count); blocks of {DSPS_BLOCK} halos; "
            "halo_mass_margin_slice<i> is the smallest log10(Mp) of an r-selected galaxy above its slice "
            "floor (a margin near 0 means the floor truncates the sample)."
        ),
        "extra": [
            ("n_simulated_before_r_cut", int(mags.shape[0]), "galaxies"),
            *[(f"halo_mass_margin_slice{i}", m, "dex") for i, m in margins.items()],
        ],
    }


# ---------------------------------------------------------------------------
# photerr and pzflow: noise model and flow sampler, fed by the SkyPy catalogue
# ---------------------------------------------------------------------------

N_TABLE = 1_000_000
N_TRAIN = 100_000
UNIONS_M5 = {"u": 24.2, "g": 24.9, "r": 24.7, "i": 23.9, "z": 23.6}
PZFLOW_EPOCHS = 20


def _skypy_table(n_rows: int) -> "pd.DataFrame":
    """Return ``n_rows`` shuffled rows (z and five magnitudes) of the 10 deg2 SkyPy catalogue.

    Magnitudes are capped at 40: SkyPy templates carry no flux below the Lyman limit,
    so the u band of z > 4 galaxies is infinite.
    """
    import pandas as pd

    path = SCRATCH / "competitors" / "skypy_10deg2.npz"
    data = np.load(path)
    frame = pd.DataFrame({"redshift": data["z"], **{b: np.minimum(data[f"mag_{b}"], 40.0) for b in BANDS}})
    return frame.sample(n=n_rows, random_state=0).reset_index(drop=True)


def run_photerr(area: float, out: Path) -> dict:
    """Time ``photerr`` error models on 10^6 SkyPy magnitudes.

    Runs ``LsstErrorModel`` (LSST bands u g r i z y; only the five present in the
    table are perturbed) and a UNIONS-depth ``ErrorModel`` (5-sigma point-source
    depths u=24.2, g=24.9, r=24.7, i=23.9, z=23.6, one visit).  ``--area`` is
    ignored: the input is always the first 10^6 shuffled rows of the SkyPy catalogue
    ``competitors/skypy_10deg2.npz``.
    """
    import photerr

    table = _skypy_table(N_TABLE)
    lsst = photerr.LsstErrorModel()
    unions = photerr.ErrorModel(nYrObs=1.0, nVisYr=1.0, gamma=0.039, m5=UNIONS_M5)

    lsst(table, random_state=0)
    unions(table, random_state=0)
    t = time.perf_counter()
    lsst(table, random_state=1)
    lsst_s = time.perf_counter() - t
    t = time.perf_counter()
    noisy = unions(table, random_state=1)
    wall_s = time.perf_counter() - t
    catalog = {"z": table["redshift"].to_numpy()}
    for band in BANDS:
        catalog[f"mag_{band}"] = noisy[band].to_numpy()
        catalog[f"mag_err_{band}"] = noisy[f"{band}_err"].to_numpy()
    return {
        "version": f"photerr {photerr.__version__}",
        "problem": f"photometric errors for {N_TABLE} galaxies in 5 UNIONS bands",
        "wall_s": wall_s,
        "area": area,
        "catalog": catalog,
        "threads": 1,
        "note": (
            "UNIONS-depth photerr.ErrorModel (m5 5-sigma point-source, one visit, gamma 0.039, "
            f"sigmaSys 0.005) on {N_TABLE} SkyPy 10 deg2 rows; wall time is the steady "
            "second call after a warm-up call; saved magnitudes are the noisy ones; "
            "lsst_error_model_time is the same table through LsstErrorModel."
        ),
        "extra": [("lsst_error_model_time", lsst_s, "s")],
    }


def run_pzflow(area: float, out: Path) -> dict:
    """Train a ``pzflow`` flow on 10^5 SkyPy rows and sample 10^6 rows.

    The flow models (redshift, u, g, r, i, z) with the default
    ShiftBounds -> RollingSplineCoupling bijector.  Sampling is timed on the second of
    two identical calls so JIT compilation is excluded; training is timed on a
    ``PZFLOW_EPOCHS``-epoch call after a one-epoch warm-up call.  ``--area`` is ignored.
    """
    import pzflow
    from pzflow import Flow

    columns = ["redshift", *BANDS]
    table = _skypy_table(N_TABLE)
    train = table.iloc[:N_TRAIN]
    flow = Flow(columns)
    t = time.perf_counter()
    flow.train(train, epochs=1, verbose=False)
    warmup_train_s = time.perf_counter() - t
    t = time.perf_counter()
    losses = flow.train(train, epochs=PZFLOW_EPOCHS, verbose=False)
    train_s = time.perf_counter() - t
    t = time.perf_counter()
    flow.sample(N_TABLE, seed=0)
    first_sample_s = time.perf_counter() - t
    t = time.perf_counter()
    samples = flow.sample(N_TABLE, seed=1)
    wall_s = time.perf_counter() - t
    catalog = {"z": samples["redshift"].to_numpy()}
    for band in BANDS:
        catalog[f"mag_{band}"] = samples[band].to_numpy()
    return {
        "version": f"pzflow {pzflow.__version__}",
        "problem": f"train on {N_TRAIN} rows, sample {N_TABLE} rows of (z, u, g, r, i, z)",
        "wall_s": wall_s,
        "compile_s": first_sample_s - wall_s + warmup_train_s,
        "area": area,
        "catalog": catalog,
        "threads": int(os.environ.get("OMP_NUM_THREADS", 1)),
        "note": (
            f"Flow(redshift,u,g,r,i,z) default bijector, trained {PZFLOW_EPOCHS} epochs on "
            f"{N_TRAIN} SkyPy rows (batch 1024, adam 1e-3), then {N_TABLE} samples; wall time is "
            "the steady sampling call; compile_time is the one-epoch warm-up training call plus "
            "first-sample excess; train_time is the 20-epoch call and may include re-compilation."
        ),
        "extra": [
            ("train_time", train_s, "s"),
            ("final_train_loss", float(losses[-1]), "nats"),
        ],
    }

# ---------------------------------------------------------------------------
# pop-cosmos
# ---------------------------------------------------------------------------

POPCOSMOS_ROOT = SCRATCH / "popcosmos_src"
POPCOSMOS_DRAWS_PER_UNIT_AREA = 100_000
POPCOSMOS_CHUNK = 100_000
POPCOSMOS_BANDS = {"u": 0, "g": 1, "r": 2, "i": 3, "z": 4}


def run_popcosmos(area: float, out: Path) -> dict:
    """Draw noiseless galaxies from the pop-cosmos Thorp+25 model and keep ``r < 24.5``.

    Loads ``catalogueModelT25.pt`` (public GitHub ``Cosmo-Pop/pop-cosmos``, weights in
    ``trained_models/``), pushes ``POPCOSMOS_DRAWS_PER_UNIT_AREA * area`` base draws
    through the diffusion population model, converts SPS parameters to the
    emulator inputs, and evaluates the Speculator/Photulator COSMOS-band emulators plus
    emission-line offsets.  The model is a normalised density over galaxies, not a
    number-density model, so ``area`` only scales the number of draws.  COSMOS bands
    are the closest built-ins: CFHT MegaCam u, HSC g, HSC r (for CFHT r), HSC i (for
    Pan-STARRS i), HSC z.
    """
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    model = torch.load(POPCOSMOS_ROOT / "pop-cosmos" / "trained_models" / "catalogueModelT25.pt",
                       map_location="cpu", weights_only=False)
    n_draws = int(POPCOSMOS_DRAWS_PER_UNIT_AREA * area)

    def generate(n: int) -> tuple[np.ndarray, np.ndarray]:
        z_parts, mag_parts = [], []
        with torch.no_grad():
            for start in range(0, n, POPCOSMOS_CHUNK):
                m = min(POPCOSMOS_CHUNK, n - start)
                phi = model.population_model.forward(torch.randn(m, model.n_params))
                phi[:, 1:] = torch.nan_to_num(phi[:, 1:], posinf=5.0, neginf=-5.0)
                phi[:, 0] = torch.nan_to_num(phi[:, 0], posinf=100.0, neginf=-100.0)
                theta = model.phi2theta(phi)
                params = model.emulator_parameter_transform(theta)
                lines = model.emission_line_flux_emulator(params)
                nmgy = 10 ** ((22.5 - model.flux_emulator.magnitudes(params[:, 1:], theta[:, :1])) / 2.5)
                nmgy = nmgy + torch.sum(model.emline_offsets * lines, dim=-1)
                maggies = nmgy * model.zero_points * 1e-9
                z_parts.append(theta[:, -1].numpy())
                mag_parts.append((-2.5 * torch.log10(maggies[:, list(POPCOSMOS_BANDS.values())])).numpy())
        return np.concatenate(z_parts), np.concatenate(mag_parts)

    torch.manual_seed(0)
    t = time.perf_counter()
    generate(10_000)
    first_s = time.perf_counter() - t
    t = time.perf_counter()
    z, mags = generate(n_draws)
    wall_s = time.perf_counter() - t
    keep = mags[:, POPCOSMOS_BANDS["r"]] < R_MAX
    catalog = {"z": z[keep]}
    for band, j in POPCOSMOS_BANDS.items():
        catalog[f"mag_{band}"] = mags[keep, j]
    return {
        "version": "pop-cosmos Thorp+25 (catalogueModelT25.pt)",
        "problem": f"{n_draws} noiseless draws, r < {R_MAX} kept (draws = {POPCOSMOS_DRAWS_PER_UNIT_AREA} x area, not a physical area)",
        "wall_s": wall_s,
        "compile_s": first_s,
        "area": area,
        "n_draws": n_draws,
        "catalog": catalog,
        "threads": torch.get_num_threads(),
        "note": (
            f"{n_draws} base draws (draws = {POPCOSMOS_DRAWS_PER_UNIT_AREA} x area; the model has no "
            f"absolute number density) through diffusion population model + Photulator COSMOS "
            f"emulators + emission-line offsets, noiseless; cut HSC r < {R_MAX}; saved galaxies are "
            "the r-selected subset of the draws; compile_time is a 10k-draw warm-up call."
        ),
        "extra": [("n_draws", n_draws, "draws"), ("draws_per_second", n_draws / wall_s, "draws/s")],
    }

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

RUNNERS = {"galsbi": run_galsbi, "skypy": run_skypy, "dsps": run_dsps, "photerr": run_photerr, "pzflow": run_pzflow, "popcosmos": run_popcosmos}


def _rows(code: str, area: float, result: dict, command: str) -> list[dict]:
    """Return the benchmark rows for one run."""
    ngal = int(result["catalog"]["z"].size)
    area_used = result.get("area", area)
    base = {
        "stage": "population",
        "code": code,
        "version": result["version"],
        "problem": result.get(
            "problem", f"intrinsic catalogue r<{R_MAX}, 0<z<{Z_MAX:g}, 5 UNIONS bands, {area_used:.4g} deg2"
        ),
        "hardware": _hardware(),
        "command": command,
        "note": result["note"],
    }
    metrics = [
        ("wall_time", result["wall_s"], "s"),
        ("compile_time", result.get("compile_s", 0.0), "s"),
        ("setup_time", result.get("setup_s", 0.0), "s"),
        ("n_galaxies", ngal, "galaxies"),
        ("galaxies_per_second", ngal / result["wall_s"], "galaxies/s"),
        ("median_redshift", float(np.median(result["catalog"]["z"])), "redshift"),
        ("area_generated", area_used, "deg2"),
        ("peak_rss", _peak_rss_mb(), "MB"),
        ("threads", result["threads"], "threads"),
        *result.get("extra", []),
    ]
    return [{**base, "metric": m, "value": v, "units": u} for m, v, u in metrics]


def main() -> None:
    """Run one ``(code, area)`` benchmark and write the JSON and npz outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--area", type=float, required=True, help="sky area in deg2")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = RUNNERS[args.code](args.area, args.out)
    stem = f"{args.code}_{args.area:g}deg2"
    np.savez_compressed(args.out / f"{stem}.npz", **result["catalog"])
    rows = _rows(args.code, args.area, result, " ".join(sys.argv))
    (args.out / f"{stem}.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(f"{row['metric']:>22s} {row['value']:.6g} {row['units']}")
    print("columns:", result.get("columns"))


if __name__ == "__main__":
    main()
