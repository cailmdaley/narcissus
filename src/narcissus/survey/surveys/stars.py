"""Real and simulated stars for image simulations: Gaia DR3/DR4 tables, bright-star loading, and ShapePipe Gaia files.

A simulated exposure whose stars follow the sky's stars selects PSF stars and triggers bright-star
masks the way real UNIONS data do. Gaia DR3 gives positions, proper motions, magnitudes, and colors
to G ≈ 21; offline HEALPix-indexed UNIONS tables (`gaia_dr3_unions.h5`, `gaia_dr3_colours_unions.h5`,
`gaia_dr4_unions.h5`) serve Slurm compute nodes without internet, with a reproducible TRILEGAL
fallback when no local Gaia file covers the sky.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy.spatial import cKDTree

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_EPOCH_MJD = 57388.5  # J2016.0
GAIA_COLUMNS = (
    "source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
    "bp_rp, ruwe, ipd_frac_multi_peak, non_single_star, classprob_dsc_combmod_star"
)
# Gaia DR3 G − r_SDSS as a polynomial in x = BP − RP (Riello et al. 2021, Table C.2; 0.0 < x < 4).
_G_MINUS_R = (-0.09837, 0.08592, 0.1907, -0.1701, 0.02263)

# Real-sky Gaia DR4 star classification rates across r = (<19, 19-20, 20-20.5, 20.5-21, 21-21.5, 21.5-22, 22-22.5):
# - BINARY_VETO_RATE: fraction of stellar-locus candidates vetoed by Gaia DR4 Cut A (`veto_cut_a != 0`),
#   measured across 15 real UNIONS tiles (16,258 candidates) and 104 exposures (342,206 starcat rows).
# - SINGLE_STAR_KEEP: fraction certified single by Gaia DR4 (`gaia_single == 1`) for PSF fitting.
# Disjoint by construction: BINARY_VETO_RATE + SINGLE_STAR_KEEP <= 1 in every bin; the remainder
# receives GAIA_BINARY = 2 in ShapePipe's exposure star selection while keeping STAR_FLAG = True.
# @sc [decision:images_and_psf.gaia_star_classification]
SINGLE_STAR_EDGES = (19.0, 20.0, 20.5, 21.0, 21.5, 22.0)
# @sc [decision:images_and_psf.gaia_star_classification]
BINARY_VETO_RATE = (0.030, 0.018, 0.008, 0.005, 0.003, 0.002, 0.000)
# @sc [decision:images_and_psf.gaia_star_classification]
SINGLE_STAR_KEEP = (0.960, 0.940, 0.880, 0.760, 0.380, 0.080, 0.010)
GAIA_LIMIT = 21.0  # G of the faintest sources
GAIA_DR4_EPOCH = 2017.5
GAIA_DR4_NSIDE = 64
GAIA_SINGLE_MIN_PM_SIGMA = 6.7
# Two sources of Gaia DR4 closer than this are one; closer than the next, a binary; closer than the last, neither is certainly single [arcsec].
# @sc [decision:images_and_psf.gaia_star_classification]
GAIA_SEPARATIONS = (0.4, 1.5, 4.0)
# Empirical Gaia DR4 BP - RP photometric noise [mag] and missing-color fraction vs G,
# measured against the UNIONS stellar locus across 1.7M Gaia DR4 stars and 40k UNIONS matches.
GAIA_BPRP_G_KNOTS = (16.0, 17.5, 18.25, 18.75, 19.25, 19.75, 20.25, 20.75)
GAIA_BPRP_NOISE_SIGMA = (0.008, 0.013, 0.021, 0.036, 0.061, 0.100, 0.175, 0.360)
GAIA_BPRP_MISSING_FRAC = (0.010, 0.0125, 0.0146, 0.0161, 0.0164, 0.0180, 0.0203, 0.0391)


def add_gaia_bprp_noise(
    g_mag: np.ndarray, bp_rp: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Add magnitude-dependent Gaia photometric noise and missing-color rate to ``bp_rp``.

    Preserves the underlying noiseless stellar colors in the truth catalog while giving ShapePipe's
    chromatic PSF model the noisy and occasionally missing Gaia ``BP - RP`` values it sees on data.
    """
    g = np.asarray(g_mag, dtype=np.float64)
    col = np.asarray(bp_rp, dtype=np.float64).copy()
    valid = np.isfinite(col) & np.isfinite(g)
    if not np.any(valid):
        return col
    sigma = np.interp(g[valid], GAIA_BPRP_G_KNOTS, GAIA_BPRP_NOISE_SIGMA)
    p_miss = np.interp(g[valid], GAIA_BPRP_G_KNOTS, GAIA_BPRP_MISSING_FRAC)
    noisy = col[valid] + rng.normal(0.0, sigma)
    miss = rng.random(len(noisy)) < p_miss
    noisy[miss] = np.nan
    col[valid] = noisy
    return col


def _gaia_dr4_pm_error(g_mag: np.ndarray) -> np.ndarray:
    """Typical Gaia DR4 proper-motion error along RA [mas/yr] at magnitude ``g_mag``."""
    z = 10.0 ** (0.4 * (np.maximum(np.asarray(g_mag, dtype=np.float64), 13.0) - 15.0))
    return 0.58 * 0.749e-3 * np.sqrt(40.0 + 800.0 * z + 30.0 * z**2)


def fetch_gaia_dr3(
    ra_min: float, ra_max: float, dec_min: float, dec_max: float, g_max: float = 21.5, strip_deg: float = 0.25
) -> pa.Table:
    """Gaia DR3 sources in an RA/Dec box brighter than ``g_max``, from the ESA archive's TAP service.
    The synchronous service returns at most 50,000 rows, so the box is queried in Dec strips of
    ``strip_deg``; a strip that hits the cap raises."""
    parts = []
    lo, hi = ra_min % 360.0, ra_max % 360.0
    in_ra = f"ra BETWEEN {lo} AND {hi}" if lo <= hi else f"(ra >= {lo} OR ra <= {hi})"
    for d0 in np.arange(dec_min, dec_max, strip_deg):
        d1 = min(d0 + strip_deg, dec_max)
        q = (
            f"SELECT {GAIA_COLUMNS} FROM gaiadr3.gaia_source "
            f"WHERE {in_ra} AND dec >= {d0} AND dec < {d1} "
            f"AND phot_g_mean_mag < {g_max}"
        )
        data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(GAIA_TAP, data=data), timeout=600) as r:
                    t = pacsv.read_csv(io.BytesIO(r.read()))
                break
            except urllib.error.HTTPError:
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        if t.num_rows >= 50_000:
            raise RuntimeError(f"Gaia strip {d0:.2f}-{d1:.2f} hit the 50,000-row cap; use a smaller strip_deg")
        parts.append(t)
    return pa.concat_tables(parts)


def _g_minus_r(bp_rp: np.ndarray) -> np.ndarray:
    x = np.where(np.isfinite(bp_rp), np.clip(bp_rp, 0.0, 4.0), 1.0)
    return sum(c * x**i for i, c in enumerate(_G_MINUS_R))


def gaia_r_mag(g: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    """SDSS r magnitude from Gaia G and BP − RP, by the G − r relation of Riello et al. (2021). Sources without
    a colour take the median relation at BP − RP = 1."""
    return np.asarray(g, float) - _g_minus_r(bp_rp)


def gaia_g_from_r(r: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    """Gaia G magnitude from SDSS r and BP − RP, inverting `gaia_r_mag`."""
    return np.asarray(r, float) + _g_minus_r(bp_rp)


def propagate(ra, dec, pmra, pmdec, years):
    """Positions `years` after those given, from proper motions (mas/yr; missing as 0; `pmra` holds cos(dec))."""
    cos_d = np.maximum(np.cos(np.radians(dec)), 1e-6)
    ra2 = (ra + np.nan_to_num(np.asarray(pmra, float)) * years / 3.6e6 / cos_d) % 360.0
    return ra2, dec + np.nan_to_num(np.asarray(pmdec, float)) * years / 3.6e6


def _in_box(ra: np.ndarray, dec: np.ndarray, ra_min: float, ra_max: float, dec_min: float, dec_max: float) -> np.ndarray:
    ra_wrap = np.asarray(ra, float) % 360.0
    lo, hi = ra_min % 360.0, ra_max % 360.0
    if ra_max - ra_min >= 360.0:
        in_ra = np.ones(len(ra_wrap), dtype=bool)
    elif lo <= hi:
        in_ra = (ra_wrap >= lo) & (ra_wrap <= hi)
    else:
        in_ra = (ra_wrap >= lo) | (ra_wrap <= hi)
    return in_ra & (dec >= dec_min) & (dec <= dec_max)


def _healpix_box_pixels(nside: int, ra_min: float, ra_max: float, dec_min: float, dec_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Order-6 nested HEALPix pixels covering an RA/Dec box and their 1-pixel neighbor ring."""
    ra_grid = np.linspace(ra_min, ra_max, max(8, int(np.ceil((ra_max - ra_min) / 0.25)) + 1))
    dec_grid = np.linspace(dec_min, dec_max, max(8, int(np.ceil((dec_max - dec_min) / 0.25)) + 1))
    rr, dd = np.meshgrid(ra_grid, dec_grid)
    rr, dd = rr.ravel() % 360.0, np.clip(dd.ravel(), -90.0, 90.0)
    try:
        import hpgeom

        own = np.unique(hpgeom.angle_to_pixel(nside, rr, dd, nest=True))
        nbr = hpgeom.neighbors(nside, own, nest=True).ravel()
    except ImportError:
        import healpy as hp

        own = np.unique(hp.ang2pix(nside, rr, dd, nest=True, lonlat=True))
        nbr = hp.get_all_neighbours(nside, own, nest=True).ravel()
    pixels = np.union1d(own, nbr[nbr >= 0])
    return own, pixels


def read_gaia_hdf5(
    path: str | Path,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    g_max: float = 19.0,
    *,
    epoch: float = 2020.0,
) -> dict[str, np.ndarray]:
    """Read Gaia sources in an RA/Dec box from a HEALPix-indexed UNIONS HDF5 table offline.

    Supports ``gaia_dr3_unions.h5``, ``gaia_dr3_colours_unions.h5``, and ``gaia_dr4_unions.h5``.
    Raises ``ValueError`` when the table does not cover the requested box.
    """
    import h5py

    with h5py.File(path, "r") as table:
        nside = int(table.attrs["healpix_nside"])
        own, pixels = _healpix_box_pixels(nside, ra_min, ra_max, dec_min, dec_max)
        offsets = table["hpx6_offsets"][:]
        covered = table["footprint_pix6"][:] if "footprint_pix6" in table else np.flatnonzero(np.diff(offsets) > 0)
        if not np.isin(own, covered).all():
            raise ValueError(
                f"{path} does not cover RA {ra_min:.3f} to {ra_max:.3f}, Dec {dec_min:.3f} to {dec_max:.3f}"
            )
        slices = [slice(int(offsets[p]), int(offsets[p + 1])) for p in pixels if offsets[p + 1] > offsets[p]]
        if not slices:
            empty = np.empty(0, dtype=np.float64)
            return dict(ra=empty, dec=empty, phot_g_mean_mag=empty, bp_rp=empty)
        read = lambda col: np.concatenate([table[col][s] for s in slices])
        ra = read("ra").astype(np.float64)
        dec = read("dec").astype(np.float64)
        g = read("phot_g_mean_mag").astype(np.float64)
        bp_rp = read("bp_rp").astype(np.float64) if "bp_rp" in table else np.full(len(ra), np.nan)
        ref_epoch = float(table.attrs.get("ref_epoch", epoch))
        if abs(epoch - ref_epoch) > 1e-6 and "pmra" in table and "pmdec" in table:
            ra, dec = propagate(ra, dec, read("pmra"), read("pmdec"), epoch - ref_epoch)

    keep = _in_box(ra, dec, ra_min, ra_max, dec_min, dec_max) & np.isfinite(g) & (g < g_max)
    return dict(ra=ra[keep], dec=dec[keep], phot_g_mean_mag=g[keep], bp_rp=bp_rp[keep])


def read_gaia_npz(
    path: str | Path,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    g_max: float = 19.0,
) -> dict[str, np.ndarray]:
    """Read Gaia sources in an RA/Dec box from a local ``.npz`` star table."""
    with np.load(path) as z:
        ra = np.asarray(z["ra"] if "ra" in z.files else z["star_ra"], dtype=np.float64)
        dec = np.asarray(z["dec"] if "dec" in z.files else z["star_dec"], dtype=np.float64)
        g = np.asarray(z["phot_g_mean_mag"], dtype=np.float64)
        bp_rp = np.asarray(z["bp_rp"], dtype=np.float64) if "bp_rp" in z.files else np.full(len(ra), np.nan)
    keep = _in_box(ra, dec, ra_min, ra_max, dec_min, dec_max) & np.isfinite(g) & (g < g_max)
    return dict(ra=ra[keep], dec=dec[keep], phot_g_mean_mag=g[keep], bp_rp=bp_rp[keep])


def synthetic_bright_stars(
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    star_density: float,
    trilegal_feather: str | Path,
    rng: np.random.Generator,
    *,
    r_min: float = 7.0,
    r_max: float = 17.5,
) -> dict[str, np.ndarray]:
    """Reproducible offline bright stars drawn from a 10 deg² nine-band TRILEGAL field.

    Scales the bright-star surface density in ``[r_min, r_max)`` to ``star_density`` (the field's
    faint star density in ``17.5 <= r < 26.0`` [deg⁻²]) and assigns uniform positions on the sphere
    over ``[ra_min, ra_max] x [dec_min, dec_max]`` together with Gaia ``G``, ``BP − RP``, and
    five-band magnitudes.
    """
    from pyarrow import feather

    from narcissus.images.psf.chromatic import (
        star_bp_rp_from_bln,
        star_spectral_moments,
    )

    t = feather.read_table(trilegal_feather, columns=["u", "g", "r", "i", "Z"])
    r_all = t["r"].to_numpy().astype(np.float64)
    faint_density = float(np.sum((r_all >= 17.5) & (r_all < 26.0))) / 10.0
    bright_mask = (r_all >= r_min) & (r_all < r_max)
    bright_density = float(np.sum(bright_mask)) / 10.0
    if faint_density > 0.0:
        bright_density *= float(star_density) / faint_density

    sin_lo, sin_hi = np.sin(np.radians(dec_min)), np.sin(np.radians(dec_max))
    area_deg2 = (ra_max - ra_min) * (sin_hi - sin_lo) * (180.0 / np.pi)
    n = int(rng.poisson(max(bright_density * area_deg2, 0.0)))
    pool = np.flatnonzero(bright_mask)
    if n == 0 or len(pool) == 0:
        empty = np.empty(0, dtype=np.float64)
        return {k: empty for k in ("ra", "dec", "phot_g_mean_mag", "bp_rp", "star_r", "star_u", "star_g", "star_i", "star_z")}

    pick = pool[rng.integers(0, len(pool), n)]
    ra = rng.uniform(ra_min, ra_max, n) % 360.0
    dec = np.degrees(np.arcsin(rng.uniform(sin_lo, sin_hi, n)))
    u, g_m, r_m, i_m, z_m = (t[c].to_numpy()[pick].astype(np.float64) for c in ("u", "g", "r", "i", "Z"))
    b_ln, _ = star_spectral_moments(r_i=r_m - i_m, g_r=g_m - r_m)
    bp_rp = star_bp_rp_from_bln(b_ln, mag_r=r_m)
    g_gaia = gaia_g_from_r(r_m, bp_rp)
    return dict(
        ra=ra,
        dec=dec,
        phot_g_mean_mag=g_gaia,
        bp_rp=bp_rp,
        star_r=r_m,
        star_u=u,
        star_g=g_m,
        star_i=i_m,
        star_z=z_m,
    )


def _rate_at(rates: tuple[float, ...], mag: np.ndarray) -> np.ndarray:
    return np.asarray(rates)[np.searchsorted(SINGLE_STAR_EDGES, mag, side="right")]


def classify_gaia_stars(
    mag: np.ndarray, rng: np.random.Generator, unresolved: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Draw disjoint ``(is_binary, is_single)`` masks at the rates of real UNIONS stars in Gaia DR4.

    Binaries are vetoed from both `STAR_FLAG` and PSF fitting (`GAIA_BINARY = 1`), certified single
    stars train the PSF (`GAIA_BINARY = 0`), and stars in neither mask stay out of PSF training
    (`GAIA_BINARY = 2`) while keeping `STAR_FLAG = True`. The veto falls on the ``unresolved`` pairs
    first, and on other stars only where the rate exceeds the pairs' share at that magnitude.
    """
    m = np.asarray(mag, dtype=np.float64)
    pair = np.zeros(len(m), bool) if unresolved is None else np.asarray(unresolved, bool)
    at = np.searchsorted(SINGLE_STAR_EDGES, m, side="right")
    n = len(SINGLE_STAR_KEEP)
    share = (np.bincount(at, pair, n) / np.maximum(np.bincount(at, minlength=n), 1))[at]
    veto, keep = _rate_at(BINARY_VETO_RATE, m), _rate_at(SINGLE_STAR_KEEP, m)
    p_veto = np.where(pair, np.minimum(veto / np.maximum(share, 1e-12), 1), np.maximum(veto - share, 0) / np.maximum(1 - share, 1e-12))
    is_binary = rng.random(len(m)) < p_veto
    is_single = ~is_binary & (rng.random(len(m)) < keep / (1 - veto))
    return is_binary, is_single


def _unit_vectors(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], 1)


def write_gaia_catalogs(
    out_dir: str | Path,
    ra: np.ndarray,
    dec: np.ndarray,
    mag: np.ndarray,
    *,
    bp_rp: np.ndarray | None = None,
    unresolved: np.ndarray | None = None,
    bright_ra: np.ndarray | None = None,
    bright_dec: np.ndarray | None = None,
    bright_g: np.ndarray | None = None,
    bright_bp_rp: np.ndarray | None = None,
    seed: int = 0,
    binary_mag_limit: float = 22.5,
    bprp_noise: bool = True,
) -> tuple[Path, Path]:
    """Write ``gaia_stars.npz`` and ``gaia_binaries.npz`` for ShapePipe from simulated stars of r magnitude ``mag``.

    ``gaia_stars.npz`` holds every star brighter than Gaia's limit, with ``G`` from r and ``bp_rp``
    (including any bright ``G <= 17.5`` stars so `MASK_NATIVE` marks star bodies and halos), and
    ``bp_rp`` when it is provided. ``gaia_binaries.npz`` separates Gaia binaries (``ra``, ``dec``,
    vetoed from both `STAR_FLAG` and PSF training) from certified single stars (``single_ra``,
    ``single_dec``, used to train the PSF with the real-sky brightness distribution). ``unresolved``
    marks the sources that are two stars; a source with another one near it is a binary or not
    certainly single, by ``GAIA_SEPARATIONS``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)

    g_mag = gaia_g_from_r(mag, np.full(len(mag), np.nan) if bp_rp is None else np.asarray(bp_rp, dtype=np.float64))
    keep_star = g_mag < GAIA_LIMIT
    s_ra, s_dec, s_g = ra[keep_star], dec[keep_star], g_mag[keep_star]
    s_col = np.asarray(bp_rp, dtype=np.float64)[keep_star] if bp_rp is not None else None
    if bright_ra is not None and len(bright_ra):
        b_ra = np.asarray(bright_ra, dtype=np.float64)
        b_dec = np.asarray(bright_dec, dtype=np.float64)
        b_g = np.asarray(bright_g, dtype=np.float64)
        s_ra = np.concatenate([b_ra, s_ra])
        s_dec = np.concatenate([b_dec, s_dec])
        s_g = np.concatenate([b_g, s_g])
        if s_col is not None:
            b_col = np.asarray(bright_bp_rp, dtype=np.float64) if bright_bp_rp is not None else np.full(len(b_ra), np.nan)
            s_col = np.concatenate([b_col, s_col])

    star_path = out / "gaia_stars.npz"
    if s_col is not None and bprp_noise:
        s_col = add_gaia_bprp_noise(s_g, s_col, np.random.default_rng([seed, 19]))
    extra = dict(bp_rp=s_col) if s_col is not None else {}
    np.savez(star_path, ra=s_ra, dec=s_dec, phot_g_mean_mag=s_g, **extra)

    in_psf_range = (mag >= 17.5) & (mag < binary_mag_limit)
    p_ra, p_dec, p_mag = ra[in_psf_range], dec[in_psf_range], mag[in_psf_range]
    is_binary, is_single = classify_gaia_stars(
        p_mag, np.random.default_rng(seed), None if unresolved is None else np.asarray(unresolved)[in_psf_range]
    )
    if len(s_ra) > 1:
        # The nearest source is a star itself, where Gaia lists it.
        near = cKDTree(_unit_vectors(s_ra, s_dec)).query(_unit_vectors(p_ra, p_dec), k=2)[0]
        near = np.degrees(np.where(near[:, 0] < 1e-9, near[:, 1], near[:, 0])) * 3600
        listed = keep_star[in_psf_range]
        is_binary = listed & (is_binary | (near < GAIA_SEPARATIONS[1]))
        is_single = listed & is_single & ~is_binary & ~(near < GAIA_SEPARATIONS[2])
    else:
        listed = keep_star[in_psf_range]
        is_binary &= listed
        is_single &= listed & ~is_binary
    bin_path = out / "gaia_binaries.npz"
    np.savez(
        bin_path,
        ra=p_ra[is_binary],
        dec=p_dec[is_binary],
        single_ra=p_ra[is_single],
        single_dec=p_dec[is_single],
    )
    return star_path, bin_path


def stars_as_gaia_lists_them(path: str | Path, mag_limit: float = 22.5) -> dict[str, np.ndarray]:
    """Sources of r < ``mag_limit`` among a truth file's stars: ``ra``, ``dec``, ``mag``, ``unresolved``, and ``bp_rp`` where it has colors.

    A pair closer than Gaia resolves is one source at its center of light.
    """
    from astropy.wcs import WCS

    truth = np.load(path)
    x, y, mag = (truth[k].astype(float) for k in ("star_X", "star_Y", "star_MAG"))
    unresolved, second = np.zeros((2, len(mag)), bool)
    if "star_PAIR" in truth.files:
        i = np.flatnonzero(truth["star_PAIR"] > np.arange(len(mag)))  # each pair once, by its brighter star
        j = truth["star_PAIR"][i]
        close = np.hypot(x[i] - x[j], y[i] - y[j]) < GAIA_SEPARATIONS[0]
        i, j = i[close], j[close]
        light = 10 ** (-0.4 * np.stack([mag[i], mag[j]]))
        for at in (x, y):
            at[i] = (light * np.stack([at[i], at[j]])).sum(0) / light.sum(0)
        mag[i] = -2.5 * np.log10(light.sum(0))
        unresolved[i] = second[j] = True
    keep = (mag < mag_limit) & ~second
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], truth["centre"], [1, 1], [-1, 1]
    ra, dec = w.all_pix2world(np.stack([x[keep], y[keep]], 1) / 3600, 0).T
    out = dict(ra=ra, dec=dec, mag=mag[keep], unresolved=unresolved[keep])
    return out | ({"bp_rp": truth["star_BP_RP"][keep].astype(float)} if "star_BP_RP" in truth.files else {})


def _load_bright_stars(
    paths: list[str | Path] | tuple[str | Path, ...],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Concatenate bright-star ``.npz`` files into ``(ra, dec, g, bp_rp)`` arrays, deduplicating exact sky coords."""
    ras, decs, gs, cols = [], [], [], []
    for p in paths:
        with np.load(p) as z:
            ra = np.asarray(z["ra"] if "ra" in z.files else z["star_ra"], dtype=np.float64)
            dec = np.asarray(z["dec"] if "dec" in z.files else z["star_dec"], dtype=np.float64)
            g = np.asarray(z["phot_g_mean_mag"], dtype=np.float64)
            col = np.asarray(z["bp_rp"], dtype=np.float64) if "bp_rp" in z.files else np.full(len(ra), np.nan)
            ras.append(ra)
            decs.append(dec)
            gs.append(g)
            cols.append(col)
    if not ras:
        return None, None, None, None
    ra, dec, g, col = map(np.concatenate, (ras, decs, gs, cols))
    keys = np.round(ra, 6) * 1e9 + np.round(dec + 90.0, 6)
    _, unique = np.unique(keys, return_index=True)
    return ra[unique], dec[unique], g[unique], col[unique]


def write_gaia_dr4_h5(
    out_path: str | Path,
    ra: np.ndarray,
    dec: np.ndarray,
    mag: np.ndarray,
    *,
    bp_rp: np.ndarray | None = None,
    unresolved: np.ndarray | None = None,
    bright_ra: np.ndarray | None = None,
    bright_dec: np.ndarray | None = None,
    bright_g: np.ndarray | None = None,
    bright_bp_rp: np.ndarray | None = None,
    seed: int = 0,
    epoch: float = 2020.0,
    bprp_noise: bool = True,
) -> Path:
    """Write simulated stars brighter than ``GAIA_LIMIT`` in ShapePipe's HEALPix-indexed Gaia DR4 HDF5 format.

    Produces the exact schema read by ShapePipe's `gaia_zp` zero-point calibration, `str_handler`
    binary/single star classification, `native_detection` bright-star masks, `colour_term` PSF star
    colors, and `wcs_refine` astrometric refinement, so one file serves all Gaia inputs as on real
    tiles. Only stars brighter than ``GAIA_LIMIT`` (G < 21) are listed, so faint stars outside
    Gaia's limit are never certified single.
    """
    import h5py

    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    col = np.full(len(mag), np.nan, dtype=np.float64) if bp_rp is None else np.asarray(bp_rp, dtype=np.float64)
    g_mag = gaia_g_from_r(mag, col)
    keep = np.isfinite(g_mag) & (g_mag < GAIA_LIMIT)

    rng = np.random.default_rng(seed)
    unres = None if unresolved is None else np.asarray(unresolved, dtype=bool)[keep]
    is_bin, is_single = classify_gaia_stars(mag[keep], rng, unres)
    s_ra, s_dec, s_g, s_col = ra[keep], dec[keep], g_mag[keep], col[keep]

    if bright_ra is not None and len(bright_ra):
        b_ra = np.asarray(bright_ra, dtype=np.float64)
        b_dec = np.asarray(bright_dec, dtype=np.float64)
        b_g = np.asarray(bright_g, dtype=np.float64)
        b_col = np.asarray(bright_bp_rp, dtype=np.float64) if bright_bp_rp is not None else np.full(len(b_ra), np.nan)
        b_keep = np.isfinite(b_g) & (b_g < GAIA_LIMIT)
        b_ra, b_dec, b_g, b_col = b_ra[b_keep], b_dec[b_keep], b_g[b_keep], b_col[b_keep]
        s_ra = np.concatenate([b_ra, s_ra])
        s_dec = np.concatenate([b_dec, s_dec])
        s_g = np.concatenate([b_g, s_g])
        s_col = np.concatenate([b_col, s_col])
        is_bin = np.concatenate([np.zeros(len(b_ra), dtype=bool), is_bin])
        is_single = np.concatenate([np.ones(len(b_ra), dtype=bool), is_single])

    if bprp_noise:
        s_col = add_gaia_bprp_noise(s_g, s_col, np.random.default_rng([seed, 19]))

    n = len(s_ra)
    if n > 1:
        near = cKDTree(_unit_vectors(s_ra, s_dec)).query(_unit_vectors(s_ra, s_dec), k=2)[0]
        sep2 = np.degrees(near[:, 1]) * 3600.0
    else:
        sep2 = np.full(n, 999.0, dtype=np.float64)

    veto = (is_bin | (sep2 < GAIA_SEPARATIONS[1])).astype(np.uint8)
    blended = (is_bin | (sep2 < 2.0)).astype(np.int8)
    cert_single = is_single & (veto == 0) & (sep2 > GAIA_SEPARATIONS[2])

    pm_err = _gaia_dr4_pm_error(s_g)
    pm_mag = np.where(cert_single, 1.25 * GAIA_SINGLE_MIN_PM_SIGMA * pm_err, 0.5 * GAIA_SINGLE_MIN_PM_SIGMA * pm_err)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    pmra = (pm_mag * np.cos(theta)).astype(np.float32)
    pmdec = (pm_mag * np.sin(theta)).astype(np.float32)
    # Store positions at GAIA_DR4_EPOCH so propagation to `epoch` (2020.0) recovers drawn sky coordinates.
    ra_ref, dec_ref = propagate(s_ra, s_dec, pmra, pmdec, GAIA_DR4_EPOCH - epoch)

    nside = GAIA_DR4_NSIDE
    try:
        import hpgeom

        pix = hpgeom.angle_to_pixel(nside, ra_ref, dec_ref, nest=True) if n else np.empty(0, dtype=np.int64)
        own = np.unique(pix)
        nbr = hpgeom.neighbors(nside, own, nest=True).ravel() if len(own) else np.empty(0, dtype=np.int64)
    except ImportError:
        import healpy as hp

        pix = hp.ang2pix(nside, ra_ref, dec_ref, nest=True, lonlat=True) if n else np.empty(0, dtype=np.int64)
        own = np.unique(pix)
        nbr = hp.get_all_neighbours(nside, own, nest=True).ravel() if len(own) else np.empty(0, dtype=np.int64)

    order = np.argsort(pix, kind="stable")
    offsets = np.searchsorted(pix[order], np.arange(12 * nside**2 + 1, dtype=np.int64)).astype(np.int64)
    footprint = np.union1d(own, nbr[nbr >= 0]).astype(np.int64)

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.attrs["healpix_nside"] = nside
        h.attrs["healpix_order"] = 6
        h.attrs["healpix_scheme"] = "NESTED"
        h.attrs["ref_epoch"] = GAIA_DR4_EPOCH
        h.attrs["gaia_release"] = "DR4"
        h["hpx6_offsets"] = offsets
        h["footprint_pix6"] = footprint
        h["ra"] = ra_ref[order].astype(np.float64)
        h["dec"] = dec_ref[order].astype(np.float64)
        h["phot_g_mean_mag"] = s_g[order].astype(np.float32)
        h["bp_rp"] = s_col[order].astype(np.float32)
        h["pmra"] = pmra[order]
        h["pmdec"] = pmdec[order]
        h["sep2_arcsec"] = sep2[order].astype(np.float32)
        h["veto_cut_a"] = veto[order]
        h["blended"] = blended[order]
        h["nss_flags"] = np.zeros(n, dtype=np.uint8)
        h["source_id"] = np.arange(1, n + 1, dtype=np.int64)
    return path


def write_gaia_dr4_from_truth(
    truth_paths: list[str | Path] | tuple[str | Path, ...],
    out_path: str | Path,
    *,
    seed: int = 0,
    bright_stars_paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    mag_limit: float = 22.5,
    bprp_noise: bool = True,
) -> Path:
    """Write ``gaia_dr4.h5`` directly from truth and bright-star ``.npz`` files."""
    parts = [stars_as_gaia_lists_them(f, mag_limit) for f in truth_paths]
    stars = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    bra, bdec, bg, bcol = _load_bright_stars(list(bright_stars_paths)) if bright_stars_paths else (None, None, None, None)
    return write_gaia_dr4_h5(
        out_path,
        **stars,
        bright_ra=bra,
        bright_dec=bdec,
        bright_g=bg,
        bright_bp_rp=bcol,
        seed=seed,
        bprp_noise=bprp_noise,
    )


def write_gaia_from_truth(
    truth_paths: list[str | Path] | tuple[str | Path, ...],
    out_dir: str | Path,
    *,
    seed: int = 0,
    bright_stars_paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    binary_mag_limit: float = 22.5,
    bprp_noise: bool = True,
) -> tuple[Path, Path]:
    """Write ShapePipe ``gaia_stars.npz`` and ``gaia_binaries.npz`` directly from truth and bright-star ``.npz`` files."""
    parts = [stars_as_gaia_lists_them(f, binary_mag_limit) for f in truth_paths]
    stars = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    bra, bdec, bg, bcol = _load_bright_stars(list(bright_stars_paths)) if bright_stars_paths else (None, None, None, None)
    return write_gaia_catalogs(
        out_dir,
        **stars,
        bright_ra=bra,
        bright_dec=bdec,
        bright_g=bg,
        bright_bp_rp=bcol,
        seed=seed,
        binary_mag_limit=binary_mag_limit,
        bprp_noise=bprp_noise,
    )
