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


def propagate(ra, dec, pmra, pmdec, mjd):
    """Positions at ``mjd`` from Gaia's J2016.0 positions and proper motions (mas/yr; missing as 0)."""
    dt = (mjd - GAIA_EPOCH_MJD) / 365.25
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    dec2 = np.asarray(dec, float) + pmdec * dt / 3.6e6
    ra2 = np.asarray(ra, float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec2))
    return ra2, dec2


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
            dt = epoch - ref_epoch
            cos_d = np.maximum(np.cos(np.radians(dec)), 1e-6)
            ra = (ra + np.nan_to_num(read("pmra").astype(np.float64)) * dt / 3.6e6 / cos_d) % 360.0
            dec = dec + np.nan_to_num(read("pmdec").astype(np.float64)) * dt / 3.6e6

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


def binary_veto_fraction(mag: np.ndarray) -> np.ndarray:
    """Real-sky Gaia DR4 binary veto fraction (`veto_cut_a`) on stellar-locus stars at r magnitude ``mag``."""
    return np.asarray(BINARY_VETO_RATE)[np.searchsorted(SINGLE_STAR_EDGES, np.asarray(mag, float), side="right")]


def single_star_keep_fraction(mag: np.ndarray) -> np.ndarray:
    """Real-sky fraction of stars certified single by Gaia DR4 (`gaia_single`) at r magnitude ``mag``."""
    return np.asarray(SINGLE_STAR_KEEP)[np.searchsorted(SINGLE_STAR_EDGES, np.asarray(mag, float), side="right")]


def classify_gaia_stars(mag: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw disjoint ``(is_binary, is_single)`` masks matching real UNIONS Gaia DR4 rates.

    Binaries (`is_binary`) are vetoed from both `STAR_FLAG` and PSF fitting (`GAIA_BINARY = 1`).
    Certified single stars (`is_single`) train the PSF (`GAIA_BINARY = 0`). Stars in neither mask
    stay out of PSF training (`GAIA_BINARY = 2`) while keeping `STAR_FLAG = True`.
    """
    m = np.asarray(mag, dtype=np.float64)
    u = rng.random(len(m))
    p_bin = binary_veto_fraction(m)
    p_single = single_star_keep_fraction(m)
    is_binary = u < p_bin
    is_single = (~is_binary) & (u < p_bin + p_single)
    return is_binary, is_single


def write_gaia_catalogs(
    out_dir: str | Path,
    ra: np.ndarray,
    dec: np.ndarray,
    mag: np.ndarray,
    *,
    bp_rp: np.ndarray | None = None,
    bright_ra: np.ndarray | None = None,
    bright_dec: np.ndarray | None = None,
    bright_g: np.ndarray | None = None,
    bright_bp_rp: np.ndarray | None = None,
    seed: int = 0,
    star_mag_limit: float = 21.0,
    binary_mag_limit: float = 22.5,
) -> tuple[Path, Path]:
    """Write ``gaia_stars.npz`` and ``gaia_binaries.npz`` for ShapePipe from simulated stars.

    ``gaia_stars.npz`` holds every star brighter than ``star_mag_limit`` (including any bright
    ``G <= 17.5`` stars so `MASK_NATIVE` marks star bodies and halos) and ``bp_rp`` when ``bp_rp``
    is provided. ``gaia_binaries.npz`` separates Gaia binaries (``ra``, ``dec``, vetoed from both
    `STAR_FLAG` and PSF training) from certified single stars (``single_ra``, ``single_dec``, used
    to train the PSF with the real-sky brightness distribution).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)

    keep_star = mag < star_mag_limit
    s_ra, s_dec, s_g = ra[keep_star], dec[keep_star], mag[keep_star]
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
    extra = dict(bp_rp=s_col) if s_col is not None else {}
    np.savez(star_path, ra=s_ra, dec=s_dec, phot_g_mean_mag=s_g, **extra)

    in_psf_range = (mag >= 17.5) & (mag < binary_mag_limit)
    p_ra, p_dec, p_mag = ra[in_psf_range], dec[in_psf_range], mag[in_psf_range]
    is_binary, is_single = classify_gaia_stars(p_mag, np.random.default_rng(seed))
    bin_path = out / "gaia_binaries.npz"
    np.savez(
        bin_path,
        ra=p_ra[is_binary],
        dec=p_dec[is_binary],
        single_ra=p_ra[is_single],
        single_dec=p_dec[is_single],
    )
    return star_path, bin_path


def truth_stars_radec(path: str | Path, mag_limit: float = 21.0) -> np.ndarray:
    """Return ``(ra, dec, mag[, bp_rp])`` for stars brighter than ``mag_limit`` in a truth ``.npz``."""
    from astropy.wcs import WCS

    truth = np.load(path)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], truth["centre"], [1, 1], [-1, 1]
    bright = truth["star_MAG"] < mag_limit
    x, y = (truth[k][bright].astype(float) / 3600 for k in ("star_X", "star_Y"))
    ra, dec = w.all_pix2world(np.stack([x, y], 1), 0).T
    out = [ra, dec, truth["star_MAG"][bright]]
    if "star_BP_RP" in truth.files:
        out.append(truth["star_BP_RP"][bright])
    return np.array(out)


def load_bright_stars(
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


def write_gaia_from_truth(
    truth_paths: list[str | Path] | tuple[str | Path, ...],
    out_dir: str | Path,
    *,
    seed: int = 0,
    bright_stars_paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    star_mag_limit: float = 21.0,
    binary_mag_limit: float = 22.5,
) -> tuple[Path, Path]:
    """Write ShapePipe ``gaia_stars.npz`` and ``gaia_binaries.npz`` directly from truth and bright-star ``.npz`` files."""
    all_stars = np.concatenate([truth_stars_radec(f, mag_limit=binary_mag_limit) for f in truth_paths], 1)
    bp_rp = all_stars[3] if all_stars.shape[0] > 3 else None
    bra, bdec, bg, bcol = load_bright_stars(list(bright_stars_paths)) if bright_stars_paths else (None, None, None, None)
    return write_gaia_catalogs(
        out_dir,
        all_stars[0],
        all_stars[1],
        all_stars[2],
        bp_rp=bp_rp,
        bright_ra=bra,
        bright_dec=bdec,
        bright_g=bg,
        bright_bp_rp=bcol,
        seed=seed,
        star_mag_limit=star_mag_limit,
        binary_mag_limit=binary_mag_limit,
    )
