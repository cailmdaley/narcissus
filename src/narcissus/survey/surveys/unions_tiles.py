"""UNIONS CFIS tile WCS/footprint loader, and SKiLLS/TRILEGAL parent pools.

Reads real CFIS coadd tile headers (TAN WCS), and loads the SKiLLS galaxy and TRILEGAL star
parent catalogues with circularized half-light radii `hlr = Re_arcsec * sqrt(q)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np
import pyarrow.feather as feather

UNIONS_BAND_R = "cfis_megacam_r"
DEFAULT_CAMPAIGN = "g2-253-246"
DEFAULT_TILE_ID = "253.246"

# Axis-ratio and Sersic-index clipping matching GalSim / MultiBand_ImSim bounds.
Q_MIN = 0.05
Q_MAX = 1.0
SERSIC_N_MIN = 0.3
SERSIC_N_MAX = 6.2

TILE_SIZE_DEG = 10_000 * 0.187 / 3600.0
"""Side of a CFIS coadd tile (10,000 pixels of 0.187 arcsec), degrees; tiles overlap slightly."""


def tile_centers(tile_ids: list[str] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres of CFIS tiles named `"xxx.yyy"`: `dec = yyy / 2 - 90`, `ra = xxx / (2 cos dec)` (degrees).

    The naming of ShapePipe's `get_tile_coord_from_nixy`; pair with
    `narcissus.survey.skymaps.tile_corners(ra, dec, size=TILE_SIZE_DEG)` for footprints.
    """
    parts = np.array([str(t).split(".") for t in tile_ids], dtype=np.int64).reshape(-1, 2)
    dec = parts[:, 1] / 2.0 - 90.0
    ra = parts[:, 0] / 2.0 / np.cos(np.radians(dec))
    return ra, dec


_HISTORY_EXP_RE = re.compile(r"input image\s+(\d+)p\.fits", re.IGNORECASE)
_TRILEGAL_NAME_RE = re.compile(
    r"trilegal_[^_]+_(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)_", re.IGNORECASE
)


def _read_primary_fits_cards(path: Path) -> tuple[dict[str, str], tuple[str, ...]]:
    """Parse primary-HDU ASCII FITS header cards and HISTORY lines without external deps."""
    scalars: dict[str, str] = {}
    history: list[str] = []
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(2880)
            if not block:
                break
            done = False
            for offset in range(0, len(block), 80):
                card = block[offset : offset + 80].decode("ascii", errors="replace")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if key == "HISTORY":
                    history.append(card[8:].strip())
                    continue
                if card[8:10] != "= ":
                    continue
                raw_val = card[10:]
                # Strip inline comment outside single-quoted strings.
                if raw_val.lstrip().startswith("'"):
                    first = raw_val.find("'")
                    end = raw_val.find("'", first + 1)
                    val = raw_val[first + 1 : end].strip() if end > first else raw_val.strip()
                else:
                    val = raw_val.split("/", 1)[0].strip()
                scalars[key] = val
            if done:
                break
    return scalars, tuple(history)


def _icrs_to_galactic_lat_deg(ra_deg: float, dec_deg: float) -> float:
    """Return Galactic latitude b [deg] for an ICRS coordinate (IAU 1958 J2000 pole)."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    ra_ngp = math.radians(192.85948)
    dec_ngp = math.radians(27.12825)
    sin_b = math.sin(dec) * math.sin(dec_ngp) + math.cos(dec) * math.cos(dec_ngp) * math.cos(
        ra - ra_ngp
    )
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_b))))


def _angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle separation [deg] between two ICRS points."""
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    cos_sep = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))


@dataclass(frozen=True)
class TanWcs:
    """Exact gnomonic (`RA---TAN` / `DEC--TAN`) FITS WCS using 0-based pixel coordinates."""

    crval1: float
    crval2: float
    crpix1: float
    crpix2: float
    cd1_1: float
    cd1_2: float
    cd2_1: float
    cd2_2: float

    @property
    def cd(self) -> np.ndarray:
        return np.array([[self.cd1_1, self.cd1_2], [self.cd2_1, self.cd2_2]], dtype=np.float64)

    @property
    def pixel_scale_arcsec(self) -> float:
        """Mean linear pixel scale `sqrt(|det(CD)|) * 3600` [arcsec/px]."""
        det = abs(self.cd1_1 * self.cd2_2 - self.cd1_2 * self.cd2_1)
        return float(math.sqrt(det) * 3600.0)

    def pixel_to_sky(
        self, x: float | np.ndarray, y: float | np.ndarray
    ) -> tuple[np.ndarray | np.floating, np.ndarray | np.floating]:
        """Convert 0-based pixel coordinates `(x, y)` to `float64` ICRS `(ra, dec)` [deg]."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        # FITS CRPIX is 1-based; 0-based pixel x corresponds to FITS pixel (x + 1).
        dx = (x_arr + 1.0) - self.crpix1
        dy = (y_arr + 1.0) - self.crpix2
        xi = np.deg2rad(self.cd1_1 * dx + self.cd1_2 * dy)
        eta = np.deg2rad(self.cd2_1 * dx + self.cd2_2 * dy)

        ra0 = math.radians(self.crval1)
        dec0 = math.radians(self.crval2)
        sin_d0, cos_d0 = math.sin(dec0), math.cos(dec0)

        rho = np.hypot(xi, eta)
        c = np.arctan(rho)
        sin_c, cos_c = np.sin(c), np.cos(c)
        sinc = np.where(rho > 0.0, sin_c / np.where(rho > 0.0, rho, 1.0), 1.0)

        sin_dec = np.clip(cos_c * sin_d0 + eta * sinc * cos_d0, -1.0, 1.0)
        dec = np.arcsin(sin_dec)
        dra = np.arctan2(xi * sinc, cos_d0 * cos_c - eta * sinc * sin_d0)
        ra = np.mod(np.rad2deg(ra0 + dra), 360.0)
        return ra.astype(np.float64), np.rad2deg(dec).astype(np.float64)

    def sky_to_pixel(
        self, ra_deg: float | np.ndarray, dec_deg: float | np.ndarray
    ) -> tuple[np.ndarray | np.floating, np.ndarray | np.floating]:
        """Convert ICRS `(ra, dec)` [deg] to 0-based pixel coordinates `(x, y)`."""
        ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
        dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
        ra0 = math.radians(self.crval1)
        dec0 = math.radians(self.crval2)
        sin_d0, cos_d0 = math.sin(dec0), math.cos(dec0)

        dra = ra - ra0
        sin_d, cos_d = np.sin(dec), np.cos(dec)
        cos_dra, sin_dra = np.cos(dra), np.sin(dra)
        cos_c = sin_d0 * sin_d + cos_d0 * cos_d * cos_dra
        if np.any(cos_c <= 0.0):
            raise ValueError("Cannot project coordinates >= 90 deg from WCS tangent point.")

        xi_deg = np.rad2deg((cos_d * sin_dra) / cos_c)
        eta_deg = np.rad2deg((cos_d0 * sin_d - sin_d0 * cos_d * cos_dra) / cos_c)

        det = self.cd1_1 * self.cd2_2 - self.cd1_2 * self.cd2_1
        dx = (self.cd2_2 * xi_deg - self.cd1_2 * eta_deg) / det
        dy = (-self.cd2_1 * xi_deg + self.cd1_1 * eta_deg) / det
        x = (dx + self.crpix1) - 1.0
        y = (dy + self.crpix2) - 1.0
        return x.astype(np.float64), y.astype(np.float64)

    @classmethod
    def from_fits_cards(cls, cards: dict[str, str]) -> TanWcs:
        """Build a `TanWcs` from parsed FITS header keyword strings."""
        ctype1 = cards.get("CTYPE1", "")
        ctype2 = cards.get("CTYPE2", "")
        if "TAN" not in ctype1 or "TAN" not in ctype2:
            raise ValueError(f"Expected TAN WCS, got CTYPE1={ctype1!r}, CTYPE2={ctype2!r}.")
        cd1_1 = float(cards["CD1_1"]) if "CD1_1" in cards else float(cards["CDELT1"])
        cd2_2 = float(cards["CD2_2"]) if "CD2_2" in cards else float(cards["CDELT2"])
        cd1_2 = float(cards.get("CD1_2", 0.0))
        cd2_1 = float(cards.get("CD2_1", 0.0))
        return cls(
            crval1=float(cards["CRVAL1"]),
            crval2=float(cards["CRVAL2"]),
            crpix1=float(cards["CRPIX1"]),
            crpix2=float(cards["CRPIX2"]),
            cd1_1=cd1_1,
            cd1_2=cd1_2,
            cd2_1=cd2_1,
            cd2_2=cd2_2,
        )


@dataclass(frozen=True)
class TileGeometry:
    """UNIONS coadd tile geometry, TAN WCS, sky bounds, and contributing exposures."""

    tile_id: str
    naxis1: int
    naxis2: int
    wcs: TanWcs
    pixel_scale: float
    tangent_center: tuple[float, float]
    ra_bounds: tuple[float, float]
    dec_bounds: tuple[float, float]
    exposure_ids: tuple[str, ...] = ()
    fits_path: Path | None = None


@dataclass(frozen=True)
class GalaxyParentPool:
    """SKiLLS galaxy parent distribution with circularized half-light radii `hlr = sqrt(ab)`."""

    parent_id: np.ndarray
    z_true: np.ndarray
    mag_r: np.ndarray
    hlr: np.ndarray
    sersic_n: np.ndarray
    q: np.ndarray
    pa_deg: np.ndarray
    source_files: tuple[str, ...] = ()

    def __len__(self) -> int:
        return int(self.parent_id.shape[0])


@dataclass(frozen=True)
class StarParentPool:
    """TRILEGAL star magnitude pool for pure delta-function star injections."""

    parent_id: np.ndarray
    mag_r: np.ndarray
    pointing_ra: float | None = None
    pointing_dec: float | None = None
    source_file: str = ""

    def __len__(self) -> int:
        return int(self.parent_id.shape[0])


def load_tile_geometry(
    tile_id: str = DEFAULT_TILE_ID,
    *,
    root: str | Path | None = None,
    campaign: str = DEFAULT_CAMPAIGN,
    fits_path: str | Path | None = None,
) -> TileGeometry:
    """Load a UNIONS CFIS coadd tile's TAN WCS, footprint bounds, and HISTORY exposures.

    Reads `<root>/fields/<campaign>/tiles/CFIS.<tile_id>.r.fits`, or `fits_path` when given.
    """
    if fits_path is None:
        if root is None:
            raise ValueError("load_tile_geometry needs root= (the image-simulation data root) or fits_path=.")
        fpath = Path(root) / "fields" / campaign / "tiles" / f"CFIS.{tile_id}.r.fits"
    else:
        fpath = Path(fits_path)

    cards, history = _read_primary_fits_cards(fpath)
    naxis1 = int(cards["NAXIS1"])
    naxis2 = int(cards["NAXIS2"])
    wcs = TanWcs.from_fits_cards(cards)

    cx = 0.5 * (naxis1 - 1)
    cy = 0.5 * (naxis2 - 1)
    ra_c, dec_c = wcs.pixel_to_sky(cx, cy)

    # Sample the 4 corners and 4 edge midpoints so tangent-plane curvature is captured.
    edge_x = np.array([0.0, cx, naxis1 - 1.0, naxis1 - 1.0, naxis1 - 1.0, cx, 0.0, 0.0])
    edge_y = np.array([0.0, 0.0, 0.0, cy, naxis2 - 1.0, naxis2 - 1.0, naxis2 - 1.0, cy])
    edge_ra, edge_dec = wcs.pixel_to_sky(edge_x, edge_y)

    exp_ids = sorted(
        {m.group(1) for line in history for m in _HISTORY_EXP_RE.finditer(line)}
    )
    return TileGeometry(
        tile_id=tile_id,
        naxis1=naxis1,
        naxis2=naxis2,
        wcs=wcs,
        pixel_scale=wcs.pixel_scale_arcsec,
        tangent_center=(float(ra_c), float(dec_c)),
        ra_bounds=(float(np.min(edge_ra)), float(np.max(edge_ra))),
        dec_bounds=(float(np.min(edge_dec)), float(np.max(edge_dec))),
        exposure_ids=tuple(exp_ids),
        fits_path=fpath,
    )


def load_skills_galaxies(
    skills_dir: str | Path,
    *,
    parts: tuple[int, ...] = (0,),
    mag_range: tuple[float, float] = (17.0, 26.5),
    mag_col: str = "r_SDSS_apparent_corr",
    z_col: str = "zobs",
) -> GalaxyParentPool:
    """Load SKiLLS galaxy parent pool and convert semi-major `Re_arcsec` to circularized `hlr`."""
    base = Path(skills_dir)
    paths = [base / f"skills_v07Ds_input_part{i}.feather" for i in parts]
    cols = ["index", z_col, mag_col, "Re_arcsec", "BA", "shape/sersic_n", "PA_random"]

    parent_ids: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    mags: list[np.ndarray] = []
    hlrs: list[np.ndarray] = []
    ns: list[np.ndarray] = []
    qs: list[np.ndarray] = []
    pas: list[np.ndarray] = []

    mag_lo, mag_hi = float(mag_range[0]), float(mag_range[1])
    for p in paths:
        tbl = feather.read_table(p, columns=cols)
        mag = tbl[mag_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        re_arcsec = tbl["Re_arcsec"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        ba = tbl["BA"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        sersic_n = (
            tbl["shape/sersic_n"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        )
        z = tbl[z_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        pa = tbl["PA_random"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        idx = tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

        keep = (
            np.isfinite(mag)
            & np.isfinite(re_arcsec)
            & np.isfinite(ba)
            & np.isfinite(sersic_n)
            & np.isfinite(z)
            & (mag >= mag_lo)
            & (mag < mag_hi)
            & (re_arcsec > 0.0)
        )
        q_clipped = np.clip(ba[keep], Q_MIN, Q_MAX)
        n_clipped = np.clip(sersic_n[keep], SERSIC_N_MIN, SERSIC_N_MAX)
        # SKiLLS Re_arcsec is semi-major axis a; circularized half-light radius is sqrt(a * b) = a * sqrt(q).
        hlr_circ = re_arcsec[keep] * np.sqrt(q_clipped)

        parent_ids.append(idx[keep])
        zs.append(z[keep].astype(np.float32))
        mags.append(mag[keep].astype(np.float32))
        hlrs.append(hlr_circ.astype(np.float32))
        ns.append(n_clipped.astype(np.float32))
        qs.append(q_clipped.astype(np.float32))
        pas.append(pa[keep].astype(np.float32))

    return GalaxyParentPool(
        parent_id=np.concatenate(parent_ids),
        z_true=np.concatenate(zs),
        mag_r=np.concatenate(mags),
        hlr=np.concatenate(hlrs),
        sersic_n=np.concatenate(ns),
        q=np.concatenate(qs),
        pa_deg=np.concatenate(pas),
        source_files=tuple(p.name for p in paths),
    )


def load_trilegal_stars(
    skills_dir: str | Path,
    *,
    tangent_center: tuple[float, float] | None = None,
    filename: str | None = None,
    mag_range: tuple[float, float] = (16.0, 25.5),
    mag_col: str = "r",
) -> StarParentPool:
    """Load the TRILEGAL star magnitude pool closest in Galactic |b| to `tangent_center`."""
    stars_dir = Path(skills_dir) / "stars"
    if filename is not None:
        chosen = stars_dir / filename
        m = _TRILEGAL_NAME_RE.search(chosen.name)
        p_ra = float(m.group(1)) if m else None
        p_dec = float(m.group(2)) if m else None
    else:
        candidates: list[tuple[float, float, Path, float, float]] = []
        target_abs_b = (
            abs(_icrs_to_galactic_lat_deg(tangent_center[0], tangent_center[1]))
            if tangent_center is not None
            else None
        )
        for p in sorted(stars_dir.glob("trilegal_*.feather")):
            m = _TRILEGAL_NAME_RE.search(p.name)
            if not m:
                continue
            ra_p, dec_p = float(m.group(1)), float(m.group(2))
            if target_abs_b is not None and tangent_center is not None:
                db = abs(abs(_icrs_to_galactic_lat_deg(ra_p, dec_p)) - target_abs_b)
                sep = _angular_sep_deg(ra_p, dec_p, tangent_center[0], tangent_center[1])
                candidates.append((db, sep, p, ra_p, dec_p))
            else:
                candidates.append((0.0, 0.0, p, ra_p, dec_p))
        if not candidates:
            raise FileNotFoundError(f"No TRILEGAL feather files found in {stars_dir}")
        candidates.sort(key=lambda item: (item[0], item[1]))
        _, _, chosen, p_ra, p_dec = candidates[0]

    tbl = feather.read_table(chosen, columns=["index", mag_col])
    mag = tbl[mag_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    idx = tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    mag_lo, mag_hi = float(mag_range[0]), float(mag_range[1])
    keep = np.isfinite(mag) & (mag >= mag_lo) & (mag < mag_hi)
    return StarParentPool(
        parent_id=idx[keep],
        mag_r=mag[keep].astype(np.float32),
        pointing_ra=p_ra,
        pointing_dec=p_dec,
        source_file=chosen.name,
    )
