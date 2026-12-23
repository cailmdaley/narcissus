"""Exposure metadata and site seeing, read from files and attached to exposures.

Loads CFHT/MegaCam CADC primary-header
keywords, CADC CAOM2 TAP exposure tables, and Maunakea Weather Center (MKAM) DIMM/MASS
seeing time series, as `validation/staging/unions_site/fetch_site.py` downloads them. Metadata attach directly onto `narcissus.contracts.ExposureTable`
instances so downstream `SurveyConditions` consumers can condition PSF and systematics
models on per-exposure observing state.

For sky-level maps, `megacam_focal_plane` builds the
MegaCam `FocalPlaneLayout` from one exposure's public FITS headers, and
`cadc_exposure_table` places it at every pointing of a TAP table, giving per-CCD
`ExposureTable` rows and corners for `narcissus.survey.skymaps.ccd_coverage`. The public
metadata carry no image quality, zeropoint or sky noise per exposure.

Not differentiable: these are I/O and table-joining utilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from typing import TYPE_CHECKING

from narcissus.contracts import ExposureTable

if TYPE_CHECKING:
    from narcissus.images.psf.focal_plane import FocalPlaneLayout

__all__ = [
    "MaunakeaSeeing",
    "attach_site_metadata",
    "cadc_exposure_table",
    "load_cadc_headers",
    "load_cadc_tap_metadata",
    "load_maunakea_seeing",
    "megacam_focal_plane",
]

_SENTINEL_MISSING = -9999.0


def megacam_focal_plane(path: str | Path) -> FocalPlaneLayout:
    """MegaCam focal-plane layout from one exposure's per-CCD WCS headers.

    Fits each CCD's affine map from data-section pixels to tangent-plane offsets
    `(u, v)` [arcmin] about the exposure's pointing (`RA_DEG`, `DEC_DEG`), with `u`
    towards increasing RA and `v` north, evaluating the CCD's WCS on a grid. Pixel
    coordinates are 1-based within the data section (the raw `x` minus the 32-pixel
    prescan). MegaCam does not rotate, so one layout places every exposure.

    Parameters
    ----------
    path : str or Path
        The text of one exposure's extension headers.

    Returns
    -------
    FocalPlaneLayout
        40 CCDs of 2048 x 4612 pixels.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    from narcissus.images.psf.focal_plane import FocalPlaneLayout

    blocks, cards = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("END") and line[3:].strip() == "":
            blocks.append(fits.Header.fromstring("\n".join(cards), sep="\n"))
            cards = []
        else:
            cards.append(line)
    primary, ccds = blocks[0], blocks[1:]
    ra0, dec0 = float(primary["RA_DEG"]), float(primary["DEC_DEG"])
    xg, yg = np.meshgrid(np.linspace(1.0, 2048.0, 5), np.linspace(1.0, 4612.0, 9))
    xg, yg = xg.ravel(), yg.ravel()
    basis = np.stack([np.ones_like(xg), xg / 1000.0, yg / 1000.0], axis=1)
    coef = np.empty((len(ccds), 2, 3))
    for k, hdr in enumerate(ccds):
        x0 = int(hdr["DATASEC"].strip("[]").split(",")[0].split(":")[0]) - 1
        ra, dec = WCS(hdr, naxis=2).all_pix2world(xg + x0, yg, 1)
        u, v = _gnomonic(ra, dec, ra0, dec0)
        coef[k] = np.linalg.lstsq(basis, np.stack([u, v], axis=1) * 60.0, rcond=None)[0].T
    return FocalPlaneLayout(coef=coef, ccd_shape_px=(2048, 4612))


def cadc_exposure_table(
    tap: Mapping[str, np.ndarray],
    layout: FocalPlaneLayout,
    *,
    band: str,
) -> tuple[ExposureTable, np.ndarray, np.ndarray]:
    """Per-CCD `ExposureTable` rows for every exposure of a TAP table, with CCD sky corners.

    Places `layout` at each exposure's pointing (`ra_deg`, `dec_deg`) through
    `narcissus.survey.skymaps.project_camera`; each CCD gets a TAN WCS through its corners.
    Air mass follows from the telescope elevation (Kasten & Young 1989).

    Parameters
    ----------
    tap : Mapping[str, np.ndarray]
        Output of `load_cadc_tap_metadata`.
    layout : FocalPlaneLayout
        Output of `megacam_focal_plane`.
    band : str
        Band label written to every row, e.g. `"cfis_megacam_r"`.

    Returns
    -------
    exposures : ExposureTable
        One row per CCD and exposure (exposure-major); `zeropoint`, `sky_bg`,
        `noise_var`, `gain`, `zenith_pa` and `psf_fwhm` are `NaN` (not in the public
        metadata) and image paths are empty.
    ra, dec : np.ndarray
        CCD corners in degrees, shape `(rows, 4)`.
    """
    from narcissus.survey.skymaps.synthetic import Camera, project_camera

    nx, ny = layout.ccd_shape_px
    n_ccd = layout.n_ccd
    px = np.array([0.5, nx + 0.5, nx + 0.5, 0.5])
    py = np.array([0.5, 0.5, ny + 0.5, ny + 0.5])
    uv = layout.pixel_to_uv(np.repeat(np.arange(n_ccd), 4), np.tile(px, n_ccd), np.tile(py, n_ccd))
    scale = 60.0 / 1000.0 * float(np.sqrt(np.abs(np.linalg.det(layout.coef[:, :, 1:]))).mean())  # arcsec/pixel
    camera = Camera(uv.reshape(n_ccd, 4, 2) / 60.0, int(nx), int(ny), float(scale))
    ra, dec, headers = project_camera(camera, tap["ra_deg"], tap["dec_deg"])
    n = ra.shape[0]
    per_ccd = lambda v: np.repeat(np.asarray(v), n_ccd)  # noqa: E731
    nan = np.full(n, np.nan)
    lo, hi = ra.min(axis=1), ra.max(axis=1)
    wrap = hi - lo > 180.0
    shifted = np.where(ra > 180.0, ra - 360.0, ra)
    elevation = np.asarray(tap["elevation_deg"], dtype=np.float64)
    airmass = 1.0 / (np.sin(np.radians(elevation)) + 0.50572 * (elevation + 6.07995) ** -1.6364)
    columns = {
        "exp_id": per_ccd(tap["exp_id"]),
        "ccd_id": np.tile(np.arange(n_ccd), len(tap["exp_id"])),
        "band": [band] * n,
        "ra_min": np.where(wrap, shifted.min(axis=1) % 360.0, lo),
        "ra_max": np.where(wrap, shifted.max(axis=1), hi),
        "dec_min": dec.min(axis=1),
        "dec_max": dec.max(axis=1),
        "wcs_header": headers,
        "naxis1": np.full(n, nx),
        "naxis2": np.full(n, ny),
        "pixel_scale": np.full(n, scale),
        "trim_offset_x": np.zeros(n),
        "trim_offset_y": np.zeros(n),
        "zeropoint": nan,
        "exptime": per_ccd(tap["exptime"]),
        "sky_bg": nan,
        "noise_var": nan,
        "gain": nan,
        "blank_sky_var_ratio": np.ones(n),
        "saturation_adu": np.full(n, 65535.0),
        "airmass": per_ccd(airmass),
        "zenith_pa": nan,
        "mjd": per_ccd(tap["mjd_start"]),
        "mask_flags": np.zeros(n, dtype=np.int32),
        "image_path": [""] * n,
        "weight_path": [""] * n,
        "mask_path": [""] * n,
        "noise_corr_path": [""] * n,
        "psf_fwhm": nan,
    }
    return ExposureTable.from_columns(columns), ra, dec


def _gnomonic(ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic projection about `(ra0, dec0)`, degrees in and out."""
    a = np.radians(np.asarray(ra) - ra0)
    d, d0 = np.radians(dec), np.radians(dec0)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a)
    u = np.cos(d) * np.sin(a) / cos_c
    v = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a)) / cos_c
    return np.degrees(u), np.degrees(v)


@dataclass(frozen=True)
class MaunakeaSeeing:
    """Time series of Maunakea MKAM DIMM (total) and MASS (free-atmosphere) seeing.

    All seeing values are zenith FWHM in arcseconds at 500 nm; timestamps are UTC MJD.
    """

    nights: np.ndarray
    t_dimm: np.ndarray
    s_dimm: np.ndarray
    t_mass: np.ndarray
    s_mass: np.ndarray

    def seeing_at(
        self,
        mjd: float | np.ndarray,
        *,
        window_minutes: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return median `(dimm_arcsec, mass_arcsec)` within `±window_minutes` of `mjd`.

        Entries with no monitor readings in the window are `np.nan`.
        """
        t_query = np.atleast_1d(np.asarray(mjd, dtype=np.float64))
        half_win = float(window_minutes) / 1440.0
        dimm = _windowed_median(self.t_dimm, self.s_dimm, t_query, half_win)
        mass = _windowed_median(self.t_mass, self.s_mass, t_query, half_win)
        return dimm, mass


def _windowed_median(
    t_series: np.ndarray,
    values: np.ndarray,
    t_query: np.ndarray,
    half_window_days: float,
) -> np.ndarray:
    """Fast sorted-search windowed median for 1D time series."""
    out = np.full(t_query.shape, np.nan, dtype=np.float64)
    if t_series.size == 0 or t_query.size == 0:
        return out
    order = np.argsort(t_series)
    ts = t_series[order]
    vs = values[order]
    lo = np.searchsorted(ts, t_query - half_window_days, side="left")
    hi = np.searchsorted(ts, t_query + half_window_days, side="right")
    for idx, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            seg = vs[a:b]
            good = seg[np.isfinite(seg) & (seg > 0.0)]
            if good.size > 0:
                out[idx] = float(np.median(good))
    return out


def load_maunakea_seeing(path: str | Path) -> MaunakeaSeeing:
    """Load a Maunakea DIMM/MASS `.npz` archive of `fetch_site.py`."""
    with np.load(Path(path)) as data:
        return MaunakeaSeeing(
            nights=np.asarray(data["nights"]),
            t_dimm=np.asarray(data["t_dimm"], dtype=np.float64),
            s_dimm=np.asarray(data["s_dimm"], dtype=np.float64),
            t_mass=np.asarray(data["t_mass"], dtype=np.float64),
            s_mass=np.asarray(data["s_mass"], dtype=np.float64),
        )


def _parse_float_or_nan(raw: str, *, mask_sentinels: bool = True) -> float:
    text = raw.strip()
    if not text:
        return float("nan")
    try:
        val = float(text)
    except ValueError:
        return float("nan")
    if mask_sentinels and val <= _SENTINEL_MISSING:
        return float("nan")
    return val


def load_cadc_headers(
    path: str | Path,
    *,
    mask_sentinels: bool = True,
) -> dict[str, np.ndarray]:
    """Load a CADC primary-header CSV table into typed 1D NumPy arrays.

    String-valued dome/vent flags remain string arrays; numeric keywords are parsed as
    `float64` (with `EXPNUM` as `int64`) and `-9999.90` sentinel values mapped to `NaN`
    when `mask_sentinels=True`.
    """
    string_cols = {"id", "status", "DOMELOUV", "VENTMODE", "DOMESHUT"}
    with Path(path).open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}

    cols: dict[str, np.ndarray] = {}
    for name in rows[0].keys():
        if name == "EXPNUM":
            vals = []
            for r in rows:
                s = r.get(name, "").strip()
                vals.append(int(float(s)) if s else -1)
            cols["exp_id"] = np.asarray(vals, dtype=np.int64)
        elif name in string_cols:
            cols[name] = np.asarray([r.get(name, "").strip() for r in rows])
        else:
            cols[name] = np.asarray(
                [_parse_float_or_nan(r.get(name, ""), mask_sentinels=mask_sentinels) for r in rows],
                dtype=np.float64,
            )
    return cols


def load_cadc_tap_metadata(path: str | Path) -> dict[str, np.ndarray]:
    """Load a CADC CAOM2 TAP CSV table into typed 1D NumPy arrays."""
    with Path(path).open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}

    return {
        "exp_id": np.asarray([int(float(r["observationID"])) for r in rows], dtype=np.int64),
        "mjd_start": np.asarray(
            [_parse_float_or_nan(r.get("time_bounds_lower", "")) for r in rows], dtype=np.float64
        ),
        "exptime": np.asarray(
            [_parse_float_or_nan(r.get("time_exposure", "")) for r in rows], dtype=np.float64
        ),
        "elevation_deg": np.asarray(
            [_parse_float_or_nan(r.get("environment_elevation", "")) for r in rows],
            dtype=np.float64,
        ),
        "ambient_temp_c": np.asarray(
            [_parse_float_or_nan(r.get("environment_ambientTemp", "")) for r in rows],
            dtype=np.float64,
        ),
        "humidity_pct": np.asarray(
            [_parse_float_or_nan(r.get("environment_humidity", "")) for r in rows],
            dtype=np.float64,
        ),
        "bandpass_name": np.asarray([r.get("energy_bandpassName", "").strip() for r in rows]),
        "ra_deg": np.asarray(
            [_parse_float_or_nan(r.get("targetPosition_coordinates_cval1", "")) for r in rows],
            dtype=np.float64,
        ),
        "dec_deg": np.asarray(
            [_parse_float_or_nan(r.get("targetPosition_coordinates_cval2", "")) for r in rows],
            dtype=np.float64,
        ),
        "proposal_id": np.asarray([r.get("proposal_id", "").strip() for r in rows]),
    }


def attach_site_metadata(
    exposures: ExposureTable,
    *,
    cadc_headers: Mapping[str, np.ndarray] | None = None,
    cadc_tap: Mapping[str, np.ndarray] | None = None,
    seeing: MaunakeaSeeing | None = None,
    header_columns: Sequence[str] = (
        "TELALT",
        "DOMEAZ",
        "TEMPERAT",
        "PRESSURE",
        "WINDSPED",
        "WINDDIR",
        "RELHUMID",
        "DEFOCUS",
    ),
    window_minutes: float = 10.0,
) -> ExposureTable:
    """Attach site seeing and CADC telemetry columns onto an `ExposureTable`.

    Joins by `exp_id` for CADC tables and interpolates MKAM DIMM/MASS seeing at each
    exposure's `mjd` timestamp. Preserves all existing columns and `ExposureMetadata`.

    Parameters
    ----------
    exposures : ExposureTable
        Input single-exposure metadata table.
    cadc_headers : Mapping[str, np.ndarray], optional
        Output of `load_cadc_headers`.
    cadc_tap : Mapping[str, np.ndarray], optional
        Output of `load_cadc_tap_metadata`.
    seeing : MaunakeaSeeing, optional
        Output of `load_maunakea_seeing`.
    header_columns : Sequence[str], optional
        Subset of CADC header keywords to attach (lowercase prefixed with `hdr_`).
    window_minutes : float, optional
        Half-window in minutes for median DIMM/MASS seeing lookup.

    Returns
    -------
    ExposureTable
        New `ExposureTable` with attached site/telemetry columns.
    """
    table = exposures.table
    exp_ids = exposures["exp_id"]
    n_rows = len(exposures)

    def _set_col(tbl: pa.Table, name: str, arr: np.ndarray) -> pa.Table:
        pa_arr = pa.array(arr)
        if name in tbl.column_names:
            idx = tbl.column_names.index(name)
            return tbl.set_column(idx, name, pa_arr)
        return tbl.append_column(name, pa_arr)

    if seeing is not None:
        dimm, mass = seeing.seeing_at(exposures["mjd"], window_minutes=window_minutes)
        table = _set_col(table, "dimm_seeing_arcsec", dimm.astype(np.float32))
        table = _set_col(table, "mass_seeing_arcsec", mass.astype(np.float32))

    if cadc_headers is not None and "exp_id" in cadc_headers:
        lookup = {int(eid): idx for idx, eid in enumerate(cadc_headers["exp_id"])}
        indices = np.array([lookup.get(int(eid), -1) for eid in exp_ids], dtype=np.int64)
        found = indices >= 0
        for key in header_columns:
            if key not in cadc_headers:
                continue
            src = cadc_headers[key]
            col_name = f"hdr_{key.lower()}"
            if np.issubdtype(src.dtype, np.number):
                vals = np.full(n_rows, np.nan, dtype=np.float32)
                vals[found] = src[indices[found]].astype(np.float32)
            else:
                vals = np.full(n_rows, "", dtype=object)
                vals[found] = src[indices[found]]
                vals = np.asarray(vals, dtype=str)
            table = _set_col(table, col_name, vals)

    if cadc_tap is not None and "exp_id" in cadc_tap:
        lookup = {int(eid): idx for idx, eid in enumerate(cadc_tap["exp_id"])}
        indices = np.array([lookup.get(int(eid), -1) for eid in exp_ids], dtype=np.int64)
        found = indices >= 0
        for key in ("elevation_deg", "ambient_temp_c", "humidity_pct"):
            if key not in cadc_tap:
                continue
            vals = np.full(n_rows, np.nan, dtype=np.float32)
            vals[found] = cadc_tap[key][indices[found]].astype(np.float32)
            table = _set_col(table, f"site_{key}", vals)

    return ExposureTable(table=table, metadata=exposures.metadata)
