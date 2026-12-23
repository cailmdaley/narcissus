"""UNIONS MegaCam single-exposure observing conditions and PSFEx field loader.

Loads real UNIONS CFIS single-exposure CCD metadata, overscan-trimmed TAN+PV
production WCS headers, per-amplifier gains, sky noise estimates, and Run-1
PSFEx models into the `narcissus.contracts` `SurveyConditions`, `ExposureTable`,
and `PsfField` contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
import tarfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np

if TYPE_CHECKING:
    import jax

from narcissus.contracts import (
    ExposureMetadata,
    ExposureTable,
    PsfStamp,
    RenderMode,
    Spin2Convention,
    StampOrigin,
)


@dataclass(frozen=True)
class InstrumentConfig:
    """Static instrument geometry, bandpass, and detector limits."""

    name: str
    pixel_scale: float
    bands: tuple[str, ...]
    detection_bands: tuple[str, ...] = ()
    edge_buffer_px: int = 250
    saturation_adu: float = float("inf")
    gain_default: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty string, got {self.name!r}")
        if self.pixel_scale <= 0.0:
            raise ValueError(f"pixel_scale must be > 0, got {self.pixel_scale!r}")
        for field_name in ("bands", "detection_bands"):
            vals = getattr(self, field_name)
            if not isinstance(vals, tuple) or not all(isinstance(b, str) and b for b in vals):
                raise ValueError(
                    f"{field_name} must be a tuple of non-empty strings, got {vals!r}"
                )
            if len(set(vals)) != len(vals):
                raise ValueError(f"{field_name} must be unique, got {vals!r}")
        if self.edge_buffer_px < 0:
            raise ValueError(f"edge_buffer_px must be >= 0, got {self.edge_buffer_px!r}")
        if self.gain_default is not None and self.gain_default <= 0.0:
            raise ValueError(f"gain_default must be > 0, got {self.gain_default!r}")


@runtime_checkable
class SkyConditions(Protocol):
    """Coarse sky-map conditions (HEALPix or HealSparse) for catalogue-level tools."""

    spin2: Spin2Convention
    footprint_mask: Any

    def query(
        self,
        ra: np.ndarray | jax.Array,
        dec: np.ndarray | jax.Array,
        fields: Sequence[str],
    ) -> dict[str, np.ndarray | jax.Array]: ...


@dataclass(frozen=True)
class CmbLensingConditions:
    """CMB lensing observation model inputs matching `narcissus.fields.cmb.observe_cmb`."""

    footprint_mask: np.ndarray | jax.Array | None = None
    noise_mask: np.ndarray | jax.Array | None = None
    response_ell: np.ndarray | jax.Array | None = None
    filter_ell: np.ndarray | jax.Array | None = None
    noise_cl: np.ndarray | jax.Array | None = None
    kappa_in_alm: np.ndarray | jax.Array | None = None
    nside: int | None = None
    lmax: int | None = None

    def observe_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted directly by `narcissus.fields.cmb.observe_cmb`."""
        return {
            "nside": self.nside,
            "lmax": self.lmax,
            "response_ell": self.response_ell,
            "filter_ell": self.filter_ell,
            "mask": self.footprint_mask,
            "noise_cl": self.noise_cl,
            "noise_mask": self.noise_mask,
        }

BAND_R = "cfis_megacam_r"
N_CCD = 40
CCD_NX = 2048
CCD_NY = 4612
OVERSCAN_X = 32
UNIONS_SATURATION_ADU = 32600.0
DEFAULT_GAIN = 1.6
PSFEX_PATTERN = "star_split_ratio_80"
PSFEX_STAR_THRESH = 22
PSFEX_CHI2_THRESH = 2.0

DEFAULT_FIELD = "g2-253-246"
DEFAULT_SEED_MANIFEST: dict[str, int] = {
    "population": 42,
    "shot_noise": 1001,
    "background": 2002,
    "measurement": 3003,
}

_EXP_RE = re.compile(r"(\d{7})p\.fits")
_SEC_RE = re.compile(r"\[(\d+):(\d+),(\d+):(\d+)\]")


def parse_history_exposures(header: fits.Header) -> list[int]:
    """Extract ordered exposure IDs from a UNIONS tile header's `HISTORY` cards."""
    exps: list[int] = []
    for line in header.get("HISTORY", []):
        match = _EXP_RE.search(str(line))
        if match is not None:
            exp_id = int(match.group(1))
            if exp_id not in exps:
                exps.append(exp_id)
    return exps


def trim_megacam_header(
    raw_header: fits.Header,
    *,
    overscan_x: int = OVERSCAN_X,
    nx: int = CCD_NX,
    ny: int = CCD_NY,
) -> fits.Header:
    """Return a copy of a MegaCam CCD header with overscan trimmed and full TAN+PV WCS kept."""
    hdr = raw_header.copy()
    for key in ("BZERO", "BSCALE", "BLANK"):
        hdr.remove(key, ignore_missing=True)
    hdr["NAXIS1"] = int(nx)
    hdr["NAXIS2"] = int(ny)
    if "CRPIX1" in hdr:
        hdr["CRPIX1"] = float(hdr["CRPIX1"]) - float(overscan_x)
    hdr["DATASEC"] = f"[1:{nx},1:{ny}]"
    hdr["TRIMSEC"] = f"[1:{nx},1:{ny}]"
    return hdr


def trim_megacam_array(
    data: np.ndarray,
    *,
    overscan_x: int = OVERSCAN_X,
    nx: int = CCD_NX,
    ny: int = CCD_NY,
) -> np.ndarray:
    """Trim MegaCam overscan columns/rows (`[33:2080, 1:4612]`) if input is raw `2112x4644`."""
    if data.shape == (ny, nx):
        return data
    if data.shape[0] >= ny and data.shape[1] >= overscan_x + nx:
        return data[:ny, overscan_x : overscan_x + nx]
    raise ValueError(
        f"Unexpected MegaCam CCD shape {data.shape}; expected ({ny}, {nx}) or >= ({ny}, {overscan_x + nx})."
    )


def sky_stats(
    data: np.ndarray,
    good: np.ndarray,
    *,
    mesh: int = 128,
) -> tuple[float, float]:
    """Estimate CCD sky background median and 3-sigma clipped noise RMS [ADU]."""
    arr = np.asarray(data, dtype=np.float64)
    mask = np.asarray(good, dtype=bool)
    valid = arr[mask & np.isfinite(arr)]
    if valid.size == 0:
        return 0.0, 1.0
    sky_bg = float(np.median(valid))

    ny = (arr.shape[0] // mesh) * mesh
    nx = (arr.shape[1] // mesh) * mesh
    if ny >= mesh and nx >= mesh:
        d = np.where(mask[:ny, :nx], arr[:ny, :nx], np.nan)
        blocks = d.reshape(ny // mesh, mesh, nx // mesh, mesh)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bkg = np.nanmedian(blocks, axis=(1, 3))
        resid = d - np.repeat(np.repeat(bkg, mesh, axis=0), mesh, axis=1)
        r = resid[np.isfinite(resid)]
    else:
        r = valid - sky_bg

    if r.size < 16:
        return sky_bg, float(max(np.std(valid), 1e-6))

    med = float(np.median(r))
    sigma = float(1.4826 * np.median(np.abs(r - med)))
    if not np.isfinite(sigma) or sigma <= 0.0:
        sigma = float(np.std(r))
    for _ in range(5):
        clipped = r[np.abs(r - med) < 3.0 * sigma]
        if clipped.size < 16:
            break
        med = float(np.median(clipped))
        sigma = float(clipped.std() / 0.986572)
    return sky_bg, float(max(sigma, 1e-6))


def parse_amp_gains(
    header: fits.Header,
    *,
    sky_bg: float | None = None,
    noise_var: float | None = None,
    overscan_x: int = OVERSCAN_X,
    nx: int = CCD_NX,
) -> tuple[float, list[float], int, bool]:
    """Extract per-amplifier gains (e-/ADU) and trimmed split column, with empirical fallback."""
    split_x = nx // 2
    dseca = header.get("DSECA")
    if isinstance(dseca, str):
        m = _SEC_RE.search(dseca)
        if m is not None:
            x_end_raw = int(m.group(2))
            candidate = x_end_raw - overscan_x
            if 0 < candidate < nx:
                split_x = candidate

    gain_a = header.get("GAINA")
    gain_b = header.get("GAINB")
    gain_hdr = header.get("GAIN")
    if (
        gain_a is not None
        and gain_b is not None
        and float(gain_a) > 0.0
        and float(gain_b) > 0.0
    ):
        ga, gb = float(gain_a), float(gain_b)
        mean_g = float(gain_hdr) if (gain_hdr is not None and float(gain_hdr) > 0.0) else 0.5 * (ga + gb)
        return mean_g, [ga, gb], split_x, False

    if gain_hdr is not None and float(gain_hdr) > 0.0:
        g = float(gain_hdr)
        return g, [g], split_x, False

    if (
        sky_bg is not None
        and noise_var is not None
        and sky_bg > 0.0
        and noise_var > 0.0
    ):
        g_emp = float(np.clip(sky_bg / noise_var, 0.1, 20.0))
        return g_emp, [g_emp], split_x, True

    return DEFAULT_GAIN, [DEFAULT_GAIN], split_x, True


def _wcs_pixel_scale_arcsec(header: fits.Header) -> float:
    cd11 = float(header.get("CD1_1", 0.0))
    cd12 = float(header.get("CD1_2", 0.0))
    cd21 = float(header.get("CD2_1", 0.0))
    cd22 = float(header.get("CD2_2", 0.0))
    det = abs(cd11 * cd22 - cd12 * cd21)
    if det > 0.0:
        return float(np.sqrt(det) * 3600.0)
    cdelt1 = abs(float(header.get("CDELT1", 0.0)))
    cdelt2 = abs(float(header.get("CDELT2", 0.0)))
    if cdelt1 > 0.0 and cdelt2 > 0.0:
        return float(np.sqrt(cdelt1 * cdelt2) * 3600.0)
    return 0.187


def _sky_bbox_from_wcs(wcs: WCS, nx: int, ny: int) -> tuple[float, float, float, float]:
    corners = wcs.all_pix2world(
        np.array(
            [
                [0.5, 0.5],
                [nx + 0.5, 0.5],
                [0.5, ny + 0.5],
                [nx + 0.5, ny + 0.5],
            ],
            dtype=np.float64,
        ),
        1,
    )
    ra = np.mod(corners[:, 0], 360.0)
    dec = corners[:, 1]
    if float(ra.max() - ra.min()) > 180.0:
        # Box crosses RA = 0 / 360: represent as ra_min > ra_max matching ExposureTable.query.
        ra_min = float(ra[ra > 180.0].min())
        ra_max = float(ra[ra <= 180.0].max())
    else:
        ra_min = float(ra.min())
        ra_max = float(ra.max())
    return ra_min, ra_max, float(dec.min()), float(dec.max())


def _bboxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    a_ra0, a_ra1, a_dec0, a_dec1 = a
    b_ra0, b_ra1, b_dec0, b_dec1 = b
    if a_dec1 < b_dec0 or b_dec1 < a_dec0:
        return False
    # Handle RA wrap if needed.
    if a_ra0 <= a_ra1 and b_ra0 <= b_ra1:
        return not (a_ra1 < b_ra0 or b_ra1 < a_ra0)
    a_segs = [(a_ra0, 360.0), (0.0, a_ra1)] if a_ra0 > a_ra1 else [(a_ra0, a_ra1)]
    b_segs = [(b_ra0, 360.0), (0.0, b_ra1)] if b_ra0 > b_ra1 else [(b_ra0, b_ra1)]
    return any(not (s1 < t0 or t1 < s0) for s0, s1 in a_segs for t0, t1 in b_segs)


def _lanczos_kernel(x: np.ndarray, order: int = 3) -> np.ndarray:
    ax = np.abs(x)
    out = np.zeros_like(ax, dtype=np.float64)
    in_support = ax < order
    xs = ax[in_support]
    out[in_support] = np.sinc(xs) * np.sinc(xs / order)
    return out


def _resample_psfex_to_native(
    stamps: np.ndarray,
    sampling: float,
    offsets: np.ndarray | None = None,
) -> np.ndarray:
    """Resample sub-sampled PSFEx model stamps onto the native pixel grid with Lanczos-3."""
    if np.isclose(sampling, 1.0) and offsets is None:
        return stamps
    n_model = stamps.shape[-1]
    n_native = int(n_model * sampling) | 1
    if offsets is None:
        offsets = np.zeros((stamps.shape[0], 2), dtype=np.float64)

    native_idx = np.arange(n_native, dtype=np.float64) - (n_native // 2)
    model_idx = np.arange(n_model, dtype=np.float64) - (n_model // 2)

    out = np.empty((stamps.shape[0], n_native, n_native), dtype=np.float64)
    for k in range(stamps.shape[0]):
        dx, dy = float(offsets[k, 0]), float(offsets[k, 1])
        # Map native coordinates back to model grid coordinates.
        mx = (native_idx - dx) / sampling
        my = (native_idx - dy) / sampling
        kx = _lanczos_kernel(mx[:, None] - model_idx[None, :], order=3)
        ky = _lanczos_kernel(my[:, None] - model_idx[None, :], order=3)
        kx_sum = kx.sum(axis=1, keepdims=True)
        ky_sum = ky.sum(axis=1, keepdims=True)
        kx = np.where(kx_sum != 0.0, kx / np.where(kx_sum != 0.0, kx_sum, 1.0), 0.0)
        ky = np.where(ky_sum != 0.0, ky / np.where(ky_sum != 0.0, ky_sum, 1.0), 0.0)
        out[k] = ky @ stamps[k] @ kx.T
    return out


def psfex_terms(frame: Sequence[float], x: np.ndarray, y: np.ndarray, n_basis: int) -> np.ndarray:
    """PSFEx's polynomial terms 1, x, x^2, ..., y, x y, ..., y^2, ... at pixels ``(x, y)``: ``(N, n_basis)``.

    ``frame`` is ``(x zero point, x scale, y zero point, y scale)``. PSFEx counts pixels from 1."""
    degree = next(d for d in range(n_basis) if (d + 1) * (d + 2) // 2 == n_basis)
    x, y = (np.asarray(x) - frame[0]) / frame[1], (np.asarray(y) - frame[2]) / frame[3]
    return np.stack([x**i * y**j for j in range(degree + 1) for i in range(degree + 1 - j)], 1)


@dataclass(frozen=True)
class PsfExModel:
    """Single-CCD PSFEx polynomial basis model with overscan-trim offset tracking."""

    basis: np.ndarray  # shape (n_basis, ny, nx), float64
    poldeg1: int
    polzero1: float
    polscal1: float
    polzero2: float
    polscal2: float
    psf_samp: float = 1.0
    accepted: int = 0
    chi2: float = 0.0
    raw_polzero1: float = 0.0
    trim_offset_x: float = -float(OVERSCAN_X)
    trim_offset_y: float = 0.0

    @classmethod
    def from_hdul(
        cls,
        hdul: fits.HDUList,
        *,
        trim_offset_x: float = -float(OVERSCAN_X),
        trim_offset_y: float = 0.0,
    ) -> PsfExModel:
        """Build a `PsfExModel` from a PSFEx `.psf` FITS HDUList, shifting `POLZERO1`."""
        hdu = hdul[1]
        hdr = hdu.header
        raw_basis = np.asarray(hdu.data["PSF_MASK"][0], dtype=np.float64)
        if raw_basis.ndim == 2:
            basis = raw_basis[None, :, :]
        else:
            basis = raw_basis

        poldeg1 = int(hdr.get("POLDEG1") or 0)
        raw_pz1 = float(hdr.get("POLZERO1", 0.0))
        raw_pz2 = float(hdr.get("POLZERO2", 0.0))
        return cls(
            basis=np.ascontiguousarray(basis, dtype=np.float64),
            poldeg1=poldeg1,
            polzero1=raw_pz1 + float(trim_offset_x),
            polscal1=float(hdr.get("POLSCAL1", 1.0)),
            polzero2=raw_pz2 + float(trim_offset_y),
            polscal2=float(hdr.get("POLSCAL2", 1.0)),
            psf_samp=float(hdr.get("PSF_SAMP", 1.0)),
            accepted=int(hdr.get("ACCEPTED", 0)),
            chi2=float(hdr.get("CHI2", 0.0)),
            raw_polzero1=raw_pz1,
            trim_offset_x=float(trim_offset_x),
            trim_offset_y=float(trim_offset_y),
        )

    @property
    def frame(self) -> tuple[float, float, float, float]:
        """Zero point and scale of the polynomial in x, then in y, on trimmed pixels: see `psfex_terms`."""
        return self.polzero1, self.polscal1, self.polzero2, self.polscal2

    @property
    def passes_shapepipe_gate(self) -> bool:
        """Whether this CCD model passes ShapePipe's v2 star-count and chi2 gate."""
        return self.accepted >= PSFEX_STAR_THRESH and self.chi2 <= PSFEX_CHI2_THRESH

    def evaluate(
        self,
        x0: np.ndarray | Sequence[float],
        y0: np.ndarray | Sequence[float],
        *,
        resample_to_native: bool = True,
    ) -> np.ndarray:
        """Evaluate unit-sum PSF stamps at 0-based trimmed CCD pixel coordinates `(x0, y0)`."""
        xa = np.atleast_1d(np.asarray(x0, dtype=np.float64))
        ya = np.atleast_1d(np.asarray(y0, dtype=np.float64))
        if xa.shape != ya.shape:
            raise ValueError(f"x0 and y0 must have matching shapes, got {xa.shape} vs {ya.shape}.")
        n_pts = xa.shape[0]
        if n_pts == 0:
            ny, nx = self.basis.shape[1], self.basis.shape[2]
            return np.empty((0, ny, nx), dtype=np.float64)

        if self.poldeg1 == 0:
            stamps = np.broadcast_to(self.basis[0][None, :, :], (n_pts, *self.basis.shape[1:])).copy()
        else:
            coeffs = psfex_terms(self.frame, xa + 1.0, ya + 1.0, len(self.basis))
            stamps = np.tensordot(coeffs, self.basis, axes=([1], [0]))

        if resample_to_native and not np.isclose(self.psf_samp, 1.0):
            stamps = _resample_psfex_to_native(stamps, self.psf_samp)

        sums = stamps.sum(axis=(1, 2), keepdims=True)
        return stamps / np.where(sums != 0.0, sums, 1.0)


class PsfExField:
    """PSFEx `PsfField` backed by Run-1 exposure `.tar` archives or explicit CCD models.

    Conforms to `narcissus.contracts.PsfField` with `includes_pixel=True`,
    `stamp_origin=StampOrigin.TRUE_CENTER`, and `interpolant="lanczos15"`.
    """

    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def __init__(
        self,
        *,
        exp_psf_dir: str | Path | None = None,
        exposures: ExposureTable | None = None,
        models: Mapping[tuple[int, int], PsfExModel] | None = None,
        pattern: str = PSFEX_PATTERN,
        trim_offset_x: float = -float(OVERSCAN_X),
        trim_offset_y: float = 0.0,
        vary: bool = True,
        nearest_passing: bool | None = None,
    ) -> None:
        self.exp_psf_dir = Path(exp_psf_dir) if exp_psf_dir is not None else None
        self.pattern = pattern
        self.trim_offset_x = float(trim_offset_x)
        self.trim_offset_y = float(trim_offset_y)
        self.vary = bool(vary)
        # Default to ShapePipe PSFEx gating whenever reading real exposure archives,
        # while honoring explicit in-memory model dicts unless nearest_passing=True.
        self.nearest_passing = (
            self.exp_psf_dir is not None if nearest_passing is None else bool(nearest_passing)
        )
        self._models: dict[tuple[int, int], PsfExModel] = dict(models) if models else {}
        self._source_ccd: dict[tuple[int, int], int] = {k: k[1] for k in self._models}
        self._wcs_cache: dict[tuple[int, int], WCS] = {}
        self._center_cache: dict[tuple[int, int], tuple[float, float]] = {}
        self._scale_cache: dict[tuple[int, int], float] = {}
        self._trim_cache: dict[tuple[int, int], tuple[float, float]] = {}
        self._shape_cache: dict[tuple[int, int], tuple[int, int]] = {}

        if exposures is not None:
            exp_ids = exposures["exp_id"]
            ccd_ids = exposures["ccd_id"]
            headers = exposures["wcs_header"]
            scales = exposures["pixel_scale"]
            txs = exposures["trim_offset_x"]
            tys = exposures["trim_offset_y"]
            nxs = exposures["naxis1"]
            nys = exposures["naxis2"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                for i in range(len(exposures)):
                    key = (int(exp_ids[i]), int(ccd_ids[i]))
                    hdr = fits.Header.fromstring(str(headers[i]), sep="\n")
                    wcs = WCS(hdr)
                    nx_i, ny_i = int(nxs[i]), int(nys[i])
                    ra_c, dec_c = wcs.all_pix2world([[nx_i / 2.0, ny_i / 2.0]], 1)[0]
                    self._wcs_cache[key] = wcs
                    self._center_cache[key] = (float(ra_c), float(dec_c))
                    self._scale_cache[key] = float(scales[i])
                    self._trim_cache[key] = (float(txs[i]), float(tys[i]))
                    self._shape_cache[key] = (nx_i, ny_i)

    def _load_raw_model(self, exp_id: int, ccd_id: int) -> PsfExModel:
        key = (int(exp_id), int(ccd_id))
        if self.exp_psf_dir is None:
            raise KeyError(f"No PSFEx model registered for (exp_id={exp_id}, ccd_id={ccd_id}).")
        tx, ty = self._trim_cache.get(key, (self.trim_offset_x, self.trim_offset_y))
        member_name = f"{self.pattern}-{int(exp_id)}-{int(ccd_id)}.psf"
        direct = self.exp_psf_dir / member_name
        if direct.exists():
            with fits.open(direct) as hdul:
                return PsfExModel.from_hdul(hdul, trim_offset_x=tx, trim_offset_y=ty)
        tar_path = self.exp_psf_dir / f"{int(exp_id)}.tar"
        if not tar_path.exists():
            raise FileNotFoundError(
                f"Missing PSFEx archive {tar_path} for (exp_id={exp_id}, ccd_id={ccd_id})."
            )
        with tarfile.open(tar_path) as tf:
            try:
                extracted = tf.extractfile(member_name)
            except KeyError:
                extracted = None
            if extracted is None:
                raise FileNotFoundError(
                    f"Missing member {member_name!r} inside {tar_path}."
                )
            hdul = fits.HDUList.fromstring(extracted.read())
            return PsfExModel.from_hdul(hdul, trim_offset_x=tx, trim_offset_y=ty)

    def _candidate_ccds_sorted(self, exp_id: int, ccd_id: int) -> list[int]:
        eid = int(exp_id)
        cid = int(ccd_id)
        cands: set[int] = {c for e, c in self._wcs_cache if e == eid}
        cands.update(c for e, c in self._models if e == eid)
        if self.exp_psf_dir is not None:
            tar_path = self.exp_psf_dir / f"{eid}.tar"
            if tar_path.exists():
                prefix = f"{self.pattern}-{eid}-"
                with tarfile.open(tar_path) as tf:
                    for name in tf.getnames():
                        if name.startswith(prefix) and name.endswith(".psf"):
                            tail = name[len(prefix) : -4]
                            if tail.isdigit():
                                cands.add(int(tail))
        cand_list = sorted(cands)
        if (eid, cid) in self._center_cache:
            ra0, dec0 = self._center_cache[(eid, cid)]
            cos_dec = float(np.cos(np.radians(dec0)))

            def _dist(c: int) -> float:
                if (eid, c) in self._center_cache:
                    ra, dec = self._center_cache[(eid, c)]
                    return float(np.hypot((ra - ra0) * cos_dec, dec - dec0))
                return float("inf")

            return sorted(cand_list, key=_dist)
        return sorted(cand_list, key=lambda c: abs(c - cid))

    def get_model(self, exp_id: int, ccd_id: int) -> PsfExModel:
        """Load and cache the `PsfExModel` for `(exp_id, ccd_id)`.

        When ``nearest_passing`` is enabled (default), any CCD whose PSFEx model is
        missing or fails ShapePipe's quality gate (``ACCEPTED >= 22`` and ``CHI2 <= 2``)
        is substituted with the sky-nearest passing CCD in the same exposure.
        """
        key = (int(exp_id), int(ccd_id))
        if key in self._models:
            cached = self._models[key]
            if not self.nearest_passing or cached.passes_shapepipe_gate:
                return cached

        if not self.nearest_passing:
            model = self._load_raw_model(exp_id, ccd_id)
            self._models[key] = model
            self._source_ccd[key] = int(ccd_id)
            return model

        # Check the requested CCD first
        if key not in self._models:
            try:
                model = self._load_raw_model(exp_id, ccd_id)
            except FileNotFoundError:
                model = None
            if model is not None and model.passes_shapepipe_gate:
                self._models[key] = model
                self._source_ccd[key] = int(ccd_id)
                return model

        # Fall back to the sky-nearest CCD in the same exposure passing the gate
        for cand_ccd in self._candidate_ccds_sorted(exp_id, ccd_id):
            if cand_ccd == int(ccd_id):
                continue
            cand_key = (int(exp_id), cand_ccd)
            if cand_key in self._models:
                cand_model = self._models[cand_key]
            else:
                try:
                    cand_model = self._load_raw_model(exp_id, cand_ccd)
                except (FileNotFoundError, KeyError):
                    continue
            if cand_model.passes_shapepipe_gate:
                self._models[key] = cand_model
                self._source_ccd[key] = cand_ccd
                return cand_model

        raise ValueError(
            f"Exposure {exp_id}: no CCD has a PSFEx model passing the ShapePipe gate "
            f"(ACCEPTED >= {PSFEX_STAR_THRESH}, CHI2 <= {PSFEX_CHI2_THRESH})."
        )

    def source_ccd(self, exp_id: int, ccd_id: int) -> int:
        """Return the CCD index whose PSFEx model serves `(exp_id, ccd_id)` after gating."""
        self.get_model(exp_id, ccd_id)
        return self._source_ccd[(int(exp_id), int(ccd_id))]

    def center_stamp(self, exp_id: int, ccd_id: int) -> np.ndarray:
        """Evaluate the unit-sum native-pixel PSF stamp at the centre of `(exp_id, ccd_id)`."""
        key = (int(exp_id), int(ccd_id))
        nx, ny = self._shape_cache.get(key, (CCD_NX, CCD_NY))
        model = self.get_model(exp_id, ccd_id)
        return model.evaluate(
            np.array([(nx - 1) / 2.0], dtype=np.float64),
            np.array([(ny - 1) / 2.0], dtype=np.float64),
            resample_to_native=True,
        )[0]

    def eval_at_pixels(
        self,
        x_1based: np.ndarray | Sequence[float],
        y_1based: np.ndarray | Sequence[float],
        *,
        exp_id: int,
        ccd_id: int,
    ) -> np.ndarray:
        """Evaluate unit-sum native-pixel PSF stamps at 1-based trimmed CCD coordinates."""
        x0 = np.asarray(x_1based, dtype=np.float64) - 1.0
        y0 = np.asarray(y_1based, dtype=np.float64) - 1.0
        if not self.vary:
            st = self.center_stamp(exp_id, ccd_id)
            return np.broadcast_to(st[None, :, :], (x0.size, *st.shape)).copy()
        model = self.get_model(exp_id, ccd_id)
        return model.evaluate(x0, y0, resample_to_native=True)

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str = BAND_R,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        """Evaluate a unit-sum `PsfStamp` at ICRS `(ra, dec)` on `(exp_id, ccd_id)`."""
        del band, sed_id, flux, color, render_mode
        key = (int(exp_id), int(ccd_id))
        if not self.vary:
            stamp = self.center_stamp(exp_id, ccd_id)
        else:
            if key not in self._wcs_cache:
                raise KeyError(
                    f"No WCS registered on PsfExField for (exp_id={exp_id}, ccd_id={ccd_id})."
                )
            wcs = self._wcs_cache[key]
            x0, y0 = wcs.all_world2pix(float(ra), float(dec), 0)
            model = self.get_model(exp_id, ccd_id)
            stamp = model.evaluate(
                np.array([float(x0)]), np.array([float(y0)]), resample_to_native=True
            )[0]
        return PsfStamp(
            image=stamp,
            pixel_scale=self._scale_cache.get(key, 0.187),
            includes_pixel=True,
            stamp_origin=StampOrigin.TRUE_CENTER,
            interpolant=self.interpolant,
            offset=(0.0, 0.0),
        )


@dataclass(frozen=True)
class UnionsTileConditions:
    """Contract-compliant UNIONS single-tile `SurveyConditions` container."""

    tile_id: str
    instrument: InstrumentConfig
    exposures: ExposureTable
    psf_true: PsfExField
    psf_model: PsfExField
    tile_header: str
    tile_naxis1: int
    tile_naxis2: int
    tile_center: tuple[float, float]
    exposure_ids: tuple[int, ...]
    spin2: Spin2Convention = Spin2Convention.IAU
    sky: SkyConditions | None = None
    cmb_lensing: CmbLensingConditions | None = None
    tile_path: Path | None = None
    tile_weight_path: Path | None = None
    mask_root: Path | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def query_sky(
        self,
        ra: np.ndarray,
        dec: np.ndarray,
        fields: Sequence[str],
    ) -> dict[str, Any]:
        if self.sky is None:
            raise NotImplementedError("SkyConditions are not attached to single-tile conditions.")
        return self.sky.query(ra, dec, fields)

    def query_exposures(
        self,
        ra: np.ndarray,
        dec: np.ndarray,
        *,
        band: str | None = None,
    ) -> ExposureTable:
        return self.exposures.query(ra, dec, band=band)


def build_exposure_table(
    exposure_ids: Sequence[int],
    *,
    exposures_dir: str | Path,
    seed_manifest: Mapping[str, int] | None = None,
    compute_sky_stats: bool = True,
    tile_bbox: tuple[float, float, float, float] | None = None,
) -> ExposureTable:
    """Build a UNIONS MegaCam `ExposureTable` for `exposure_ids` under `exposures_dir`.

    Reads each exposure's 40-CCD FITS MEF (and `.weight` / `.flag` files when present),
    trims the MegaCam overscan, measures 3-sigma clipped sky background and noise variance
    when `compute_sky_stats=True`, and optionally filters CCDs to those overlapping
    `tile_bbox = (ra_min, ra_max, dec_min, dec_max)`.
    """
    exp_dir = Path(exposures_dir)
    seeds = dict(DEFAULT_SEED_MANIFEST if seed_manifest is None else seed_manifest)
    rows: dict[str, list[Any]] = {
        "exp_id": [],
        "ccd_id": [],
        "band": [],
        "ra_min": [],
        "ra_max": [],
        "dec_min": [],
        "dec_max": [],
        "wcs_header": [],
        "naxis1": [],
        "naxis2": [],
        "pixel_scale": [],
        "trim_offset_x": [],
        "trim_offset_y": [],
        "zeropoint": [],
        "exptime": [],
        "sky_bg": [],
        "noise_var": [],
        "gain": [],
        "blank_sky_var_ratio": [],
        "saturation_adu": [],
        "airmass": [],
        "zenith_pa": [],
        "mjd": [],
        "mask_flags": [],
        "image_path": [],
        "weight_path": [],
        "mask_path": [],
        "noise_corr_path": [],
        "amp_gains": [],
        "gain_is_empirical": [],
        "fscale": [],
        "rdnoise": [],
        "ext_hdu": [],
        "amp_split_x": [],
        "raw_naxis1": [],
        "raw_naxis2": [],
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for exp_id in exposure_ids:
            eid = int(exp_id)
            img_path = exp_dir / f"{eid}p.fits.fz"
            wht_path = exp_dir / f"{eid}p.weight.fits.fz"
            flg_path = exp_dir / f"{eid}p.flag.fits.fz"
            if not img_path.exists():
                raise FileNotFoundError(f"Exposure FITS not found: {img_path}")

            with fits.open(img_path) as hdul_img:
                hdul_wht = fits.open(wht_path) if (compute_sky_stats and wht_path.exists()) else None
                hdul_flg = fits.open(flg_path) if (compute_sky_stats and flg_path.exists()) else None
                try:
                    n_ext = len(hdul_img) - 1
                    for ccd_id in range(min(N_CCD, n_ext)):
                        raw_hdr = hdul_img[ccd_id + 1].header
                        raw_nx = int(raw_hdr.get("NAXIS1", CCD_NX + 2 * OVERSCAN_X))
                        raw_ny = int(raw_hdr.get("NAXIS2", CCD_NY + OVERSCAN_X))
                        overscan = OVERSCAN_X if raw_nx > CCD_NX else 0
                        nx = CCD_NX if raw_nx >= CCD_NX else raw_nx
                        ny = CCD_NY if raw_ny >= CCD_NY else raw_ny
                        trimmed_hdr = trim_megacam_header(raw_hdr, overscan_x=overscan, nx=nx, ny=ny)
                        ccd_wcs = WCS(trimmed_hdr)
                        ccd_bbox = _sky_bbox_from_wcs(ccd_wcs, nx, ny)
                        if tile_bbox is not None and not _bboxes_overlap(ccd_bbox, tile_bbox):
                            continue

                        if compute_sky_stats:
                            sci = trim_megacam_array(hdul_img[ccd_id + 1].data, overscan_x=overscan, nx=nx, ny=ny)
                            good = np.ones(sci.shape, dtype=bool)
                            if hdul_wht is not None:
                                wht = trim_megacam_array(hdul_wht[ccd_id + 1].data, overscan_x=overscan, nx=nx, ny=ny)
                                good &= wht > 0
                            if hdul_flg is not None:
                                flg = trim_megacam_array(hdul_flg[ccd_id + 1].data, overscan_x=overscan, nx=nx, ny=ny)
                                good &= flg == 0
                            sky_bg, rms = sky_stats(sci, good)
                            noise_var = rms * rms
                        else:
                            sky_bg = float(raw_hdr.get("SKYLEVEL", 0.0))
                            rms = float(raw_hdr.get("SKYSIGMA", 10.0))
                            noise_var = rms * rms

                        gain, amp_gains, amp_split_x, gain_is_emp = parse_amp_gains(
                            raw_hdr,
                            sky_bg=sky_bg,
                            noise_var=noise_var,
                            overscan_x=overscan,
                            nx=nx,
                        )
                        zp = float(raw_hdr.get("PHOTZP", 30.0))
                        fscale = float(raw_hdr.get("FSCALE", 10.0 ** (-0.4 * (zp - 30.0))))
                        exptime = float(raw_hdr.get("EXPTIME", 1.0))
                        airmass = float(raw_hdr.get("AIRMASS", 1.0))
                        zenith_pa = float(raw_hdr.get("ROTANGLE", 0.0))
                        mjd = float(raw_hdr.get("MJD-OBS", raw_hdr.get("MJDATE", 0.0)))
                        rdnoise = float(raw_hdr.get("RDNOISE", 5.0))

                        rows["exp_id"].append(eid)
                        rows["ccd_id"].append(ccd_id)
                        rows["band"].append(BAND_R)
                        rows["ra_min"].append(ccd_bbox[0])
                        rows["ra_max"].append(ccd_bbox[1])
                        rows["dec_min"].append(ccd_bbox[2])
                        rows["dec_max"].append(ccd_bbox[3])
                        rows["wcs_header"].append(trimmed_hdr.tostring(sep="\n", endcard=False, padding=False))
                        rows["naxis1"].append(nx)
                        rows["naxis2"].append(ny)
                        rows["pixel_scale"].append(_wcs_pixel_scale_arcsec(trimmed_hdr))
                        rows["trim_offset_x"].append(-float(overscan))
                        rows["trim_offset_y"].append(0.0)
                        rows["zeropoint"].append(zp)
                        rows["exptime"].append(exptime)
                        rows["sky_bg"].append(sky_bg)
                        rows["noise_var"].append(noise_var)
                        rows["gain"].append(gain)
                        rows["blank_sky_var_ratio"].append(1.0)
                        rows["saturation_adu"].append(UNIONS_SATURATION_ADU)
                        rows["airmass"].append(airmass)
                        rows["zenith_pa"].append(zenith_pa)
                        rows["mjd"].append(mjd)
                        rows["mask_flags"].append(0)
                        rows["image_path"].append(str(img_path))
                        rows["weight_path"].append(str(wht_path) if wht_path.exists() else "")
                        rows["mask_path"].append(str(flg_path) if flg_path.exists() else "")
                        rows["noise_corr_path"].append("")
                        rows["amp_gains"].append(amp_gains)
                        rows["gain_is_empirical"].append(gain_is_emp)
                        rows["fscale"].append(fscale)
                        rows["rdnoise"].append(rdnoise)
                        rows["ext_hdu"].append(ccd_id + 1)
                        rows["amp_split_x"].append(amp_split_x)
                        rows["raw_naxis1"].append(raw_nx)
                        rows["raw_naxis2"].append(raw_ny)
                finally:
                    if hdul_wht is not None:
                        hdul_wht.close()
                    if hdul_flg is not None:
                        hdul_flg.close()

    exp_meta = ExposureMetadata(
        spin2=Spin2Convention.IAU,
        seed_manifest=seeds,
        survey="unions_cfis",
    )
    return ExposureTable.from_columns(
        {
            **rows,
            "ra_min": np.asarray(rows["ra_min"], dtype=np.float64),
            "ra_max": np.asarray(rows["ra_max"], dtype=np.float64),
            "dec_min": np.asarray(rows["dec_min"], dtype=np.float64),
            "dec_max": np.asarray(rows["dec_max"], dtype=np.float64),
            "fscale": np.asarray(rows["fscale"], dtype=np.float32),
            "rdnoise": np.asarray(rows["rdnoise"], dtype=np.float32),
            "ext_hdu": np.asarray(rows["ext_hdu"], dtype=np.int32),
            "amp_split_x": np.asarray(rows["amp_split_x"], dtype=np.int32),
            "raw_naxis1": np.asarray(rows["raw_naxis1"], dtype=np.int32),
            "raw_naxis2": np.asarray(rows["raw_naxis2"], dtype=np.int32),
        },
        metadata=exp_meta,
    )


def load_tile_conditions(
    tile_id: str,
    *,
    root: str | Path,
    field: str = DEFAULT_FIELD,
    exp_psf_dir: str | Path | None = None,
    mask_root: str | Path | None = None,
    seed_manifest: Mapping[str, int] | None = None,
    compute_sky_stats: bool = True,
    ccd_filter: str = "overlap",
) -> UnionsTileConditions:
    """Load real UNIONS single-exposure conditions and PSFEx field for one tile.

    Parameters
    ----------
    tile_id : str
        UNIONS tile identifier (e.g. ``"253.246"``).
    root : path-like
        Root directory containing ``fields/<field>/`` and ``exp_psf/``.
    field : str
        Campaign field subdirectory under ``<root>/fields/`` (default ``"g2-253-246"``).
    exp_psf_dir : path-like or None
        Directory containing Run-1 ``<exp_id>.tar`` PSFEx archives. Defaults to
        ``<root>/exp_psf``.
    mask_root : path-like or None
        UNIONS survey mask directory, recorded in the conditions; ``None`` records none.
    seed_manifest : mapping or None
        Deterministic CRN seed manifest embedded in ``ExposureMetadata``.
    compute_sky_stats : bool
        When ``True``, reads trimmed science, weight, and flag planes to measure
        per-CCD ``sky_bg`` and 3-sigma clipped ``noise_var``. When ``False``,
        fills placeholder sky stats from header values without reading pixel arrays.
    ccd_filter : {"overlap", "all"}
        Keep only CCDs whose trimmed sky bounding box overlaps the tile (``"overlap"``)
        or keep all 40 CCDs of every contributing exposure (``"all"``).
    """
    if ccd_filter not in ("overlap", "all"):
        raise ValueError(f"ccd_filter must be 'overlap' or 'all', got {ccd_filter!r}.")

    resolved_tile = str(tile_id).strip()
    root_path = Path(root)
    field_dir = root_path / "fields" / field
    tile_path = field_dir / "tiles" / f"CFIS.{resolved_tile}.r.fits"
    tile_weight_path = field_dir / "tiles" / f"CFIS.{resolved_tile}.r.weight.fits.fz"
    if not tile_path.exists():
        raise FileNotFoundError(f"Tile FITS not found: {tile_path}")

    psf_dir = Path(exp_psf_dir) if exp_psf_dir is not None else (root_path / "exp_psf")
    seeds = dict(DEFAULT_SEED_MANIFEST if seed_manifest is None else seed_manifest)

    tile_hdr = fits.getheader(tile_path, 0)
    tile_nx = int(tile_hdr["NAXIS1"])
    tile_ny = int(tile_hdr["NAXIS2"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        tile_wcs = WCS(tile_hdr)
        tile_bbox = _sky_bbox_from_wcs(tile_wcs, tile_nx, tile_ny)
        ra0, dec0 = tile_wcs.all_pix2world([[tile_nx / 2.0, tile_ny / 2.0]], 1)[0]
    tile_scale = _wcs_pixel_scale_arcsec(tile_hdr)
    exposure_ids = parse_history_exposures(tile_hdr)
    if not exposure_ids:
        raise ValueError(f"No contributing exposures found in HISTORY of {tile_path}.")

    exposures = build_exposure_table(
        exposure_ids,
        exposures_dir=field_dir / "exposures",
        seed_manifest=seeds,
        compute_sky_stats=compute_sky_stats,
        tile_bbox=tile_bbox if ccd_filter == "overlap" else None,
    )

    psf_field = PsfExField(
        exp_psf_dir=psf_dir,
        exposures=exposures,
        pattern=PSFEX_PATTERN,
        trim_offset_x=-float(OVERSCAN_X),
        trim_offset_y=0.0,
    )

    instrument = InstrumentConfig(
        name="cfis_megacam",
        pixel_scale=tile_scale,
        bands=(BAND_R,),
        detection_bands=(BAND_R,),
        edge_buffer_px=250,
        saturation_adu=UNIONS_SATURATION_ADU,
        gain_default=DEFAULT_GAIN,
    )

    return UnionsTileConditions(
        tile_id=resolved_tile,
        instrument=instrument,
        exposures=exposures,
        psf_true=psf_field,
        psf_model=psf_field,
        tile_header=tile_hdr.tostring(sep="\n", endcard=False, padding=False),
        tile_naxis1=tile_nx,
        tile_naxis2=tile_ny,
        tile_center=(float(ra0), float(dec0)),
        exposure_ids=tuple(exposure_ids),
        tile_path=tile_path,
        tile_weight_path=tile_weight_path if tile_weight_path.exists() else None,
        mask_root=Path(mask_root) if mask_root is not None else None,
        extra_meta={"field": field, "root": str(root_path)},
    )
