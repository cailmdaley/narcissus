"""UNIONS HEALPix sky-condition map loaders.

Loads UNIONS ShapePipe survey-property `.npz` map bundles and sparse HEALPix
Parquet property tables into `HealpixSkyConditions`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import jax

from narcissus.contracts import Spin2Convention

__all__ = [
    "HealpixSkyConditions",
    "load_unions_maps_npz",
    "load_unions_sky_parquet",
]

_FULL_SKY_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2


@dataclass(frozen=True)
class HealpixSkyConditions:
    """Full-sky HEALPix container implementing `SkyConditions`.

    Stores full-sky HEALPix maps (`npix = 12 * nside**2`) in RING (default) or
    NEST ordering, queried at sky coordinates `(ra, dec)` in degrees via
    `ducc0.healpix`.
    """

    nside: int
    footprint_mask: np.ndarray | jax.Array
    maps: Mapping[str, np.ndarray | jax.Array]
    spin2: Spin2Convention = Spin2Convention.IAU
    nest: bool = False

    def __post_init__(self) -> None:
        nside = int(self.nside)
        if nside <= 0 or (nside & (nside - 1)) != 0:
            raise ValueError(f"nside must be a positive power of two, got {self.nside!r}")
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        object.__setattr__(self, "nside", nside)
        object.__setattr__(self, "nest", bool(self.nest))
        npix = 12 * nside * nside
        if self.footprint_mask.shape != (npix,):
            raise ValueError(
                f"footprint_mask shape {self.footprint_mask.shape} != expected ({npix},)"
            )
        frozen_maps = dict(self.maps)
        for name, arr in frozen_maps.items():
            if arr.shape != (npix,):
                raise ValueError(f"Map {name!r} shape {arr.shape} != expected ({npix},)")
        object.__setattr__(self, "maps", frozen_maps)

    @property
    def npix(self) -> int:
        """Total number of full-sky HEALPix pixels (`12 * nside**2`)."""
        return 12 * self.nside * self.nside

    @property
    def pixel_area_deg2(self) -> float:
        """Solid angle of one pixel in square degrees."""
        return _FULL_SKY_DEG2 / self.npix

    @property
    def footprint_pixels(self) -> np.ndarray:
        """Sorted indices of pixels with `footprint_mask > 0`."""
        return np.flatnonzero(np.asarray(self.footprint_mask) > 0)

    @property
    def area_deg2(self) -> float:
        """Footprint area in square degrees (count of `footprint_mask > 0` pixels)."""
        return float(np.count_nonzero(np.asarray(self.footprint_mask) > 0)) * self.pixel_area_deg2

    @property
    def available_fields(self) -> tuple[str, ...]:
        """Field names accepted by `query`."""
        return ("footprint_mask", *sorted(k for k in self.maps if k != "footprint_mask"))

    def query(
        self,
        ra: np.ndarray | jax.Array | float,
        dec: np.ndarray | jax.Array | float,
        fields: Sequence[str],
    ) -> dict[str, np.ndarray | jax.Array]:
        """Evaluate requested sky-condition fields at `(ra, dec)` in degrees."""
        import ducc0

        ra_b, dec_b = np.broadcast_arrays(
            np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
        )
        shape = ra_b.shape
        if ra_b.size == 0:
            pix = np.empty(shape, dtype=np.int64)
        else:
            theta = np.clip(np.radians(90.0 - dec_b.ravel()), 0.0, math.pi)
            phi = np.radians(np.mod(ra_b.ravel(), 360.0))
            scheme = "NEST" if self.nest else "RING"
            pix = (
                ducc0.healpix.Healpix_Base(self.nside, scheme)
                .ang2pix(np.column_stack([theta, phi]))
                .reshape(shape)
            )
        out: dict[str, np.ndarray | jax.Array] = {}
        for name in fields:
            if name == "footprint_mask":
                out[name] = self.footprint_mask[pix]
            elif name in self.maps:
                out[name] = self.maps[name][pix]
            else:
                raise KeyError(
                    f"Unknown sky condition {name!r}; available: {self.available_fields}"
                )
        return out

    @classmethod
    def from_sparse(
        cls,
        nside: int,
        pixels: np.ndarray,
        maps: Mapping[str, np.ndarray],
        *,
        footprint_values: np.ndarray | None = None,
        fill_value: float = 0.0,
        spin2: Spin2Convention = Spin2Convention.IAU,
        nest: bool = False,
        dtype: np.dtype | type = np.float32,
    ) -> HealpixSkyConditions:
        """Build a full-sky `HealpixSkyConditions` by scattering sparse pixel values."""
        nside_int = int(nside)
        if nside_int <= 0 or (nside_int & (nside_int - 1)) != 0:
            raise ValueError(f"nside must be a positive power of two, got {nside!r}")
        npix = 12 * nside_int * nside_int
        pix = np.asarray(pixels, dtype=np.int64)
        if pix.ndim != 1:
            raise ValueError(f"pixels must be 1D, got shape {pix.shape}")
        if pix.size > 0 and (int(pix.min()) < 0 or int(pix.max()) >= npix):
            raise ValueError(f"pixels out of range [0, {npix})")

        footprint = np.zeros(npix, dtype=dtype)
        if footprint_values is None:
            footprint[pix] = 1.0
        else:
            fv = np.asarray(footprint_values, dtype=dtype)
            if fv.shape != pix.shape:
                raise ValueError(
                    f"footprint_values shape {fv.shape} != pixels shape {pix.shape}"
                )
            ok_fp = np.isfinite(fv)
            footprint[pix[ok_fp]] = fv[ok_fp]

        dense: dict[str, np.ndarray] = {}
        for name, vals in maps.items():
            v = np.asarray(vals)
            if v.shape != pix.shape:
                raise ValueError(f"Map {name!r} shape {v.shape} != pixels shape {pix.shape}")
            arr = np.full(npix, fill_value, dtype=dtype)
            ok = np.isfinite(v)
            arr[pix[ok]] = v[ok].astype(dtype, copy=False)
            dense[name] = arr

        return cls(
            nside=nside_int,
            footprint_mask=footprint,
            maps=dense,
            spin2=spin2,
            nest=nest,
        )

# For a 2D Gaussian PSF with second moment T = 2 sigma^2, FWHM = 2 sqrt(2 ln 2) sigma = 2 sqrt(ln 2 * T).
_SQRT_T_TO_FWHM = 2.0 * math.sqrt(math.log(2.0))

_CATALOG_WEIGHTED_MAP_NAMES: tuple[tuple[str, str], ...] = (
    ("w_psf_g1", "psf_e1"),
    ("w_psf_g2", "psf_e2"),
    ("w_Tratio", "cat_Tratio"),
    ("w_s2n", "cat_s2n"),
    ("w_nep", "cat_nep"),
)

_S_MAP_RENAMES: dict[str, str] = {
    "S_star_T_psf": "star_T_psf",
    "S_star_g1_psf": "star_g1_psf",
    "S_star_g2_psf": "star_g2_psf",
    "S_star_m41_psf": "star_m41_psf",
    "S_star_m42_psf": "star_m42_psf",
    "S_star_dg1": "star_dg1",
    "S_star_dg2": "star_dg2",
    "S_star_dT": "star_dT",
    "S_star_count": "star_density",
    "S_dust_sfd98": "ebv_dust",
    "S_dust_csfd": "dust_csfd",
    "S_dust_gnilc": "dust_gnilc",
    "S_dust_lss": "dust_lss",
    "S_gal_b": "gal_b",
}


def _clean_sentinel(vals: np.ndarray) -> np.ndarray:
    """Replace HEALPix UNSEEN / overflow sentinels with NaN before scattering."""
    v = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(v) & (v > -1e30) & (np.abs(v) < 1e29)
    return np.where(ok, v, np.nan)


def load_unions_maps_npz(
    path: str | Path,
    *,
    spin2: Spin2Convention = Spin2Convention.IAU,
    seeing_fill: float = math.nan,
) -> HealpixSkyConditions:
    """Load a UNIONS ShapePipe HEALPix `.npz` map bundle into `HealpixSkyConditions`.

    Parameters
    ----------
    path
        Path to a `build_maps.py` `.npz` archive containing `nside`, `pix`,
        `N`, `w`, `w2`, `w2e1e1`, `w2e2e2`, and optional `w_*` and `S_*` arrays.
    spin2
        Spin-2 sign convention of the stored PSF and residual ellipticity maps.
    seeing_fill
        Value assigned to `seeing_fwhm` (arcsec) in pixels where `star_T_psf`
        is non-positive or missing (default `NaN`).

    Returns
    -------
    HealpixSkyConditions
        Full-sky RING-ordered HEALPix container with canonical map names.
    """
    with np.load(Path(path)) as npz:
        data = {k: npz[k] for k in npz.files}

    nside = int(data["nside"])
    pix = np.asarray(data["pix"], dtype=np.int64)
    w = np.asarray(data["w"], dtype=np.float64)
    w_safe = np.where(w > 0.0, w, 1.0)

    sparse: dict[str, np.ndarray] = {
        "n_gal": _clean_sentinel(data["N"]),
        "weight_sum": _clean_sentinel(w),
        "sum_w2": _clean_sentinel(data["w2"]),
    }

    sig1 = np.sqrt(np.maximum(_clean_sentinel(data["w2e1e1"]), 0.0)) / w_safe
    sig2 = np.sqrt(np.maximum(_clean_sentinel(data["w2e2e2"]), 0.0)) / w_safe
    sparse["sigma_shape_pix"] = 0.5 * (sig1 + sig2)
    sparse["sigma_e1_pix"] = sig1
    sparse["sigma_e2_pix"] = sig2

    for src, dst in _CATALOG_WEIGHTED_MAP_NAMES:
        if src in data:
            sparse[dst] = _clean_sentinel(data[src]) / w_safe

    for src, dst in _S_MAP_RENAMES.items():
        if src in data:
            sparse[dst] = _clean_sentinel(data[src])

    cond = HealpixSkyConditions.from_sparse(
        nside=nside, pixels=pix, maps=sparse, spin2=spin2, nest=False
    )

    extra: dict[str, np.ndarray] = dict(cond.maps)
    if "star_T_psf" in extra:
        t_psf = extra["star_T_psf"]
        extra["seeing_fwhm"] = np.where(
            t_psf > 0.0, _SQRT_T_TO_FWHM * np.sqrt(np.maximum(t_psf, 0.0)), seeing_fill
        ).astype(np.float32)

    if all(k in extra for k in ("star_g1_psf", "star_g2_psf", "star_dg1", "star_dg2", "star_dT")):
        e1_star = extra["star_g1_psf"] + extra["star_dg1"]
        e2_star = extra["star_g2_psf"] + extra["star_dg2"]
        extra["psf_q1"] = (e1_star * extra["star_dT"]).astype(np.float32)
        extra["psf_q2"] = (e2_star * extra["star_dT"]).astype(np.float32)

    return HealpixSkyConditions(
        nside=cond.nside,
        footprint_mask=cond.footprint_mask,
        maps=extra,
        spin2=cond.spin2,
        nest=cond.nest,
    )


def load_unions_sky_parquet(
    path: str | Path,
    *,
    nside: int,
    columns: Sequence[str] | None = None,
    pixel_column: str = "pix",
    spin2: Spin2Convention = Spin2Convention.IAU,
    nest: bool = False,
    fill_value: float = 0.0,
) -> HealpixSkyConditions:
    """Load a sparse HEALPix Parquet survey-property table into `HealpixSkyConditions`.

    Parameters
    ----------
    path
        Path to a Parquet file containing `pixel_column` and property columns.
    nside
        HEALPix resolution parameter (power of two).
    columns
        Optional subset of property column names to load (in addition to
        `pixel_column`). Loads all non-pixel columns when ``None``.
    pixel_column
        Name of the integer HEALPix pixel-index column.
    spin2
        Spin-2 sign convention of any ellipticity or shear columns stored.
    nest
        Whether pixel indices are NEST-ordered (default RING).
    fill_value
        Value written outside the table's footprint and at non-finite entries.

    Returns
    -------
    HealpixSkyConditions
        Full-sky HEALPix container populated from the table.
    """
    import pyarrow.parquet as pq

    cols = None if columns is None else list(dict.fromkeys([pixel_column, *columns]))
    table = pq.read_table(Path(path), columns=cols)
    pix = table[pixel_column].to_numpy(zero_copy_only=False).astype(np.int64)
    sparse = {
        name: table[name].to_numpy(zero_copy_only=False)
        for name in table.column_names
        if name != pixel_column
    }
    return HealpixSkyConditions.from_sparse(
        nside=nside,
        pixels=pix,
        maps=sparse,
        fill_value=fill_value,
        spin2=spin2,
        nest=nest,
    )
