"""Observing-conditions contracts for single-exposure pixels and PSFs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import json
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .truth import (
    CONVENTIONS_META_KEY,
    Spin2Convention,
    _SCHEMA_VERSION,
    _arrow_schema,
    _load_conventions_payload,
    _normalize_seed_manifest,
    _table_from_arrays,
    _validate_columns,
)


class RenderMode(StrEnum):
    """Sub-pixel PSF rendering convention."""

    POSITION = "position"
    CENTRED = "centred"


# @sc [decision:images_and_psf.psf_model,label:invariant] psf-stamp-true-center-only
# PsfStamp accepts only StampOrigin.TRUE_CENTER (((n-1)/2, (n-1)/2)); includes_pixel=True pairs with draw_method='no_pixel'.
class StampOrigin(StrEnum):
    """PSF postage-stamp center convention (`((n - 1) / 2, (n - 1) / 2)` only)."""

    TRUE_CENTER = "true_center"


class BackgroundMode(StrEnum):
    """Background image source for single-exposure pixel injection."""

    REAL = "real"
    SYNTHETIC = "synthetic"


# @sc [decision:images_and_psf.psf_model]
@dataclass(frozen=True)
class PsfStamp:
    """Evaluated 2D PSF postage stamp with pixel-convolution and centering conventions."""

    image: np.ndarray
    pixel_scale: float
    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.stamp_origin is not StampOrigin.TRUE_CENTER:
            raise ValueError(
                f"stamp_origin must be StampOrigin.TRUE_CENTER, got {self.stamp_origin!r}"
            )

    @property
    def draw_method(self) -> Literal["no_pixel", "auto"]:
        """GalSim draw method implied by `includes_pixel`."""
        return "no_pixel" if self.includes_pixel else "auto"


@runtime_checkable
class PsfField(Protocol):
    """Callable PSF model evaluated per `(exp_id, ccd_id, band)` and sky position."""

    includes_pixel: bool
    stamp_origin: StampOrigin
    interpolant: str

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp | Any: ...


# @sc [decision:spin2_convention]
@dataclass(frozen=True)
class ExposureMetadata:
    """Convention and CRN seed metadata embedded on every `ExposureTable` Parquet file."""

    spin2: Spin2Convention = Spin2Convention.IAU
    seed_manifest: Mapping[str, int] | None = None
    survey: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed_manifest", _normalize_seed_manifest(self.seed_manifest))

    def to_json(self) -> bytes:
        payload: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "catalog_type": "exposures",
            "spin2": self.spin2.value,
        }
        if self.seed_manifest is not None:
            payload["seed_manifest"] = dict(self.seed_manifest)
        if self.survey is not None:
            payload["survey"] = self.survey
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    @classmethod
    def from_arrow_metadata(cls, raw_metadata: Mapping[bytes, bytes] | None) -> ExposureMetadata:
        payload = _load_conventions_payload(raw_metadata, expected_type="exposures")
        if "spin2" not in payload:
            raise ValueError("Missing required convention metadata key 'spin2'.")
        try:
            spin2 = Spin2Convention(payload["spin2"])
        except ValueError as exc:
            raise ValueError(f"Invalid convention enum value in metadata: {exc}") from exc
        return cls(
            spin2=spin2,
            seed_manifest=payload.get("seed_manifest"),
            survey=payload.get("survey"),
        )


_EXPOSURE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("exp_id", pa.int64()),
    ("ccd_id", pa.int32()),
    ("band", pa.string()),
    ("ra_min", pa.float64()),
    ("ra_max", pa.float64()),
    ("dec_min", pa.float64()),
    ("dec_max", pa.float64()),
    ("wcs_header", pa.string()),
    ("naxis1", pa.int32()),
    ("naxis2", pa.int32()),
    ("pixel_scale", pa.float32()),
    ("trim_offset_x", pa.float32()),
    ("trim_offset_y", pa.float32()),
    ("zeropoint", pa.float32()),
    ("exptime", pa.float32()),
    ("sky_bg", pa.float32()),
    ("noise_var", pa.float32()),
    ("gain", pa.float32()),
    ("blank_sky_var_ratio", pa.float32()),
    ("saturation_adu", pa.float32()),
    ("airmass", pa.float32()),
    ("zenith_pa", pa.float32()),
    ("mjd", pa.float64()),
    ("mask_flags", pa.int32()),
    ("image_path", pa.string()),
    ("weight_path", pa.string()),
    ("mask_path", pa.string()),
    ("noise_corr_path", pa.string()),
)

_EXPOSURE_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("amp_gains", pa.list_(pa.float32())),
    ("gain_is_empirical", pa.bool_()),
    ("psf_fwhm", pa.float32()),
)


@dataclass(frozen=True)
class ExposureTable:
    """Single-exposure per-CCD metadata table keyed by `(exp_id, ccd_id, band)`."""

    table: pa.Table
    metadata: ExposureMetadata = field(default_factory=ExposureMetadata)

    def __post_init__(self) -> None:
        _validate_columns(
            self.table,
            dict(_EXPOSURE_FIELDS),
            dict(_EXPOSURE_OPTIONAL_FIELDS),
            allow_extra=True,
            partial=False,
        )
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json()
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    def __len__(self) -> int:
        return self.table.num_rows

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self.table.column_names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.table[name].to_numpy(zero_copy_only=False)

    def to_dict(self, columns: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Return selected columns (all by default) as a dict of NumPy arrays."""
        cols = self.column_names if columns is None else columns
        return {name: self[name] for name in cols}

    @classmethod
    def from_columns(
        cls,
        columns: Mapping[str, Sequence | np.ndarray],
        *,
        metadata: ExposureMetadata | None = None,
    ) -> ExposureTable:
        """Construct an `ExposureTable` from column sequences or NumPy arrays."""
        meta = ExposureMetadata() if metadata is None else metadata
        schema = _arrow_schema(_EXPOSURE_FIELDS, meta.to_json())
        table = _table_from_arrays(columns, schema, dict(_EXPOSURE_OPTIONAL_FIELDS), allow_extra=True)
        return cls(table=table, metadata=meta)

    def query(
        self,
        ra: float | np.ndarray,
        dec: float | np.ndarray,
        *,
        band: str | None = None,
    ) -> ExposureTable:
        """Return exposures whose sky bounding box overlaps any `(ra, dec)` position."""
        ra_arr = np.atleast_1d(np.asarray(ra, dtype=np.float64))
        dec_arr = np.atleast_1d(np.asarray(dec, dtype=np.float64))
        ra_min, ra_max = self["ra_min"][:, None], self["ra_max"][:, None]
        dec_min, dec_max = self["dec_min"][:, None], self["dec_max"][:, None]
        # Handle boxes that cross the RA = 0 / 360 boundary (ra_min > ra_max).
        ra_ok = np.where(
            ra_min <= ra_max,
            (ra_arr[None, :] >= ra_min) & (ra_arr[None, :] <= ra_max),
            (ra_arr[None, :] >= ra_min) | (ra_arr[None, :] <= ra_max),
        )
        hit = np.any(ra_ok & (dec_arr[None, :] >= dec_min) & (dec_arr[None, :] <= dec_max), axis=1)
        if band is not None:
            hit = hit & (self["band"] == band)
        return ExposureTable(table=self.table.filter(pa.array(hit)), metadata=self.metadata)

    def write_parquet(self, path: str | Path) -> None:
        """Write the exposure table to Parquet with convention metadata embedded."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(cls, path: str | Path) -> ExposureTable:
        """Read and validate an `ExposureTable` from Parquet, refusing missing metadata."""
        table = pq.read_table(Path(path))
        metadata = ExposureMetadata.from_arrow_metadata(table.schema.metadata)
        return cls(table=table, metadata=metadata)


@runtime_checkable
class SurveyConditions(Protocol):
    """Observing state consumed by pixel-level injection and coaddition tools."""

    spin2: Spin2Convention
    instrument: Any
    exposures: ExposureTable | None
    psf_true: PsfField | None
    psf_model: PsfField | None
