"""Truth, measured, and matched catalogue contracts with Parquet convention metadata.

Inside `narcissus`, catalogues are dicts of equal-length arrays. These Arrow-backed
classes serve the pixel path (injection, measurement adapters, matching) and Parquet
I/O, where readers refuse files whose convention metadata is missing, malformed, or
uses unrecognized enum values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag, StrEnum
import json
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import numpy as np
from numpy.typing import ArrayLike
import pyarrow as pa
import pyarrow.parquet as pq

# @sc [label:convention] parquet-conventions-required
# Every Parquet read refuses files whose CONVENTIONS_META_KEY metadata is missing, malformed, or wrong-typed.
CONVENTIONS_META_KEY = b"narcissus.conventions"
_SCHEMA_VERSION = 1


def ab_magnitude(flux: ArrayLike | float | int) -> np.ndarray | np.floating:
    """AB magnitude `22.5 - 2.5 log10(F)` of a flux in nanomaggies; NaN where the flux is not positive."""
    flux = np.asarray(flux, dtype=np.float64)
    return 22.5 - 2.5 * np.log10(np.where(flux > 0.0, flux, np.nan))


def nanomaggies(mag: ArrayLike | float | int) -> np.ndarray | np.floating:
    """Flux in nanomaggies of an AB magnitude, the inverse of `ab_magnitude`."""
    return 10.0 ** ((22.5 - np.asarray(mag, dtype=np.float64)) / 2.5)


# @sc [decision:spin2_convention]
class Spin2Convention(StrEnum):
    """Sign convention for spin-2 shear and ellipticity components.

    `"HEALPix"` matches `ducc0.sht`, `healpy`, and GLASS.
    `"IAU"` flips the second component (`e2 = -gamma2_HEALPix`), matching
    GalSim sky tangent `(West, North)`, ShapePipe, `metadetect`, and TreeCorr.
    """

    IAU = "IAU"
    HEALPIX = "HEALPix"

    @classmethod
    def parse(cls, value: Spin2Convention | str) -> Spin2Convention:
        """Validate and normalize a `Spin2Convention` enum or exact string (`'IAU'` / `'HEALPix'`)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str) and not isinstance(value, Enum):
            try:
                return cls(str(value))
            except ValueError:
                pass
        raise ValueError(
            f"spin2 must be 'IAU' or 'HEALPix' (Spin2Convention), got {value!r} ({type(value).__name__})."
        )


# @sc [label:convention] truth-hlr-reduced-ellipticity
# Truth catalogues store circularised half-light radii hlr = r_maj * sqrt(q) and reduced-shear ellipticity |e| = (1 - q) / (1 + q).
class EllipticityType(StrEnum):
    """Definition of complex ellipticity magnitude."""

    SHEAR = "shear"
    DISTORTION = "distortion"


class Reddening(StrEnum):
    """Whether broadband fluxes include Milky Way dust extinction."""

    INTRINSIC = "intrinsic"
    EXTINCTED = "extincted"


class ObjectType(IntEnum):
    """Discrete astronomical source class stored as `uint8`."""

    GALAXY = 0
    STAR = 1
    QUASAR = 2


class MorphType(IntEnum):
    """Surface-brightness profile class stored as `uint8`."""

    POINT = 0
    SERSIC = 1
    BDF = 2
    CORE_ENV = 3
    RADIAL_TWIST = 4
    STAMP = 5


class InjectionFlag(IntFlag):
    """Per-object `uint32` bitmask recording non-crashing injection outcomes."""

    NONE = 0
    FFT_SIZE_ERROR = 1 << 0
    WCS_FOLD_ERROR = 1 << 1
    OUT_OF_BOUNDS = 1 << 2
    EDGE_BUFFER = 1 << 3
    SATURATED = 1 << 4
    MASKED = 1 << 5
    ZERO_FLUX = 1 << 6
    RENDER_ERROR = 1 << 7


def _normalize_seed_manifest(seed_manifest: Mapping[str, int] | None) -> dict[str, int] | None:
    if seed_manifest is None:
        return None
    return {k: int(v) for k, v in seed_manifest.items()}


def _load_conventions_payload(
    raw_metadata: Mapping[bytes, bytes] | None, *, expected_type: str
) -> dict[str, Any]:
    if not raw_metadata or CONVENTIONS_META_KEY not in raw_metadata:
        raise ValueError(
            f"Missing required Parquet convention metadata key "
            f"{CONVENTIONS_META_KEY.decode('utf-8')!r}."
        )
    try:
        payload = json.loads(raw_metadata[CONVENTIONS_META_KEY].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid JSON in Parquet convention metadata.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Parquet convention metadata must be a JSON object.")
    catalog_type = payload.get("catalog_type")
    if catalog_type != expected_type:
        raise ValueError(f"Expected catalog_type={expected_type!r}, got {catalog_type!r}.")
    return payload


@dataclass(frozen=True)
class CatalogMetadata:
    """Convention and provenance metadata embedded on every catalogue Parquet file."""

    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    reddening: Reddening
    bands: tuple[str, ...] = ()
    detection_bands: tuple[str, ...] = ()
    adapter_version: str | None = None
    seed_manifest: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "spin2", Spin2Convention.parse(self.spin2))
        if not isinstance(self.ellipticity_type, EllipticityType):
            object.__setattr__(self, "ellipticity_type", EllipticityType(self.ellipticity_type))
        if not isinstance(self.reddening, Reddening):
            object.__setattr__(self, "reddening", Reddening(self.reddening))
        object.__setattr__(self, "seed_manifest", _normalize_seed_manifest(self.seed_manifest))

    def to_json(self, catalog_type: str) -> bytes:
        payload: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "catalog_type": catalog_type,
            "spin2": self.spin2.value,
            "ellipticity_type": self.ellipticity_type.value,
            "reddening": self.reddening.value,
            "bands": list(self.bands),
        }
        if self.detection_bands:
            payload["detection_bands"] = list(self.detection_bands)
        if self.adapter_version is not None:
            payload["adapter_version"] = self.adapter_version
        if self.seed_manifest is not None:
            payload["seed_manifest"] = dict(self.seed_manifest)
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    @classmethod
    def from_arrow_metadata(
        cls, raw_metadata: Mapping[bytes, bytes] | None, *, expected_type: str
    ) -> CatalogMetadata:
        payload = _load_conventions_payload(raw_metadata, expected_type=expected_type)
        required_keys = ("spin2", "ellipticity_type", "reddening", "bands")
        missing = [k for k in required_keys if k not in payload]
        if missing:
            raise ValueError(f"Missing required convention metadata keys: {missing}")
        try:
            spin2 = Spin2Convention(payload["spin2"])
            ellipticity_type = EllipticityType(payload["ellipticity_type"])
            reddening = Reddening(payload["reddening"])
        except ValueError as exc:
            raise ValueError(f"Invalid convention enum value in metadata: {exc}") from exc
        return cls(
            spin2=spin2,
            ellipticity_type=ellipticity_type,
            reddening=reddening,
            bands=tuple(payload["bands"]),
            detection_bands=tuple(payload.get("detection_bands", ())),
            adapter_version=payload.get("adapter_version"),
            seed_manifest=payload.get("seed_manifest"),
        )


_TRUTH_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("object_id", pa.int64()),
    ("object_type", pa.uint8()),
    ("ra", pa.float64()),
    ("dec", pa.float64()),
    ("z_true", pa.float32()),
    ("e1_int", pa.float32()),
    ("e2_int", pa.float32()),
    ("gamma1", pa.float32()),
    ("gamma2", pa.float32()),
    ("kappa", pa.float32()),
    ("weight", pa.float32()),
    ("sed_id", pa.int32()),
    ("morph_type", pa.uint8()),
    ("hlr", pa.float32()),
    ("sersic_n", pa.float32()),
    ("bulge_frac", pa.float32()),
    ("bulge_hlr", pa.float32()),
    ("tomo_bin", pa.int16()),
    ("inj_tier", pa.uint8()),
    ("inj_weight", pa.float32()),
    ("pair_id", pa.int64()),
    ("rot_angle", pa.float32()),
)

_TRUTH_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("prelensed_ra", pa.float64()),
    ("prelensed_dec", pa.float64()),
    ("shear_slice", pa.int16()),
    ("parent_id", pa.int64()),
)

_MEASURED_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("meas_id", pa.int64()),
    ("ra", pa.float64()),
    ("dec", pa.float64()),
    ("e1", pa.float32()),
    ("e2", pa.float32()),
    ("weight", pa.float32()),
    ("hlr_obs", pa.float32()),
    ("snr", pa.float32()),
    ("flags", pa.int32()),
)

_MEASURED_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("ra_noshear", pa.float64()),
    ("dec_noshear", pa.float64()),
    ("mdet_step", pa.string()),
    ("mfrac", pa.float32()),
    ("e_err", pa.float32()),
    ("T", pa.float32()),
    ("psf_e1", pa.float32()),
    ("psf_e2", pa.float32()),
    ("psf_T", pa.float32()),
)

_MATCHED_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("object_id", pa.int64()),
    ("meas_id", pa.int64()),
    ("detected", pa.bool_()),
    ("injected", pa.bool_()),
    ("injection_flag", pa.uint32()),
    ("match_sep", pa.float32()),
    ("is_good_match", pa.bool_()),
    ("is_nearest_neighbor", pa.bool_()),
    ("is_unique_truth_entry", pa.bool_()),
    ("group_id", pa.int64()),
    ("n_input_group", pa.int32()),
    ("n_detec_group", pa.int32()),
    ("blend_flag", pa.uint8()),
)

_FLOAT64_COORD_COLS = frozenset(
    {
        "ra", "dec", "prelensed_ra", "prelensed_dec", "ra_noshear", "dec_noshear",
        "ra_min", "ra_max", "dec_min", "dec_max",
    }
)

_ARROW_TO_NUMPY: dict[pa.DataType, np.dtype] = {
    pa.bool_(): np.dtype(np.bool_),
    pa.int16(): np.dtype(np.int16),
    pa.int32(): np.dtype(np.int32),
    pa.int64(): np.dtype(np.int64),
    pa.uint8(): np.dtype(np.uint8),
    pa.uint32(): np.dtype(np.uint32),
    pa.float32(): np.dtype(np.float32),
    pa.float64(): np.dtype(np.float64),
}

# The metacalibrated image a row was measured on: unsheared, or sheared by a step along one component.
MDET_STEPS = ("noshear", "1p", "1m", "2p", "2m")
_VALID_OBJECT_TYPES = frozenset(int(v) for v in ObjectType)
_VALID_MORPH_TYPES = frozenset(int(v) for v in MorphType)
_ENUM_COLUMNS: dict[str, tuple[frozenset[int], type[IntEnum]]] = {
    "object_type": (_VALID_OBJECT_TYPES, ObjectType),
    "morph_type": (_VALID_MORPH_TYPES, MorphType),
}


def _validate_enum_column(
    name: str,
    values: Sequence | np.ndarray,
    valid: frozenset[int],
    enum_cls: type[IntEnum],
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Column {name!r} must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        return np.empty(0, dtype=np.uint8)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"Column {name!r} must contain integer {enum_cls.__name__} codes, got dtype {arr.dtype}."
        )
    bad = sorted({int(v) for v in np.unique(arr)} - valid)
    if bad:
        codes = ", ".join(f"{m.name}={int(m)}" for m in enum_cls)
        raise ValueError(f"Invalid {name} values {bad}; expected {enum_cls.__name__} codes ({codes}).")
    return arr.astype(np.uint8, copy=False)


def _arrow_schema(
    base_fields: tuple[tuple[str, pa.DataType], ...],
    meta_bytes: bytes,
    bands: tuple[str, ...] = (),
    band_prefixes: tuple[str, ...] = (),
) -> pa.Schema:
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in base_fields]
    for band in bands:
        for prefix in band_prefixes:
            fields.append(pa.field(f"{prefix}_{band}", pa.float32(), nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: meta_bytes})


def _validate_columns(
    table: pa.Table,
    required_fields: Mapping[str, pa.DataType],
    optional_fields: Mapping[str, pa.DataType],
    *,
    allow_extra: bool,
    partial: bool,
    paired_columns: Sequence[tuple[str, str]] = (),
) -> None:
    present = {f.name: f.type for f in table.schema}
    known = {**required_fields, **optional_fields}
    if not partial:
        missing = [name for name in required_fields if name not in present]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        for left, right in paired_columns:
            if (left in present) != (right in present):
                raise ValueError(f"Columns ({left!r}, {right!r}) must be present together.")
    if not allow_extra:
        extra = [name for name in present if name not in known]
        if extra:
            raise ValueError(f"Unexpected columns in strict schema: {extra}")
    for name, actual_type in present.items():
        if name in known and actual_type != known[name]:
            raise ValueError(
                f"Column {name!r} has Arrow type {actual_type}, expected {known[name]}."
            )


def _table_from_arrays(
    columns: Mapping[str, Sequence | np.ndarray],
    schema: pa.Schema,
    optional_fields: Mapping[str, pa.DataType],
    *,
    allow_extra: bool,
) -> pa.Table:
    required = {f.name: f.type for f in schema}
    known = {**required, **optional_fields}
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not allow_extra:
        extra = [name for name in columns if name not in known]
        if extra:
            raise ValueError(f"Unexpected columns: {extra}")

    arrays: dict[str, pa.Array] = {}
    n_rows: int | None = None
    for name, values in columns.items():
        if name in known and pa.types.is_list(known[name]):
            rows = list(values)
            length = len(rows)
            if n_rows is None:
                n_rows = length
            elif length != n_rows:
                raise ValueError(f"Column {name!r} has length {length}, expected {n_rows}.")
            arrays[name] = pa.array(rows, type=known[name])
            continue

        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError(f"Column {name!r} must be 1D, got shape {arr.shape}.")
        if n_rows is None:
            n_rows = arr.shape[0]
        elif arr.shape[0] != n_rows:
            raise ValueError(f"Column {name!r} has length {arr.shape[0]}, expected {n_rows}.")
        if name in known:
            dtype = known[name]
            if name in _FLOAT64_COORD_COLS and arr.dtype != np.float64:
                raise ValueError(f"Coordinate column {name!r} must be float64, got {arr.dtype}.")
            if name in _ENUM_COLUMNS:
                valid, enum_cls = _ENUM_COLUMNS[name]
                arr = _validate_enum_column(name, arr, valid, enum_cls)
            if pa.types.is_string(dtype):
                arrays[name] = pa.array([str(v) for v in values], type=dtype)
            else:
                arrays[name] = pa.array(arr.astype(_ARROW_TO_NUMPY[dtype], copy=False), type=dtype)
        else:
            arrays[name] = pa.array(arr)

    ordered = (
        [f.name for f in schema]
        + [name for name in optional_fields if name in columns and name not in required]
        + [name for name in columns if name not in known]
    )
    fields = [pa.field(name, arrays[name].type, nullable=(name not in known)) for name in ordered]
    return pa.Table.from_arrays(
        [arrays[name] for name in ordered], schema=pa.schema(fields, metadata=schema.metadata)
    )


def _gnomonic_project_west_north(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float | np.ndarray, dec0_deg: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project ICRS `(ra, dec)` into right-handed sky-tangent `(u_west, v_north)` radians."""
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    ra0, dec0 = np.deg2rad(ra0_deg), np.deg2rad(dec0_deg)
    dra = ra - ra0
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    sin_dec0, cos_dec0 = np.sin(dec0), np.cos(dec0)
    cos_dra, sin_dra = np.cos(dra), np.sin(dra)
    cos_c = sin_dec0 * sin_dec + cos_dec0 * cos_dec * cos_dra
    if np.any(cos_c <= 0.0):
        raise ValueError("Cannot gnomonically project positions >= 90 deg from tangent_center.")
    return -(cos_dec * sin_dra) / cos_c, (cos_dec0 * sin_dec - sin_dec0 * cos_dec * cos_dra) / cos_c


def _gnomonic_deproject_west_north(
    u_west: np.ndarray, v_north: np.ndarray, ra0_deg: float | np.ndarray, dec0_deg: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Deproject sky-tangent `(u_west, v_north)` radians back to ICRS `(ra, dec)` degrees."""
    ra0, dec0 = np.deg2rad(ra0_deg), np.deg2rad(dec0_deg)
    sin_dec0, cos_dec0 = np.sin(dec0), np.cos(dec0)
    rho = np.hypot(u_west, v_north)
    c = np.arctan(rho)
    sin_c, cos_c = np.sin(c), np.cos(c)
    sinc_rho = np.where(rho > 0.0, sin_c / np.where(rho > 0.0, rho, 1.0), 1.0)
    dec = np.arcsin(np.clip(cos_c * sin_dec0 + v_north * sinc_rho * cos_dec0, -1.0, 1.0))
    dra = np.arctan2(-u_west * sinc_rho, cos_dec0 * cos_c - v_north * sinc_rho * sin_dec0)
    return np.mod(np.rad2deg(ra0 + dra), 360.0).astype(np.float64), np.rad2deg(dec).astype(np.float64)


_C = TypeVar("_C", bound="_ColumnarCatalog")


class _ColumnarCatalog:
    """Shared Arrow/NumPy backing, Parquet I/O, and dict conversion."""

    _catalog_type: ClassVar[str]
    _base_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]]
    _optional_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]]
    _band_prefixes: ClassVar[tuple[str, ...]] = ()
    _allow_extra: ClassVar[bool] = True
    _paired_columns: ClassVar[tuple[tuple[str, str], ...]] = ()

    table: pa.Table
    metadata: CatalogMetadata

    @classmethod
    def _schema(cls, metadata: CatalogMetadata) -> pa.Schema:
        return _arrow_schema(
            cls._base_fields,
            metadata.to_json(cls._catalog_type),
            metadata.bands,
            cls._band_prefixes,
        )

    def _init_table(self) -> None:
        required = {f.name: f.type for f in self._schema(self.metadata)}
        _validate_columns(
            self.table,
            required,
            dict(self._optional_fields),
            allow_extra=self._allow_extra,
            partial=False,
            paired_columns=self._paired_columns,
        )
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json(self._catalog_type)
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
    def from_arrays(
        cls: type[_C],
        columns: Mapping[str, Sequence | np.ndarray],
        metadata: CatalogMetadata,
    ) -> _C:
        """Construct a catalogue from 1D NumPy arrays and convention metadata."""
        table = _table_from_arrays(
            columns, cls._schema(metadata), dict(cls._optional_fields), allow_extra=cls._allow_extra
        )
        return cls(table=table, metadata=metadata)

    from_dict = from_arrays

    def write_parquet(self, path: str | Path) -> None:
        """Write to Parquet with required convention metadata embedded in the Arrow schema."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(
        cls: type[_C],
        path: str | Path,
        *,
        columns: Sequence[str] | None = None,
    ) -> _C:
        """Read from Parquet, refusing files whose convention metadata is missing or invalid."""
        table = pq.read_table(Path(path), columns=list(columns) if columns is not None else None)
        metadata = CatalogMetadata.from_arrow_metadata(
            table.schema.metadata, expected_type=cls._catalog_type
        )
        if columns is None:
            return cls(table=table, metadata=metadata)
        required = {f.name: f.type for f in cls._schema(metadata)}
        _validate_columns(
            table, required, dict(cls._optional_fields), allow_extra=cls._allow_extra, partial=True
        )
        instance = object.__new__(cls)
        object.__setattr__(instance, "table", table)
        object.__setattr__(instance, "metadata", metadata)
        return instance


# @sc [label:invariant] truth-catalog-pre-lensing
# TruthCatalog stores pre-lensing fluxes and circularised HLR; magnification mu is applied once in injection or observe.emulated.
@dataclass(frozen=True)
class TruthCatalog(_ColumnarCatalog):
    """Discrete astronomical sources entering the observing layer.

    Photometry (`flux_<band>`) and circularized half-light radii (`hlr`, `bulge_hlr`)
    are pre-magnification quantities, matching pre-shear `e1_int` and `e2_int`;
    `images.injection` applies both shear and magnification from `(gamma1, gamma2, kappa)`.
    """

    _catalog_type: ClassVar[str] = "truth"
    _base_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]] = _TRUTH_BASE_FIELDS
    _optional_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]] = _TRUTH_OPTIONAL_FIELDS
    _band_prefixes: ClassVar[tuple[str, ...]] = ("flux",)
    _allow_extra: ClassVar[bool] = False
    _paired_columns: ClassVar[tuple[tuple[str, str], ...]] = (("prelensed_ra", "prelensed_dec"),)

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        self._init_table()
        self._validate_object_contracts()

    def _validate_object_contracts(self) -> None:
        obj = _validate_enum_column("object_type", self["object_type"], _VALID_OBJECT_TYPES, ObjectType)
        morph = _validate_enum_column("morph_type", self["morph_type"], _VALID_MORPH_TYPES, MorphType)
        hlr = self["hlr"]
        neg_hlr = int(np.sum(hlr < 0.0))
        if neg_hlr:
            raise ValueError(f"Found {neg_hlr} rows with negative hlr.")

        star = obj == int(ObjectType.STAR)
        if np.any(star):
            issues: list[str] = []
            bad_morph = int(np.sum(morph[star] != int(MorphType.POINT)))
            if bad_morph:
                issues.append(f"{bad_morph} with morph_type != POINT")
            bad_hlr = int(np.sum((~np.isnan(hlr[star])) & (hlr[star] != 0.0)))
            if bad_hlr:
                issues.append(f"{bad_hlr} with nonzero hlr")
            e1, e2 = self["e1_int"][star], self["e2_int"][star]
            bad_e = int(np.sum(((~np.isnan(e1)) & (e1 != 0.0)) | ((~np.isnan(e2)) & (e2 != 0.0))))
            if bad_e:
                issues.append(f"{bad_e} with nonzero e_int")
            g1, g2, kap = self["gamma1"][star], self["gamma2"][star], self["kappa"][star]
            bad_lens = int(np.sum((g1 != 0.0) | (g2 != 0.0) | (kap != 0.0)))
            if bad_lens:
                issues.append(f"{bad_lens} with nonzero or non-finite gamma/kappa")
            if issues:
                raise ValueError(
                    f"Rows with object_type=STAR ({int(ObjectType.STAR)}) cannot carry extended galaxy "
                    f"or lensing properties ({'; '.join(issues)}). Check for swapped codes: "
                    f"ObjectType.GALAXY={int(ObjectType.GALAXY)}, "
                    f"ObjectType.STAR={int(ObjectType.STAR)}, "
                    f"ObjectType.QUASAR={int(ObjectType.QUASAR)}."
                )

        extended = (morph == int(MorphType.SERSIC)) | (morph == int(MorphType.BDF))
        if np.any(extended):
            bad_ext_hlr = int(np.sum(~(np.isfinite(hlr[extended]) & (hlr[extended] > 0.0))))
            if bad_ext_hlr:
                raise ValueError(
                    f"Rows with extended morph_type (SERSIC/BDF) must have finite hlr > 0 "
                    f"({bad_ext_hlr} invalid rows). For point sources set "
                    f"morph_type=MorphType.POINT ({int(MorphType.POINT)}) "
                    f"(and object_type=ObjectType.STAR ({int(ObjectType.STAR)}) for stars; "
                    f"ObjectType.GALAXY={int(ObjectType.GALAXY)})."
                )

    @classmethod
    def read_parquet(
        cls,
        path: str | Path,
        *,
        columns: Sequence[str] | None = None,
    ) -> TruthCatalog:
        instance = super().read_parquet(path, columns=columns)
        if columns is not None:
            names = set(instance.column_names)
            for col_name, (valid, enum_cls) in _ENUM_COLUMNS.items():
                if col_name in names:
                    _validate_enum_column(col_name, instance[col_name], valid, enum_cls)
        return instance

    def to_dict(
        self,
        *,
        band: str | None = None,
        spin2: Spin2Convention | str | None = None,
    ) -> dict[str, np.ndarray]:
        """Convert to the dict-of-arrays catalogue schema used by `observe` and recipes.

        Packs `(e1_int, e2_int)` into `e_int` `(n, 2)`, `(gamma1, gamma2)` into
        `gamma` `(n, 2)`, and `flux_<band>` (nanomaggies) into AB `mag`.
        Refuses to strip `Spin2Convention.HEALPIX` into an unlabeled dict unless
        `spin2` is passed explicitly (`'IAU'` converts `e2_int`/`gamma2` to IAU;
        `'HEALPix'` keeps HEALPix components).
        """
        names = set(self.column_names)
        has_e = "e1_int" in names and "e2_int" in names
        has_g = "gamma1" in names and "gamma2" in names
        if spin2 is None:
            if (has_e or has_g) and self.metadata.spin2 is not Spin2Convention.IAU:
                raise ValueError(
                    "TruthCatalog has spin2='HEALPix'; pass spin2='IAU' to convert to the IAU dict "
                    "schema or spin2='HEALPix' to keep HEALPix components explicitly."
                )
            target_spin2 = self.metadata.spin2
        else:
            target_spin2 = Spin2Convention.parse(spin2)
        sign = np.float32(1.0 if target_spin2 is self.metadata.spin2 else -1.0)

        out = {
            k: self[k]
            for k in (
                "object_id",
                "object_type",
                "morph_type",
                "ra",
                "dec",
                "z_true",
                "hlr",
                "sersic_n",
                "bulge_frac",
                "bulge_hlr",
                "kappa",
                "weight",
                "tomo_bin",
            )
            if k in names
        }
        if has_e:
            out["e_int"] = np.column_stack([self["e1_int"], sign * self["e2_int"]])
        if has_g:
            out["gamma"] = np.column_stack([self["gamma1"], sign * self["gamma2"]])
        if band is None and len(self.metadata.bands) == 1:
            band = self.metadata.bands[0]
        if band is not None and f"flux_{band}" in names:
            out["mag"] = ab_magnitude(self[f"flux_{band}"]).astype(np.float32)
        return out

    @classmethod
    def from_dict(
        cls,
        columns: Mapping[str, Any],
        *,
        band: str,
        metadata: CatalogMetadata | None = None,
        spin2: Spin2Convention | str | None = None,
        seed_manifest: Mapping[str, int] | None = None,
    ) -> TruthCatalog:
        """Build a `TruthCatalog` from a dict-of-arrays catalogue in the `observe` schema.

        Defaults to `Spin2Convention.IAU` unless `metadata`, `spin2`, or `columns["spin2"]`
        declares another convention; conflicting spin-2 declarations raise `ValueError`.
        When `morph_type` is omitted, `ObjectType.GALAXY` rows default to `MorphType.SERSIC`
        and `STAR`/`QUASAR` rows default to `MorphType.POINT`.
        """
        col_spin2 = (
            Spin2Convention.parse(columns["spin2"])
            if "spin2" in columns and columns["spin2"] is not None
            else None
        )
        arg_spin2 = Spin2Convention.parse(spin2) if spin2 is not None else None
        if col_spin2 is not None and arg_spin2 is not None and col_spin2 is not arg_spin2:
            raise ValueError(
                f"Conflicting spin2 conventions: columns['spin2']={col_spin2.value!r} "
                f"vs spin2={arg_spin2.value!r}."
            )
        resolved_spin2 = arg_spin2 or col_spin2
        if metadata is not None:
            if resolved_spin2 is not None and resolved_spin2 is not metadata.spin2:
                raise ValueError(
                    f"Conflicting spin2 conventions: metadata.spin2={metadata.spin2.value!r} "
                    f"vs {resolved_spin2.value!r}."
                )
            meta = metadata
        else:
            meta = CatalogMetadata(
                spin2=resolved_spin2 or Spin2Convention.IAU,
                ellipticity_type=EllipticityType.SHEAR,
                reddening=Reddening.EXTINCTED,
                bands=(band,),
                seed_manifest=seed_manifest,
            )

        ra = np.asarray(columns["ra"], dtype=np.float64)
        dec = np.asarray(columns["dec"], dtype=np.float64)
        n = ra.shape[0]
        if f"flux_{band}" in columns:
            flux = np.asarray(columns[f"flux_{band}"], dtype=np.float32)
        else:
            flux = nanomaggies(columns["mag"]).astype(np.float32)
        e_int = np.asarray(columns["e_int"], dtype=np.float32) if "e_int" in columns else np.zeros((n, 2), dtype=np.float32)
        gamma = np.asarray(columns["gamma"], dtype=np.float32) if "gamma" in columns else np.zeros((n, 2), dtype=np.float32)

        obj_type = (
            _validate_enum_column("object_type", columns["object_type"], _VALID_OBJECT_TYPES, ObjectType)
            if "object_type" in columns
            else np.full(n, int(ObjectType.GALAXY), dtype=np.uint8)
        )
        morph_type = (
            _validate_enum_column("morph_type", columns["morph_type"], _VALID_MORPH_TYPES, MorphType)
            if "morph_type" in columns
            else np.where(
                obj_type == int(ObjectType.GALAXY), int(MorphType.SERSIC), int(MorphType.POINT)
            ).astype(np.uint8)
        )
        z_true = (
            np.asarray(columns["z_true"], dtype=np.float32)
            if "z_true" in columns
            else np.where(obj_type == int(ObjectType.STAR), 0.0, 0.5).astype(np.float32)
        )
        hlr = (
            np.asarray(columns["hlr"], dtype=np.float32)
            if "hlr" in columns or not np.all(morph_type == int(MorphType.POINT))
            else np.zeros(n, dtype=np.float32)
        )

        def _col(name: str, default: Any, dtype: Any) -> np.ndarray:
            if name in columns:
                return np.asarray(columns[name], dtype=dtype)
            return np.full(n, default, dtype=dtype)

        cols = {
            "object_id": np.asarray(columns["object_id"], dtype=np.int64) if "object_id" in columns else np.arange(1, n + 1, dtype=np.int64),
            "object_type": obj_type,
            "ra": ra,
            "dec": dec,
            "z_true": z_true,
            "e1_int": e_int[:, 0],
            "e2_int": e_int[:, 1],
            "gamma1": gamma[:, 0],
            "gamma2": gamma[:, 1],
            "kappa": _col("kappa", 0.0, np.float32),
            "weight": _col("weight", 1.0, np.float32),
            "sed_id": _col("sed_id", 0, np.int32),
            "morph_type": morph_type,
            "hlr": hlr,
            "sersic_n": _col("sersic_n", 1.0, np.float32),
            "bulge_frac": _col("bulge_frac", 0.0, np.float32),
            "bulge_hlr": _col("bulge_hlr", np.nan, np.float32),
            "tomo_bin": _col("tomo_bin", -1, np.int16),
            "inj_tier": _col("inj_tier", 0, np.uint8),
            "inj_weight": _col("inj_weight", 1.0, np.float32),
            "pair_id": _col("pair_id", -1, np.int64),
            "rot_angle": _col("rot_angle", 0.0, np.float32),
            f"flux_{band}": flux,
        }
        return cls.from_arrays(cols, metadata=meta)

    def magnification(self) -> np.ndarray:
        """Return lensing magnification `mu = [(1 - kappa)^2 - |gamma|^2]^{-1}` per row."""
        k = self["kappa"].astype(np.float64)
        g1 = self["gamma1"].astype(np.float64)
        g2 = self["gamma2"].astype(np.float64)
        return (1.0 / ((1.0 - k) ** 2 - g1 * g1 - g2 * g2)).astype(np.float32)

    def _with_column(self, table: pa.Table, name: str, array: pa.Array) -> pa.Table:
        idx = table.schema.get_field_index(name)
        if idx >= 0:
            return table.set_column(idx, name, array)
        return table.append_column(pa.field(name, array.type, nullable=False), array)

    def _with_moved_positions(
        self,
        table: pa.Table,
        selected: np.ndarray,
        matrix: np.ndarray,
        tangent_center: tuple[float | np.ndarray, float | np.ndarray],
    ) -> pa.Table:
        ra, dec = self["ra"], self["dec"]
        pre_ra = self["prelensed_ra"] if "prelensed_ra" in self.column_names else ra
        pre_dec = self["prelensed_dec"] if "prelensed_dec" in self.column_names else dec
        ra0, dec0 = (np.broadcast_to(c, ra.shape)[selected] for c in tangent_center)
        u, v = _gnomonic_project_west_north(ra[selected], dec[selected], ra0, dec0)
        moved = matrix @ np.stack([u, v])
        ra_new, dec_new = ra.copy(), dec.copy()
        ra_new[selected], dec_new[selected] = _gnomonic_deproject_west_north(*moved, ra0, dec0)
        for name, values in (
            ("ra", ra_new), ("dec", dec_new), ("prelensed_ra", pre_ra), ("prelensed_dec", pre_dec)
        ):
            table = self._with_column(table, name, pa.array(values, type=pa.float64()))
        return table

    def with_added_shear(
        self,
        dg1: float,
        dg2: float,
        *,
        shear_positions: bool = False,
        tangent_center: tuple[float | np.ndarray, float | np.ndarray] | None = None,
        mask: np.ndarray | None = None,
    ) -> TruthCatalog:
        """Return a copy with `(dg1, dg2)` added to extragalactic `(gamma1, gamma2)`.

        Stars (`object_type == ObjectType.STAR`) are left untouched. When
        `shear_positions=True`, selected positions are gnomonically sheared around
        `tangent_center=(ra0_deg, dec0_deg)` in `(West, North)` tangent coordinates
        (respecting `metadata.spin2`), saving originals in `prelensed_ra`/`prelensed_dec`.
        """
        selected = self["object_type"] != int(ObjectType.STAR)
        if mask is not None:
            selected = selected & np.asarray(mask, dtype=np.bool_)
        g1, g2 = self["gamma1"].copy(), self["gamma2"].copy()
        g1[selected] += np.float32(dg1)
        g2[selected] += np.float32(dg2)
        updated = self._with_column(self.table, "gamma1", pa.array(g1, type=pa.float32()))
        updated = self._with_column(updated, "gamma2", pa.array(g2, type=pa.float32()))
        if shear_positions:
            if tangent_center is None:
                raise ValueError(
                    "tangent_center=(ra0_deg, dec0_deg) is required when shear_positions=True."
                )
            g_sq = float(dg1) ** 2 + float(dg2) ** 2
            if g_sq >= 1.0:
                raise ValueError(f"Added shear magnitude must be < 1, got |dg|^2={g_sq}")
            g1_iau = float(dg1)
            g2_iau = float(dg2) if self.metadata.spin2 is Spin2Convention.IAU else -float(dg2)
            matrix = np.array([[1.0 + g1_iau, g2_iau], [g2_iau, 1.0 - g1_iau]]) / np.sqrt(1.0 - g_sq)
            updated = self._with_moved_positions(updated, selected, matrix, tangent_center)
        return TruthCatalog(table=updated, metadata=self.metadata)

    def with_magnification(
        self,
        dkappa: float,
        *,
        magnify_positions: bool = False,
        tangent_center: tuple[float | np.ndarray, float | np.ndarray] | None = None,
    ) -> TruthCatalog:
        """Return a copy with `dkappa` added to extragalactic `kappa`.

        Stars are left untouched. Fluxes and half-light radii stay pre-magnification.
        When `magnify_positions=True`, extragalactic positions dilate radially around
        `tangent_center` by `1 / (1 - dkappa)`.
        """
        if float(dkappa) >= 1.0:
            raise ValueError(f"dkappa must be < 1, got {dkappa}")
        extragal = self["object_type"] != int(ObjectType.STAR)
        kappa = self["kappa"].copy()
        kappa[extragal] += np.float32(dkappa)
        updated = self._with_column(self.table, "kappa", pa.array(kappa, type=pa.float32()))
        if magnify_positions:
            if tangent_center is None:
                raise ValueError(
                    "tangent_center=(ra0_deg, dec0_deg) is required when magnify_positions=True."
                )
            updated = self._with_moved_positions(
                updated, extragal, np.eye(2) / (1.0 - float(dkappa)), tangent_center
            )
        return TruthCatalog(table=updated, metadata=self.metadata)


@dataclass(frozen=True)
class MeasuredCatalog(_ColumnarCatalog):
    """Measured source catalogue returned by a pipeline adapter."""

    _catalog_type: ClassVar[str] = "measured"
    _base_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]] = _MEASURED_BASE_FIELDS
    _optional_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]] = _MEASURED_OPTIONAL_FIELDS
    _band_prefixes: ClassVar[tuple[str, ...]] = ("flux", "flux_err")
    _paired_columns: ClassVar[tuple[tuple[str, str], ...]] = (("ra_noshear", "dec_noshear"),)

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        self._init_table()
        if "mdet_step" in self.table.column_names:
            bad = set(self.table["mdet_step"].unique().to_pylist()) - set(MDET_STEPS)
            if bad:
                raise ValueError(
                    f"Invalid mdet_step values {sorted(bad)}; expected subset of {sorted(MDET_STEPS)}."
                )

    @property
    def extra_columns(self) -> tuple[str, ...]:
        """Return names of survey/pipeline columns beyond the core `MeasuredCatalog` schema."""
        core = {f.name for f in self._schema(self.metadata)}
        return tuple(name for name in self.table.column_names if name not in core)


@dataclass(frozen=True)
class MatchedTable(_ColumnarCatalog):
    """Outer-joined truth-to-measured match table produced by `measure.match`."""

    _catalog_type: ClassVar[str] = "matched"
    _base_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]] = _MATCHED_BASE_FIELDS
    _optional_fields: ClassVar[tuple[tuple[str, pa.DataType], ...]] = ()

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        self._init_table()

    @property
    def extra_columns(self) -> tuple[str, ...]:
        """Return names of joined truth/measured columns beyond the core match schema."""
        core = {f.name for f in self._schema(self.metadata)}
        return tuple(name for name in self.table.column_names if name not in core)
