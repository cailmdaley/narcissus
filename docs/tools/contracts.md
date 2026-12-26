# `contracts`: conventions, Parquet boundaries, and pixel-path tables

Inside `narcissus`, you pass catalogs as plain dicts of equal-length arrays (see [`recipes`](../recipes.md)).
`narcissus.contracts` defines the convention tags, Parquet metadata checks, and typed Apache Arrow tables used at the file boundary and in the pixel path (GalSim injection, measurement adapters, and matching).

`narcissus.contracts` provides these public types:

- **Convention tags and shared enums.** `Spin2Convention`, `EllipticityType`, `Reddening`, `ObjectType`, `MorphType`, `InjectionFlag`, `BackgroundMode`, `RenderMode`, and `StampOrigin`.
- **Metadata.** `CatalogMetadata` and `ExposureMetadata` serialize conventions and random-seed manifests to JSON under `CONVENTIONS_META_KEY` (`b"narcissus.conventions"`).
- **Catalog tables.** `TruthCatalog` holds one row per object entering the observing layer, `MeasuredCatalog` holds columns returned by a measurement adapter, and `MatchedTable` outer-joins truth with measurements.
- **Pixel-path conditions.** `ExposureTable` stores per-`(exp_id, ccd_id, band)` CCD metadata and queries exposures by sky bounding box, `PsfStamp` holds an evaluated 2D PSF postage stamp, and `PsfField` and `SurveyConditions` are runtime-checkable protocols.

Every `read_parquet` method refuses a Parquet file whose convention metadata is missing, malformed, uses an unknown enum value, or has the wrong catalog type.

## Usage

```python
from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)

meta = CatalogMetadata(
    spin2=Spin2Convention.IAU,
    ellipticity_type=EllipticityType.SHEAR,
    reddening=Reddening.INTRINSIC,
    bands=("cfis_megacam_r",),
    seed_manifest={"positions": 1, "shapes": 2},
)
truth = TruthCatalog.from_arrays(columns, meta)  # dict of 1-D NumPy arrays
truth.write_parquet("truth.parquet")
truth = TruthCatalog.read_parquet("truth.parquet")

# Convert between TruthCatalog and the dict-of-arrays observe schema.
cat_dict = truth.to_dict(band="cfis_megacam_r")
rebuilt = TruthCatalog.from_dict(cat_dict, band="cfis_megacam_r")

# Build a sheared arm for shear-response measurements; stars stay untouched.
plus = truth.with_added_shear(0.02, 0.0, shear_positions=True, tangent_center=(253.25, 24.85))
```

Call `to_dict` and `from_dict` on `TruthCatalog` to cross between the pixel path and the dict-of-arrays catalog schema (packing `e_int`, `gamma`, and AB `mag`, and preserving `object_type`, `morph_type`, and Sérsic columns).
`to_dict` refuses to strip `Spin2Convention.HEALPIX` into an unlabeled dict unless you pass `spin2="IAU"` or `spin2="HEALPix"`, and `TruthCatalog` validates `ObjectType`/`MorphType` codes and rejects stars carrying extended galaxy or lensing properties.
Call `with_magnification` for the magnification counterpart of `with_added_shear`, and call `ExposureTable.query(ra, dec, band=...)` to find overlapping exposures.
`MeasuredCatalog`, `MatchedTable`, and `ExposureTable` also expose `to_dict(columns=None)`.

Key conventions:

- **Spin-2 sign.** `Spin2Convention.IAU` (GalSim, ShapePipe, metadetect, TreeCorr) defines $\epsilon_2 = -\gamma_{2,\rm HEALPix}$; `Spin2Convention.HEALPIX` matches `ducc0`, `healpy`, and GLASS.
- **Ellipticity.** `EllipticityType.SHEAR` defines $|\epsilon| = (1 - q)/(1 + q)$ with $\langle\epsilon\rangle = g$; `DISTORTION` defines $|\chi| = (1 - q^2)/(1 + q^2)$.
- **Units.** Coordinates are ICRS degrees in `float64`; fluxes are linear AB nanomaggies (`flux_<band>`, $m_{\rm AB} = 22.5 - 2.5\log_{10} F$); radii are circularized $\sqrt{ab}$ in arcsec.
- **Lensing applied once.** Shapes, fluxes, and radii in `TruthCatalog` are pre-lensing; [`images`](images.md) applies shear and magnification from `gamma1`, `gamma2`, and `kappa`.
- **Tangent frame.** `with_added_shear` shears positions in the gnomonic `(West, North)` tangent plane, matching GalSim `CelestialCoord.project` and FITS WCS.

For column lists, dtypes, and flag bits, see the [`contracts` API reference](../api/contracts.md).

## Validation

Run the contract suite with `OMP_NUM_THREADS=2 pytest tests/test_contracts.py` (16 tests on a synthetic 500-object UNIONS tile with three MegaCam-like CCDs).

| What | Reference | Agreement |
|---|---|---|
| Gnomonic position shearing in `with_added_shear` | GalSim `CelestialCoord.project`, `deproject`, and `Shear.getMatrix()` | within $10^{-11}$ deg in RA and Dec (25 objects) |
| Per-row companion shearing | GalSim `Shear.getMatrix()` on 40 pairs | within $10^{-6}$ arcsec offset and $10^{-12}$ deg primary position |
| Parquet round trip of truth, measured, matched, and exposure tables | Input tables before writing | exact; readers refuse missing, malformed, or wrong-type metadata |
| `TruthCatalog.to_dict` and `from_dict` round trip | Input `TruthCatalog` | exact for coordinates and ellipticities; within $10^{-6}$ relative error for positive fluxes |

## Limitations

- The Arrow-backed tables aren't differentiable; convert to a dict of arrays before passing data into JAX tools.
- `TruthCatalog` rejects unknown columns; `ExposureTable`, `MeasuredCatalog`, and `MatchedTable` accept extra pipeline columns.
- `PsfField` and `SurveyConditions` are structural protocols; the UNIONS loaders live in [`surveys`](surveys.md), and `HealpixSkyConditions` lives in `narcissus.survey.surveys.unions_sky`.
