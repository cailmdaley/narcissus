"""Measurement: from survey images to a measured catalogue matched to the truth.

- `sextractor`, `sep`, `shapepipe`, `metadetect`, `tractor`, `genshear`: adapters that run a measurement
  code and return a `MeasuredCatalog`.
- `match`: the function joining measured objects to the truth catalogue.
- `neighbours`: the neighbour mask, and the companions a detection catalogue failed to deblend.
- `response`: shear response of a mean shape, from metacalibrated images or from sheared simulations.
- `blending`: shear bias and effective redshift distribution from matched catalogues.

The adapters' functions are also available from the package itself. An adapter such as
`narcissus.measure.tractor.fit_tractor_stamp` works in a container without `pyarrow` or `jax`.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["blending", "genshear", "metadetect", "neighbours", "response", "sep", "sextractor", "shapepipe", "tractor"],
    {
        "genshear": [
            "GenshearConfig",
            "genshear_estimate_to_measured_catalog",
            "psf_matched_detect",
            "run_genshear",
        ],
        "match": ["match"],
        "metadetect": [
            "MetadetectConfig",
            "build_metadetect_config",
            "capped_recon_psf",
            "make_ngmix_mbobs",
            "metadetect_results_to_measured_catalog",
            "patch_piff_header_wcs_loader",
            "run_metadetect_cell",
        ],
        "sep": ["SepConfig", "run_sep"],
        "sextractor": [
            "SExtractorConfig",
            "resolve_container",
            "run_sextractor",
            "sextractor_fits_to_measured_catalog",
        ],
        "shapepipe": ["read_final_cat", "run_shapepipe"],
        "tractor": [
            "TractorConfig",
            "TractorExposure",
            "fit_tractor_stamp",
            "run_tractor_stamp",
            "tractor_sources_to_measured_catalog",
        ],
    },
)
