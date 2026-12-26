"""Measurement: from survey images to a measured catalogue matched to the truth.

- `shapepipe`: runs ShapePipe, the UNIONS shape pipeline, on simulated tiles and reads its catalogues.
- `sep`: a stand-in measurement in seconds, for quick tests of the machinery only.
- `match`: the function joining measured objects to the truth catalogue.
- `neighbours`: the true companions a detection catalogue failed to deblend.
- `star_psf`: a PSF for one image from its own stars.
- `leftover`: what is left of each object after a sharper telescope's image, given the PSF of this one, is subtracted.
- `shared_error`: whether those leftovers hold the same PSF error in stars and in galaxies.

The functions of `shapepipe` and `sep`, and `match`, are also available from the package itself.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["leftover", "neighbours", "sep", "shapepipe", "shared_error", "star_psf"],
    {
        "match": ["match"],
        "sep": ["SepConfig", "run_sep"],
        "shapepipe": ["read_final_cat", "run_shapepipe"],
    },
)
