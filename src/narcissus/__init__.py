"""A differentiable forward model of a galaxy survey, from the cosmology to the measured catalogue.

The subpackages follow the stages of the model:

- `contracts`: the data formats the stages exchange.
- `cosmology`: background, matter power spectra and angular power spectra.
- `fields`: matter shells on the lightcone, and the lensing, alignment and CMB-lensing fields they source.
- `galaxies`: galaxy positions, properties and shapes drawn from the fields.
- `survey`: observing conditions and survey-specific loaders.
- `images`: PSFs, rendered and injected sources, and coadded images.
- `measure`: ShapePipe run on simulated images, a quick stand-in for tests, and the match to the truth.
- `observe`: true catalogue to measured catalogue (pixel oracle, transfer emulator, selection, closure).
- `redshift`: photometric redshifts of simulated galaxies, and self-organising maps.
- `fullshape`: three-dimensional redshift-space clustering.
- `recipes`: end-to-end forward-model recipes (`draw_latents`, `simulate`, `log_density`).
- `inference`: optional samplers, parameter transforms, and neural posterior estimation.

Subpackages and their modules load on first use, so each needs only its own optional dependencies.
"""

from ._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    [
        "contracts",
        "cosmology",
        "fields",
        "fullshape",
        "galaxies",
        "images",
        "inference",
        "measure",
        "observe",
        "recipes",
        "redshift",
        "survey",
    ],
)
