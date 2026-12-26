"""Observe: true catalogue to measured catalogue, through pixels, an emulator, or an analytic model.

- `analytic`: catalogue-level analytic response, multiplicative bias, and Gaussian noise (`observe`, `draw_latents`).
- `emulated`: catalogue-level observation from a fitted `TransferModel` (`observe`, `observe_sampled`).
- `pixels`: pixel-level oracle composing injection, coaddition, measurement, and matching (`observe`).
- `transfer`: neural emulator of detection, measured quantities, shapes, and shear response.
- `neighbor_light`: what a galaxy beside a point source does to its magnitude in three surveys.
- `psf_leakage`: galaxy shapes that follow the PSF model of their exposures and its error.
- `selection`: how observing conditions imprint on a galaxy sample, expected spectra, and magnification response.
- `closure`: checks that license an emulator against its pixel oracle.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["analytic", "closure", "emulated", "neighbor_light", "pixels", "psf_leakage", "selection", "transfer"],
)
