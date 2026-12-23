"""Redshifts of simulated galaxies, and groups of objects with similar features.

- `frostz`: differentiable template-fitting photometric redshifts, and each galaxy's share in tomographic bins.
- `calibration`: self-organising maps.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["frostz", "calibration"])
