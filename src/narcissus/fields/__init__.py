"""Fields on the sky: matter shells on the lightcone and everything they source before galaxies are drawn.

- `sht`: spherical harmonic transforms on HEALPix maps, Gauss-Legendre grids and arbitrary points.
- `lognormal`: correlated lognormal matter shells.
- `gptg`: generalized point-transformed Gaussian shells with two independent tails.
- `extend`: conditional high-redshift lognormal extension of simulated matter shells.
- `nbody`: matter shells from Lagrangian perturbation theory and particle-mesh gravity.
- `halos`: Friends-of-Friends and spherical-overdensity halo finder on periodic boxes and particle lightcones.
- `condition`: matter realisations constrained by observed maps.
- `lensing`: Born convergence and shear.
- `raytrace`: multi-plane ray tracing beyond the Born approximation.
- `alignments`: intrinsic alignments of galaxy shapes.
- `baryons`: baryonic feedback on power spectra and shells.
- `baryonify`: baryonification of shells around haloes, halo gas (Compton-y, optical depth, kSZ) painting, and linear-theory velocity shells.
- `cmb`: CMB-lensing tail, observation model, lensed CMB maps, and full-sky quadratic estimator.
- `extragalactic`: cosmic infrared background, radio sources and per-frequency tSZ painted from haloes.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["sht", "lognormal", "gptg", "extend", "nbody", "halos", "condition", "lensing", "raytrace", "alignments", "baryons",
     "baryonify", "cmb", "extragalactic"],
)
