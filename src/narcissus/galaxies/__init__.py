"""Galaxies: the objects on the lightcone, before any survey observes them.

- `clustering`: positions and redshifts that trace the matter shells, with bias, halo occupation,
  redshift-space distortions and lensing.
- `population`: multi-band galaxy, star and quasar properties.
- `spectra`: physical galaxy SEDs from star formation, metallicity, dust, emission lines and 3.3 um PAH, with chromatic PSF moments.
- `sources`: the shear field a source sample measures, with reduced shear, magnification and source clustering.
- `halo_alignments`: intrinsic alignments of central and satellite galaxies from their haloes.
- `shapes`: the ellipticity of a sheared galaxy.
- `catalog`: lensing fields evaluated at galaxy positions and applied to galaxy shapes.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["clustering", "population", "spectra", "sources", "halo_alignments", "shapes", "catalog"])
