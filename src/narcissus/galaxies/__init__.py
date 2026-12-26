"""Galaxies: the objects on the lightcone, before any survey observes them.

- `clustering`: positions and redshifts that trace the matter shells, with bias, halo occupation,
  redshift-space distortions and lensing.
- `population`: multi-band galaxy, star and quasar properties.
- `sources`: the shear field a source sample measures, with reduced shear, magnification and source clustering.
- `dust`: dust around foreground galaxies, which dims and reddens the sources behind it.
- `halo_alignments`: intrinsic alignments of central and satellite galaxies from their haloes.
- `catalog`: lensing fields evaluated at galaxy positions and applied to galaxy shapes.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["clustering", "population", "sources", "dust", "halo_alignments", "catalog"])
