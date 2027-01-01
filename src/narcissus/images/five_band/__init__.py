"""Five-band UNIONS forward-modeling pipeline: truth, bright stars, r exposures, coadds, and HSC PSFs.

Call `draw_five_band_block`, which runs every stage for one block. The stages are:

- `truth`: SKiLLS galaxies with deep COSMOS2020+CANDELS counts, five-band COSMOS2020 colors,
  Milky Way dust, bulge-plus-disk morphology, TRILEGAL stars with colors, and shear/slice/turn arms.
- `bright_stars`: offline-first Gaia DR3 / TRILEGAL bright stars (`r = 7-17.5`) and per-exposure
  wing/halo parameters.
- `draw_r`: batched JAX MegaCam `r` single-exposure rendering with chromatic PSF (`g_psf` dilution),
  smooth PSF wings, delivered CFIS exposures with cosmic rays and `1/rms^2` weights, and SWarp coadds.
- `draw_coadd`: `u, g, i, z, z2` coadds with donor PSF (`StackedPsf` / `HscPsf` of the visits at each place),
  `lanczos=False` batched JAX rendering, donor correlated noise, photon noise, steepness weights,
  and bright-star wings.
- `hsc_psf`: rotated donor HSC `CoaddPsf` archive attachment for Subaru `g` and `z` coadds.
- `pipeline`: `draw_five_band_block` and `dust_of_donor` composing all stages for one block.
"""

from ..._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["truth", "companions", "bright_stars", "draw_r", "draw_coadd", "hsc_psf", "pipeline"],
    {"pipeline": ["POSITION_ERRORS", "draw_five_band_block", "dust_of_donor"]},
)
