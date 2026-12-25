# `images.bright_stars`: stars as MegaCam records them

Use `narcissus.images.bright_stars` to add stars brighter than about r = 17.5 to a drawn chip.
A PSF model ends about 30 pixels from the star. A bright star's light goes on for hundreds of pixels, and its charge bleeds along the column.

![Part of a real MegaCam chip, and the same part drawn with its Gaia stars and simulated galaxies](../figures/bright_stars.png)

## Usage

```python
from narcissus.images import ChipDrawer, add_stars, bleed, psf

drawer = ChipDrawer(header, psf.smooth_wings(basis), frame)
add_stars(canvas, drawer, x, y, flux, wing, halo, center)  # noiseless light, added to the chip
chip = bleed(canvas + sky)                                 # charge above the full well fills the column
```

`x, y` are 1-based pixels, and stars off the chip leave light on it. `center` is the field's center in the same pixels.
Clip the chip at `delivered.CEILING` after you add noise; `as_delivered` does so.
Nothing is flagged, as in most of a real chip's bled columns.
In the `u`, `g`, `i`, and `z` coadds, [`draw_coadd.py --bright-stars`](bands.md) draws the same stars with the wing of the donor tile's own bright stars. Between 12 and 33 pixels from stars of G = 15 to 16, the drawn light is 0.98 to 1.05 of the real tile's in `g` and `i`. In `u` (1.35 to 1.9) and `z` (0.81 to 0.85), most of the offset is already there in the star's core, so it likely comes from the color each star is given.

In `narcissus.observe.pixels.observe`, pass `cond["bright_stars"]` (a `bright_stars.py` `.npz` path or dict, or `True` to render bright stars already in the truth catalog) so `injection.inject` draws bright stars with smooth PSF wings and column bleeding and ShapePipe receives `G <= 17.5` stars in `gaia_star_cat` alongside separated Gaia binaries and certified single stars in `gaia_binary_cat`.
`validation/leakage_sims/bright_stars.py` runs offline on compute nodes from any local HEALPix-indexed UNIONS Gaia HDF5 table (`gaia_dr3_unions.h5`, `gaia_dr3_colours_unions.h5`, or `gaia_dr4_unions.h5`), falling back to reproducible TRILEGAL bright stars when no local Gaia file covers the block.

## Model

All lights are per unit of the star's flux, so every star of an exposure has the same light.

- **Two numbers per exposure.** `wing` is the strength of the r^(-11/3) wing of atmospheric turbulence at 30 pixels, and `halo` that of an r^(-2.39) halo at 60 pixels, both in 10⁻⁸ of the flux per pixel. The halo changes from night to night, from 7 to 31 on 19 exposures.
- **An exponential shelf**, 1.15 × 10⁻⁸ with a scale of 560 pixels.
- **A reflection inside the camera**, a disc 265 pixels in radius, shifted by 0.0062 of the way to the field's center.
- **A cross of spikes** along rows and columns.
- **Bled charge.** A pixel holds 1.3 × 10⁵ ADU. The excess fills the column evenly upward and downward.

If you have no real image of an exposure, draw `halo` from `HALOS`, and take `wing` from `wing_of` and the PSF model's light at 30 pixels.

## Validation

`validation/validate_bright_stars.py` draws every bright Gaia star of a real exposure and measures what is left in rings from 40 to 320 pixels around stars of r = 8 to 12, in units of the pixel noise.

- **Six exposures, 197 stars.** The median leftover is 0.037, from 0.030 to 0.049 per exposure, against 0.32 for the light itself and 0.025 at random places. These exposures are among the 19 that the shared shapes were fitted to.
- **Shapes from another field.** With the slope of the halo and the shelf fitted to another field alone, the same test gives 0.037 again. The reflection, the spikes, and the full well still come from these exposures among others.
- **Saturated rows.** Stars of r = 9 to 13 saturate as many rows as real ones, to within 5%.
- **Every star on one curve.** The rings of 508 stars of r = 8 to 12 in 19 exposures follow the formula to 5% on average from 35 to 280 pixels, with no trend in magnitude.

To repeat the first test, give the script a work folder and each exposure with its PSFEx models:

```bash
python validation/validate_bright_stars.py WORK 2236653p.fits.fz 2236653.tar
```

## Limitations

- The reflection has no central hole and no shadows of the spider's arms, which show around stars brighter than about r = 9.
- The halo is 10% to 17% stronger per degree toward the north of the field. The model leaves this out: it doesn't change the score.
- The spikes are an average. Their light changes by a factor of 5 between exposures, and by up to 8 between the rows and the columns of one exposure.
- Real stars also have faint radial streaks out to at least 150 pixels, brightest around the brightest stars. Drawn ones are smooth, so they give a pipeline fewer false detections than real ones may.
- All 19 exposures are in the r band.
