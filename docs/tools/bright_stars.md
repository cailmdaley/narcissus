# `images.bright_stars`: stars as MegaCam records them

Use `narcissus.images.bright_stars` to add stars brighter than about r = 17.5 to a drawn chip.
A PSF model ends about 30 pixels from the star. A bright star's light goes on for hundreds of pixels, and its charge bleeds along the column.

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

- **Six exposures, 197 stars**: the median leftover is 0.038, from 0.032 to 0.052 per exposure, against 0.32 for the light itself and 0.025 at random places. These exposures are among the 19 that the shared shapes were fitted to.
- **Shapes from another field.** Fitted to the rings of 11 exposures of one field and tested on eight elsewhere, with the neighbors' light left in, the formula leaves 0.048 to 0.050. The circular profile of half of an exposure's own stars leaves 0.045 around the other half.

## Limitations

- The reflection has no central hole and no shadows of the spider's arms, which show around stars brighter than about r = 9.
- The halo is 10% to 17% stronger per degree toward the north of the field. The model leaves this out: it doesn't change the score.
- The spikes are an average. Their light changes by a factor of 5 between exposures, and by up to 4 between the rows and the columns of one exposure.
- All 19 exposures are in the r band.
