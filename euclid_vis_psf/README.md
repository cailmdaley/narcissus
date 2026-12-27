# Euclid's VIS PSF, and what UNIONS sees of the same galaxies

This folder is a temporary home. It analyzes real, public data, so it belongs in an analysis repository and not in Narcissus. Everything it needs is in the folder, except two functions of `narcissus` (`psf_basis_kspace` and `psfex_terms`).

`vis_psf.py` gives the point-spread function (PSF) of Euclid's DR1 VIS mosaics at any place of a tile:

```python
import archive
from vis_psf import Camera

camera = Camera()                               # reads vis_psf_dr1.npz
layers = archive.layers(102162043)              # which exposures cover the tile: a 1 MB table
wavelength = camera.wavelength(g, r, i, z)      # from the catalog's fluxes
images, n = camera.mosaic(layers, header, ra, dec, wavelength)
psf = camera.with_wings(images)                 # 81 x 81 pixels of 0.1", unit sum
```

## What the model is

- One mean image and 14 patterns on a grid of a third of a pixel, solved from stars at their own pixel phases.
- Their strengths are a quadratic in each of the 144 quadrants, plus terms in the mean wavelength of the light, the charge collected, and a plane for each exposure.
- The mosaic is a median of all exposures, long and short alike, each resampled bilinearly. For a source fainter than the sky, that acts as a mean with weights 1/noise. The bilinear blur makes the PSF about 18% larger in area.
- Beyond 1.3" the wings are those of bright Gaia stars. They hold 5.5% of the light beyond 1".

## What it was checked against

1,380 stars from 29 tiles that entered no fit, star minus model. Ellipticities are in shear units (half of the usual ellipticity). Errors on the correlation come from leaving out patches of sky; the error on the area is mostly that of the faint wing under the core:

| | one PSF per tile | this model |
|---|---|---|
| scatter in g1, g2 | 0.0102, 0.0072 | 0.0039, 0.0035 |
| scatter in area | 4.5% | 0.95% |
| correlation xi+ at 12 to 40' | (-3.9 ± 1.0) × 10⁻⁶ | (0.15 ± 0.22) × 10⁻⁶ |
| the same at 2 to 4' | 67 × 10⁻⁶ | 4 × 10⁻⁶ |
| mean area | | (0.0 ± 0.2)% |

## Limits

- The file knows 255 exposures taken between October 2024 and May 2025. For any other, `make_psf.py` measures a constant from its stars. About 30 stars fix the area to 0.2%; a tile alone has too few for exposures that only touch its edge. Without that constant, the mean area is off by 0.4%.
- Use it for faint sources. For bright stars, add the charge term and draw each star at its own pixel phase, because the median isn't linear.
- A source without positive fluxes in all four bands gets the median color. That matters for size, much less for shape.

## Files

| file | what it does |
|---|---|
| `archive.py` | reads the public bucket by byte ranges |
| `vis_psf.py`, `vis_psf_dr1.npz` | the PSF model |
| `make_psf.py TILE` | the PSF at each object of a tile |
| `compare.py TILE OUT.fits {one,each}` | what is left of each object in the UNIONS r mosaic, with one VIS PSF per tile or one for each object |
| `galaxies_only.py`, `sampling.py` | tests on those tables: do galaxies and stars hold the same PSF error? |
| `leftover.py`, `shared_error.py`, `star_psf.py`, `euclid.py`, `pilot_tests.py`, `tomography.py`, `read_asks.py` | taken from the branch `epona/psf-reaches-galaxies`, made to run from this folder |

The tile's files (VIS and CFIS-R mosaics, `FINAL-CAT`, `FINAL-MORPH-CAT`) go in `$EUCLID_TILES/TILE/`. To run the tests, use `PYTHONPATH=.:../src pytest tests` in this folder.
