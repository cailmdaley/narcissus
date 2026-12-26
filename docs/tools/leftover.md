# `leftover`: what a sharper telescope's image leaves unexplained

A space telescope sees a galaxy's true shape almost directly.
Take its PSF out of the image, put the ground-based PSF in, and you have a prediction of the ground-based image.
`narcissus.measure.leftover` fits what remains after the prediction is subtracted.
The galaxy's own shape and its cosmic shear are in both images and cancel, so ordinary galaxies can test a PSF model beside the stars.

Each object gets two linear fits:

- **`psf`** asks which shear (`g1`, `g2`) and relative growth of area (`dT`) the ground's PSF model would need. A star answers in the same units as a galaxy.
- **`shape`** asks which shear (`s1`, `s2`) and growth (`sT`) the galaxy itself would need. This is its additive shear error.

Two more modules complete the test:

- **`star_psf`** builds the ground's PSF from an image's own stars. It judges each star with a model that never saw it.
- **`shared_error`** compares stars with galaxies: on average, along the PSF's own pattern, and in pairs. It draws mocks in which both hold one patchy PSF error at their real places.

## Usage

```python
from narcissus.measure.leftover import GroundPSF, leftovers
from narcissus.measure.star_psf import StarPSF, isolated, stack_stars

# sharp, ground: functions (x, y, side) -> (pixels, offset), on one grid of 0.1 arcsec; xy: every source, in pixels
stars = StarPSF(ground, xy, isolated(xy, candidates, flux, light, radius=60))
sharp_psf, n = stack_stars(sharp, xy, sharp_stars)
columns, sky = leftovers(sharp, ground, size, xy, mag, sharp_psf, GroundPSF(stars))
```

`columns["g1"]` has the error `g1_err` from the ground's noise and `g1_vis` from the sharp image's noise.
`R` is the response of the galaxy's shear to an error of the ground's PSF, and `RV` to an error of the sharp PSF.

To run the test on public Euclid and UNIONS $r$ images, use the scripts in [`validation/galaxies_test_psf`](https://github.com/cailmdaley/narcissus/tree/main/validation/galaxies_test_psf).

## Checks

- **A known error comes back.** With the PSF model of five real tiles spoiled by 0.010 in $g_1$ and 3% in area, galaxies return 0.0098 and 3.03%.
- **A missing pattern is seen.** With a PSF model that is the same across each tile, the leftover shear follows the PSF's true pattern at 13σ.

## Limitations

- The test sees errors of the PSF model. It can't see a shape code that leaks a correct PSF into its shapes, because it never runs that code. `shape_leak.py` in the same folder tests that on simulated galaxies.
- An error of the sharp telescope's PSF enters the leftover shear times about −0.15. Euclid's PSF varies across a tile, and one PSF per tile is not enough for a survey-sized test.
- A galaxy's size depends on wavelength. Galaxies larger than 0.6″ are 7 to 9% larger in $r$ than in Euclid's broad VIS band, so use smaller ones to test the PSF's size.
- Noise in the sharp image biases the fit. `leftovers` measures and removes this bias, but the corrected shears then respond 1.1 to 1.3 times more than `R` says. Compare correlations of galaxies and stars with the uncorrected shears, `s1 + s1_bias`.
- Multiplicative shear bias, detection, and selection leave no trace here.
