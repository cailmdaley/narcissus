# `psf`: true PSFs for simulations

`narcissus.images.psf` provides the point-spread function (PSF) that a simulation draws its stars and galaxies with (`psf_true`).
You can take it from physics or from a real survey:

- **From physics.** `PhysicalPsfField` simulates a ground-based exposure in GalSim: phase screens blown by the wind, telescope optics, chip heights, tilts and flatness, refraction, wavelength, guiding jitter, and charge diffusion.
  `simulate_star_moments` returns the second moments of many stars and the part of each cause, and `draw_star_moments` also draws the observing conditions.
  `simulate_pixel_exposure` draws noisy stamps of the stars of a 40-chip MegaCam exposure and evaluates the true PSF at any position and color.
- **From the survey.** [`PsfExField`](surveys.md) evaluates the PSFEx models of real exposures.
  `draw_residual_grids` adds what those models get wrong, and `smooth_wings` replaces the noise in their wings.
  The [leakage simulations](https://github.com/cailmdaley/narcissus/tree/main/validation/leakage_sims) draw their tiles this way.

`PhysicalPsfField` and `PsfExField` implement the [`PsfField`](contracts.md) protocol and return stamps with unit sum.
To fit a PSF model to stars, or to measure its residuals on real ones, use ShapePipe (`jax_psf_package`, and `psfex_interp` in validation mode).

## Usage

Test a PSF fit on stars whose true PSF you know:

```python
from narcissus.images import psf

exposure = psf.simulate_pixel_exposure(seed=1)
stars = ~exposure.is_reserve            # fit exposure.stamps_noisy[stars], masked by exposure.badpix
truth = exposure.eval_true_psf_at(ccd, x, y, gi_color=0.5)
score = psf.score_pixel_model_on_exposure(exposure, model_stamps, truth=truth)
print(score["true_var_e_per_comp"], score["true_mean_dT_over_T"])
```

Ellipticities are reduced shear, as in GalSim's `observed_shape.g1`, and sizes are $T = 2\sigma^2$ in arcsec².
See the [API reference](../api/images.md).

## Validation

The [study of the simulators](../studies/psf-simulators.md) compares them with real stars.
In 200 s exposures, the part of a chip's ellipticity field that the rest of the exposure doesn't predict has a variance of (48.1 ± 3.6) × 10⁻⁶, against 49.7 × 10⁻⁶ on 5.4 million UNIONS stars.
The star stamps are tuned so that a PSF fit leaves the same residuals on them as on real stars, within 17%.

`tests/test_psf_pixel_sim.py` compares the optics with GalSim's `OpticalPSF`, and `validation/validate_psf_chromatic.py` compares the PSF averaged over a spectrum with GalSim's `ChromaticAtmosphere` (sizes within $5.3 \times 10^{-5}$, ellipticities within $2.2 \times 10^{-5}$).

## Limitations

- You can't differentiate these functions: `PhysicalPsfField` shoots photons in GalSim, and the rest uses NumPy and SciPy.
- `simulate_star_moments` uses unweighted second moments, not adaptive ones, so that the causes add up.
- `pixel_sim` draws every chip aligned with the focal plane, but the camera reads its top half out turned by 180° (`shapepipe.modules.psfex_reg_package.psfex_reg.is_top_ccd`). Turn those stamps and positions before you hand them to code that expects camera pixels.
- `pixel_sim` sets the size of the whole PSF to go as $\lambda^{-0.95}$, the slope of ShapePipe's color model. A test of that model on these images therefore can't tell whether the slope is right on the sky.
- `PhysicalPsfField` with nothing but an exposure's airmass and the site's DIMM and MASS seeing is too small and too round: in five UNIONS exposures of one night its size $T$ is 0.40 to 0.53 of the stars' (`validation/validate_psf_site_metadata.py`). Add the dome with `j_dome` and guiding with `exposure_ellipticity` or `jitter`.

## Random draws of a PSF model's error

Use `draw_residual_grids` when a simulation needs a true PSF that differs from a fitted chip-wise model the way real PSFs do.
It returns one random realization of the model's error in ellipticity and size over an exposure, conditional on that exposure's held-out stars.
A posterior mean would be too smooth between the stars.

`fit_residual_prior` splits the error into noise of the chip polynomial's fit and structure the polynomial can't follow.
On 354,791 held-out stars of 849 UNIONS exposures, the ellipticity error of the PSFEx model is 0.0033 rms per component.
Fit noise makes up 70% of that variance and unresolved structure 30% (0.0018 rms).
The two-part model reproduces the measured pair covariance to 0.5 × 10⁻⁶ from 0.5′ to 12′.
Below 0.25′ it is low by 2.7 ± 1.1 × 10⁻⁶ out of 13 × 10⁻⁶.
Regenerate the fit with `validation/leakage_sims/fit_residual_prior.py`.

## Smooth wings for a fitted model

Use `smooth_wings` before you draw bright stars with a PSFEx model.
The model's images carry the pixel noise of the stars they were fitted to, and a star of r = 17.5 scales it to more than twice the sky noise per pixel.
The function keeps the core, inside 5 pixels, and continues the mean PSF of the chip beyond 9 pixels as r^(-11/3), the wing of atmospheric turbulence, with a dipole and a quadrupole in angle.
The images that say how the PSF changes across the chip fade out between 6 and 9 pixels.

```python
basis = psf.smooth_wings(basis)  # (B, 51, 51) -> (B, 65, 65)
```

- **The core stays.** On 211 chips of six UNIONS exposures (seeing 0.49″ to 0.93″), the adaptive-moment ellipticity changes by at most 6 × 10⁻⁵ at the chip's center. Near the corners it changes by 2 × 10⁻⁵ rms, and by up to 4 × 10⁻⁴ on seven chips. The size changes by at most 3 × 10⁻⁴.
- **The wing does not change across a chip.** In 1,931 real stars of r = 17.2 to 18.8, the light at 10 to 20 pixels, as a share of the core's, follows the pattern of the fitted model's own wings with a slope of 0.05 ± 0.04: that pattern is noise. With one wing per chip, the share of a drawn star's light within 10 pixels varies by 0.06% rms across the chip.
- **The wing is the real one.** Per unit of Gaia flux, the median light around real stars of r = 13 to 15 is 1.00 to 1.04 times the smooth wing from 10 to 40 pixels in two exposures (131 and 130 stars), and 0.93 to 1.11 times, with errors of 0.06 to 0.09, in a third. No wing was fitted to these stars.
- **False detections go.** With the survey's single-exposure SExtractor thresholds, 400 drawn stars of r = 17.5 to 18 have 2.6 ± 0.2 detections each at 2″ to 4.5″ with the fitted model, and none with smooth wings.

`validation/leakage_sims/draw.py` smooths wings by default (pass `--raw-wings` to keep the fitted model's pixel noise).
For `observe` or `inject`, smooth the models you give to `PsfExField`: `dataclasses.replace(model, basis=psf.smooth_wings(model.basis))`.
