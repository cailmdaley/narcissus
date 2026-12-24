# PSF simulators against the sky

[`psf`](../tools/psf.md) simulates the point-spread function (PSF) of MegaCam exposures in two ways: as moments of stars, split by cause (`draw_star_moments`), and as noisy star stamps (`simulate_pixel_exposure`).
This page shows how close each comes to real UNIONS stars, and what ShapePipe's PSF fit makes of the stamps, where the truth is known.

## Spatial structure of the ellipticity

A PSF fit has to follow the part of a chip's ellipticity field that the rest of the exposure can't predict.
`draw_star_moments` is tuned to have as much of it as the sky.

To measure it on 36 chips and 200 s exposures, we removed the camera's static pattern and a degree-6 polynomial over the focal plane fitted to the other 35 chips, and projected what is left on a constant, slopes, and curvatures across the chip.
The noise is that of a degree-2 fit to the chip's own stars.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/validate_psf_sky_floor.py --n-keys 8 --workers 8
```

| Ellipticity variance [$10^{-6}$] | Simulated, 8 × 5 exposures | UNIONS, 5.4 million stars |
|---|---:|---:|
| Constant / slopes / curvatures | 25.1 / 16.9 / 6.0 | 27.4 / 16.0 / 6.4 |
| Sum | 48.1 ± 3.6 | 49.7 |
| Noise of a fit to the chip's stars | 8.0 ± 0.7 | 7.35 |
| Sum over noise | 6.0 ± 0.5 | 6.8 ± 1.5 |
| Correlation with the next exposure, 2 to 4 minutes later | 0.09 ± 0.07 / 0.18 ± 0.06 / 0.09 ± 0.04 | 0.20 / 0.17 / 0.09 |

The moments of the separate causes add up to those of the whole PSF within 0.8% rms in size and 0.002 in ellipticity.

![Variance and persistence of the ellipticity field, simulated and on the sky](../figures/psf_sky_calibration.png)

*The part of each chip's ellipticity field that the other chips don't predict: its variance (left) and its correlation with the exposure 2 to 4 minutes later (right), for the field's constant, slope, and curvature across a chip.*

Both sides are reduced shear: `HSM_G1/G2` on the sky, and $M_k / T = g_k / (1 + |g|^2)$ in the simulation.

## Components and their amplitudes

Each cause is an option of `PhysicalPsfField` and `simulate_star_moments`, driven by the latents of `draw_psf_latents`.
`tests/test_psf_physical.py` checks the results in the last column.

| Cause | Measured on MegaCam stars | Simulated as | Result |
|---|---|---|---|
| Guiding jitter | Ellipticity rms of an exposure 0.0264, where the other causes give 0.0151 | One Gaussian kernel per exposure (`JitterKernel`), 0.0857″ along a random axis and 0.030″ round | 0.0264 within 0.0005 |
| Drift of the instrument | Correlation of a chip's field 0.71 to 0.80 within 4 minutes, about 0.4 after 1 to 2 hours, about 0.2 the next night | Two random processes with times of 0.85 and 48 hours (`DriftConfig`) | 0.77 after 3 minutes, 0.40 after 1.5 hours, 0.20 after 24 hours |
| Chip flatness | Ripple of 0.5% in size along the 4612 pixels | Ripple of 0.0015 arcsec² (`chip_flatness_delta_t`) | The same in arcsec² at any seeing |
| Field new in every exposure | The table above | Matérn-3/2 field, 0.0046 rms, 3.2′ (`FreshSpatialConfig`) | The table above |
| Fixed pattern against seeing | Falls as $T^{-0.72}$ to $T^{-0.86}$ | `OpticsConfig.astig_mult_shear = 0.008` | Within that range |
| Wavelength | $T \propto \lambda^{-0.73}$ at the center with a gradient over the field (`PhysicalPsfField`); whole PSF $T \propto \lambda^{-0.95}$ in `PixelPsfSimConfig` | `ChromaticConfig` (`size_alpha=-1.2` in `pixel_sim` after dilution by jitter, charge diffusion, and pixels) | Slope within 0.05; whole pixel PSF $\lambda^{-0.95}$ |
| Binaries and the brighter-fatter effect | Unresolved companions; size that grows with flux | `binary_moments_from_latents`, `brighter_fatter_moments` | In `measured` only; `total` stays the true PSF |

`eval_moments_low_variance` computes the scattered light of small turbulence in Fourier space instead of shooting it.
The photon noise of a star's ellipticity is then 0.00029, 13 times lower, and the moments agree with stamps of 2 million photons to $3 \times 10^{-4}$.

## Exposure time

Turbulence averages out over an exposure.
We simulated four exposures of eight chips at three exposure times through the same screens (`validation/validate_psf_exptime.py`):

| Exposure time | Ellipticity rms | Size rms $\sigma_T / T$ | Ellipticity power at 14′ [arcmin²] | Scale where star noise takes over |
|---|---:|---:|---:|---:|
| 20 s | 0.00273 | 0.00527 | $1.43 \times 10^{-3}$ | 6.1′ |
| 60 s | 0.00150 | 0.00311 | $4.36 \times 10^{-4}$ | 11.1′ |
| 200 s | 0.00073 | 0.00151 | $1.16 \times 10^{-4}$ | above 14′ |

The rms falls as $t^{-0.57}$, near the $t^{-1/2}$ of independent wind crossings.
The star noise is that of 40 stars per chip with S/N from 50 to 300.
In a 200 s UNIONS exposure, stars therefore can't resolve the turbulence below 14′.

## Star stamps

The defaults of `PixelPsfSimConfig` were set in December 2026 by fitting simulated stars as ShapePipe `v2.1.0-rc.2` fits real ones (a PSFEx model on each chip, a joint fit of 40 chips, and an interpolation of the star residuals), until the held-out stars had the same residuals.
The script and its results are in Git at `8900436`.
For 32 exposures:

| Residuals of held-out stars | Simulated | UNIONS | Difference |
|---|---:|---:|---:|
| Ellipticity correlation on one chip, 0.5′ to 5′ [$10^{-6}$] | 3.01 ± 0.16 | 2.81 ± 0.72 | +7% |
| Ellipticity variance above the star noise [$10^{-6}$] | 11.05 ± 0.89 | 10.1 | +9% |
| Star noise [$10^{-6}$] | 196.4 ± 4.3 | 196.7 | 0% |
| Size correlation on one chip, 0.5′ to 5′ [$10^{-6}$] | 18.3 ± 1.0 | 22.0 | −17% |
| Correlation across chip edges over that on one chip, 1′ to 4′ | 0.68 ± 0.04 | 0.78 | −13% |
| The same for the PSF itself | 0.75 ± 0.03 | 0.69 | +9% |

## ShapePipe's PSF fit against the truth

`validation/validate_shapepipe_psf.py` fits the training stars of 16 simulated exposures with ShapePipe's fit to the stars' pixels (`stack5`, `rung2_nonaffine` in `jax_psf_package`) and compares it with the truth at the held-out stars and at 320 galaxies per exposure.
Galaxies are bluer than stars, with a mean $g - i$ of 0.55 instead of 1.15.
The first row gives the fit exact colors and the simulator's own spectra; the second leaves the colors out.

| Error at galaxies | Ellipticity variance [$10^{-6}$] | Mean $\delta T / T$ | rms $\delta T / T$ | Squared error over ShapePipe's own estimate |
|---|---:|---:|---:|---:|
| ShapePipe's fit to the stars' pixels (`stack5`) | 6.05 ± 0.23 | +0.01% ± 0.03% | 0.76% | 1.05 ± 0.07 |
| Without colors | 6.07 ± 0.24 | +0.50% ± 0.04% | 0.97% | 1.05 ± 0.08 |

At the held-out stars both give 6.12 ± 0.27 and a mean $\delta T / T$ of +0.04% ± 0.03%.
The `v2.1.0-rc.2` fit gave 5.86 ± 0.27 at the same galaxies (results at `8900436`).

- **Color.** The correction makes the PSF of these galaxies 0.50% larger, removing the +0.50% ± 0.04% offset down to +0.01% ± 0.03% and cutting rms $\delta T / T$ from 0.97% to 0.76%. The mean size agrees by construction: `PixelPsfSimConfig` sets the atmosphere to $\lambda^{-1.2}$ so that, after dilution by jitter, charge diffusion, and pixels, the whole simulated PSF goes as $\lambda^{-0.95}$, matching ShapePipe's color model. The test shows that ShapePipe applies its color term accurately given exact colors and the simulator's spectra, not that $-0.95$ is the right exponent on the sky.
- **Orientation.** The simulator draws all chips aligned with the focal plane, and ShapePipe expects the top half turned by 180°. The script turns them. With `--chips-as-drawn` it doesn't, and in four exposures the variance at galaxies rises from 5.9 to 10.1.
