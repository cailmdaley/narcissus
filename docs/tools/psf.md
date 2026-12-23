# `psf`: PSF models, physical PSF oracle, and closure benchmark

`narcissus.images.psf` separates the true point-spread function (PSF) of an exposure (`psf_true`) from the model fitted to stars (`psf_model`).
Both implement [`PsfField`](contracts.md) and return unit-sum stamps.
`PhysicalPsfField` simulates ground-based exposures in GalSim from frozen-flow von Kármán phase screens, Zernike optics, per-CCD height offsets and tilts, 0.5% chip non-flatness along the 4612-pixel axis, two-timescale temporal instrument-state drift, per-exposure anisotropic Gaussian jitter drawn from explicit latents, $\lambda^{-0.73}$ chromaticity with a focal-plane colour wedge, and charge diffusion.
`physical.simulate_star_moments` evaluates every component and their sum in unweighted second-moment space $(T, M_1, M_2)$, adding S/N-scaled noise, optional Gaia binaries, and brighter-fatter broadening to `measured`.
`psf.closure` splits held-out model errors into jitter, focal-plane optics, spatially correlated atmosphere (along and across the wind and across chip edges), and white frames, plus `treecorr` $\rho_1$–$\rho_5$ statistics, single-exposure and cross-exposure pooled Wiener bounds, shrinkage bias, shear-bias propagation, and 2D error power spectra.
`psf.benchmark` evaluates any `fit_predict(train_stars, test_positions)` callable over `n_keys` independent keys across a progressive 6-level common-random-number (CRN) ladder plus a disjoint-seed `heldout` suite, returning means, standard errors, and paired differences against an optional `baseline` model on the exact same conditions and stars.
For `psf_model`, `psf` wraps Piff and PSFEx and provides `fp6`, `gp8`, and a per-CCD polynomial baseline (`fit_predict_poly_ccd`).
For 2D noisy image-plane studies, `psf.pixel_sim` renders full 40-CCD MegaCam star and multi-epoch sheared galaxy postage stamps (`0.187″/px`, annular-pupil Fourier optics $Z_4$–$Z_{13}$, per-CCD height/tilt jumps, chip non-flatness, wind-anisotropic Matérn-3/2 atmospheric fields, spatially varying Moffat wings and 4th moments, CFHT MegaCam $r$-band chromaticity and DCR, flux-linear brighter-fatter broadening, compact unflagged binaries, Poisson+sky noise, outer-wing defects, and sky background residuals).
`psf.cramer_rao` computes exact single-star pixel Fisher/Cramér–Rao bounds (`star_pixel_fisher`, `compare_pixel_crb_vs_hsm`), exact 40-CCD spatial Wiener posteriors split into fit noise and unresolved structure (`exposure_spatial_crb`), and exact zero-MC-noise multi-epoch $C_\ell^{EE}$ and $C_\ell^{BB}$ floors (`multi_epoch_eb_floor`).
`psf.pixel_models` implements truth-free candidate fitters (`fit_predict_rc2_pixels`, `fit_predict_real_psfex_ccd`, `fit_predict_jax_rung1`, `fit_predict_jax_rung2`, `fit_predict_piff_oracle`, `fit_predict_wavediff_oracle`) together with deterministic 2D KD-tree star splitting (`stratified_star_split`) and multi-epoch metacalibration (`measure_multiepoch_metacal`, `run_star_split_metacal`).

## Usage

```python
import jax
from narcissus.images import psf

report = psf.benchmark(
    psf.fit_predict_fp6_gp8,
    jax.random.key(0),
    level="drift",
    baseline=psf.fit_predict_poly_ccd,
    n_keys=10,
)
print(report["headline"]["additive_shear_rms"], report["paired_diff"]["additive_shear_rms"])
```

Pass `level="all"` to run all six CRN levels plus `heldout` on shared condition draws, or call `psf.paired_difference(report_a, report_b)` on saved runs from the same base key.
See the [API reference](../api/images.md), the [PSF closure study](../studies/psf-closure.md), and the [pixel-level MegaCam PSF closed-loop study](../studies/pixel-psf-loop.md).

## Validation

We ran the 7-level CRN ladder over $N = 10$ independent keys (`OMP_NUM_THREADS=2 python validation/run_psf_benchmark_ladder.py --n-keys 10 --workers 2`, 5 exposures, 6 CCDs, 200 s real UNIONS exposure time, 93.5 core-minutes total):

| Level (200 s, $N=10$) | `poly_ccd` $\sigma_{\delta\gamma}$ | `fp6+gp8` $\sigma_{\delta\gamma}$ | Paired diff (`fp6-poly`) | `poly` / `fp6` $e$ RMS | $W_{1\mathrm{exp}}$ / $W_{\mathrm{pool}}$ | `fp6` / $W_{\mathrm{pool}}$ | $N_{10\%}$ |
|---|---|---|---|---|---|---|---|
| `optics` | 0.00185 ± 0.00006 | 0.00126 ± 0.00003 | -0.00059 ± 0.00005 | 0.00328 / 0.00223 | 0.00116 / 0.00083 | 2.75× | 7 |
| `atmosphere` | 0.00188 ± 0.00006 | 0.00143 ± 0.00005 | -0.00045 ± 0.00007 | 0.00337 / 0.00273 | 0.00131 / 0.00112 | 2.44× | 25 |
| `jitter` | 0.00197 ± 0.00006 | 0.00158 ± 0.00006 | -0.00038 ± 0.00008 | 0.00337 / 0.00268 | 0.00141 / 0.00111 | 2.42× | 42 |
| `chip_edges` | 0.00196 ± 0.00006 | 0.00159 ± 0.00006 | -0.00037 ± 0.00008 | 0.00338 / 0.00271 | 0.00158 / 0.00130 | 2.08× | 41 |
| `drift` | 0.00196 ± 0.00006 | 0.00163 ± 0.00006 | -0.00033 ± 0.00008 | 0.00338 / 0.00273 | 0.00160 / 0.00136 | 2.01× | 62 |
| `sparse_binaries` | 0.00465 ± 0.00040 | 0.00236 ± 0.00013 | -0.00229 ± 0.00036 | 0.00785 / 0.00390 | 0.00206 / 0.00160 | 2.44× | 25 |
| `heldout` | 0.00466 ± 0.00044 | 0.00251 ± 0.00011 | -0.00215 ± 0.00041 | 0.00751 / 0.00394 | 0.00244 / 0.00231 | 1.71× | 37 |

`fp6+gp8` beats `poly_ccd` at $4.0\sigma$–$12.8\sigma$ on every level, yet sits $1.7\times$–$2.8\times$ above the cross-exposure pooled Wiener floor $W_{\mathrm{pool}}$, leaving 41%–63% RMS headroom for finer optical pooling, temporal drift modelling, binary rejection, and chromatic modelling.
Reaching $< 10\%$ paired SE of the reference gap on every level (including `drift`) requires `DEFAULT_N_KEYS = 64` (~598 core-minutes across all 7 levels; ~19 minutes on 32 cluster cores).
Extending exposure time from 20 s to 200 s (`validation/validate_psf_exptime.py`, 1024 m screens) reduces atmospheric ellipticity RMS as $t_{\mathrm{exp}}^{-0.57}$ ($0.00273 \to 0.00073$) and moves the noise-crossing scale from $6.1'$ to $> 14'$ ($\sim 21'$–$25'$).
The [PSF closure study](../studies/psf-closure.md) holds the full component calibrations, CRN step deltas, per-level headroom breakdown, and cluster commands.
Tests live in `tests/test_psf.py`, `tests/test_psf_chromatic.py`, `tests/test_coadd_psf.py`, `tests/test_psf_closure.py`, `tests/test_psf_pixel_sim.py`, `tests/test_psf_pixel_models.py`, and `tests/test_psf_cramer_rao.py` (61 passing tests).

![Ellipticity and fractional size error power against angular scale for 20 s exposures, overlaid with the 200 s atmosphere spectrum and star-noise floor](../figures/psf_closure_power.png)

*Held-out error power $P(\theta)$ on 20 s exposures (`validation/validate_psf_closure.py`, crossing $\theta_* = 6.3'$ in ellipticity and $4.8'$ in size) with the 200 s atmosphere spectrum (`validation/validate_psf_exptime.py`) overlaid to show its $12\times$ reduction.*

## Limitations

- Not differentiable: `PhysicalPsfField` shoots photons in GalSim; `fp6`, `gp8`, and `closure` use NumPy, SciPy, and `treecorr`.
- Local runs use 512–1024 m periodic screens over 6–8 CCDs; full 40-CCD, 100-exposure, 200 s runs with 4096 m screens or $N = 64$ ladders need a cluster (~10–15 CPU core-hours).
- `simulate_star_moments` uses unweighted second moments rather than adaptive (HSM) moments so components add linearly.

## Random draws of a PSF model's error

Use `draw_residual_grids` when a simulation needs a true PSF that differs from a fitted chip-wise model the way real PSFs do.
It returns one random realization of the model's error in ellipticity and size over an exposure, conditional on that exposure's held-out stars.
A posterior mean, such as `gp8_residual_grids` returns, is too smooth between the stars.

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

`validation/leakage_sims/draw.py --smooth-wings` draws a block this way.
For `observe` or `inject`, smooth the models you give to `PsfExField`: `dataclasses.replace(model, basis=psf.smooth_wings(model.basis))`.
