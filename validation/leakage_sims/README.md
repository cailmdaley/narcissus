# Image simulations that make their own PSF leakage

These scripts simulate real UNIONS tiles so that ShapePipe produces its own PSF leakage, and you can test leakage estimators against an answer nobody chose.
Each block is drawn four times: galaxies as cataloged and turned by 90°, each with the sky noise's sign kept and flipped.
Averaging a galaxy over the four draws cancels its shape and most of its noise.

The same scripts also shear one slice of true redshift at a time, to measure how much of a redshift bin's mean shear comes from blended neighbors at other redshifts.
With `truth.py --slices`, a block is drawn in 14 arms: each of six slices sheared by +0.025 and -0.025 in both components, and all galaxies sheared together.
A slice's galaxies are sheared in shape and in position about the center of their close group (links of 4" and 0.01 in redshift), and everything else stays the same.

SKiLLS has fewer faint galaxies than deep fields do: 0.78 of COSMOS2020's count at r = 24 to 25, too few beyond z = 1.2, none beyond 2.5, and twice too many at z = 0.38 to 0.55.
By default `truth.py` shifts magnitudes to the deep-field counts in each redshift slice (`$K/kit/deep_counts_and_colors.npz`, which also supplies five-band COSMOS2020 colors and spectral moments) and adds galaxies beyond z = 2.5; pass `--counts TABLE` for another table or `--no-counts` for raw SKiLLS counts.
`deep_counts.py` makes the table from COSMOS2020 down to r = 24.5 and the CANDELS fields beyond, and `subaru_moments.py` adds each galaxy's color inside Subaru g and z, which the PSF of those coadds follows. `star_colors.py` adds the colors of real stars.

Run every step in a Slurm allocation on Candide through `candide.sh`, which adds this checkout and JAX to ShapePipe's container.
Step 9 also needs `sp_validation` and `shear_psf_leakage`: unpack a wheel of each one's `edge` branch into `$K/site`.

| Step | Script | Result |
|---|---|---|
| 1 | `fit_residual_prior.py` | How wrong the chip-wise PSF model is, from held-out stars of 849 real exposures |
| 2 | `block.py` | One block: tiles, exposures, sky noise, star density |
| 3 | `truth.py` | Input galaxies and stars, and the arms to draw them in |
| 4 | `draw.py` | Exposures and coadds of every arm, and the true PSF of every exposure |
| 5 | `measure.py` | ShapePipe's catalogs of every arm, run on the host via `narcissus.measure.shapepipe.run_shapepipe` (`--galaxies-held-out` keeps the held-out stars out of the galaxies' PSF) |

Then for PSF leakage, where `plan_blocks.py` plans 20 blocks of 20 tiles with a star density each, and `run_block.sh` runs steps 4 to 6 on half a block as a batch job:

| Step | Script | Result |
|---|---|---|
| 6 | `collect.py` | One file: catalogs, held-out stars, and the true and fitted PSF of each, per exposure |
| 7 | `pairing_scatter.py` | Shape scatter left after averaging the four draws |
| 8 | `direct_leakage.py` | α, β, and η from each galaxy's own PSF, with no star involved |
| 9 | `star_estimators.py` | How far each of six ρ templates moves α and β in a fit weighted as the survey's, and the survey's own fit (`sp_validation.leakage_fit`) on the same catalogs |
| 10 | `response_fit.py` | How α and β depend on a galaxy's size and S/N, for `narcissus.observe.psf_leakage` |
| | `response_figure.py` | Response to a PSF error against size and S/N, from step 10 ([figure](../../docs/tools/psf_leakage.md)) |
| 11 | `mock_closure.py` | The same on a catalog-level mock of each block, whose PSFs ShapePipe's own GP fits (`gp_kernel.solve_stage2_fisher_gp`); with `--fitted-truth`, for true PSFs that vary across a chip as the sky's do |
| 12 | `verdict_figure.py` | The shifts of α and β for each template, on the images and on the mocks |

And for redshift slices, where `slices_job.sh` runs steps 3 to 6 on one block as a batch job, as many arms at a time as fit in the node's memory:

| Step | Script | Result |
|---|---|---|
| 6 | `slice_catalogues.py` | Every detection of every image, with true redshifts attached |
| 7 | `slice_responses.py` | Each redshift bin's response to shear in each slice, with sp_validation's `zslice_blending` and the survey's cuts and weights |
| 8 | `slice_figure.py` | The same as a figure |

`slice_catalogues.py`, `slice_responses.py`, `pairing_scatter.py`, and `response_fit.py` need sp_validation's `edge` on the Python path.

To send a block through five-band photometry and photometric redshifts, draw the other bands after step 4 ([how, and what it recovers](../../docs/tools/bands.md)):

| Script | Result |
|---|---|
| `draw_coadd.py` | The block's tiles in u, g, i and z, with the PSF and noise of a real tile |
| `photometry_check.py` | Measured colors, flux errors, and photometric bins against what was drawn |

Drawing one tile (four exposures) in all four arms with bulge-plus-disk rendering takes about 5 minutes on 8 EPYC cores (~1 minute on 64 cores), and ShapePipe takes 0.6 core-hours per tile plus 0.16 per exposure, for each arm.

By default the exposures have no sky level, saturation, or cosmic rays, so ShapePipe can't mask them itself; each exposure's weight map (`simu_weight`) carries `1 / rms²` on unflagged pixels and `0` on flagged pixels, and `draw.py` resolves SWarp from `--swarp`, `$SWARP`, `PATH`, or `/softs/astromatic/bin/swarp`.
With `draw.py --delivered RAYS.npz` they do, and each arm is drawn a second time with cosmic rays, as `ARM-rays`.

The truth file's stars start at r = 17.5. `bright_stars.py` generates the stars of r = 7 to 17.5 over a block offline from local UNIONS Gaia DR3/DR4 HDF5 tables (or reproducible TRILEGAL counts when no local Gaia catalog covers the block), and `draw.py --bright-stars STARS.npz` and `draw_coadd.py --bright-stars STARS.npz` add them with their halos, spikes, and bled charge in the exposures, and with the donor's own star wing and saturation masks in the coadds (smooth PSF wings are enabled by default; pass `--raw-wings` to keep raw PSFEx wings).
`gaia.py` and `gaia_pair.py` merge those `G <= 17.5` stars into `gaia_stars.npz` (ShapePipe's `gaia_star_cat` and `gaia_colour_cat`) and write `gaia_binaries.npz` with `ra`/`dec` for true Gaia binaries (`veto_cut_a` rate, vetoed from `STAR_FLAG` and PSF fitting) and `single_ra`/`single_dec` for Gaia-certified single stars (`gaia_single` rate, used to train the PSF).
`around_stars.py` counts false rows and completeness against the distance from those stars.

The simulations include MegaCam chromatic PSF size and DCR shifts when both stars and galaxies in the truth catalog carry `(B_LN, V_DCR)` (from `truth.py --counts` with colors or `--colors`), and leave out brighter-fatter effects. Bright stars added via `--bright-stars` ($r < 17.5$) remain achromatic.

## Checks

- Stars brighter than r = 20 in a drawn exposure recover the PSF error put in, with slopes of 0.995 and 1.008 for the two ellipticity components and 0.989 for size.
- Stars drawn on a real chip scatter as sky and photon noise together predict: signal-to-noise 499, 293, 166, 89 and 43 at r = 18, 19, 20, 21 and 22, against 511, 298, 168, 90 and 44. The sky alone would give 2275 at r = 18.
- `tests/test_paired_draws.py` compares the per-object renderer with GalSim and the conditional draws with their prior, and checks that the slices' changes add up to the all-sheared sky and leave every other galaxy in place.
- With `--counts`, drawn tiles have as many detections as the same 51 real tiles, to 2% per half magnitude (± 1.4%) from r = 22.5 to 25.5, and 0.98 ± 0.01 of the neighbors within 1 to 4". SKiLLS as it is gives 0.82 and 0.81. Between 1 and 2" 8% of the neighbors are still missing, and at r = 20 to 22.5 also 8% of the detections, partly stars.
- The four arms of one exposure agree between a drawer that sums layers and one that draws each arm whole, within 0.003 ADU (the noise is 12 ADU).
- In one half-block, averaging the four draws takes the scatter of a calibrated shape from 0.32 to 0.069 per component (0.12 at signal-to-noise 10 to 15, 0.018 above 50), for the 116,091 galaxies selected in all four. Signal-to-noise is flux over its error, as the survey cuts it, which is 1.4 to 1.5 times ShapePipe's `NGMIX_SNR` here.
- The fitted PSF that `collect.py` evaluates at held-out stars equals ShapePipe's own star catalog to 10⁻⁹, and at galaxies it follows `NGMIX_G*_PSF_ORIG` with slopes of 0.999 and 1.000.
- In 29 half-blocks, `direct_leakage.py` gives α = −0.045 ± 0.004 and β = 1.05 ± 0.03 for galaxies selected in all four draws, and α = −0.004 ± 0.003 and β = 1.10 ± 0.03 for all selected.
- At equal size and signal-to-noise, the simulated galaxies' mean shear response is within 9% of real ones in one patch in every cell, and within 3% above a signal-to-noise of 40 except for the smallest.
- `response_fit.py` finds that shapes follow a PSF error by 1.16 ± 0.01 times `psf_leakage.response` in 29 half-blocks, and by the same within 1.3% whether a galaxy's exposures differ in seeing or not, because `leakage_terms` weighs each exposure by its shape information. One half-block, `08a`, gives 0.95 ± 0.04: its largest PSF errors move shapes by a third less than its small ones. In 48 cells of size and signal-to-noise, the fit misses the measurement by 0.05 in β where both are precise (χ² = 106). For all selected galaxies the true PSF error moves shapes 0.99 ± 0.02 times as much as an exchange of two PSF models does, and for those found in all four draws 0.94 ± 0.01 times.
- ShapePipe holds out different stars in each draw (30 to 40% are shared), while a star's noise is the same in all four. `star_estimators.py` therefore pairs a draw's stars with that draw's galaxies only. In five blocks a held-out star's own error then moves β by −0.05 ± 0.06 and α by 0.003 ± 0.003, consistent with the zero they must be. Averaging the galaxies over the draws would give several times more, because the star is in the fit of the other draws.
- The errors of two held-out stars of one exposure are independent once the true PSF is measured at each star's own fraction of a pixel. On centered stamps, they correlate at 25 × 10⁻⁸ in a half-block with two sharp, elongated exposures, where the fraction moves the ellipticity by 0.002.
- The squared PSF error at a held-out star equals that of the nearest galaxy in the same exposure to 0.2% in six half-blocks, so stars and galaxies differ only in where they are.
- Of a block's held-out stars, 56 to 62% lie outside its galaxies, where two stars share an exposure more often than a galaxy and a star do. With only the stars within 0.5' of a galaxy, the two rates agree within 3% at separations of 1 to 4'; with all of them they differ by 12%.
- Held-out star pairs see 0.92 ± 0.02 of the PSF error that galaxies see at 1 to 4' on one real patch when they are weighted to the galaxies' sky, and 1.00 ± 0.02 once each star is divided by the number of exposures there and same-chip pairs count k / (k - 1) times (`overlaps_chips`).
- On 17 blocks without the chips drawn with a broken PSF, `star_estimators.py` shifts β by 0.27 ± 0.05 with plain star pairs, 0.12 ± 0.03 with `weighted`, 0.045 ± 0.016 with `overlaps_chips`, and 0.007 ± 0.016 with `per_chip`. `mock_closure.py`, with no free parameter in its PSF fits, gives 0.264, 0.116, 0.036, and 0.002; with `--fitted-truth`, 0.190, 0.047, 0.002, and −0.025 ± 0.012. In two blocks the mock's PSF error at the galaxies has 0.87 of the images' variance.
- ShapePipe's PSF model is too small by κ = 0.43% in these images, so the η column is nearly κ times the α column and the fit trades one for the other: α alone comes out up to 0.010 too high. α + κη, which galaxies carry, is right to 0.0006 for every template.
- The PSFs drawn here depart from a smooth focal plane by 0.0017 in the quadratic modes of a chip's ellipticity, against 0.0009 for real stars. They are PSFEx models of single chips, and the excess is noise of those fits. ShapePipe's fit to the simulated stars brings it to 0.0008.
