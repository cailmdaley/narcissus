# Image simulations that make their own PSF leakage

These scripts simulate real UNIONS tiles so that ShapePipe produces its own PSF leakage, and you can test leakage estimators against an answer nobody chose.
Each block is drawn four times: galaxies as cataloged and turned by 90°, each with the sky noise's sign kept and flipped.
Averaging a galaxy over the four draws cancels its shape and most of its noise.

The same scripts also shear one slice of true redshift at a time, to measure how much of a redshift bin's mean shear comes from blended neighbors at other redshifts.
With `truth.py --slices`, a block is drawn in 12 arms: each of five slices sheared by +0.025 and -0.025 in both components, and all galaxies sheared together.
A slice's galaxies are sheared in shape and in position about the center of their close group (4" links), and everything else stays the same.

Run every step in a Slurm allocation on Candide through `candide.sh`, which adds this checkout and JAX to ShapePipe's container.

| Step | Script | Result |
|---|---|---|
| 1 | `fit_residual_prior.py` | How wrong the chip-wise PSF model is, from held-out stars of 849 real exposures |
| 2 | `block.py` | One block: tiles, exposures, sky noise, star density |
| 3 | `truth.py` | Input galaxies and stars, and the arms to draw them in |
| 4 | `draw.py` | Exposures and coadds of every arm, and the true PSF of every exposure |
| 5 | `shapepipe_runs.py`, `run_shapepipe.sh` | ShapePipe's catalogs of every arm (`--per-image` detects on each metacalibrated image) |
| 6 | `slice_catalogues.py` | For slices: every detection of every image, with true redshifts attached |
| 7 | `slice_responses.py` | For slices: response of each redshift bin to shear in each slice |

For slices, `slices_job.sh` runs steps 3 to 6 on one block as a batch job, a pair of arms at a time.

Drawing two tiles (seven exposures) in all four arms takes about two minutes on 64 cores.

The simulations leave out chromatic and brighter-fatter effects, cosmic rays, and the photon noise of the objects themselves.

## Checks

- Stars brighter than r = 20 in a drawn exposure recover the PSF error put in, with slopes of 0.995 and 1.008 for the two ellipticity components and 0.989 for size.
- `tests/test_paired_draws.py` compares the per-object renderer with GalSim and the conditional draws with their prior, and checks that the slices' changes add up to the all-sheared sky and leave every other galaxy in place.
- The four arms of one exposure agree between a drawer that sums layers and one that draws each arm whole, within 0.003 ADU (the noise is 12 ADU).
