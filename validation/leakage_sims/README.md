# Image simulations that make their own PSF leakage

These scripts simulate real UNIONS tiles so that ShapePipe produces its own PSF leakage, and you can test leakage estimators against an answer nobody chose.
Each block is drawn four times: galaxies as cataloged and turned by 90°, each with the sky noise's sign kept and flipped.
Averaging a galaxy over the four draws cancels its shape and most of its noise.

Run every step in a Slurm allocation on Candide through `candide.sh`, which adds this checkout and JAX to ShapePipe's container.

| Step | Script | Result |
|---|---|---|
| 1 | `fit_residual_prior.py` | How wrong the chip-wise PSF model is, from held-out stars of 849 real exposures |
| 2 | `block.py` | One block: tiles, exposures, sky noise, star density |
| 3 | `truth.py` | Input galaxies in both orientations, and stars |
| 4 | `draw.py` | Exposures and coadds of the four arms, and the true PSF of every exposure |
| 5 | `shapepipe_runs.py`, `run_shapepipe.sh` | ShapePipe's catalogs of the four arms |

Drawing two tiles (seven exposures) in all four arms takes about two minutes on 64 cores.

The simulations leave out chromatic and brighter-fatter effects, cosmic rays, and the photon noise of the objects themselves.

## Checks

- Stars brighter than r = 20 in a drawn exposure recover the PSF error put in, with slopes of 0.995 and 1.008 for the two ellipticity components and 0.989 for size.
- `tests/test_paired_draws.py` compares the per-object renderer with GalSim and the conditional draws with their prior.
