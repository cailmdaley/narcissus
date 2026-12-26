# Ordinary galaxies as a test of the PSF

Euclid's VIS image of a galaxy, divided by Euclid's PSF and multiplied by the UNIONS PSF, predicts what UNIONS sees of it.
What is left after subtracting holds neither the galaxy's own shape nor its cosmic shear, only errors.
These scripts measure the leftover on real tiles, test it, and forecast what it can find over the whole overlap.

Run them from the repository root with the environment of `validation/euclid_truth`. They write to `logs/`.

1. `fetch.py list` finds Euclid DR1's wide tiles that carry the UNIONS r mosaic and draws some with a fixed seed. `fetch.py get TILE ...` downloads them, 3.7 GB each.
2. `leftover.py TILE OUT.fits` measures every object to VIS magnitude 24.5. This takes 20 to 30 minutes on one core.
   `--wrong G1 G2 DT` spoils the PSF model on purpose, `--order 0` removes its variation across the tile, and `--known G1 G2 DT` replaces the images by simulations with that PSF error.
   `check_fit.py` checks the fit without noise. `read_asks.py TABLE ...` prints what stars and galaxies ask of the PSF.
3. `tests.py REAL... --control WRONG... --flat FLAT... --sims NULL.fits --out OUT.json` runs the three tests and their controls. Give the tiles in the same order in each list.
   `sampling.py N OUT.json REAL... --control WRONG...` repeats test 3 on mocks with the real positions, and with the same response on both sides. It was written after the pilot was read.
4. `tomography.py` adds Euclid's redshifts to a table and defines the source cut and the four bins.
5. `lens_theory.py` and `forecast.py` give the smallest shift of S8 that each test can see over the overlap. `common_error.py` does so for an error that all galaxies share.
6. `overlap_mock.py` puts known errors on the real overlap and looks for them. It checks the formulas of `forecast.py`.
7. `retire.py TILE TABLE...` keeps a measured tile's cutouts, checks them, and deletes its two mosaics.
8. `overlap_area.py` and `units_overlap.py` give the area shared with UNIONS and the production units that hold it.

Steps 5 and 6 need numbers of UNIONS that are not released. They read them from `logs/unions_numbers.json`, which is not in the repository; `unions_numbers.py` lists its keys.

The pass lines were fixed in commit `cde1366`, before the pilot tiles were measured. Don't change them or the cuts to suit a result.
