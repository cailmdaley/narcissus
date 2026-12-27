# Ordinary galaxies as a test of the PSF

Euclid's VIS image of a galaxy, divided by Euclid's PSF and multiplied by the UNIONS PSF, predicts what UNIONS sees of it.
What is left after subtracting holds neither the galaxy's own shape nor its cosmic shear, only errors.
These scripts run [`narcissus.measure.leftover`](../../docs/tools/leftover.md) on real tiles, compare galaxies with stars, and forecast what the test can find over the whole overlap.
They use Euclid's public archives only: IRSA's buckets and ESA's TAP service, without a login.

Run them from the repository root with the `measure`, `pixel`, and `dev` extras. They write to `logs/`.

**Data**

- `fetch.py list` finds Euclid DR1's wide tiles that carry the UNIONS r mosaic and draws some with a fixed seed. `fetch.py get TILE ...` downloads them, 3.7 GB each.
- `euclid.py` opens a tile and builds both PSFs from its stars.
- `fetch.py more N SEED TILE ...` draws `N` further tiles without the ones you name, and `fetch.py lean TILE ...` downloads a tile without its PSF stamps, 3.2 GB.
- `refit.py TILE OLD.fits OUT.fits` fits a retired tile again from its cutouts, in about a minute.
- `retire.py TILE TABLE...` keeps a measured tile's cutouts, checks them, and deletes its two mosaics.

**Measurement**

- `leftover.py TILE OUT.fits` measures every object to VIS magnitude 24.5, in 20 to 30 minutes on one core.
  `--wrong G1 G2 DT` spoils the PSF model on purpose, `--order 0` removes its variation across the tile, `--vis-half 0` or `1` takes every other star for the VIS PSF, and `--known G1 G2 DT` replaces the images by simulations with that PSF error.

**Galaxies against stars**

- `tests.py REAL... --control WRONG... --flat FLAT... --sims NULL.fits --out OUT.json` runs the pilot's three tests and their controls. Give the tiles in the same order in each list.
- `sampling.py N OUT.json REAL... --control WRONG...` repeats the two-point test on mocks with the real positions.
- `galaxies_only.py N OUT.json REAL...` looks for an error in galaxies that stars don't have.
- `by_kind.py OUT.json REAL...` compares galaxies of each brightness, size, color, concentration, and neighbor distance with stars.
- `kind_mocks.py N OUT.json TABLE...` repeats `by_kind.py` on mocks in which stars and galaxies hold one patchy error. It gives the comparison's own offset and scatter, which the errors of `by_kind.py` miss.
  `--wide`, in both, clips by the objects' own spread as well. Without it the clip removes the stars that hold a large PSF error, and the comparison of shape errors is nearly blind.
- `one_number.py N OUT.json REAL...` gives the share of the PSF model's shape error that galaxies take beyond stars, with weights from the real scatter and an offset from `N` mocks.
- `blurred_error.py tile TILE REAL OUT.npz`, then `blurred_error.py read ONE.json OUT.json TILE.npz ...`, predicts that number from stars alone.
- `response.py OUT.json TRUE WRONG ...` compares how galaxies and stars answer a known PSF error, from pairs of `refit.py` tables with and without `--wrong`.
- `figure_one_number.py ONE.json BLUR.json OUT.png` draws the measured and the predicted number tile by tile.
  The PSF model's error isn't a pure shear, and a galaxy blurs its detail, so galaxies ask for less of it than stars do.
- `figure_by_kind.py OUT.png LABEL=OUT.json ...` and `figure_excess.py OUT.png LABEL=KINDS.json ...` draw the two.
- `vis_psf_error.py THEORY.npz OUT.json TILE=REAL.fits,HALF0.fits,HALF1.fits ...` measures what Euclid's own PSF error adds.

**Simulations**

- `put_in.py TILE ARM OUT.fits` measures a tile whose PSF error is known, and is the same for stars and galaxies (`same`), larger for galaxies (`more`), or what color and brighter-fatter make (`ordinary`).
- `read_put_in.py OUT.json SIM...` gives the share of that error that comes back, for stars and for each kind of galaxy.
- `shape_leak.py TILE N OUT.json` separates a wrong PSF model from a leak of the shape measurement.

**Forecast**

- `tomography.py` adds Euclid's redshifts to a table and defines the source cut and the four bins.
- `lens_theory.py`, `forecast.py`, and `common_error.py` give the smallest shift of S8 that each test can see over the overlap. `overlap_mock.py` checks them with known errors.
- `overlap_area.py` and `units_overlap.py` give the area shared with UNIONS.
- The forecasts and `vis_psf_error.py` need numbers of UNIONS that are not released. They read them from `logs/unions_numbers.json`, which is not in the repository; `unions_numbers.py` lists its keys.

The pass lines were fixed in commit `cde1366` for the five pilot tiles and in `07ae218` for the next five, each before the tiles were measured. Don't change them or the cuts to suit a result.
