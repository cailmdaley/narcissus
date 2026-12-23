# `surveys`: UNIONS tiles, exposures, and PSF models

`narcissus.survey.surveys` reads a real survey's observing conditions into the [`contracts`](contracts.md) formats, so the injection and measurement tools never parse survey files themselves.
It reads UNIONS $r$-band CFIS MegaCam data, organized in 0.5 deg tiles, each built from a handful of exposures of 40 CCDs.
For each tile, it reads the tile geometry, the per-CCD exposure conditions from the images and their headers, and the PSFEx models that the UNIONS shape pipeline (ShapePipe) fitted per exposure and CCD.
It also reads UNIONS sky-level HEALPix maps, public CADC exposure metadata, Maunakea site seeing, DESI Legacy Surveys CCD tables for [`skymaps`](skymaps.md), and Gaia DR3 stars as truth for injection.

## Usage

```python
from narcissus.survey.surveys import load_tile_conditions

root = "<image-sims root>"                                         # holds fields/g2-253-246/ and exp_psf/
cond = load_tile_conditions("253.246", root=root)                  # UnionsTileConditions

cond.exposures                        # ExposureTable, one row per (exp_id, ccd_id, band)
hits = cond.query_exposures(ra, dec)  # the CCDs covering these positions
psf = cond.psf_true.eval(ra0, dec0, exp_id=e, ccd_id=c, band="cfis_megacam_r")  # unit-sum stamp
```

`load_tile_conditions` returns a `SurveyConditions` that [`images.inject`](images.md) consumes directly.
PSF stamps already include the pixel response, so [`images`](images.md) draws them with `method="no_pixel"`.

Some PSFEx models of real exposures are broken: fits to compact galaxies, two to three times too large in area, or polynomials that run away toward an edge of the chip.
`PsfExField` gives such a chip the model of the nearest usable one.
`usable_chips` decides: the share of a model's light within 12 pixels that falls within 4 must stay within 0.15 of the exposure's median, at 12 places from edge to edge of the chip.
ShapePipe's own cuts, 22 stars and a chi² of 2, don't find these models, and in the sharpest seeing they reject half the good ones.

`noise_var` is the variance of a chip's white noise in ADU², from the clipped differences between blank pixels and the ones above them.
The scatter of the pixels themselves is 5% higher in variance, and up to 10% on some chips, because it contains the galaxies too faint to detect, which a simulation draws itself.
`gain` is 1.53 electrons per ADU for every chip of the delivered, flat-fielded images; the header's gains belong to the raw images.
If you need neither sky level nor noise, pass `compute_sky_stats=False`: it reads no pixels, and fills in a sky of 0 and a noise of 10 ADU.

`survey.surveys.stars` fetches Gaia DR3 sources, converts them to $r$ magnitudes, propagates proper motions to the exposure epoch, and builds the star rows of a `TruthCatalog`.

## Validation

We measured these on UNIONS tile 253.246, with the tests in `tests/test_slice1_inject.py` and `tests/test_slice1_sampler.py`, except for the row on 849 exposures and the two `noise_var` rows.
`validation/validate_usable_psf.py` compares the PSF with real stars.
`validation/validate_sky_noise.py` measures the `noise_var` rows, with `real` on every third chip of exposures 2236653, 2236948, 2236949, 2243609, 2243610, and 2368145, and with `drawn` on a drawn chip 10 of exposure 2368145.

| Check | Reference | Agreement |
|---|---|---|
| `PsfExField` stamp on a real CCD | ShapePipe's `PSFExInterpolator.interpsfex` | within $10^{-6}$ relative, $10^{-7}$ absolute per pixel |
| Size of the PSF drawn on 849 exposures, with `usable_chips` | 210,860 real stars on 727 of them | off by over 10% for 2.6% of the stars, and for 4.0% in the sharpest exposures (17,181 stars); with ShapePipe's cuts, for 3.9% and 19.5% |
| Exposure conditions | the coadd's own history | 8 exposures, 58 overlapping CCDs, correct overscan trim and saturation on every CCD |
| `noise_var` of 84 real chips | the measured sky at 1.53 electrons per ADU and 4 electrons of read noise | predicts 0.997 of the sky on average, with 3% scatter between chips |
| `noise_var` of a chip drawn with galaxies, stars, and known noise | the noise drawn | within 0.2%, with and without masked pixels |
| Tile TAN WCS | astropy `WCS` | within $10^{-12}$ deg |
| Sky-map seeing conversion | 2D Gaussian PSF FWHM | within $1.1\times10^{-7}$ relative |

End to end, injecting nothing into the 8 exposures returns them bit-identical, and injected bright sources come back with 0.0122 px centroid rms (see [`images`](images.md)).
For stars, on the 101 tiles of UNIONS g2-253-246 (25.25 deg²), every UNIONS point-like detection brighter than $r = 20.5$ has a Gaia DR3 counterpart within 1″.
UNIONS `MAG_AUTO` minus Gaia-derived $r$ is −0.068 (median, $17 < r < 20$).

## Limitations

- `surveys` reads only the UNIONS $r$ band; other bands and surveys need their own loader.
- The loader expects the directory layout of the UNIONS image-simulation campaign `g2-253-246` under `root`.
- `psf_true` and `psf_model` are the same PSFEx field, so injection tests check measurement given the PSF model, not PSF-model error.
- Tile conditions don't include sky-level maps (depth, extinction) or CMB-lensing conditions; `query_sky` raises an error.
- Unresolved Gaia binaries are single point sources, and point-like detections fainter than Gaia include compact galaxies.
- These are file readers, so they aren't differentiable.
