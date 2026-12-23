# `measure`: survey measurement codes and truth matching

`narcissus.measure` runs a survey's own measurement codes on images, real or with injected sources, and matches what they find back to the truth.
`measure` reimplements no measurement: it calls the survey's code inside the survey's pinned Apptainer container and converts the output into a [`MeasuredCatalog`](contracts.md).
`run_sextractor` returns detections and photometry for a UNIONS tile in about 22 s.
`run_shapepipe` runs ShapePipe, the UNIONS shape pipeline, on simulated tiles: star selection, PSF fit, detection, and metacalibrated shapes.
Adapters for `metadetect`, Tractor, and `genshear` wrap other surveys' estimators.
`match` joins truth to detections into a [`MatchedTable`](contracts.md) with one row per truth object, detected or not, and labels blends.

## Usage

```python
from narcissus.contracts import TruthCatalog
from narcissus.measure import run_sextractor, match

baseline = run_sextractor("CFIS.253.246.r.fits", "CFIS.253.246.r.weight.fits")  # un-injected tile
measured = run_sextractor(tile.science_path, tile.weight_path, segmap_path="seg.fits")

truth = TruthCatalog.read_parquet("truth/tile_truth_noshear.parquet")
matched = match(truth, measured, baseline_real_cat=baseline)        # MatchedTable
```

`tile` is the coadd that [`images.coadd`](images.md) returns.
By default, `match` finds the one-to-one pairing within 0.5 arcsec that minimizes the total magnitude difference.
It labels friends-of-friends groups as isolated, merged, or shredded.
To match through the segmentation map instead, pass `mode="segmap"`.
If you pass the catalog measured before injection, `match` flags injected objects that have a real source within 1.5 arcsec.

## Run ShapePipe on simulated images

```python
from narcissus.measure import read_final_cat, run_shapepipe
from narcissus.measure.response import mean_response

config = {                            # ShapePipe's run config, passed through unchanged
    "machine": "candide", "container": "shapepipe.sif", "inputs": {"masks": "no_masks"},
    "psf_model": "psfex", "tile_detection": "sextractor", "native_detection_cols": True,
    "ngmix_backend": "numba", "metacal_noise": "fusion",
}
cats = run_shapepipe("SP_tiles", "SP_exp", ["253.246"], config, "runs/plus", shapepipe="shapepipe")
cat = read_final_cat(cats["253.246"])
weight = cat["weight"] * (cat["snr"] > 10)
g = mean_response([cat["e1"], cat["e2"]], weight, cat["mdet_step"], patch=patch).shear
```

Call `run_shapepipe` on a compute node inside a Slurm allocation, from Python outside any container, with `SP_SNAKEMAKE_ENV` naming a Snakemake environment.
It fills in only the paths of the run, so any option that ShapePipe gains works without a change here.
The directories follow ShapePipe's `image_sims` layout, which [`images.coadd`](images.md) writes with `shapepipe_naming=True` and `exp_outdir`.
To draw and measure in one call, pass `cond["measure"] = "shapepipe"` to `observe.pixels.observe`.

With a fitted PSF, ShapePipe rejects PSF stars that fall in the survey's manual mask.
Point `inputs.masks` at a directory with an empty map, because a simulated sky has none of the real sky's defects.

`read_final_cat` returns five catalogs in one table, one per metacalibrated image, named in `mdet_step`.
When ShapePipe detects on each image, one row of its file can hold different galaxies on different images, so never difference columns along a row.
`mean_response` takes the difference of mean shapes instead, and compute your cuts and weights from each row's own image.

## Validation

We ran the single-tile checks on UNIONS tile 253.246, and the real-sky injection checks on 179,790 SKiLLS galaxies injected into 20 UNIONS tiles.

| What | Reference | Agreement |
|---|---|---|
| Repeated SExtractor runs | each other | bit-identical |
| SExtractor adapter | ShapePipe's own detection on the same tile | the same 37,327 detections |
| Injected objects with a real source within 1.5 arcsec | random-position expectation (7.36%) | 7.35% |
| Shear bias of real-sky injections with no real source within 1.5″ (27,250 galaxies) | the synthetic isolated grid, $+3.57\pm5.34\times10^{-3}$ | $m_{\mathrm{iso}} = +5.20\pm11.27\times10^{-3}$, consistent with zero |
| `run_metadetect_cell` on a cutout of tile `CFIS.181.308.r` | the UNIONS SExtractor catalog | 79.4% matched within 0.75″; log-S/N correlation 0.975 |

The matcher's unit tests are in `tests/test_slice1_measure.py`; we ran the adapter checks on real data with `validation/validate_measure_real_unions.py`.

## Limitations

- `run_shapepipe` takes simulated images only: run ShapePipe itself on real data.
- The `metadetect`, Tractor, and `genshear` adapters need those packages installed; `measure` has no AnaCal adapter.
- With injections next to unsheared real neighbors, you measure only the diagonal shear response. For cross-redshift blending, use [`blending`](blending.md) on synthetic scenes.
- Not differentiable: `measure` calls external codes.
