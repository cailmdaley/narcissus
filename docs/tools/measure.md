# `measure`: survey measurement codes and truth matching

`narcissus.measure` runs a survey's own measurement codes on images, real or with injected sources, and matches what they find back to the truth.
`measure` reimplements no measurement: it calls the survey's code in its container and converts the output into a [`MeasuredCatalog`](contracts.md).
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
By default, `match` finds the one-to-one pairing within 0.5 arcsec that minimizes the total magnitude difference, and labels groups as isolated, merged, or shredded.
To match through the segmentation map, pass `mode="segmap"`.
If you pass the catalog measured before injection, `match` flags injected objects with a real source within 1.5 arcsec.

## Run ShapePipe on simulated images

```python
from narcissus.measure import read_final_cat, run_shapepipe

config = {                            # ShapePipe's run config, passed through unchanged
    "machine": "candide", "psf_model": "psfex", "tile_detection": "sextractor",
    "native_detection_cols": True, "ngmix_backend": "numba", "metacal_noise": "fusion",
}
cats = run_shapepipe("SP_tiles", "SP_exp", ["253.246"], config, "runs/plus", shapepipe="shapepipe")
cat = read_final_cat(cats["253.246"])
galaxies = cat["mdet_step"] == "noshear"
```

Call `run_shapepipe` on a compute node inside a Slurm allocation, from Python outside any container, with a ShapePipe checkout from `edge`.
Set `SP_SNAKEMAKE_ENV`, and `SLURM_TMPDIR` if your cluster doesn't.
The function fills in only the run's paths, so new ShapePipe options need no change here.
[`images.coadd`](images.md) writes the directories with `shapepipe_naming=True` and `exp_outdir`.
To draw and measure in one call, pass `cond["measure"] = "shapepipe"` to `observe.pixels.observe`.

`read_final_cat` returns five catalogs in one table, one per metacalibrated image, named in `mdet_step`.
One row of ShapePipe's file can hold different galaxies on different images, so never difference columns along a row.
To calibrate a mean shear, call `accumulate` and `estimate` from [`sp_validation.response`](https://github.com/CosmoStat/sp_validation) on the file's columns: they difference mean shapes, each with its own image's cuts and weights.

## Validation

We ran the SExtractor checks on UNIONS tile 253.246, and the injection checks on 179,790 SKiLLS galaxies in 20 tiles.
`validation/validate_shapepipe.py` ran ShapePipe on two simulations of tile 183.277 (52,951 galaxies) with opposite shears and the same noise, each in 20 minutes to draw and 20 to measure on 24 cores.

| What | Reference | Agreement |
|---|---|---|
| Repeated SExtractor runs | each other | bit-identical |
| SExtractor adapter | ShapePipe's own detection on the same tile | the same 37,327 detections |
| Injected objects with a real source within 1.5 arcsec | random-position expectation (7.36%) | 7.35% |
| Shear bias of real-sky injections with no real source within 1.5″ (27,250 galaxies) | the synthetic isolated grid, $+3.57\pm5.34\times10^{-3}$ | $m_{\mathrm{iso}} = +5.20\pm11.27\times10^{-3}$, consistent with zero |
| ShapePipe through `observe`, calibrated with `sp_validation.response`: shear $\pm0.025$, flux over its error 10–500, $T > 0.707$ times the reconvolved PSF's | input shear | $m = -0.017 \pm 0.022$ |
| Both catalogs | `sp run` by hand on the same images | every column identical |
| `run_metadetect_cell` on a cutout of tile `CFIS.181.308.r` | the UNIONS SExtractor catalog | 79.4% matched within 0.75″; log-S/N correlation 0.975 |

`validation/validate_measure_real_unions.py` runs the other adapter checks.

## Limitations

- `run_shapepipe` takes simulated images only. For them ShapePipe skips its own masking and weighting and takes the weights and flags you give it, so you test it from star selection onward.
- The `metadetect`, Tractor, and `genshear` adapters need those packages installed; `measure` has no AnaCal adapter.
- Injections next to unsheared real neighbors give only the diagonal shear response. For blends across redshift, shear one redshift slice at a time on synthetic scenes ([`sampling`](sampling.md)).
- Not differentiable: `measure` calls external codes.
