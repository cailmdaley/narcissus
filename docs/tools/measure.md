# `measure`: ShapePipe on simulated images, and truth matching

`narcissus.measure` turns simulated images into a catalog and matches it back to the truth.
`measure` reimplements no measurement: `run_shapepipe` runs ShapePipe, the UNIONS shape pipeline, on simulated tiles, with its star selection, PSF fit, detection, and metacalibrated shapes.
`read_final_cat` reads the result as a [`MeasuredCatalog`](contracts.md).
`match` joins truth to detections into a [`MatchedTable`](contracts.md) with one row per truth object, detected or not, and labels blends.
`run_sep` detects and measures in seconds with SEP (the SExtractor algorithms as a library) and GalSim's HSM shapes.
Use `run_sep` for quick tests of the machinery only: it's biased on blends, and it isn't for conclusions about photometry, blending, or shear.

## Run ShapePipe on simulated images

```python
from narcissus.measure import read_final_cat, run_shapepipe

config = {                            # ShapePipe's run config, passed through unchanged
    "machine": "candide", "psf_model": "psfex", "tile_detection": "sextractor",
    "native_detection_cols": True, "ngmix_backend": "numba", "metacal_noise": "fusion",
}
cats = run_shapepipe("SP_tiles", "SP_exp", ["253.246"], config, "runs/plus", shapepipe="shapepipe")
measured = read_final_cat(cats["253.246"])
```

Call `run_shapepipe` on a compute node inside a Slurm allocation, from Python outside any container, with a ShapePipe checkout from `edge`.
Set `SP_SNAKEMAKE_ENV`, and `SLURM_TMPDIR` if your cluster doesn't.
The function fills in only the run's paths, so new ShapePipe options need no change here.
[`images.coadd`](images.md) writes the directories with `shapepipe_naming=True` and `exp_outdir`.
To draw and measure in one call, pass `cond["measure"] = "shapepipe"` to [`observe.pixels.observe`](observe.md).

`read_final_cat` returns five catalogs in one table, one per metacalibrated image, named in `mdet_step`.
One row of ShapePipe's file can hold different galaxies on different images, so never difference columns along a row.
To calibrate a mean shear, call `accumulate` and `estimate` from [`sp_validation.response`](https://github.com/CosmoStat/sp_validation) on the file's columns: they difference mean shapes, each with its own image's cuts and weights.

## Match to the truth

```python
from dataclasses import replace

import pyarrow.compute as pc
from narcissus.measure import match

galaxies = replace(measured, table=measured.table.filter((pc.field("mdet_step") == "noshear") & (pc.field("flags") == 0)))
matched = match(truth, galaxies)        # MatchedTable, one row per object of the TruthCatalog
```

`match` finds the one-to-one pairing within 0.5 arcsec that minimizes the total magnitude difference, and labels groups as isolated, merged, or shredded.
If you inject into real images and pass the catalog measured before injection as `baseline_real_cat`, `match` flags injected objects with a real source within 1.5 arcsec.

## Validation

`validation/validate_shapepipe.py` ran ShapePipe on two simulations of tile 183.277 (52,951 galaxies) with opposite shears and the same noise, each in 20 minutes to draw and 20 to measure on 24 cores.
We ran the injection checks on 179,790 SKiLLS galaxies in 20 real tiles.

| What | Reference | Agreement |
|---|---|---|
| ShapePipe through `observe`, calibrated with `sp_validation.response`: shear $\pm0.025$, flux over its error 10–500, $T > 0.707$ times the reconvolved PSF's | input shear | $m = -0.017 \pm 0.022$ |
| Both catalogs | `sp run` by hand on the same images | every column identical |
| Injected objects with a real source within 1.5 arcsec | random-position expectation (7.36%) | 7.35% |
| Shear bias of real-sky injections with no real source within 1.5″ (27,250 galaxies) | the synthetic isolated grid, $+3.57\pm5.34\times10^{-3}$ | $m_{\mathrm{iso}} = +5.20\pm11.27\times10^{-3}$, consistent with zero |

## Limitations

- `run_shapepipe` takes simulated images only. For them ShapePipe skips its own masking and weighting and takes the weights and flags you give it, so you test it from star selection onward.
- Injections next to unsheared real neighbors give only the diagonal shear response. For blends across redshift, shear one redshift slice at a time on synthetic scenes ([`sampling`](sampling.md)).
- Not differentiable: `measure` calls external codes.
