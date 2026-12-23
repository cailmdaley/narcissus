# `draw_coadd.py`: a simulated tile in u, g, i, and z

`validation/leakage_sims/draw_coadd.py` draws the tiles of a block again in another band, so that a simulated tile can go through ShapePipe's five-band photometry and photometric redshifts.
[`draw.py`](https://github.com/cailmdaley/narcissus/blob/main/validation/leakage_sims/README.md) draws the `r` exposures from the same truth file; every galaxy and star keeps its place, shape, and shear, and takes its own magnitude in each band.

## Usage

Run both scripts in a Slurm allocation, in ShapePipe's container. `--donor` names the real tile that lends its noise and point-spread function (PSF).

```bash
cd validation/leakage_sims
python draw.py block.json truth.npz residual_prior.npz OUT -j 16 --arms allp allm
python draw_coadd.py block.json truth.npz OUT --arms allp allm --bands u g i z \
    --donor 254.289 --real TILES --catalogue final_cat-254.289.hdf5 -j 16
```

`OUT/<arm>/bands` holds the files under the survey's names. Name that directory in ShapePipe's run config, and leave extinction out, because the images have no dust:

```python
config["tractor"] = {"band_dirs": ["OUT/allp/bands"], "bands": "u,g,r,i,z", "dust_map": DUST_MAP, "dust_scale": 0.0}
config["frostz"] = {"bundle": BUNDLE}
run_shapepipe("OUT/allp/images/SP_tiles", "OUT/allp/images/SP_exp", ["182.277"], config, "RUNS/allp", shapepipe=SHAPEPIPE)
```

One tile in four bands under two shears takes about 25 core-minutes. ShapePipe then takes 50 minutes on 12 cores for each shear.

## Method

The donor gives each band what the sky gave it, pixel for pixel:

- **PSF.** In `g` and `z`, Hyper Suprime-Cam's own coadd PSF at the position of each object. In `u` and `i`, stacked stars, smoothed over the tile.
- **Noise.** The donor's depth across the tile, its unusable pixels, and the correlation between neighboring pixels. All arms share the same noise.
- **Weights of bright pixels.** Pan-STARRS `i` weights fall wherever the image is steep, by a factor of up to about 200 in the core of a bright star. The simulated weights follow the same relation with the slope and curvature of the image. In `g` and `z`, the weights include photon noise; in `u`, they don't change.

Magnitudes come from SKiLLS for galaxies and from TRILEGAL for stars.

## Validation

`photometry_check.py` compares ShapePipe's catalog with the truth. On tile 182.277, with a shear of +0.025 and noise from tile 254.289:

- The noise per pixel in `u`, `g`, `i`, and `z` is within 8% of the real tile's, and the width of the PSF within 3%.
- Flux errors of extended objects match the real tile's at equal `r` magnitude to 7% in `u`, `g`, and `z`. In `r` they are 23% larger, because the simulated exposures are shallower.
- Isolated galaxies come back with their true colors: median errors stay below 0.005 mag in $g-r$, $i-r$, and $z-r$ down to $r = 23$, and below 0.02 mag in $u-r$.
- A galaxy with a neighbor closer than 1.5″ and at most 1 mag fainter is pulled toward the neighbor's color, by 0.2 to 0.4 mag in $g-i$ when their colors differ by more than 0.5 mag. Beyond 1.5″ there is no shift, to 0.03 mag.
- ShapePipe's total fluxes are low by similar shares in every band: 2% to 3% for small disks, and more for faint, extended, and concentrated galaxies. Use its shape-weighted fluxes for colors.

## Limitations

- SKiLLS galaxies are bluer than real ones at equal `r`, by 0.4 to 0.7 mag in $u-r$ and 0.2 to 0.3 mag in $g-r$. Photometric redshifts of the simulated tile are too high for that reason, so don't calibrate a redshift distribution on it.
- The PSF doesn't depend on an object's color within a band.
