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

One tile in four bands under two shears takes about 25 core-minutes. ShapePipe then takes 17 to 20 minutes on 12 cores for each shear.

## Method

The donor gives each band what the sky gave it, pixel for pixel:

- **PSF.** In `g` and `z`, Hyper Suprime-Cam's own coadd PSF at the position of each object. In `u` and `i`, stacked stars, smoothed over the tile.
- **Noise.** The donor's depth across the tile, its unusable pixels, and the correlation between neighboring pixels. All arms share the same noise. The photon noise of objects comes from the variance planes in `g` and `z`, from the gain in `u`, and in `i` from the noise of the sky at an assumed 19.4 mag per square arcsecond.
- **Weights of bright pixels.** Pan-STARRS `i` weights fall wherever the image is steep, by a factor of up to about 200 in the core of a bright star. The simulated weights follow the same relation with the slope and curvature of the image. In `g` and `z`, the weights include photon noise; in `u`, they don't change.

Magnitudes come from SKiLLS for galaxies and from TRILEGAL for stars.

## Validation

`photometry_check.py` compares ShapePipe's catalog with the truth, and the two shears with each other. On tile 182.277, with shears of ±0.025 and noise from tile 254.289:

![Color errors of isolated galaxies, color errors of galaxies with a neighbor, and galaxies that change photometric bin between the shears](../figures/bands_photometry.png)

- **Noise and PSF.** The noise per pixel in `u`, `g`, `i`, and `z` is within 8% of the real tile's, and the width of the PSF within 3%.
- **Flux errors.** For extended objects they match the real tile's at equal `r` magnitude to 8% in `u`, `g`, `i`, and `z`. In `r` they are 21% to 26% larger, because the simulated exposures are shallower.
- **Colors of isolated galaxies.** Median errors stay below 0.005 mag in $g-r$, $i-r$, and $z-r$ down to $r = 23$, and below 0.02 mag in $u-r$. They reach about 0.1 mag at $r$ = 24 to 25.
- **Colors of blends.** A galaxy with a neighbor closer than 1.5″ and at most 1 mag fainter is pulled toward the neighbor's color, by 0.2 to 0.4 mag in $g-i$ when their colors differ by more than 0.5 mag. Beyond 1.5″ there is no shift, to 0.03 mag.
- **Total fluxes.** ShapePipe's are low by similar shares in every band: 2% to 3% for small disks, and more for faint, extended, and concentrated galaxies. Use its shape-weighted fluxes for colors.

### Galaxies that change photometric bin with the shear

Between the two shears, 4.1 ± 0.2% of the galaxies change photometric bin.
Assigning each detection its true magnitudes plus noise, the same in both shears, moves only 0.46 ± 0.07%.

Most of the difference is noise. A sheared galaxy weights the same noise in the pixels a little differently, so each flux moves by about a tenth of its error, and galaxies near a bin's edge cross it.

These changes bias the shear of a bin, because the shapes hold the same `r` noise.
A noise peak beside a galaxy makes it look stretched that way.
Sheared the same way, the galaxy reaches further onto the peak, and its `r` flux rises.
So the galaxies that cross an edge are not a random sample.
On this tile the bias is −1, +7, −4, and −2 × 10⁻³ in the four bins, with errors of 3 to 4 × 10⁻³ when changes beyond 5σ are pulled in, and 9 to 12 × 10⁻³ when all changes count.
One tile neither shows nor excludes a bias of 5 × 10⁻³.

## Limitations

- SKiLLS galaxies are bluer than real ones at equal `r`, by 0.4 to 0.7 mag in $u-r$ and 0.2 to 0.3 mag in $g-r$. Photometric redshifts of the simulated tile are too high for that reason, so don't calibrate a redshift distribution on it.
- The PSF doesn't depend on an object's color within a band.
- In `u` and `i` the PSF varies smoothly over the tile. A real one jumps where a visit ends.
- A galaxy has the same shape and center in every band: no color gradients, and no offsets between the bands' astrometry.
- The donor's unusable pixels lie at the same place in the simulated tile, so they don't follow its bright stars.
