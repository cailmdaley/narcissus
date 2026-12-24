# What photometric bins do to the shear

Our redshift bins are cut on photometry measured once on the tile.
That biases the shear of a bin in two ways, and these scripts measure both, on tiles drawn in five bands under four shears (±0.025 in each component) with the same galaxies and noise.

- **Crossing.** When the sky is sheared, some galaxies change bin, and they aren't a random sample: a galaxy stretched along the shear changes its flux and errors, and the `r` noise that raises its flux is also in its shape.
- **Response.** Metacalibration shears the noise along with the galaxy and cancels that with noise sheared the other way. The cancellation holds on average over all noise. A bin cut on `r` knows the noise, so inside the bin the response is off, even if no galaxy changes bin.

Only the sum of the two is the bias of a bin.

## Usage

```bash
python ../leakage_sims/draw_coadd.py BLOCK.json TRUTH.npz BANDS --arms 1p2z 1m2z 1z2p 1z2m --donor TILE --real TILES --catalogue FINAL_CAT.hdf5
python photometry.py FINAL_CAT.hdf5 TILE R_IMAGES BANDS BUNDLE.npz PHOTOMETRY/TILE_SHEAR.parquet
python colors.py TRUTH.npz SKILLS COLORS/PAIR.npz
python objects.py SET RUN PHOTOMETRY COLORS OBJECTS FROSTZ.py BUNDLE.npz
python whole_bias.py OBJECTS WHOLE.json
python real_sky.py OBJECTS FROSTZ.py BUNDLE.npz REAL.json --real SAMPLE RUNDIR
```

To see what a new setting of ShapePipe does to the bins, measure the same tiles with both and take the difference, whose error is smaller than that of either:

```bash
python whole_bias.py OBJECTS_NEW DIFFERENCE.json --against OBJECTS
```

For the v2.0.1 catalog, whose bins come from the photometry release:

```bash
python release.py SET RUN OBJECTS AXES OBJECTS_RELEASE FROSTZ.py BUNDLE.npz --cuts release
python whole_bias.py OBJECTS_RELEASE WHOLE_RELEASE.json --z Z_GAAP --edges 0.38 0.55 0.75
python real_sky.py OBJECTS_RELEASE FROSTZ.py BUNDLE.npz REAL_RELEASE.json --real SAMPLE RUNDIR --release PHOTOMETRY_RELEASE --cuts 10 0.707 --edges 0.38 0.55 0.75
```

`SET` and `RUN` are the tiles and the ShapePipe run of `default_shear_bias`, whose `measure.py` and `score.py` must be importable.
`photometry.py` runs in ShapePipe's container, the others with sp_validation's Python.

| Script | Does |
|---|---|
| `photometry.py` | Runs ShapePipe's photometry and photo-z on the detections of a finished tile |
| `colors.py` | Looks up the true magnitudes of the drawn galaxies |
| `objects.py` | Reduces a tile under one shear to one row per object: photometry, summed weighted shapes, truth |
| `release.py` | Gives those rows the fluxes that the photometry release's elliptical apertures would measure, and v2.0.1's cuts |
| `whole_bias.py` | **Gives the shear bias of each bin**, in seconds |
| `real_sky.py` | Measures how fluxes, errors and shapes follow the shear and the noise, and applies that to real galaxies, whose colors differ from the simulated ones |
| `bin_bias.py` | Gives the same bias with sp_validation's estimator, and splits off the crossing part |
| `other_noise.py` | Gives both parts of what the shared `r` noise does, by binning the same galaxies with another draw of it |
| `figure.py` | Draws the bias of the four bins |
