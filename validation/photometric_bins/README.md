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
python bin_bias.py SET RUN OBJECTS BINS.json
python other_noise.py OBJECTS BINS.json FROSTZ.py BUNDLE.npz OTHER_NOISE.json
python real_sky.py OBJECTS BINS.json FROSTZ.py BUNDLE.npz REAL.json --real SAMPLE RUNDIR
```

`SET` and `RUN` are the tiles and the ShapePipe run of `default_shear_bias`, whose `measure.py` and `score.py` must be importable.
`photometry.py` runs in ShapePipe's container, the others with sp_validation's Python.

| Script | Does |
|---|---|
| `photometry.py` | Runs ShapePipe's photometry and photo-z on the detections of a finished tile |
| `colors.py` | Looks up the true magnitudes of the drawn galaxies |
| `objects.py` | Reduces a tile under one shear to one row per object: photometry, summed weighted shapes, truth |
| `bin_bias.py` | Gives the shear bias of each bin with sp_validation's estimator, and the crossing part with less noise |
| `other_noise.py` | Gives both parts of what the shared `r` noise does, by binning the same galaxies with another draw of it |
| `real_sky.py` | Measures how fluxes, errors and shapes follow the shear and the noise, and applies that to real galaxies, whose colors differ from the simulated ones |
| `figure.py` | Draws the bias of the four bins and its parts |
