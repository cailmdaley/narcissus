# What photometric bins do to the shear

Our redshift bins are cut on photometry measured once on the tile.
When the sky is sheared, some galaxies cross a bin's edge, and they aren't a random sample: the `r` noise that raises a galaxy's flux is also in its shape.
These scripts measure the shear bias that causes, on tiles drawn in five bands under four shears (±0.025 in each component) with the same galaxies and noise.

```bash
python ../leakage_sims/draw_coadd.py BLOCK.json TRUTH.npz BANDS --arms 1p2z 1m2z 1z2p 1z2m --donor TILE --real TILES --catalogue FINAL_CAT.hdf5
python photometry.py FINAL_CAT.hdf5 TILE R_IMAGES BANDS BUNDLE.npz PHOTOMETRY/TILE_SHEAR.parquet
python objects.py SET RUN PHOTOMETRY OBJECTS
python bin_bias.py SET RUN OBJECTS OUT.json
```

`SET` and `RUN` are the tiles and the ShapePipe run of `default_shear_bias`, whose `measure.py` and `score.py` must be importable.

| Script | Does |
|---|---|
| `photometry.py` | Runs ShapePipe's photometry and photo-z on the detections of a finished tile |
| `objects.py` | Reduces a tile under one shear to one row per object: photometry, summed weighted shapes, truth |
| `bin_bias.py` | Gives the shear bias of each bin, and the part that comes from galaxies changing bin |
