# The 200 tiles that calibrate the survey's shear bias

These scripts draw 100 pairs of neighboring UNIONS tiles in four shears (±0.025 in each component, with the same galaxies and noise) and in five bands, and run ShapePipe on them twice: with Subaru z in the shape fit (`r-and-z`) and with r alone (`r-alone`), on the same images.
The set uses the layout of [`default_shear_bias`](../default_shear_bias/README.md), so `score.py`, `by_pair.py` and `matched.py` there score it.
They run on Trillium, whose jobs take whole 192-core nodes with a memory disk at `/dev/shm`.

```bash
K=/scratch/cdaley/unions/narcissus S=$K/calibration-tiles H=$K/narcissus/validation/calibration_tiles
python pairs.py $S                                                      # in the ShapePipe image, with K set
CLUSTER=trillium sbatch --output=$S/logs/draw-%j.out $H/run_draw.sh $S 4 000 001 002 003
python measure.py $S r-and-z --config $S/configs/r-and-z.yaml --shapepipe CHECKOUT    # once, on the login node
CLUSTER=trillium sbatch --output=$S/logs/measure-%j.out $H/run_measure.sh $S r-and-z 24 000 001 ...
python against_real.py out --sim "$S/runs/r-g-z/out/*/products/tiles/*/*/final_cat-*.hdf5" --real "REAL/**/final_cat-*.hdf5" ...
```

| Script | Does |
|---|---|
| `pairs.py SET` | Picks five neighbor pairs from each of the 20 blocks of `leakage_sims` (half 1 is pairs 000 to 049, half 2 the rest), gives each its own seed and patch of SKiLLS, and leaves 15 pairs of each half without Subaru z, as 30% of the survey is (`SET/pairs.csv`). `--draw 2` describes the same tiles with new seeds, other patches, and the galaxy catalog turned by 90 degrees |
| `draw_pair.sh SET PAIR CORES` | One pair in four shears with every effect Narcissus draws, by `draw_five_band_block` (`draw_pair.py`): truth with COSMOS2020 colors (in g and z too), bulge-plus-disk galaxies, sheared groups and unresolved binary stars; offline bright stars (`r = 7` to `17.5`); r exposures as CFHT delivers them, with cosmic rays, dead pixels at 0 ADU and position errors per chip; u, g, i and (where the pair has Subaru z) z coadds with the noise, PSF model and masks of the pair's donor tile and their own position errors; the stars as Gaia files and a dust map. It draws on `/dev/shm` and keeps the exposures with cosmic rays only. `SP_SRC` names the ShapePipe whose Subaru PSF model and color terms the images take |
| `SET/donors.csv` | The donor of each pair, written by `pairs.py`: seven real tiles at the quantiles of the real Subaru z noise (FLUXERR_z 0.12 to 0.23) and spanning its PSF size, kept with their `final_cat` in `$K/donors`, in turn. A pair that the file doesn't name takes 254.289, deeper in z than most tiles |
| `run_draw.sh SET AT_ONCE PAIR ...` | `draw_pair.sh` on one node, AT_ONCE pairs at a time |
| `redraw_coadds.sh SET PAIR CORES STYLE BAND ...`, `run_redraw.sh SET AT_ONCE STYLE "g z" PAIR ...` | Redraws a drawn pair's coadds in some bands from its own truth and seeds, with the Narcissus checkout the script sits in and the ShapePipe `SP_SRC` (its Subaru PSF model, its `missing_light`, and container), in the STYLE the pair was drawn: `every-effect` (as `draw_pair.py`) or `achromatic` (half 1). The new bands go to `<shear>/bands-<commit>` beside links to the rest of `<shear>/bands`, which stays as it was; `SET/redraws.txt` records the redraw |
| `measure.py`, `run_measure.sh SET RUN CORES PAIR ...` | One `sp run` of two tiles for each pair and shear, as many at once as the node has cores for |
| `pair_facts.py SET PAIR` | What sets a pair's response, per run, tile and shear: r exposures, the spread of seeing among them (harmonic over arithmetic mean of the per-exposure T_PSF), z PSF over r PSF, and the S/N that z adds. The per-exposure PSF columns need `SAVE_PSF_DATA = True` and `N_EPOCH_SLOTS = 12` in each run's copy of ShapePipe's `workflow/config/cfis_image_sims/config_tile_Mc.ini`, as the data config has; both runs carry it from pair 050 and the rest of half 1 on |
| `compare_commits.sh SET NEW OLD PAIR ...` | Measures pairs in both fits at a new ShapePipe commit (runs `NEW-r-and-z`, `NEW-r-alone`) and scores them against an older one on the same images. `measure.py` takes each run's container image from its checkout's `Dockerfile` and `uv.lock`, as ShapePipe does |
| `to_vault.py SET DEST [--runs ...] [--watch S]` | On the data mover `tri-dm4`: each pair, once measured in every one of the runs (`r-and-z` and `r-alone`), goes to `vos:cfis/DEST` as one tar of everything but the images, for Candide to fetch |
| `against_real.py` | Simulated five-band tiles against the real tiles nearest to them in noise, seeing, and star density: counts, colors, sizes, ellipticities, the S/N that g and z add, photo-z, close neighbors, and the size of stars in the shape fit |

A block's `psf_zoom: {exposure: s}` grows that exposure's true PSF by s (`draw.py`). `$K/calibration-seeing` on Trillium holds the twin of pair 050 with the same truth, noise and z donor, but with its r exposures zoomed to 0.43 or 0.81 arcsec FWHM: the mixed seeing of real tile 439.239, where the harmonic mean of the galaxies' r PSF areas is 0.71 of the arithmetic mean. Its `runs/050-*` link to the main set's runs, so `score.sh $K/calibration-seeing r-and-z --against 050-r-and-z --tiles 226.244 227.244` compares the twins. `twin.py` makes a twin, `twin_chain.sh TWIN PAIR TILE1 TILE2` draws, measures, scores and matches it (`twin_matched.sh`: the change on galaxies both keep) through debug one job at a time, and `psf_fidelity.py` compares ShapePipe's fitted PSF with the drawn one.

A pair takes about 5 minutes to draw on a whole node (or about 8 minutes per tile on 8 EPYC cores across all five bands) and 85 GB of disk.

Redrawing a pair's Subaru g and z coadds takes 85 s on a whole node. On pair 000 of half 1 (drawn at `dfc9bdd`), the redraw at `5d6b1ce` with ShapePipe `3bf49217f` keeps the noise and masks pixel for pixel. Isolated z stars (z = 18 to 20.5, about 390 per tile) then measure an adaptive-moment area within 0.1% of ShapePipe's `HscCoaddPsf` model, against 1.5% smaller before; g stars grow 0.8%.
