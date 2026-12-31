# Calibration-tile diagnostics and utilities

Staging, drawing, measuring, and scoring UNIONS calibration pairs runs through the single unified route in `sp_validation` (`sp_validation.image_sims.stage` -> `sp_validation.image_sims.generate` -> `workflow/rules/image_sims.smk`). Each simulated pair takes its own real donor tile's *r* exposures, published `PixelPsfField` models, held-out validation stars, 2D sky slopes, and Gaia star density, draws untrimmed MegaCam MEFs via `narcissus.images.five_band`, and measures them with ShapePipe `edge`.

The scripts in this directory hold diagnostic and comparison utilities over calibration-tile sets:

| Script | Does |
|---|---|
| `pairs.py OUT` | Samples 100 pairs of neighboring tiles from the survey, in its shares of band sets, declination, dust, seeing, and star density, and writes the `pairs:` mapping for `stage`, the tile list for ShapePipe, and `pairs.csv`. |
| `draw_pair.py SET PAIR WORK CORES` | Thin single-pair Python helper calling `draw_five_band_block`. |
| `pair_facts.py SET PAIR` | Summarizes per-exposure seeing spread, z-over-r PSF ratio, and z-band S/N gain per run, tile, and shear. |
| `to_vault.py SET DEST [--runs ...] [--watch S]` | Archives measured pair outputs (without images) to CADC VOSpace. |
| `against_real.py` | Compares simulated five-band tiles with the real UNIONS tiles nearest in noise, seeing, and star density, or, with `--own`, with the real tile that each was drawn after. |
| `galaxy_colors.py` | Compares the colors and photo-z of simulated and real galaxies by *r* magnitude. |
| `psf_between.py`, `psf_fidelity.py` | Compares ShapePipe's fitted PSF between runs and against the drawn truth. |
| `twin.py`, `twin_matched.sh` | Builds and compares matched twin runs (same truth and noise, varied PSF or pipeline settings). |
