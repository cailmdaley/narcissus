# DES Y6 Small-Scale B-Mode Sky Splits (`ell = 1002–2002`)

Tests whether the small-scale B-mode excess in the public DES Y6 metadetection shear catalogue (139.66M galaxies) is localized by sky survey properties: Gaia DR3 stellar density, $i$-band depth (`MAGLIM_i`), number of $i$-band exposures (`nepoch_i`), $i$-band PSF FWHM, and $i$-band airmass, plus a pre-registered top-20% stellar-density tail split and an East–West RA control split.

## Files

- `cat_pcl.py` — Chunked, memory-safe catalogue-based pseudo-$C_\ell$ accumulator (`ducc0` + NaMaster `NmtWorkspace`), zero HEALPix pixel-window bias, supporting exact leave-one-out sky jackknife by `alm` subtraction.
- `test_cat_pcl.py` — Unit tests verifying chunked vs monolithic `NmtFieldCatalog`, leave-one-out subtraction, and pure-$E$ `(-g1, +g2)` sign convention.
- `01_fetch_nepoch_and_response.py` — Streams full-catalogue `nepoch_i` and a 6% stratified subsample of the `1p, 1m, 2p, 2m` metadetection sheared arms from DES Y6 public OSN storage into `nside=1024` RING maps (< 1.7 GB total transfer).
- `02_reproduce_baseline.py` — Reproduces the whole-catalogue DES Y6 B-mode at $\ell \in [1002, 2002)$, verifies the $-14.7\%$ `nside=1024` pixel-window bias, and computes 20-region sky jackknife + 20 random-rotation errors.
- `PRE_REGISTERED_PROTOCOL.md` — Fixed split list, Bonferroni pass lines, and power calculations recorded before running any sky split.
- `03_sky_splits.py` — Runs a single named sky split (`--split <name>`) with per-half, per-bin recomputed metadetection response $R_b = (R_{11,b} + R_{22,b})/2$, 20-region sky jackknife, and 10 random rotations per half.
- `04_pure_e_leakage_check.py` — Noiseless pure-$E$ Gaussian mock check quantifying `lmax=2048` mode-coupling truncation leakage on every split mask.
- `05_make_figures.py` — Generates summary figures from `out/*.json` and `out/*.npz`.

## Usage

```bash
python test_cat_pcl.py
python 01_fetch_nepoch_and_response.py
python 02_reproduce_baseline.py
for sp in star_density depth_maglim_i nepoch_i psf_fwhm_i airmass_i star_density_top20 control_ra_ew; do
  python 03_sky_splits.py --split "$sp"
done
python 04_pure_e_leakage_check.py
python 05_make_figures.py
```

## Public Data Only

This directory uses strictly public DES Y6A2 catalogues and survey-property maps. No private or blinded data are referenced.
