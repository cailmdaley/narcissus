# `five_band`: a simulated tile in u, g, r, i, and z

`narcissus.images.five_band` draws the `r` exposures and the `u`, `g`, `i`, and `z` coadds of a UNIONS block from one truth file, so that a simulated tile goes through ShapePipe's five-band photometry, photometric redshifts, and joint $r + z$ shape fits.
`sp_validation.image_sims.generate` calls it for calibration runs.
Every galaxy and star keeps its place and shear, carries realistic five-band magnitudes and chromatic point-spread function (PSF) moments, and can split galaxies into a redder, rounder bulge and a bluer, flatter disk.

## Usage

```python
from narcissus.images.five_band import draw_five_band_block

drawn = draw_five_band_block(
    "block.json", "SET", "00",                                  # the block, where to write, and the name of this pair of tiles
    prior_path="residual_prior.npz", counts="cosmos2020_candels_colors.npz", delivered="cosmic_rays.npz",
    arms=["1p2z", "1m2z"], bands=("u", "g", "i", "z"),
    donor="254.289", real_dir="TILES", donor_catalogue="final_cat-254.289.hdf5",   # the real tile that lends its noise and PSF
    workers=16,
)
```

Run it in a Slurm allocation inside ShapePipe's container.
It writes the truth, bright stars, images, simulated Gaia catalogs, and dust map under `SET`, and returns their paths.
To run one step alone, call `build_truth`, `build_bright_stars`, `draw_r_band`, `draw_coadd_bands`, or `attach_hsc_psf_in_place`; the scripts in `validation/leakage_sims` and `validation/default_shear_bias` wrap them for the command line, and the option names below are theirs.
`validation/leakage_sims/deep_counts.py` builds the table of counts and colors, and `fit_residual_prior.py` beside it the prior of the PSF's residuals.

`SET/images/<pair>/<arm>/bands` holds the coadds under the survey's names, and `SET/gaia/<pair>/gaia_stars.npz` holds Gaia-like `bp_rp` colors, so that ShapePipe keeps its chromatic pixel PSF active. Name `bands` in ShapePipe's run config, and leave extinction out, unless the block has dust (`ebv`, see below):

```python
config["gaia_colour_cat"] = "SET/gaia/00/gaia_stars.npz"
config["photometry"] = {"band_dirs": ["SET/images/00/1p2z/bands"], "bands": "u,g,r,i,z", "dust_map": DUST_MAP, "photoz_weights": BUNDLE}
run_shapepipe("OUT/1p2z/images/SP_tiles", "OUT/1p2z/images/SP_exp", ["182.277"], config, "RUNS/1p2z", shapepipe=SHAPEPIPE)
```

One tile in four bands under four shears with two-component bulge-plus-disk rendering takes about 2.5 minutes on 8 cores (~12 core-minutes). ShapePipe then takes 17 to 25 minutes on 16 cores for each shear.

## Method

The donor gives each band what the sky gave it, pixel for pixel:

- **PSF.** In `g` and `z`, Hyper Suprime-Cam's own coadd PSF at the position of each object. In `u` and `i`, stacked stars, smoothed over the tile. `draw_coadd.py` renders stars and galaxies with `lanczos=False` (direct Fourier phase shift): ShapePipe reads the attached `HscCoaddPsf` archive directly for `g` and `z` without refitting PSFEx, and stacks simulated `u` and `i` stars by Fourier shift for photometry, so omitting Lanczos-3 preserves the exact donor PSF size.
- **Noise.** The donor's depth across the tile, its unusable pixels, and the correlation between neighboring pixels. All arms share the same noise. The photon noise of objects comes from the variance planes in `g` and `z`, from the gain in `u`, and in `i` from the noise of the sky at an assumed 19.4 mag per square arcsecond.
- **Weights of bright pixels.** Pan-STARRS `i` weights fall wherever the image is steep, by a factor of up to about 200 in the core of a bright star. The simulated weights follow the same relation with the slope and curvature of the image. In `g` and `z`, the weights include photon noise; in `u`, they don't change.

Three color-dependent layers sit on top of the SKiLLS sky:

- **Five-band galaxy colors and spectral moments (`truth.py --counts` / `--colors`).** `deep_counts.py --farmer` dereddens COSMOS2020 FARMER galaxies with the official COSMOS2020 R1_v2.2 Milky Way extinction table (`COSMOS_EXTINCTION`, matching the 0.86-rescaled `EBV_MW` column), transforms `HSC_r` (617 nm) to CFIS `r` (640 nm) and `HSC_i` (770 nm) to Pan-STARRS `i` (752 nm) linearly in $\ln \lambda$, and evaluates noiseless MegaCam $r$-band spectral moments $(b_{\ln}, V_{\mathrm{DCR}})$ with `frostz`. In each $(z, r)$ cell (including the faint $r = 25.5$ to 30 bin), `truth.py` pairs SKiLLS galaxies to COSMOS2020 templates with a Gaussian copula ($\rho = 0.5$) between Sérsic index $n$ and $g - i$, preserving the joint four-color distribution while keeping concentrated galaxies redder.
- **Milky Way dust (`truth.py:milky_way_dust`).** A block with `"ebv": E` (SFD $E(B-V)$ in mag) dims its galaxies by $(4.14, 3.19, 2.15, 1.67, 1.26)\,E$ mag in $(u, g, r, i, z)$ and shifts their MegaCam $r$ moments by $-0.0131\,E$ in $b_{\ln}$ and $-2.6 \times 10^{-4}\,E$ arcsec$^2$ in $V_{\mathrm{DCR}}$. The numbers come from `survey.skymaps.fitzpatrick99` and the bands' transmission curves, for a spectrum flat in $f_\lambda$. ShapePipe's own $b_{\ln}$ constant, $-0.01299$, agrees to 1%. Stars keep their colors, which Gaia observes behind the dust. Point ShapePipe's `dust_map` at a HEALPix map that holds $E$ everywhere.
- **Band-dependent galaxy morphology (`truth.py --bulge-disk`, `narcissus.images.morphology`).** Each galaxy splits into a smaller, rounder, redder bulge ($R_b / R_d = 0.50$, intrinsic thickness $c / a = 0.65$, $n_b \in [2.5, 4.5]$) and a larger, flatter, bluer disk ($c / a = 0.20$, $n_d \in [0.5, 1.0]$). This two-component model is chosen over an empirical $r \to z$ size scaling because real bright galaxies also become rounder in joint $r + z$ fits (smaller $\langle e^2 \rangle$), which a size-only rescaling misses; its parameters were tuned against real-sky bright-galaxy $r + z$ shape targets ($T_{rz} / T_r$, $\langle e_{rz}^2 \rangle / \langle e_r^2 \rangle$, and shear-information gain). Both components share the galaxy's position angle and cosmic shear, conserve total flux in every band, approximately preserve the $r$-band area and ellipticity (within 3% to 6.5% in half-light radius and 5% to 8% in ellipticity at $q = 0.3, n \ge 2.5$), and shift the bulge-to-total fraction across bands with bulge-minus-disk color offsets $(+1.00, +0.55, 0.00, -0.20, -0.35)$ mag in $(u, g, r, i, z)$. `truth.py --bulge-disk` keeps the exact catalog galaxy ellipticity in `gal_G1`/`gal_G2` and writes the disk ellipticity to `gal_DISK_G1`/`gal_DISK_G2`, so `--single-component` draws the exact catalog shapes.
- **Star `bp_rp` and chromatic drawn PSF (`narcissus.images.psf.chromatic`).** When a color table is supplied, `truth.py` draws stars from the matching nine-band TRILEGAL field ($17.5 \le r < 26.0$), maps their $(g - r, r - i)$ onto the DESI-calibrated MegaCam $r$ stellar locus for $b_{\ln}$ (and the Pickles locus for $V_{\mathrm{DCR}}$), and inverts ShapePipe's DESI-calibrated 2D Gaia DR3 $(BP - RP, r) \to b_{\ln}$ table to store `star_BP_RP`; without a color table, `truth.py` keeps the original `r`-only star-magnitude RNG sequence and omits chromatic columns. `validation/default_shear_bias/gaia.py` and `bright_stars.py` write `bp_rp` into the Gaia star files. `draw.py` applies physical atmospheric ($p_{\mathrm{see}} = 0.84$), MegaCam wide-field corrector, and Maunakea differential chromatic refraction (DCR) distortions `(dg1, dg2, dT/T)` only when both stars and galaxies carry `(B_LN, V_DCR)` (so uncolored truth catalogs stay strictly achromatic). Bright Gaia stars added via `--bright-stars` ($r < 17.5$, below ShapePipe's $18 < \mathrm{MAG\_AUTO} < 22.5$ PSF star selection cut) remain achromatic.

## Validation

`photometry_check.py` compares ShapePipe's catalog with the truth, and the two shears with each other. On tile 182.277, with shears of ±0.025 and noise from tile 254.289:

![Color errors of isolated galaxies, color errors of galaxies with a neighbor, and galaxies that change photometric bin between the shears](../figures/bands_photometry.png)

- **Noise and PSF.** The noise per pixel in `u`, `g`, `i`, and `z` is within 8% of the real tile's, and the width of the PSF within 3%.
- **Flux errors.** For extended objects they match the real tile's at equal `r` magnitude to 8% in `u`, `g`, `i`, and `z`. In `r` they are 21% to 26% larger, because the simulated exposures are shallower.
- **Colors of isolated galaxies.** Median errors stay below 0.005 mag in $g-r$, $i-r$, and $z-r$ down to $r = 23$, and below 0.02 mag in $u-r$. They reach about 0.1 mag at $r$ = 24 to 25.
- **Colors of blends.** A galaxy with a neighbor closer than 1.5″ and at most 1 mag fainter is pulled toward the neighbor's color, by 0.2 to 0.4 mag in $g-i$ when their colors differ by more than 0.5 mag. Beyond 1.5″ there is no shift, to 0.03 mag.
- **Total fluxes.** ShapePipe's are low by similar shares in every band: 2% to 3% for small disks, and more for faint, extended, and concentrated galaxies. Use its shape-weighted fluxes for colors.

### Real colors, bulge-plus-disk shapes, and chromatic PSF

Tiles `182.277` and `183.277` (6 exposures, two shear arms `1p2z` and `1m2z`, 38,629 selected galaxies with $\mathrm{S/N} > 1$ in $g, r, i, z$) were drawn with COSMOS2020 colors and chromatic PSFs in both `--bulge-disk` and paired `--single-component` control runs, then processed with ShapePipe `9adf1508a` (with the chromatic pixel PSF active via `gaia_colour_cat`) in both `r`-only and joint `r+z` modes and compared against 50 real UNIONS tiles:

- **Five-band colors and `frostz` bins.** Across the main shear sample ($r = 22$ to 25), simulated Tractor median colors match the 50 real tiles within 0.01 to 0.05 mag in $u - r$, $g - r$, $r - i$, and $r - z$ (within 0.09 mag in $g - r$ at $r = 24$ to 25), removing the 0.2 to 0.7 mag blue offset of raw SKiLLS. Bright-end offsets remain at $r = 19$ to 21 ($-0.26$ mag in $u - r$, $-0.12$ mag in $g - r$) and $r = 21$ to 22 ($-0.11$ and $-0.07$ mag). Normalized within the four real-sky `Z_PHOT` bins (`[0.10, 0.462, 0.602, 0.856, 1.20]`, which hold 91% of simulated versus 81% of real selected galaxies), simulated bin shares are `[0.151, 0.277, 0.304, 0.268]` versus `[0.140, 0.229, 0.281, 0.350]` on the 50 real tiles, and per-bin median colors agree within 0.01 to 0.08 mag.
- **Band-dependent shapes ($r$ vs $r + z$, paired control).** On the same two color-enabled tiles and noise across both shear arms (128-cell spatial jackknife), the `--single-component` control (8,174 matched galaxies at $\mathrm{S/N}_r > 50$) yields median $T_{rz} / T_r = 1.003$ (flat across $|e_r|$, 1.003 to 1.004), $\langle e_{rz}^2 \rangle / \langle e_r^2 \rangle = 0.987$, and an unweighted $z$-band shear-information gain of $+2.4 \pm 2.1\%$ (`1p2z`: $+1.9\%$, `1m2z`: $+3.1\%$; $R_r = 0.800$, $R_{rz} = 0.805$; $+12.6 \pm 3.2\%$ at $\mathrm{S/N}_r = 25$ to 50) from the redder COSMOS2020 $r - z$ colors alone. Enabling `--bulge-disk` (8,467 matched galaxies at $\mathrm{S/N}_r > 50$; parameters tuned against real-sky bright-galaxy $r + z$ targets) adds the color-gradient morphology signature: median $T_{rz} / T_r = 0.965$ (decreasing from $0.969$ at $|e_r| < 0.15$ to $0.953$ at $|e_r| = 0.45$ to 0.70), $\langle e_{rz}^2 \rangle / \langle e_r^2 \rangle = 0.937$, and an unweighted shear-information gain of $+4.5 \pm 2.0\%$ (`1p2z`: $+3.2\%$, `1m2z`: $+5.9\%$; $R_r = 0.818$, $R_{rz} = 0.810$; $+7.8 \pm 3.3\%$ at $\mathrm{S/N}_r = 25$ to 50; paired bulge-plus-disk minus single-component difference $+2.1 \pm 2.9\%$ at $\mathrm{S/N}_r > 50$ and $+3.9 \pm 3.1\%$ across $\mathrm{S/N}_r = 7$ to 500), compared with $+4.7 \pm 1.2\%$ ($+8.4 \pm 1.1\%$ at $\mathrm{S/N}_r = 25$ to 50) on 31 real tiles. Real bright galaxies show a smaller drop in $T_{rz} / T_r$ ($0.994$, falling from $1.002$ to $0.970$ with $|e_r|$) and $\langle e_{rz}^2 \rangle / \langle e_r^2 \rangle$ ($0.966$) paired with small positive gains in $R_{rz} / R_r$ ($+0.6\%$) and selected rows ($+0.9\%$), consistent with real galaxies also being smoother in $z$ than in $r$.
- **Chromatic pixel PSF.** ShapePipe runs with `JPSF_CM = 'phys_prior'` on all 6 exposures (40 CCDs each) and assigns `frostz` galaxy colors to 99.8% of selected galaxies. Because `phys_prior` holds `JPSF_CDT = JPSF_CG1 = JPSF_CG2 = 0` with fixed physical coefficients matching the drawn model, this test verifies end-to-end plumbing, signs, and cancellation rather than fitting an unknown chromatic slope. On 974 held-out simulated Gaia stars ($r < 21$, $BP - RP \in [0.0, 3.9]$), the direct size slope is $d(\ln T_{\mathrm{star}}) / db_{\ln} = +1.86 \pm 0.36$ against $+1.74 \pm 0.35$ for the chromatic model, cancelling to a residual slope of $+0.08 \pm 0.10$ and a mean size residual of $+0.07\%$. Held-out ellipticity residual slopes against $b_{\ln}$ are $+0.087 \pm 0.038$ in $g_1$ and $+0.038 \pm 0.036$ in $g_2$ in `1m2z` ($+0.079 \pm 0.035$ and $+0.038 \pm 0.033$ in `1p2z`, which share the same stars and star-neighborhood noise); the $\sim 2.2\sigma$ $g_1$ slope is driven by spatial PSFEx residual outliers in 2 of 6 exposures (dropping to $+0.034 \pm 0.029$ under $|dg_1| < 0.01$, exceeding twice the $-0.05$ total chromatic $g_1$ signal) and is absent in the 9,381 training stars' `STAR_FIT` leave-one-out shifts (`DG1_LOO` slope $-0.0015 \pm 0.0027$, `DG2_LOO` slope $-0.0023 \pm 0.0025$, mean `DT_LOO` $-4.1 \times 10^{-5}$, `DT_LOO` slope $+0.030 \pm 0.013$). Across the four `Z_PHOT` bins (40,140 galaxies), evaluating $0.95\,\Delta b_{\ln}$ from `frostz`-estimated minus true drawn $b_{\ln}$ (using the same template set on both sides, and omitting template mismatch, DCR, and optics) gives $-0.75$, $-0.31$, $+0.12$, and $-0.07 \times 10^{-3}$ (overall $-0.14 \times 10^{-3}$).

### Shear bias of photometric bins

Redshift bins cut on photometry that is measured once per tile bias the shear of the galaxies in them.
On twenty simulated tiles, each drawn under four shears with the same galaxies and noise, the nearest bin comes out low by 1.2% to 1.5%.
One object is left out of these sums: on a single metacalibrated image, detection broke it into 64 pieces, which moved a bin by up to 5 × 10⁻³.

![Shear bias of the four redshift bins, for the cuts of the new catalog and of v2.0.1, for simulated and real galaxies](../figures/photometric_bins.png)

The error bars of the circles hold only the errors of the fitted slopes; the tests below suggest ± 6 × 10⁻³ in the farthest bin for v2.0.1 and ± 8 × 10⁻³ for the new catalog.

The bias has two parts, and only their sum counts:

- **Galaxies change bin with the shear.** Between shears of ±0.025, 4% of them do. They aren't a random sample. A galaxy stretched along the shear loses light from its aperture, and the `r` noise that raises its flux is also in its shape.
- **Shapes respond differently inside a bin.** Metacalibration shears the noise along with the galaxy and cancels that on average over all noise. A bin cut on `r` knows the noise, so inside the bin the cancellation fails, even if no galaxy changes bin.

The second part is confirmed by binning the same galaxies with another draw of the `r` noise: −14 ± 2, −10 ± 3, +3 ± 3, and +9 ± 3 × 10⁻³ in the four bins.

These twenty tiles were drawn without `counts`, so their galaxies are bluer than real ones, and real bins hold other galaxies.
How fluxes, errors, and shapes follow the shear and the noise depends mostly on size and signal-to-noise ratio.
`real_sky.py` measures that on the simulated tiles and applies it to the fluxes of real galaxies (filled circles).
There the farthest bin comes out high, by 0.8% with the cuts of v2.0.1 and 1.7% with those of the new catalog.
On the simulated tiles, this method and a direct count of the galaxies that change bin agree within 1.6 sigma in every bin for the release's apertures.
For ShapePipe's shape-weighted fluxes, they differ by 5 and 9 × 10⁻³ in bins 2 and 3.
At equal size and signal-to-noise ratio, the relative `r` error of real galaxies is 8% larger than that of simulated ones, and about 6% larger with ShapePipe's own errors, so most of the excess doesn't come from how the release estimates its errors.

With ShapePipe's per-pixel PSF and matched detection instead of its earlier defaults, the bias is no smaller: the nearest bin of the simulated tiles comes out low by 2.1% ± 0.4%, against 1.5% ± 0.4%.

Bins made again on each metacalibrated image show no bias, within errors of 4 to 9 × 10⁻³ (squares).
Fluxes in a fixed aperture don't help, because they hold the same noise.

The scripts and their usage are in [`validation/photometric_bins`](https://github.com/cailmdaley/narcissus/blob/main/validation/photometric_bins/README.md).

## Limitations

- Without `--counts` / `--colors`, SKiLLS galaxies are bluer than real ones at equal `r`, by 0.4 to 0.7 mag in $u-r$ and 0.2 to 0.3 mag in $g-r$.
- The chromatic PSF model applies to the CFIS `r` exposures (`draw.py`) for stars and galaxies in the truth catalog; bright Gaia stars added via `--bright-stars` ($r < 17.5$) and the `u`, `g`, `i`, and `z` coadds (`draw_coadd.py`) remain achromatic within each band.
- In `u` and `i` the PSF varies smoothly over the tile. A real one jumps where a visit ends.
- Bulge-plus-disk galaxies share one center across bands (no astrometric offsets between bands and no star-forming clumps beyond smooth Sérsic components).
- The donor's unusable pixels lie at the same place in the simulated tile, so they don't follow its bright stars.
