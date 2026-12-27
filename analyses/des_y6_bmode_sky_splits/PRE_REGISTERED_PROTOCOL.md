# Pre-Registered Protocol: Where on the Sky Do DES Y6 Small-Scale B-Modes Live?

*Written 2026-12-27 after reproducing the whole-catalogue DES Y6 baseline (`out/baseline_summary.json`) and BEFORE measuring any sky-split B-mode.*

## 1. Reproduced Whole-Catalogue Baseline

Using our chunked continuous-position catalogue pseudo-$C_\ell$ estimator (`cat_pcl.py`, `ducc0` + NaMaster, `lmax=2048`, zero HEALPix pixel-window bias) on all 139,662,173 public DES Y6 metadetection galaxies with per-bin response $R_b$ and per-bin mean ellipticity subtraction:

- **Primary statistic** — mode-weighted $(2\ell+1)$ mean of the 10 decoupled $\Delta\ell = 100$ linear bands in $\ell \in [1002, 2002)$ (`ell_eff = 1051.5 .. 1951.5`):
  $$\bar{C}_{BB}^{\rm all} = (+1.187 \pm 0.234_{\rm JK} \pm 0.287_{\rm rot}) \times 10^{-11} \quad (5.08\sigma\text{ JK},\ 4.14\sigma\text{ rot})$$
  - 20 random rotations of the same galaxies give $\langle \bar{C}_{BB}^{\rm rot} \rangle = +0.0054 \times 10^{-11}$ (zero noise-debiasing bias).
  - Band-by-band $EE$ and $BB$ reproduce the prior Nibi `stage1_cat.npz` (`lmax=3071`) measurement (`+1.092 ± 0.246 × 10⁻¹¹`, `4.44σ`).
- **Pixel-window check at `nside=1024`:** Uncorrected weight-masked map-based NaMaster suppresses $\ell \in [1002, 2002)$ $E$-mode power by **$-14.74\%$** (within the expected 9–16% range) and $B$-mode wide-band power by $-24.4\%$; `pixwin(1024)` deconvolution restores $EE$ to $+2.8\%$ and $BB$ to $95.3\%$ of the catalogue estimator. All splits therefore use the **zero-pixel-window catalogue estimator**.

## 2. Fixed List of Sky Splits

All splits are defined on `nside=1024` RING maps over valid DES Y6 footprint pixels weighted by total galaxy weight. Metadetection shear response $R_b = (R_{11,b} + R_{22,b})/2$ and weighted mean ellipticity $(\bar{e}_{1,b}, \bar{e}_{2,b})$ are recomputed separately for each half and each tomographic bin $b \in \{0,1,2,3\}$.

### Primary splits (50/50 equal-weight median, High vs Low; $M = 5$ primary trials)
1. `star_density`: Gaia DR3 stellar density ($G < 20$, `GAIA_DR3_STELLAR_DENS_20_1024_RING.fits.gz`), threshold `2058.9 deg⁻²`.
2. `depth_maglim_i`: $i$-band 10$\sigma$ limiting magnitude (`y6_MAGLIM_decasu_WMEAN_i_1024_RING.fits.gz`), threshold `23.797 mag`.
3. `nepoch_i`: Full-catalogue weighted-mean $i$-band exposure count (`y6_nepoch_i_1024_RING.npz`), threshold `6.462`.
4. `psf_fwhm_i`: $i$-band PSF FWHM (`y6_FWHM_decasu_WMEAN_i_1024_RING.fits.gz`), threshold `3.412 px` (`0.897″`).
5. `airmass_i`: $i$-band weighted-mean airmass (`y6_AIRMASS_decasu_WMEAN_i_1024_RING.fits.gz`), threshold `1.217`.

### Pre-registered secondary tail split ($M = 6$ total science trials)
6. `star_density_top20`: Top 20% by weight in Gaia DR3 stellar density (`>= 3278.9 deg⁻²`, mean `4777 deg⁻²`) vs bottom 80% (mean `1915 deg⁻²`), testing for a dense-star-field tail excess.

### Pre-registered control split (null sky split)
7. `control_ra_ew`: East vs West RA equal-weight median split (`(RA + 90°) mod 360° >= 120.45°`).

## 3. Pass Line, Trials Correction, and Statistical Power

For each split we measure $\Delta \bar{C}_{BB} = \bar{C}_{BB}(\text{High}) - \bar{C}_{BB}(\text{Low})$ with paired 20-region sky jackknife error $\sigma_{\rm JK}(\Delta)$ (and cross-check against $\sigma_{\rm rot}(\Delta) = \sqrt{\sigma_{\rm rot,Hi}^2 + \sigma_{\rm rot,Lo}^2}$ from 15 random rotations per half).

- **Trials-corrected detection threshold ($p_{\rm corr} < 0.05$, two-sided Bonferroni):**
  - $M = 5$ primary splits: $|z| \ge 2.576$ ($p_{\rm raw} \le 0.0100$).
  - $M = 6$ total science splits: $|z| \ge 2.638$ ($p_{\rm raw} \le 0.00833$).
- **Expected noise & power** (taking $\sigma_{\rm all} = 0.26 \times 10^{-11}$, the midpoint of $\sigma_{\rm JK} = 0.234$ and $\sigma_{\rm rot} = 0.287$):
  - 50/50 split: $\sigma_\Delta \approx 2\,\sigma_{\rm all} \approx 0.52 \times 10^{-11}$.
  - 20/80 split: $\sigma_\Delta \approx 2.5\,\sigma_{\rm all} \approx 0.65 \times 10^{-11}$.

| Hypothesis | Expected $\Delta\bar{C}_{BB}$ ($\times 10^{-11}$) | Expected SNR | Power at $p_{\rm corr} < 0.05$ |
|---|---:|---:|---:|
| H1: 100% of DES B-mode in one 50% half | $2.37$ | $4.56\sigma$ | **97.6%** |
| H2: 75% / 25% concentration (3:1 ratio) | $1.19$ | $2.28\sigma$ | **38%** |
| H3a: 100% of DES B-mode in top 20% star density | $5.94$ | $9.1\sigma$ | **>99.99%** |
| H3b: 3× relative jump in top 20% star density | $1.70$ | $2.61\sigma$ | **49%** |
| H3c: Small additive jump ($+0.17 \times 10^{-11}$) in top 20% | $0.17$ | $0.26\sigma$ | **<1% (undetectable)** |

## 4. Null-Test & Calibration Pass Lines

- Random rotations: $|\langle \bar{C}_{BB}^{\rm rot} \rangle| < 2\,\sigma_{\rm rot}/\sqrt{N_{\rm rot}}$ in every half.
- Parity null $EB$: consistent with zero across splits.
- $E$-mode calibration check: $\bar{C}_{EE}(\text{High})/\bar{C}_{EE}(\text{Low})$ consistent with 1 within $\sim 2\sigma_{\rm JK}$.
- Control split (`control_ra_ew`): $|z_{\rm JK}(\Delta)| < 2.5$.
