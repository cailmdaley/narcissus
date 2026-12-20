# Pixel-level MegaCam PSF simulator, Cramér–Rao floor, and closed-loop validation

This study documents the 2D noisy pixel-level MegaCam point-spread function (PSF) simulator in [`narcissus.images.psf.pixel_sim`](../tools/psf.md), its strict 20% sky-calibration gate against real UNIONS `v2.1.0-rc.2` reserve stars, the exact pixel-level Cramér–Rao and multi-epoch $C_\ell^{BB}$ lower bounds in `narcissus.images.psf.cramer_rao`, a 10-arm candidate model benchmark against exact ground truth at galaxy positions and colours in `narcissus.images.psf.pixel_models`, and a multi-epoch star-split metacalibration proof.
All ellipticity moments, residuals, variances, and shear responses in `narcissus.images.psf` use reduced shear $g = (g_1, g_2)$ (`HSM_G1`, `HSM_G2`) and trace size $T = 2 \sigma_{\mathrm{HSM}}^2$ (closing [`cailmdaley/narcissus#15`](https://github.com/cailmdaley/narcissus/issues/15)).

## Key findings

- **Sky-calibrated 40-CCD pixel twin:** Across 32 simulated 40-CCD MegaCam exposures (`1,280` CCDs), the ShapePipe `v2.1.0-rc.2` baseline (`PSFEx` + `psfex_reg` + `star_field` Gaussian process) matches real UNIONS `rc.2` reserve stars within $\pm 17\%$ on all six calibration metrics (`same-CCD` Rowe $\rho_1 = 3.01$ vs $2.81 \times 10^{-6}$, excess observed variance $11.05$ vs $10.10 \times 10^{-6}$, star adaptive-moment noise $196.4$ vs $196.7 \times 10^{-6}$, noise-free size correlation $18.3$ vs $22.0 \times 10^{-6}$, residual edge continuity $0.68$ vs $0.78$, and dynamic field continuity $0.75$ vs $0.69$), while matching real `/usr/bin/psfex 3.21.1` to variance ratio $0.965$.
- **Exact pixel-level Cramér–Rao bound (CRB):** On realistic UNIONS $r$-band stars (Moffat $\beta = 3.4$, `sky_rms = 20 ADU`, `gain = 1.67 e-/ADU`, matched-filter $\mathrm{S/N} \in [32, 340]$), GalSim's adaptive-moment estimator (`FindAdaptiveMom`, HSM) sits within 2% of the pixel-level CRB for $\mathrm{S/N} \le 140$ and loses $13\text{--}14\%$ in ellipticity variance ($15\text{--}22\%$ in $\ln T$) only at $\mathrm{S/N} = 220\text{--}320$ (and $31\%$ in response-debiased ellipticity variance when a bad column crosses 2 px off-center).
Integrated across the star population, pixel-level likelihood weighting gains $1.092\times$ in Fisher information over HSM ($1.065\times$ with the real-sky $3.32 \times 10^{-6}$ uncorrelated star scatter floor), lowering the 40-CCD spatial Wiener floor by $2.4\%$ ($5.59 \to 5.46 \times 10^{-6}$ per component at 59 training stars/CCD).
- **Multi-epoch irreducible $C_\ell^{BB}$ floor:** Propagated through 4-pass dithered MegaCam geometry ($\beta_{\mathrm{eff}} = 1.15$, $f_{\mathrm{joint}} = 0.90$, $0.90'$ grid), the irreducible single-pass pixel-CRB B-mode floor is $0.151$, $0.114$, and $0.081 \times 10^{-11}\,\mathrm{sr}$ across $\ell \in [300, 1000]$, $[1000, 2048]$, and $[2048, 2700]$ at typical density ($0.272$, $0.175$, and $0.109 \times 10^{-11}\,\mathrm{sr}$ on sparse 34-star/CCD patches).
Splitting stars 50/50 removes fit noise from cross-correlations, reducing the $[300, 1000]$ B-mode floor by $84\%$ (to $0.024 \times 10^{-11}\,\mathrm{sr}$) and $[1000, 2048]$ by $35\%$ (to $0.074 \times 10^{-11}\,\mathrm{sr}$).
- **10-arm candidate truth benchmark:** With zero ground-truth leakage across all fitters, `UNIONS rc.2` ($5.86 \pm 0.27 \times 10^{-6}$ on bluer galaxy positions), `JAX Rung 1` ($5.89 \pm 0.25 \times 10^{-6}$, beating the prior-matched `rc.2` control by $-9.5\%$ and production `rc.2` on reserve stars by $-1.8\%$), and standalone `JAX Rung 2` ($5.96 \pm 0.28 \times 10^{-6}$) all saturate within $10\%$ of the 40-CCD Pixel CRB ($5.46 \times 10^{-6}$).
`JAX Rung 2` removes PSFEx entirely, cuts full-stamp pixel L2 error by $32\%$ ($5.89\% \to 4.03\%$), cuts star-to-galaxy chromatic size bias $5.7\times$ ($+0.339\% \to -0.060\%$), cuts galaxy size RMS $15\%$ ($0.877\% \to 0.746\%$), and produces calibrated posterior uncertainties ($\chi^2_e = 1.10$).
Unregularized per-CCD `Piff` improves pixel L2 ($5.61\%$) while incurring $+5.13 \pm 0.33 \times 10^{-6}$ polynomial overfitting variance, and parametric global Zernike `WaveDiff` leaves $+19.47 \pm 1.39 \times 10^{-6}$ of unmodeled $2.77'$ atmospheric structure ($+1.97 \pm 0.39 \times 10^{-6}$ after adding a nonparametric GP residual layer).
- **Star-split metacalibration proof:** Deterministic per-CCD 2D KD-tree star splitting yields zero multiplicative shear bias between the cross-estimator $\langle e_A e_B \rangle / (R_A R_B)$ and full `rc.2` ($\Delta m_{AB-\mathrm{full}} = +0.00007 \pm 0.00017$ across 1,280 galaxies and 13,000 same-CCD pairs), cancels $75.3\% \pm 10.1\%$ of same-CCD 2-point galaxy shear error relative to half-sample auto-correlations ($57.6\% \pm 16.4\%$ relative to full `rc.2`), and reproduces the $1.13\text{--}1.44\times$ fit-noise transfer amplification observed on UNIONS ($1.47 \pm 0.18\times$ in 2-point noisy correlations; $2.04\times$ on small galaxies vs $1.39\times$ on large galaxies).
Clipping noisy pixel-basis PSF stamps at zero before unit-flux normalization rectifies outer pixel noise into $+2.2\%$ ($+3.3\%$ on 50% halves) spurious wing flux and introduces a $-1.0\%$ ($-1.4\%$) multiplicative shear bias in metacalibration deconvolution while leaving HSM size unchanged to $0.02\%$; preserving zero-mean outer pixels eliminates this bias completely.

## Pixel-level MegaCam simulator and sky-calibration gate

`narcissus.images.psf.pixel_sim` renders full 40-CCD CFHT MegaCam exposures (`0.187″/px`, $33 \times 33$ postage stamps) from physical optical, atmospheric, and detector components:

- Annular+4-strut Fourier pupil optics ($Z_4\text{--}Z_{13}$) with per-CCD height and tilt jumps and $0.0015\,\mathrm{arcsec}^2$ additive chip non-flatness along the 4612-pixel axis.
- Wind-anisotropic Matérn-3/2 atmospheric shear and size fields ($L = 2.77'$, anisotropy ratio $1.30$, exact $\sqrt{3}$ spectral wavenumber scaling) plus independent degree-2 per-CCD Legendre jumps and per-star micro-scale scatter.
- Spatially varying Moffat radial kurtosis ($\bar{\beta} = 3.4$, $\sigma_\beta = 0.11$, $L_{\mathrm{wing}} = 5.2'$) and strictly positive core-vs-wing differential spin-2 fourth moments ($\sigma_{\mathrm{twist}} = 0.0055$), calibrated to the 2.52M-star UNIONS `rc.2` fourth-moment census (`mean(rho4) = 2.162`, coherent CCD residuals `0.0019 / 0.0011`).
- Broadband CFHT MegaCam $r$ chromaticity ($T \propto \lambda^{-0.73}$ with focal-plane colour wedge) and differential chromatic refraction (DCR), flux-linear anisotropic brighter-fatter broadening ($\Delta T_{\mathrm{BF}} = 1.91 \times 10^{-4}\,\mathrm{arcsec}^2$ at $\mathrm{S/N} = 250$, $10.8\%$ $e_1$ CCD-axis anisotropy), $2.1\%$ compact unflagged binaries ($0.07''\text{--}0.21''$), sky+Poisson noise (`sky_rms = 20 ADU`, `gain = 1.67`), outer-wing bad columns and hot pixels, and sky pedestal and gradient residuals.

Every candidate fitter in `narcissus.images.psf.pixel_models` consumes strictly noisy observables (outer-annulus sky-subtracted stamps, Gaussian-windowed centroids initialized at the stamp center, smooth-template Poisson+sky variance, and matched-filter S/N) with zero access to noise-free stamps, true sub-pixel phases, or true exposure parameters.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/calibrate_pixel_psf_sky_gate.py --n-exp 32 --workers 16 --check-real-psfex
```

| Calibration metric ($N = 32 \times 40$ CCDs) | Pixel twin (`rc.2`) | UNIONS `rc.2` target | Relative error | Gate ($\pm 20\%$) |
|---|---:|---:|---:|---|
| Same-CCD $\rho_1$ ($0.5\text{--}5'$) [$10^{-6}$] | $3.01 \pm 0.16$ | $2.81$ | $+7.0\%$ | PASS |
| Observed excess variance [$10^{-6}$/comp] | $11.05 \pm 0.89$ | $10.10$ | $+9.4\%$ | PASS |
| Star HSM noise variance [$10^{-6}$/comp] | $196.4 \pm 4.3$ | $196.7$ | $-0.1\%$ | PASS |
| Noise-free size corr ($0.5\text{--}5'$) [$10^{-6}$] | $18.30 \pm 1.04$ | $22.00$ | $-16.8\%$ | PASS |
| Residual cross-CCD continuity ($1\text{--}4'$) | $0.679 \pm 0.044$ | $0.780$ | $-12.9\%$ | PASS |
| Dynamic field continuity ($1\text{--}4'$) | $0.753 \pm 0.025$ | $0.690$ | $+9.1\%$ | PASS |
| Real `/usr/bin/psfex 3.21.1` vs Python Stage A | $\mathrm{RMS}_e = 0.00333$ vs $0.00339$ | parity ($1.00$) | var ratio $0.965$ | PASS |

The `rc.2` stage progression on true ellipticity variance drops from $15.05 \times 10^{-6}$ (raw per-CCD Stage A) to $9.29 \times 10^{-6}$ (40-CCD joint Stage B) to $6.37 \pm 0.23 \times 10^{-6}$ (full `rc.2` with `star_field` GP), and observed reserve-star B-mode power in $\ell \in [1000, 2048]$ is $+0.18 \pm 0.50 \times 10^{-11}\,\mathrm{sr}$ against UNIONS sky $+0.19 \pm 0.14 \times 10^{-11}\,\mathrm{sr}$.

![Sky-calibration gate and stage progression](../figures/pixel_psf_sky_calibration.png)

## Exact pixel-level Cramér–Rao and multi-epoch $C_\ell^{BB}$ floors

`narcissus.images.psf.cramer_rao` computes the exact pixel-space Fisher matrix for $(g_1, g_2, \ln T)$ marginalized via Schur complement over per-star flux, centroid shifts, and optional sky planes, compares it against response-debiased empirical GalSim HSM variance ($R^{-1}\operatorname{Cov}(\hat{\theta})R^{-T} \succeq F^{-1}$), evaluates the exact 40-CCD spatial Wiener posterior $K_{\mathrm{post}} = K_{\mathrm{fit}} + K_{\mathrm{struct}}$ and 50/50 star-split cross-covariance $K_{\mathrm{cross},AB}$, and propagates them analytically (zero Monte Carlo noise) through 4-pass dithered MegaCam sky coverage.
Because convolution of the atmospheric Moffat kernel with annular diffraction optics, guiding jitter, charge diffusion, and detector pixels dilutes raw atmospheric shear by $0.771\times$ in post-convolution HSM ellipticity ($0.769\times$ for per-CCD jumps), the spatial Wiener prior uses the exact realized HSM-space amplitudes ($g_{\mathrm{atm}} = 0.00347$, $\mathrm{ccd} = (0.00048, 0.00019, 0.00007)$).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/run_pixel_crb_floor.py --workers 8 --n-mc-star 800 --n-mc-eb 250 --patch-deg 1.2 --grid-n 80
```

| Single-star regime (`800` MC draws) | Matched S/N | $\eta_g = \mathrm{Var}_{\mathrm{HSM,deb}} / \mathrm{Var}_{\mathrm{CRB}}$ | $\eta_{\ln T}$ |
|---|---:|---:|---:|
| Gaussian, sky-dominated | $100.0$ | $1.009 \pm 0.032$ | $1.018 \pm 0.048$ |
| Moffat $\beta = 3.4$, Poisson (`gain = 1.67`) | $40.0$ | $1.019 \pm 0.035$ | $0.996 \pm 0.047$ |
| Moffat $\beta = 3.4$, Poisson | $80.0$ | $0.984 \pm 0.033$ | $1.002 \pm 0.052$ |
| Moffat $\beta = 3.4$, Poisson | $140.0$ | $0.999 \pm 0.039$ | $1.113 \pm 0.058$ |
| Moffat $\beta = 3.4$, Poisson | $220.0$ | $1.143 \pm 0.040$ | $1.148 \pm 0.059$ |
| Moffat $\beta = 3.4$, Poisson | $320.0$ | $1.128 \pm 0.041$ | $1.220 \pm 0.058$ |
| Bad column at $r = 2$ px ($R_{g_2} = 0.803$) | $132.7$ | $1.309 \pm 0.048$ | $1.227 \pm 0.059$ |
| Unknown linear sky plane (`marginalize_sky`) | $140.0$ | $1.065 \pm 0.041$ | $1.002 \pm 0.053$ |

| 40-CCD spatial & multi-epoch floor (with UNIONS star floor $3.32 \times 10^{-6}$) | $\mathrm{Var}_{\mathrm{post}}$ [$10^{-6}$] | $\rho_1(0.5\text{--}5')$ [$10^{-6}$] | $C_\ell^{BB}[300\text{--}1000]$ [$10^{-11}\,\mathrm{sr}$] | $C_\ell^{BB}[1000\text{--}2048]$ [$10^{-11}\,\mathrm{sr}$] | $C_\ell^{BB}[2048\text{--}2700]$ [$10^{-11}\,\mathrm{sr}$] |
|---|---:|---:|---:|---:|---:|
| Typical (59/CCD), single-pass HSM CRB | $5.59$ ($2.32$ fit + $3.28$ str) | $2.14$ | $0.159$ | $0.118$ | $0.083$ |
| Typical (59/CCD), single-pass Pixel CRB | $5.46$ ($-2.4\%$) | $2.04$ | $0.151$ | $0.114$ | $0.081$ |
| Typical (59/CCD), star-split $\langle e_A e_B \rangle$ Pixel CRB | — | $0.54$ ($-75\%$) | $0.024$ ($-84\%$) | $0.074$ ($-35\%$) | $0.069$ |
| Sparse (34/CCD), single-pass HSM CRB | $7.69$ ($3.03$ fit + $4.66$ str) | $4.03$ | $0.284$ | $0.181$ | $0.112$ |
| Sparse (34/CCD), single-pass Pixel CRB | $7.52$ ($-2.1\%$) | $3.87$ | $0.272$ | $0.175$ | $0.109$ |
| Sparse (34/CCD), star-split $\langle e_A e_B \rangle$ Pixel CRB | — | $1.33$ ($-67\%$) | $0.052$ ($-81\%$) | $0.127$ | $0.098$ |

The analytic Fourier-trace expectation matches 250-draw Cholesky Monte Carlo to $1.4\%$ ($0.1141$ vs $0.1157 \times 10^{-11}\,\mathrm{sr}$ in $[1000, 2048]$), and grid refinement from $\Delta\theta = 1.12'$ (`grid_n = 64`) to $0.90'$ (`grid_n = 80`) shifts all bands and components by $< 1.8\%$ ($0.9\%$ on total `pixel` $[1000, 2048]$).

![Single-star pixel CRB efficiency and multi-epoch B-mode floor](../figures/pixel_psf_crb_floor.png)

## 10-arm candidate truth benchmark on reserve stars and bluer galaxies

`validation/run_pixel_psf_loop_benchmark.py` evaluates ten truth-free PSF predictors across 16 full 40-CCD exposures (`640` CCDs) on both held-out reserve stars (star SED, $g - i \approx 1.15$) and bluer galaxy positions ($320$ galaxies/exposure, $g - i \approx 0.55$, zero brighter-fatter flux).
Including `rc2_matched_prior` (identical HSM `star_field` GP on the exact Matérn-3/2 prior used by `JAX Rung 1`) separates spatial-prior differences from pixel-level Fisher + IRLS + PCA/BF/chromatic modeling.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/run_pixel_psf_loop_benchmark.py --n-exp 16 --n-gal 320 --workers 16
```

| Model arm ($N = 16 \times 40$ CCDs, galaxy targets) | $\mathrm{Var}(\delta g)$ [$10^{-6}$] | Paired $\Delta\mathrm{Var}$ vs `rc.2` | $\rho_1$ [$10^{-6}$] | Mean $\delta T / T$ | RMS $\delta T / T$ | RMS $\delta M^{(4)}_0$ | RMS $\delta M^{(4)}_2$ | Pixel L2 | $\chi^2_e$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `psfex_raw` (Stage A) | $14.71 \pm 0.84$ | $+8.85 \pm 0.65$ | $7.28$ | $+0.335\%$ | $1.271\%$ | $0.00520$ | $0.00368$ | $7.16\%$ | — |
| `psfex_joint` (Stage B) | $8.63 \pm 0.46$ | $+2.77 \pm 0.24$ | $4.77$ | $+0.322\%$ | $1.053\%$ | $0.00412$ | $0.00216$ | $5.90\%$ | — |
| `rc2` (UNIONS baseline) | $5.86 \pm 0.27$ | $0.00$ | $3.05$ | $+0.339\%$ | $0.877\%$ | $0.00413$ | $0.00216$ | $5.89\%$ | — |
| `rc2_matched_prior` (HSM control) | $6.45 \pm 0.32$ | $+0.58 \pm 0.10$ | $3.58$ | $+0.326\%$ | $0.872\%$ | $0.00412$ | $0.00216$ | $5.89\%$ | — |
| `jax_rung1_2m_only` (pixel Fisher) | $5.83 \pm 0.25$ | $-0.04 \pm 0.08$ | $3.04$ | $+0.381\%$ | $0.879\%$ | $0.00412$ | $0.00216$ | $5.89\%$ | $1.20$ |
| `jax_rung1` (+PCA+BF) | $5.89 \pm 0.25$ | $+0.02 \pm 0.09$ | $3.13$ | $+0.584\%$ | $0.983\%$ | $0.00412$ | $0.00216$ | $5.93\%$ | $1.20$ |
| `jax_rung2` (standalone +chrom) | $5.96 \pm 0.28$ | $+0.09 \pm 0.11$ | $3.66$ | **$-0.060\%$** | **$0.746\%$** | **$0.00395$** | $0.00226$ | **$4.03\%$** | **$1.10$** |
| `piff_oracle` (`PixelGrid(21)`, `centered=False`) | $11.52 \pm 0.54$ | $+5.66 \pm 0.34$ | $5.11$ | $+0.332\%$ | $1.094\%$ | $0.00471$ | $0.00329$ | $5.70\%$ | — |
| `wavediff_param` (14-param Zernike+Moffat) | $25.88 \pm 1.36$ | $+20.01 \pm 1.25$ | $35.82$ | $+2.186\%$ | $2.807\%$ | $0.02761$ | $0.00736$ | $7.29\%$ | — |
| `wavediff_hybrid` (Zernike + GP residual) | $7.78 \pm 0.33$ | $+1.91 \pm 0.31$ | $7.35$ | $-0.506\%$ | $0.924\%$ | $0.02759$ | $0.00763$ | $6.01\%$ | — |

On reserve stars, `jax_rung1_2m_only` ($5.94 \pm 0.30 \times 10^{-6}$) and `jax_rung1` ($5.95 \pm 0.30 \times 10^{-6}$) beat `rc2_matched_prior` ($6.57 \pm 0.35 \times 10^{-6}$) by $-9.5\%$ and production `rc.2` ($6.05 \pm 0.30 \times 10^{-6}$) by $-1.8\%$ ($\Delta\mathrm{Var} = -0.11 \pm 0.05 \times 10^{-6}$), matching the $-2.4\%$ Cramér–Rao bound.
Removing star brighter-fatter without modeling galaxy colour (`jax_rung1`) exposes the full $+0.584\%$ star-to-galaxy chromatic size offset; adding the colour slope and focal-plane wedge in `jax_rung2` nulls galaxy size bias to $-0.060\%$ while cutting pixel L2 by $32\%$.

![10-arm candidate truth benchmark across ellipticity, chromatic size bias, and 4th moments](../figures/pixel_psf_candidate_benchmark.png)

## Multi-epoch star-split metacalibration proof

`validation/run_star_split_metacal_proof.py` simulates 16 4-epoch surveys (`1,280` sheared galaxies at $g_1 = \pm 0.03$ and $g = 0$ with flux strictly conserved under cosmic shear, `13,000` same-CCD pairs excluding 90°-rotated shape-noise-cancellation twins), partitions 100% of training stars per CCD into disjoint halves $S_A \cap S_B = \emptyset$ via deterministic recursive 2D KD-tree pairing (`max_imbalance = 1`), and runs full multi-epoch fix-noise metacalibration (`galsim.hsm` + `R_g + R_S`) using `PSF_true`, `PSF_full`, `PSF_A`, and `PSF_B`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/run_star_split_metacal_proof.py --n-surveys 16 --n-exp 4 --n-gal 80 --n-rung1 8 --workers 12
```

| Star-split metacalibration metric (`16` surveys `rc.2` / `8` surveys `JAX Rung 1`) | `rc.2` | `JAX Rung 1` |
|---|---:|---:|
| Paired $\Delta m_{AB-\mathrm{full}}$ (uncut, 2-pt vs 1-pt) | $+0.00007 \pm 0.00017$ | $+0.00068 \pm 0.00019$ |
| Paired $\Delta m_{A-\mathrm{full}}$ (1-pt half vs full) | $+0.00021 \pm 0.00026$ | $+0.00066 \pm 0.00035$ |
| Paired $\Delta m_{\mathrm{full}-\mathrm{true}}$ (bluer-galaxy chromatic size bias) | $-0.00283 \pm 0.00032$ | $-0.00485 \pm 0.00049$ |
| Option (a) independent $sel_A \times sel_B$ ($R_g + R_S$) | $+0.0336 \pm 0.0343$ | $+0.0173 \pm 0.0377$ |
| Option (b) intersection $sel_{A\cap B}$ ($R_{A\cap B}$) | $+0.0168 \pm 0.0372$ | $+0.0174 \pm 0.0517$ |
| Paired Option (b) $-$ Option (a) | $-0.0168 \pm 0.0231$ | $+0.0001 \pm 0.0207$ |
| Same-CCD 2-pt galaxy shear error cov (`full` / `AA` / `BB` / `AB`) [$10^{-6}$/comp] | $0.51$ / $1.06$ / $0.70$ / $0.22 \pm 0.10$ | $0.38$ / $0.68$ / $0.63$ / $0.26 \pm 0.14$ |
| 2-pt fit-noise cancellation (`AB` vs `AA/BB` / `AB` vs `full`) | $75.3\% \pm 10.1\%$ / $57.6\% \pm 16.4\%$ | $60.4\% \pm 20.7\%$ / $32.3\% \pm 33.5\%$ |
| Fit-noise transfer $(e_A - e_B)/2 / \delta g_{\mathrm{PSF}}$ (2-pt noisy / noiseless) | $1.47 \pm 0.18\times$ / $1.64 \pm 0.08\times$ | $1.30 \pm 0.29\times$ / $1.44 \pm 0.09\times$ |
| Per-size-bin noiseless transfer (small / large galaxies, bin-calibrated $R$) | $2.04\times$ / $1.39\times$ | $1.83\times$ / $1.19\times$ |

Both Option (a) and Option (b) are statistically unbiased within $1\sigma$ of zero and within $0.7\sigma$ of each other (at $N = 1,280$ galaxies under realistic UNIONS cuts $\mathrm{S/N} > 16$, $T/T_{\mathrm{PSF}} > 0.55$, finite-sample selection-response jackknife noise is $\pm 0.034$, whereas uncut paired precision is $\pm 0.00017$).
The coherent 2-point transfer factor ($1.47 \pm 0.18\times$ for `rc.2` vs $1.30 \pm 0.29\times$ for `JAX Rung 1`) reflects nonlinear metacalibration deconvolution coupling both to second-moment $\delta g_{\mathrm{PSF}}$ and to orthogonal higher-order pixel fit noise in unregularized pixel-basis PSF models.

![Star-split metacalibration shear bias, fit-noise cancellation, and transfer factor](../figures/star_split_metacal_proof.png)
