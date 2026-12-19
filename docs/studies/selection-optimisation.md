# Selection optimization through an emulated detector

You can optimize a weak-lensing sample selection by gradient descent through Narcissus's learned detection-and-measurement emulator, and the gains survive a hard-cut closure check against the held-out Dark Energy Survey Year 6 (DES Y6) Balrog injection catalog.
Under a calibration budget measured directly from public DES Y6 deep-field redshift catalogs and training-sky Balrog sheared arms, DES Y6's fiducial hard cuts ($i < 24.7$, $\mathrm{S/N} > 10$, $T/T_{\mathrm{PSF}} > 0.5$) already sit close to the global-cut optimum: shifting the cuts to $(24.60\;\mathrm{mag}, 10.44, 0.538)$ moves the held-out Balrog marginalized cosmic-shear error $\sigma(S_8)$ from $0.00788 \pm 0.00019$ to $0.00786 \pm 0.00018$ (−0.3%).
Replacing uniform hard cuts with a smooth 9-parameter per-object weight $w(i, \mathrm{S/N}, T/T_{\mathrm{PSF}})$ lowers held-out Balrog $\sigma(S_8)$ to $0.00712 \pm 0.00010$ (−9.6% over DES Y6 fiducial cuts with uniform weights, and −3.4% over DES Y6's tabulated inverse-variance weights at $0.00737 \pm 0.00013$).
When you remove the selection dependence from the nuisance priors, the optimizer walks past the interior cut optimum to the faint, low-S/N, small-size boundary of the training table and degrades honest $\sigma(S_8)$ back to $0.00790 \pm 0.00019$.

## Setup

We evaluate the fitted DES Y6 transfer emulator `des_y6_metadetect.npz` ([`transfer`](../tools/transfer.md)) through [`narcissus.observe.selection.selected_sample`](../tools/selection.md) and feed its outputs into a 15-parameter cosmic-shear Fisher forecast built with [`narcissus.cosmology.spectra.angular_cls`](../tools/spectra.md).

- **Emulator, shear response, and shear coupling.** `des_y6_metadetect.npz` models detection probability, a 16-component full-covariance mixture density network (MDN) over 10 measured quantities (`dmag_{g,r,i,z}`, `log_flux_err_{g,r,i,z}`, `log_s2n`, `log_T_ratio`), spin-2 shapes, a $1/N_{\mathrm{inj}}$-weighted per-object shear response layer `response`, and a calibrated `ShearCoupling` layer (`transfer.fit_shear_coupling`) trained on 2 million training-sky paired sheared arms (`1p`, `1m`, `2p`, `2m`).
  `selection.selected_sample` integrates cuts and smooth per-object weights over the 3D marginal MDN for $(i, \mathrm{S/N}, T/T_{\mathrm{PSF}})$ with Genz's Cholesky transform and Gauss–Legendre quadrature (`transfer.measurement_box_prob` and `transfer.measurement_expectation`), so every cut is exact in expectation without sigmoid edge-width bias.
  It computes magnification slope $\mathrm{d}\ln N / \mathrm{d}\kappa$ and shear selection response $R_{\mathrm{sel}}$ per tomographic bin by exact forward-mode Jacobian–vector products (`jax.jvp`), combining the geometric lensing derivative of intrinsic ellipticity modulus $|e|$ and quadrupole size $T$ with the calibrated residual observable-shear shift $\Delta\xi_k(x)$ for `log_s2n` and `log_T_ratio`.
- **Populations and true redshifts.** Because the DES Y6 Balrog injection table omits true redshifts, we match every injection by its deep-field object ID (`deep_y3.npz`) to public spectroscopic redshifts (`specz_matched.npz`, 18,457 objects) and, where spectra are absent, to COSMOS2020 `z_best` point redshifts (`cosmos2020_matched.npz`, 100,560 objects).
  We weight each row by $1 / N_{\mathrm{inj}}(\mathrm{id})$ to undo Balrog's bright-tier over-injection; this reproduces the unweighted tier-0 sky population to 0.001 mag in median $i$ and 0.0002 in detection fraction.
  We run every optimization on 60,000 redshift-matched rows from the training sky (`train.npz`), and we run oracle closure on all 1,400,293 redshift-matched rows from the disjoint 20% held-out sky (`test.npz`, 99 `nside = 16` HEALPix regions) joined to all four metadetect sheared arms (`1p`, `1m`, `2p`, `2m`).
  We assign every galaxy to DES Y6's four tomographic bins through the recovered DES Y6 $32\times 32$ wide self-organizing map (`wide_som_des_rec.npy`, 100% pure cell-to-bin map from `pchat_des_wR`), averaging 8 MDN draws per object for emulator bin probabilities and using the real measured fluxes on the Balrog oracle.
- **Fisher forecast.** We compute tomographic E-mode cosmic-shear spectra (`spectra.WeakLensing` with nonlinear-alignment intrinsic alignments and Takahashi 2012 Halofit from `theory.nonlinear_matter_power`) in 20 log-spaced multipole bins over $30 \le \ell \le 1500$ for DES Y6's 4,031 deg² footprint ($f_{\mathrm{sky}} = 0.09771$, parent density scaled so fiducial cuts match DES Y6's 9.624 arcmin⁻²).
  The Gaussian covariance uses shape noise $N_\ell^{(b)} = (\sigma_{e, b} / R_{\mathrm{tot}, b})^2 / (n_{\mathrm{eff}, b} \cdot [180 \times 60 / \pi]^2)$.
  We take the Jacobian with `jax.jacfwd` over 15 parameters: $(S_8, \Omega_m, h, n_s, \Omega_b, A_{\mathrm{IA}}, \eta_{\mathrm{IA}}, \Delta z_{1..4}, m_{1..4})$ at fiducial $(0.785, 0.30, 0.69, 0.965, 0.048, 0.5, 0.0, \mathbf{0}, \mathbf{0})$ with wide priors $\sigma_h = 0.05$, $\sigma_{n_s} = 0.05$, $\sigma_{\Omega_b} = 0.005$, $\sigma_{A_{\mathrm{IA}}} = 2.0$, and $\sigma_{\eta_{\mathrm{IA}}} = 3.0$.

## Measured calibration budget

`validation/validate_selection_optimise.py budget` calibrates a seven-component, selection-dependent nuisance budget strictly from the staged public DES Y6 deep-field catalogs and the training-sky Balrog sheared arms (without touching `test.npz`), then evaluates the exact same smooth functional on both the emulator and the held-out Balrog oracle:

- **Redshift calibration $\sigma_{\Delta z, b} = \sqrt{\sigma_{\mathrm{SV}, b}^2 + \sigma_{\mathrm{SN}, b}^2 + \sigma_{\mathrm{ZPU}, b}^2 + \sigma_{\mathrm{RU}, b}^2}$.**
  1. *Deep-field sample variance ($\sigma_{\mathrm{SV}}$):* Limber matter-shell variance from `theory.shell_cls` over the four DES Y6 deep fields ($[1.38, 1.94, 1.08, 1.48]\;\mathrm{deg}^2$), weighted by the selected $n_b(z)$ to capture how narrower or shifted $n(z)$ profiles change cosmic variance.
  2. *Calibrator shot noise ($\sigma_{\mathrm{SN}}$):* $\sqrt{\mathrm{Var}_b(z) / N_{\mathrm{cal}, b}^{\mathrm{eff}}}$, anchored to the effective number of unique COSMOS deep-field calibrators per bin at fiducial cuts ($[12{,}845, 14{,}627, 17{,}124, 17{,}026]$) and scaled by the selected sample's bin fraction.
  3. *Deep-field zero-point uncertainty ($\sigma_{\mathrm{ZPU}}$):* measured across the 100 Latin-hypercube deep-field SOM realizations (`deep_cell_zp100.npy`) as a smooth quadratic in the bin mean measured $i$ magnitude, giving $[0.0044, 0.0041, 0.0025, 0.0014]$ at fiducial cuts.
  4. *Redshift-catalog systematic uncertainty ($\sigma_{\mathrm{RU}}$):* measured directly by comparing `specz_matched.npz` against `cosmos2020_matched.npz` in seven $i$-magnitude bins ($i_{\mathrm{med}} = 20.80$ to $24.81\;\mathrm{mag}$), combining the photometric-only fraction $f_{\mathrm{phot}}(i)$ (rising from 56.6% below $i = 21.5$ to 99.8% above $i = 24.5$) with inlier median bias, inlier standard error, and catastrophic outlier impact ($|\Delta z| > 0.15$). We smooth the seven knots with a Gaussian kernel ($\sigma = 0.45\;\mathrm{mag}$) and average over the selected sample.
- **Shear calibration $\sigma_{m, b} = \sqrt{\sigma_{m,\mathrm{cal}, b}^2 + \sigma_{m,\mathrm{blend}, b}^2 + \sigma_{m,\mathrm{PSF}, b}^2}$.**
  1. *Metadetect Balrog statistical + sky variance ($\sigma_{m,\mathrm{cal}}$):* we fit a smooth log-quadratic surface $\mathrm{Var}(r_i \mid \mathrm{S/N}, T/T_{\mathrm{PSF}})$ and per-bin total-to-shear error ratios $\kappa_b = [2.28, 2.34, 2.36, 2.55]$ (20-region `nside = 16` sky jackknife combined with paired-arm influence functions) on the training-sky Balrog arms, scaled to the full 41,065,732 DES Y6 Balrog detections with the measured $1/N_{\mathrm{inj}}$ Kish factor.
  2. *Blending residual ($\sigma_{m,\mathrm{blend}}$):* we measure the multiplicative shear difference $|m_{\mathrm{blend}}(\mathrm{S/N}, T/T_{\mathrm{PSF}})|$ between crowded (`blend_flux >= 0.05`) and isolated (`blend_flux < 0.01`) training-sky Balrog injections against real DES Gold neighbors, fit a smooth log-quadratic surface (falling from 8.6% at $10 \le \mathrm{S/N} < 14$ to 1.0% at $\mathrm{S/N} > 70$), and assign a 10% fractional calibration uncertainty ($0.10\,\langle |m_{\mathrm{blend}}| \rangle_b$).
  3. *PSF size residual ($\sigma_{m,\mathrm{PSF}}$):* Paulin-Henriksson scaling $0.002\,\langle T_{\mathrm{PSF}} / T \rangle_b$ for a 0.2% fractional PSF size residual.

![Measured DES Y6 redshift and shear calibration budgets](../figures/selection_optimise_budget.png)
*Measured redshift calibration budget $\sigma_{\Delta z}$ (left) and shear calibration budget $\sigma_m$ (right) across tomographic bins for DES Y6 fiducial cuts, optimized cuts, and optimized per-object weights, alongside their individual measured components at fiducial cuts and DES Y6's published budgets (black diamonds).*

At DES Y6 fiducial cuts (uniform weights), the measured budget yields $\sigma_{\Delta z} = [0.0131, 0.0110, 0.0105, 0.0166]$ and $\sigma_m = [0.0036, 0.0047, 0.0052, 0.0093]$ (or $[0.0114, 0.0099, 0.0096, 0.0160]$ and $[0.0030, 0.0040, 0.0046, 0.0084]$ under DES Y6 `w_grid_20` weights), compared with DES Y6's published calibration budgets of $[0.0121, 0.0088, 0.0089, 0.0246]$ and $[0.0058, 0.0066, 0.0059, 0.0122]$.
Bins 1–3 of $\sigma_{\Delta z}$ track DES Y6 closely (within 0.001–0.002), while bin 4 is smaller ($0.0166$ vs $0.0246$) because public `specz_matched.npz` contains only 34 spectroscopic-COSMOS2020 overlaps at $i > 24.5$ and omits DES Y6's private multi-code photo-$z$ spread (PAUS/EAZY vs LePhare), Balrog zero-point re-injection scatter, and blending-redshift terms.
Similarly, $\sigma_m$ captures the bin-4 jump ($0.0036 \to 0.0093$) but sits ~0.002 below DES Y6's published total because it omits multi-band PSF modeling residuals and image-simulation model-mismatch priors absent from the public Balrog tables.

## Gradient check

We scan `mag_i_max`, `s2n_min`, and `T_ratio_min` around $(23.6\;\mathrm{mag}, 14.0, 0.75)$ on 20,000 training-sky objects and compare the smooth expectation and `jax.grad` slope against 32 independent hard-cut draws (hard Bernoulli detection and hard MDN measurement cuts with common random numbers).

![Gradient check against hard-cut sampled scans](../figures/selection_optimise_grad_check.png)
*Marginalized $\sigma(S_8)$ (top) and its derivative $\mathrm{d}\sigma(S_8)/\mathrm{d}\phi$ (bottom) from exact MDN expectations and `jax.grad` (teal lines) against 32-draw hard-cut samples and their central finite-difference slopes (orange points).*

The exact-expectation curves track the hard-cut means to 0.00001–0.00007 in $\sigma(S_8)$ (0.1%–0.7%).
The relative $L_2$ difference between `jax.grad` and the hard-cut central finite-difference slopes is 1.98% along `s2n_min`, 2.94% along `T_ratio_min`, and 7.82% along `mag_i_max`.
The larger `mag_i_max` residual sits at $i_{\max} = 22.8\text{–}23.0\;\mathrm{mag}$, where cutting into the 20,000-object subset leaves few bin-4 galaxies and individual high-weight objects introduce narrow ($0.03\;\mathrm{mag}$) spikes in the instantaneous derivative that the $0.40\;\mathrm{mag}$ central difference smooths over.

## Optimization path and failure mode

We optimize the three global cuts with L-BFGS-B inside the emulator's valid domain ($i_{\max} \in [21.5, 24.7]\;\mathrm{mag}$, $(\mathrm{S/N})_{\min} \in [10.02, 50.0]$, $(T/T_{\mathrm{PSF}})_{\min} \in [0.505, 2.50]$) from two distant starts: near DES Y6 fiducial $(24.5, 10.5, 0.52)$ and from a conservative bright start $(22.8, 22.0, 1.10)$.
We also optimize a 9-parameter quadratic log-weight $\ln w(u) = \sum_a \alpha_a u_a + \sum_{a \le b} \beta_{ab} u_a u_b$ (with $u = [i - 23, \log_{10}(\mathrm{S/N}/20), \log_{10}(T/T_{\mathrm{PSF}})]$, softly bounded by $6\tanh(\cdot/6)$) over the fiducial base cuts, and we run the global-cut optimization once with fixed priors held at the DES Y6 fiducial values.

![Optimization paths for global cuts, per-object weights, and the fixed-prior failure](../figures/selection_optimise_path.png)
*Honest marginalized $\sigma(S_8)$ along accepted L-BFGS-B steps (left) and the global-cut paths in $(i_{\max}, \mathrm{S/N}_{\min})$ (middle) and $(i_{\max}, (T/T_{\mathrm{PSF}})_{\min})$ (right). Both measured-budget starts converge to $(24.55\text{–}24.60\;\mathrm{mag}, 10.44\text{–}10.46, 0.537\text{–}0.538)$; the fixed-prior run walks past that point to the faint boundary.*

Three findings stand out under the measured calibration budget:

- **DES Y6's fiducial hard cuts sit close to the global-cut optimum.** Both starts converge to the same objective ($\sigma(S_8) = 0.00805$ in 4 evaluations from fiducial and 12 from the bright start, vs $0.00806$ at DES Y6 fiducial) and the same cuts: $(i_{\max}, (\mathrm{S/N})_{\min}, (T/T_{\mathrm{PSF}})_{\min}) = (24.604\;\mathrm{mag}, 10.436, 0.538)$ from fiducial vs $(24.546\;\mathrm{mag}, 10.460, 0.537)$ from the bright start.
  Because the measured redshift systematic curve $\sigma_{\mathrm{RU}}(i)$ climbs steeply only above $i \approx 24.2\;\mathrm{mag}$ (rather than exponentially from $i = 23$), raising a hard $(\mathrm{S/N})_{\min}$ cut discards statistical power in bins 1–3 almost as fast as it reduces bin-4 calibration errors.
  The small upward shift in $(T/T_{\mathrm{PSF}})_{\min}$ from 0.50 to 0.538 reflects the balance between size-selection shear response $R_{\mathrm{sel}}$ and PSF-size / response-variance penalties.
- **Smooth per-object weights deliver the real gain.** In 61 L-BFGS-B evaluations, the 9-parameter weight lowers the training-sky emulator objective to $\sigma(S_8) = 0.00722$ (−10.5% over fiducial uniform weights).
  The learned coefficients ($\alpha = [-0.257, +1.509, +1.289]$, $\beta_{\mathrm{diag}} = [+0.005, -1.315, -1.048]$, off-diagonals $[-0.317, +0.854, -0.114]$) peak near $\mathrm{S/N} \approx 75$ and $T/T_{\mathrm{PSF}} \approx 3.5$: they suppress noisy low-S/N, compact, and faint $i > 23$ galaxies (reducing both shape noise $\sigma_e$ and calibration priors $\sigma_{\Delta z}, \sigma_m$ in every bin) while preserving statistical weight across bins 1–4 rather than discarding galaxies outright.
- **Fixed priors walk to the faint boundary.** Starting from $(23.2, 18.0, 0.90)$, the fixed-prior optimizer crosses the honest minimum ($0.00805$) around step 6–7, then keeps marching to $(24.686\;\mathrm{mag}, 10.030, 0.510)$ — right against the faint, low-S/N, small-size edge — degrading honest $\sigma(S_8)$ back to $0.00806$.

## Oracle closure on held-out Balrog

We apply every selection as an exact hard cut or weight to the 1,400,293 held-out Balrog injections in `test.npz` and compute uncertainties by 20-region delete-one sky jackknife combined in quadrature with paired-arm influence-function errors on $R_\gamma$, $R_{\mathrm{sel}}$, and $R_{\mathrm{total}}$.

| Selection | Emulator $\sigma(S_8)$ | Held-out Balrog $\sigma(S_8)$ | Emulator − Balrog | Gain vs DES fid. (uniform) | Gain vs DES fid. (`w_grid_20`) | Balrog $n_{\mathrm{eff, tot}}$ [arcmin⁻²] |
|---|---:|---:|---:|---:|---:|---:|
| DES Y6 fiducial (uniform) | 0.00809 | $0.00788 \pm 0.00019$ | $+0.00020$ (+2.6%) | baseline | — | $9.68 \pm 0.06$ |
| DES Y6 fiducial (`w_grid_20` inv-var) | — | $0.00737 \pm 0.00013$ | — | −6.5% | baseline | $8.75 \pm 0.06$ |
| Optimized global cuts | 0.00808 | $0.00786 \pm 0.00018$ | $+0.00022$ (+2.8%) | −0.3% | +6.6% | $9.08 \pm 0.06$ |
| Optimized per-object weight | 0.00729 | $0.00712 \pm 0.00010$ | $+0.00017$ (+2.4%) | **−9.6%** | **−3.4%** | $7.11 \pm 0.05$ |
| Fixed-prior failure | 0.00809 | $0.00790 \pm 0.00019$ | $+0.00019$ (+2.4%) | +0.2% | +7.2% | $9.61 \pm 0.06$ |

![Oracle closure against held-out Balrog across bins and selections](../figures/selection_optimise_closure.png)
*Per-bin effective density, mean redshift, shear and selection response ($R_{\mathrm{tot}}$ upper, $R_{\mathrm{sel}}$ lower), and marginalized $\sigma(S_8)$ on held-out Balrog (circles and squares with error bars) against the emulator (crosses, pluses, and diamonds).*

![Learned per-object weight surface and redshift distribution closure](../figures/selection_optimise_weights_nz.png)
*Left: learned per-object weight $\log_{10}(w / w_{\mathrm{med}})$ in $(\mathrm{S/N}, T/T_{\mathrm{PSF}})$ at $i = 23$. Right: per-bin redshift distributions $n(z)$ at the optimized global cuts on held-out Balrog (solid) and from the emulator (dashed).*

Per-bin diagnostics show what closed and what explains the remaining 2.4%–2.8% conservative offset in $\sigma(S_8)$:

- **Density, shape noise, calibration priors, and $n(z)$ close across all four bins.** Total $n_{\mathrm{eff}}$ agrees to −0.5% at fiducial, −0.1% at the optimized cuts, and −0.8% at the optimized weight.
  Shape noise $\sigma_e$ agrees to 0.0001–0.0026 on cuts and tracks the real drop from 0.244 to $0.201 / 0.222 / 0.207 / 0.258$ under the learned weight (emulator $0.201 / 0.223 / 0.209 / 0.246$).
  Mean redshifts $\langle z \rangle$ agree within 0.0003–0.0092 across all selections and bins (total variation distance 1.4%–7.2% on full $n(z)$ including COSMOS large-scale-structure peaks), and the measured calibration priors $\sigma_{\Delta z}$ and $\sigma_m$ match between emulator and oracle to 0.0000–0.0003 in every bin.
- **Shear selection response $R_{\mathrm{sel}}$ closes across all four selections, including bin 4.** With the `ShearCoupling` layer, bin-4 $R_{\mathrm{sel}}$ tracks held-out Balrog within $< 0.9\sigma$ everywhere: $0.0358$ vs $0.0379 \pm 0.0351$ at fiducial (−0.06σ), $0.0486$ vs $0.0630 \pm 0.0340$ at optimized cuts (−0.42σ), $0.0872$ vs $0.1120 \pm 0.0280$ at the optimized weight (−0.89σ), and $0.0380$ vs $0.0331 \pm 0.0345$ at fixed-prior failure (+0.14σ).
  At the optimized weight, bins 1–3 $R_{\mathrm{sel}}$ also agree within 0.16σ–1.67σ ($[0.0025, 0.0447, 0.0557]$ vs $[0.0155, 0.0525, 0.0577]$).
- **Metadetect paired-arm dropout accounts for the remaining bin-4 $R_\gamma$ offset.** On the full $1/N_{\mathrm{inj}}$-weighted held-out Balrog detection table (`validation/validate_transfer.py check`), the refitted `response` layer matches the observed mean $R_\gamma$ to 0.00002 ($0.74682$ vs $0.74684 \pm 0.00276$) and matches the COSMOS redshift-matched subset to 0.001–0.006 in every true $i$-magnitude bin below $i = 24$.
  In oracle closure, bins 1–3 $R_\gamma$ agree within 0.0002–0.0125 (0.0002–0.0029 at the optimized weight), while bin-4 $R_\gamma$ sits lower by −0.0316 to −0.0414 ($0.6985$ vs $0.7301 \pm 0.0138$ at the optimized weight, $0.6338$ vs $0.6752 \pm 0.0170$ at fiducial).
  Diagnostics on `oracle_test.npz` trace most of this gap (+0.024 in bin 4) to metadetect's paired-arm selection definition: 16.8% of `noshear`-detected bin-4 galaxies drop out of one sheared arm (`1p` or `1m`, with dropouts averaging true $i = 23.52$ vs $23.07$ for pairs), which weights the oracle's paired-arm $R_\gamma$ toward brighter galaxies with higher response while shifting the complementary dropout effect into $R_{\mathrm{sel}}$.
  At fiducial cuts, the resulting bin-4 $R_{\mathrm{total}}$ offset ($0.6696$ vs $0.7131 \pm 0.0393$) is −1.11σ, and bins 1–3 $R_{\mathrm{total}}$ agree within 0.0001–0.0067; across all selections, the residual bin-4 $R_{\mathrm{total}}$ shortfall accounts for the conservative $+0.00017$ to $+0.00022$ (+2.4%–2.8%) offset in emulator $\sigma(S_8)$.
- **Magnification slopes move with the selection.** Along the held-out sky, the emulator returns $\mathrm{d}\ln N / \mathrm{d}\kappa = [1.10, 1.51, 1.58, 2.58]$ at fiducial cuts, rising to $[1.14, 1.56, 1.65, 2.70]$ at the optimized cuts and $[1.04, 1.84, 2.29, 3.32]$ under the optimized weight.

## Limitations and assumptions

- **Public-catalog completeness in the calibration budget.** Because our measured budget relies solely on public DES Y6 catalogs, bin-4 $\sigma_{\Delta z}$ ($0.0166$ vs DES Y6's $0.0246$) and $\sigma_m$ ($0.0093$ vs $0.0122$) omit private multi-code photo-$z$ scatter, Balrog zero-point re-injection variance, blending-redshift terms, and image-simulation model-mismatch priors.
  Adding a steeper faint-end redshift systematic term moves the optimal global $(\mathrm{S/N})_{\min}$ cut upward; the optimization pipeline handles any differentiable budget identically.
- **Deep-field redshifts.** True redshifts come from public spectra and COSMOS2020 `z_best` in a single 1.38 deg² deep field, so the $n(z)$ curves retain COSMOS large-scale-structure spikes and omit photometric-redshift PDF tails.
- **Sheared-arm flux approximation in oracle closure.** The staged DES Y6 sheared arms (`fiducial_arm_{1p,1m,2p,2m}`) store `g`, `s2n`, and `T_ratio` without per-arm fluxes, so oracle closure evaluates the `mag_i` threshold and weight term using noshear `meas_mag_i` (falling back to true `mag_i` for the ~4% of arm detections absent from noshear) while applying `s2n` and `T_ratio` per arm.
- **Fixed tomographic bins and single emulator.** Wide-SOM bin probabilities are held fixed across cuts, and we do not train a multi-region emulator ensemble to penalize emulator epistemic variance directly during optimization.
  In addition, `per_object_weight` stops at L-BFGS-B line-search precision (`61` evaluations, `ABNORMAL` line-search termination) after $\sigma(S_8)$ has already flattened to 5 significant digits ($0.00722$).

## Reproduce these numbers

Refit the $1/N_{\mathrm{inj}}$-weighted `response` and `ShearCoupling` layers on Narval (GPU), then run the full budget calibration, gradient check, optimization, oracle closure, and plotting pipeline (CPU):

```bash
sbatch --account=def-mjhudson_gpu --gpus=a100:1 --cpus-per-task=8 --mem=64G --time=00:25:00 \
  --export=ALL,MODULES="python/3.12.4 cuda/12.6 arrow",VENV=/scratch/cdaley/fwdmodel-render-gpu-venv \
  validation/slurm/run.sh python validation/validate_transfer.py fit-response --steps 40000

sbatch --account=def-waerbeke_cpu --cpus-per-task=16 --mem=64G --time=02:00:00 \
  --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
  validation/slurm/run.sh python validation/validate_selection_optimise.py all
```

Numerical outputs are stored in `validation/results/selection_optimisation.json`, and toy-size shape, `ShearCoupling`, and gradient tests run via `pytest --jaxtyping-packages=narcissus.observe,beartype.beartype tests/test_selection_optimise.py tests/test_transfer.py tests/test_selection.py`.
