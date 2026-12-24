# Selection optimization through an emulated detector

You can optimize a weak-lensing sample selection by gradient descent through Narcissus's learned detection-and-measurement emulator, and the gains survive a hard-cut closure check against the held-out Dark Energy Survey Year 6 (DES Y6) Balrog injection catalog.
Replacing DES Y6's uniform weights with a smooth 9-parameter per-object weight $w(i, \mathrm{S/N}, T/T_{\mathrm{PSF}})$ lowers the marginalized cosmic-shear error $\sigma(S_8)$ on held-out injections from $0.00789 \pm 0.00019$ to $0.00716 \pm 0.00010$, a gain of $9.2 \pm 1.0\%$.
Over DES Y6's own inverse-variance weights ($0.00737 \pm 0.00013$), the gain is $2.9 \pm 0.4\%$.
DES Y6's hard cuts ($i < 24.7$, $\mathrm{S/N} > 10$, $T/T_{\mathrm{PSF}} > 0.5$) are as good as the best global cuts, which change $\sigma(S_8)$ by $-0.3 \pm 1.3\%$.
The emulator predicts $\sigma(S_8)$ within 0.2% for every set of cuts and within 1.0% (0.7σ) for the weight.
The calibration budget behind these errors comes from public DES Y6 deep-field redshift catalogs and training-sky Balrog sheared arms.

## Setup

We evaluate the fitted DES Y6 transfer emulator `des_y6_metadetect.npz` ([`transfer`](../tools/transfer.md)) through [`narcissus.observe.selection.selected_sample`](../tools/selection.md) and feed its outputs into a 15-parameter cosmic-shear Fisher forecast built with [`narcissus.cosmology.spectra.angular_cls`](../tools/spectra.md).

- **Emulator, shear response, and shear coupling.** `des_y6_metadetect.npz` models detection probability, a 16-component full-covariance mixture density network (MDN) over 10 measured quantities (`dmag_{g,r,i,z}`, `log_flux_err_{g,r,i,z}`, `log_s2n`, `log_T_ratio`), spin-2 shapes, a $1/N_{\mathrm{inj}}$-weighted per-object shear response layer `response`, and a `ShearCoupling` layer (`transfer.fit_shear_coupling`) trained on pairs of sheared arms (`1p`, `1m`, `2p`, `2m`) for 2 million training-sky detections.
  The shape and response layers take the measured $i$ magnitude, $\mathrm{S/N}$, and $T/T_{\mathrm{PSF}}$ as inputs beside the true properties, so a cut or weight on those quantities also selects on shape.
  `selection.selected_sample` integrates cuts and smooth per-object weights over the 3D marginal MDN for $(i, \mathrm{S/N}, T/T_{\mathrm{PSF}})$, so every cut is exact in expectation without sigmoid edge-width bias.
  Shear acts on the sample only by moving each galaxy's measured magnitude, $\mathrm{S/N}$, and size along its measured ellipticity: per unit $e \cdot \gamma$, $\ln(T/T_{\mathrm{PSF}})$ moves by 2.81, $\ln(\mathrm{S/N})$ by −0.45, and the $i$ magnitude by +0.73; the measured averages are $2.81 \pm 0.03$, $-0.449 \pm 0.004$, and $+0.729 \pm 0.007$.
  The coupling layer predicts this shift from five inputs: true $i$ magnitude, true size, and the three measured quantities. With all 33 inputs, two training seeds disagree by 0.3 in the magnitude shift at $i > 23.5$; with five, by 0.003.
  The selection response $R_{\mathrm{sel}}$ is the flux of shape variance that this motion carries across each cut, plus the slope of the weight inside the cuts.
  The magnification slope $\mathrm{d}\ln N / \mathrm{d}\kappa$ comes from a forward-mode derivative (`jax.jvp`) through the lensed true properties.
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

The exact-expectation curves track the hard-cut means within 0.00007 in $\sigma(S_8)$ (0.6%).
The relative $L_2$ difference between `jax.grad` and the hard-cut central finite-difference slopes is 2.6% along `s2n_min`, 1.6% along `T_ratio_min`, and 7.4% along `mag_i_max`.
The larger `mag_i_max` residual sits at $i_{\max} = 22.8\text{–}23.0\;\mathrm{mag}$, where cutting into the 20,000-object subset leaves few bin-4 galaxies and individual high-weight objects introduce narrow ($0.03\;\mathrm{mag}$) spikes in the instantaneous derivative that the $0.40\;\mathrm{mag}$ central difference smooths over.

## Optimization path

We optimize the three global cuts with L-BFGS-B inside the emulator's valid domain ($i_{\max} \in [21.5, 24.7]\;\mathrm{mag}$, $(\mathrm{S/N})_{\min} \in [10.02, 50.0]$, $(T/T_{\mathrm{PSF}})_{\min} \in [0.505, 2.50]$) from two distant starts: near DES Y6 fiducial $(24.5, 10.5, 0.52)$ and from a conservative bright start $(22.8, 22.0, 1.10)$.
We also optimize a 9-parameter quadratic log-weight $\ln w(u) = \sum_a \alpha_a u_a + \sum_{a \le b} \beta_{ab} u_a u_b$ (with $u = [i - 23, \log_{10}(\mathrm{S/N}/20), \log_{10}(T/T_{\mathrm{PSF}})]$, softly bounded by $6\tanh(\cdot/6)$) over the fiducial base cuts, and we run the global-cut optimization once with fixed priors held at the DES Y6 fiducial values.

![Optimization paths for global cuts, per-object weights, and fixed priors](../figures/selection_optimise_path.png)
*Honest marginalized $\sigma(S_8)$ along accepted L-BFGS-B steps (left) and the global-cut paths in $(i_{\max}, \mathrm{S/N}_{\min})$ (middle) and $(i_{\max}, (T/T_{\mathrm{PSF}})_{\min})$ (right). Both measured-budget starts converge to $(24.65\;\mathrm{mag}, 11.0, 0.505)$; the fixed-prior run ends at DES Y6's own limits.*

Three findings stand out under the measured calibration budget:

- **DES Y6's hard cuts are already optimal.** Both starts converge to the same objective ($\sigma(S_8) = 0.00784$, in 10 evaluations from fiducial and 15 from the bright start, against 0.00786 at DES Y6 fiducial) and nearly the same cuts: $(i_{\max}, (\mathrm{S/N})_{\min}, (T/T_{\mathrm{PSF}})_{\min}) = (24.66\;\mathrm{mag}, 10.99, 0.505)$ and $(24.64, 11.01, 0.505)$.
  The size cut stays at its lower bound and the magnitude limit at the faint end; the $\mathrm{S/N}$ cut rises by 1, for a gain of 0.2%.
- **A smooth per-object weight delivers the gain.** In 52 L-BFGS-B evaluations, the 9-parameter weight lowers the training-sky emulator objective to $\sigma(S_8) = 0.00718$ (−8.6% over fiducial uniform weights).
  The learned coefficients are $\alpha = [-0.111, +1.982, +0.306]$, $\beta_{\mathrm{diag}} = [-0.035, -1.506, -0.268]$, and off-diagonals $[-0.406, +0.470, -0.128]$.
  The weight rises with $\mathrm{S/N}$ up to about 100 and depends little on magnitude. It lowers shape noise $\sigma_e$ and the calibration priors $\sigma_{\Delta z}, \sigma_m$ in every bin, without discarding galaxies outright.
- **Fixed priors cost nothing here.** With the nuisance priors held at their DES Y6 values, the optimizer ends at $(24.68\;\mathrm{mag}, 10.06, 0.505)$ with honest $\sigma(S_8) = 0.00786$ instead of 0.00784.

**The magnitude has to move under shear.** Shear makes a galaxy aligned with it larger and fainter (+0.73 mag per unit $e \cdot \gamma$), so a weight that falls with magnitude suppresses galaxies aligned with the shear, favors those across it, and cancels part of the signal.
If you hold the magnitude fixed in the emulator, the optimizer learns a weight that falls steeply with magnitude ($\alpha_i = -1.08$).
Scored on held-out Balrog, that weight gains only $1.3 \pm 0.5\%$ over DES Y6's weights: its total response is about 0.01 lower in every bin, and its $\sigma(S_8)$ is $1.7 \pm 0.2\%$ larger, than those of the weight above.

## Oracle closure on held-out Balrog

We apply every selection as an exact hard cut or weight to the 1,400,293 held-out Balrog injections in `test.npz` and compute uncertainties with a 20-region delete-one sky jackknife.
All selections see the same sky, so we jackknife the ratio of two $\sigma(S_8)$ values to get the error on a gain; it is smaller than the errors on the values suggest.
Every cut and weight on a sheared arm uses that arm's own magnitude, $\mathrm{S/N}$, and size.

| Selection | Emulator $\sigma(S_8)$ | Held-out Balrog $\sigma(S_8)$ | Emulator − Balrog | Gain vs DES fid. (uniform) | Gain vs DES fid. (`w_grid_20`) | Balrog $n_{\mathrm{eff, tot}}$ [arcmin⁻²] |
|---|---:|---:|---:|---:|---:|---:|
| DES Y6 fiducial (uniform) | 0.00787 | $0.00789 \pm 0.00019$ | $-0.00001$ (−0.2%) | baseline | — | $9.69 \pm 0.06$ |
| DES Y6 fiducial (`w_grid_20` inv-var) | — | $0.00737 \pm 0.00013$ | — | $-6.5 \pm 0.7\%$ | baseline | $8.75 \pm 0.05$ |
| Optimized global cuts | 0.00787 | $0.00787 \pm 0.00014$ | $0.00000$ (0.0%) | $-0.3 \pm 1.3\%$ | $+6.7 \pm 1.2\%$ | $9.29 \pm 0.06$ |
| Optimized per-object weight | 0.00723 | $0.00716 \pm 0.00010$ | $+0.00007$ (+1.0%) | **$-9.2 \pm 1.0\%$** | **$-2.9 \pm 0.4\%$** | $7.45 \pm 0.05$ |
| Cuts optimized with fixed priors | 0.00787 | $0.00787 \pm 0.00018$ | $0.00000$ (0.0%) | $-0.2 \pm 0.3\%$ | $+6.7 \pm 0.8\%$ | $9.66 \pm 0.06$ |

A coupling layer trained from a second random seed leads to a weight with the same held-out $\sigma(S_8)$, to 0.03%.

![Oracle closure against held-out Balrog across bins and selections](../figures/selection_optimise_closure.png)
*Per-bin effective density, mean redshift, shear and selection response ($R_{\mathrm{tot}}$ upper, $R_{\mathrm{sel}}$ lower), and marginalized $\sigma(S_8)$ on held-out Balrog (circles and squares with error bars) against the emulator (crosses, pluses, and diamonds).*

![Learned per-object weight surface and redshift distribution closure](../figures/selection_optimise_weights_nz.png)
*Left: learned per-object weight $\log_{10}(w / w_{\mathrm{med}})$ in $(\mathrm{S/N}, T/T_{\mathrm{PSF}})$ at $i = 23$. Right: per-bin redshift distributions $n(z)$ at the optimized global cuts on held-out Balrog (solid) and from the emulator (dashed).*

Per bin, on held-out Balrog:

- **Density, shape noise, calibration priors, and mean redshift.** Total $n_{\mathrm{eff}}$ agrees within 0.5% for every selection.
  Shape noise $\sigma_e$ is between 0.2% low and 1.4% high in every bin, under the weight as under the cuts: the emulator gives $0.210 / 0.225 / 0.205 / 0.242$ under the weight, where Balrog gives $0.209 / 0.224 / 0.202 / 0.242$.
  Mean redshifts agree within 0.006, and $\sigma_{\Delta z}$ and $\sigma_m$ within 0.0002.
- **Total shear response.** $R_{\mathrm{total}}$ agrees within 2.0σ in every bin of every selection; the 2.0σ is 0.011 (1.3%) in bin 2 under the weight.
  The held-out sky is small, so we also compared size cuts on all 20 million training-sky injections with $\mathrm{S/N} > 10.02$, in one bin:

| $T/T_{\mathrm{PSF}}$ above | Balrog $R_{\mathrm{total}}$ | Emulator $R_{\mathrm{total}}$ |
|---:|---:|---:|
| 0.505 | $0.792 \pm 0.003$ | 0.790 |
| 0.530 | $0.800 \pm 0.003$ | 0.798 |
| 0.5554 | $0.809 \pm 0.003$ | 0.810 |
| 0.600 | $0.822 \pm 0.003$ | 0.830 |
| 0.700 | $0.854 \pm 0.004$ | 0.865 |
| 0.900 | $0.919 \pm 0.005$ | 0.919 |

  In the four tomographic bins, at DES Y6's limits, the emulator agrees within 1% with all 38 million public pairs of the training sky:

| $R_{\mathrm{total}}$ at DES Y6's limits | Bin 1 | Bin 2 | Bin 3 | Bin 4 |
|---|---:|---:|---:|---:|
| Balrog, training sky, 38 million pairs | $0.854 \pm 0.002$ | $0.835 \pm 0.003$ | $0.804 \pm 0.003$ | $0.679 \pm 0.004$ |
| Balrog, held-out sky, 11 million pairs | $0.850 \pm 0.004$ | $0.813 \pm 0.006$ | $0.802 \pm 0.005$ | $0.669 \pm 0.006$ |
| Emulator | 0.852 | 0.827 | 0.806 | 0.680 |

  This table covers every deep-field galaxy; the closure above covers those with a redshift, which respond more strongly.
- **The split into $R_\gamma$ and $R_{\mathrm{sel}}$ depends on which galaxies you average.** Metadetect averages $R_\gamma$ over galaxies that pass the selection in both sheared arms; the emulator averages over those that pass in the unsheared image.
  A noisy galaxy near a limit responds weakly and often passes in only one arm, so metadetect's average leaves it out and its $R_\gamma$ is higher.
  In bin 4 the emulator's response layer gives 0.627 over galaxies that pass unsheared and 0.653 over galaxies that pass in both arms, where the training sky's pairs give $0.649 \pm 0.002$.
  What $R_\gamma$ leaves out, $R_{\mathrm{sel}}$ contains, so the total doesn't depend on the choice.
  At fiducial cuts on the held-out sky, the emulator's $R_\gamma$ is 0.005 to 0.04 lower than Balrog's and its $R_{\mathrm{sel}}$ is 0.02 to 0.03 higher.
- **Next to DES Y6's own limits, pairs of arms are incomplete.** A galaxy near $T/T_{\mathrm{PSF}} = 0.5$ appears in both arms only if it stayed above 0.5 in both, so the pairs that remain understate how far shear moves its size.
  We fit the coupling layer 30% above the limits, where 98% of galaxies are in both arms, and keep it constant below.
- **A weight can run away where no galaxy is.** The weight has the form $\exp(6 \tanh(q/6))$ and can reach 400. An emulator whose shapes ignore the measured quantities doesn't charge for that, and its optimized weight reached about 300 on objects that the mixture draws outside the range of real galaxies. With shape given the measured quantities, the optimizer avoids that corner.

## Limitations and assumptions

- **Public-catalog completeness in the calibration budget.** Because our measured budget relies solely on public DES Y6 catalogs, bin-4 $\sigma_{\Delta z}$ ($0.0166$ vs DES Y6's $0.0246$) and $\sigma_m$ ($0.0093$ vs $0.0122$) omit private multi-code photo-$z$ scatter, Balrog zero-point re-injection variance, blending-redshift terms, and image-simulation model-mismatch priors.
  Adding a steeper faint-end redshift systematic term moves the optimal global $(\mathrm{S/N})_{\min}$ cut upward; the optimization pipeline handles any differentiable budget identically.
- **Deep-field redshifts.** True redshifts come from public spectra and COSMOS2020 `z_best` in a single 1.38 deg² deep field, so the $n(z)$ curves retain COSMOS large-scale-structure spikes and omit photometric-redshift PDF tails.
- **Fixed tomographic bins and single emulator.** Wide-SOM bin probabilities are held fixed across cuts, and we do not train a multi-region emulator ensemble to penalize emulator epistemic variance directly during optimization.

## Reproduce these numbers

The inputs are public. `stage_transfer.py` and `stage_data.py` in `validation/staging/desy6/` build the tables under `$SCRATCH` on any cluster with internet access; we ran the final optimization and closure on Fir, on a 10 GB slice of an H100 GPU, in 25 minutes.

Fit the emulator on Narval (GPU, about 10 minutes), then run the budget calibration, gradient check, optimization, oracle closure, and plots (about 30 minutes on one A100 GPU for the optimization, closure, and gradient check):

```bash
sbatch --account=def-mjhudson_gpu --gpus=a100:1 --cpus-per-task=8 --mem=64G --time=00:25:00 \
  --export=ALL,MODULES="python/3.12.4 cuda/12.6 arrow",VENV=/scratch/cdaley/fwdmodel-render-gpu-venv \
  validation/slurm/run.sh python validation/validate_transfer.py fit --steps 40000

sbatch --account=def-waerbeke_cpu --cpus-per-task=16 --mem=64G --time=02:00:00 \
  --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
  validation/slurm/run.sh python validation/validate_selection_optimise.py all
```

Numerical outputs are stored in `validation/results/selection_optimisation.json`, and toy-size shape, `ShearCoupling`, and gradient tests run via `pytest --jaxtyping-packages=narcissus.observe,beartype.beartype tests/test_selection_optimise.py tests/test_transfer.py tests/test_selection.py`.
