# Closed-loop 5-stage ShapePipe transfer-function emulator

You can emulate the full five-stage self-contained UNIONS ShapePipe pipeline—chromatic PSF modeling, Option A PSF-aware detection, six-band `u,g,r,i,z,z2` JAX Tractor photometry, native `frostz` photo-$z$ and chromatic moments, and chromatic/star-split `ngmix_jax` shapes—inside [`narcissus.observe`](../tools/observe.md) and [`narcissus.redshift.frostz`](../tools/frostz.md) while keeping both six UNIONS systematics and their active mitigations jointly differentiable.
On a single NVIDIA H100 GPU, the five-stage emulator evaluates 39.7–43.1 million galaxies per second (0.42–0.45 ms per 18,000-galaxy tile, a 552,000×–598,000× speedup over the six-band pixel oracle).

## Architecture and closed-loop conditioning

We extend `observe.transfer`, `observe.emulated`, `observe.selection`, `observe.closure`, and `redshift.frostz` without adding separate emulator abstractions:

- **Two-regime crowding and six systematic-mitigation pairs.** `transfer.crowding_features` separates bright close blends (`r_near`, `blend_prox`, `log_f_near`, `n_blend_true`) from faint undetected real-sky background surface brightness (`faint_bg_sb`).
  All five neural layers (`Detection`, 24-output `Measurement` MDN, regularized spin-2 `Shapes`, paired-arm `ShearResponse`, and `ShearCoupling`) condition on 38 inputs, including eight differentiable mitigation knobs (`mit_chromatic_psf`, `mit_star_split`, `counter_psf_strength`, `mit_matched_snr`, `mit_fixnoise`, `mit_homog_psf`, `mit_matched_psf`, `mit_tractor_sky`).
- **Compositional `frostz` pass-through and arbitrary-dimension selection expectations.** `emulated.observe` passes emulated six-band Tractor fluxes directly through native `frostz` (`cond["frostz"]`) to return differentiable photo-$z$ summaries and posterior chromatic moments `(b_ln, V_DCR)` at $\lambda_{\mathrm{ref}} = 644.20\;\mathrm{nm}$.
  For $D > 3$ observables, `transfer.measurement_expectation` switches to component-exact antithetic Halton quasi-Monte Carlo Genz–Cholesky integration, while `selection.selected_sample` supports dynamic `bin_prob_fn` for joint shear-through-flux tomographic selection response and exposes per-bin PSF leakage `alpha_psf` and `alpha_psf_rms`.

## Held-out closure on real pixel simulations and closed-loop benchmark

We validate the same emulator code on two distinct datasets with strict held-out tile splits and separate provenance:

1. **Six-band pixel simulation (`pillar4_pixel_oracle`, 45 tiles).** Forty synthetic six-band pixel tiles (32 train, 8 held-out) plus five real-sky UNIONS tile `187.257` matched/mismatched-PSF Balrog patches (3 train, 2 held-out), totaling 69,350 galaxies across 35 training tiles and 10 held-out tiles (`tomo_bin_edges = [0.10, 0.40, 0.65, 0.90, 1.20]`).
2. **Hand-written six-pair formula benchmark (`calibrated_6band_closed_loop_benchmark`, 40 tiles).** `_simulate_tile_from_truth` in `validation/validate_shapepipe_emulator.py` generates it from closed-form expressions with no images, and sets the counter-stretch leakage to cross zero near 0.60. It tests the emulator and optimizer, and forecasts nothing for UNIONS. Thirty-two training tiles (192,000 galaxies) spanning continuous and corner knob configurations, eight held-out tiles (48,000 galaxies), twelve held-out counterfactual mitigation sweeps, and an exact blind counterfactual evaluation bundle (`tomo_bin_edges = [0.10, 0.40, 0.70, 1.00, 1.50]`).

| Metric (held-out tiles; uncertainties are oracle $1\sigma$ errors, pulls use matched-object difference errors) | Pixel simulation (45 tiles, 10 held-out) | Formula benchmark (40 tiles, 8 held-out) |
|---|---:|---:|
| Detection AUC / ECE | 0.9214 / 0.0268 | 0.9259 / 0.0052 |
| All WL $m \times 10^3$ (oracle vs emulator, pull) | $-129.1 \pm 23.6$ vs $-127.8$ ($+0.05\sigma$) | $-85.9 \pm 1.5$ vs $-91.4$ ($-2.27\sigma$) |
| Close blends $r_{\mathrm{near}} < 1.5''$ $m \times 10^3$ | $-281.7 \pm 44.2$ vs $-239.4$ ($+0.88\sigma$) | $-346.1 \pm 3.8$ vs $-327.2$ ($+2.13\sigma$) |
| Isolated bright resolved $m \times 10^3$ | $-53.6 \pm 24.0$ vs $-19.1$ ($+1.16\sigma$) | $-74.9 \pm 0.5$ vs $-76.3$ ($-1.21\sigma$) |
| Isolated faint compact $m \times 10^3$ | $-908.3 \pm 322.9$ vs $-501.0$ ($+1.19\sigma$) | $-41.1 \pm 15.9$ vs $-55.3$ ($-0.46\sigma$) |
| 4-bin tomographic $m(z)$ RMS / max pull | $84.5 \times 10^{-3}$ / $1.61\sigma$ | $6.85 \times 10^{-3}$ / $2.37\sigma$ |
| Compositional `frostz` pass-through $\sigma_{\mathrm{NMAD}}$ (Bin 3) | 0.1536 vs oracle 0.1445 (MDN: 0.1851) | 0.0342 vs oracle 0.0283 (MDN: 0.1026) |
| H100 throughput / speedup vs pixel oracle | 43.1M obj/s (598,275×) | 39.7M obj/s (552,011×) |

On the two held-out real-sky UNIONS `187.257` patches, the emulator closes matched-PSF `p2_matched` within $+0.60\sigma$ ($m = -70.6 \pm 44.2$ vs $-36.3 \times 10^{-3}$) and mismatched-PSF `p3_mismatched` within $-0.44\sigma$ ($m = -75.3 \pm 76.8$ vs $-114.4 \times 10^{-3}$).
Passing emulated six-band Tractor fluxes through native `frostz` reduces photo-$z$ $\sigma_{\mathrm{NMAD}}$ error by 3×–16× relative to direct MDN regression across all four benchmark bins, and improves the two higher-redshift real pixel bins (Bin 3: 0.1536 vs MDN 0.1851; Bin 4: 0.1661 vs MDN 0.2355) while showing higher scatter in the lowest real-pixel bin (Bin 1: 0.1946 vs MDN 0.1434 vs oracle 0.0690).

![Held-out 5-stage and 3-regime Balrog closure on the real 45-tile pixel oracle](../figures/pillar4/shapepipe_emulator_closure.png)
*Held-out closure on 10 unseen six-band pixel-oracle tiles (including two real-sky UNIONS `187.257` patches): Option A detection completeness, six-band Tractor colours, four-bin tomographic $m(z)$, and real-sky Balrog crowding regimes.*

## Closed-loop mitigation sweeps, sample efficiency, and differentiable co-optimization

Training across tile budgets $N \in \{2, 5, 10, 20, 32\}$ on the 6,000-galaxy/tile benchmark shows that active stratification in seeing $\times$ crowding $\times$ faint background cuts held-out $m(z)$ RMS by 3.2× at $N = 2$ tiles ($41.5 \times 10^{-3}$ vs $131.4 \times 10^{-3}$ random) and maintains an advantage at $N = 5$ ($21.4 \times 10^{-3}$ vs $24.5 \times 10^{-3}$).
Random tile sampling reaches $6.21 \times 10^{-3}$ by $N = 20$ tiles and projects ~113 tiles at 6,000 galaxies/tile (~38–60 tiles at full 18,000-galaxy/tile UNIONS Balrog density) to cross the $2 \times 10^{-3}$ UNIONS v3 target, whereas the lower-density real pixel tiles (~750 detected galaxies/tile) require $N \ge 20$ training tiles (~14,000 detected galaxies) to stabilize the 24-output full-covariance MDN across all four tomographic bins.

![Closed-loop mitigation trade-offs for counter-stretch and SKYSIG-gated sky refit](../figures/shapepipe_emulator_mitigation_loops.png)
*Held-out counterfactual sweeps on the 6-pair benchmark: Option A `counter_psf_strength` zero-crossing (left) and `SKYSIG`-gated Tractor sky refit trade-off between stray-light bias and clean $i$-band scatter (right).*

![Sample-efficiency curve for Balrog pixel-oracle tile budgets](../figures/shapepipe_emulator_sample_efficiency.png)
*Held-out 4-bin tomographic $m(z)$ RMS across training budgets $N = 2\text{–}32$ tiles for random versus active stratified selection on the 6,000-galaxy/tile benchmark.*

Joint `jax.grad` optimization over all eight mitigation knobs plus either five smooth Stage 2–5 cuts or 16-parameter continuous weights against a 15-parameter UNIONS 4-bin cosmic-shear Fisher $\sigma(S_8)$ objective (with selection-dependent Balrog $m$, photo-$z$, and PSF-leakage budgets) drives `mit_chromatic_psf` to 0.98–1.00, `mit_star_split` to 1.00, `mit_fixnoise` to 0.98–0.99, and `mit_tractor_sky` to the interior `0.451–0.477` (`SKYSIG > 5.2–5.5σ`) optimum from all three starts on the closed-loop benchmark.
For Option A `counter_psf_strength`, the over-mitigated cut start lands at 0.594 (matching the Exp3C 0.60 zero-crossing), the cold cut start reaches 0.801, and the 16-parameter continuous weights shift to 0.035 because the learned weights downweight close blends directly.
Scored with the same benchmark formulas (from the cold cut start and the 24-parameter joint weights), co-optimization lowers the benchmark $\sigma(S_8)$ from $0.03484 \pm 0.00169$ (unmitigated) and $0.00849 \pm 0.00049$ (hand-mitigated Stack-5 + Option A) to $0.00731 \pm 0.00027$ with joint cuts ($-13.9\%$ vs hand-mitigated, $-79.0\%$ vs unmitigated, $-23.6\%$ mean $|m(z)|$) and $0.00734 \pm 0.00017$ with 16-parameter weights ($-13.6\%$ vs hand-mitigated, $-21.2\%$ mean $|m(z)|$), outperforming the fixed-prior failure control ($0.00757 \pm 0.00030$).
On the 10 held-out pixel-simulation tiles, re-weighted without re-rendering, the learned 16-parameter weights move mean $|m(z)|$ from $162 \pm 46$ to $77 \pm 36$ ($\times 10^{-3}$), a change of $-85 \pm 50$.
Returning to the `FLUX/FLUX_ERR > 10` cut with nothing learned gives $88 \pm 42$.
$\sigma(S_8)$ does not improve on these tiles: $0.044 \pm 0.057$ hand-set, $0.060 \pm 0.046$ with weights, and $0.087 \pm 0.074$ with cuts.
The weights use the true neighbour distance and blend count, so they can't be evaluated on a real catalogue as written.

![Closed-loop sigma(S8) and |m(z)| co-optimization against blind held-out oracle](../figures/shapepipe_emulator_coopt.png)
*Marginalized $\sigma(S_8)$ (left) and mean tomographic $|m(z)|$ (right) on the 6-pair benchmark: 5-stage emulator (orange) versus the benchmark formulas with delete-one-tile jackknife errors (blue).*

## Reproduce these numbers

Run the benchmark and real pixel-oracle pipelines on an H100 node from the repository root (`PILLAR4_ORACLE_DIR` pointing to the 45-tile Parquet directory):

```bash
python validation/validate_shapepipe_emulator.py all \
  --oracle-dir work/bench_oracle_cl --work-dir work/emu_bench_cl \
  --results-prefix validation/results/shapepipe_emulator_bench \
  --figures-dir docs/figures

python validation/validate_shapepipe_emulator.py fit --oracle-dir "$PILLAR4_ORACLE_DIR" --work-dir work/emu_pillar4
python validation/validate_shapepipe_emulator.py closure --oracle-dir "$PILLAR4_ORACLE_DIR" --work-dir work/emu_pillar4 --results-prefix validation/results/shapepipe_emulator_pillar4
python validation/validate_shapepipe_emulator.py optimise --oracle-dir "$PILLAR4_ORACLE_DIR" --work-dir work/emu_pillar4 --results-prefix validation/results/shapepipe_emulator_pillar4
python validation/validate_shapepipe_emulator.py sample-eff --oracle-dir "$PILLAR4_ORACLE_DIR" --results-prefix validation/results/shapepipe_emulator_pillar4
python validation/validate_shapepipe_emulator.py plot --results-prefix validation/results/shapepipe_emulator_pillar4 --figures-dir docs/figures/pillar4
```

Unit tests for crowding features, $D > 3$ Halton QMC expectations, `float32` extreme-tail finiteness, compositional `frostz` pass-through, `log_density` undetected-row marginalization, dynamic tomographic `selected_sample` gradients, Platt calibration stability, and paired-arm regime closure live in `tests/test_shapepipe_emulator.py`.
