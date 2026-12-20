# Track A: Real-Pipeline Weights, Estimators, and Blend Cuts

Evaluates six rungs of shear weights, continuous score estimators, emulator-optimised weights, and blend classifiers on real ShapePipe `v2.1.0-rc.2` outputs (`dark_rc2` 400-tile image simulations and `balrog_combined40` 40-tile real-sky injections), scored through the frozen referee (`validation/real_pipeline/scorer.py`).

## Deployable Winner (`deploy.py`)

`ContinuousScoreEstimator` implements the winning Rung 5 continuous conditional radial score estimator $\psi(\mathbf{e}, \mathbf{x}) = \mathbf{e}\,W(|\mathbf{e}|, \mathbf{x})$ in pure NumPy (zero JAX, scikit-learn, or simulation-truth dependencies), loading frozen weights from `models/`:

```python
from validation.real_pipeline.track_a.deploy import (
    ContinuousScoreEstimator,
    make_deployable_score_candidate,
)

# 7 per-branch ngmix spin-0 columns (+2.87% shear info over 12-cell e_score on dark-rc2 test, +3.57% on Balrog)
est = ContinuousScoreEstimator.load("ngmix_branch")
w, e_hat = est(branch_obs)

# 2 columns (S/N and T/T_PSF — identical inputs to e_score; +2.51% over e_score on dark-rc2 test, +2.74% on Balrog)
est_2d = ContinuousScoreEstimator.load("snr_size")
cand = make_deployable_score_candidate("ngmix_branch")
```

## One-Command Reproduction

From the repository root, reproduce the full frozen scorecard (30 candidates across `dark_rc2` test blocks with both 5-block and 100-tile jackknife, plus `balrog_combined40`) and regenerate the three summary figures:

```bash
# Score the full frozen validation split (safe to run repeatedly)
PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-project --python 3.12 \
  --with numpy --with scipy --with pyarrow --with scikit-learn \
  python3 -m validation.real_pipeline.track_a.validate_and_score --mode val

# Reproduce the frozen test + Balrog scorecard (appends to test ledger; already frozen in results_track_a.json)
PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-project --python 3.12 \
  --with numpy --with scipy --with pyarrow --with scikit-learn \
  python3 -m validation.real_pipeline.track_a.validate_and_score --mode test

# Regenerate the three figures from results_track_a.json
PYTHONPATH=. OMP_NUM_THREADS=1 uv run --no-project --python 3.12 \
  --with numpy --with scipy --with pyarrow --with matplotlib \
  python3 -m validation.real_pipeline.track_a.make_figures
```

Training scripts for all rungs live in this directory (`plugin_weights.py`, `blend_study.py`, `direct_weights.py`, `score_estimator.py`, `emulator_weights.py`, `prepare_gpu_data.py`, `train_gpu_bundle.py`, `run_2d_emu_check.py`).

## Integrating Continuous `e_score` into `CosmoStat/sp_validation`

`sp_validation` (PR #563) implements `e_score` as a per-cell piecewise-linear radial score function $\psi(\mathbf{e}, c) = \mathbf{e}\,W_c(|\mathbf{e}|)$ on 12 discrete `(S/N, T/T_PSF)` cells, evaluated per metacalibration branch (`noshear`, `1p`, `1m`, `2p`, `2m`) with the standard isotropic scalar-trace response $R_{\mathrm{tot}} = R_{\mathrm{shear}} + R_{\mathrm{sel}}$.

Adding the winning Rung 5 continuous conditional radial score estimator beside `e_score` in `CosmoStat/sp_validation` requires four small changes:

1. **Replace the 12-cell table lookup with a 2-layer SiLU MLP (`~12 KB` `.npz`):** evaluate the exact same 13 `ESCORE_KNOTS` piecewise-linear hat-basis coefficients $\mathbf{a}(\mathbf{x}) \in \mathbb{R}^{13}$ continuously as a function of standardized branch observables $\mathbf{x}$ instead of indexing `cell_id(S/N, size)`.
2. **Choose the feature tier (`snr_size` or `ngmix_branch`):**
   - `snr_size` uses only `(log10(S/N), log10(T/T_PSF))` — zero new catalogue columns beyond `e_score` — and captures 87% of the information gain (`+2.51%` over `e_score` on `dark_rc2` test, `+2.74%` on Balrog).
   - `ngmix_branch` adds 5 spin-0 per-branch ngmix columns (`log10(g_err_iso)`, `log10(T_err/T)`, `log10(FLUX)`, `log10(T_PSF)`, `g_cov_asym`) for `+2.87%` on `dark_rc2` test (`+3.57%` on Balrog). Never pass static `noshear`-only SExtractor columns into a per-branch weight or score function.
3. **Keep the metacalibration response contract unchanged:** evaluate $\psi(\mathbf{e}_b, \mathbf{x}_b)$ separately on each branch $b \in \{\text{noshear}, 1p, 1m, 2p, 2m\}$ with unit scalar weight $w_b = 1$ on selected galaxies, compute $R_{\mathrm{shear}} = \frac{1}{2}\mathrm{Tr}[\partial \psi / \partial \gamma]$ and $R_{\mathrm{sel}}$ identically to `e_score`, and normalize by a single frozen scalar `r_norm` so $R_{\mathrm{tot}} \approx 1$.
4. **Refit on production training sims when ShapePipe versions change:** `score_estimator.py` fits the 2-layer MLP directly through the exact metacalibration estimator on held-out sheared arms in under one minute on a single GPU (with pure-NumPy inference at deployment time and zero new runtime dependencies in `sp_validation`).
