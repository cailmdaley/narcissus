# `inference`: samplers, box transforms, and neural posterior estimation

`narcissus.inference` is an optional extra (`pip install "narcissus[inference]"`) that runs posterior inference on top of any plain `log_density(position) -> scalar` function or simulator.
Core `narcissus` never imports `blackjax`, `nautilus`, `flowjax`, or `optax`.
Three modules cover the three inference regimes:

| Regime | Dimension | Method | Function |
|---|---|---|---|
| Explicit likelihood on summaries | 5 to 50 parameters | No-U-Turn Sampler (NUTS), or Nautilus nested sampling for the Bayesian evidence | `sample(..., method="nuts")` or `"nautilus"` |
| Field level | $10^4$ to $10^7$ latents | Microcanonical Langevin Monte Carlo (MCLMC) | `sample(..., method="mclmc")` |
| Simulation-based | 5 to 50 parameters | Neural posterior estimation (NPE) with a conditional normalizing flow | `fit_posterior`, `coverage` |

`transforms` maps unconstrained real vectors onto bounded boxes with smooth logit bijections and exact log-Jacobians, so you can replace hard prior walls that cause Hamiltonian divergences.
`sample` wraps BlackJAX window-adapted NUTS, BlackJAX tuned MCLMC, and Nautilus behind one call that accepts any JAX pytree (arrays or nested parameter/latent dicts) and returns samples with leading `(chain, draw)` axes plus split-chain $\hat{R}$ and bulk effective sample size (ESS).
`posterior` trains a standardized conditional masked autoregressive flow $q(\theta \mid d)$ with `flowjax` and `optax` and checks its calibration on held-out simulations with marginal rank statistics and highest-posterior-density (HPD) expected coverage.

## Usage

```python
import jax
import jax.numpy as jnp
from narcissus.inference import coverage, fit_posterior, sample, unconstrain

# 1. Explicit likelihood with bounded parameters (NUTS or Nautilus)
bounds = {"omega_m": (0.15, 0.55), "sigma_8": (0.55, 1.15)}
log_p_u, to_params, to_u = unconstrain(log_density, bounds)
u_draws, diag = sample(log_p_u, to_u({"omega_m": 0.3, "sigma_8": 0.8}), jax.random.key(0),
                       method="nuts", num_warmup=400, num_samples=1000, num_chains=4,
                       is_mass_matrix_diagonal=False)
theta_draws = to_params(u_draws)

# 2. Field-level sampling over a recipe dict position (theta and latents)
draws, diag = sample(lambda pos: recipe_log_density(pos["theta"], pos["latents"], data, cond),
                     {"theta": theta0, "latents": z0}, jax.random.key(1),
                     method="mclmc", num_warmup=1000, num_samples=2000, num_chains=2)

# 3. Simulation-based inference from simulated (theta, d) pairs
post = fit_posterior(theta_sim, d_sim, jax.random.key(2))
samples = post.sample(jax.random.key(3), d_obs, sample_shape=(4000,))
cal = coverage(post, theta_test, d_test, jax.random.key(4))
```

Pass `bounds` to `unconstrain` as a dict of `(low, high)` pairs (omitted keys stay unconstrained) or as a `(low, high)` array pair.
For `method="nautilus"`, pass `bounds=` for a uniform box prior, or omit `bounds` to integrate an unconstrained density against a heavy-tailed Cauchy reference prior; read the log evidence from `diag["log_z"]`.

## Validation

Run `OMP_NUM_THREADS=2 pytest tests/test_inference.py` to reproduce these checks (in float64 on CPU):

| Check | Reference | Agreement |
|---|---|---|
| Logit round-trip and log-Jacobian (`transforms`) | `jax.jacfwd` | round-trip error $1.2 \times 10^{-12}$, log-Jacobian error $3.6 \times 10^{-14}$ |
| 5D correlated Gaussian, NUTS (4 chains $\times$ 1000 draws) | analytic mean and covariance | max mean error $0.014\sigma$, max covariance error 0.32, $\max \hat{R} = 1.002$, $\min \text{ESS} = 4771$, 0 divergences |
| 5D correlated Gaussian, MCLMC (4 chains $\times$ 4000 draws) | analytic mean and covariance | max mean error $0.025\sigma$, max covariance error 0.10, $\max \hat{R} = 1.001$, $\min \text{ESS} = 3429$ |
| 5D correlated Gaussian, Nautilus ($n_{\rm live} = 400$) | analytic mean, covariance, and $\log Z = 7.612$ | max mean error $0.051\sigma$, max covariance error 0.27, $\Delta \log Z = -0.028$ nats |
| 10,000D standard normal, MCLMC (2 chains $\times$ 1000 draws) | unit marginal variance | mean variance $0.979 \pm 0.035$, median $\hat{R} = 1.0006$, median ESS 1185 |
| 3D linear-Gaussian NPE (6000 train, 500 test pairs) | exact conjugate Gaussian posterior | KL divergence 0.033 nats, rank KS $p \in [0.14, 0.55]$, max HPD coverage error 0.050 |

We also ported `validation/validate_closure_3x2pt.py` to `sample` and `unconstrain`.
On a noisy synthetic 3×2pt data vector (190 bandpowers, 7 parameters, 2 chains $\times$ 300 draws), NUTS achieves $\max \hat{R} = 1.003$, $\min \text{ESS} = 528$, zero divergences, and posterior widths within 4% of the Laplace approximation.

For field-level calibration, we ran 100 independent prior-predictive trials of `narcissus.recipes.shear` at `nside = 32`, `lmax = 32`, 4 matter shells, and 2 tomographic bins over $f_{\rm sky} = 0.672$ ($d = 4{,}358$ dimensions: $\Omega_m$, $\sigma_8$, and 4,356 harmonic matter latents; $\sigma_e = 0.004$, $\sigma_{\rm meas} = 0.0005$) using `validation/validate_field_coverage.py` (`method = "mclmc"`, 4 chains $\times$ 750 draws after 500 warmup steps, `desired_energy_var = 2e-7`, isotropic coordinate pre-scaling, 887 s median per trial post-compile on 1 CPU core on Rorqual):

| Quantity | 68% coverage | 95% coverage | KS $p$-value | Mean $z$-score | $\sigma_z$ | Bias ($\bar{\theta} - \theta_{\rm true}$) | $\bar{\sigma}_{\rm post} / \sigma_{\rm prior}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\Omega_m$ | 59/100 (59.0%) | 87/100 (87.0%) | 0.426 | $+0.10 \pm 0.12$ | 1.21 | $-0.0042 \pm 0.0049$ | 0.806 |
| $\sigma_8$ | 65/100 (65.0%) | 98/100 (98.0%) | 0.336 | $+0.05 \pm 0.10$ | 0.96 | $-0.0014 \pm 0.0030$ | 0.388 |
| $S_8$ (derived) | 56/100 (56.0%) | 93/100 (93.0%) | 0.151 | $+0.10 \pm 0.11$ | 1.07 | $-0.0066 \pm 0.0066$ | 0.580 |

Across all 100 trials, median $\hat{R}$ is 1.018 ($\Omega_m$), 1.014 ($\sigma_8$), and 1.010 (matter latents, 95th percentile 1.023), with median bulk ESS of 187 ($\Omega_m$), 240 ($\sigma_8$), and 319 (matter latents) and zero divergences.
The reconstructed convergence maps correlate with truth at $r(\hat{\kappa}, \kappa_{\rm true}) = 0.760 \pm 0.034$ (0.751 in bin 0, 0.768 in bin 1), with pixel-level 68% and 95% empirical coverage of 65.8% and 92.2% (matching the finite 64-draw expectations of 65.9% and 92.1%) and $\sigma_z = 1.027$.

This calibration test exposed an unadjusted symplectic bias in MCLMC: with `desired_energy_var = 1e-4` (step size $\approx 47$), the shadow Hamiltonian biased $\sigma_8$ low by $-0.0180 \pm 0.0034$ ($-5.3\sigma$, KS $p < 10^{-4}$) even though `recipes.shear.log_density` passes the exact score and reduced-$\chi^2$ identity ($\chi^2 / \mathrm{dof} = 1.0006 \pm 0.0017$).
Reducing `desired_energy_var` through `1e-5`, `1e-6`, and `3e-7` shrinks the shift in exact $\epsilon^2$ proportion from $-0.0177$ to $-0.0025$ relative to Metropolis-adjusted NUTS (`0` divergences, acceptance rate `0.873`) at the same cost per step.

![100-trial nside=32 field-level coverage calibration for recipes.shear](../figures/field_coverage_nside32.png)

## Limitations

- `sample` runs all chains synchronously inside one `jax.vmap` for NUTS and MCLMC; on multi-GPU setups, shard chains yourself.
- Nautilus evaluates `log_density` in batches from NumPy on CPU and doesn't scale beyond roughly 30 parameters.
- `unconstrain` handles finite boxes and unbounded leaves only, not half-bounded intervals.
- `fit_posterior` expects flat 2D arrays `(n, p)` and `(n, m)` and uses a single masked autoregressive flow; multimodal or strongly non-Gaussian posteriors may need spline transformers or an ensemble of flows.
- `blackjax` requires Python 3.11 or newer, and its keyword arguments change across minor versions; `sample` isolates that churn to one module.
- Unadjusted MCLMC carries $O(\epsilon^2)$ shadow-Hamiltonian discretization bias on high-dimensional curved posteriors: for $d \ge 10^3$ field-level targets, pre-scale logit-bounded parameters to match the $O(1)$ field latents and set `desired_energy_var` small enough that $d \cdot \text{desired\_energy\_var} \ll 10^{-2}$ (for example `2e-7` at $d = 4{,}358$).
