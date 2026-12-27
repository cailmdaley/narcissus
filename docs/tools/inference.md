# `inference`: samplers, box transforms, and neural posterior estimation

`narcissus.inference` samples posteriors from any function `log_density(position) -> scalar`, or learns them from simulations.
It's an optional extra: `pip install "narcissus[inference]"`, for Python 3.11 or newer.

## Choose a method

| Problem | Method | Call |
|---|---|---|
| Explicit likelihood, 5 to 50 parameters | No-U-Turn Sampler (NUTS), from BlackJAX | `sample(..., method="nuts")` |
| The same, when you need the Bayesian evidence; up to roughly 30 parameters | Nested sampling with Nautilus; no gradients needed | `sample(..., method="nautilus")` |
| Field level, $10^4$ to $10^7$ latents | Microcanonical Langevin Monte Carlo (MCLMC), from BlackJAX | `sample(..., method="mclmc")` |
| A simulator without a likelihood, 5 to 50 parameters | Neural posterior estimation (NPE) with a masked autoregressive flow | `fit_posterior`, then `coverage` |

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

A position is an array or a nested dict, and draws have leading axes `(chain, draw)`.
`diag` holds $\hat R$ and the effective sample size (ESS), divergences for NUTS, and `log_z` for Nautilus.

- **Bounded parameters.** Hard prior walls can make NUTS diverge. `unconstrain` maps finite boxes to the real line and adds the log-Jacobian. If some parameters have no bounds, pass a full example position as its third argument; half-bounded intervals aren't supported.
- **Evidence.** Pass `bounds=` to `sample` with `method="nautilus"` for a uniform prior over the box. Without it, Nautilus integrates your density over all space, as an unnormalized posterior.
- **MCLMC step size.** MCLMC has no accept-reject step, so its step size biases curved posteriors. For $10^3$ dimensions or more, keep $d \cdot$ `desired_energy_var` $\ll 10^{-2}$; the default, `5e-4`, is far too large there. Also rescale the parameters to unit scale, like the latents.

## Validation

Against analytic answers (`tests/test_inference.py`):

| Case | Largest error of a mean | Other |
|---|---:|---|
| NUTS, 5D correlated Gaussian | $0.014\sigma$ | no divergences |
| MCLMC, the same | $0.025\sigma$ | |
| Nautilus, the same | $0.051\sigma$ | $\ln Z$ off by −0.028 |
| MCLMC, 10,000D standard normal | | mean variance 0.979 ± 0.035 |
| NPE, 3D linear Gaussian, 6,000 simulations | | KL divergence 0.033 nats, coverage error at most 0.050 |

**Field level.**
We ran MCLMC on 300 simulated skies of [`recipes.shear`](../recipes.md), with $\Omega_m$, $\sigma_8$, and 4,356 matter latents each, at `desired_energy_var = 2e-7` (`validation/validate_field_coverage.py`):

![Field-level coverage of recipes.shear at nside=32 on 300 skies](../figures/field_coverage_nside32.png)

| Parameter | Truth in the 68% interval | In the 95% interval | Mean bias |
|---|---:|---:|---:|
| $\Omega_m$ | 203 of 300 | 277 of 300 | −0.0022 ± 0.0024 |
| $\sigma_8$ | 201 of 300 | 289 of 300 | −0.0036 ± 0.0018 |
| $S_8$ | 190 of 300 | 287 of 300 | −0.0066 ± 0.0036 |

The intervals have the right width: the truths scatter by 1.06 ± 0.04 posterior standard deviations in $\Omega_m$, 0.99 ± 0.04 in $\sigma_8$, and 1.00 ± 0.04 in $S_8$.
$\sigma_8$ and $S_8$ may come out low by a tenth of a standard deviation (1.8σ and 1.7σ).
At `desired_energy_var = 1e-4`, $\sigma_8$ came out low by 0.0180 ± 0.0034.
On one sky, reducing it to `3e-7` brought the shift relative to NUTS, which has no such bias, from −0.0177 to −0.0025.

## Limitations

- NUTS and MCLMC run all chains together on one device.
- Nautilus evaluates the density in batches from NumPy, on the CPU.
- `fit_posterior` takes 2D arrays, `(n, p)` and `(n, m)`, and fits one flow. Multimodal or strongly non-Gaussian posteriors may need an ensemble or another architecture; run `coverage` on held-out simulations before you trust it.
