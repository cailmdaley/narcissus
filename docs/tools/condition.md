# `condition`: constrained realizations

`condition` draws matter shells consistent with an observed map.
They're realizations of the [`lognormal`](lognormal.md) lightcone whose projection matches the data where the data constrain it, and is random where they don't.
Harmonic conditioning (Hoffman–Ribak) corrects an unconstrained draw by the per-$\ell$ Wiener gain, $a_{\rm cond} = a_{\rm sim} + K_\ell (d_{\rm obs} - d_{\rm sim})$.
It's exact and takes one call, for a linear observation of the shells or for an external field such as a CMB lensing map.
For masked maps with arbitrary noise, `solve_map_latents` instead optimizes the white-noise latents through the Born projection of the Gaussian shells, or of the lognormal ones with `model="lognormal"`.
With a perturbed prior mean and noise, it returns one posterior draw per solve (randomize-then-optimize, RTO).
Every method takes explicit latents and is differentiable.
Modes outside the conditioned range are identical to an unconstrained draw from the same latents, so constrained and unconstrained mocks stay paired.

## Usage

```python
from narcissus.fields import condition

a_cond = condition.condition_hr(gls, obs_alm, latents, obs_weights=W, noise_cov=N_ell,
                                noise_latents=u, lmax_cond=64, ncorr=3)
a_cond = condition.condition_hr_masked_resid(gls, obs_map, mask, latents,
                                             obs_weights=W, sigma_pix=sigma)

z, info = condition.solve_map_latents(data_map, inv_var_map, gls, variances, born_weights, nside,
                                      prior_mean=z0, pix_noise_std=eps)
kappa = condition.forward_convergence_map(z, gls, variances, born_weights, nside, model="lognormal")
```

Get `gls`, the Gaussian shell spectra, from [`lognormal`](lognormal.md), and `born_weights` from [`lensing`](lensing.md).
`condition_hr_masked_resid` applies the harmonic gain to the masked pixel-space residual, so the unobserved sky keeps its full variance; it needs homogeneous noise.
For an external field, pass `cross_cov=` instead of `obs_weights=`; `min_norm_cross_cov` builds one from target cross-spectra.
If you omit `prior_mean` and `pix_noise_std`, `solve_map_latents` returns the maximum a posteriori (MAP) latents.

## Validation

- The conditional mean matches an independent five-shell implementation to 5.2e-16 relative at `lmax` 128.
- Over 500 conditioned draws, the mean and covariance match the analytic conditional posterior with reduced $\chi^2$ 0.994.
- `condition_hr` gradients agree with central finite differences to better than 1e-6 relative for every array input.
- We conditioned a lognormal convergence map on a masked, noisy observation (32% cap with five holes, signal-to-noise one at $\ell = 100$). These are the variance ratios to truth at `nside` 256 and 512:

| Method | Inside mask | Outside mask | Time per draw, `nside` 512 |
|---|---:|---:|---:|
| `condition_hr` on the masked map | 0.996, 1.002 | 0.672, 0.777 | 0.28 s |
| `condition_hr_masked_resid` | 1.000, 1.002 | 1.000, 1.000 | 0.38 s |
| Gaussian RTO, then lognormal transform | 0.999, 0.998 | 1.001, 1.001 | 11.0 s |
| RTO through the lognormal model | 1.018, 1.047 | 0.995, 0.987 | 21.5 s |

Numbers from `validation/validate_condition.py` (8 threads).

![Cross-correlation with truth and power inside and outside the mask for each conditioning method at nside 512](../figures/condition_diagnostics_nside512.png)

*Harmonic conditioning on the masked map pulls the unobserved sky toward zero and the lognormal MAP collapses it, while every sampling method recovers full power.*

## Limitations

- A MAP isn't a sample: the lognormal MAP shrinks unobserved modes to a negative mean with almost no variance outside the mask, so `solve_map_latents(model="lognormal")` warns.
- RTO is exact only for a linear model; through the lognormal transform, it inflates small-scale power inside the mask by +1.6% (`nside` 256) to +4.3% (512).
  Transform Gaussian RTO draws instead.
- On a contiguous mask with homogeneous noise, `condition_hr_masked_resid` comes within about 1% of Gaussian RTO at about 30 times lower cost.
  For inhomogeneous noise or complicated masks, gradient-based conditioning is worth its cost.
- Harmonic conditioning is Gaussian, acts on the shells before the lognormal transform, and applies no pixel window.
- `condition` doesn't condition on shear maps directly.
