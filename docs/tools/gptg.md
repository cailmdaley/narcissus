# `gptg`: generalized point-transformed Gaussian shells

`gptg` draws correlated matter shells with the angular power spectra you give it, like [`lognormal`](lognormal.md), but with separate slopes for the underdense and overdense tails (Zhong et al. [2025](https://arxiv.org/abs/2411.04759)).
A shifted lognormal has one shape parameter and a hard floor at $-\lambda$, so it can't fit voids and peaks at once.
Use `gptg` if you need the one-point distribution of one smoothing scale and have an N-body map to fit at that scale.
Otherwise use `lognormal`.

## Choose a workflow

| You want | Use |
|---|---|
| Convergence at one smoothing scale | `gptg`, fitted to reference shells smoothed to that scale; don't smooth the result again |
| Shells that you smooth later, or to several scales | [`lognormal`](lognormal.md) with each shell's shift matched to its skewness |
| Halos and filaments | [`nbody`](nbody.md) |

Fitting at the final scale works because the Born projection and isotropic smoothing commute.

## Usage

```python
import jax.numpy as jnp
from narcissus.fields import gptg, lognormal

# Fit parameters to a reference map at the target smoothing scale
params = jnp.stack([gptg.fit_gptg_params(ref_map, five_param=False) for ref_map in ref_maps])

# Draw correlated shells (or compose solve_gptg_spectra + lognormal.correlate_latents + gaussian_alms_to_gptg_shells)
latents = lognormal.white_noise_latents(key, lmax, shape=(n_shells,))
shells = gptg.gptg_shells(cls, params, latents, nside=nside, lmax=lmax, order=32, n_quad=96, nthreads=2)
```

`ref_maps` holds one smoothed reference map per shell.
`cls`, of shape `(n_shells, n_shells, lmax + 1)`, holds the spectra of the smoothed shells: multiply the unsmoothed ones by the beam squared, $B_\ell^2$.
`shells` holds HEALPix maps with zero mean.

The transform has two forms, for a unit-variance Gaussian field $x$; `gptg` then normalizes $h$ to zero mean and the variance of `cls`:

- **Four parameters** (`five_param=False`), `(a1, a2, x0, t)`: $h(x) = e^{a_1 x - a_1^2 / 2} \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$. $a_1$ sets the underdense slope and $a_2$ the overdense one.
- **Five parameters** (the default), `(a1, a2, x0, t, b)`: adds $b x$ to the first factor. It fits the voids of a single map better.

`lognormal_params(shift, std)` returns the parameters that reproduce a shifted lognormal.
You can differentiate `gptg_shells` with respect to `cls`, `params`, and `latents`, but not through `fit_gptg_params`.

## Validation

![Per-shell GPTG versus lognormal on 16 Takahashi matter shells at 5 arcmin](../figures/gptg_pershell.png)

*Convergence at 5′ from 16 shells, over an N-body lightcone of Takahashi et al. (2017). Top: fitted to unsmoothed shells, then smoothed. Bottom: fitted to shells smoothed to 5′.*

The table gives ratios to the N-body map for skewness and kurtosis, and fractional errors for the rest.
All models reproduce the convergence power to 0.9992 to 0.9994 of the reference.

| Fit | Model | Skewness | Excess kurtosis | Void PDF error | High-tail PDF error | High-peak error |
|---|---|---:|---:|---:|---:|---:|
| Unsmoothed | Lognormal, matched skewness | 0.952 | 1.047 | 0.156 | 0.050 | 0.035 |
| | Four parameters | 1.135 | 1.252 | 0.518 | 0.066 | 0.018 |
| | Five parameters | 1.134 | 1.249 | 0.518 | 0.067 | 0.018 |
| At 5′ | Lognormal, matched skewness | 1.021 | 1.393 | 0.119 | 0.028 | 0.184 |
| | Four parameters | 1.007 | 1.085 | 0.096 | 0.016 | 0.198 |
| | Five parameters | 1.003 | 1.041 | 0.102 | 0.022 | 0.204 |

- **One map instead of shells.** Fitted to a single convergence map at 5′, `gptg` gains more: the void PDF error is 0.109 with four parameters and 0.050 with five, against 0.918 for the lognormal with matched skewness (`validate_gptg_takahashi.py`).
- **Lognormal limit and gradients.** Maps match `lognormal` to $1.68 \times 10^{-12}$ relative RMS, and gradients match finite differences to $2.96 \times 10^{-9}$ (`validate_gptg.py`).
- **Cost.** At `nside` 1024 on two CPU threads, a shell takes 1.0 to 1.1 s to solve and 1.42 to 1.53 s to draw, against 0.5 to 0.6 s and 1.13 s for `lognormal`.

`validation/validate_gptg_pershell.py` makes the figure and the table.

## Limitations

- **Peaks.** Point transforms have no filaments and the wrong bispectrum between shells. Fitted at 5′, both `gptg` and `lognormal` overshoot high peaks by 18% to 20%.
- **Deepest voids.** The per-shell fit at 5′ overshoots the PDF at $\nu = -2.625$ by a factor of 1.28 to 1.32, where $\nu$ is the convergence over its rms.
- **Rare extrema.** Fitted to one map, `gptg` gives 0.60 to 0.62 of the peaks at $\nu = -1.25$ and 1.39 to 1.50 times the minima at $\nu = 1.75$.
- **No prediction from cosmology.** The parameters come from a reference map.
- **No independent check.** Zhong et al. released no code to compare with.
