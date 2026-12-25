# `frostz`: differentiable template-fitting photometric redshifts

`narcissus.redshift.frostz` implements the `frostz` template-fitting photometric-redshift model in JAX.
It fits redshifted galaxy templates to a galaxy's fluxes, marginalizing over each template's amplitude, and combines the likelihood with a redshift and template prior into a posterior $p(z)$.
You can differentiate the whole chain, from photometry through $p(z)$ to tomographic $n(z)$, with respect to fluxes, per-band zero-points, flux-error parameters, template corrections, and the prior.
`tomographic_weights` assigns each galaxy to bins by the probability mass of its $p(z)$, and accepts $p(z)$ from any photo-z code.
`shot_noise_matrix` returns the correlated shot noise that such overlapping bins add to clustering spectra.

Use this module for derivatives.
For photo-z values as the UNIONS pipeline measures them, call `FrostzBundle.fit` in ShapePipe's `frostz_package`.
Both evaluate the same likelihood, but `FrostzParams` holds one trained prior and ShapePipe's bundle mixes two with equal weights, so the values differ.
To calibrate the $n(z)$ of a measured catalog from spectra or clustering redshifts, and to compress its uncertainty into modes, call `sp_validation.nz`.

## Usage

```python
import jax
import jax.numpy as jnp
from narcissus.redshift import frostz

grid = frostz.build_grid(wave_um, t0_templates, filters, n_groups=6)
params = frostz.FrostzParams.zeros(grid.n_templates, grid.n_knots, grid.n_bands)
ln_pz = frostz.log_posterior_z(grid, params, flux, err, ok, ref_mag, prior="learnt")  # (N, nz)
z_mean = frostz.posterior_summaries(ln_pz, grid.zg)["zmean"]

weights = frostz.tomographic_weights(jnp.exp(ln_pz), grid.zg, bin_edges)               # (N, n_bins)
noise = frostz.shot_noise_matrix(weights, area_sr)                                     # add to C_ell^{ab}

jac = jax.jacrev(mean_z_from_zero_points)(params.g)   # any function of params.g built from the calls above
```

With `prior="learnt"`, `frostz` uses a magnitude-dependent prior in the style of BPZ (Bayesian Photometric Redshifts); with `prior="flat"`, it uses template weights alone.
`GeometricVolumePrior` suppresses spurious low-redshift solutions.
`log_posterior_z` holds one number per galaxy, redshift, and template in memory, so pass a large catalog in batches.
`tomographic_nz(..., temperature=...)` assigns bins with a smooth sigmoid, so that you can differentiate through bin selection.
The [API reference](../api/redshift.md) describes the full model.

## Validation

We compared against the standalone PyTorch `frostz` on 50,000 real UNIONS galaxies (36,040 with DESI redshifts; 1,000 templates, 6 bands):

| Check | Agreement |
|---|---|
| Median $\lvert \Delta z_{50} \rvert$ | $7.75 \times 10^{-7}$ (p99 $1.81 \times 10^{-5}$) |
| Best-fitting template | identical for 99.98% of galaxies |
| $\sigma_{\text{NMAD}}$ and outlier fraction | 0.040431 and 14.284% in both |
| `jax.jacrev` of bin mean redshifts with respect to zero-points, 512 galaxies | within $1.26 \times 10^{-8}$ of central finite differences |

On 48 full-sky lognormal mocks of 2 million galaxies with Gaussian photo-z errors, the $n_b(z)$ stacked from weighted posteriors matches the true redshifts ($\chi^2 = 172$ for 181 histogram bins).
With `shot_noise_matrix`, the clustered spectra match theory ($\chi^2 = 129$ for 120 band powers; $1.9 \times 10^6$ without the off-diagonal noise).
`validation/validate_tomographic_weights.py` computes the numbers of the mocks, and `tests/test_frostz.py` checks the derivatives.

![Tomographic weights](../figures/tomographic_weights.png)

*Stacked posteriors reproduce each bin's true $n(z)$ (left), the shot-noise correlation between neighboring bins is 0.27 to 0.37 (middle), and the measured cross-spectra need the off-diagonal noise term (right).*

## Limitations

- One amplitude per template, with no linear template mixing; `frostz` doesn't include the low-rank mode covariance used for SPHEREx.
- Stacked $n_b(z)$ is right only if each $p(z)$ is calibrated and uses the sample's redshift distribution as its prior.
- `shot_noise_matrix` models Poisson noise only.
- Hard bin assignment (`temperature=None`) isn't differentiable with respect to the point estimate.
