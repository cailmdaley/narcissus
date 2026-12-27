# `recipes`: end-to-end forward models

A recipe composes `narcissus` stage tools into one deterministic forward model for a specific analysis.
Each recipe is a short module in `narcissus.recipes` (50 to 150 lines) with no base classes, no registries, and no configuration layers.
A recipe fixes its own modeling choices (lognormal shells, reduced shear, IAU spin-2 convention) in code, so `cond` holds only required survey inputs.
You draw explicit random arrays once, pass them with your parameters through `simulate` to get every intermediate product, or pass them with your data through `log_density` for explicit-likelihood and field-level inference.

## Signatures

Every recipe exposes three plain functions:

```text
draw_latents(key, cond) -> dict              # only place a PRNG key appears
simulate(theta, latents, cond) -> dict       # deterministic; returns the trace
log_density(theta, latents, data, cond) -> scalar
```

- `theta`: dict of cosmological, nuisance, and emulator-error parameters (scalars and arrays).
- `latents`: dict of standard-normal or uniform-$[0, 1)$ arrays.
- `cond`: dict of static, required survey inputs (`shells`, `nside`, `lmax`, `cosmo_fixed`, `priors`, masks, noise levels, source positions, band edges, and observer callables). Close over `cond` when you call `jax.jit`, and write a lambda over a leaf of `cond` when you differentiate with respect to a survey or selection parameter.
- `log_density` reuses the forward helpers from `simulate`, summing the parameter log prior from `numpyro.distributions`, $-\frac{1}{2}\sum z^2$ over the normal field latents, and the Gaussian noise log-probability on `data`.

## Trace keys and catalog schema

`simulate` returns a dict keyed by the stages of the forward model, omitting stages the recipe does not have.

| Key | Contents | `cmb_lensing` | `shear` | `threextwopt` |
|---|---|---|---|---|
| `f` | True sky fields (`delta`, `kappa`, `kappa_ia`, `shear_alm`; plus `delta_g` and projected `basis` in `threextwopt`) | Yes | Yes | Yes |
| `c` | True source catalog: `ra`, `dec`, `e_int` `(n, 2)`, `gamma` `(n, 2)`, `e` `(n, 2)`, `kappa`, `weight`, `tomo_bin` | No | Yes | Yes |
| `i` | Expected lens galaxy count map `lambda` `(n_lens, npix)` | No | No | Yes |
| `i_hat` | Observed lens count map with Gaussian shot noise `(n_lens, npix)` | No | No | Yes |
| `c_hat` | Measured source catalog from `cond["observe"](c, cond, latents["observe"])`: `ra`, `dec`, `p_det`, `weight`, `e` `(n, 2)` | No | Yes | Yes |
| `f_hat` | Observed or reconstructed map (`(npix,)`, `(n_bins, 2, npix)`, or `{"lens": (n_lens, npix), "shear": (n_src, 2, npix)}`) | Yes | Yes | Yes |
| `d` | Summary data vector (pseudo-$C_\ell$ bandpowers; `{"gg", "gs", "ss"}` dict in `threextwopt`) | Yes | Yes | Yes |

In `c`, `gamma` is the shear; observers form the reduced shear `gamma / (1 - kappa)` themselves.
The `c` and `c_hat` dicts use one shared schema across `galaxies.catalog.paint_sources(...).as_dict()`, `observe.analytic`, `observe.emulated`, and `observe.pixels`.

## Usage

### CMB lensing (`narcissus.recipes.cmb_lensing`)

```python
import jax, jax.numpy as jnp, numpy as np, numpyro.distributions as dist
from narcissus.cosmology import theory
from narcissus.recipes import cmb_lensing

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 2.0, 8)),
    "nside": 32, "lmax": 48, "mask": mask, "noise_sigma": 0.015,
    "ell_edges": np.array([4, 12, 20, 30, 40, 48]),
    "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
    "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
}
theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
latents = cmb_lensing.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond))(theta, latents)
lp = jax.jit(lambda th, z: cmb_lensing.log_density(th, z, trace["f_hat"], cond))(theta, latents)
```

`cmb_lensing` builds a cosmology with `theory.cosmology_from_theta`, computes hybrid shell spectra with `theory.shell_cls_from_pk`, draws lognormal matter shells with `lognormal.lognormal_shells`, projects Born CMB lensing plus a high-$z$ Gaussian tail with `lensing.born_cmb_lensing`, adds masked pixel noise, and computes spin-0 bandpowers with `sht.pseudo_cl_bandpowers`.

### Cosmic shear (`narcissus.recipes.shear`)

```python
import jax, jax.numpy as jnp, numpy as np, numpyro.distributions as dist
from narcissus.cosmology import theory
from narcissus.observe import analytic
from narcissus.recipes import shear

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 1.8, 12)),
    "z_nz": z_nz, "nz": nz, "nside": 32, "lmax": 40,
    "ra": ra, "dec": dec, "tomo_bin": tomo_bin, "weight": np.ones(len(ra)),
    "ell_edges": np.array([4, 12, 20, 28, 36]), "sigma_e": 0.26, "sigma_meas": 0.02,
    "response": 0.85, "observe": analytic.observe, "draw_observe_latents": analytic.draw_latents,
    "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
    "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
}
theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811), "a_ia": jnp.asarray(0.5), "m": jnp.zeros(2), "dz": jnp.zeros(2)}
latents = shear.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: shear.simulate(th, z, cond))(theta, latents)
```

`shear` shifts `nz` by `theta["dz"]`, projects Born tomographic convergence with `lensing.born_tomographic_convergence` and NLA alignments with `fields.alignments`, paints galaxies at the conditioned `(ra, dec)` positions with `catalog.paint_sources`, runs `cond["observe"]`, bins weighted shear maps with `catalog.weighted_shear_maps`, and measures tomographic E-mode bandpowers with `sht.pseudo_cl_bandpowers`.
To swap in the transfer-function emulator without changing the recipe, set `"observe": emulated.observe`, `"draw_observe_latents": emulated.draw_latents`, and `"transfer": model` in `cond`.

### 3×2pt (`narcissus.recipes.threextwopt`)

```python
import jax, jax.numpy as jnp
from narcissus.recipes import threextwopt

cond_3x2 = {
    **cond,  # all required keys from `shear`
    "z_lens": z_lens, "nz_lens": nz_lens, "ngal_lens": 2.0,
    "lens_weight": mask,  # mask times selection, shape (npix,) or (n_lens, npix)
}
theta_3x2 = {
    **theta,  # omega_m, sigma_8, a_ia, m, dz
    "b1": jnp.array([0.5, 0.9]), "b2": jnp.zeros(2), "bs": jnp.zeros(2),
    "bnabla": jnp.zeros(2), "dz_lens": jnp.zeros(2),
}
latents = threextwopt.draw_latents(jax.random.key(0), cond_3x2)
trace = jax.jit(lambda th, z: threextwopt.simulate(th, z, cond_3x2))(theta_3x2, latents)
data = {"lens": trace["i_hat"], "shear": trace["f_hat"]["shear"]}
lp = jax.jit(lambda th, z: threextwopt.log_density(th, z, data, cond_3x2))(theta_3x2, {"matter": latents["matter"]})
```

`threextwopt` shares the source chain of `shear` and adds a fixed-grid lens side so every array shape stays static and differentiable.
It builds the five-operator scalar basis (`"1"`, `"delta"`, `"delta2"`, `"s2"`, `"nabla2delta"`) on the lognormal matter shells, projects the basis onto the shifted lens redshift distributions `nz_lens`, and calls `galaxies.clustering.hybrid_bias` with the per-bin Lagrangian bias coefficients (`b1`, `b2`, `bs`, `bnabla`) from `theta`.
Because `hybrid_bias` uses the Lagrangian convention, the large-scale Eulerian linear bias is $1 + b_1$, and `bnabla` has units of $\mathrm{Mpc}^2$.

`threextwopt.simulate` multiplies the biased lens overdensity by the pixel weight `lens_weight` (mask times selection) to form expected count maps `i`, adds unit-normal Gaussian shot noise with variance $\max(\lambda, 0)$ to form `i_hat`, and normalizes `(i_hat - mean_counts) / mean(mean_counts)` into `f_hat["lens"]`.
To draw discrete Poisson counts outside the differentiable path, call `jax.random.poisson(key, trace["i"])`.
`threextwopt.log_density` evaluates the joint field-level log posterior using a pixel-space `Normal(lambda, sqrt(lambda))` count likelihood on observed lens pixels (`data["lens"]`) plus the pixel-space Gaussian shear likelihood from `shear` on `data["shear"]`.
For galaxy–galaxy lensing, `d["gs"]` negates the HEALPix spin-2 E-mode cross-spectrum (`-alm2cl(g_alm, E_alm)`) so that positive $C_\ell^{g\kappa}$ produces positive `d["gs"]`, matching `cosmology.spectra.angular_cls`.
See [hybrid bias closure against an HOD oracle](studies/bias-closure.md) for the N-body HOD closure check of `hybrid_bias`.
Choose shells narrower than your lens bins: `threextwopt` projects each lens redshift distribution onto the shells, so shells that are too coarse broaden the bin. In our test, 20 shells changed the $C_\ell^{gg}$ amplitude of lens bins of width $\sigma_z = 0.09$ by up to 29%.

## Validation

Run the recipe test suite under the `jaxtyping` + `beartype` import hook with:

```bash
OMP_NUM_THREADS=2 pytest tests/test_recipes.py
```

- **Shapes and parity (`jax.eval_shape`)**: verified every trace key and scalar `log_density` output for all three recipes; verified identical `jax.eval_shape` traces and finite gradients in `shear` when switching `cond["observe"]` between `observe.analytic.observe` and `observe.emulated.observe` with a fitted `TransferModel`; and verified `threextwopt` `d["ss"]` matches `shear` `d` to `1e-12` relative tolerance on the same latents.
- **Gradients (`jax.test_util.check_grads`, `fwd` and `rev`, `eps = 1e-6`, `rtol = 1e-4`)**: verified `d` and `log_density` with respect to every parameter in `theta` (including `b1`, `b2`, `bs`, `bnabla`, and `dz_lens` in `threextwopt`) and every latent array in `latents` for all three recipes.
- **Adjoint identity (`jax.linear_transpose`)**: verified $\langle A z, y \rangle = \langle z, A^\top y \rangle$ to $10^{-12}$ relative error for linear Gaussian shells mapped to `f_hat` in both recipes.
- **Ensemble closure against exact `cosmology.spectra` + `observe.selection.expected_cls`** (Hartlap-corrected full covariance):
  - `cmb_lensing` (64 lognormal simulations, `nside = 32`, `lmax = 48`, 6 shells with tail, apodized mask, `noise_sigma = 0.015`): bandpower ratios `1.0021` to `1.0084`, $\chi^2 / \text{dof} = 0.87 / 5$ ($\text{PTE} = 0.972$).
  - `shear` (96 lognormal simulations, `nside = 32`, `lmax = 40`, 24 equal-distance shells, 2 bins, `a_ia = 0.8`, `m = [0.03, -0.02]`, `dz = [0.02, -0.015]`, partial-sky footprint, `sigma_e = 0.005`, `sigma_meas = 0.001`, `response = 0.85`): bandpower ratios `0.962` to `1.031` across pairs `(0, 0)`, `(0, 1)`, and `(1, 1)`, $\chi^2 / \text{dof} = 14.35 / 12$ ($\text{PTE} = 0.279$).
  - `threextwopt` (128 lognormal simulations, `nside = 32`, `lmax = 40`, 40 equal-distance shells, 2 lens bins with $\sigma_z = 0.16$ and `b1 = [0.5, 0.9]`, `b2 = bs = bnabla = 0`, `dz_lens = [0.01, -0.01]`, `ngal_lens = 2.0 arcmin^-2`, 2 source bins with `a_ia = 0.6`, `m = [0.02, -0.01]`, `dz = [0.01, -0.015]`, partial-sky apodized lens mask and source footprint, `sigma_e = 0.005`, `sigma_meas = 0.001`, `response = 0.85`):
    - `gg`: ratios `0.9808` to `1.0222`, $\chi^2 / \text{dof} = 20.18 / 12$ ($\text{PTE} = 0.064$).
    - `gs`: ratios `0.8590` to `1.0159` (the lower bound is on the tiny low-overlap lens-1 × source-0 pair), $\chi^2 / \text{dof} = 8.55 / 16$ ($\text{PTE} = 0.931$).
    - `ss`: ratios `0.9732` to `1.0240`, $\chi^2 / \text{dof} = 7.72 / 12$ ($\text{PTE} = 0.806$).
    - Joint 3×2pt data vector: $\chi^2 / \text{dof} = 39.37 / 40$ ($\text{PTE} = 0.499$).
- **Field-level posterior coverage (`narcissus.inference.sample`, `method = "mclmc"`)**:
  - `shear` (`validation/validate_field_coverage.py`, 300 independent prior-predictive trials, `nside = 32`, `lmax = 32`, 4 shells, 2 bins, $f_{\rm sky} = 0.672$, $d = 4{,}358$ dimensions, $\sigma_e = 0.004$, $\sigma_{\rm meas} = 0.0005$, 4 chains $\times$ 750 draws after 500 warmup steps, `desired_energy_var = 2e-7`, isotropic coordinate pre-scaling): the intervals have the right width ($\Omega_m$: 68% coverage 203/300, 95% 277/300, KS $p = 0.62$, bias $-0.05 \pm 0.06\sigma$, scatter of the truths $1.06 \pm 0.04$ posterior standard deviations; $\sigma_8$: 201/300, 289/300, $p = 0.04$, $-0.10 \pm 0.06\sigma$, $0.99 \pm 0.04$, $\bar{\sigma}_{\rm post} / \sigma_{\rm prior} = 0.397$; derived $S_8$: 190/300, 287/300, $p = 0.17$, $-0.10 \pm 0.06\sigma$, $1.00 \pm 0.04$, $\bar{\sigma}_{\rm post} / \sigma_{\rm prior} = 0.590$). Median $\hat{R} = 1.015$ ($\sigma_8$) and 1.010 (matter), median ESS 229 ($\sigma_8$) and 317 (matter), reconstructed convergence map correlation $r(\hat{\kappa}, \kappa_{\rm true}) = 0.767 \pm 0.034$, and pixel-level 68%/95% coverage 65.8%/92.2% (see [`inference`](tools/inference.md) for the figure and MCLMC step-size ablation against NUTS).
  - `cmb_lensing` (`validation/validate_cmb_lensing_coverage.py`, 10 trials on CPU, `nside = 8`, `lmax = 8`, 2 shells, `noise_sigma = 0.0015`): 68% empirical coverage `7/10 = 0.700 +/- 0.145` (nominal binomial SE `0.148`), 90% coverage `10/10`, mean $z = +0.287 \pm 0.243$, mean posterior std `0.0608` (prior std `0.0800`), PIT KS $p = 0.435$, $\max \hat{R} = 1.114$.
- **Throughput (jitted on this CPU, `OMP_NUM_THREADS=2`, `float64`)**: `cmb_lensing` (`nside = 32`, `lmax = 48`, 6 shells with tail) runs at `5.90` simulations/s (`169.5 ms`) varying `theta` and `5.17` simulations/s (`193.4 ms`) at fixed `theta`; `shear` (`nside = 32`, `lmax = 40`, 8 shells, 2 bins, 17,536 galaxies) runs at `4.55` simulations/s (`219.9 ms`) varying `theta` and `4.26` simulations/s (`234.8 ms`) at fixed `theta`.

## Limitations

- `cmb_lensing` models uncorrelated pixel noise in `f_hat` and `log_density`; for colored reconstruction noise $N_\ell$ or harmonic filtering, pass `f["kappa"]` to `fields.cmb.observe_cmb`.
- `shear` conditions on fixed source positions `(ra, dec)` and models NLA intrinsic alignments (no TATT quadratic terms). Optional `source_bias` and `source_mag_alpha` (in `theta` or `cond`) switch on line-of-sight shell reweighting via `sources.source_shear_maps`, preserving baseline galaxy weights by default for data-conditioned catalogs; set `cond["modulate_source_weights"] = True` to also weight synthetic unclustered catalogs by the 2D projected source count modulation. `threextwopt` additionally accepts optional `lens_mag_alpha`.
- `shear.log_density` evaluates a pixel-space Gaussian likelihood on weighted shear maps `f_hat`, which assumes the weak-shear linear-ellipticity limit for the per-pixel variance.
- `threextwopt` builds the `"s2"` and `"nabla2delta"` basis shells from lognormal shells using `clustering.tidal_field` and the Limber angular Laplacian $-\ell(\ell + 1)/\chi_{\rm eff}^2$ rather than advected particle operators (use `nbody.pm_shells(..., operators=nbody.SCALAR_OPERATORS)` for advected Lagrangian operators, as in `validation/validate_bias_closure.py`).
- `threextwopt.log_density` uses a Gaussian `Normal(lambda, sqrt(lambda))` approximation to the Poisson lens-count likelihood and requires enough radial shells to resolve each lens bin's $n(z)$ without discretization broadening.
