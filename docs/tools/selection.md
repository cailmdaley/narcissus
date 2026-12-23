# `selection`: how observing conditions imprint on a galaxy sample

A photometric survey never selects galaxies uniformly across the sky.
Dust, stars, depth, and seeing modulate the observed density by a selection function $S(\hat n)$, and they change the sample's redshift distribution $n(z)$ from place to place.
`narcissus.observe.selection` forward-models both, in one of two ways.
In the template model, $S = 1 + \sum_k (a_k t_k + q_k t_k^2)$ is built from survey-property maps $t_k$, in the forms that DES, BOSS, and DESI weights assume.
In the physical model, `selection` applies a survey's cut to a galaxy population observed under each pixel's conditions.
`expected_cls` then computes the exact expected pseudo-spectrum of the selected sample for density, convergence, and shear.
It includes the multiplicative cross-terms and E-to-B leakage, and it's differentiable.

## Usage

```python
import jax
from narcissus.observe import selection

t = selection.standardize_templates(templates, mask)                  # (K, npix)
S = selection.template_selection(t, a, quadratic=q, form="product")   # template contamination

latents = jax.random.normal(jax.random.key(0), (8, *mag.shape))       # explicit noise draws
frac, nz_pix = selection.selection_function(                          # physical selection
    cut, {"mag": mag, "size": hlr}, z_pop, latents, z_edges=z_edges,
    conditions={"depth": depth, "psf_fwhm": psf, "extinction": ebv[:, None] * R},
)

vis = selection.shell_visibility(nz_pix, nz_parent, z_edges, shells)  # per-shell visibility for clustering
w, c = selection.overdensity_weights(vis, mask, shell_fractions=f_s, bias=b_s)
cl_gg = selection.expected_cls(cls_dd, w, lmax=1000, offset_a=c)
```

By default, `selection_function` observes the population with sky-limited Gaussian photometry (`observe_photometry`) driven by the explicit latent draws in `latents`.
To replace that model, pass any function with the signature `observe(c, cond, latents)`, such as a [`transfer`](transfer.md) emulator or [`observe.emulated.observe`](observe.md).
`magnification_response` uses the same `observe(c, cond, latents)` callback, differentiates the selected count with respect to convergence through magnified fluxes, sizes, and any cut, and returns the magnification-bias slope.
`selected_sample(phi, model, population, cond)` integrates smooth cuts or per-object weights analytically over a [`transfer`](transfer.md) emulator's measurement mixture, evaluating the shape noise, shear response, and shift of the measured quantities under shear at each point of the integral, to return per-bin effective density, shape noise, $n(z)$, shear and selection response, and magnification slope, all differentiable in `phi`; call `prepare_sample_cache` to reuse layer evaluations across optimization steps (see the [selection optimization study](../studies/selection-optimisation.md)).
`sample_randoms` draws randoms that follow $S$ and the local $n(z)$.
Build survey-property maps with [`skymaps`](skymaps.md).

## Validation

`validation/validate_selection.py` produces these numbers; for the full account, see the [DESI selection study](../studies/desi-selection.md).

- **Expected spectra:** on the DESI Legacy Imaging DR9 footprint with its real templates, `expected_cls` matches 100 contaminated mocks to $\chi^2/\ell = 1.02$ (linear) and 1.09 (nonlinear with stars), against 2.08 and 2.56 without the cross-terms.
- **Against NaMaster:** the mode coupling agrees with NaMaster 3.0.1 to $\le 1.6\times10^{-5}$ for density (`nside` 256–2048) and $3.6\times10^{-6}$ for shear EE. `selection` is 1.0 to 5.6 times faster for one tracer and 19 to 110 times faster for a 20-shell variable-depth sample.
- **Variable depth:** lens, lens × convergence, and convergence spectra match 40 shell mocks to $\chi^2/\ell$ = 1.14, 1.12, and 1.15. The clustering bias from a varying $n(z)$ is 1.35–1.43% of $C_\ell$, against 1.37–1.48% from CARDiAC 1.1.6.
- **Physical selection:** from COSMOS2020 galaxies and DR9 conditions, without fitting, `selection_function` predicts the trend of DESI emission-line-galaxy (ELG) density with galaxy depth (5.2% predicted, 2.9% observed swing in DECaLS). It doesn't predict the trends with extinction, seeing, or stellar density.
- **Mitigation closure:** on null mocks, linear cleaning methods remove ≤ 2% of large-scale power, a random forest 13 ± 1%, and SYSNet 18 ± 1%. On nonlinear contamination, linear methods leave 2.4× the signal.
- **Gradients** from depth through `selection_function` to `expected_cls` match finite differences to $10^{-5}$.

![Expected pseudo-spectra against contaminated mocks](../figures/selection_closed_form.png)
*`expected_cls` follows 100 contaminated mocks within their errors for linear and nonlinear contamination; without the multiplicative cross-term, the residual is up to a percent.*

## Limitations

- Gaussian photometry misses blending, sky-subtraction errors, and non-Gaussian tails. That's why `selection_function` reproduces the DESI depth trend but not the others. To capture them, plug in a learned observation model through `observe`.
- The validation population is one 1.6 deg² field (COSMOS2020); its ELG density is 27% above DESI's.
- Gradients need smooth cuts, which bias the selection by the cut width squared. For hard cuts, pass `dkappa > 0` to `magnification_response`.
- `expected_cls` assumes that the selection is independent of the fields it modulates, and that the input shear has zero B modes.
- On a HEALPix grid, the expected spectrum departs from the mocks above $\ell \approx$ `nside`. Use an `nside` at least as large as the largest multipole you compare.
- Within a shell, galaxies keep the parent $n(z)$, so make shells narrower than the $n(z)$ features that vary.
- `apply_selection`, `sample_randoms`, and `organised_visibility` aren't differentiable.
