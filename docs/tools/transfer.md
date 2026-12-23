# `transfer`: catalog-level emulator of detection, photometry, shapes, and shear response

A survey pipeline turns each true object into either nothing or a row of measured quantities.
What it returns depends on the object, the observing conditions where the object fell, and its neighbors.
Synthetic-source injection codes (DES Balrog, SKiLLS, [`images`](images.md)) sample that mapping at hundreds of CPU-hours per square degree.
`narcissus.observe.transfer` learns the mapping from such a matched truth-to-measurement table and applies it to any truth catalog in pure JAX, with gradients.
For true properties and conditions $x$, measured quantities $y$, and measured ellipticity $e$, the model is $P(\mathrm{detected} \mid x)\, p(y \mid x)\, p(e \mid x, y)$, in three core layers plus an optional shear-coupling layer:

- a calibrated neural-network detection probability, with an optional ellipticity-squared logit slope (`fit_shear_selection`) so selection weights respond smoothly to shear;
- a mixture density network (a network that outputs a Gaussian mixture) for the joint measured photometry, signal-to-noise, and size;
- a rotation-equivariant shape model $e = A\,e_{\mathrm{int}} + R\,\gamma + \alpha\,e_{\mathrm{PSF}} + c + n$ whose coefficients depend on $x$ and $y$ (`fit_shapes`, `fit_shear_response`), with noise $n$ that stays inside the unit disc;
- an optional `ShearCoupling` layer (`fit_shear_coupling`), fitted on paired sheared arms: shear moves measured quantity $k$ by $\kappa_k(x, y)\,(e \cdot \gamma)$. This layer then carries the whole effect of shear on what you select.

Give the shape, response, and coupling layers every measured quantity that you later cut or weight on.
A galaxy that comes out rounder also comes out with a different size and shape error, so a weight on those quantities selects on shape.
A layer that sees only $x$ can't tell you what that costs in shape noise.

If you train only a detection layer, on "selected into a sample", the model is a selection-function emulator.

## Usage

```python
import jax
from narcissus.observe import transfer

det = transfer.fit_detection(inputs, detected, key=jax.random.key(0))
meas = transfer.fit_measurement({k: v[detected] for k, v in inputs.items()}, outputs, key=jax.random.key(1))
shapes = transfer.fit_shapes({**inputs_det, **outputs}, e_int, e_psf, e_obs, key=jax.random.key(2))
xy_arms = {**inputs_arms, **outputs_arms}                              # true and measured, objects with sheared arms
resp = transfer.fit_shear_response(xy_arms, e_plus, e_minus, step=0.01, weight=w_pop, key=jax.random.key(3))
few = {k: xy_arms[k] for k in ("mag_i", "size", *outputs_arms)}             # few inputs: the shift per galaxy is noisy
coupling = transfer.fit_shear_coupling(
    few, e_plus=e_plus, e_minus=e_minus, y_plus=y_plus, y_minus=y_minus,
    limits={"log_s2n": 10.0, "log_T_ratio": 0.5},                      # stored as log10(q - limit)
    step=0.01, weight=w_pop * clear, key=jax.random.key(4),            # clear: 0 for rows within 30% of a limit
)
model = transfer.TransferModel(det, meas, shapes, resp, coupling=coupling)
transfer.save(model, "des_y6_metadetect.npz")

latents = transfer.draw_latents(jax.random.key(5), model, n=len(truth_inputs["mag_i"]))
out = transfer.apply(model, truth_inputs, latents, selection="sample",
                     e_int=e_int, e_psf=e_psf, gamma=g_true)
```

A catalog that keeps only size ratios $T$ above 0.5 may store $\log_{10}(T - 0.5)$, as our DES model does.
Shear moves that number by an amount that diverges at the limit, so name the limit in `limits` and the layer models the shift of $\ln T$ instead.
Leave out rows next to a limit: there a galaxy appears in both sheared images only if it moved little, so the pairs understate the shift.
The layer keeps the shift of the lowest row it was fitted on.
Give it few inputs: with true brightness, true size, and the measured quantities, seeds of our DES layer agree to 0.003 in the magnitude's shift per unit shear; with all 33 inputs they differ by 0.3 at $i > 23.5$.

The inputs are whatever named per-object columns you fit on: true properties, survey-property maps at each position, and three local-blending features from `neighbour_features`.
At apply time, `transfer.apply`, `sample_measurement`, and `sample_shapes` take explicit uniform and normal latent arrays rather than PRNG keys, so samplers and finite-difference checks can hold the randomness fixed.
With `apply(..., selection="expected")`, `transfer` weights every object by its detection probability instead of drawing, and the result is differentiable.
To run a fitted model under the shared observation signature `observe(c, cond, latents)`, which [`selection.selection_function`](selection.md) also takes, use [`observe.emulated`](observe.md).
`transfer.save` writes models as plain `.npz` with JSON metadata.

## Validation

We trained on 20 million DES Y6 Balrog injections (Anbajagane et al. 2025) and checked on 5 million from sky regions held out of training.
`validation/validate_transfer.py` produces these numbers.

- **Detection:** AUC 0.970, expected calibration error 0.0011; completeness against true $i$ is within 0.0065 in every bin.
- **Measured quantities:** in bins of true $i$ below 23.5, medians of measured-minus-true magnitude are within 0.007 mag, and 16–84% widths are within 1.6%.
- **Shear response:** unweighted $\langle R \rangle = 0.8442$ against metadetect's $0.8431 \pm 0.0008$, and $1/N_{\mathrm{inj}}$-weighted sky-population $\langle R \rangle = 0.7483$ against metadetect's $0.7468 \pm 0.0028$. For selection-response closure across cuts and weights with `ShearCoupling`, see the [selection optimization study](../studies/selection-optimisation.md); for synthetic pixel-oracle closure of both $R_\gamma$ and autodiff $R_{\mathrm{sel}}$, see [`observe`](observe.md).
- **Shapes:** drawn ellipticities have standard deviation 0.230 against 0.230, slope on the PSF ellipticity 0.004 and 0.011 against 0.003 and 0.009 per component, and slope on the intrinsic ellipticity 0.820 against 0.819.
- **Shear response of a selected sample:** at the DES limits the total response, $R_\gamma + R_{\mathrm{sel}}$, is within 1% of 38 million public metadetect pairs in each of the four tomographic bins; for size cuts from the catalog's own limit up to 1.8 times it, within 1.3% of 20 million injections (see the [selection optimization study](../studies/selection-optimisation.md)).
- **Shape noise of weighted samples:** see [the shape noise of a weighted sample](../studies/shape-noise-of-weights.md), which checks it against ShapePipe on simulated UNIONS tiles.
- **Magnification response** $\mathrm{d}\ln N / \mathrm{d}\kappa$ of the metadetect sample: 0.830 by autodiff against Balrog's $0.821 \pm 0.009$.
- **Source density** in deciles of seven survey properties: within 0.0026 of Balrog's $n/\langle n \rangle$ in all 89 bins.
- **Against edelweiss** (the GalSBI emulator), on the same 4 million training and 1 million held-out injections: expected calibration error 0.0015 against 0.020, and 0.72 million objects per second on 16 CPU cores against 0.030 million (31 million per second on an A100 slice).

![Predicted lens-sample density against survey properties](../figures/transfer_sp_trends.png)
*Applied without fitting to the lens data, the emulator (dashed) predicts the DES Y6 MagLim++ density trends with depth, seeing, sky noise, and extinction; it and Balrog over-predict the loss at high stellar density.*

## Limitations

- Our fitted model describes DES Y6 metadetect and MagLim++ on the Y6 deep-field population. For another survey, fit on its own injection table, of a few million injections spanning its conditions.
- Stellar density is the one property the emulator gets wrong, as Balrog does: it predicts 6.9% fewer lens galaxies in the densest tenth of the sky, against 3.6% in the data. We infer, but haven't tested, that stars entering the real sample cause this.
- MagLim++ magnification response in bins 1 and 2 is low ($1.78$ vs $2.13 \pm 0.11$, $2.36$ vs $2.85 \pm 0.20$).
- The emulator is least accurate at the faint end ($i \gtrsim 23.5$): medians are off by up to 0.03 mag (0.08 in $z$) and widths by up to 9%.
- At fixed $x$ and $y$, the variance of the measured ellipticity is right, but its distribution isn't: real $|e|$ lies on a narrow ring there, and the emulator draws a broad one.
- Outside the measured quantities' joint range, the mixture still has a little probability. A weight that grows without limit there can dominate the emulator's sums even though no real galaxy reaches it; cap the weight at the largest value that real objects take.
- A mixture of Gaussians blurs a thin curved relation between outputs. If one quantity follows the others closely, model its excess over that relation, as the [shape-noise study](../studies/shape-noise-of-weights.md) does.
- A catalog that `apply` draws has no galaxies that shear would bring in from below the catalog's own limit. Cut above the limit by more than the shift: $T > 0.53$ for DES at shear 0.02. At $T > 0.505$ a drawn catalog loses 21% of the selection response. `selected_sample` has no such restriction.
- Shapes are first order in shear, and $R$ is the metadetect response, not a blending-induced multiplicative bias.
- Blending features need a neighbor catalog. We haven't tested features computed from truth rather than detections.
- On 16 CPU cores, XGBoost fits the detection layer 5 times faster, and `photerr` applies 1.9 times faster, though `photerr` can't model this measurement.
