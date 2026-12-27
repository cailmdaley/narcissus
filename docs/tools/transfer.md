# `transfer`: an emulator of detection, photometry, shapes, and shear response

`transfer` learns what a survey pipeline returns for each true object, from a table of matched synthetic-source injections, and applies it to any truth catalog.
Use it where drawing and measuring images ([`images`](images.md)) is too slow, or where you need gradients.
To run a fitted model with the same call as the pixel pipeline, use [`observe.emulated`](observe.md).

## Choose the layers

| Layer | What it gives | You need |
|---|---|---|
| `fit_detection` | Detection probability; fitted alone on "selected into a sample", a selection function | True properties and conditions of all injections |
| `fit_measurement` | Joint distribution of the measured magnitudes, signal-to-noise, and size | The measured columns of detected objects |
| `fit_shapes` | Measured ellipticity, with PSF leakage and noise | Intrinsic, PSF, and measured ellipticities |
| `fit_shear_response` | Response $R$ of the ellipticity to shear | The same objects measured on images of opposite shear |
| `fit_shear_coupling` | How shear moves the measured quantities, and so what you select | As above, with the measured quantities |

Shear changes which galaxies are detected, because elongated galaxies are harder to detect.
To include that, give `fit_detection` the squared lensed ellipticity as the input `e_sq`.
Choose this or the coupling layer: in a model with a coupling layer, that layer holds the whole effect of shear on the sample.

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

Inputs are named columns in units you choose: true properties, survey conditions at each position, and blending features from `neighbour_features` (tested only on a catalog of detected neighbors).
`gamma` is the reduced shear here, while `observe.emulated` takes the shear.
`selection="sample"` draws detections; `"expected"` weights each object by its detection probability, which keeps the result differentiable.

- **Give the shape, response, and coupling layers every measured quantity you later cut or weight on.** Such a cut also selects on shape, and a layer that sees only true properties misses what that costs in shape noise ([study](../studies/shape-noise-of-weights.md)).
- **Name catalog limits in `limits`.** If the catalog keeps only $T > 0.5$ and stores $\log_{10}(T - 0.5)$, the shift under shear diverges at the limit. Give rows next to a limit zero weight, because the pairs there understate the shift.
- **Give the coupling layer few inputs.** With true magnitude, true size, and the measured quantities, fits with different seeds agree to 0.003 in the magnitude's shift per unit shear. With all 33 inputs they differ by 0.3 at $i > 23.5$.

## Validation

![Predicted lens-sample density against survey properties](../figures/transfer_sp_trends.png)

*Density of DES Y6 MagLim++ lens galaxies against survey properties, predicted without a fit to them (dashed).*

We trained on 20 million DES Y6 Balrog injections (Anbajagane et al. 2025) and tested on 5 million from other parts of the sky:

| Quantity | Emulator | Injections |
|---|---:|---:|
| Mean shear response | 0.8442 | 0.8431 ± 0.0008 |
| The same, weighted to the sky's population | 0.7483 | 0.7468 ± 0.0028 |
| Magnification response $\mathrm{d}\ln N/\mathrm{d}\kappa$ | 0.830 | 0.821 ± 0.009 |

- **Detection and photometry.** Completeness agrees within 0.0065 in every bin of true $i$. The median of measured minus true magnitude agrees within 0.007 mag for true $i < 23.5$.
- **Selected samples.** The total shear response, selection included, is within 1% of metadetect in each of the four tomographic bins.

`validation/validate_transfer.py` produces these numbers.

## Limitations

- **One survey per fit.** Ours describes DES Y6. Another survey needs a few million injections that span its conditions.
- **Faint end.** At $i \gtrsim 23.5$, medians are off by up to 0.03 mag (0.08 in $z$) and widths by up to 9%.
- **Stellar density.** The emulator predicts 6.9% fewer lens galaxies in the densest tenth of the sky, against 3.6% in the data. Balrog has the same flaw.
- **Lens magnification.** The response of MagLim++ is low in bins 1 (1.78 against 2.13 ± 0.11) and 2 (2.36 against 2.85 ± 0.20).
- **Cuts near a catalog limit.** A drawn catalog lacks the galaxies that shear would bring in from below the limit. For DES at shear 0.02, cut at $T > 0.53$: at $T > 0.505$ you lose 21% of the selection response. `selection.selected_sample` has no such restriction.
- **Unbounded weights.** The mixture leaves some probability where no real galaxy lies, so cap weights at the largest value that real objects take.
- **Blurred relations.** If one output closely follows the others, model its excess over the relation, as that study does.
- **Shapes.** At fixed inputs the variance of $e$ is right, but not its distribution. Shear enters to first order, and $R$ leaves out the multiplicative bias from blending.
