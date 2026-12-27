# `observe`: pixel oracle, learned emulator, and closure checks

`narcissus.observe` maps a truth catalog to a measured catalog through pixels or a learned emulator under one signature: `observe(c, cond, latents) -> c_hat`.
Output dicts keep rows aligned with `c` and carry `weight`, so shapes stay fixed inside JAX.

- `pixels.observe(c, cond, seed)` runs `images.injection.inject` (using per-pixel common random numbers for source shot noise across paired arms), `images.coaddition.coadd` (`backend=cond["coadd"]`: `"swarp"` or `"python"`), a measurement (`cond["measure"]`: `"shapepipe"` or `"sep"`), and `measure.match`. It multiplies input `c["weight"]` (when supplied) by the detection and cut indicators, and inverse-variance coadds multi-exposure PSF stamps for HSM shape estimation. Undetected or cut-rejected rows carry `weight = 0`.
- `emulated.observe(c, cond, latents)` evaluates `cond["transfer"]`, magnifies `c` by `1 / ((1 - kappa)^2 - |gamma|^2)`, derives `e_sq` and `e_dot_psf` from `transfer.lensed_ellipticity` when requested by a layer, and sets `weight` to detection probability times selection probability (`transfer.measurement_marginal_cdf` for a 1D cut on a measured output, soft sigmoid edges otherwise). When `model.detection.ellipticity_slope` is calibrated with `transfer.fit_shear_selection`, `weight` depends smoothly on the measured shape `e` (and therefore on `gamma`), so total response `d<weight * e>/d gamma / <weight>` includes selection response by autodiff and moves with `cond["selection"]`. `emulated.observe_sampled` draws hard Bernoulli detections and hard cuts from the same latents.
- `closure.closure(oracle_table, emulated_table, *, bins)` checks completeness, calibration, residual medians and 16–84% half-widths, mean shear and selection responses with influence-function standard errors and per-pair scatter (paired arms or `gamma` regression), condition density trends, and curved-sky HEALPix $C_\ell$ ratios through `fields.sht`. We use HEALPix because survey-scale tests run on curved, masked footprints matching `fields.sht` and `observe.selection`.

To measure as the survey does, use `"shapepipe"`: it runs the UNIONS pipeline, PSF fit included ([`measure`](measure.md#run-shapepipe-on-simulated-images)).
`"sep"` takes seconds and needs no container, but it's for quick tests of the machinery only.
It doesn't mask neighbors, so its magnitudes and sizes are biased on blends: don't draw conclusions about photometry, blending, or shear from it.

## Schema and usage

Both observers use one schema:

- `c`: `mag`, `hlr` (arcsec), `e_int` `(n, 2)`, `gamma` `(n, 2)` (the shear, not the reduced shear), optional `kappa`, `ra`, `dec`, `object_type`, `morph_type`, and extra numeric model inputs (keep `c` pure arrays when calling `emulated.observe`).
- `cond` (emulated): `transfer`, `e_psf` `(2,)` or `(n, 2)`, optional `selection` mapping columns to `(lo, hi)` or `(lo, hi, width)`, optional `features(c_lensed, cond)`, and condition columns.
- `cond` (pixels): `survey`, `band`, `coadd`, `measure`, optional `bg`, `selection`, `spin2` (defaults to `"IAU"`; `pixels.observe` also accepts a `TruthCatalog` or a NumPy dict carrying `spin2`), and `renderer` (`"batched"` by default; `"galsim"` for profiles other than Sérsic or PSFs other than a `PsfExField`). `pixels.observe` validates `ObjectType`/`MorphType` consistency through `TruthCatalog` and returns `e` in the same `Spin2Convention` as `c`.
- `c_hat`: `ra`, `dec`, `p_det`, `weight`, measured columns (`mag`, `hlr`, `snr`), and `e` `(n, 2)`.

```python
import jax
from narcissus.observe import closure, emulated, pixels

c_hat_oracle = pixels.observe(
    c_truth, {"survey": survey_cond, "band": "cfis_megacam_r", "coadd": "python", "measure": "sep"}, seed=42,
)
cond = {"transfer": model, "depth": 24.5, "psf_fwhm": 0.70, "e_psf": [0.015, -0.010], "selection": {"mag": (None, 23.5)}}
latents = emulated.draw_latents(jax.random.key(0), cond, n=len(c_truth["mag"]))
c_hat_smooth = emulated.observe(c_truth, cond, latents)
report = closure.closure(c_hat_oracle, c_hat_smooth, bins=10, truth=c_truth)
```

Recipes call `cond["observe"](c, cond, latents["observe"])` to swap between the emulator and the pixel oracle.

## Validation

Run `OMP_NUM_THREADS=2 pytest --jaxtyping-packages=narcissus.observe,beartype.beartype tests/test_observe.py tests/test_transfer.py tests/test_selection.py` and `OMP_NUM_THREADS=2 python validation/validate_observe_closure.py`.

- **Shapes and gradients:** `jax.eval_shape` matches across `emulated.observe`, `emulated.observe_sampled`, and `pixels.observe`. `check_grads` passes (`rtol = 1e-4`) for summed `weight` against 1D/2D cuts, `kappa`, and `depth`, and for `<weight * e> / <weight>` against `gamma` across cuts. $\mathrm{d}\mathbb{E}[N]/\mathrm{d}m_{\mathrm{cut}}$ matches 256-draw hard-cut finite differences within 5%.
- **Synthetic closure, with `python` and `sep` as the oracle:** Trained on 8,000 clustered galaxies plus 48,000 paired shear-arm galaxies ($\Delta\gamma = 0.03$, 21,869 matched) and tested on 1,500 held-out galaxies, `emulated.observe` reaches AUC 0.980, ECE 0.024, completeness max $|\Delta|$ of 0.036, magnitude median diff $-0.003$ mag (width within 2.9%), `hlr` median diff $+0.011$ arcsec (width within 2.0%), and depth, PSF, and blending trends within 0.027. Across 100 HEALPix pixels (`nside = 32`, 4,017 galaxies, `mag < 23.5`), selected fractions match (0.556 vs 0.557) with $C_\ell$ mean ratio 1.012.
- **CRN shot noise:** On 4 ring-pair tiles (2,000 galaxies), per-pixel common random numbers for source shot noise reduce per-pair response MAD from 0.589 to 0.188 and standard deviation from 0.995 to 0.658.
- **Shear and selection response:** We train the shear sample's `Detection` layer on detected galaxies with valid HSM shapes, fit `fit_shear_response` with `hidden = (16,)` and `weight_decay = 3e-3` on all 2-arm matched pairs, and calibrate `Detection.ellipticity_slope` with `fit_shear_selection`. On 30,000 held-out galaxies in 90-degree-rotated pairs (13,493 matched, no refit between cuts; training oracle $R_\gamma = 0.9042 \pm 0.0039$, $R_{\mathrm{sel}} = -0.0662 \pm 0.0057$, $R_{\mathrm{total}} = 0.8380 \pm 0.0069$):
  - **No cut:** oracle $R_\gamma = 0.9155 \pm 0.0046$, $R_{\mathrm{sel}} = -0.0586 \pm 0.0074$, $R_{\mathrm{total}} = 0.8568 \pm 0.0086$ vs emulated $R_\gamma = 0.9036 \pm 0.0011$, $R_{\mathrm{sel}} = -0.0656 \pm 0.0009$, $R_{\mathrm{total}} = 0.8380 \pm 0.0016$ (autodiff $0.8381$).
  - **`mag < 23.5`:** oracle $R_\gamma = 0.9176 \pm 0.0046$, $R_{\mathrm{sel}} = -0.0582 \pm 0.0073$, $R_{\mathrm{total}} = 0.8594 \pm 0.0086$ vs emulated $R_\gamma = 0.9033 \pm 0.0011$, $R_{\mathrm{sel}} = -0.0625 \pm 0.0009$, $R_{\mathrm{total}} = 0.8408 \pm 0.0016$ (autodiff $0.8408$).
  - **`mag < 22.5`:** oracle $R_\gamma = 0.9166 \pm 0.0046$, $R_{\mathrm{sel}} = -0.0464 \pm 0.0071$, $R_{\mathrm{total}} = 0.8702 \pm 0.0084$ vs emulated $R_\gamma = 0.9012 \pm 0.0012$, $R_{\mathrm{sel}} = -0.0519 \pm 0.0008$, $R_{\mathrm{total}} = 0.8493 \pm 0.0016$ (autodiff $0.8493$).
  - **`snr > 15`:** oracle $R_\gamma = 0.9144 \pm 0.0047$, $R_{\mathrm{sel}} = -0.0329 \pm 0.0076$, $R_{\mathrm{total}} = 0.8814 \pm 0.0089$ vs emulated $R_\gamma = 0.9007 \pm 0.0013$, $R_{\mathrm{sel}} = -0.0483 \pm 0.0008$, $R_{\mathrm{total}} = 0.8524 \pm 0.0017$ (autodiff $0.8524$).

  $R_{\mathrm{sel}}$ agrees within $1\sigma$ on no cut, `mag < 23.5`, and `mag < 22.5` (and $1.6\sigma$ with training error on `snr > 15`), and `R_total` agrees within $1.9\sigma$ with training error on no cut and both magnitude cuts. The remaining $-0.012$ to $-0.015$ offset in $R_\gamma$ tracks the $-0.011$ finite-sample split between the 96-tile training oracle ($0.9042 \pm 0.0039$) and the 60-tile held-out oracle ($0.9155 \pm 0.0046$) plus a $-0.003$ cut-slope residual.

## Limitations

- `pixels.observe` takes an integer `seed` and isn't differentiable.
- `emulated.observe` passes `ra` and `dec` through unchanged and omits centroid noise and spurious detections.
- `fit_shear_selection` models the ellipticity-squared sensitivity of selection with a single scalar slope $\beta$, which slightly under-predicts the drop in $|R_{\mathrm{sel}}|$ at tight high-SNR cuts (`snr > 15`).
- Multi-column cuts use sigmoid edges of width `spec[2]` (default 0.05), adding $O(\mathrm{width}^2)$ bias.
