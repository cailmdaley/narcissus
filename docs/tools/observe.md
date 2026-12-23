# `observe`: pixel oracle, learned emulator, and closure checks

`narcissus.observe` maps a truth catalog to a measured catalog through pixels or a learned emulator under one signature: `observe(c, cond, latents) -> c_hat`.
Output dicts keep rows aligned with `c` and carry `weight`, so shapes stay fixed inside JAX.

- `pixels.observe(c, cond, seed)` runs `images.injection.inject` (using per-pixel common random numbers for source shot noise across paired arms), `images.coaddition.coadd` (`backend=cond["coadd"]`: `"swarp"` or `"python"`), a measurement adapter (`cond["measure"]`: `"shapepipe"`, `"sextractor"`, `"sep"`, `"metadetect"`, or `"genshear"`), and `measure.match`. It multiplies input `c["weight"]` (when supplied) by the detection and cut indicators, and inverse-variance coadds multi-exposure PSF stamps for HSM shape estimation. Undetected or cut-rejected rows carry `weight = 0`.
- `emulated.observe(c, cond, latents)` evaluates `cond["transfer"]`, magnifies `c` by `1 / ((1 - kappa)^2 - |gamma|^2)`, derives `e_sq` and `e_dot_psf` from `transfer.lensed_ellipticity` when requested by a layer, and sets `weight` to detection probability times selection probability (`transfer.measurement_marginal_cdf` for a 1D cut on a measured output, soft sigmoid edges otherwise). When `model.detection.ellipticity_slope` is calibrated with `transfer.fit_shear_selection`, `weight` depends smoothly on the measured shape `e` (and therefore on `gamma`), so total response `d<weight * e>/d gamma / <weight>` includes selection response by autodiff and moves with `cond["selection"]`. `emulated.observe_sampled` draws hard Bernoulli detections and hard cuts from the same latents.
- `closure.closure(oracle_table, emulated_table, *, bins)` checks completeness, calibration, residual medians and 16–84% half-widths, mean shear and selection responses with influence-function standard errors and per-pair scatter (paired arms or `gamma` regression), condition density trends, and curved-sky HEALPix $C_\ell$ ratios through `fields.sht`. We use HEALPix because survey-scale tests run on curved, masked footprints matching `fields.sht` and `observe.selection`.

## Schema and usage

Both observers use one schema:

- `c`: `mag`, `hlr` (arcsec), `e_int` `(n, 2)`, `gamma` `(n, 2)`, optional `kappa`, `ra`, `dec`, and extra model inputs.
- `cond` (emulated): `transfer`, `e_psf` `(2,)` or `(n, 2)`, optional `selection` mapping columns to `(lo, hi)` or `(lo, hi, width)`, optional `features(c_lensed, cond)`, and condition columns.
- `cond` (pixels): `survey`, `band`, `coadd`, `measure`, optional `bg`, `selection`, and `renderer` (`"batched"` by default; `"galsim"` for profiles other than Sérsic or PSFs other than a `PsfExField`).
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

- **Fixture oracle (`tests/fixtures/one_tile`, 500 objects, 3 overlapping exposures with zeropoints 30.00, 29.96, 30.04):** `pixels.observe` with real `SWarp 2.41.5` and `SExtractor 2.25.0` (+ HSM shapes) detects 108 objects in 9.58 s (median Kron magnitude residual $+0.0680$ mag, MAD $0.0790$ mag, $r(e_1) = 0.9056$, $r(e_2) = 0.9215$), compared with 107 objects in 14.59 s for `python` + `sep` (Jaccard overlap 0.9907, $+0.0705$ mag, MAD $0.0566$ mag, $r(e_1) = 0.8987$, $r(e_2) = 0.9280$).
- **Real UNIONS MegaCam tile (`253.246`, 8 real exposures, 58 CCDs, $10{,}000 \times 10{,}000$ coadd, `bg="real"`):** Injecting 250 synthetic galaxies ($r \in [19.5, 24.0]$) through `pixels.observe(..., coadd="swarp", measure="sextractor")` on Nibi completes in 177.9 s on 8 CPU cores, detecting 246/250 galaxies (243 with HSM shapes), with median Kron residual $+0.0479$ mag (MAD $0.0535$ mag) and shape correlations $r(e_1) = 0.8273$, $r(e_2) = 0.8327$.
- **Real-binary multi-exposure closure (`validation/validate_observe_real_pixels.py --workers 16` on Nibi):** We train a `TransferModel` on 6,000 clustered galaxies plus 24,000 paired shear-arm galaxies ($\Delta\gamma = 0.03$, 11,636 matched) across 3-exposure dithered tiles processed with real `SWarp` + `SExtractor`, and test on 3,000 held-out galaxies and 16,000 held-out ring-pair galaxies (7,674 matched). The emulator reaches AUC 0.9868, ECE 0.0101, completeness max $|\Delta|$ of 0.0170 (0.5617 vs 0.5603), magnitude median diff $-0.0100$ mag (width within 3.0%), `hlr` median diff $-0.0034$ arcsec (width within 3.1%), and `snr` width within 0.1%. Across all four cuts without refitting, emulated $R_{\mathrm{total}}$ matches the real `SWarp` + `SExtractor` oracle within $1.3\sigma$ and agrees with autodiff to $10^{-4}$:
  - **No cut:** oracle $R_\gamma = 0.8974 \pm 0.0064$, $R_{\mathrm{sel}} = -0.0656 \pm 0.0092$, $R_{\mathrm{total}} = 0.8318 \pm 0.0112$ vs emulated $R_{\mathrm{total}} = 0.8467 \pm 0.0020$ (autodiff $0.8467$, $z = +1.31$).
  - **`mag < 23.5`:** oracle $R_\gamma = 0.9009 \pm 0.0066$, $R_{\mathrm{sel}} = -0.0536 \pm 0.0091$, $R_{\mathrm{total}} = 0.8473 \pm 0.0112$ vs emulated $R_{\mathrm{total}} = 0.8514 \pm 0.0020$ (autodiff $0.8515$, $z = +0.36$; $R_{\mathrm{sel}} = -0.0544$, $z = -0.09$).
  - **`mag < 22.5`:** oracle $R_\gamma = 0.8988 \pm 0.0066$, $R_{\mathrm{sel}} = -0.0346 \pm 0.0084$, $R_{\mathrm{total}} = 0.8642 \pm 0.0106$ vs emulated $R_{\mathrm{total}} = 0.8636 \pm 0.0021$ (autodiff $0.8636$, $z = -0.06$; $R_{\mathrm{sel}} = -0.0425$, $z = -0.94$).
  - **`snr > 15`:** oracle $R_\gamma = 0.9012 \pm 0.0064$, $R_{\mathrm{sel}} = -0.0446 \pm 0.0084$, $R_{\mathrm{total}} = 0.8566 \pm 0.0106$ vs emulated $R_{\mathrm{total}} = 0.8615 \pm 0.0021$ (autodiff $0.8615$, $z = +0.45$; $R_{\mathrm{sel}} = -0.0459$, $z = -0.16$).

  Running `python` + `sep` on the same 3-exposure clustered tiles reveals two real-pipeline effects: bilinear resampling in `_coadd_python` broadens the dithered PSF and lowers $R_\gamma$ by $0.02\text{--}0.03$ ($0.8789\text{--}0.8671$ vs $0.8974\text{--}0.9012$ with SWarp Lanczos-3), and `sep` omits SExtractor's `MASK_TYPE CORRECT` neighbor masking, biasing blended Kron magnitudes by $-0.21$ mag and inflating magnitude and HLR 16–84% half-widths by $3.4\times$ ($0.57$ vs $0.17$ mag) and $7.2\times$ ($0.72$ vs $0.10$ arcsec).

![Real-pixel SWarp + SExtractor closure against observe.emulated and python + sep](../figures/observe_real_pixels.png)
- **Shapes and gradients:** `jax.eval_shape` matches across `emulated.observe`, `emulated.observe_sampled`, and `pixels.observe`. `check_grads` passes (`rtol = 1e-4`) for summed `weight` against 1D/2D cuts, `kappa`, and `depth`, and for `<weight * e> / <weight>` against `gamma` across cuts. $\mathrm{d}\mathbb{E}[N]/\mathrm{d}m_{\mathrm{cut}}$ matches 256-draw hard-cut finite differences within 5%.
- **Synthetic closure:** Trained on 8,000 clustered galaxies plus 48,000 paired shear-arm galaxies ($\Delta\gamma = 0.03$, 21,869 matched) and tested on 1,500 held-out galaxies, `emulated.observe` reaches AUC 0.980, ECE 0.024, completeness max $|\Delta|$ of 0.036, magnitude median diff $-0.003$ mag (width within 2.9%), `hlr` median diff $+0.011$ arcsec (width within 2.0%), and depth, PSF, and blending trends within 0.027. Across 100 HEALPix pixels (`nside = 32`, 4,017 galaxies, `mag < 23.5`), selected fractions match (0.556 vs 0.557) with $C_\ell$ mean ratio 1.012.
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
