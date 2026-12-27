# `observe`: from a truth catalog to a measured one

`narcissus.observe` turns a truth catalog `c` into a measured catalog `c_hat`, through images, a learned emulator, or an analytic model.
The backends share one schema and keep the rows of `c`, so you can develop with a fast one and check against pixels.
Objects that aren't detected or selected keep their row and get `weight = 0`.

## Choose a backend

| Function | What it does | Use it for |
|---|---|---|
| `pixels.observe(c, cond, seed)` | Draws, coadds, and measures images ([`images`](images.md), [`measure`](measure.md)), then matches to the truth | The reference; not differentiable |
| `emulated.observe(c, cond, latents)` | Applies a fitted [`transfer`](transfer.md) model, with detection and cuts as smooth weights | Many catalogs, and gradients |
| `emulated.observe_sampled(c, cond, latents)` | The same, with drawn detections and hard cuts | Catalogs that look like data |
| `analytic.observe(c, cond, latents)` | Shear response, multiplicative bias, and Gaussian shape noise; detects everything | Tests of the later stages |

`closure.closure` compares two of these catalogs: completeness, residuals, shear and selection response, density trends, and angular power spectra.

For pixels, choose how to measure with `cond["measure"]`:

- `"shapepipe"` runs the UNIONS pipeline, PSF fit included ([`measure`](measure.md#run-shapepipe-on-simulated-images)). It needs `cond["coadd"] = "swarp"`.
- `"sep"` takes seconds and needs no container, but doesn't mask neighbors, so magnitudes and sizes are biased on blends. Use it to test the machinery, never to draw conclusions about photometry, blending, or shear.

## Usage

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

- **`c`** has `mag`, `hlr` (arcsec), `ra`, `dec`, `e_int` `(n, 2)`, `gamma` `(n, 2)`, and optionally `kappa`, `weight`, and types. Give magnitudes and sizes *before* lensing, because the backends magnify them. `gamma` is the shear, not the reduced shear.
- **`cond` for the emulator** has the `transfer` model, `e_psf`, and every condition the model was trained on.
- **`cond["selection"]`** maps a column to `(low, high)` or `(low, high, width)`.
- **`c_hat`** has `ra`, `dec`, `p_det`, `weight`, `mag`, `hlr`, `snr`, and `e` `(n, 2)`. From the emulator, the measured columns are those the model was trained on.
- **Spin-2 convention.** `pixels.observe` assumes IAU for `e_int` and `gamma` unless you set `cond["spin2"]`, and returns `e` in the same convention.

**For the shear response of a selected sample,** calibrate the model with `transfer.fit_shear_selection` or `transfer.fit_shear_coupling`.
Then $\mathrm{d}\left(\sum w e / \sum w\right)/\mathrm{d}\gamma$ by autodiff includes the selection response, and follows the cuts in `cond["selection"]`.

## Validation

We trained the emulator on `"python"` coadds measured with `"sep"`, and compared both on held-out galaxies.
This tests the emulator, not the realism of the measurement.

- **Detection and photometry**, 1,500 galaxies: completeness agrees within 0.036, median magnitude within 0.003 mag, and median size within 0.011″.
- **Clustering**, 100 HEALPix pixels at `nside` 32: the mean ratio of $C_\ell$ is 1.012.
- **Shear response**, 30,000 galaxies, one model for all cuts:

| Cut | $R_{\mathrm{sel}}$, pixels | $R_{\mathrm{sel}}$, emulator | Total $R$, pixels | Total $R$, emulator |
|---|---:|---:|---:|---:|
| None | −0.0586 ± 0.0074 | −0.0656 ± 0.0009 | 0.8568 ± 0.0086 | 0.8380 ± 0.0016 |
| `mag < 23.5` | −0.0582 ± 0.0073 | −0.0625 ± 0.0009 | 0.8594 ± 0.0086 | 0.8408 ± 0.0016 |
| `mag < 22.5` | −0.0464 ± 0.0071 | −0.0519 ± 0.0008 | 0.8702 ± 0.0084 | 0.8493 ± 0.0016 |
| `snr > 15` | −0.0329 ± 0.0076 | −0.0483 ± 0.0008 | 0.8814 ± 0.0089 | 0.8524 ± 0.0017 |

The emulator's total is low for every cut.
Without a cut it equals that of the training tiles, 0.8380 ± 0.0069, so that offset is scatter between the training and test tiles.

`validation/validate_observe_closure.py` and `tests/test_observe.py` reproduce these checks.
[`transfer`](transfer.md#validation) has the comparison on DES Y6 injections.

## Limitations

- The emulator copies `ra` and `dec` from the truth, and makes no spurious detections.
- `fit_shear_selection` has one slope for all objects, so it misses part of the change in $R_{\mathrm{sel}}$ at tight signal-to-noise cuts.
- `emulated.observe` applies a cut exactly only if it's the only one, acts on a measured output, and the shape layers don't take measured quantities. Otherwise each edge is a sigmoid of width 0.05 in the column's units, unless you give a `width`; the bias grows as its square.
