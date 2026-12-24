# `psf_leakage`: galaxy shapes that follow their PSF model and its error

A survey measures each galaxy with a PSF model fitted to noisy stars, so part of the PSF ends up in the shape.
`narcissus.observe.psf_leakage` adds that leakage to a catalog, exposure by exposure, with coefficients read from image simulations in which ShapePipe makes the leakage itself.
Use it to test leakage estimators on survey-sized areas without drawing images.

In exposure $i$, a galaxy whose PSF model has ellipticity $p_i$ and size $T_i$ takes

$$\alpha\, p_i + \beta\, r_i\, (p_i^{\rm true} - p_i) + \eta\, p_i\, (T_i^{\rm true} - T_i)/T_i, \qquad r_i = \frac{v_i}{1 + 1.5\,(10\, v_i/\mathrm{SN})^2}, \quad v_i = (T_{\rm gal}/T_i)^{-0.8}.$$

The shape is the mean over exposures, each weighted by its sky weight times $(T_{\rm gal} + T_i)^{-3}$, the shape information it holds.
Sharp exposures therefore count more, and a small galaxy follows an error more than a large one.
$\mathrm{SN}$ is the flux over its error, as the survey's catalogs cut it, not ShapePipe's `NGMIX_SNR`.

## Usage

```python
from narcissus.observe.psf_leakage import average_exposures, leakage, leakage_terms

# fitted, true: rows (g1, g2, T [arcsec^2]) of the PSF, one per galaxy and exposure; galaxy: which galaxy each row is
terms = leakage_terms(fitted, true, sky_weight, galaxy, size, snr)          # (n, 2, 3); size = T_gal / T_psf
e = e_sheared + leakage(terms, [0.0, 1.16, 0.52], shear_response=0.75)      # alpha, beta, eta before calibration
p_catalog = average_exposures(fitted, sky_weight, galaxy, n)                # the PSF a catalog lists
```

To fit PSFs to the mock stars, call `fit_chips` for one polynomial per chip, or ShapePipe's own interpolation as `validation/leakage_sims/mock_closure.py` does.
Use ShapePipe's for v2.1.0 and later: a polynomial without a prior follows variation across a chip that ShapePipe leaves out, so its PSF errors are too small.

![Response of shapes to a PSF error against galaxy size, for three ranges of signal-to-noise](../figures/psf_leakage_response.png)

Points are 17.1 million simulated shapes, after calibration; lines are the formula.
To reproduce the numbers and the figure from the simulated catalogs, run `response_fit.py COEFFICIENTS.json` and `response_figure.py COEFFICIENTS.json OUT.png` in [`validation/leakage_sims`](https://github.com/cailmdaley/narcissus/tree/main/validation/leakage_sims).

## Validation

- **Size and signal-to-noise:** one coefficient, $\beta = 1.16 \pm 0.01$, describes 48 cells with a typical miss of 0.05 where the points are precise ($\chi^2 = 106$ for 47). The formula is worst for the smallest galaxies at $\mathrm{SN} < 13$, which respond by 0.80 ± 0.05 where it says 0.66.
- **Another set of simulations:** a direct regression on 150 separate tiles gives $\beta = 1.15 \pm 0.10$ for calibrated shapes and no $\alpha$ in the lensing sample (−0.002 ± 0.006).
- **The estimators:** on 17 fields, `mock_closure.py` moves $\beta$ from four star-based estimators as the images do, within 0.01 ± 0.02 for each, with nothing tuned.
- **The real sky:** on 2.8 million UNIONS galaxies measured with two PSF models, the formula removes most of the trend with uneven seeing. Real shapes respond 8 ± 1% less than it says, and only 2% of that is explained by their lower shear response.

## Limitations

- $\alpha$ depends on selection. Galaxies found in all four draws of the simulations have $\alpha = -0.045 \pm 0.004$, all of it from faint ones, while a sample that each image selects for itself has −0.004 ± 0.003. Pass the $\alpha$ of the sample you mock.
- The response is linear in the PSF error. In the one half-field with very large errors, the largest few percent moved shapes by a third less than the small ones.
- The coefficients come from ShapePipe's ngmix shapes in the $r$ band. Other shape codes need their own.
- The model has no chromatic or brighter-fatter effect.
