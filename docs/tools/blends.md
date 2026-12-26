# `blends`: galaxies that the ground sees as one

A lightcone gives every galaxy its own row, but a ground-based image merges close pairs into one detection.
`narcissus.observe.blends` merges those rows in a catalog, without drawing pixels, so that counts, colors, photometric redshifts, and magnification include unrecognized blends.
To study the *shapes* of blends, draw images instead: the shear of a hidden neighbor doesn't follow its light.

A companion $\Delta m$ magnitudes fainter than its neighbor, at separation $\theta$, gets its own detection with probability

$$p = \left[1 + \left(\frac{\theta}{\theta_{1/2}}\right)^{-1/w}\right]^{-1}, \qquad \theta_{1/2} = 1.51\, e^{\,0.227\,\Delta m - 0.085\,(m - 23)}\,\sqrt{\mathrm{FWHM}^2 + 0.6^2 + (0.108\, r_{\rm h})^2},$$

with angles in arcsec, $w = 0.104$, $m$ the companion's magnitude, $r_{\rm h}$ the brighter galaxy's half-light radius, and 0.6 arcsec the width of the filter that UNIONS detects with.
At 0.7 arcsec seeing, the images split half of equally bright pairs of r = 23 at 1.4 arcsec.

## Usage

```python
import numpy as np
from narcissus.observe import blends

host = blends.merge_unresolved(ra, dec, mag_r, hlr, psf_fwhm=0.7, rng=np.random.default_rng(1))
own = host == np.arange(len(host))                       # rows that keep a detection
flux = blends.merged_sum(host, flux_ugriz)[own]          # fluxes of the merged detections
z = blends.merged_mean(host, flux_ugriz[:, 2], z_true)[own]   # light-weighted redshift
```

`psf_fwhm` can hold one value per galaxy, for seeing that varies over the sky.
Include galaxies about 2.5 magnitudes fainter than your sample, then add noise and cut the merged fluxes at your depth.

![Pairs detected as two galaxies against separation, and the share of detections that hide a companion against seeing](../figures/blends_sky.png)

Points are eight UNIONS r-band fields that Euclid's public images resolve; companions are brighter than r = 24.5.
To reproduce the figure, run `sky.py` for each field and then `figure.py`, as [`validation/blends`](https://github.com/cailmdaley/narcissus/tree/main/validation/blends) explains.

## Validation

The five numbers come only from 20,000 pairs drawn with [`chip`](images.md) and detected with SEP at UNIONS's settings.
The rule was then compared with real sky, for galaxies of r = 20 to 24 and companions 0.5 to 2 arcsec away with at least a tenth of their light.

- **Four fields kept for the last test:** the rule gives 1.00 ± 0.05 times the observed share of detections that hide a companion brighter than r = 24.5 (4.6%). The worst field gives 0.88, and other ways of counting pairs on the sky give 0.92 to 1.07. The fraction of pairs split agrees within 0.04 at every separation.
- **Light:** a merged detection holds 0.97 to 1.02 of the sum of its members' flux.
- **Drawn images** of the same fields hide 0.99 times as many companions as the sky.

## Limitations

- The rule merges; it doesn't follow what noise hides beyond r = 24.5. Including companions fainter than r = 24.5, it finds 0.89 of the hidden ones, and 0.79 in the worst field.
- Euclid merges the closest pairs too, so the observed shares are lower limits.
- SEP stands in for ShapePipe's detection, and the numbers hold for UNIONS's r-band depth and filter. For another survey, refit them with `validation/blends/pairs.py`.
- [`clustering`](clustering.md) places galaxies at random inside a map pixel, so a lightcone lacks the physically associated pairs that Euclid sees at 1 arcsec.
- Which galaxies merge is discrete, so the operator isn't differentiable.
