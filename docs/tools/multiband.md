# `images.multiband`: colors and PSFs of UNIONS' six bands

`narcissus.images.multiband_sampling` draws galaxies and stars with fluxes in the six UNIONS bands (`u, g, r, i, z, z2`).
`narcissus.images.multiband` says how the point-spread function (PSF) changes with an object's color, and measures a tile's PSF in every band from its stars.
Neither draws images: to draw a band, pass its fluxes and PSF to [`images.chip`](images.md#draw-many-objects-on-one-chip).

## Usage

```python
from narcissus.images.multiband import apply_chromatic_psf_shift, compute_chromatic_psf_shifts, extract_empirical_band_psfs
from narcissus.images.multiband_sampling import make_multiband_paired_arms, sample_multiband_tile

cat = sample_multiband_tile(tile_id="187.257", nx=2048, ny=2048, seed=42)
arms = make_multiband_paired_arms(cat, dg=0.02, include_rot90=True)   # the same objects under opposite shears

shifts = compute_chromatic_psf_shifts(cat.b_ln_true, cat.v_dcr_true, T_psf_arcsec2=0.17)
psfs = apply_chromatic_psf_shift(psf_r, *shifts)                      # one r-band PSF stamp per object

psfs = extract_empirical_band_psfs(images, sky_rms)                   # dicts by band, sky subtracted; needs "r"
```

## Method

- **Objects.** Blue and red galaxies follow Blanton & Roweis (2007), with separate colors for bulge and disk; stars follow the Pickles main sequence. Galaxies too faint to detect ($24.5 < r < 27.5$) and Galactic extinction are optional. Positions are Poisson unless you pass `cluster_pair_fraction > 0`.
- **Color and the PSF.** Each object carries two photon-weighted moments of its spectrum in MegaCam's `r.MP9602` filter, one for the wavelength dependence of seeing and optics, and one for atmospheric refraction. A linear model calibrated on 716 UNIONS exposures turns them into changes of size and ellipticity, applied to a PSF stamp to first order.
- **Empirical PSFs.** Compact, bright stars found in `r` are stacked at the same positions in every band, normalized within 12 pixels. The result is one PSF per band for the whole image. A band with fewer than three usable stars gets a round Moffat profile with a full width at half maximum of 0.75″.

## Validation

`tests/test_multiband.py` checks that:

- fluxes survive the conversion between nanomaggies, detector units, and microjanskys to $10^{-12}$;
- a color shift changes a PSF's size and ellipticity by the amounts asked for, to $5\times10^{-4}$ and $3\times10^{-4}$;
- the stacked PSFs of stars drawn in two bands return the PSFs that drew them, to 2% in size and 0.005 in ellipticity.

## Limitations

- The color model exists for the `r` band only.
