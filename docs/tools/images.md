# `images`: drawing, injection into real exposures, coaddition

`narcissus.images` turns catalog rows into pixels.
`inject` renders a [`TruthCatalog`](contracts.md) into real single-epoch CCD exposures (Balrog-style) or into synthetic backgrounds, one exposure at a time.
It adds the sources' photon noise and saturation, and on a synthetic background the chip's white noise, `noise_var` in [`surveys`](surveys.md).
It convolves each source with the point-spread function (PSF) at its position.
It draws with C++ GalSim, or with `renderer="batched"` through [`chip`](#draw-many-objects-on-one-chip), about 250 times faster.
`coadd` stacks exposures onto the UNIONS tile grid with `backend="swarp"` (external SWarp) or `backend="python"` (a bilinear inverse-variance stack in NumPy/SciPy), and `coadd_psf_stamps` returns the matching coadd PSF, including the size change from resampling.

## Usage

```python
from narcissus.images import inject_arms, coadd
from narcissus.survey.surveys import load_tile_conditions

cond = load_tile_conditions("253.246", root=image_sims_root)               # real exposures + PSFEx
images = inject_arms({"noshear": t0, "1p": tp, "1m": tm}, cond, bg="real")  # dict of ImageSet
tile = coadd(images["noshear"], cond, outdir="coadds/", container=sif)    # science + weight FITS
```

To inject into a simulated sky instead of the real one, pass `bg="synthetic"`.
To run every step while injecting nothing, as a null, pass `dark=True`.
`inject` flags objects it can't render and never drops them.
Pass `nproc` to draw that many chips at once; the pixels stay the same, up to float32 rounding with the batched renderer.

## Draw many objects on one chip

`images.chip` adds point sources and Sérsic galaxies (single- or multi-component) to an array, each with the PSF of its own position, at about 0.1 ms per object on one core against 25 to 40 ms for GalSim.

```python
from narcissus.images.chip import ChipDrawer, stamp_index

drawer = ChipDrawer(header, model.basis, model.frame)         # a chip's header and its PsfExModel
light = np.zeros((4612, 2048), np.float32)
drawer.add(light, x, y, flux, stamp_index(mag, hlr), sersic=(hlr, n, g1, g2))        # galaxies, 1-based pixels
drawer.add(light, x_star, y_star, flux_star, np.zeros(len(x_star), int))             # stars
```

The light is noiseless; you add the sky, noise, and saturation.
Any PSF that is a sum of basis images times PSFEx's polynomial terms works.
Pass `distortion`, one shear and growth `(g1, g2, dT/T)` per object, to give each object a PSF slightly different from the model's.
`inject` with `renderer="batched"` and the [PSF leakage simulations](https://github.com/cailmdaley/narcissus/tree/main/validation/leakage_sims) both draw this way.
Galaxies are cut at stamps of 65, 129, or 255 pixels, which loses 0.3% of the light at $r = 21$ to 23; `inject` ignores `gsparams` when it draws this way, and uses `stamp_max` only to decide how far off the chip an object may lie.
Use GalSim for truncated profiles and any other PSF.
To draw stamps yourself, or to differentiate them, call the engine beneath, [`images.fast_jax`](fast_jax.md).

## Turn a chip into one as CFHT delivers it

A pipeline that finds cosmic rays and builds weight maps itself needs the sky level, its noise, and the cosmic rays.
`as_delivered` adds them to a noise-free chip and returns integers in ADU, clipped at MegaCam's ceiling:

```python
from narcissus.images import as_delivered, cosmic_rays, sky_level, sky_photon_noise

rays = rms * cosmic_rays(library, rng)                         # one chip's worth of real cosmic rays
sky_noise = sky_photon_noise(rms, rng, light.shape)            # photons of the sky and read noise
normal = rng.standard_normal(light.shape)                      # for the photon noise of the sources
chip = as_delivered(light, rms, sky_level(rms), normal, rays, sky_noise=sky_noise)
```

`rms` is the chip's white noise in ADU, the square root of [`noise_var`](surveys.md) in the exposure table.
Don't use the scatter of blank pixels, which also contains the galaxies too faint to detect.
`sky_level` returns the sky that explains this noise, at the one gain that holds for delivered images, 1.53 electrons per ADU.
The gains in the header belong to the raw images.
`sky_photon_noise` counts photons, so its noise is skewed as on a real chip (skewness 0.04 to 0.06 in UNIONS $r$).
A sky estimate such as 2.5 median − 1.5 mean depends on that skewness.
If you leave `sky_noise` out, the sky's noise is Gaussian.
Pass the same `sky_noise`, `normal`, and `rays` for another shear, and the images keep their noise and their cosmic rays.
For a pair of images whose noise cancels, `paired_sky_noise` returns the partner of a `sky_noise`, with the same skewness.
`library` is a file of real cosmic rays cut from 32 UNIONS exposures (`cosmic_rays.npz`, not in this repository).
To draw whole blocks this way, pass `delivered="cosmic_rays.npz"` to [`five_band.draw_five_band_block`](bands.md), and set `exposure_masking: weightmask` in ShapePipe's run config.

## Validation

- **Gain and sky level** on 480 amplifiers of six real exposures: `sky_level` of the measured white noise gives 0.997 of the measured sky, with 3% scatter between amplifiers. On ten drawn chips, faint galaxies included, the scatter of the pixels is 0.997 of the real chips'.
- **Noise of `inject` on a synthetic background**, one real chip redrawn with SKiLLS galaxies to r = 27 and stars: its blank pixels, faint galaxies included, scatter by 12.175 ADU against 12.212 ADU on the real chip.
- **`as_delivered` through ShapePipe's `weightmask`**, four drawn chips beside eight real ones: `weightmask` claims 0.980 to 1.022 of the measured noise on drawn chips and 0.988 to 1.004 on real ones, and finds 379 to 986 cosmic rays per chip against 375 to 851. It finds 98% of the rays drawn.
- **False cosmic rays**, on exposures drawn without any: `weightmask` flags 65 spots per chip in the noisy wings of the raw PSFEx models and 2.3 with smooth wings, in median seeing. In 23 exposures with seeing from 0.42 to 0.83″, 1 in 24,000 galaxies brighter than r = 24.5 has a spot within 3 pixels of its center, and at worst 1 in 7,000.
- **Shear bias with `weightmask`** and cosmic rays drawn in, against the exposures' delivered flags without rays: on 20 simulated tiles $m$ differs by $(-2.7\pm2.3)\times10^{-3}$, the response by $0.001\pm0.001$, and 0.69 ± 0.05% fewer galaxies are selected.
- **Injection off, and `dark=True`**: bit-identical to the real exposures.
- **Noiseless injection** on a blank CCD: centroid rms 0.00488 px, maximum flux error 0.0313%.
- **Against `MultiBand_ImSim`**, the UNIONS image-simulation code, on 20 blended SKiLLS tiles with matched physics: isolated-galaxy shear bias $m_{\mathrm{iso}} = -16.96\pm3.84$ against $-16.57\pm3.82\times10^{-3}$, a paired difference of $-0.40\pm1.60\times10^{-3}$ ($-0.25\sigma$).
- **Full ShapePipe on tile 253.246** against `MultiBand_ImSim`: 99.43% of weak-lensing galaxies matched within 0.3″, $\Delta F/F = -3.0\times10^{-5}$.
- **Batched renderer against GalSim** on three real chips, 176 galaxies of $r = 20$ to 24.5 each: pixels differ by at most $3\times10^{-4}$ of a galaxy's peak (0.11 ADU at $r > 21$, where the noise is 12 ADU), the mean ellipticity by less than $10^{-7}$, and the shear response by $(3.4\pm1.0)\times10^{-7}$. Stars differ by up to 0.1% of their peak.
- **`coadd_psf_stamps`** against analytic moments of five elliptical Gaussians: size and ellipticity within $5\times10^{-10}$.

`validation/validate_coadd_psf.py` checks the coadd PSF; the unit checks are in `tests/test_slice1_inject.py`.

## Limitations

- `inject` and `coadd` aren't differentiable.
- `inject` reads UNIONS MegaCam exposures and PSFEx models through [`surveys`](surveys.md); other surveys need their own loader.
- `coadd` supports `backend="swarp"` and `backend="python"` (bilinear inverse-variance stack, without Lanczos-3 resampling); we haven't compared `coadd_psf_stamps` with stars on a real SWarp coadd.
