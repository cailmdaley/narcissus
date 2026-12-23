# `images`: rendering, injection into real exposures, coaddition

`narcissus.images` turns catalog rows into pixels.
`render` draws postage stamps convolved with the point-spread function (PSF) and integrated over pixels.
It uses C++ GalSim by default, JAX-GalSim, or [`fast_jax`](fast_jax.md) for batched differentiable general-Sérsic rendering (`n` in `[0.3, 6.2]`) with any GalSim PSF.
`inject` renders a [`TruthCatalog`](contracts.md) into real single-epoch CCD exposures (Balrog-style) or into synthetic backgrounds, one exposure at a time.
It adds the sources' photon noise and saturation, and on a synthetic background the chip's white noise, `noise_var` in [`surveys`](surveys.md).
The paired shear arms from [`sampling`](sampling.md) share their random numbers.
It draws with C++ GalSim, or with `renderer="batched"` through [`chip`](#draw-many-objects-on-one-chip), 600 times faster.
For colors and PSFs in the six UNIONS bands, see [`images.multiband`](multiband.md).
`coadd` stacks exposures onto the UNIONS tile grid with `backend="swarp"` (external SWarp) or `backend="python"` (a bilinear inverse-variance stack in NumPy/SciPy), and `coadd_psf_stamps` returns the matching coadd PSF, including the size change from resampling.

## Usage

```python
from narcissus.images import GalaxyParams, PsfSpec, render_stamp, render_batch, inject_arms, coadd
from narcissus.survey.surveys import load_tile_conditions

psf = PsfSpec(kind="moffat", fwhm=0.65, beta=3.5)
gal = GalaxyParams(profile="exponential", flux=100.0, hlr=0.5, g1=0.02, g2=0.0, mu=1.02)
stamp = render_stamp(gal, psf, nx=48, ny=48, scale=0.187)                   # C++ GalSim
stamps = render_batch("exponential", columns, psf, nx=48, ny=48, scale=0.187,
                      backend="jax", fft_size=128)                         # vmap; jit/grad-able

cond = load_tile_conditions("253.246", root=image_sims_root)               # real exposures + PSFEx
images = inject_arms({"noshear": t0, "1p": tp, "1m": tm}, cond, bg="real")  # dict of ImageSet
tile = coadd(images["noshear"], cond, outdir="coadds/", container=sif)    # science + weight FITS
```

To inject into a simulated sky instead of the real one, pass `bg="synthetic"`.
To run every step while injecting nothing, as a null, pass `dark=True`.
`inject` flags objects it can't render and never drops them.
Pass `nproc` to draw that many chips at once; the pixels stay the same, up to float32 rounding with the batched renderer.
On the JAX backend, set `fft_size` to a fixed power of two; for galaxies with a half-light radius above 1 arcsec, use at least 128.

## Draw many objects on one chip

`images.chip` adds point sources and Sérsic galaxies to an array, each with the PSF of its own position, at 0.24 ms per object on one core against 152 ms for GalSim.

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
Galaxies are cut at stamps of 65, 129, or 255 pixels, which loses 0.3% of the light at $r = 21$ to 23; `inject` ignores `stamp_max` and `gsparams` when it draws this way.
Use GalSim for truncated profiles, bulge-plus-disk galaxies, and any other PSF.

## Turn a chip into one as CFHT delivers it

A pipeline that finds cosmic rays and builds weight maps itself needs the sky level, its noise, and the cosmic rays.
`as_delivered` adds them to a noise-free chip and returns integers in ADU, clipped at MegaCam's ceiling:

```python
from narcissus.images import as_delivered, cosmic_rays, sky_level

rays = rms * cosmic_rays(library, rng)                         # one chip's worth of real cosmic rays
chip = as_delivered(light, rms, sky_level(rms), normal, rays)
```

`rms` is the chip's white noise in ADU, the square root of [`noise_var`](surveys.md) in the exposure table.
Don't use the scatter of blank pixels, which also contains the galaxies too faint to detect.
`sky_level` returns the sky that explains this noise, at the one gain that holds for delivered images, 1.53 electrons per ADU.
The gains in the header belong to the raw images.
`normal` holds one unit normal deviate per pixel.
Pass the same `normal` and `rays` for another shear, and the images keep their noise and their cosmic rays.
`library` is a file of real cosmic rays cut from 32 UNIONS exposures (`cosmic_rays.npz`, not in this repository).
To draw whole blocks this way, pass `--delivered cosmic_rays.npz --smooth-wings` to `validation/leakage_sims/draw.py`, and set `exposure_masking: weightmask` in ShapePipe's run config.

## Validation

- **Gain and sky level** on 480 amplifiers of six real exposures: `sky_level` of the measured white noise gives 0.997 of the measured sky, with 3% scatter between amplifiers. On ten drawn chips, faint galaxies included, the scatter of the pixels is 0.997 of the real chips'.
- **Noise of `inject` on a synthetic background**, one real chip redrawn with SKiLLS galaxies to r = 27 and stars: its blank pixels, faint galaxies included, scatter by 12.175 ADU against 12.212 ADU on the real chip.
- **`as_delivered` through ShapePipe's `weightmask`**, four drawn chips beside eight real ones: `weightmask` claims 0.980 to 1.022 of the measured noise on drawn chips and 0.988 to 1.004 on real ones, and finds 379 to 986 cosmic rays per chip against 375 to 851. It finds 98% of the rays drawn.
- **False cosmic rays**, on exposures drawn without any: `weightmask` flags 65 spots per chip in the noisy wings of the PSFEx models and 2.3 with `--smooth-wings`, in median seeing. In 23 exposures with seeing from 0.42 to 0.83″, 1 in 24,000 galaxies brighter than r = 24.5 has a spot within 3 pixels of its center, and at worst 1 in 7,000.
- **JAX against C++ GalSim**, MegaCam-like stamps in `float64` at matched FFT size: pixels agree to $2.1$ to $4.7\times10^{-10}$ of peak, with no difference in adaptive-moment shape; shear responses by autodiff match finite differences to $8.0\times10^{-10}$ rms per galaxy.
- **Injection off, and `dark=True`**: bit-identical to the real exposures.
- **Noiseless injection** on a blank CCD: centroid rms 0.00488 px, maximum flux error 0.0313%.
- **Against `MultiBand_ImSim`**, the UNIONS image-simulation code, on 20 blended SKiLLS tiles with matched physics: isolated-galaxy shear bias $m_{\mathrm{iso}} = -16.96\pm3.84$ against $-16.57\pm3.82\times10^{-3}$, a paired difference of $-0.40\pm1.60\times10^{-3}$ ($-0.25\sigma$).
- **Full ShapePipe on tile 253.246** against `MultiBand_ImSim`: 99.43% of weak-lensing galaxies matched within 0.3″, $\Delta F/F = -3.0\times10^{-5}$.
- **Batched renderer against GalSim** on one real chip: 576 galaxies differ by at most 0.25 ADU where the noise is 12 ADU, their mean ellipticity by less than $10^{-5}$, and their shear response by $(2.2\pm2.4)\times10^{-5}$. Bright stars differ by up to 0.2% of their peak.
- **`coadd_psf_stamps`** against analytic moments of five elliptical Gaussians: size and ellipticity within $5\times10^{-10}$.

We computed the numbers with `validation/validate_render.py` and `validation/validate_coadd_psf.py`; the unit checks are in `tests/test_slice1_inject.py`.

![Pixel and shape agreement between JAX-GalSim and C++ GalSim across galaxy size, FFT size and precision](../figures/render_agreement.png)

*At matched FFT size the two backends agree to $10^{-10}$ of peak; FFT size 64 fails for half-light radii of 1 arcsec and above.*

## Limitations

- JAX-GalSim has no general `Sersic`, `DeVaucouleurs`, `Kolmogorov`, `Airy`, optical or phase-screen PSFs, chromatic objects, or correlated noise; use C++ GalSim for those.
- On the JAX backend, JAX-GalSim silently returns a wrong gradient of `Moffat` with respect to `beta`, and `PoissonNoise` fails under `jit` and `vmap`.
- In seeing below about 0.5″, stars brighter than r = 19 drawn by `ChipDrawer` show ripples of alternating pixels along their row and column, which real stars don't have. The PSF model's samples are too coarse for the Fourier shift that places a star between pixels. `weightmask` takes the ripples for cosmic rays beside half of these stars; around real stars of the same two exposures it flags no more than chance.
- `inject` and `coadd` use C++ GalSim and SWarp and aren't differentiable. On CPU, C++ GalSim is 4.4× faster per core on matched 48×48 stamps.
- `inject` reads UNIONS MegaCam exposures and PSFEx models through [`surveys`](surveys.md); other surveys need their own loader.
- `coadd` supports `backend="swarp"` and `backend="python"` (bilinear inverse-variance stack, without Lanczos-3 resampling); we haven't compared `coadd_psf_stamps` with stars on a real SWarp coadd.
