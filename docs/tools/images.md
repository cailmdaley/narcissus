# `images`: rendering, injection into real exposures, coaddition

`narcissus.images` turns catalog rows into pixels.
`render` draws postage stamps convolved with the point-spread function (PSF) and integrated over pixels.
It uses C++ GalSim by default, JAX-GalSim, or [`fast_jax`](fast_jax.md) for batched differentiable general-Sérsic rendering (`n` in `[0.3, 6.2]`) with any GalSim PSF.
`inject` renders a [`TruthCatalog`](contracts.md) into real single-epoch CCD exposures (Balrog-style) or into synthetic backgrounds, one exposure at a time.
It adds shot noise and saturation, and the paired shear arms from [`sampling`](sampling.md) share their random numbers.
For 6-band UNIONS (`u, g, r, i, z, z2`) GPU tile simulation, real-sky matched-PSF Balrog, and ShapePipe FITS export, see [`images.multiband`](multiband.md).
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
Pass `nproc` to draw that many chips at once; the pixels stay the same.
On the JAX backend, set `fft_size` to a fixed power of two; for galaxies with a half-light radius above 1 arcsec, use at least 128.

### Exposures as CFHT delivers them

A pipeline that finds cosmic rays and builds weight maps itself needs the sky level, the gains, and the cosmic rays.
`as_delivered` adds them to a noise-free chip and returns integers in ADU, clipped at MegaCam's ceiling:

```python
from narcissus.images import amplifiers, as_delivered, cosmic_rays, sky_level

gain, read_noise = amplifiers(header)                          # per column, from the chip's header
sky = sky_level(rms, gain, read_noise)                         # the sky that explains a noise of `rms` ADU
rays = rms * cosmic_rays(library, rng)                         # one chip's worth of real cosmic rays
chip = as_delivered(light, sky, gain, read_noise, normal, rays)
```

`normal` holds one unit normal deviate per pixel.
Pass the same `normal` and `rays` for another shear, and the images keep their noise and their cosmic rays.
`library` is a file of real cosmic rays cut from 32 UNIONS exposures (`cosmic_rays.npz`, not in this repository).
To draw whole blocks this way, pass `--delivered cosmic_rays.npz` to `validation/leakage_sims/draw.py`, and set `exposure_masking: weightmask` in ShapePipe's run config.

## Validation

- **`as_delivered` through ShapePipe's `weightmask`**, four drawn chips beside eight real ones: `weightmask` claims 0.986 to 1.008 of the measured noise on drawn chips and 0.988 to 1.004 on real ones, and finds 382 to 998 cosmic rays per chip against 398 to 851. It finds 98% of the rays drawn.
- **JAX against C++ GalSim**, MegaCam-like stamps in `float64` at matched FFT size: pixels agree to $2.1$ to $4.7\times10^{-10}$ of peak, with no difference in adaptive-moment shape; shear responses by autodiff match finite differences to $8.0\times10^{-10}$ rms per galaxy.
- **Injection off, and `dark=True`**: bit-identical to the real exposures.
- **Noiseless injection** on a blank CCD: centroid rms 0.00488 px, maximum flux error 0.0313%.
- **Against `MultiBand_ImSim`**, the UNIONS image-simulation code, on 20 blended SKiLLS tiles with matched physics: isolated-galaxy shear bias $m_{\mathrm{iso}} = -16.96\pm3.84$ against $-16.57\pm3.82\times10^{-3}$, a paired difference of $-0.40\pm1.60\times10^{-3}$ ($-0.25\sigma$).
- **Full ShapePipe on tile 253.246** against `MultiBand_ImSim`: 99.43% of weak-lensing galaxies matched within 0.3″, $\Delta F/F = -3.0\times10^{-5}$.
- **`coadd_psf_stamps`** against analytic moments of five elliptical Gaussians: size and ellipticity within $5\times10^{-10}$.

We computed the numbers with `validation/validate_render.py` and `validation/validate_coadd_psf.py`; the unit checks are in `tests/test_slice1_inject.py`.

![Pixel and shape agreement between JAX-GalSim and C++ GalSim across galaxy size, FFT size and precision](../figures/render_agreement.png)

*At matched FFT size the two backends agree to $10^{-10}$ of peak; FFT size 64 fails for half-light radii of 1 arcsec and above.*

## Limitations

- JAX-GalSim has no general `Sersic`, `DeVaucouleurs`, `Kolmogorov`, `Airy`, optical or phase-screen PSFs, chromatic objects, or correlated noise; use C++ GalSim for those.
- On the JAX backend, JAX-GalSim silently returns a wrong gradient of `Moffat` with respect to `beta`, and `PoissonNoise` fails under `jit` and `vmap`.
- `inject` and `coadd` use C++ GalSim and SWarp and aren't differentiable. On CPU, C++ GalSim is 4.4× faster per core on matched 48×48 stamps.
- `inject` reads UNIONS MegaCam exposures and PSFEx models through [`surveys`](surveys.md); other surveys need their own loader.
- `coadd` supports `backend="swarp"` and `backend="python"` (bilinear inverse-variance stack, without Lanczos-3 resampling); we haven't compared `coadd_psf_stamps` with stars on a real SWarp coadd.
