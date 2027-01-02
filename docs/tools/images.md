# `images`: drawing, injection into real exposures, coaddition

`narcissus.images` turns catalog rows into survey pixels: single exposures, and the coadds made from them.

| You want | Use |
|---|---|
| A truth catalog drawn into UNIONS exposures, real or synthetic, then coadded | `inject` or `inject_arms`, then `coadd` |
| Objects added to one chip, quickly | [`ChipDrawer`](#draw-many-objects-on-one-chip) |
| Chips for a pipeline that finds cosmic rays and builds weight maps itself | [`as_delivered`](#turn-a-chip-into-one-as-cfht-delivers-it) |
| Real Milky Way filaments behind an image | [`cirrus`](#add-real-milky-way-cirrus) |
| Whole UNIONS tiles in five bands | [`five_band`](bands.md) |
| Differentiable stamps | [`fast_jax`](fast_jax.md) |

## Usage

```python
from narcissus.images import inject_arms, coadd
from narcissus.survey.surveys import load_tile_conditions

cond = load_tile_conditions("253.246", root=image_sims_root)               # real exposures + PSFEx
images = inject_arms({"noshear": t0, "1p": tp, "1m": tm}, cond, bg="real")  # dict of ImageSet
tile = coadd(images["noshear"], cond, outdir="coadds/", container=sif)    # science + weight FITS
```

The truth is a [`TruthCatalog`](contracts.md); each source is drawn with the PSF at its position, its photon noise, and saturation.

- **Background.** `bg="real"` adds sources to the real exposures. `bg="synthetic"` draws white noise with each chip's `noise_var` ([`surveys`](surveys.md)). `dark=True` runs every step without adding anything, as a null test.
- **Renderer.** GalSim is the default. `renderer="batched"` is about 250 times faster, but draws only point sources and untruncated Sérsic galaxies with a PSFEx model, and ignores `gsparams`.
- **Cores.** `inject`, for one catalog, takes `nproc`; `inject_arms` doesn't.
- **Flags.** Objects that can't be drawn are flagged, never dropped.
- **Coadds.** `coadd` runs SWarp: the binary you pass as `swarp`, `$SWARP`, the one on your `PATH`, or the one in the image you pass as `container`. With `backend="python"` it makes a bilinear inverse-variance stack instead, without Lanczos-3 resampling. `coadd_psf_stamps` returns the coadd's PSF.

## Draw many objects on one chip

`ChipDrawer` takes about 0.1 ms per object on one core, against 25 to 40 ms for GalSim.

```python
from narcissus.images.chip import ChipDrawer, stamp_index

drawer = ChipDrawer(header, model.basis, model.frame)         # a chip's header and its PsfExModel
light = np.zeros((4612, 2048), np.float32)
drawer.add(light, x, y, flux, stamp_index(mag, hlr), sersic=(hlr, n, g1, g2))        # galaxies, 1-based pixels
drawer.add(light, x_star, y_star, flux_star, np.zeros(len(x_star), int))             # stars
```

The light is noiseless: you add sky, noise, and saturation.
`hlr` is in arcsec, and `g1`, `g2` are in the sky frame.
To give each object a PSF slightly different from the model's, pass its shear and growth as `distortion`, `(g1, g2, dT/T)`.
Stamps of 65, 129, or 255 pixels cut off 0.3% of the light at $r$ = 21 to 23.

## Turn a chip into one as CFHT delivers it

`as_delivered` adds the sky, its noise, and cosmic rays to noiseless light, and returns integers in ADU, clipped at MegaCam's ceiling:

```python
from narcissus.images import as_delivered, cosmic_rays, sky_level, sky_photon_noise, slow_sky

rays = rms * cosmic_rays(library, rng, rms=rms)                # one chip's worth of real cosmic rays
sky_noise = sky_photon_noise(rms, rng, light.shape)            # photons of the sky and read noise
uneven = slow_sky(rms, rng, light.shape)                       # correlated sky unevenness on each chip
normal = rng.standard_normal(light.shape)                      # for the photon noise of the sources
chip = as_delivered(light, rms, sky_level(rms), normal, rays, sky_noise=sky_noise + uneven)
```

- **`rms`** is the chip's white noise in ADU, the square root of [`noise_var`](surveys.md). Don't use the scatter of blank pixels, which includes undetected galaxies.
- **Gain.** Delivered images have 1.53 electrons per ADU; the header's gains belong to the raw images.
- **Sky noise.** `sky_photon_noise` has the skewness of real photon noise, which shifts sky estimates such as 2.5 median − 1.5 mean. Without `sky_noise`, the noise is Gaussian.
- **Slow sky unevenness.** `slow_sky` draws a correlated Gaussian field (`SLOW_SKY`, scales of 2, 6, and 25 pixels) measured on real MegaCam chips and coadds. Adding it to each chip brings the `r` coadd's 5×5 correlated noise and `SKYSIG` scatter into agreement with real tiles (0.1% in correlated noise and 1.099 against 1.115 in `SKYSIG` scatter on 8 tiles).
- **Paired images.** Reuse `sky_noise`, `normal`, and `rays` under another shear to keep the noise. `paired_sky_noise` gives a partner whose noise cancels.
- **`library`** is a file of cosmic rays cut from UNIONS exposures, which isn't in this repository; `validation/cosmic_rays/` makes it. It holds real tracks of any length, each as often as on the sky. In ShapePipe's run config, set `exposure_masking: weightmask`.
- **Cosmic rays** have the same charge under any sky, so `cosmic_rays` needs the chip's `rms`. For an exposure of `exptime` seconds, pass `scale=exptime / COSMIC_RAY_REF_EXPTIME`. CADC rejects them when it stacks exposures, so stack the exposures without them.

## Add real Milky Way cirrus

`cirrus` draws the filaments that UNIONS's sky-preserving `r` images show. All exposures and bands of a block read the same map, so the filaments stay fixed on the sky:

```python
from narcissus.images.cirrus import filament_ebv, inject_cirrus, read_cirrus

image = inject_cirrus(image, read_cirrus("028.fits", "r"), wcs, zp=30.0)          # an exposure or a coadd [ADU]
ebv = filament_ebv(read_cirrus("028.fits"), ra, dec, ebv_map, light_per_ebv=2000) # the dust map, with the filaments it blurs
```

- **Map.** `validation/cirrus/library.py` makes one from the sky-preserving tiles around a place. It isn't in this repository.
- **Other places.** `centre=(ra, dec)` moves a map to another block, and `amplitude` scales it.
- **Coadds.** The `u`, `g`, `i`, `z`, and `z2` images of a map hold what each survey's own sky subtraction leaves, so add them to coadds. Add `r` to single exposures, whose sky your pipeline subtracts.

## Validation

| Check | Reference | Result |
|---|---|---|
| `inject`, bias $m$ of isolated galaxies, 20 tiles | `MultiBand_ImSim`, the UNIONS image simulations | differs by $(-0.40 \pm 1.60) \times 10^{-3}$ |
| `inject`, scatter of blank pixels on a synthetic background | the real chip | 12.175 against 12.212 ADU |
| Batched renderer, galaxies of $r$ = 20 to 24.5 | GalSim | pixels within $3 \times 10^{-4}$ of the peak; shear response differs by $(3.4 \pm 1.0) \times 10^{-7}$ |
| `sky_level` | 480 amplifiers of real exposures | 0.997 of the measured sky, 3% scatter |
| `as_delivered`, bias $m$ with cosmic rays and `weightmask` | delivered flags, no cosmic rays | differs by $(-2.7 \pm 2.3) \times 10^{-3}$ |
| `cosmic_rays` (uncapped library), track lengths, charge, and `weightmask` survival, 8 tiles | real MegaCam exposures on the same tiles | 2.98% unflagged light (0.76% outside 1 px dilation) against 2.89% (0.64%); 7.73 against 7.48 escaped rays above $20\sigma$ per chip |
| `cosmic_rays` and `apply_serial_cti`, downstream asymmetry removed by ShapePipe, 11 exposures | real MegaCam exposures on pair 028 | $(0.103, 0.055, 0.023)\%$ at $d = +1, +2, +3$ px against $(0.111, 0.059, 0.025)\%$ |
| `cosmic_rays` (uncapped library), four-pair shear and catalog test, 8 tiles (104,725 galaxies) | same noise without cosmic rays | $\Delta m_1 = (+0.89 \pm 3.25) \times 10^{-3}$, $\Delta c_1 = (-0.64 \pm 0.52) \times 10^{-4}$, 0 added false shear galaxies |

`tests/test_slice1_inject.py` has the unit checks, and `validation/validate_coadd_psf.py` checks the coadd PSF against analytic moments.

## Limitations

- `inject` and `coadd` aren't differentiable.
- `inject` reads UNIONS MegaCam exposures and PSFEx models; another survey needs its own loader.
- We haven't compared `coadd_psf_stamps` with stars on a real SWarp coadd.
- **False cosmic rays.** On chips drawn without any, `weightmask` flags 65 spots per chip in the noisy wings of raw PSFEx models, and 2.3 with [smooth wings](psf.md#smooth-wings-for-a-fitted-model).
