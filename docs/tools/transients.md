# `images.transients`: supernovae over many nights

Use `narcissus.images.transients` to draw a type Ia supernova, or any other point source that changes, in repeated exposures of one field.
Each star, galaxy, and supernova gets a point-spread function (PSF) averaged over its own spectrum, so a supernova's PSF changes as it cools and as the air mass changes.
Nothing else in `narcissus` calls this module.

## Usage

```python
import numpy as np
from narcissus.images import transients as tr

wave = np.linspace(330, 1100, 771)                                    # nm, observer's frame
visit = tr.Visit(shape=(600, 600), jacobian=np.diag([-0.263, 0.263]), # arcsec east and north per pixel
                 fwhm=1.0, zero_point=30.0, noise=10.0, gain=4.0, zenith_deg=40, parallactic_deg=20)
sn = tr.salt_spectrum(5.0, wave, z=0.05, x0=1e-3)                     # five days after peak
mag = tr.band_magnitude(wave, sn, band)                               # band = (nm, throughput)
points = {"x": np.array([300.2]), "y": np.array([299.7]), "mag": np.array([mag]), "sed": np.array([0])}
light = tr.draw_visit(visit, band, [(wave, sn)], points)              # noiseless, in ADU
image = tr.record(light, visit, np.random.default_rng(1).standard_normal(light.shape))
```

Make one `Visit` for each night, and compute the spectrum again at its phase.
Pass `galaxies` for Sérsic hosts, and `place_in_host` for positions that follow a host's light.
Give two simulations the same normal deviates, and their difference shows an effect of 0.1 mmag.
`brighter_fatter` and `nonlinearity` act on the noiseless light, before `record`.
`salt_spectrum` needs `sncosmo`, which downloads the SALT model on first use.

## Model

- **PSF.** A sheared Moffat profile at each of a few wavelengths, with a width proportional to $\lambda^{-0.2}$ unless you set `seeing_alpha`, moved by atmospheric refraction, and integrated over each pixel. Width and shear can change linearly across the chip.
- **Reference wavelength.** The astrometry holds at `lam_ref_nm`. Set it to the effective wavelength of the stars that calibrate the exposure.
- **Noise.** Gaussian, with the variance of a blank pixel plus the photon noise of the objects.
- **Brighter-fatter.** Adjacent pixels exchange charge in proportion to their mean and their difference. The total is conserved.

## Validation

`tests/test_transients.py` checks:

- **Flux** of a point source to 0.1 mmag, and **refraction** against `galsim.dcr` to 1 mas.
- **Width** against wavelength to 0.1%.
- **Pixels** of point sources against GalSim to 0.05% of the peak, and of a tiny galaxy against a point source to 0.2%.
- **SALT3 magnitudes** against `sncosmo` to 0.5 mmag. Set `SNCOSMO_DATA_DIR` to run this one.

**Against real frames.** Sixty DECam and ZTF light curves were redrawn exposure by exposure, and artificial supernovae were added and measured with the same code on real and simulated frames (about 1,430 on each).
The mean error agrees within 1 mmag: -0.6 ± 0.2 mmag on real and -0.1 ± 0.2 on simulated DECam frames, and -0.2 ± 0.3 and -0.1 ± 0.3 for ZTF.
The simulated frames are cleaner than real ones: errors in fitted position are 0.8 (DECam) and 0.7 (ZTF) of the real ones, and bright smooth galaxies leave none of the residual light that real cores sometimes do.

## Limitations

- Not differentiable, and slower than [`chip`](images.md): about 1 s for a chip with 100 stars and 30 galaxies.
- Galaxies have one spectrum each and no internal structure.
- No cosmic rays, bad pixels, fringes, or bright-star wings.
