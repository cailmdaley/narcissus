# `images.fast_jax`: batched, differentiable Sérsic stamps

`narcissus.images.fast_jax` draws point sources and Sérsic galaxies ($n \in [0.3, 6.2]$) in batches on a fixed FFT grid, in JAX, and gives every object its own point-spread function (PSF).
[`images.chip`](images.md#draw-many-objects-on-one-chip) draws whole chips with it; call it directly when you want the stamps themselves or their gradients.

## Usage

```python
import jax.numpy as jnp
import numpy as np
from narcissus.images.fast_jax import psf_basis_coefficients, psf_basis_kspace, render_batch_psf_basis

basis_k = psf_basis_kspace(basis, jacobian, 128)               # (B, P, P) PSF images, P odd, once per chip
coefficients = psf_basis_coefficients(basis.sum((1, 2)),       # a PSF for each of N objects
                                      poly, np.zeros((n, 3)))
stamps = render_batch_psf_basis(
    flux, dx, dy,                      # columns of length N; offsets from the stamp center [pixels]
    jnp.asarray(coefficients), basis_k,
    (hlr, sersic_n, g1, g2),           # arcsec and sky-frame shear; None draws point sources
    jacobians,                         # (N, 2, 2) [arcsec / pixel], as GalSim's local WCS
    nx=65, ny=65, fft_size=128,
)
```

The PSF is a linear model such as PSFEx's: basis images on the chip's pixels, pixel response included, times the polynomial terms `poly` of each object's position.
For a single PSF, pass one image and a column of ones.
The last argument of `psf_basis_coefficients` shears each object's PSF by `(g1, g2)` and grows its area by `dT/T`.
To magnify a galaxy, multiply its flux by $\mu$ and its half-light radius by $\sqrt{\mu}$.

You can differentiate the renderer with respect to every array it takes, and `psf_basis_kspace` with respect to the basis images and the Jacobian.

## Method

A sheared Sérsic profile's Fourier transform depends on the wavevector only through $q = r_e |A \mathbf{k}|$.
On first call (about 0.15 s), `sersic_hankel_table` builds a table of the transform $\hat{S}_n(q)$ with FFTLog (`scipy.fft.fht`) over $n \in [0.3, 6.2]$ in steps of 0.025 and $q \in [10^{-3}, 10^{4}]$.
`eval_sersic_hankel` interpolates it with a bicubic Catmull-Rom spline in $(n, \ln q)$, whose first derivatives are continuous, and returns 1 below the table and 0 above it.
For batched k-space rendering, an 8-piece degree-10 Horner polynomial expansion in $\ln q$ evaluates $\hat{S}_n(q)$ without table gathers to $10^{-6}$ across $n \in [0.3, 6.2]$.
Each stamp multiplies $\hat{S}_n(q)$, evaluated at the sky wavevectors $J^{-\mathsf{T}} \mathbf{k}$, by the object's PSF transform and a separable subpixel phase with folded `fftshift` signs, then applies a pruned inverse FFT and crops.
Multi-component galaxies pass a tuple of `(weight, hlr, n, g1, g2)` tuples to share one PSF contraction, phase shift, and inverse FFT across components.
Between pixels, the PSF is its samples interpolated with PSFEx's Lanczos-3 kernel (`lanczos=True`, the default).
A Fourier shift of a star would ring by $10^{-3}$ of its flux at 0.5″ seeing.
For pre-evaluated coadd PSFs that downstream measurement does not refit with PSFEx (such as `HscCoaddPsf` in `draw_coadd.py`), pass `lanczos=False` to shift and convolve directly in Fourier space without the Lanczos-3 kernel.

**Measure with `galaxy_psf(samples)`, not with the samples.**
A galaxy is convolved with the interpolated PSF, whose adaptive-moment size is 0.2% to 0.75% smaller than that of the samples.
In noiseless metacalibration of round exponential galaxies, on three UNIONS PSFEx models (seeing 0.51″ to 0.78″), the samples give a multiplicative bias of $+3$ to $+5\times10^{-3}$ at a half-light radius of 0.5″, $+8$ to $+10\times10^{-3}$ at 0.3″, and $+14$ to $+28\times10^{-3}$ at 0.15″.
With `galaxy_psf` the bias is the one a smooth PSF gives, $-2\times10^{-3}$ to $+0.5\times10^{-3}$, to within $10^{-4}$.
A PSFEx model fitted to real stars at one sample per pixel needs the same correction.

`psf_basis_kspace` transforms the basis images once, together with their derivatives with respect to shear and size, so a PSF for every object costs no more than one PSF for all.

## Validation

`tests/test_fast_jax_render.py` and `tests/test_paired_draws.py` compare the stamps with C++ GalSim at `folding_threshold=1e-4`, which takes the same PSF samples and interpolates them with `Lanczos(3)`:

- **Eight galaxies**, $n$ from 0.4 to 6, half-light radii of 0.4 to 0.7 arcsec, each sheared, off-center, and with its own MegaCam-like Jacobian, on 48×40 stamps with `fft_size=256`: pixels agree to $9\times10^{-6}$ of the peak, fluxes to $3\times10^{-4}$ ($10^{-4}$ for $n \le 5$), and adaptive-moment ellipticities to $1.3\times10^{-6}$, in both `float64` and `float32`.
- **Response to a shear** of ±0.025, for a compact $n = 4$ galaxy and an extended one: within $2\times10^{-7}$ of GalSim's.
- **Stars between pixels** at 0.5″ seeing: within $10^{-5}$ of the flux of GalSim's `Lanczos(3)`.
- **A PSF for every object**: drawn stars recover a PSF shear of 0.004 to $2\times10^{-5}$, and a galaxy with its own distorted PSF matches GalSim to $5\times10^{-5}$ in ellipticity.
- **Gradients** with respect to the galaxy, its PSF, and its Jacobian: within $2\times10^{-7}$ of finite differences with a step of $10^{-6}$; the [gradients study](../studies/gradients.md) has the stricter test.

[`images`](images.md#validation) gives the comparison on a real chip.

## Limitations

- **Wrap-around.** The image is periodic on the FFT grid, so light beyond `fft_size / 2` from the center wraps into the stamp. For $n = 4$ and a half-light radius of 2 arcsec, `fft_size` at twice the stamp side adds 1.9% to the flux, and four times adds 0.19%.
- **No checks on the inputs.** The renderer clamps $n$ to $[0.3, 6.2]$ and returns a meaningless stamp for $|g| \ge 1$.
- **Small PSF distortions only.** They're first-order terms, so a size change of `dT/T` is off by about its square.
- **Sérsic galaxies and points only.** Pass a tuple of `(weight, hlr, n, g1, g2)` tuples for multi-component bulge-plus-disk galaxies, and use GalSim for truncated profiles.
