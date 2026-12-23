# `images.fast_jax`: batched differentiable Sérsic rendering

`render_batch(..., backend="fast_jax")` draws PSF-convolved Sérsic postage stamps in JAX on a fixed FFT grid.
It fills the gap left by JAX-GalSim, which supports neither general Sérsic indices nor `DeVaucouleurs` or `Kolmogorov` PSFs: `fast_jax` covers `sersic`, `gaussian`, `exponential`, `devaucouleurs`, and `bdf` for $n \in [0.3, 6.2]$, paired with any `PsfSpec` C++ GalSim can draw.

## Usage

```python
from narcissus.images import PsfSpec, render_batch
from narcissus.images.fast_jax import render_sersic_batch

psf = PsfSpec(kind="kolmogorov", fwhm=0.7, g1=0.03, g2=-0.02)
stamps = render_batch(
    "sersic",
    columns,                    # flux, hlr [arcsec], sersic_n, g1, g2, mu, dx/dy [px]
    psf,
    nx=48,
    ny=48,
    scale=0.187,                # arcsec / pixel
    backend="fast_jax",
    fft_size=128,               # integer >= max(nx, ny); smooth/power-of-2 sizes are fastest
)
```

`render_batch` draws the PSF once with C++ GalSim and validates galaxy columns on the host before invoking JAX.
For `jax.jit` or `jax.grad` through the renderer, draw the unit-sum PSF once onto a native-pixel array (`method="no_pixel"`) and call `render_sersic_batch` directly on JAX arrays: reverse-mode gradients with respect to `flux`, `hlr`, `sersic_n`, `g1`, `g2`, `mu`, `dx`, `dy`, and `scale` work out of the box.

## Method

A sheared, magnified Sérsic profile's Fourier transform depends on wavevector only through $q = r_e |A \mathbf{k}|$.
On first call (about 0.15 s), `sersic_hankel_table()` builds an exact signed 2D Hankel transform table $\hat{S}_n(q)$ via single-threaded FFTLog (`scipy.fft.fht`) over $n \in [0.3, 6.2]$ ($\Delta n = 0.025$ with one ghost knot on each side, preserving oscillatory lobes for $n < 0.5$) and $q \in [10^{-3}, 10^{4}]$.
`eval_sersic_hankel()` evaluates the table with $C^1$-smooth bicubic Catmull-Rom interpolation in $(n, \ln q)$, clamping cleanly to $\hat{S}_n(0) = 1$ below $q_{\min}$ and $0$ above $q_{\max}$.
Each stamp multiplies $\hat{S}_n(q)$ by the PSF transform, the exact pixel `sinc` response (when `method="fft"`), and a sub-pixel phase shift, then runs a batched `irfft2` and crops `(ny, nx)`.

## Validation

Checked against untruncated C++ GalSim (`folding_threshold=1e-4`, `maximum_fft_size=32768`) at `scale = 0.187` arcsec/px, `fft_size = 256`:

- **Sérsic parity** (`validation/validate_fast_jax.py`, `48×48`, `method="auto"`): max pixel error $\le 1.7\times 10^{-3}$ of peak, HSM adaptive-moment shape error $\le 7.5\times 10^{-5}$.
- **All 5 profiles & both methods** (`tests/test_fast_jax_render.py`, `48×40` `sersic`/`gaussian`/`exponential`/`devaucouleurs`/`bdf` in `fft` and `no_pixel`, plus `float32`, odd stamps, and even-sided PSF): pixel error $< 2\times 10^{-3}$ of peak, shape error $< 5\times 10^{-4}$.
- **Paired REGAUSS shear response (analytic Moffat PSF)**: $\Delta m = -0.3 \pm 0.7\times 10^{-5}$ against C++ GalSim.
- **Paired REGAUSS shear response (45-px oversampled image PSF)**: $\Delta m = -8.9 \pm 0.3\times 10^{-4}$ against GalSim's `InterpolatedImage`; against the untruncated true PSF, `fast_jax` sits at $+8.7\times 10^{-4}$ versus $+17.6\times 10^{-4}$ for `InterpolatedImage` (wing truncation of the 45-px stamp dominates both).
- **Autodiff vs central finite differences** (`float64`): agrees within $2\times 10^{-4}$ relative across all galaxy parameters and `scale`.
- **Like-for-like throughput** (`48×48` Sérsic stamps, recorded in `validation/results/fast_jax.json` from `validation/validate_fast_jax.py` on the bilinear lookup; Catmull-Rom adds a small per-pixel lookup overhead, rerun on target hardware for updated rates):
  - **1-core CPU** (single-core pinned, `OMP_NUM_THREADS=1`, XLA single-threaded): C++ GalSim (default `gsparams`) `45.3` stamps/s vs `fast_jax` `7,634` (`float32`, `fft_size=96`, `168×`), `3,845` (`float32`, `fft_size=128`, `85×`), `3,950` (`float64`, `fft_size=96`, `87×`), and `2,007` stamps/s (`float64`, `fft_size=128`, `44×`).
  - **NVIDIA H100 80GB GPU** (`batch=4096`): `1.72M` (`float32`, `fft_size=96`, `38,000×` vs 1-core CPU GalSim), `1.34M` (`float32`, `fft_size=128`, `29,500×`), `1.15M` (`float64`, `fft_size=96`, `25,400×`), and `0.83M` stamps/s (`float64`, `fft_size=128`, `18,300×`).

Reproduce with `python validation/validate_fast_jax.py` (and `JAX_PLATFORMS=cpu taskset -c 0 python validation/validate_fast_jax.py --cpu-only` for 1-core CPU throughput) and `pytest tests/test_fast_jax_render.py`.

## Limitations

- **Periodic FFT wrap-around**: light beyond `fft_size / 2` wraps into the stamp. For large, high-$n$ galaxies ($n = 4$, `hlr = 2` arcsec, measured in `fast_imsim`), `fft_size = 2 × stamp` adds $+1.9\%$ flux while `4 × stamp` reduces this to $+0.19\%$; choose `fft_size >= 128` (or `256` for high-accuracy checks).
- **Native-grid PSF sampling**: `render_batch` draws the PSF at native pixel `scale` before convolving, so strongly undersampled PSFs ($\mathrm{FWHM} \lesssim 2.5$ px) can alias high-$k$ PSF power compared with GalSim's oversampled k-space convolution.
- **Validation boundary**: `render_batch` raises `ValueError` on non-finite inputs, `n` outside `[0.3, 6.2]`, `|g| >= 1`, `hlr <= 0`, or `mu <= 0`. Calling `render_sersic_batch` directly inside `jit`/`grad` bypasses host validation and silently clamps `n` and regularizes $1 - |g|^2$.
- **Fixed PSF per batch**: the PSF is drawn once with C++ GalSim and is not differentiable; `spergel` and `method="phot"` raise.

## A PSF for every object

`render_batch_psf_basis` gives each object in a batch its own PSF, drawn from one linear model such as PSFEx's.
Between pixels it interpolates the model's samples with PSFEx's Lanczos-4 kernel. It matches GalSim's `Lanczos(4)` to 10⁻⁵ of a star's flux at 0.5″ seeing, where a Fourier shift rings by 10⁻³.
`psf_basis_kspace` transforms the model's images once per chip, together with their derivatives with respect to shear and size, and `psf_basis_coefficients` combines them for each object.
The derivatives make small distortions of the PSF first-order terms, so a size change of `dT/T` is off by about its square.
[`images.chip`](images.md#draw-many-objects-on-one-chip) uses these to draw whole chips.
Drawn stars recover an input PSF shear of 0.004 to 2 × 10⁻⁵, and a galaxy with its own distorted PSF matches GalSim to 5 × 10⁻⁵ in ellipticity (`tests/test_paired_draws.py`).
