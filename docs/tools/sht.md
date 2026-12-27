# `sht`: spherical harmonic transforms

`sht` transforms fields between harmonic coefficients $a_{\ell m}$ and the sphere, for spin 0 (density, convergence) and spin 2 (shear).
It works on HEALPix maps (full or partial), Gauss-Legendre (GL) grids, and arbitrary positions such as real galaxies.
Each transform is a JAX function that calls `ducc0` on the CPU and registers the exact adjoint as its derivative.
On a CUDA GPU, GL grids and arbitrary positions have kernels of their own.
You can use every transform under `jax.jit`, `jax.grad`, and `jax.vmap`, in `float64` or `float32`.
The other tools call `sht`; call it directly to make maps, measure spectra, or write your own transform-based statistic.

## Usage

```python
from narcissus.fields import sht

m = sht.alm2map(alm, nside, lmax, spin=0, nthreads=8)        # HEALPix synthesis
alm = sht.map2alm(m, lmax, spin=0, niter=3)                   # HEALPix analysis, iterated

g = sht.alm2map_gl(alm, lmax, spin=0)                         # Gauss-Legendre grid
alm = sht.map2alm_gl(g, lmax, spin=0)                         # exact in one pass

vals = sht.synthesis_points(alm, ra, dec, lmax, spin=2)       # (2, N) at galaxy positions
cl = sht.alm2cl(alm1, alm2)
```

Spin-2 arrays are `[E, B]` in harmonic space and `[gamma1, gamma2]` (HEALPix sign convention) on the sphere.
Positions are `(ra, dec)` in degrees.
HEALPix pixel centers aren't a quadrature grid, so `map2alm` refines its estimate with `niter` Richardson iterations, optionally with pixel weights.
On a GL grid, the analysis is exact.

Three kinds of transform can run on a GPU:

| Transform | Argument | Spins | Condition |
|---|---|---|---|
| `alm2map_gl`, `map2alm_gl`, and their adjoints | `backend="gpu"` or `"auto"` | 0 and 2 | arrays not traced |
| `synthesis_points` | `device="gpu"` or `"auto"` | 0 and 2 | arrays not traced, single precision |
| `alm2map_gl`, `map2alm_gl` through SHTns | `backend="shtns"` | 0 | SHTns built with CUDA |

The first two need only `jax[cuda12]`, which brings the compiler for the kernels.
Under `jit` or `grad`, and in double precision for `synthesis_points`, they use `ducc0` on the CPU instead.
The default is always `ducc0`; `lensing`, `lognormal`, and `catalog` have a `device` or `sht_backend` argument of their own that they pass on.

`cosine_taper` applies a smooth, differentiable scale cut that doesn't ring.
For the full list of functions, see the [API reference](../api/fields.md).

## Validation

- Spin-0 synthesis inside the lightcone matches `healpy` (through GLASS) to 3.6e-14 and 1.5e-13 relative RMS at `nside` 256 and 1024.
- `synthesis_points` at all `nside = 128` pixel centers (`lmax = 256`, spin 0 and 2) matches `hp.alm2map` and `hp.alm2map_spin` to 9.3e-12 relative RMS at `epsilon = 1e-10`, and to 2.7e-7 in `float32`.
- The adjoint of `synthesis_points` satisfies the dot-product identity to 2.7e-16 (spin 0) and 1.9e-16 (spin 2).
- For shear analysis of a bandlimited convergence map, the GL error is 2.1e-13, and the HEALPix error with pixel weights and `niter = 1` is 9.3e-7 at `nside = 1024`.
- We compared `healpy`, `jax-healpy`, SHTns, `s2fft`, and `torch-harmonics` for `lmax` 512 to 8192: all agree with `ducc0` to $2 \times 10^{-10}$ or better, and `ducc0` is the fastest on CPUs except SHTns on GL grids.

For speed and memory against GLASS, see the [benchmarks page](../benchmarks.md).
We used `ducc0 0.42.0` for these measurements.

![Shear quadrature error against nside for each analysis method](../figures/speed_validation_accuracy.png)

*Left panel: each extra HEALPix iteration improves shear accuracy by about an order of magnitude, and the GL analysis reaches machine precision.*

## Limitations

- HEALPix analysis is never exact: with pixel weights, `niter = 1` leaves $10^{-6}$ relative error at `nside = 1024`, largest near the poles.
- Pixel-weight files stop at `nside = 4096`; above that, use uniform weights with iteration.
- `synthesis_points` differentiates with respect to $a_{\ell m}$ only, and treats positions as fixed inputs.
- `sht` supports triangular coefficients only (`mmax = lmax`).
- HEALPix transforms, and spins 1 and 3 on any grid, run on the CPU only.
- On a machine where JAX's default device is a GPU, double-precision `synthesis_points` fails under `jit`, because `ducc0` has no GPU handler. Set `JAX_PLATFORMS=cpu`, or call it outside `jit`.
- For spin-0 GL transforms at `lmax = 8192`, SHTns on an A100 is 2.1× faster than `ducc0` on 32 cores. We haven't timed the built-in kernels against either.
