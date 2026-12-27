# `nbody`: matter shells from particle lightcones

`nbody` makes full-sky maps of the matter overdensity in comoving shells, from particles that move under gravity.
The shells contain the halos, filaments, and voids that determine higher-order statistics.
You can pass them to [`lensing`](lensing.md) and [`clustering`](clustering.md) as you would [`lognormal`](lognormal.md) shells.
The shells are differentiable with respect to the initial white noise, the linear power spectrum, and the cosmology, and the memory of a gradient doesn't grow with the number of time steps.

## Choose a method

| Method | What it does | Use it for |
|---|---|---|
| [`lognormal_shells`](lognormal.md) | No particles; reproduces the spectra you give it | Many cheap skies; with shifts fitted to an N-body run, better skewness than `pm_shells` |
| `lpt_shells` | Second-order Lagrangian perturbation theory (2LPT) | Large scales, and fields reconstructed from a survey |
| `pm_shells` | 2LPT, then a particle-mesh (PM) integrator with FastPM's kick-drift-kick steps | Nonlinear structure down to the mesh cell |
| [`emulator_shells`](nbody-subgrid.md) | An N-body emulator in place of the integrator | Small scales, in 150.2 s per lightcone against 8.0 s for `pm_shells` |

## Usage

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.fields import nbody

cosmo = theory.Cosmology(omega_m=0.279, omega_b=0.046, h=0.7, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0)
k = jnp.geomspace(1e-4, 50.0, 1024)                          # Mpc^-1
pk = theory.linear_matter_power(cosmo, k, 0.0)
box, n = 1000.0 / 0.7, 512                                   # Mpc, particles per side
chi_edges = np.arange(21) * 150.0 / 0.7                      # 20 shells to 3000 Mpc/h

latents = jax.random.normal(jax.random.key(0), (n, n, n), dtype=jnp.float32)
delta = nbody.linear_field(latents, box, k, pk)
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048)
windows = nbody.shell_windows(cosmo, chi_edges)              # the same shells for theory / lognormal
```

Lengths are comoving Mpc, without $h$, and the box repeats periodically to fill the lightcone.
Turn on `jax_enable_x64` and keep the particle arrays in `float32`.
For lensing, pass `chi_edges` to [`lensing.born_weights`](lensing.md) too.

## Options

- **Accuracy.** `pm_shells` takes `n_steps_init` steps (default 4) before the lightcone, then one per `shells_per_step` shells (default 1), on a mesh of `mesh_factor * n` cells per side (default 2).
- **Bias, alignments, and electrons.** `operators` returns basis shells for bias and alignment models, whose parameters you then change without repainting ([Lagrangian operators](../studies/lagrangian-operators.md)).
- **A reconstructed density field.** Pass any linear density field at $z = 0$ as `delta`. `constrained_linear_field` masks and band-limits it and, given `latents`, `k`, and `pk`, fills in what the survey didn't observe, with too little power inside tapered mask edges.
- **Observer and box.** `observer=(x, y, z)` moves the observer. `periodic=False` paints the box once: pixels outside it get $\delta = -1$, which enters any full-sky harmonic transform.
- **Massive neutrinos.** If `cosmo.m_nu > 0`, `pm_shells` includes the SuperEasy linear response of Chen, Upadhye & Wong ([2021](https://arxiv.org/abs/2011.12504)). The particles are then cold dark matter plus baryons: make `delta` from $P_{cb}(k, a_{\rm init}) / D_1(a_{\rm init})^2$, not from the total-matter spectrum.

## Validation

![Shell and convergence statistics of lognormal, 2LPT and PM shells against the N-body lightcone](../figures/nbody_validation.png)

*Against the Gadget-2 lightcone of Takahashi et al. (2017), at `nside` 1024 and source redshift 1.03.*

| Model | $C_\ell^{\kappa\kappa}$ / reference at $\ell$ = 455, 911 | Skewness / reference at 2′, 5′, 10′ |
|---|---|---|
| Lognormal, shift 1 | 1.01, 0.99 | 0.48, 0.50, 0.54 |
| Lognormal, shifts fitted to the reference | 1.01, 0.99 | 0.92, 0.93, 0.96 |
| 2LPT, $512^3$ particles, $1000\,h^{-1}$Mpc | 0.46, 0.23 | 0.46, 0.48, 0.55 |
| PM, same box, 24 steps | 0.95, 0.88 | 0.81, 0.83, 0.87 |

- **Particle mesh.** PM matches the reference power within 2% for $140 \le \ell \le 300$. Power in a periodic box is 0.998, 1.000, and 1.015 times that of `pmwd` at $k = 0.1$, 0.5, and $1\,h$/Mpc.
  A lightcone takes 24.4 s on one A100 GPU (`validate_nbody.py`, `bench_nbody.py`).
- **Neutrinos.** Total-matter suppression is within 0.0066 of CAMB for $\sum m_\nu = 0.15$ eV and 0.0182 for 0.315 eV (`validate_nbody_neutrinos.py`).
- **Reconstructed fields.** On a synthetic survey, `lpt_shells` raises the correlation with the true convergence at $\ell \approx 290$ from 0.368 with linear growth to 0.547, and `pm_shells` to 0.550 at that coarse resolution (`validate_constrained_nbody.py`).

The scripts are in `validation/`.

## Limitations

- **Small scales at low redshift.** With $512^3$ particles, shells below $z \approx 0.3$ lose 20% to 45% of their power at $\ell \ge 450$. [Beyond the mesh](nbody-subgrid.md) describes two corrections.
- **Shot noise** isn't subtracted. In the box above it raises the power of distant shells by 4% to 19% at $\ell \ge 1400$.
- **Painting** lowers the power by 9% at $\ell =$ `nside`. Paint at twice the `nside` you analyze.
- **Physics.** The background has $\Omega_m$ and $w_0$ only, without radiation or $w_a$. Baryons, redshift-space distortions, and nonlinear neutrino clustering are missing.
- **Differentiation** is reverse-mode only, on one device.
