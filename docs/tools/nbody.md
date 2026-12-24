# `nbody`: matter shells from particle lightcones

`nbody` builds the same full-sky matter shells as [`lognormal`](lognormal.md), but from particles that move under gravity, so the shells contain the halos, filaments, and voids that determine higher-order statistics.
Starting from a white-noise field and a linear power spectrum, it draws Gaussian initial conditions in a periodic box and displaces particles with second-order Lagrangian perturbation theory (2LPT).
Optionally, it then evolves the particles with a particle-mesh (PM) N-body integrator that uses the FastPM kick-drift-kick scheme (Feng et al. 2016).
`nbody` paints each particle onto a HEALPix shell where it crosses the observer's past lightcone in the periodically tiled box, and you can pass the shells to [`lensing`](lensing.md) and [`clustering`](clustering.md) unchanged.
Everything is differentiable in the white noise, the linear power spectrum, and the cosmology.
Reverse-mode gradients cost memory independent of the number of steps, because the adjoint runs the integrator backward (as in `pmwd`, Li et al. 2022) rather than storing the trajectory.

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

`lpt_shells` stops at 2LPT.
`pm_shells` takes a few initial steps and then one step per `shells_per_step` shells, with a force mesh of `mesh_factor * n` cells per side (default 2).
Run with `jax_enable_x64` on and particle arrays in `float32`.
For lensing, pass `chi_edges` to [`lensing.born_weights`](lensing.md) so the Born quadrature uses the shells' top-hat edges.

With `operators` (any of `"1"`, `"delta"`, `"delta2"`, `"s2"`, `"nabla2delta"`, `"s"`, `"delta_s"`, `"s_s"`, `"t"` and `"nabla2s"`), `lpt_shells` and `pm_shells` return a dict of basis shells instead: each particle carries functions of the linear field at its initial position (`lagrangian_fields`), scaled by the growth at its crossing, and is painted with that weight.
Hybrid Lagrangian bias, Lagrangian intrinsic alignments and diffuse electrons are linear combinations of these shells, so their parameters change without repainting; [Lagrangian operators](../studies/lagrangian-operators.md) describes and validates them.

`lpt_shells`, `pm_shells`, and `emulator_shells` also accept any externally supplied 3D linear density field at $z = 0$ (such as a survey reconstruction) rather than white noise.
Pass `observer=(x, y, z)` to place the observer anywhere inside the box (for example `(box_size / 2,) * 3` for an observer-centered survey grid), and pass `periodic=False` to paint only the primary `[0, box_size)^3` box without periodic replication (pixels outside the box receive $\delta = -1$, which matters for full-sky harmonic transforms).
Use `constrained_linear_field` to band-limit and mask a supplied reconstruction (or, when given `latents`, `k`, `pk`, and an optional correlation curve `r_k`, to blend the reconstruction with white-noise prior power $P(k)$ across unobserved volume, masked large scales below `k_min`, and unresolved variance `1 - r(k)^2`; note that the real-space blend is not a 3D Hoffman–Ribak fill and suppresses power inside tapered mask edges).

When `cosmo.m_nu > 0` and `neutrinos=True` (the default), `pm_particles` and `pm_shells` include massive neutrinos through the SuperEasy linear response (Chen, Upadhye & Wong 2021, arXiv:2011.12504; Pierobon et al. 2024, arXiv:2410.05816).
They multiply the Poisson kernel by $S(k, a) = (1 - f_\nu) / [1 - f_\nu \sum_i w_i k_{{\rm FS}, i}(a)^2 / (k + k_{{\rm FS}, i}(a))^2]$ and scale the 1LPT initial momentum by $(\sqrt{1 + 24 S(k, a_{\rm init})} - 1)/4$.
To set the mass splitting, pass `num_massive_neutrinos` (default `1`) or `mass_fractions`.
Particles trace CDM plus baryons, so initialize them from $P_{cb}(k, a_{\rm init}) / D_1(a_{\rm init})^2$; `cb_to_total_matter_mesh` converts a 3D mesh to total matter.

## Validation

We compare against the full-sky Gadget-2 lightcone of Takahashi et al. (2017) at `nside` 1024, through the same Born weights, for a source plane at $z_s = 1.03$.
For each model, we paint 20 shells to $z = 1.42$ from the reference's linear power spectrum, and we give the lognormal model the reference shells' spectra.

| Model | $C_\ell^{\kappa\kappa}$ / ref. at $\ell$ = 455, 911 | Skewness / ref. at 2', 5', 10' | Wall time per lightcone |
|---|---|---|---|
| lognormal, shift 1 | 1.01, 0.99 | 0.48, 0.50, 0.54 | 10 to 17 s on 8 CPU cores, after an 18 s solve |
| lognormal, shifts fitted to the reference skewness | 1.01, 0.99 | 0.92, 0.93, 0.96 | same as lognormal |
| 2LPT, $512^3$, $1000\,h^{-1}$Mpc | 0.46, 0.23 | 0.46, 0.48, 0.55 | 9.9 s on one A100 |
| PM, 24 steps, $512^3$, $1000\,h^{-1}$Mpc | 0.95, 0.88 | 0.81, 0.83, 0.87 | 24.4 s on one A100 |

- With 24 steps, PM matches the reference convergence power to within 2% for $140 \le \ell \le 300$; force resolution in the low-redshift shells sets the shortfall at higher $\ell$.
- On a periodic box, `nbody`'s power spectrum matches `pmwd` with the same settings to 0.998, 1.000, and 1.015 at $k = 0.1$, 0.5, and $1\,h$/Mpc.
- On the one lightcone both can run ($256^3$ particles), `nbody` is 22 times faster than `jax-fli`, and the two agree in convergence power to 5% at $\ell \le 450$ and in skewness to 2%.
- On a periodic box, `nbody` takes 0.65 to 1.14 times the time of `pmwd`, and its gradient fits $448^3$ particles on one 40 GB A100, more than the other differentiable PM codes we tested.

Numbers from `validation/validate_nbody.py` and `validation/bench_nbody.py`.

![Shell and convergence statistics of lognormal, 2LPT and PM shells against the N-body lightcone](../figures/nbody_validation.png)

*PM shells recover most of the N-body convergence power and skewness, while lognormal shells with shift 1 and 2LPT shells have about half the skewness.*

We checked the SuperEasy massive-neutrino response against CAMB:

- For three degenerate species ($\sum m_\nu = 0.06, 0.15, 0.315$ eV) at $z \in \{0, 1, 3\}$, `supereasy_factor` matches CAMB's $\sqrt{P_{\rm tot}/P_{cb}}$ to a maximum $|S_{\rm SE} - S_{\rm CAMB}|$ of 0.00034, 0.00071, and 0.00132.
- On paired $64^3$ boxes ($2\times$ mesh, 16 steps from $a_{\rm init} = 0.05$, $L = 1000$ and $400\,h^{-1}$Mpc), total-matter suppression tracks CAMB HMcode-2020 and linear theory within $\sim 0.3\%$ at $k \le 0.13\,h$/Mpc.
  The maximum error is 0.0066 for 0.15 eV and 0.0182 for 0.315 eV, against 0.060 and 0.118 with `neutrinos=False`; $64^3$ force softening of the nonlinear spoon causes the turn-up at high $k$.
- Reverse-mode $\partial / \partial m_\nu$ matches central finite differences to $2.89 \times 10^{-8}$ (`pm_particles`) and $3.19 \times 10^{-8}$ (`pm_shells`).
- On 2 CPU threads ($64^3$, $2\times$ mesh, 10 steps), a run with SuperEasy takes 1.93 s against 1.71 s without it (1.13×).

Numbers in `validation/results/nbody_neutrinos_validation.json`, from `validation/validate_nbody_neutrinos.py`.

![SuperEasy massive neutrino transfer ratio and paired PM suppression against CAMB](../figures/nbody_neutrinos.png)

*The SuperEasy transfer ratio follows CAMB, and paired PM runs reproduce the total-matter suppression on large scales.*

We checked external initial-field evolution on a synthetic northern-cap lightcone (`192^3` particles in a single non-periodic `3840 Mpc` box, Nyquist $k_{\rm Nyq} = 0.157\,\text{Mpc}^{-1}$, `observer=(1920, 1920, 200) Mpc`, 9 shells spanning $0.40 < z < 1.00$, `nside = 256`, `validation/validate_constrained_nbody.py`, `validation/results/constrained_nbody_validation.json`).
From the true initial field, we built a noisy, 3D-masked Wiener reconstruction missing large scales ($k < 0.015\,\text{Mpc}^{-1}$) with a DESI-LRG-like $r(k)$ curve and compared predicted convergence and $E$-mode shear against the same-resolution true PM lightcone:

- Moving from linear growth (4 radial samples per 200 Mpc shell, which slightly penalizes the linear baseline by radial aliasing) to `lpt_shells` (0.7 s on 16 CPU cores) raises $r(\ell \approx 290)$ from 0.368 to 0.547 and shape-noise-limited S/N from 19.1 to 22.6.
- At this coarse resolution ($\ell \le 384$), evolving the same posterior mean with `pm_shells` (20.7 s) raises the small-scale transfer ratio $T(\ell \approx 290)$ from 0.398 to 0.480 while leaving $r(\ell \approx 290) = 0.550$ and S/N $= 22.7$ nearly unchanged.
- Completing masked large scales, unresolved variance, and exterior volume with `constrained_linear_field` restores near-unit transfer ($T = 0.99$–$1.10$ across $100 \le \ell \le 384$, and $0.89$–$0.95$ below $\ell = 100$) in single posterior draws, and a 4-draw average converges toward the posterior-mean correlation.
- Unit tests (`tests/test_nbody.py`) verify observer-shift parity with rolled periodic boxes, non-periodic observer-centered shells, and finite-difference gradients through `constrained_linear_field`, `lpt_shells`, and `pm_shells`.

## Limitations

- PM forces are softened at the mesh cell: with $512^3$ particles, the shells below $z \approx 0.3$ lose 20% to 45% of their power at $\ell \ge 450$; [beyond the mesh](nbody-subgrid.md) compares a fitted PGD correction and the N-body emulator.
- `nbody` doesn't subtract particle shot noise, which raises the power of distant shells by 4% to 19% at $\ell \ge 1400$ at $512^3$ in $1000\,h^{-1}$Mpc.
- Bilinear painting smooths like a one-pixel tent filter (power down 9% at $\ell = $ `nside`); paint at twice the `nside` you analyze.
- Lognormal shells with fitted shifts match the N-body skewness better than PM, but you need an N-body run to fit the shifts.
- `pmwd`'s gradient is 1.5 times faster at $256^3$, and DISCO-DJ's BullFrog integrator is more accurate than the FastPM scheme at 10 steps.
- The background includes $\Omega_m$ and $w_0$ only, with no radiation or $w_a$.
  Massive neutrinos enter through the SuperEasy linear response, with no nonlinear neutrino clustering, and `nbody` doesn't model baryons or redshift-space distortions.
- `nbody` supports reverse-mode differentiation only, on a single device.
