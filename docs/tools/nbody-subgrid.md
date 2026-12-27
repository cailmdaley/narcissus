# `nbody` beyond the mesh: PGD and the N-body emulator

The particle-mesh (PM) force is softened at the mesh cell, so [`pm_shells`](nbody.md) misses small-scale power and skewness, most of all at low redshift.
`nbody` has two differentiable ways to recover them.

## Choose a correction

| | N-body emulator, `emulator_shells` | Potential-gradient descent (PGD), `pm_shells(..., pgd=...)` |
|---|---|---|
| What it does | Replaces the dynamics with the field-level emulator of Jamieson et al. ([2025](https://arxiv.org/abs/2408.07699)) | Shifts particles along a band-passed PM force before painting (Dai, Feng & Seljak 2018) |
| Fitting | None | Four parameters, to an N-body reference at your resolution |
| Valid for | $\Lambda$CDM with $0.1 < \Omega_m < 0.5$, at one particle spacing | The resolution and redshifts you fitted |
| Time for the lightcone below | 150.2 s | 9.6 s, against 8.0 s without PGD |

**Use the emulator if your run is in its range.**
The PGD parameters below were fitted at $z \le 0.27$ only, and give too much power at higher redshift.

## Usage

```python
pgd = nbody.Pgd(alpha=0.0263, mu=-0.083, k_l=0.769, k_s=4.20)  # Mpc^-1: 512^3 low-z fit below
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048, pgd=pgd)

# pip install narcissus[nbody-emulator]; box / n must be 1000/512 Mpc/h (not checked)
shells = nbody.emulator_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048,
                               shells_per_node=2, tile=128)
```

The inputs are those of [`nbody`](nbody.md), in comoving Mpc without $h$.

- **Particle spacing.** The emulator was trained at $1000/512\,h^{-1}$Mpc, and `emulator_shells` doesn't check yours. At another spacing it's inaccurate, and you get no warning.
- **`shells_per_node`** sets how often the emulator runs: at every second shell edge here. In between, particles move linearly in the growth factor.
- **`tile`** changes only speed and memory. On an 80 GB GPU, use 128 for forward runs and 64 for gradients.
- **PGD parameters.** The shift is $\alpha a^\mu$ times the PM force, filtered by $\exp[-(k_l/k)^2 - (k/k_s)^4]$. Fit them over the whole redshift range of your lightcone; otherwise $\mu$ is barely constrained.
- **`operators`** works in both functions, as in [`nbody`](nbody.md).

## Validation

![Sub-grid comparison](../figures/nbody_subgrid.png)

We ran $512^3$ particles in a $1000\,h^{-1}$Mpc box, with 16 shells to $z = 1.03$, twice per model.
The reference is a lightcone of Takahashi et al. (2017) that wasn't used in the PGD fit.
We painted at `nside` 2048, analyzed at 1024, and subtracted particle shot noise from the power.
The table gives ratios to the reference:

| Sources | Model | $C_\ell^{\kappa\kappa}$ at $\ell$ = 227, 455, 911, 1447 | Skewness at 2′, 5′, 10′ | Peaks above $3\sigma$, 5′ |
|---|---|---|---|---:|
| Euclid-like, $z_s = 1.03$ | PM | 0.972, 0.923, 0.834, 0.790 | 0.778, 0.796, 0.846 | 0.829 |
| | Emulator | 0.994, 0.993, 0.992, 1.052 | 0.964, 0.980, 0.999 | 1.115 |
| | PM + PGD | 1.002, 1.042, 1.169, 1.418 | 1.264, 1.248, 1.147 | 1.361 |
| UNIONS-like, $z_s = 0.64$ | PM | 0.929, 0.860, 0.735, 0.650 | 0.702, 0.722, 0.776 | 0.763 |
| | Emulator | 0.972, 0.978, 0.970, 1.017 | 0.897, 0.922, 0.955 | 1.082 |
| | PM + PGD | 0.992, 1.076, 1.262, 1.555 | 1.293, 1.282, 1.178 | 1.262 |

In a periodic box at $z = 0$, the emulator's matter power is within 3.5% of HMcode-2020 for $0.1 \le k \le 1.5\,h\,\mathrm{Mpc}^{-1}$.

`validation/validate_subgrid.py` and `validation/plot_subgrid.py` reproduce these numbers.

## What fits on an 80 GB GPU

Peak memory for 16 shells, on an H100:

| Run | Forward | Gradient |
|---|---:|---:|
| PM, $512^3$, `nside` 2048, matter only | 28.6 GB | 55.7 GB |
| PM, $384^3$, `nside` 1024, all 10 operators | not measured | 56.7 GB |
| PM, $512^3$, `nside` 1024, all 10 operators | 63.4 GB | out of memory |
| Emulator, $512^3$, `nside` 1024, matter only, `tile=64` | 31.7 GB | 44.7 GB |
| Emulator, $512^3$, `nside` 1024, all 10 operators, `tile=64` | out of memory | not measured |

The PM gradient takes 240.5 s and the emulator's 1063.0 s (`validation/bench_nbody_gpu_gradients.py`).

## Limitations

- The emulator knows only $\Lambda$CDM: `w0` changes distances and growth, but not the nonlinear structure. `emulator_shells` has no neutrino option.
- On a CPU the emulator takes about 10 s per $32^3$ block, so run $512^3$ lightcones on a GPU.
