# `nbody` beyond the mesh: PGD and the N-body emulator

A particle-mesh (PM) force is softened at the mesh cell, so [`nbody`](nbody.md) shells miss small-scale power and non-Gaussianity, most of all at low redshift.
`nbody` offers two differentiable corrections.
`pm_shells(..., pgd=Pgd(...))` shifts the particles before painting by the potential-gradient-descent (PGD) correction of Dai, Feng & Seljak (2018): $\alpha a^\mu$ times the PM force with its Poisson kernel multiplied by $\exp[-(k_l/k)^2 - (k/k_s)^4]$, with $k$ in Mpc$^{-1}$.
`emulator_shells` replaces the dynamics with the field-level emulator of Jamieson et al. (2025, arXiv:2408.07699), `jax_nbody_emulator`, which maps the Zel'dovich displacement to the N-body displacement given $\Omega_m$ and the growth $D_1$, trained on Quijote at $1.95\,h^{-1}\mathrm{Mpc}$ particle spacing.
`emulator_shells` evaluates the network at every `shells_per_node`-th shell edge, moves each particle linearly in $D_1$ between nodes to its lightcone crossing, and supports the same `operators` basis as `pm_shells`.

## Usage

```python
pgd = nbody.Pgd(alpha=0.0263, mu=-0.083, k_l=0.769, k_s=4.20)  # Mpc^-1: 512^3 low-z fit below
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048, pgd=pgd)

# pip install narcissus[nbody-emulator]; box / n must be 1000/512 Mpc/h (not checked)
shells = nbody.emulator_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048,
                               shells_per_node=2, tile=128)
```

`emulator_displacement` emulates one periodic box, padded by the network's 48-cell reach, in `tile`$^3$ blocks.
On CPU, `nbody` uses a hand-written channels-last convolution adjoint (`_conv_valid`), which XLA runs 15× (forward) and 20× (gradient) faster inside the block loop than the package's layers.
On GPU, `nbody` dispatches directly to native `jax.lax.conv_general_dilated` (cuDNN TensorCore forward and VJP); the forward passes agree with `jax_nbody_emulator` to float32 rounding ($2 \times 10^{-7}$ of the maximum).
Use `tile = 128` for forward GPU runs on an 80 GB H100 (2.15× faster than `tile = 64` for +2.3 GB VRAM) and `tile = 64` for reverse-mode gradients.

## Validation

We ran full-scale $512^3$ lightcones in a $1000\,h^{-1}\mathrm{Mpc}$ box (exact Quijote training spacing, 16 shells of $150\,h^{-1}\mathrm{Mpc}$ out to $z = 1.03$, painted at `nside = 2048` and `1024`, 2 independent realizations per model) on an NVIDIA H100 80 GB GPU and compared with the held-out Takahashi et al. (2017) `r001` lightcone through the same painting kernel and Euclid-like ($z_s = 1.03$) and UNIONS-like ($z_s = 0.64$) Born weights.
All ratios below are for `nside_paint = 2048` analyzed at `nside = 1024`; shot-noise-subtracted ratios subtract the exact particle shot noise $\sum_i w_i^2\,4\pi/N_i$ (`1.9%`, `4.6%`, `9.1%` of the Euclid reference at $\ell = 455, 911, 1447$, and `2.5%`, `6.0%`, `12.4%` for UNIONS).

### Euclid-like lensing ($z_s = 1.03$, `nside_paint = 2048`, H100 80 GB)

| Model | $C_\ell^{\kappa\kappa}$/ref raw ($\ell = 227, 455, 911, 1447$) | $C_\ell^{\kappa\kappa}$/ref shot-sub | Skewness / ref (2', 5', 10') | Kurtosis / ref (2', 5', 10') | Peaks $\nu \ge 3$ (5') | Steady wall time | Peak GPU RAM |
|---|---|---|---|---|---|---:|---:|
| PM, 2× mesh | `0.979, 0.942, 0.880, 0.881` | `0.972, 0.923, 0.834, 0.790` | `0.778, 0.796, 0.846` | `0.536, 0.554, 0.615` | `0.829` | 8.0 s | 28.6 GB |
| Emulator (`tile = 64`, `spn = 2`) | `1.001, 1.012, 1.038, 1.143` | **`0.994, 0.993, 0.992, 1.052`** | **`0.964, 0.980, 0.999`** | **`0.848, 0.874, 0.914`** | **`1.115`** | 150.2 s | 31.7 GB |
| PM + PGD (512³ low-$z$ refit) | `1.009, 1.061, 1.215, 1.509` | `1.002, 1.042, 1.169, 1.418` | `1.264, 1.248, 1.147` | `1.508, 1.465, 1.260` | `1.361` | 9.6 s | 31.8 GB |

### UNIONS-like lensing ($z_s = 0.64$, `nside_paint = 2048`, H100 80 GB)

| Model | $C_\ell^{\kappa\kappa}$/ref raw ($\ell = 227, 455, 911, 1447$) | $C_\ell^{\kappa\kappa}$/ref shot-sub | Skewness / ref (2', 5', 10') | Kurtosis / ref (2', 5', 10') | Peaks $\nu \ge 3$ (5') |
|---|---|---|---|---|---|
| PM, 2× mesh | `0.940, 0.886, 0.795, 0.775` | `0.929, 0.860, 0.735, 0.650` | `0.702, 0.722, 0.776` | `0.440, 0.460, 0.517` | `0.763` |
| Emulator (`tile = 64`, `spn = 2`) | `0.983, 1.003, 1.030, 1.141` | **`0.972, 0.978, 0.970, 1.017`** | **`0.897, 0.922, 0.955`** | **`0.719, 0.757, 0.822`** | **`1.082`** |
| PM + PGD (512³ low-$z$ refit) | `1.003, 1.102, 1.322, 1.680` | `0.992, 1.076, 1.262, 1.555` | `1.293, 1.282, 1.178` | `1.504, 1.468, 1.266` | `1.262` |

![Sub-grid comparison](../figures/nbody_subgrid.png)

- **Large-scale recovery in the $1\,h^{-1}\mathrm{Gpc}$ box:** unlike earlier $128^3$ ($250\,h^{-1}\mathrm{Mpc}$) tests that missed 5%–15% of power below $\ell = 500$, the $512^3$ $1000\,h^{-1}\mathrm{Mpc}$ emulator matches the shot-noise-subtracted Euclid-like $C_\ell^{\kappa\kappa}$ within **0.8%** across $227 \le \ell \le 911$ (`0.994, 0.993, 0.992`, and `1.052` at $\ell = 1447$) and matches skewness within **0.1% at 10'**, **2.0% at 5'**, and **3.6% at 2'**.
- **3D periodic box (panel a):** on a $512^3$ $1000\,h^{-1}\mathrm{Mpc}$ box at $z = 0$, the emulator matches HMcode-2020 within 3.5% across $0.1 \le k \le 1.5\,h\,\mathrm{Mpc}^{-1}$ (`0.965, 0.976, 0.995, 0.988, 0.966` at $k = 0.1, 0.3, 0.5, 1.0, 1.5\,h\,\mathrm{Mpc}^{-1}$), lifting power by `1.16×` and `1.38×` over 2×-mesh PM at $k = 1.0$ and $1.5\,h\,\mathrm{Mpc}^{-1}$ in 17 s steady-state per snapshot.
- **Painting at `nside = 2048` vs `1024`:** painting directly at `nside = 2048` and downgrading to `1024` cuts pixel-window aliasing at $\ell = 1447$ by 4% (`emulator` Euclid shot-sub `1.052` vs `1.093`) at nearly identical wall time (150.2 s vs 149.2 s) and +0.8 GB VRAM.
- **Full-scale PGD refit:** fitting PGD directly at $512^3$ (`nside = 1024`, $\ell_{\max} = 1800$, shells 1–4 covering $z \le 0.27$) converges cleanly to small scales ($\alpha = 0.0263, \mu = -0.083, k_l = 1.10\,h\,\mathrm{Mpc}^{-1}, k_s = 6.0\,h\,\mathrm{Mpc}^{-1}$, 10.4 s/iter), eliminating the large-scale boost seen in $128^3$ fits. However, fitting only $z \le 0.27$ leaves the redshift scaling $\mu$ weakly constrained, so PGD overshoots higher-redshift shells (`+17%` at $\ell = 911$, `+42%` at $\ell = 1447$ for Euclid); production PGD fits must span the full redshift range of the lightcone.

### GPU forward and reverse-mode gradient scaling (NVIDIA H100 80 GB, 16 shells)

Measured in isolated subprocesses with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` (`validation/bench_nbody_gpu_gradients.py`, `validation/results/subgrid_gpu_gradients.json`):

| Configuration | Mode | Steady time | First call | Peak GPU RAM | Status |
|---|---|---:|---:|---:|---|
| PM, $256^3$, `nside = 1024`, all 10 ops (15 ch) | forward | 5.1 s | 28.4 s | 36.9 GB | OK |
| PM, $256^3$, `nside = 1024`, all 10 ops (15 ch) | grad | 38.7 s | 130.2 s | 33.2 GB | OK |
| PM, $384^3$, `nside = 1024`, all 10 ops (15 ch) | grad | 152.7 s | 244.5 s | 56.7 GB | OK |
| PM, $512^3$, `nside = 1024`, all 10 ops (15 ch) | forward | 45.3 s | 67.4 s | 63.4 GB | OK |
| PM, $512^3$, `nside = 1024`, all 10 ops (15 ch) | grad | — | — | >80 GB (82.2 GiB req.) | OOM |
| PM, $512^3$, `nside = 2048`, matter only | grad | **240.5 s** | 303.3 s | **55.7 GB** | OK |
| PM, $512^3$, `nside = 2048`, all 10 ops (15 ch) | forward | — | — | >80 GB (48 GB output alone) | OOM |
| Emulator, $256^3$, `tile = 64`, `nside = 1024` | forward | 27.1 s | 46.6 s | 7.5 GB | OK |
| Emulator, $256^3$, `tile = 64`, `nside = 1024` | grad | 220.0 s | 356.9 s | 13.6 GB | OK |
| Emulator, $512^3$, `tile = 64`, `nside = 1024` | forward | 152.1 s | 163.1 s | 31.7 GB | OK |
| Emulator, $512^3$, `tile = 128`, `nside = 1024` | forward | **70.7 s** | 104.4 s | **34.0 GB** | OK |
| Emulator, $512^3$, `tile = 64`, `nside = 1024` | grad | **1063.0 s** | 1063.0 s | **44.7 GB** | OK |
| Emulator, $512^3$, `tile = 64`, `nside = 1024`, all 10 ops | forward | — | — | >80 GB | OOM |

Numbers from `validation/validate_subgrid.py` (`fit`, `simulate`, `compare`, `emubox`), `validation/plot_subgrid.py`, and `validation/bench_nbody_gpu_gradients.py` (`validation/results/subgrid_validation.json`, `subgrid_emulator_box.json`, `subgrid_gpu_gradients.json`).

## Limitations

- The emulator only knows $\Lambda$CDM with $0.1 < \Omega_m < 0.5$ at the Quijote lattice spacing ($1.95\,h^{-1}\mathrm{Mpc}$); `w0` enters only the background distances and growth.
- On a single 80 GB GPU, `pm_shells` reverse-mode gradients with all 10 Lagrangian operators (15 channels) fit through $384^3$ (`nside = 1024`, 56.7 GB), and matter-only gradients fit at $512^3$, `nside = 2048` (55.7 GB); `emulator_shells` matter gradients fit at $512^3$, `nside = 1024` (`tile = 64`, 44.7 GB), whereas carrying all 19 `lagrangian_fields` columns alongside the 3D V-Net tiles at $512^3$ exceeds 80 GB (use the 5 scalar operators or split scalar and spin-2 passes).
- On CPU, `emulator_displacement` costs about 10 s per $32^3$ block; run $512^3$ lightcones on a GPU.
- Fitting PGD on only the lowest-redshift shells ($z \le 0.27$) leaves $\mu$ unconstrained and over-boosts high-redshift shells; fit across the full redshift range of the target survey.
