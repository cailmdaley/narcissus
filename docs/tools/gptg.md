# `gptg`: generalized point-transformed Gaussian shells

`gptg` draws correlated matter shells like [`lognormal`](lognormal.md), using the smooth two-tailed point transforms of Zhong et al. (2025, arXiv:2411.04759, PRD 111, 103507).
It maps a correlated unit-variance Gaussian field $x \sim \mathcal{N}(0, 1)$ through a monotone function whose underdense and overdense slopes are independent.
`gptg` reproduces the target auto- and cross-shell angular power spectra $C_\ell^{ij}$ without the hard void floor at $-\lambda$ of the shifted lognormal.
It provides two transforms:

- **DoubleLog ($G_4^{\rm inv}$), four parameters:** $h(x) = e^{a_1 x - a_1^2 / 2} \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$, `params = (a1, a2, x0, t)`.
- **GPTG ($G_5^{\rm inv}$), five parameters:** $h(x) = \bigl(e^{a_1 x - a_1^2 / 2} + b x\bigr) \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$, `params = (a1, a2, x0, t, b)`.

`gptg` normalizes both forms to zero mean and unit variance by Gauss–Hermite quadrature.
`solve_gptg_spectra` jointly solves each diagonal shell's total standard deviation $s_i \ge \sqrt{\mathrm{cl2var}(C_\ell^{ii})}$ and unit-variance Gaussian spectrum ($\mathrm{cl2var}(G_\ell^{ii}) = 1$) so the band-limited map recovers $C_\ell^{ij}$ across all $\ell \le \ell_{\max}$ even when the nonlinear transform leaks variance above $\ell_{\max}$.
Setting $a_1 = a_2 = \alpha$ and $b = 0$ recovers the exact shifted lognormal with $\sigma_g = \alpha$ and $\lambda = \sigma / \sqrt{e^{\alpha^2} - 1}$.
`gptg` maps correlations through the orthonormal probabilists' Hermite (Mehler) expansion $\xi_Y^{ij}(\rho) = \sum_{k=1}^K c_{i,k} c_{j,k} \rho^k$, and inverts it with the Gauss–Newton solver and implicit differentiation of `lognormal`.
Every function runs in JAX and supports differentiation with respect to `shell_cls`, `params`, and `latents`.

## Usage

```python
import jax.numpy as jnp
from narcissus.fields import gptg, lognormal

# Fit parameters to a reference map at the target smoothing scale
params = jnp.stack([gptg.fit_gptg_params(ref_map, five_param=False) for ref_map in ref_maps])

# Draw correlated shells (or compose solve_gptg_spectra + lognormal.correlate_latents + gaussian_alms_to_gptg_shells)
latents = lognormal.white_noise_latents(key, lmax, shape=(n_shells,))
shells = gptg.gptg_shells(cls, params, latents, nside=nside, lmax=lmax, order=32, n_quad=96, nthreads=2)
```

`lognormal_params(shift, std)` returns `(alpha, alpha, 0, 1)` for a shifted lognormal.
`solve_gptg_spectra` returns `(gls, scales)`, where `gls` are unit-variance Gaussian spectra.

## Validation

- **Exact limits and gradients** (`validation/validate_gptg.py`, `validation/results/gptg_validation.json`): In the lognormal limit (2 shells, `nside = 32`, `lmax = 64`), the spectrum solve matches `lognormal` to $7.67 \times 10^{-12}$ maximum relative error and the maps match to $1.68 \times 10^{-12}$ relative RMS. Reverse-mode gradients of `gptg_shells` (`nside = 8`, `lmax = 12`, `order = 24`) match central finite differences to $7.73 \times 10^{-10}$ (`shell_cls`), $2.96 \times 10^{-9}$ (`params`), and $1.17 \times 10^{-10}$ (`latents`). On 2 PM shells with distinct $G_5^{\rm inv}$ transforms (`nside = 256`, `lmax = 512`, 12 realizations, $\ell \in [30, 250]$), `gptg` recovers 1.002 (`auto0`), 0.989 (`auto1`), and 0.998 (`cross01`) of the target spectra.
- **Takahashi et al. (2017) convergence at 5 arcmin** (`validation/validate_gptg_takahashi.py --also-unsmoothed`, `validation/results/gptg_takahashi.json`): We downgraded full-sky `zs16` ($z = 1.0334$) maps `r000` (fit) and `r001` (scatter) from `nside = 4096` to `nside = 1024` (3.44 arcmin pixels), smoothed them with a 5 arcmin FWHM Gaussian beam (`lmax = 2048`), fitted each model to smoothed `r000`, and drew 8 full-sky realizations per model with shared latent phases (`r000`: $\sigma = 0.009546$, skewness $1.238$, excess kurtosis $4.249$; `r001`: $0.980\times$ skewness, $0.935\times$ kurtosis):

| Model (fitted at 5 arcmin) | $C_\ell / C_\ell^{r000}$ ($\ell \in [30, 1500]$) | Skewness / `r000` | Excess kurtosis / `r000` | Void PDF err ($\nu \in [-3, -1.75]$) | High PDF err ($\nu \in [2, 5]$) |
|---|---:|---:|---:|---:|---:|
| Shifted lognormal (skew, $\lambda = 0.02433$) | 1.003 | 1.004 | 0.676 | 0.918 | 0.144 |
| Shifted lognormal (quantile, $\lambda = 0.01740$) | 1.003 | 1.474 | 1.522 | 1.000 | 0.344 |
| DoubleLog ($G_4^{\rm inv}$) | 0.999 | 0.979 | 1.009 | 0.109 | 0.030 |
| 5-param GPTG ($G_5^{\rm inv}$) | 0.999 | 1.000 | 1.054 | 0.050 | 0.047 |

Both `gptg` forms beat the shifted lognormal decisively when you fit them at the target 5 arcmin scale.
The skewness-matched shifted lognormal cuts off voids at $\nu = -2.55$, leaving $P/P_{r000} = 0.033$ at $\nu = -2.125$ and $0.000$ at $\nu = -2.625$, while overshooting the high tail by 12–19% and underestimating excess kurtosis by 32% (quantile matching makes it worse because one parameter cannot fit both tails; note that summing 16 per-shell lognormal maps softens the floor to 0.407 at $\nu = -2.625$ in `validation/results/nbody_validation.json`).
$G_5^{\rm inv}$ tracks the deep-void PDF to $0.976$ at $\nu = -2.125$ and $1.023$ at $\nu = -2.625$ (`r001`: $0.991$, $0.951$), while $G_4^{\rm inv}$ stays within 5% across $\nu \in [2, 5]$ and matches excess kurtosis to 0.9%.
For minima at $\nu = -2.25$ and $-2.75$, `lognormal` drops to $0.039$ and $0.000$, whereas $G_4^{\rm inv}$ gives $1.005$ and $0.717$ and $G_5^{\rm inv}$ gives $0.929$ and $1.000$ (`r001`: $0.981$, $0.995$).
For peaks in $\nu \in [2.75, 4.25]$, `lognormal` overshoots by 20–30%, whereas $G_4^{\rm inv}$ stays within 4–11% and $G_5^{\rm inv}$ within 3–18%.

- **Speed** (1 shell, `nside = 1024`, `lmax = 2048`, 2 CPU threads, warm): `gptg` solves in 1.0–1.1 s and generates a map in 1.42 s ($G_4^{\rm inv}$) or 1.53 s ($G_5^{\rm inv}$), against 0.5–0.6 s and 1.13 s for `lognormal` (peak RSS 2.06 GB including the 8-neighbor peak table).

![GPTG power spectrum, PDF, peak and minimum counts against Takahashi r000 and r001 at 5 arcmin](../figures/gptg_validation.png)

*8 full-sky realizations at `nside = 1024` (`lmax = 2048`, 5 arcmin FWHM) against Takahashi et al. (2017) `zs16` `r000` (fit) and the shaded $|r001/r000 - 1|$ scatter: binned power spectrum (left), one-point PDF ratio (middle), and peak (solid) and minimum (dashed) counts (right).*

- **Per-shell lightcone against 16 Takahashi et al. (2017) matter shells** (`validation/validate_gptg_pershell.py`, `validation/results/gptg_pershell.json`, 8 full-sky realizations at `nside = 1024`, `lmax = 2048`, Born-projected to $z_s = 1.0334$): We test two per-shell workflows against `lognormal` with unit shift ($\lambda = 1$) and per-shell skewness-matched shift (`ln_skew`).
  1. *Unsmoothed per-shell fit $\to$ Born $\to$ 5 arcmin smooth:* Every model recovers $C_\ell^{\kappa\kappa}$ to $0.9992\text{–}0.9994$ ($\ell \in [30, 1500]$). Per-shell `ln_skew` outperforms unsmoothed per-shell `gptg` on skewness ($0.952$ vs $1.135$), excess kurtosis ($1.047$ vs $1.252$), void PDF error ($0.156$ vs $0.518$), and deep minima ($0.069$ vs $0.270$), because summing 16 correlated shells softens lognormal's void floor while post-hoc smoothing mixes pixels across heavy-tailed unsmoothed matter shells. `gptg` improves only high peaks ($0.018$ vs $0.035$).
  2. *Scale-matched 5 arcmin per-shell fit $\to$ Born directly* (exploiting commutativity of Born projection and isotropic smoothing): Every model closes on $C_\ell^{\kappa\kappa}$ to $0.9992\text{–}0.9993$. Per-shell `gptg` decisively beats `ln_skew` on excess kurtosis ($1.041$ for $G_5^{\rm inv}$ and $1.085$ for $G_4^{\rm inv}$ vs $1.393$ for `ln_skew`), skewness ($1.003\text{–}1.007$ vs $1.021$), high-tail PDF error ($0.016\text{–}0.022$ vs $0.028$), and deep-minimum counts ($0.023$ vs $0.071$). Both `ln_skew` and `gptg` overshoot high peaks by $18\text{–}20\%$ because point transforms omit non-Gaussian 2D filamentary morphology and cross-shell radial bispectra.

| Per-shell workflow (16 shells, 5 arcmin $\kappa$) | $C_\ell / C_\ell^{\rm Tak}$ | Skewness | Excess kurtosis | Void PDF err | High PDF err | High peaks err | Deep minima err |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unsmoothed: `lognormal` ($\lambda = 1$) | 0.9992 | 0.504 | 0.244 | 3.003 | 0.305 | 0.191 | 1.137 |
| Unsmoothed: `lognormal` (skew) | 0.9994 | 0.952 | 1.047 | 0.156 | 0.050 | 0.035 | 0.069 |
| Unsmoothed: DoubleLog ($G_4^{\rm inv}$) | 0.9992 | 1.135 | 1.252 | 0.518 | 0.066 | 0.018 | 0.270 |
| Unsmoothed: 5-param GPTG ($G_5^{\rm inv}$) | 0.9992 | 1.134 | 1.249 | 0.518 | 0.067 | 0.018 | 0.270 |
| 5 arcmin scale-matched: `lognormal` (skew) | 0.9993 | 1.021 | 1.393 | 0.119 | 0.028 | 0.184 | 0.071 |
| 5 arcmin scale-matched: DoubleLog ($G_4^{\rm inv}$) | 0.9992 | 1.007 | 1.085 | 0.096 | 0.016 | 0.198 | 0.023 |
| 5 arcmin scale-matched: 5-param GPTG ($G_5^{\rm inv}$) | 0.9992 | 1.003 | 1.041 | 0.102 | 0.022 | 0.204 | 0.023 |

![Per-shell GPTG versus lognormal on 16 Takahashi matter shells at 5 arcmin](../figures/gptg_pershell.png)

*8 full-sky realizations of 16 correlated shells Born-projected to $z_s = 1.0334$ against Takahashi `r000`: unsmoothed per-shell fits smoothed after projection (top) and 5 arcmin scale-matched per-shell fits projected directly (bottom).*

## Limitations

- **Calibrate at the target smoothing scale (both projected and per-shell).** Fitting `gptg` to unsmoothed maps and smoothing afterward degrades void-tail errors to $0.52\text{–}0.71$ and overshoots skewness by $13\text{–}15\%$ and kurtosis by $20\text{–}25\%$, whether applied to projected convergence or per matter shell. On unsmoothed matter shells that will be smoothed after projection, skewness-matched per-shell `lognormal` outperforms per-shell `gptg`; use per-shell `gptg` only when you fit at the analysis smoothing scale.
- **No non-Gaussian morphology or cross-shell bispectrum.** All point transforms remain biased beyond full-sky scatter: scale-matched per-shell `gptg` overshoots high peaks ($\nu \in [2.5, 5]$) by $20\%$ and slightly overshoots the deepest void bin ($\nu = -2.625$) to $1.28\text{–}1.32$, while projected `gptg` undercounts rare peaks at $\nu = -1.25$ ($0.60\text{–}0.62$) and overcounts rare minima at $\nu = 1.75$ ($1.39\text{–}1.50$).
- **Empirical calibration only.** `fit_gptg_params` fits the quantiles of a reference map; it does not predict parameters from cosmology alone.
- **No upstream code.** Zhong et al. (2025) release no reference code, so we validate against `lognormal` limits and Takahashi et al. (2017) maps rather than an independent implementation.
