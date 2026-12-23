# Gradients

Every differentiable function in `narcissus` has derivatives that agree with finite differences to better than $10^{-9}$ in `float64`, and forward and reverse mode agree to better than $10^{-12}$.
One parametrized test, `tests/test_gradients.py`, checks 96 cases across `sht`, `lognormal`, `lensing`, `condition`, `cmb`, `catalog`, `theory`, `transfer`, and `images.fast_jax`.

## Setup

Each case passes three checks:

1. **Forward against reverse mode.** $\langle J\,dx, u \rangle = \langle dx, J^{\sf T} u \rangle$ for the Jacobian $J$ and random $dx$ and $u$, to $10^{-12}$.
2. **Reverse mode against central finite differences** of a scalar contraction, to $10^{-10}$.
3. **Forward mode against finite differences on each output separately**, to $10^{-9}$ in relative L2 norm.

The test takes about six minutes on 8 cores.

## Results

| Module | Cases | Forward vs reverse | Reverse vs finite differences | Per output, worst |
|---|---:|---:|---:|---:|
| `sht` (HEALPix, rings, GL, off-grid, filters) | 25 | 5.8e-15 | 3.6e-11 | 4.6e-11 |
| `lognormal` | 16 | 1.7e-14 | 2.4e-11 | 7.7e-11 |
| `lensing` (including `stream_born_lensing` and `from_key`) | 25 | 2.7e-14 | 4.2e-11 | 9.5e-11 |
| `condition` | 10 | 8.5e-15 | 5.3e-11 | 8.1e-11 |
| `cmb` | 5 | 1.0e-14 | 4.6e-11 | 9.0e-11 |
| `catalog` (`paint_sources`, `inject_systematics`) | 4 | 7.6e-15 | 8.6e-12 | 8.1e-11 |
| `theory` (analytic, `PowerSpectrumCorrection`, `cloelib`) | 7 | 4.6e-15 | 7.5e-11 | 1.8e-10 |
| `transfer` (`apply`, expected-weight mode, all four layers) | 1 | 8.7e-16 | 7.4e-11 | 4.3e-10 |
| `images.fast_jax` (Sérsic galaxies, their PSFs and Jacobians, point sources) | 3 | 8.8e-13 | 2.9e-11 | 1.4e-10 |

Each number is the maximum relative error in that module.
The medians over all cases but `cloelib` are 4.8e-16, 5.4e-12, and 3.4e-11.

The test caught one real bug: `condition.min_norm_cross_cov` returned NaN derivatives when the matrix it pseudo-inverts had zero or repeated eigenvalues, as it does at $\ell = 0, 1$.
`min_norm_cross_cov` defines its own derivative rule for the pseudo-inverse (the constant-rank Moore–Penrose formula).
It passes at 2.2e-11 for the zero-eigenvalue case and 1.7e-11 for a rank-1-of-2 case.

## What it means for a user

You can use gradients through these modules directly in inference, Fisher forecasts, or optimization.
If you write your own finite-difference check, watch for three things that make correct derivatives look wrong:

- **Perturb a steep spectrum in proportion to itself.** A flat perturbation of a falling $C_\ell$ is an order-ten relative change at high $\ell$, and the truncation error swamps the comparison.
- **Avoid random contractions of a large output.** They can cancel by three orders of magnitude and amplify round-off.
  Use a well-conditioned contraction, or compare outputs one at a time.
- **Differentiate $P/P_{\rm ref}$, not $\log P$.** The constant offset of the logarithm costs a digit.

## Sign convention

`narcissus` uses $E_{\ell m} = -\sqrt{(\ell+2)(\ell-1)/(\ell(\ell+1))}\,\kappa_{\ell m}$, as GLASS and HEALPix do, and `jax-fli` uses the opposite sign.
