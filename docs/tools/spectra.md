# `spectra`: tomographic angular power spectra

`spectra` computes the theory data vector of a 3×2pt or 6×2pt analysis: every auto- and cross-spectrum $C_\ell^{ab}$ of galaxy number counts, cosmic shear, and CMB lensing convergence in tomographic bins.
It's a JAX function of the cosmology, galaxy bias (linear or one-loop), magnification, intrinsic alignments (the nonlinear-alignment model, NLA, or tidal alignment and tidal torquing, TATT), and the redshift distributions $n(z)$, so gradients reach every parameter.
`spectra` projects the nonlinear spectrum with the Limber approximation.
Below `ell_limber` (default 800), it adds the difference between the exact projection, which it computes by FFTLog, and Limber.
For this difference, each field takes the nonlinear spectrum at its mean redshift, scaled to other redshifts by the linear growth.
Fang et al. (2020) and CCL use the linear spectrum here, which leaves errors of about 1% on shells 0.025 wide in redshift.
`correlation` turns the spectra into curved-sky, bin-averaged $w(\theta)$, $\gamma_t(\theta)$, and $\xi_\pm(\theta)$.

## Usage

```python
import numpy as np
from narcissus.cosmology import spectra, theory

cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.81, A_s=None,
                         w0=-1.0, m_nu=0.06, log10_T_AGN=7.8)
pk = theory.make_cloelib_pk(nonlinear_model="mead2020_feedback")        # P(k, z) with baryonic feedback
pk_lin = theory.make_cloelib_pk(nonlinear_model="linear")                # for the non-Limber correction

tracers = [
    spectra.NumberCounts(z, nz_lens, bias=b, magnification_slope=s, rsd=True),   # nz_lens: (n_lens, n_z)
    spectra.WeakLensing(z, nz_src, a1=a1, eta1=eta1),                           # NLA; nz_src: (n_src, n_z)
    spectra.CMBLensing(),
]
cls = spectra.angular_cls(cosmo, tracers, np.arange(2, 3001), pk, pk_lin_fn=pk_lin)  # (N, N, n_ell)
xi_p = spectra.correlation(cl_every_ell, theta_edges_deg, "xi_plus")   # also "xi_minus", "gamma_t", "w"
```

The tracers are JAX pytrees, so `jax.grad` and `jax.jacfwd` differentiate with respect to their arrays as well as the cosmology.
If you omit `pk_lin_fn`, `spectra` uses Limber at every multipole.
For TATT, pass `a1delta`, `a2`, and `eta2` to the same tracers; for one-loop bias, pass `b2`, `bs`, `b3nl`, `bk2`, and `p_shot`.
`spectra` computes the one-loop templates in JAX with the FAST-PT algorithm.
`coevolution_bias(b)` returns the local-Lagrangian $b_s$ and $b_{3\rm nl}$.
We normalize $b_{3\rm nl}$ as Saito et al. (2014) do, $b_{3\rm nl} = \frac{32}{315}(b-1)$; codes built on FAST-PT use $b_{3\rm nl} = b - 1$ for the same prediction.
The spectra exclude Poisson shot noise: add $1/\bar n$, or use [`frostz.shot_noise_matrix`](frostz.md) for bins that share galaxies.

## Validation

Our main benchmark is the LSST DESC N5K non-Limber challenge: 120 spectra of 10 lens and 5 source bins, $2 \le \ell \le 2000$.
The challenge scores each code by its spurious $\Delta\chi^2$ against a brute-force benchmark with LSST Y10 Gaussian errors, and sets a target of $\Delta\chi^2 < 1$.

| What | Reference | Agreement |
|---|---|---|
| N5K data vector | brute-force non-Limber benchmark | $\Delta\chi^2$ = 0.50 (Limber: 80.3), in 43 ms on one core and 4.3 ms on a 1/7 slice of an A100 |
| Limber 6×2pt spectra (N5K bins with magnification, alignments, CMB lensing) | CCL 3.3.0, same $P(k,z)$ table | within $0.022\sigma$ of Stage-IV errors at every multipole |
| TATT and one-loop bias on the N5K bins | CCL 3.3.0 with FAST-PT 4.1.1 | cosmic shear $0.0021\sigma$, galaxy-galaxy lensing $0.0096\sigma$, clustering $0.06\sigma$ |
| Number counts with redshift-space distortions and magnification, $\ell \le 300$ | CAMB line-of-sight sources | 0.1% to 0.2% median; 0.8% and 1.6% at $\ell = 2$ |
| Jacobian of a 6×2pt data vector, 12 parameters | central finite differences | $2.6\times10^{-5}$ of the derivative's scale for $h$, $1.4\times10^{-6}$ or better for the others |

On N5K (one core, after compilation), CCL 3.3.0 with its exact projection below $\ell = 200$ reaches $\Delta\chi^2$ = 11.2 in 7.5 s.
The only other code under the target, the challenge's Levin entry, reaches 0.66 in 68 s.
`validation/bench_spectra.sh` measures speed and accuracy, and `validation/validate_spectra.py` measures accuracy.

![Wall time against N5K accuracy for narcissus and other codes](../figures/spectra_landscape.png)

*Time per N5K data vector against its spurious $\Delta\chi^2$: only narcissus with its exact projection (teal) and the challenge's Levin entry (black) reach the target (gray line), the Levin entry at 1600 times the cost.*

## Limitations

- The redshift grid (step 0.005) and the FFTLog grid (step 0.017 in $\ln\chi$) resolve smooth $n(z)$.
  Two neighboring shells 0.025 wide at $z = 0.3$, smeared by a redshift error of $0.007(1+z)$, have $\Delta\chi^2 = 0.003$ from each grid over 4100 deg²; the same shells with sharp edges have $\Delta\chi^2 > 100$.
- `ell_limber` works up to about 1000.
  Above that, the FFTLog grid runs out of $k$ for low-redshift lensing kernels (N5K $\Delta\chi^2$ = 8.8 with `ell_limber=2000`).
- Number counts leave out relativistic and gauge terms, which contribute about 1% at $\ell \le 4$ for $z \lesssim 1$.
- Redshift-space distortions are linear (Kaiser), with no fingers of God.
- One-loop terms are Limber, in standard perturbation theory, and are valid for $k \lesssim 0.3\,h$ Mpc$^{-1}$.
- Peak memory is 1.1 to 1.7 GB, against 0.2 GB for CCL, and the first call compiles for 2 to 8 s.
- `spectra` supports flat cosmologies only, as [`theory`](theory.md) does.
