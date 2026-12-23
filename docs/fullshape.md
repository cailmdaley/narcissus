# Full-shape 3D redshift-space galaxy clustering (`narcissus.fullshape`)

`narcissus.fullshape` models and measures 3D redshift-space galaxy clustering, the full shape of the power-spectrum and correlation-function multipoles, in JAX and differentiable end to end.
Use it for spectroscopic surveys such as DESI and Euclid, for surveys with precise photometric redshifts ($\sigma_{\rm NMAD} \sim 0.01$, as from SPHEREx), and for joint analyses of 3D clustering with 2D weak lensing.
It has four parts, each with its own page, plus a module for the joint analysis:

- [`eft`](tools/fullshape_eft.md): one-loop effective-field-theory (EFTofLSS) predictions of $P_\ell(k)$, $\xi_\ell(s)$, and $w_p(r_p)$.
- [`window`](tools/fullshape_window.md): what the survey does to those predictions: window convolution, integral constraints, wide-angle terms, fiber assignment, and photometric-redshift smearing.
- [`estimators` and `covariance`](tools/fullshape-estimators.md): power-spectrum and correlation-function estimators on catalogs, and analytic covariances.
- [`mocks`](tools/fullshape-mocks.md): differentiable 3D mock catalogs in boxes and lightcones.
- `joint`: full-shape clustering with galaxy-galaxy lensing and 3×2pt, with one shared cosmology and bias model (see the [`fullshape` API reference](api/fullshape.md)).

## Usage

```python
import jax.numpy as jnp
from narcissus.cosmology.spectra import coevolution_bias
from narcissus.cosmology.theory import Cosmology
from narcissus.fullshape import eft, window, covariance

cosmo = Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111)
bs2, b3nl = coevolution_bias(1.85)
params = eft.EFTParams(b1=1.85, b2=-0.45, bs2=bs2, b3nl=b3nl, c0=-2.5, c2=-6.0, P_shot=3000.0)

k = jnp.linspace(0.01, 0.25, 49)                                   # h/Mpc
pk_ells = eft.eft_multipoles_from_cosmology(cosmo, z=0.5, k_obs=k, params=params)  # P_0, P_2, P_4

sigma_r = window.sigma_r_from_sigma_nmad(sigma_nmad=0.01, z=1.0, H_z=178.0)
pk_obs = window.apply_photoz_smearing(k, pk_ells, sigma_r, f_cat=0.02)
cov = covariance.multipole_covariance(pk_obs, jnp.linspace(0.0075, 0.2525, 50), space="pk",
                                      volume=1e9, shot_noise=3000.0)
```

## Validation

Each sub-page lists its own checks; these are the headlines:

- `eft` matches the public `FOLPS-nu` code to 0.022% without and 0.091% with Alcock–Paczynski distortions, across $P_0$, $P_2$, and $P_4$.
- `estimators` matches `pypower` on periodic boxes to $4.7 \times 10^{-14}$, and `Corrfunc` on $\xi_\ell$ to about $2 \times 10^{-15}$.
- On `mocks` catalogs, we recover $f\sigma_8$ to $-2.3\%$ at $\sigma_{\rm NMAD} = 0.01$ with 2% catastrophic outliers.
- With `joint`, we forecast that adding lensing tightens $S_8$ over clustering alone by $4.8\times$ for a DESI-like sample and $12$ to $13\times$ for $\sigma_{\rm NMAD} \approx 0.01$ samples.

On real data, we fit 346,761 luminous red galaxies (LRGs) of DESI DR1 (North Galactic Cap, $0.4 < z < 0.6$) with a window-convolved model at fixed Planck 2018 shape.
The fit gives $f\sigma_8 = 0.442 \pm 0.029$, $1.2\sigma$ below Planck's 0.477.
The window matters: the catalog's normalization is 1.38 times the survey's own ($Q_0(s \to 0) = 0.726$).
Without the window, that offset looks like low amplitude, and the fit gives $f\sigma_8 = 0.358 \pm 0.032$, $3.7\sigma$ below Planck.
`validation/fit_desi_dr1_lrg.py` produces these numbers.

![DESI DR1 LRG multipoles with and without the window, and the window multipoles](figures/desi_dr1_lrg_window.png)

*DESI DR1 LRG monopole and quadrupole with fits with and without the survey window (left), and the window multipoles measured from the randoms (right).*

![Forecast constraints on galaxy bias and clustering amplitude](figures/fullshape_joint_contours.png)

*Forecast 68% and 95% contours: clustering and lensing depend differently on bias and $\sigma_8$, so combining them constrains both much better than either alone.*

## Limitations

- Our DESI fit uses one cap, a Kaiser-plus-Lorentzian model with $b_2$ fixed, a Gaussian covariance, and no radial integral constraint.
- Below 25 Mpc, we extrapolate the fit's window along a straight line; a different extrapolation changes $f\sigma_8$ by about $0.7\sigma$.
- The EFT predictions are valid to $k \lesssim 0.25$–$0.30\,h\,\mathrm{Mpc}^{-1}$; each sub-page lists its own limitations.
