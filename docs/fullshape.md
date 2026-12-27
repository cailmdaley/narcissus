# Full-shape 3D redshift-space galaxy clustering (`narcissus.fullshape`)

`narcissus.fullshape` models and measures 3D redshift-space galaxy clustering, the full shape of the power-spectrum and correlation-function multipoles, in JAX and differentiable end to end.
Use it for spectroscopic surveys such as DESI and Euclid, for surveys with precise photometric redshifts ($\sigma_{\rm NMAD} \sim 0.01$, as from SPHEREx), and for clustering analyzed together with galaxy-galaxy lensing.
It has five parts:

- [`eft`](tools/fullshape_eft.md): one-loop effective-field-theory (EFTofLSS) predictions of $P_\ell(k)$, $\xi_\ell(s)$, and $w_p(r_p)$.
- [`window`](tools/fullshape_window.md): what the survey does to those predictions: window convolution, integral constraints, wide-angle terms, fiber assignment, and photometric-redshift smearing.
- [`estimators` and `covariance`](tools/fullshape-estimators.md): power-spectrum and correlation-function estimators on catalogs, and analytic covariances.
- [`mocks`](tools/fullshape-mocks.md): differentiable 3D mock catalogs in boxes and lightcones.
- `lensing`: the excess surface density $\Delta\Sigma(R)$ around the same galaxies, from the same cosmology and bias parameters as `eft`, with its covariance and its cross-covariance with $P_\ell(k)$ (see the [`fullshape` API reference](api/fullshape.md)).

## Usage

```python
import jax.numpy as jnp
from narcissus.cosmology.spectra import coevolution_bias
from narcissus.cosmology.theory import Cosmology
from narcissus.fullshape import covariance, eft, lensing, window

cosmo = Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111)
bs2, b3nl = coevolution_bias(1.85)
params = eft.EFTParams(b1=1.85, b2=-0.45, bs2=bs2, b3nl=b3nl, c0=-2.5, c2=-6.0, P_shot=3000.0)

k = jnp.linspace(0.01, 0.25, 49)                                   # h/Mpc
pk_ells = eft.eft_multipoles_from_cosmology(cosmo, z=0.5, k_obs=k, params=params)  # P_0, P_2, P_4

sigma_r = window.sigma_r_from_sigma_nmad(sigma_nmad=0.01, z=1.0, H_z=178.0)
pk_obs = window.apply_photoz_smearing(k, pk_ells, sigma_r, f_cat=0.02)
cov = covariance.multipole_covariance(pk_obs, jnp.linspace(0.0075, 0.2525, 50), space="pk",
                                      volume=1e9, shot_noise=3000.0)
ds = lensing.delta_sigma(cosmo, 0.5, jnp.geomspace(2.0, 40.0, 9), params)           # h Msun / pc^2, 8 annuli
```

## Validation

Each sub-page lists its own checks; these are the headlines:

- `eft` matches the public `FOLPS-nu` code to 0.022% without and 0.091% with Alcock–Paczynski distortions, across $P_0$, $P_2$, and $P_4$.
- `estimators` matches `pypower` on periodic boxes to $4.7 \times 10^{-14}$, and `Corrfunc` on $\xi_\ell$ to about $2 \times 10^{-15}$.
- On `mocks` catalogs, we recover $f\sigma_8$ to $-2.3\%$ at $\sigma_{\rm NMAD} = 0.01$ with 2% catastrophic outliers.
- `lensing` agrees with the curved-sky tangential shear of `cosmology.spectra` to 0.5% at 4–60 Mpc/$h$ for every bias term, and its covariances match the scatter of 4,000 realizations of Gaussian random fields to better than 9% of the variances, the precision of that check.

## Limitations

- The covariances of `lensing` are Gaussian, for one lens redshift and a uniform depth.
- The EFT predictions are valid to $k \lesssim 0.25$–$0.30\,h\,\mathrm{Mpc}^{-1}$; each sub-page lists its own limitations.
