# 3D redshift-space forward mocks (`narcissus.fullshape.mocks`)

`fullshape.mocks` generates differentiable 3D redshift-space galaxy mocks, in periodic boxes with a fixed line of sight or on lightcones with a radial one.
It moves matter with the Zel'dovich approximation, second-order Lagrangian perturbation theory (2LPT), a FastPM particle mesh, or a lognormal field with Zel'dovich velocities.
It places galaxies with Lagrangian or Eulerian bias, or with a smooth five-parameter Zheng et al. (2007) halo occupation distribution (HOD).
It then applies survey effects: angular masks, radial selection with Feldman–Kaiser–Peacock (FKP) weights, photometric-redshift scatter with catastrophic outliers, and fiber collisions.
It uses the same units and cosmology as [`nbody`](nbody.md) and [`theory`](theory.md) (Mpc, Mpc$^{-1}$, km/s, degrees).

## Usage

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.fullshape import mocks
from narcissus.fullshape.estimators import power_spectrum_multipoles

cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)
k = jnp.geomspace(1e-4, 10.0, 256)
pk0 = theory.linear_matter_power(cosmo, k, jnp.asarray(0.0))
latents = jax.random.normal(jax.random.key(0), (64, 64, 64))

cat = mocks.sample_box_catalog(cosmo, latents, k, pk0, box_size=1500.0, z=0.8, nbar=4e-4,
                               key=jax.random.key(1), model="2lpt", b1=1.8, sigma_z=0.01, f_cat=0.02)
pk = power_spectrum_multipoles(cat.pos_rsd, k_edges=np.linspace(0.01, 0.20, 20), nmesh=128, boxsize=1500.0)
```

Set `model` to `"za"`, `"2lpt"`, or `"pm"`, and `los` to an axis, a vector, or `"radial"` on a lightcone.
Discrete catalogs aren't differentiable.
For gradients, pass `power_spectrum_multipoles` continuous weights from `lagrangian_bias_weights`, `sample_hod_galaxies`, or `apply_fiber_collisions(..., differentiable=True)`.

## Validation

- **Growth-rate closure.** We fit a linear Kaiser model on $k \in [0.015, 0.065]\,\mathrm{Mpc}^{-1}$ to 12 realizations, averaged over three lines of sight, at $z = 0.8$ with $\sigma_{\rm NMAD} = 0.01$ and 2% outliers.
  From particle-mesh mocks we recover $f\sigma_8 = 0.4414 \pm 0.0059$ against a true 0.4518 ($-2.3\%$, $-1.75\sigma$), and $b_1\sigma_8$ to $+0.56\%$.
- **Spectroscopic case.** At $z = 0.5$ with exact redshifts, the same fit gives $f\sigma_8$ low by 4.00% for particle-mesh mocks, within the shift we expect of a linear model at these scales (see [Limitations](#limitations)).
- **Lightcone.** `fullshape.mocks` generates a lightcone over $0.15 < z < 0.35$ with 83,384 galaxies, including mask, $n(z)$, photometric-redshift scatter, and fiber collisions, in 5.1 s.
  We measure $\sigma_{\rm NMAD} = 0.01017$ for an input of 0.01.
- **Gradients.** Reverse-mode gradients through boxes, lightcones, and survey effects match finite differences; a forward and gradient pass at $32^3$ takes 13 ms (2LPT) and 205 ms (5-step particle mesh) on 8 CPUs.

`validation/validate_fullshape_mocks.py` and `tests/test_fullshape_mocks.py` produce these numbers.

## Limitations

- Linear Kaiser fits to these nonlinear mocks are biased by 3% to 10% in $f\sigma_8$ for $k \gtrsim 0.05\,\mathrm{Mpc}^{-1}$; for full-shape inference, pair the mocks with [`fullshape.eft`](fullshape_eft.md).
- For lightcones with `model="pm"`, `fullshape.mocks` evolves the box to the middle of the lightcone and drifts particles along linear growth; for $\Delta z \gtrsim 1$, use [`nbody`](nbody.md) shells instead.
- Poisson sampling and exact fiber collisions (`differentiable=False`) aren't differentiable.
