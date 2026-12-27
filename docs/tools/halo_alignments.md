# `halo_alignments`: central and satellite alignments from halos

Tidal models of the smooth matter, such as nonlinear alignment (NLA) and tidal alignment and tidal torquing (TATT) in [`alignments`](alignments.md), don't describe how galaxies align inside a halo.
A central galaxy follows the shape of its halo, and satellites point at the halo center.
`halo_alignments` ports to JAX the halo-based model of Gatti (2026, arXiv:2609.37254; `mgatti29/LSS_forward_model`, `halo_ia.py`, MIT).
It gives each galaxy a unit spin-2 template $u$ and the intrinsic shear

$$\gamma^I = A\left(\frac{1+z}{1+z_p}\right)^{\eta}(1 + b\,\delta)\,u,\qquad z_p = 0.67,$$

with separate $(A, \eta, b)$ for centrals ($u_c$ is the projected halo ellipticity) and satellites ($u_s$ is the radial orientation toward the host).
In the four-parameter model, Gatti fixes $\eta = b = 0$ and populates halos by abundance matching, with the central completeness $f_c$ and the satellite fraction $f_{\rm sat}$ as parameters.
A positive amplitude means radial alignment, which has the sign of NLA with $A_{\rm IA} > 0$.
Its ellipticities and shears are in the HEALPix convention, as in [`lensing`](lensing.md) and in Gatti's code.
In an IAU catalog, the default of [`catalog`](catalog.md), $e_2$ has the opposite sign; `paint_sources` converts it for you.

Halos in `narcissus` have no shapes, so `tidal_central_unit` builds a **substitute central template**.
It draws the major axis of each halo around the stretching axis of the local tidal field: $u_c = e\,\hat t\,e^{i\Psi}$, with $\hat t = -\gamma[\delta]/|\gamma[\delta]|$ and $\Psi$ wrapped Cauchy of mean resultant length $\rho$, so $\langle u_c\mid\hat t\rangle = e\rho\,\hat t$.
This template isn't part of Gatti's model, and we haven't tested it against simulated halo shapes.

## Usage

```python
from narcissus.galaxies import halo_alignments as ha

# a halo catalogue with shape tensors (Gatti's setting)
e1, e2 = ha.project_inertia_tensor(ra, dec, inertia)
p_cen, n_sat, log10_m_min, hosted = ha.occupation(log10_mass, n_sources, f_sat=0.6, f_c=0.7)
src = ha.draw_halo_sources(key, ra, dec, z, chi, e1, e2, p_cen, n_sat, r200, c200)
g1, g2 = ha.halo_intrinsic_shear(src.z, src.central, src.unit_e1, src.unit_e2, a_c=1.71, a_s=0.025, eta_c=-1.0)

# a clustering.sample_halo_galaxies catalogue: tidal centrals, radial satellites
uc = ha.tidal_central_unit(tid1, tid2, ellipticity=0.25, alignment=0.5, key=key)
us = ha.satellite_radial_unit(cat.ra, cat.dec, cat.host_ra, cat.host_dec)
u1, u2 = jnp.where(cat.central, uc[0], us[0]), jnp.where(cat.central, uc[1], us[1])
g1, g2 = ha.halo_intrinsic_shear(cat.z, cat.central, u1, u2, a_c=a_c, a_s=0.025)
```

`(tid1, tid2)` is the tidal shear $\gamma[\delta]$ of each shell at the galaxies.
Compute it with `alignments.intrinsic_shear_at` applied to `jax.vmap(lensing.kappa_alm_to_shear_alm)(delta_alm)`.
Pass the resulting shear to `catalog.paint_sources(..., intrinsic_shear=(g1, g2))`.
These functions are differentiable:

- `occupation`, through its threshold, by implicit differentiation
- `projected_nfw_radius` and `place_satellites`, in all continuous inputs
- `halo_intrinsic_shear`, in the amplitudes and templates

The draws themselves are discrete.

## Validation

We compared `halo_alignments` with Gatti's `halo_ia.py` on identical inputs: 200 000 synthetic halos from $10^{12}$ to $10^{15}\,M_\odot$, with random triaxial shapes.

- Projected halo ellipticities agree to $4.6\times10^{-16}$.
  Occupation probabilities, mean satellite counts, and thresholds agree to $10^{-15}$, both with virtual halos below the mass cut and in the capped regime (hosted fractions 0.169 and 0.467 in both codes).
- `projected_nfw_radius` is exact: the cumulative distribution function (CDF) of the projected Navarro-Frenk-White (NFW) profile at the returned radius matches $u$ to $3\times10^{-13}$.
  Gatti's default table is off by up to $5.7\times10^{-6}\,R_{200}$.
- Given the same hosts, counts, and deviates, satellite positions agree to $4\times10^{-10}$ arcsec and templates to $8\times10^{-10}$.
  Intrinsic alignment (IA) marks agree to $6\times10^{-8}$, because Gatti's code stores float32.
- Full random draws of one shell agree.
  `halo_alignments` draws 83 914 centrals and 36 031 satellites, against 84 065 and 35 912 from Gatti's code (84 000 and 36 000 expected).
  The Kolmogorov-Smirnov (KS) test gives $p$ = 0.31 on $R/R_{200}$ and 0.99 on the satellite position angle relative to the halo axis.
- Lensing shear is tangential around a mass, where the radial template has the opposite sign, so $A_s > 0$ means radial alignment.
- Gradients match finite differences to $10^{-5}$ or better (`tests/test_halo_alignments.py`).
- With 2 threads on a loaded 8-core machine, one shell of $10^6$ halos (projection, occupation, draw, and marks) takes 0.9–1.1 s, against 1.4–1.5 s for Gatti's code.
  The first call compiles and takes 10 s.
  Peak memory is 1.1 GB against 0.65 GB.

We computed these numbers with `validation/validate_halo_alignments.py` and `validation/bench_halo_alignments.py`.
For the effect on peaks and the convergence probability density function, compared with NLA and TATT, see [Intrinsic alignments beyond two points](../studies/ia-higher-order.md).

![Projected-NFW radius error of Gatti's tables, and satellite radii and position angles from both codes](../figures/halo_alignments_validation.png)

*Left: Gatti's tabulated NFW inverse against the exact one. Middle and right: satellite offsets and position angles relative to the major axis of the host, from independent draws in the two codes.*

## Limitations

- We haven't calibrated the tidal central template.
  Calibrating $e$ and $\rho$ needs a halo catalog with shape tensors on the same lightcone (Gatti's TNG300 fit, or Flagship).
  The central gravitational–intrinsic (GI) signal depends only on the product $A_c e\rho$.
- `occupation` recompiles for each new halo count, in about 0.2 s.
  Satellite batches are padded to powers of two, so `place_satellites` compiles once per size class.
- We don't depend on diffHOD-IA (`snehjp2/diffHOD-IA`, arXiv:2602.04977).
  It's a single 1339-line script, its orientations are 3D Dimroth-Watson draws in a periodic box, and its straight-through relaxed draws are biased at finite temperature.
