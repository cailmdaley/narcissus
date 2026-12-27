# `clustering`: clustered galaxy catalogs from matter shells

`narcissus.galaxies.clustering` turns the HEALPix matter shells of a `narcissus` lightcone into galaxy samples: the lens sample for galaxy clustering and galaxy-galaxy lensing, and the source sample for shear measurement.
`expected_counts` returns the expected number of galaxies per pixel in each shell, given a redshift distribution $n(z)$, a bias model, a surface density, and a visibility mask.
It's a JAX function, differentiable with respect to all of these inputs.
`sample_galaxies` draws a discrete Poisson catalog from those counts.
It places each galaxy either uniformly within its pixel (as GLASS and FLASK do) or at an exact sub-pixel position drawn from the band-limited field; exact positions remove the HEALPix pixel window.
The module also implements quadratic and tidal bias, a halo-occupation distribution (HOD) draw, linear redshift-space distortions (RSD) computed from the shells, and per-galaxy lensing deflection and magnification.

## Usage

```python
import jax
from narcissus.galaxies import clustering

bias = lambda z: 1.0 + 0.8 * z
lam = clustering.expected_counts(deltas, shells, z, nz, ngal=0.3, bias=bias)  # differentiable

cat = clustering.sample_galaxies(
    deltas, shells, z, nz, ngal=0.3, key=jax.random.key(0), bias=bias,
    visibility=mask,
    delta_alm=delta_alm,   # exact positions; omit for uniform-in-pixel
    nthreads=32,           # or device=jax.devices("gpu")[0]
)                          # GalaxyCatalog: ra, dec (deg), z, shell, shell_counts

v_alm = clustering.shell_velocities(delta_alm, shells, cosmo, lmax=256)      # km/s, positive receding
z_obs = clustering.observed_redshifts(cat.z, cat.ra, cat.dec, v_alm, shells, nthreads=32)
lensed = clustering.lens_galaxies(cat.ra, cat.dec, cat.z, kappa_alm, shells, nthreads=32)
```

Use `bias_model` to choose `linear`, `loglinear`, `quadratic` ($b_1$, $b_2$, $b_{s^2}$), or any function of $\delta$.
Each parameter can be a number, a per-shell array, or a function of redshift.
`sample_halo_galaxies` populates halos with central and NFW satellite galaxies instead of applying a bias model.
`lens_galaxies` returns the magnification and shear in the IAU spin-2 convention by default (`spin2=Spin2Convention.IAU`, matching `catalog.paint_sources`, `TruthCatalog`, and `observe.pixels`; pass `spin2="HEALPix"` for HEALPix components, recorded on `LensedGalaxies.spin2`). Apply the magnification to fluxes before a flux cut to reproduce magnification bias.
`hybrid_bias` combines the Lagrangian basis shells of `nbody.pm_shells(..., operators=...)` into the hybrid-EFT galaxy overdensity ([Lagrangian operators](../studies/lagrangian-operators.md)).
For the full options, see the [API reference](../api/galaxies.md).

## Validation

`validation/validate_galaxies.py` produces these numbers.

- **Angular spectra** (`nside=256`, $\ell = 400$–$512$, 10 skies): with exact positions, $C_\ell^{g\delta}/(b C_\ell^{\delta\delta}) = 1.000 \pm 0.002$ and $(C_\ell^{gg} - 1/\bar n)/(b^2 C_\ell^{\delta\delta}) = 1.001$. Uniform-in-pixel positions match GLASS and the pixel window ($0.859 \pm 0.002$ vs $w_\ell = 0.860$).
- **Real-space $w(\theta)$** (`nside=256`, pixel $13.74\ \text{arcmin}$): exact positions agree with the input field to within $\sim 1\%$ from $2.5$ to $30\ \text{arcmin}$. Uniform-in-pixel positions are $\sim 10\%$ low at $6$–$10\ \text{arcmin}$.
- **Non-linear and tidal bias** (`nside=512`, $\ell = 300$–$600$): the ratios of field-level spectra to exact predictions are $0.9995 \pm 0.0006$ ($b_2$), $0.9998 \pm 0.0006$ ($b_{s^2}$), and $1.0001 \pm 0.0006$ (both).
- **HOD draw** ($0.3 < z < 0.5$): the number density differs from the analytic halo model by $+0.03\%$. The one-halo spectrum ratio is $1.003$ at $\ell = 100$–$300$ and $0.998$ at $\ell = 1000$–$3000$.
- **Redshift-space distortions** (20 Mpc shells, $\ell = 20$–$100$): $C_\ell(z_{\rm obs})/C_\ell(z_{\rm true})$ matches the discrete-shell linear prediction within $0.4$–$1.5\%$ in all three bins.
- **Magnification** ($\alpha=2.5$, $2.23 \times 10^7$ galaxies): the cross-spectrum response with deflection and flux cut is $3.002 \pm 0.008$ (expected $3.0$).

We compared against GLASS (`2026.5`, one thread) on full-sky draws of 10 shells.
`narcissus` draws $10^8$ galaxies at `nside = 4096` in 3.01 s on an A100 GPU and 13.7 s on 32 CPU threads; GLASS takes 81.1 s.
With exact positions, `narcissus` draws $10^9$ galaxies at `nside = 4096` in 101.5 s on 64 threads; GLASS's uniform-in-pixel draw takes 212.2 s.
For speed and memory of the full pipeline, see [benchmarks](../benchmarks.md).

![Angular correlation function with exact vs uniform-in-pixel positions](../figures/galaxies_wtheta.png)
*With exact sub-pixel positions, $w(\theta)$ follows the input field across the pixel scale; with uniform-in-pixel positions, it loses power below that scale.*

## Limitations

- Discrete draws aren't differentiable. When you need gradients, use `expected_counts`.
- With exact positions, `sample_galaxies` evaluates only $\delta$ at the galaxy's position; it evaluates $\kappa$, visibility, and the tidal field at the pixel. Exact positions run only on the CPU.
- True redshifts within a shell are independent of position, so `clustering` resolves line-of-sight clustering only at the shell spacing.
- Velocities are linear theory. Fingers of god come only from HOD satellites or from a `v_los` you supply.
- The tidal term uses each shell's angular tidal field, not the three-dimensional tidal tensor. The halo model has no halo exclusion.
- Galaxy deflection is single-plane Born. For multi-plane ray tracing, see [`raytrace`](raytrace.md).
- The GPU draw supports only uniform-in-pixel positions, and it gives a different realization from the CPU draw for the same key.
