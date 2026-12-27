# `alignments`: intrinsic alignments on the lightcone

The tidal field around a galaxy stretches it, so the intrinsic shapes of galaxies correlate with each other (the II term) and with the lensing shear of galaxies behind them (the GI term).
`alignments` builds the intrinsic shear $\gamma^I$ of every matter shell, or of every source bin, from the shells' density.
It returns spin-2 harmonic coefficients in the convention of [`lensing`](lensing.md), and [`catalog.paint_sources`](catalog.md) adds them to each galaxy's intrinsic ellipticity.
`alignments` offers two models:

- the nonlinear alignment model (NLA), with redshift and luminosity scaling;
- tidal alignment and tidal torquing (TATT; Blazek et al. 2019), whose quadratic terms `alignments` draws as a Gaussian field with the one-loop spectra from FAST-PT, correlated with the shell density.

Both are differentiable in their amplitudes, and TATT also in the linear power spectrum.

## Usage

```python
from narcissus.cosmology import theory
from narcissus.fields import alignments

p = theory.partition_nz(z, nz, shells, method="restrict", normalize=True).T  # (B, S): bin fraction in each shell
f = alignments.nla_amplitude(cosmo, z_eff, a_ia=1.0, eta=0.0)      # (S,) NLA coefficient C_1(z)
ia_alm = alignments.intrinsic_shear_alm(delta_alm, f, weights=p)   # (B, 2, nalm), one field per bin

basis = alignments.tatt_basis_pk(k, pk_lin_z0)                     # one-loop TATT basis
basis_cls = alignments.tatt_shell_spectra(cosmo, shells, lmax, k, basis)
c1, c1d, c2 = alignments.tatt_amplitudes(cosmo, z_eff, a1=0.7, bias_ta=1.0, a2=-1.4)
latents = lognormal.white_noise_latents(key, lmax, (2, len(shells)))
ia_alm = alignments.tatt_intrinsic_shear_alm(delta_alm, cls, basis_cls, c1, c1d, c2, latents, weights=p)

g1_i, g2_i = alignments.intrinsic_shear_at(ra, dec, ia_alm, index=tomo_bin)
```

With `weights`, each source bin gets one field whose II and GI spectra equal those of galaxies spread over the shells.
Without `weights`, you get one field per shell, so source clustering and alignment can share the same density.
`tatt_amplitudes` follows CCL's `translate_IA_norm` in the DES convention.
To get lensing and intrinsic convergence from one streaming pass, stack the NLA weights under the Born source weights.

For density-weighted NLA and tidal torquing as products of the shell maps (Harnois-Déraps et al. 2026, arXiv:2509.25166), call `infusion_intrinsic_shear`:

```python
from narcissus.cosmology import theory
import jax.numpy as jnp
from narcissus.fields import lensing

gamma_delta = jnp.stack([lensing.kappa_to_shear(d) for d in delta_maps])          # (S, 2, npix)
ia_maps = alignments.infusion_intrinsic_shear(delta_maps, gamma_delta, c1, c1d, c2, weights=p)
```

On a shell, both terms reduce to $\gamma^I = [C_1 + (C_{1\delta} + C_2/3)\,\delta]\,\gamma[\delta]$, where $\gamma[\delta]$ is the shear of a convergence equal to the shell density.
The result is non-Gaussian, but it doesn't include the one-loop power of TATT.
`lagrangian_intrinsic_shear_alm` instead combines the tidal operators $s_{ij}$, $\delta s_{ij}$, $s_{ik}s_{kj}$, $t_{ij}$ and $\nabla^2 s_{ij}$ painted by particles on an [`nbody`](nbody.md) lightcone ([Lagrangian operators](../studies/lagrangian-operators.md)): products in 3D, advected by the dynamics, so non-Gaussian and density weighted without a Gaussian draw.

## Validation

We used 65 shells of 100 Mpc to $z = 3$ and three Gaussian source bins, gave every code CCL's nonlinear $P(k)$, and compared over $100 \le \ell \le 1500$.

- The NLA amplitude $C_1(z)$ matches CCL 3.3.6 to $1.7\times10^{-4}$.
- NLA GI and II spectra of the shell construction are 1.002–1.005 and 0.992–0.995 of CCL.
- DES Y3-like TATT ($A_1 = 0.7$, $b_{\rm TA} = 1$, $A_2 = -1.4$) gives GI 0.983–0.991 and II 0.990–0.995 of CCL with FAST-PT.
- For $A_1 = 1$, $b_{\rm TA} = 1$, $A_2 = 1$, II is 1.000–1.009 in the upper bins but 1.093 in the lowest (see [Limitations](#limitations)).
- Ten lognormal mocks reproduce the construction's own GI, II, and BB spectra within 1% for $100 \le \ell \le 700$.
- NLA maps for 40 shells and 4 bins at `nside = 1024` take 2.0 s on 8 cores, against 8.7 s for GLASS and 12.6 s for UFalcon; peak memory is 9.8 GiB against their 7.6 GiB.

Numbers from `validation/validate_alignments.py` and `validation/bench_alignments.py`.

- With $C_{1\delta} = C_2 = 0$, `infusion_intrinsic_shear` equals NLA to $10^{-15}$ (`tests/test_halo_alignments.py`).
  For its effect on peaks and the convergence PDF, see [Intrinsic alignments beyond two points](../studies/ia-higher-order.md).

![GI, II and BB spectra of NLA and two TATT models from narcissus shells and mocks against CCL](../figures/alignments_validation.png)

*The shell construction and the mocks follow CCL for NLA and both TATT models, except where the DES-like GI changes sign near $\ell = 400$.*

## Limitations

- The TATT quadratic terms have the right two-point functions but Gaussian statistics.
- Where one-loop TATT violates $P_{II}P_{\delta\delta} \geq P_{\delta I}^2$, as in the lowest bin above, `alignments` clips the residual spectra, and II comes out above the model.
- Below $\ell \approx 10$, the shells differ from CCL by up to 10% (GI) and 20% (II), because CCL uses the Limber approximation and the shell spectra don't.
- `alignments` evaluates $C_1(z)$ at each shell's effective redshift rather than integrating it across the shell.
- `alignments` doesn't model central and satellite alignments inside halos. For those, use [`halo_alignments`](halo_alignments.md) on halo-occupation catalogs.
- On a shell, the tidal torquing of `infusion_intrinsic_shear` is degenerate with density weighting, and it responds to $A_2$ with the opposite GI sign from one-loop TATT. Don't read its amplitudes as TATT amplitudes.
- `alignments` adds the intrinsic shear linearly to the shape noise, which is the weak-alignment limit.
