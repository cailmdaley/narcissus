# `dust`: extinction by dust around foreground galaxies

Lensing by foreground galaxies makes background sources brighter.
Dust around the same galaxies makes them fainter and redder.
`narcissus.galaxies.dust` adds that dust to the lightcone, so you can switch it on beside the magnification of [`sources`](sources.md).

The model has one amplitude: the ratio of rest-frame V-band extinction to the physical surface density of matter, $A_V = \Gamma\,\Sigma_m$.
Dust and convergence therefore come from the same mass.
A shell at redshift $z$ extinguishes light observed at $\lambda$ by $A_V\,(0.55\,\mu\mathrm{m}\,(1+z)/\lambda)^{1.25}$, which resembles the Small Magellanic Cloud between 0.3 and 1 micron.

## Usage

```python
from narcissus.galaxies import dust, sources

halo_dust = dust.HaloDust(av_per_sigma=gamma, mean=False)       # mag per (Msun / pc^2)
a_v = dust.shell_extinction(deltas, shells, cosmo, halo_dust)   # (S, npix), magnitudes

cat = sources.sample_sources(
    deltas, kappa_alm, shells, key, tables=tables,
    dust_extinction=a_v,
    dust_wavelengths=[0.48, 0.64, 0.92],                        # micron, one per band of `tables`
)
```

To set `av_per_sigma`, divide the extinction measured at some radius around your lens galaxies by the surface density that magnification or shear gives at the same radius.
Set `mean=False` when your redshift distribution and photometric calibration already contain the average extinction.
Leave out `dust_extinction` for no dust.

The default power law runs too high in the infrared: 1.4 times the fit of Pei (1992) to the Small Magellanic Cloud (SMC) curve at 1.35 microns and 2.4 times at 3.5 microns (rest frame).
For near-infrared bands, such as those of SPHEREx, pass `dust_curve=dust.smc_extinction_curve`, which is that fit.
A curve takes rest-frame microns and returns $A_\lambda/A_V$.

For maps, pass `extinction_shells` to `sources.source_shear_maps` with `mag_alpha`.
Counts then scale as $1 + 2(\alpha-1)\kappa - 0.4\ln(10)\,\alpha A$: dust hides sources but doesn't spread them out, so its factor is $\alpha$, not $\alpha - 1$.

## Validation

- The mean column of each shell matches direct quadrature to 0.2%.
- The ratio of extinction to convergence in one shell equals $\Gamma\,\Sigma_\mathrm{crit}$ to 0.2%, with $\Sigma_\mathrm{crit}$ computed separately.
- Catalog fluxes match $10^{-0.4A}$ exactly, sources in front of a dusty shell are untouched, and zero dust reproduces the dust-free catalog.
- `tests/test_dust.py` pins `smc_extinction_curve` to the code it was ported from, from 0.2 to 4.45 microns; we have not compared it with infrared data. The power law stays within 11% of it from 0.2 to 0.67 microns, and 14% at 0.89 microns.
- `tests/test_dust.py` holds these checks.

## How much it matters

`validation/forecast_halo_dust.py` puts dust in the data of a generic 5,000 deg² 3x2pt survey and leaves it out of the model.
We assumed $\alpha = 2$ and a matter column of 3.6 M☉ pc⁻² at 1 Mpc.

| $A_V$ at 1 Mpc | Dust over magnification in the lens counts | Shift of $S_8$ | Distance modulus at $z = 1$ after color correction |
|---|---|---|---|
| 0.20 mmag | −0.14 to −0.24 | +0.0008 | +4 mmag |
| 0.58 mmag (Ménard et al. 2010) | −0.41 to −0.70 | +0.0023 | +11 mmag |
| 0.83 mmag (Ménard et al. 2010, +1σ) | −0.58 to −1.00 | +0.0032 | +16 mmag |

These are rest-frame extinctions.
Ménard et al. quote $A_V$ in the observer's frame, so we multiplied theirs by $1.36^{-1.25}$ for their mean lens redshift of 0.36.
Their galaxies are fainter on average than the massive ones assumed here, so read the row as a scale, not a measurement for this sample.
The statistical error on $S_8$ in this forecast is 0.0023, with $h$, $n_s$, calibration and redshifts fixed and clustering used to $\ell = 500$; a real analysis has a larger error.
The last column assumes that all dust follows matter, including between galaxies, and a color coefficient of 3.1.

## Limitations

- Dust follows matter linearly. Inside about 100 kpc, use a halo profile instead.
- The dust-to-mass ratio doesn't evolve and doesn't depend on galaxy type.
- Each source reads its nearest pixel, so separations below the pixel size aren't resolved.
- The power-law curve has no 2175 Å bump; beyond 0.7 microns it runs increasingly high against the SMC fit (14% at 0.89 microns, 21% at 1). `smc_extinction_curve` has no bump either.
