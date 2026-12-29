# `sources`: the mean shear of a source sample

When you measure shear from a catalog, you average the shapes of its galaxies.
So the shear field of a tomographic bin isn't exactly the Born shear projected over the bin's redshift distribution.
`narcissus.galaxies.sources` computes, on maps, the number-weighted mean shape of each bin, with four second-order effects that matter at the percent level on small scales:

- reduced shear $g = \gamma/(1-\kappa)$;
- magnification bias of the sources;
- source clustering: sources trace the matter, and that weighting correlates with the shear from the matter in front of them;
- multiplicative shear bias $m$ that varies with the local density of blending objects.

The result is the expectation of a catalog drawn with [`clustering`](clustering.md) and lensed per galaxy, without Poisson noise.
`sources` is map algebra on any grid, differentiable with respect to every input.

## Usage

```python
from narcissus.cosmology import theory
from narcissus.galaxies import sources

p = theory.partition_nz(z, nz, shells, method="restrict", normalize=True).T  # (B, S) fraction of each bin's sources per shell

e_bar = sources.source_shear_maps(
    kappa, gamma, p,                  # per-shell convergence and shear maps
    reduced_shear=True,
    delta_shells=delta, bias=1.0,     # source clustering
    mag_alpha=2.0,                    # slope of the cumulative number counts
    shear_bias=m0 + m1 * x,           # x: overdensity of the objects that blend
)                                     # (B, 2, ntheta, nphi), HEALPix spin-2 convention
```

Switch on each effect with its argument.
You can add the intrinsic-alignment shear of [`alignments`](alignments.md).
A product of fields has power above the band limit of its factors.
Before you analyze at `lmax`, synthesize the inputs on a grid at least 1.5 times oversampled (`sht.gl_shape(lmax, oversample=1.5)`).

## Validation

We ran `validation/validate_sources.py` on 10 paired lognormal mocks (65 shells to $z = 3$, $\ell \le 768$, source bins at $z = 0.4, 0.75, 1.1$), comparing each mock with itself with the effect switched off.

- **Exactness:** each effect alone, and all together, match a direct NumPy evaluation to $10^{-12}$ relative. Gradients match finite differences to $10^{-6}$.
- **Reduced shear:** $C_\ell^{EE}$ rises by 0.21%–0.23% at $\ell \approx 665$.
- **Source clustering** ($b = 1$): $C_\ell^{EE}$ drops by 2.3% in the lowest bin, and B modes appear there at 0.12% of E.
- **Magnification bias** ($\alpha = 2$): $C_\ell^{EE}$ changes by less than 0.05% in a per-pixel map, but pair-count $\xi_+$ at 37 arcmin moves by 0.04%–0.05%. A per-pixel average divides out a common change in counts; a pair count doesn't.
- **Density-dependent shear bias** ($m = -0.1\,x$): $C_\ell^{EE}$ drops by 0.11% to 0.14%. A zero-mean $m$ matters far less than a constant one, which changes the spectrum by $2 m_0$.
- **Mode coupling:** with $m = -0.5\,x$, the B/E ratio agrees with the mode-coupling prediction of [`selection.expected_cls`](selection.md) within 0.9% of its value.

These are signatures of `narcissus` mocks, not predictions for the real sky.
Their size depends on the bispectrum of convergence and density, which lognormal fields reproduce only approximately.

![Change of the shear spectrum and correlation function from reduced shear, magnification bias, source clustering and density-dependent shear bias](../figures/sources_validation.png)
*In the lowest bin, source clustering is the largest effect; magnification bias appears in $\xi_+$ only when you weight pairs by source number.*

## Discrete source catalogs

When you need a discrete source catalog that responds to cosmology—rather than a noiseless pixel mean—call `sources.sample_sources`.
It composes [`clustering`](clustering.md), [`population`](population.md), and [`catalog`](catalog.md) on the same lightcone shells, with independent switches for `source_clustering`, `deflection`, `magnification`, and `magnify_size`:

```python
cat = sources.sample_sources(
    deltas, kappa_alm, shells, key,
    tables=tables,
    detection_band="cfht_megacam-r",
    mag_limit=24.5,
    noise=noise,
    select=select_fn,
    source_clustering=True,
    deflection=True,
    magnification=True,
    magnify_size=True,
)
```

Parent galaxies are drawn deeper than `mag_limit`, deflected and magnified at their own redshifts via `clustering.lens_galaxies`, passed through `population.observe` and `select`, and composed with reduced shear.
See `validation/demo_sources_from_cosmology.py` for an end-to-end CPU example and `validation/study_sources_from_cosmology.py` for the UNIONS-depth impact measurement.

## Hand the catalog to an image simulator

A flat-sky simulator needs the lensing fields on a grid, and the galaxies in the coordinates of that grid:

```python
patch = sources.flat_patch(kappa_alm, shells, ra0, dec0, (601, 601), 6.0, deltas=deltas)  # 1 degree, 6 arcsec pixels
table = sources.patch_catalog(cat, ra0, dec0)                                            # positions in arcsec, +x west, +y north
truth = sources.truth_catalog(cat, bands=("r",))                                         # for narcissus.images.inject
```

`flat_patch` gives the density, convergence, shear, and deflection of every shell on a gnomonic grid, with `alpha` in arcsec and `z_src` the source redshift of each layer.
Shears and deflections are along the axes of the grid, not local north, which turns across a patch far from the equator.

Magnify once: `flux` and `hlr` in a `SourceCatalog` are already magnified, and `flux_true` and `hlr_true` aren't.
`images.inject` magnifies from `kappa` and `gamma`, so `truth_catalog` passes it the unmagnified ones.

## Limitations

- The output is the mean shape per pixel. For shape noise and Poisson sampling, draw a catalog ([`clustering`](clustering.md), [`catalog`](catalog.md)).
- You supply the density slope of the shear bias, from image simulations or from injections.
- `sources` weights each source by the density of its own shell, so it has no line-of-sight clustering inside a shell.
- Magnification is linear in $\kappa$, and bias is linear, clipped at $1 + b\delta \geq 0$.
- Shear is Born; `sources` doesn't include post-Born terms ([`lensing`](lensing.md)).
