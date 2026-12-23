# `calibration`: self-organizing maps

A self-organizing map (SOM) is a two-dimensional grid of cells, each with its own typical features, in which neighboring cells resemble each other.
`narcissus.redshift.calibration` trains one on a feature matrix and assigns each object to its nearest cell, so you can group objects by many features at once.

`narcissus` uses the maps for two jobs:

- [`observe.selection.organised_visibility`](selection.md) groups sky pixels with similar observing conditions.
- The [selection optimization study](../studies/selection-optimisation.md) places emulated galaxies in the tomographic bins that DES Y6 defined on its own map.

To calibrate the redshift distribution of a measured sample with a map, call `sp_validation.nz.calibration`.

## Usage

```python
from narcissus.redshift.calibration import assign_som, group_som_cells, train_som

som = train_som(features, (32, 32), key=key)          # features: (n_obj, n_features)
cells, dsq = assign_som(som, features)                # nearest cell and squared distance
group = group_som_cells(som, n_groups=100)[cells]     # merge similar cells

flux_som = train_som(flux, (32, 32), metric="asinh", errors=flux_err, key=key)
cells, dsq = assign_som(flux_som, flux, errors=flux_err)
```

Choose the distance by the kind of feature:

- `metric="euclidean"`, the default, standardizes each feature and takes the Euclidean distance.
- `metric="asinh"` compares fluxes that have errors. It's the metric of DES's `NoiseSOM` (Sánchez et al. 2020, Appendix A): linear in flux at low signal-to-noise, logarithmic at high, and minimized over an overall flux scale of each object with a Gaussian prior of width `ln_scale_sigma`. It accepts negative fluxes.

To use a map that someone else trained, build `SOM` from its cell prototypes.
The [API reference](../api/redshift.md) lists the other arguments.

## Validation

| What | Reference | Agreement |
|---|---|---|
| Training, Euclidean distance | `sp_validation.nz.calibration` | prototypes within $1.1 \times 10^{-13}$ |
| Assignment and grouping of 20,000 objects | `sp_validation.nz.calibration` | same cell for all objects, same group for all cells |
| Assignment, asinh distance | DES `sompz_y6` `NoiseSOM` | same cell for all 500 objects; squared distance within $1.8 \times 10^{-14}$ relative |

`validation/validate_redshift.py` computes the numbers.

## Limitations

- An object belongs to exactly one cell, so assignment has no useful gradient.
- By default, `assign_som` evaluates the asinh distance at about 60 flux scales for each object and cell, so it's much slower than the Euclidean one. For large catalogs, use a GPU or a larger `ln_scale_step`.
