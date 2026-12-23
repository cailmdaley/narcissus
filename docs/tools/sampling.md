# `sampling`: paired truth catalogs for injection

`narcissus.images.sampling` draws the fake sources that [`images`](images.md) injects into a real UNIONS tile (Balrog-style injection: synthetic objects added to real exposures), and builds the paired copies of that catalog that a shear-response measurement needs.
It places objects on a randomly rotated and shifted hexagonal lattice with 20 arcsec spacing, so injected objects blend with real sources but rarely with each other.
About 10% of the sites get a star from a TRILEGAL Milky Way model, and the rest get a galaxy from the SKiLLS mock.
`sampling` importance-samples the galaxies towards the magnitudes and redshifts that matter for clustering and weak-lensing sources.
It stores each galaxy's inverse draw probability in `inj_weight`, so you can reweight a fit back to the parent population.
The paired copies share objects, IDs, and random seeds, so most of the noise cancels in their differences and the response remains.

## Usage

```python
from narcissus.images.sampling import sample_tile_balrog, make_paired_arms, write_tile_balrog_artifacts
from narcissus.survey.surveys.unions_tiles import (load_tile_geometry, load_skills_galaxies,
                                                   load_trilegal_stars)

tile = load_tile_geometry("253.246", root=image_sims_root)
galaxies = load_skills_galaxies(f"{image_sims_root}/skills")
stars = load_trilegal_stars(f"{image_sims_root}/skills", tangent_center=tile.tangent_center)

base = sample_tile_balrog(tile, galaxies, stars, seed=42)            # TruthCatalog, the noshear arm
arms = make_paired_arms(base, tangent_center=tile.tangent_center)    # dict: noshear, 1p, 1m, mag_p, dark
qa = write_tile_balrog_artifacts("truth/", tile, arms, galaxies=galaxies, stars=stars)
```

`make_paired_arms` returns five [`TruthCatalog`](contracts.md)s:

- `noshear`.
- `1p` and `1m`, with shear $\pm\Delta g_1$ (default 0.025) applied to galaxy shapes and positions.
- `mag_p`, with convergence $\Delta\kappa$ (default 0.01).
- `dark`, with every flux set to zero, as a null.

It never moves or shears stars.
To restrict the shear to one true-redshift slice, pass `z_slice=(z_lo, z_hi)`.
`make_zslice_arms` builds the full set of arms with one slice sheared at a time; `sp_validation.zslice_blending` turns their measured shapes into shear bias and effective $n(z)$ per tomographic bin.

## Validation

The unit tests are in `tests/test_slice1_sampler.py`; we took the real-data numbers from UNIONS tile 253.246.

| What | Reference | Agreement |
|---|---|---|
| Tile TAN WCS: sky to pixel to sky | astropy `WCS` | within $10^{-12}$ deg; round trip within $10^{-9}$ px |
| Position shearing of the `1p` arm | GalSim `CelestialCoord` gnomonic projection and `Shear.getMatrix()` | within $10^{-11}$ deg |
| `make_zslice_arms`: positions inside and outside the sheared slice | the same GalSim projection | within $10^{-11}$ deg |
| `mag_p` magnification | $[(1-\kappa)^2 - \lvert\gamma\rvert^2]^{-1}$ | 1.020304 for $\Delta\kappa = 0.01$; fluxes and sizes unchanged |
| Same seed, two runs | itself | bit-identical |
| Catalog for tile 253.246 | — | 8,988 objects: 8,089 galaxies and 899 stars |

After injection and measurement, 686 of those 8,988 objects (7.63%) have a real source within 1.5 arcsec, against 7.36% expected for random positions.

## Limitations

- UNIONS only: the parent populations are SKiLLS and TRILEGAL as staged for the UNIONS image simulations, in `cfis_megacam_r`.
- We chose the importance tiers as a first guess and haven't tuned them.
- No clustering: `sampling` places objects on the lattice, not on the matter field, and applies a constant shear per arm, not a lensing field.
- Not differentiable: `sampling` draws discrete sources with NumPy.
