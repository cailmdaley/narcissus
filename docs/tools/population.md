# `population`: multi-band galaxy, star, and quasar populations

`narcissus.galaxies.population` assigns to objects on a lightcone the properties a survey measures: multi-band fluxes in any filter curves, half-light radii, Sérsic indices, intrinsic ellipticities, photometric noise, and spectroscopic selection probabilities.
The model has blue and red galaxy populations.
Each has a redshift-evolving Schechter luminosity function and spectral energy distributions (SEDs) mixed from the five Blanton & Roweis (2007) templates.
Stars follow the Pickles (1998) main sequence, and quasars follow a double power-law luminosity function with a composite spectrum.
The population model is differentiable in JAX, so you can tune its parameters to real photometry by gradient descent.

## Usage

```python
import jax
from narcissus.galaxies import population as pop

bands = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z")
tables = pop.sed_tables(bands)
params = pop.default_params()  # UNIONS DR6-tuned defaults

# Clustered: n(z) for clustering.sample_galaxies, then attach properties
nz = pop.galaxy_nz(params.galaxies, tables, mag_limit=24.5, band="cfht_megacam-r")
props = pop.sample_galaxy_properties(
    params.galaxies, tables, z, pop_idx, jax.random.key(1),
    mag_limit=24.5, band="cfht_megacam-r",
)

# Unclustered galaxies, stars and quasars over 1 deg^2, then photometric noise
field = pop.sample_population(params, tables, area=1.0, key=jax.random.key(0),
                              mag_limit=24.5, band="cfht_megacam-r")
obs = pop.observe(field.flux, field.hlr, jax.random.key(2), noise, detection_band=2)
```

`sed_tables` accepts any of the 41 filter curves that ship with `narcissus` (CFHT MegaCam, HSC, Pan-STARRS, DECam, SDSS, LSST, Euclid, and Bessell) or custom `(wavelength, response)` pairs.
For clustered positions, pass the output of `galaxy_nz` to [`clustering.sample_galaxies`](clustering.md).
`observe` simulates Gaussian-aperture flux recovery, adds sky and Poisson noise, and measures PSF-convolved radii.
The template mix can change with redshift at any number of knots (`sed_redshifts`) and with luminosity (`sed_logits_slope`). The defaults use two knots, at $z=0$ and $z=3$, and no luminosity dependence.
`galaxy_log_density` and `star_log_density` return exact log densities for gradient-based tuning with `fit`.
`sersic_morphology` converts external Sérsic-fit catalogs into the package's size and ellipticity conventions.
Magnitudes are AB, and fluxes are in nanomaggies.

## Validation

`validation/validate_population.py` produces these numbers.

- **Gradients:** JAX gradients of `galaxy_nz`, `sample_galaxy_properties`, `galaxy_log_density`, `star_log_density`, `observe`, and `spectroscopic_selection` match central finite differences to $10^{-4}$–$10^{-5}$ relative.
- **Tuning to UNIONS DR6:** we ran six rounds of importance-weighted gradient descent (160 s on one A100 MIG slice) against 8.11M extended galaxies, 1.51M point sources, and 129k spectroscopic redshifts over 190.1 deg² ($18 < r < 24.5$).
  Total variation distance (half the summed absolute difference of normalized histograms) falls from 0.102 to 0.0081 for $r$-band counts, from 0.452 to 0.063 for size-magnitude, and from 0.217 to 0.079 for $(r, g-r)$.
- **Zero-refit DES deep fields:** we evaluated the UNIONS-tuned parameters in DECam $griz$ against 536,774 detections over 5.88 deg². Total variation drops on every color plane ($(g-r, r-i)$ from 0.344 to 0.204), and counts are 0.863× observed.
- **Against other codes:** with every code pushed through the same UNIONS noise model, tuned `narcissus` has the lowest total variation on all four color planes. For example, $(g-r, r-i)$ is 0.156, against 0.244 for `galsbi` and 0.177 for `skypy`.
- **Speed:** on an A100 GPU, `sample_population` generates 10 deg² ($r < 24.5$, 521k galaxies) in 1.84 s, 6× faster than `skypy` on 4 CPUs. `observe` runs at 3.09M obj/s on 4 CPUs, 3× faster than `photerr`.

![UNIONS DR6 forward-model tuning across counts, colors, sizes, and spectroscopic selection](../figures/population_tuning.png)
*After tuning (orange), the model follows UNIONS DR6 data (black) in counts, colors, sizes, and the spectroscopic subsample far more closely than the starting parameters (teal).*

## Limitations

- The default template mix varies linearly from $z=0$ to $z=3$, which is too rigid. At $22.5<r<23.5$, 25% of default galaxies get a photo-z wrong by more than $0.15(1+z)$, against 18% in COSMOS2020. `validation/results/population_cosmos_refit.json` holds `GalaxyParams` refit to COSMOS2020 colors at fixed redshift, with five knots and a luminosity slope; it gives 22%, and 7% instead of 12% at $20<r<22.5$ (COSMOS: 5%). It isn't the default, because it hasn't been compared with UNIONS photometry and it puts too many $z>1.6$ galaxies in the photo-z range 0.55 to 0.76.
- Beyond $z\approx1.6$, the best mix of the five templates misses COSMOS2020 galaxies by about 0.1 mag in $u$ and $g$, because the only template with far-ultraviolet light has the wrong ultraviolet shape and no dust. `validation/results/population_uv_templates.npz` holds six spectra to pass to `sed_tables(..., galaxy_templates=(wavelength, f_lambda))`: the star-forming one corrected with COSMOS2020 colors, a dust-reddened copy (SMC law, $E(B-V)=0.08$), and the other four unchanged. Use them with `population_uv_refit.json`. Wrong photo-z fall to 18% at $22.5<r<23.5$, and the excess of $z>1.6$ galaxies in the photo-z range 0.55 to 0.76 disappears. The correction is a fit to colors, not a dust law, and hasn't been compared with UNIONS photometry.
- With those six spectra, bright galaxies ($20<r<22.5$) still have too blue $r-i$ and $i-z$ at $z$ 0.4 to 0.9, and lose too many redshifts when $g$ is missing: 12 points against 7 in four deep fields. Independent light fractions cannot make coordinated mixes. `validation/results/population_red_templates.npz` adds five typical mixes of the same six spectra, found in COSMOS2020, and `population_red_refit.json` holds the matching parameters, with nine redshift knots. The COSMOS2020 colors were first corrected with `validation/results/cosmos2020_color_correction.csv`. Eight fits with different random draws match those colors about equally well; this one has the lowest deviance. Without $g$, bright galaxies lose $7.8\pm0.4$ points on average over the eight (this fit: 8.7; 6.1 to 8.1 in the deep fields). That agreement is partly luck: too few galaxies fail at $0.2<z<0.35$, and two to three times too many at $0.35<z<0.65$. The rate also depends strongly on the photo-z zero points, which are fitted to each sample separately. At $0.5<z<0.8$ the median $r-i$ is still 0.04 to 0.10 mag too red. Not the default: it hasn't been compared with UNIONS photometry.
- The default population has too few galaxies: 13.7 per square arcminute at $r<24.5$, against 21.9 to 24.3 in four CLAUDS+HSC deep fields. `population_red_refit_deep_counts.json` is `population_red_refit.json` with both $\phi^*$ multiplied by 1.699, the mean ratio over $20<r<24.5$; use it with `population_red_templates.npz`. Its counts then follow the mean of the deep fields to 6% from $r=20.5$ to 24.5 (11% low at 20 to 20.5). Euclid VIS counts, which were not fitted, are exceeded by 2 to 14% between VIS 20.5 and 24.5, with the VIS curve of the branch `epona/vis-passband`, which includes the detector. Scaled in the same way, the default matches the $r$ counts to $r=24$, but exceeds them by 28% at $24.5<r<25$ and Euclid's by 31% at VIS 24 to 24.5. The refit still has too few galaxies redder than $g-r=1$ at $23.5<r<24.5$ (8% against 11%), and its counts at $24.5<r<25$ are 15% high. Its sizes are the eight numbers fitted to Euclid Q1 on the branch `epona/population-sizes`. Those were fitted with the default colors, and also hold with these: median half-light radii are within 3% of Euclid's in COSMOS, which the fit never used, from $r=22$ to 24.5, and the share below 0.24 arcsec within 2 to 3 points. Split by redshift and color, the medians deviate by up to 17%, most beyond $z=1.5$. Not the default: it hasn't been compared with UNIONS photometry.
- When you tune with `fit`, don't start a template near zero weight: a logit about 7 or more below the largest has almost no gradient, so the template never comes back.
- The SEDs are five empirical templates, with no explicit emission lines, dust curves, or star-formation histories. The reddest $g - r$ peak of $z \approx 0.5$ luminous red galaxies is $\sim 0.2$ mag short.
- The model extrapolates $\phi^*(z)$ at high redshift. Integrating to $z = 6$ oversamples faint blue galaxies $6.8\times$, which makes 10 deg² on 4 CPUs slower than `skypy` (49.6 s vs 31.8 s). Set `z_max` to the range you need.
- `sample_population` draws unclustered positions. For clustered catalogs, use `galaxy_nz` with [`clustering`](clustering.md).
- The model has no Galactic extinction or blending; apply them downstream.
- Distances are fixed per `SedTables` and aren't differentiated. To change $(\Omega_m, h)$, rebuild the tables.
- `sersic_morphology` can't infer a catalog's position-angle convention or clip Sérsic indices beyond the supported range. You decide both.
