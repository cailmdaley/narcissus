# Design

## Three layers and four rules

With `narcissus`, you build a differentiable forward model of a galaxy survey, from cosmological parameters through matter fields, lensing, and galaxies to the catalog and summary statistics that a survey records.
We built it for UNIONS 3×2pt (cosmic shear, galaxy clustering, and their cross-correlation) and Euclid × CMB lensing, so that mock generation, systematics modeling, image injection, and inference share one validated codebase.

`narcissus` has three layers:

1. **Core.** Four rules govern the codebase with no base class, no operator type, no registry, and no configuration layer.
2. **Recipes (`narcissus.recipes`).** Short analysis modules (`cmb_lensing`, `shear`, `threextwopt`, 100 to 200 lines each) compose stage tools into `draw_latents`, `simulate`, and `log_density`.
3. **Stage libraries.** Plain functions grouped by stage of the forward model (`cosmology`, `fields`, `galaxies`, `survey`, `images`, `measure`, `observe`, `redshift`, `fullshape`), with `contracts` at the file and pixel-path boundaries and `inference` as an optional extra.

Four rules keep those layers composable:

1. **A tool is a plain function.** Python composes functions directly, and JAX transforms (`grad`, `vmap`, `jit`, `linear_transpose`) supply the operator algebra without framework metadata.
2. **Random numbers are explicit latents.** Passing unit-normal and uniform arrays into deterministic tools lets one function serve forward simulation, field-level sampling, paired-noise comparisons, and constrained realizations, with a PRNG key appearing only in a recipe's `draw_latents(key, cond)` (outside the differentiable path, tools with variable output lengths such as Poisson galaxy draws or external C/C++ codes such as GalSim and SExtractor take a key or integer seed). The streaming lightcone functions `lensing.stream_born_convergence_from_key` and `stream_born_lensing_from_key` also take a key: they draw each shell's latent inside the scan so that the full latent array never sits in memory.
3. **A recipe returns the whole trace.** Returning every intermediate product in one dictionary turns any simulation into training data for an emulator or input for a closure test.
4. **A learned shortcut shares the signature of the path it replaces and ships with a closure test.** Matching signatures let you swap between an oracle and an emulator in `cond`, and the closure test licenses that swap before production runs.

We wrote the lightcone engine in JAX, instead of wrapping GLASS, so you can differentiate through it.
Every spherical harmonic transform calls `ducc0` (or optionally SHTns on a GPU) through a JAX primitive with an exact adjoint ([`sht`](tools/sht.md)).
`cloelib` (`cailmdaley/cloelib@cmbx`) computes matter power spectra, [`theory`](tools/theory.md) projects them onto thin shells without the Limber approximation, and [`spectra`](tools/spectra.md) computes tomographic 3×2pt and 6×2pt theory vectors.
We validate every lightcone tool against GLASS ([benchmarks](benchmarks.md)).

## Objects, recipe steps, and closure tests

![The core design: true objects above a waterline, observed objects below it, recipe steps, conditioning objects, and closure tests between oracles and emulators](assets/design.svg)

We describe every analysis with the same eight objects.
The objects above the waterline are true: parameters $\theta$, a field $f$ (matter, convergence, shear, or the CMB), a catalog $c$ of galaxies, and a true image or sky map $i$.
The objects below the waterline are what a survey records: an observed image or time streams $\hat{\imath}$, a measured catalog $\hat{c}$, a reconstructed field $\hat{f}$, and a data vector $d$.

Solid arrows show recipe steps (operators) that map one object to the next, and dashed lines attach conditioning objects from `cond` (such as PSF, depth, seeing, selection, masks, beams, and time-stream filters).
A conditioning object can come from another chain: the lensing potential $\varphi$ that `lens` takes is a field $f$.

Operators crossing the waterline turn true objects into observed ones, and two oracle-emulator pairs sit across that boundary with a closure test between them:

- **`observe` ($c \to \hat{c}$).** Two parallel arrows share the signature `observe(c, cond, latents) -> c_hat`: `observe.pixels` runs the full pixel path (single-exposure injection, coaddition, measurement, and truth matching, stepping through $i$ and $\hat{\imath}$), while `observe.emulated` runs the differentiable transfer emulator trained on matched injections. [`observe.closure`](tools/observe.md) checks the emulator against the pixel oracle.
- **`predict` against `simulate`-then-`summarize` ($\theta \to d$).** [`cosmology.spectra`](tools/spectra.md) (paired with [`observe.selection.expected_cls`](tools/selection.md) on masked skies) predicts expected bandpowers directly from $\theta$, and ensemble closure in [`recipes`](recipes.md) checks that prediction against simulated and summarized realizations.

You run only the stages your analysis needs: `recipes.cmb_lensing` maps $f$ directly to a masked noisy map $\hat{f}$ and bandpowers $d$ without a catalog, and a theory forecast calls only `predict`.
These object names serve as documentation vocabulary and trace dictionary keys, not enforced classes in the core.
We generate the diagram from `docs/assets/design.toml` ([development](development.md#figures)).

## Signatures and trace keys

Every module in [`narcissus.recipes`](recipes.md) exposes three plain functions:

```python
def draw_latents(key, cond) -> dict: ...
def simulate(theta, latents, cond) -> dict: ...
def log_density(theta, latents, data, cond) -> scalar: ...
```

- `theta` is a dict of scalars and arrays holding cosmological, nuisance, and emulator-error parameters.
- `latents` is a dict of unit-normal or uniform-$[0, 1)$ arrays.
- `cond` is a dict holding everything fixed during inference: survey conditions (masks, depth, seeing, PSFs, noise levels, source positions), selection parameters, fitted emulator models, observer callables, and static settings (`nside`, `lmax`, shells, priors). Close over `cond` when you call `jax.jit`, and write a lambda over a leaf of `cond` when you differentiate with respect to a survey or selection parameter.
- `log_density` sums parameter log priors from `numpyro.distributions`, $-\frac{1}{2}\sum z^2$ over normal field latents, and a noise log-probability from `numpyro.distributions` on `data`. Recipes use `numpyro.distributions` only, with no `numpyro.sample`, no NumPyro models, and no effect handlers.
- The observation slot uses one signature across `observe.pixels`, `observe.emulated`, and `observe.analytic`: `observe(c, cond, latents) -> c_hat`, with rows aligned to `c`.

Inside JAX, a catalog is a dict of equal-length arrays carrying a `weight` column.
Tools zero or weight rows instead of dropping them, so array shapes stay static under `jit`, `vmap`, and `grad`.

`simulate` returns a trace dict keyed by the object names of the diagram, omitting keys that the recipe's chain doesn't produce:

| Key | Object | Contents |
|---|---|---|
| `f` | True field | Dict of sky fields (`delta`, `kappa`, `kappa_ia`, `shear_alm`) |
| `c` | True catalog | Dict of equal-length arrays (`ra`, `dec`, `e_int`, `gamma`, `e`, `kappa`, `weight`, `tomo_bin`) |
| `i` | True image or sky map | Rendered single exposures or lensed true sky map |
| `i_hat` | Observed image or time streams | Noisy coadded images or filtered CMB maps and time streams |
| `c_hat` | Measured catalog | Rows aligned to `c` (`ra`, `dec`, `p_det`, `weight`, `e`, and measured photometry or sizes) |
| `f_hat` | Reconstructed field | Observed or reconstructed HEALPix map (`(npix,)` or `(n_bins, 2, npix)`) |
| `d` | Data vector | Summary statistics, such as pseudo-$C_\ell$ bandpowers computed in JAX via `fields.sht.pseudo_cl_bandpowers` |

## Oracle and emulator

Every slow, faithful code in `narcissus` acts as an oracle, and a faster approximate or learned function with the same signature acts as its emulator.
Once a closure test validates the emulator against its oracle, you run the emulator in production and keep the oracle to re-check it whenever conditions or selections move.

| Step | Oracle | Emulator | Closure test |
|---|---|---|---|
| Matter | Particle-mesh N-body (`fields.nbody.pm_shells`) | Lognormal or point-transformed shells (`fields.lognormal`, `fields.gptg`) | Spectra, one-point distribution, peaks and minima |
| Matter to galaxies | Halo occupation (`galaxies.clustering.sample_halo_galaxies`) | Hybrid Lagrangian bias (`fields.nbody` operators, `galaxies.clustering.hybrid_bias`) | Auto- and cross-spectra with matter |
| PSF | Physical optics and atmosphere (`images.psf.PhysicalPsfField`) | Focal-plane and GP models (`images.psf.fit_predict_fp6_gp8`, `fit_predict_poly_ccd`) | 7-level CRN benchmark against the pooled Wiener floor (`images.psf.benchmark`) |
| True catalog to measured catalog | Pixel path (`observe.pixels` via `images` and `measure`) | Neural transfer emulator (`observe.emulated`, `observe.transfer`) | Completeness, measured-minus-true residuals, shear and selection response, condition trends, clustering (`observe.closure`) |
| Parameters to data vector | `simulate` then summarize over an ensemble (`recipes`) | Theory prediction (`cosmology.spectra.angular_cls`, `observe.selection.expected_cls`) | $\chi^2$ of the ensemble mean, posterior coverage (`inference.coverage`) |

## Package layout

`narcissus` groups tools into one subpackage per stage of the forward model, plus `recipes`, `contracts`, and the optional `inference` extra.

| Subpackage | Role | Modules |
|---|---|---|
| `recipes` | End-to-end forward models (`draw_latents`, `simulate`, `log_density`) | `cmb_lensing`, `shear`, `threextwopt` |
| `contracts` | Convention tags, Parquet boundary validation, and pixel-path Arrow tables | `conditions`, `truth` |
| `cosmology` | Cosmological parameters to matter and angular power spectra | `theory`, `spectra` |
| `fields` | Matter shells, lensing, alignments, baryons, CMB lensing, and transforms | `sht`, `lognormal`, `gptg`, `extend`, `nbody`, `halos`, `condition`, `lensing`, `raytrace`, `alignments`, `baryons`, `baryonify`, `cmb`, `extragalactic` |
| `galaxies` | Positions, properties, shapes, and maps of objects on the lightcone | `clustering`, `population`, `sources`, `halo_alignments`, `catalog` |
| `survey` | Observing-condition maps and survey-specific loaders that build `cond` | `skymaps`, `surveys` |
| `images` | Physical PSF oracle, PSF models, truth sampling, rendering, injection, and coaddition | `psf`, `sampling`, `rendering`, `injection`, `coaddition` |
| `measure` | Measurement adapters, truth matching, neighbor masks, response, and blending | `sextractor`, `sep`, `shapepipe`, `metadetect`, `tractor`, `genshear`, `match`, `neighbours`, `response`, `blending` |
| `observe` | True catalog to measured catalog under one signature, plus selection and closure | `analytic`, `emulated`, `pixels`, `transfer`, `selection`, `closure` |
| `redshift` | Redshift distributions from photometry and clustering | `calibration`, `redshift_clustering`, `frostz` |
| `fullshape` | 3D redshift-space galaxy clustering | `eft`, `window`, `estimators`, `covariance`, `mocks`, `joint` |
| `inference` | Optional samplers (NUTS, MCLMC, Nautilus), box transforms, and NPE | `transforms`, `sample`, `posterior` |

Import modules from their stage subpackage (`from narcissus.fields import lensing, sht`).
`contracts`, `images`, `measure`, `fullshape`, and `inference` also re-export their main types and functions at the subpackage level.
Python loads each subpackage and module on first use, so a tool needs only its own optional dependencies: you can call `narcissus.cosmology.theory` without `ducc0`, `narcissus.images.sampling` without GalSim, and every core module without `blackjax`.
Code specific to one survey lives in `survey.surveys`; every other tool takes survey conditions through `cond` or explicit arguments.

## The contracts

Inside JAX, tools exchange fields and catalogs as plain dicts of arrays.
[`narcissus.contracts`](tools/contracts.md) defines the convention tags, Parquet metadata validation, and Arrow-backed tables used at file boundaries and in the pixel path:

- **Convention tags and metadata.** `Spin2Convention`, `EllipticityType`, `Reddening`, `ObjectType`, `MorphType`, `InjectionFlag`, `BackgroundMode`, `RenderMode`, `StampOrigin`, `CatalogMetadata`, and `ExposureMetadata` record spin-2 signs, ellipticity definitions, band lists, and seed manifests under `CONVENTIONS_META_KEY` (`b"narcissus.conventions"`). Every `read_parquet` method refuses files whose convention metadata is missing, malformed, or of the wrong type.
- **Catalog tables.** `TruthCatalog` holds objects entering the pixel path, `MeasuredCatalog` holds outputs from a measurement adapter, and `MatchedTable` outer-joins truth with measurements with one row per truth object. Call `TruthCatalog.to_dict(band=...)` and `TruthCatalog.from_dict(...)` to convert between `TruthCatalog` and the dict-of-arrays catalog schema used by `observe` and `recipes`.
- **Pixel-path conditions.** `SurveyConditions` and `PsfField` are runtime-checkable protocols backed by `ExposureTable` (one row per exposure, CCD, and band with WCS, zeropoint, gain, noise, and saturation) and `PsfStamp`. The injection code reads `SurveyConditions` and never parses survey files directly; [`survey.surveys`](tools/surveys.md) constructs it for UNIONS.

## What stays outside: measurement

Narcissus simulates what a survey records, and the survey's own pipelines measure it: for UNIONS, ShapePipe (detection, PSF models, photometry, shapes, photometric redshifts) and `sp_validation` (shear response, blending, redshift distributions).
Narcissus calls them on its simulated images and doesn't repeat them, so that a simulation tests the code that runs on the sky.
Real data enters Narcissus as a condition of a simulation or as a target to tune it against.
Two measurements live here because no pipeline offers them: `measure.sep` for tests that must finish in seconds, and `redshift.frostz` for gradients through a photometric redshift.

## Images

We inject synthetic sources into single exposures, never into coadds.
Coadd-level injection misses per-exposure astrometry, PSF variation, and resampling that the real pipeline sees.
[`observe.pixels`](tools/observe.md) runs [`images.injection`](tools/images.md), [`images.coaddition`](tools/images.md), a [`measure`](tools/measure.md) adapter, and [`measure.match`](tools/measure.md) together under the `observe(c, cond, seed)` signature.

## Role of differentiability

You can differentiate through the lightcone and catalog-observation chain: shell spectra with respect to cosmology, lognormal, `gptg`, and `nbody` shells with respect to spectra and latents, Born lensing, multi-plane ray tracing, intrinsic alignments, baryonic suppression, off-grid catalog painting, `observe.analytic` and `observe.emulated` (including smooth selection weights and shear response), `observe.selection.expected_cls`, `redshift.frostz`, and the JAX-GalSim renderer ([gradients study](studies/gradients.md)).

With these gradients, you can do the following:

- **Infer at the field level and draw constrained realizations.** Gradients through shells, lensing, masks, and `recipes` let [`inference.sample`](tools/inference.md) (MCLMC or NUTS) or [`fields.condition`](tools/condition.md) sample matter fields jointly with cosmological parameters under inhomogeneous noise, disconnected masks, and masked spin-2 shear.
- **Compute exact response derivatives.** You obtain $\partial(\text{data})/\partial\theta$ and $\partial(\text{data})/\partial\text{cond}$ for Fisher forecasts, gradient-based population tuning ([`population`](tools/population.md)), magnification and shear-selection responses across moving cuts ([`observe`](tools/observe.md), [`transfer`](tools/transfer.md)), and per-object pixel shear responses without finite-difference step bias ([`images`](tools/images.md), JAX backend).
- **Fit systematics jointly** with the cosmological fields they contaminate.

Gradients don't help or aren't available in four places:

- **Amortized simulation-based inference.** Neural posterior estimation ([`inference.fit_posterior`](tools/inference.md)) trains on simulated $(\theta, d)$ pairs and needs no gradients.
- **Discrete counts, detection, and hard cuts.** You can't differentiate through Poisson galaxy draws (`galaxies.clustering.sample_galaxies`), Bernoulli detection, or hard selection cuts. Use `galaxies.clustering.expected_counts` and weighted `observe.emulated.observe` as the smooth surrogates.
- **External C and C++ codes.** You can't differentiate through `observe.pixels` (C++ GalSim, SWarp, SExtractor, SEP, ShapePipe, metadetect) or photon shooting in `images.psf.PhysicalPsfField`.
- **Conditioning on a simple mask.** On a contiguous mask with homogeneous noise, a one-step harmonic heuristic agrees within about 1% of gradient-based conditioning at roughly 30 times lower cost ([`condition`](tools/condition.md)).
