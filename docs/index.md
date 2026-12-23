<p align="center"><img src="assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

# narcissus

Narcissus lets you build a differentiable simulator of your actual survey, from cosmology down to the catalog, and fit it straight to your data.
We wrote it in JAX, so you can take gradients through it.
You compose plain stage tools into probabilistic forward models conditioned on real survey conditions, pass explicit random latents, and validate every approximation against an established code, an analytic limit, or survey data.

`narcissus` draws a lognormal lightcone and lenses it at least 6 times faster than GLASS in double precision, and its maps match GLASS's to floating-point precision.
When you stream the shells in single precision, `narcissus` runs over 10 times faster than GLASS in less than half the peak memory.
For the measured ranges and conditions, see [benchmarks and references](benchmarks.md).

Start with the [design](design.md) and [recipes](recipes.md), then open the page of the tool you need.
Every tool page has the same four parts: purpose, usage, validation, and limitations.

## Recipes and tools

`narcissus` organizes its codebase into end-to-end [`recipes`](recipes.md), nine stage subpackages, [`contracts`](tools/contracts.md) at the file and pixel-path boundaries, and the optional [`inference`](tools/inference.md) extra.
Inside JAX, tools exchange fields and catalogs as plain dicts of arrays; [`contracts`](tools/contracts.md) defines convention tags, Parquet metadata validation, and Arrow tables (`TruthCatalog`, `MeasuredCatalog`, `MatchedTable`, `ExposureTable`) plus the `SurveyConditions` and `PsfField` protocols.

**Recipes** (`narcissus.recipes`): end-to-end forward models exposing `draw_latents`, `simulate`, and `log_density`.

- [`recipes`](recipes.md): `cmb_lensing` (matter shells to Born CMB-lensing map and bandpowers), `shear` (matter shells, Born lensing, NLA alignments, off-grid painting, swappable `observe`, weighted shear maps, and tomographic E-mode bandpowers), and `threextwopt` (adds hybrid-bias lens count maps and `gg`, `gs`, and `ss` bandpowers).

**Cosmology** (`narcissus.cosmology`): cosmological parameters to power spectra.

- [`theory`](tools/theory.md): background, growth, matter power spectra, and non-Limber shell power spectra.
- [`spectra`](tools/spectra.md): tomographic 3×2pt and 6×2pt theory data vector without the Limber approximation.

**Fields** (`narcissus.fields`): matter shells on the lightcone, and the lensing, alignment, baryon, and CMB-lensing fields derived from them.

- [`sht`](tools/sht.md): spherical harmonic transforms on HEALPix maps, Gauss-Legendre grids, and arbitrary points, plus JAX pseudo-$C_\ell$ bandpowers.
- [`lognormal`](tools/lognormal.md): correlated lognormal matter shells.
- [`gptg`](tools/gptg.md): generalized point-transformed Gaussian shells with two independent tails.
- [`extend`](tools/extend.md): conditional high-redshift extension of matter shells to last scattering.
- [`nbody`](tools/nbody.md): matter shells and Lagrangian operator bases from 2LPT and particle-mesh lightcones.
- [`nbody` beyond the mesh](tools/nbody-subgrid.md): a fitted PGD correction and the Jamieson et al. N-body emulator.
- [`halos`](tools/halos.md): Friends-of-Friends and spherical-overdensity ($M_{200m}$, $M_{200c}$) haloes directly from particle boxes and lightcones.
- [`condition`](tools/condition.md): realizations constrained by data.
- [`lensing`](tools/lensing.md): Born convergence and shear, tomographic convergence, and Born CMB lensing with a high-redshift tail.
- [`raytrace`](tools/raytrace.md): full-sky multi-plane ray tracing and lensed galaxy positions.
- [`alignments`](tools/alignments.md): NLA, TATT, density-weighted, and Lagrangian intrinsic alignments on matter shells and catalogs.
- [`baryons`](tools/baryons.md): differentiable baryonic feedback (`BCemu`, $A_{\rm mod}$, HMcode-2020) and diffuse electron shells.
- [`baryonify`](tools/baryonify.md): halo-based baryonification (Schneider et al. 2019 and 2025), Compton-$y$, optical-depth, kSZ maps, and linear-theory velocity shells.
- [`cmb`](tools/cmb.md): observed CMB-lensing map, lensed CMB maps, and the quadratic estimator.
- [`extragalactic`](tools/extragalactic.md): CIB, radio-source, and tSZ temperature maps at any frequency from a halo catalog, ported from XGPaint.
- [`cmb_hardening`](tools/cmb_hardening.md): point-source/profile bias-hardened and two-map gradient-cleaned TT lensing estimators.

**Galaxies** (`narcissus.galaxies`): positions, properties, shapes, and maps of objects on the lightcone.

- [`clustering`](tools/clustering.md): clustered galaxy positions and redshifts from matter shells (exact sub-pixel positions, quadratic, tidal, and hybrid Lagrangian bias, HOD, RSD, and per-galaxy lensing).
- [`population`](tools/population.md): differentiable multi-band galaxy, star, and quasar population model with photometric noise and spectroscopic selection.
- [`sources`](tools/sources.md): higher-order source-sample shear effects (reduced shear, magnification bias, source clustering, density-dependent shear bias).
- [`halo_alignments`](tools/halo_alignments.md): intrinsic alignments of central and satellite galaxies from their halos.
- [`catalog`](tools/catalog.md): off-grid shear painting (`paint_catalog`, `paint_sources`) and weighted shear maps.

**Survey** (`narcissus.survey`): observing conditions and loaders that build `cond`.

- [`skymaps`](tools/skymaps.md): depth, seeing, extinction, and footprint maps, and randoms.
- [`surveys`](tools/surveys.md): loaders for UNIONS tiles, exposures, and PSF models, site metadata, Legacy Surveys CCD tables, and Gaia stars.

**Images** (`narcissus.images`): truth catalog to survey pixels.

- [`sampling`](tools/sampling.md): paired truth catalogs for a UNIONS tile.
- [`psf`](tools/psf.md): physical PSF oracle (`PhysicalPsfField`), 40-CCD pixel-level MegaCam simulator (`pixel_sim`), candidate PSF models and star-split metacalibration harness (`pixel_models`), exact pixel-level Cramér–Rao and multi-epoch $C_\ell^{BB}$ floor (`cramer_rao`), focal-plane `fp6`, atmospheric `gp8`, Piff/PSFEx wrappers, and the 7-level CRN closure benchmark.
- [`images`](tools/images.md): batched chip drawing, single-exposure injection, and coaddition.

**Measure** (`narcissus.measure`): pixels to a measured catalog matched to the truth, and the calibration derived from it.

- [`measure`](tools/measure.md): SExtractor, SEP, ShapePipe, metadetect, Tractor, and genshear, matched back to the truth.
- [`neighbours`](tools/neighbours.md): neighbor masks, and the companions that a detection catalog didn't deblend.
- [`response`](tools/response.md): shear response split into its shear and selection parts.
- [`blending`](tools/blending.md): joint shear-bias and effective-$n(z)$ calibration from redshift-sliced runs.

**Observe** (`narcissus.observe`): true catalog to measured catalog through pixels, an emulator, or an analytic model under one signature.

- [`observe`](tools/observe.md): pixel oracle (`pixels`), differentiable transfer emulator (`emulated`), analytic model (`analytic`), and closure checks (`closure`).
- [`transfer`](tools/transfer.md): pure-JAX emulator of survey detection, measured photometry, shapes, and shear response trained on synthetic-source injections.
- [`selection`](tools/selection.md): observing-condition imprints on a galaxy sample, including template contamination, physically derived selection, expected spectra, and randoms.

**Redshift** (`narcissus.redshift`): redshift distributions from photometry and from clustering.

- [`calibration`](tools/calibration.md): SOMs, direct and two-SOM calibration, 3sDir, and weak-lensing modes.
- [`redshift_clustering`](tools/redshift_clustering.md): clustering-redshift estimator and marginalized $n(z)$ likelihood.
- [`frostz`](tools/frostz.md): differentiable template-fitting SED/photo-$z$ forward model with geometric volume prior and smooth tomographic $n(z)$, plus tomographic weights from any code's $p(z)$ and their correlated shot noise.

**Full shape** (`narcissus.fullshape`): three-dimensional clustering in redshift space.

- [`fullshape`](fullshape.md): 3D redshift-space galaxy clustering, covering 1-loop EFTofLSS ([`eft`](tools/fullshape_eft.md)), survey window, wide-angle, and photo-$z$ smearing ([`window`](tools/fullshape_window.md)), 3D estimators and covariance ([`estimators`](tools/fullshape-estimators.md)), differentiable 3D RSD mocks ([`mocks`](tools/fullshape-mocks.md)), and joint 3D×2D lensing (`joint`).

**Inference** (`narcissus.inference`, optional extra): posterior sampling and simulation-based inference on any `log_density` or simulator.

- [`inference`](tools/inference.md): smooth logit box transforms (`transforms`), one `sample` adapter over NUTS, MCLMC, and Nautilus, and conditional normalizing flows for neural posterior estimation and coverage checks (`posterior`).

The [API reference](api/recipes.md) lists the docstrings of public functions and classes, one page per subpackage.

## Studies

Each study is a worked analysis that uses several tools together.

- [3×2pt closure to cosmology](studies/closure.md): 64 UNIONS-scale mock catalogs, measured and fitted end to end.
- [Selection optimization through an emulated detector](studies/selection-optimisation.md): gradient-based cosmic-shear cut and weight optimization through the DES Y6 transfer emulator, with held-out Balrog oracle closure.
- [The shape noise of a weighted sample](studies/shape-noise-of-weights.md): the transfer emulator's shape noise and optimized weights against ShapePipe on simulated UNIONS tiles.
- [DES Y6 source redshifts](studies/des-y6.md): redshift calibration on public DES Y6 data.
- [UNIONS photometry and spectroscopic redshifts](studies/unions-photometry.md): redshift calibration on 199 deg² of UNIONS DR6.
- [Selection on the DESI Legacy Imaging footprint](studies/desi-selection.md): observing-condition systematics on a real footprint.
- [Born approximation against ray tracing](studies/born-vs-raytrace.md): the statistics for which the Born approximation is accurate, and those for which it isn't.
- [Intrinsic alignments beyond two points](studies/ia-higher-order.md): NLA, density weighting, TATT, and halo alignments on peaks and the convergence PDF.
- [Lagrangian operators](studies/lagrangian-operators.md): hybrid bias, intrinsic alignments, and diffuse electrons painted from particle lightcones.
- [Hybrid bias closure against an HOD oracle](studies/bias-closure.md): 16 full-sky particle-mesh lightcones comparing `hybrid_bias` against `sample_halo_galaxies`.
- [Massive neutrinos](studies/neutrinos.md): total-matter lensing shells with massive neutrinos.
- [PSF oracle and closure benchmark](studies/psf-closure.md): MegaCam PSF realism components, 20 s–200 s exposure-time scaling, and the 7-level benchmark ladder.
- [Pixel-level MegaCam PSF closed-loop study](studies/pixel-psf-loop.md): 40-CCD noisy pixel simulator calibrated within 17% of UNIONS `v2.1.0-rc.2`, exact pixel-level Cramér–Rao and multi-epoch $C_\ell^{BB}$ floors, 10-arm candidate truth benchmark, and star-split metacalibration proof.
- [Gradients](studies/gradients.md): every differentiable function against finite differences.
- [Millimeter foregrounds in CMB lensing](studies/mm-foreground-bias.md): the bias that CIB, radio sources, and tSZ at 150 GHz put in CMB lensing × galaxies, plain and point-source hardened.

## Development

- [Development](development.md): set up the environment, run tests and benchmarks on a cluster, build the documentation and figures, and add a tool.
