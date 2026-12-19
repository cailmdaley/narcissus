<p align="center"><img src="docs/assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

Narcissus lets you build a differentiable simulator of your actual survey, from cosmology down to the catalog, and fit it straight to your data.
We wrote it in JAX, so you can take gradients through it.
You assemble a probabilistic forward model conditioned on your survey's real observing conditions (masks, depth, seeing, PSFs, and selection), pass explicit random latents through the chain, and compare simulated catalogs, maps, or summary statistics directly with observations.
We check each component against an established code, an analytic limit, or survey data.

```python
draw_latents(key, cond) -> dict
simulate(theta, latents, cond) -> dict
log_density(theta, latents, data, cond) -> scalar
```

`simulate` returns a dict holding every intermediate product keyed by object name (`f`, `c`, `i`, `i_hat`, `c_hat`, `f_hat`, `d`), `draw_latents` is the only place a PRNG key appears, and `log_density` evaluates the log posterior on observed `data`.

**[Documentation](https://cailmdaley.github.io/narcissus/)** | **[Design](https://cailmdaley.github.io/narcissus/design/)** | **[Recipes](https://cailmdaley.github.io/narcissus/recipes/)** | **[Benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/)**

<p align="center"><img src="docs/assets/design.svg" alt="The core design: true objects above a waterline, observed objects below it, recipe steps, conditioning objects, and closure tests between oracles and emulators" width="100%"></p>

## Performance

`narcissus` draws a lognormal lightcone and lenses it at least 6 times faster than [GLASS](https://github.com/glass-dev/glass) in double precision, and its maps match GLASS's to floating-point precision.
When you stream the shells in single precision, `narcissus` runs over 10 times faster than GLASS in less than half the peak memory.
See [benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/) for the measured ranges, hardware conditions, and component validations.

## Organization

`narcissus` has three layers:

1. **Core.** We follow four rules and use no framework: every tool is a plain function, random numbers are explicit latents, a recipe returns the whole trace, and a learned shortcut ships with a closure test against the path it replaces ([design](https://cailmdaley.github.io/narcissus/design/)).
2. **Recipes.** Short analysis modules in [`recipes`](https://cailmdaley.github.io/narcissus/recipes/) (`cmb_lensing`, `shear`, `threextwopt`) that compose the stage libraries into `draw_latents`, `simulate`, and `log_density`.
3. **Stage libraries.** Plain functions grouped by stage of the forward model, with [`contracts`](https://cailmdaley.github.io/narcissus/tools/contracts/) defining convention tags and Parquet file boundaries, and [`inference`](https://cailmdaley.github.io/narcissus/tools/inference/) available as an optional extra.

Each stage subpackage loads on first use:

- [`cosmology`](https://cailmdaley.github.io/narcissus/tools/spectra/): background, shell power spectra (`theory`), and tomographic 3×2pt and 6×2pt angular power spectra without the Limber approximation (`spectra`).
- [`fields`](https://cailmdaley.github.io/narcissus/tools/lognormal/): spherical harmonic transforms (`sht`), lognormal, point-transformed (`gptg`), and particle-mesh (`nbody`) matter shells, high-redshift extensions (`extend`), constrained realizations (`condition`), Born lensing and ray tracing (`lensing`, `raytrace`), intrinsic alignments (`alignments`), baryons and baryonification (`baryons`, `baryonify`), CMB lensing (`cmb`), and millimeter-wave foregrounds: CIB, radio sources, and tSZ (`extragalactic`).
- [`galaxies`](https://cailmdaley.github.io/narcissus/tools/clustering/): clustered galaxy positions and hybrid Lagrangian bias (`clustering`), multi-band populations (`population`), source-sample shear effects (`sources`), halo intrinsic alignments (`halo_alignments`), and off-grid shear painting and weighted maps (`catalog`).
- [`survey`](https://cailmdaley.github.io/narcissus/tools/skymaps/): survey-property maps and randoms (`skymaps`) and survey-specific loaders (`surveys`) that build `cond`.
- [`images`](https://cailmdaley.github.io/narcissus/tools/images/): physical PSF oracle, PSF models, and 7-level closure benchmark (`psf`), paired truth sampling (`sampling`), rendering (`rendering`), single-exposure injection (`injection`), and coaddition (`coaddition`).
- [`measure`](https://cailmdaley.github.io/narcissus/tools/measure/): shape-measurement adapters (`sextractor`, `sep`, `shapepipe`, `metadetect`, `tractor`, `genshear`), truth matching (`match`), neighbor masks (`neighbours`), shear response (`response`), and blending calibration (`blending`).
- [`observe`](https://cailmdaley.github.io/narcissus/tools/observe/): true catalog to measured catalog under one signature `observe(c, cond, latents)`, holding the pixel oracle (`pixels`), neural transfer emulator (`emulated`, `transfer`), analytic model (`analytic`), selection systematics (`selection`), and closure checks (`closure`).
- [`redshift`](https://cailmdaley.github.io/narcissus/tools/calibration/): SOM calibration (`calibration`), clustering redshifts (`redshift_clustering`), and differentiable template photo-$z$ (`frostz`).
- [`fullshape`](https://cailmdaley.github.io/narcissus/fullshape/): three-dimensional redshift-space clustering with 1-loop EFT (`eft`), survey window (`window`), estimators and covariance (`estimators`, `covariance`), differentiable mocks (`mocks`), and joint 3D×2D forecasts (`joint`).
- [`inference`](https://cailmdaley.github.io/narcissus/tools/inference/) (optional extra): smooth box transforms (`transforms`), one `sample` adapter over NUTS, MCLMC, and Nautilus, and conditional normalizing flows for neural posterior estimation and coverage checks (`posterior`).

Each tool has one page in the [documentation](https://cailmdaley.github.io/narcissus/) covering its purpose, usage, validation, and limitations.

## Oracle and emulator

Every slow, faithful code in `narcissus` (particle-mesh N-body, the pixel path through GalSim and SExtractor-style measurement, a physical PSF simulation, or an ensemble of full simulations) serves as an oracle.
A learned or approximate function with the same signature serves as its emulator, and a closure test between them licenses the emulator for production use.

| Step | Oracle | Emulator | Closure test |
|---|---|---|---|
| Matter | Particle-mesh N-body (`fields.nbody.pm_shells`) | Lognormal or point-transformed shells (`fields.lognormal`, `fields.gptg`) | Spectra, one-point distribution, peaks and minima |
| Matter to galaxies | Halo occupation (`galaxies.clustering.sample_halo_galaxies`) | Hybrid Lagrangian bias (`fields.nbody` operators, `galaxies.clustering.hybrid_bias`) | Auto- and cross-spectra with matter |
| PSF | Physical optics and atmosphere (`images.psf.PhysicalPsfField`) | Focal-plane and GP models (`images.psf.fit_predict_fp6_gp8`, `fit_predict_poly_ccd`) | 7-level CRN benchmark against the pooled Wiener floor (`images.psf.benchmark`) |
| True catalog to measured catalog | Pixel path (`observe.pixels` via `images` and `measure`) | Neural transfer emulator (`observe.emulated`, `observe.transfer`) | Completeness, measured-minus-true residuals, shear and selection response, clustering (`observe.closure`) |
| Parameters to data vector | `simulate` then summarize over an ensemble (`recipes`) | Theory prediction (`cosmology.spectra.angular_cls`, `observe.selection.expected_cls`) | $\chi^2$ of the ensemble mean, posterior coverage (`inference.coverage`) |

## Quickstart

This example builds a small tomographic cosmic-shear `cond` (`nside = 32`, `lmax = 40`, 8 shells, 2 bins, 4,000 galaxies), draws explicit latents, runs `shear.simulate`, reads the trace, and differentiates `shear.log_density` with respect to `theta`.
It runs in 46.6 s on 2 CPU threads (`OMP_NUM_THREADS=2 python examples/quickstart.py`), including JAX compilation for both `simulate` and the gradient ([`examples/quickstart.py`](examples/quickstart.py)).

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np, numpyro.distributions as dist
from narcissus.cosmology import theory
from narcissus.observe import analytic
from narcissus.recipes import shear

rng = np.random.default_rng(0)
n_gal = 4000
ra = rng.uniform(0.0, 360.0, n_gal)
dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_gal)))
z_nz = np.linspace(0.0, 1.8, 181)
nz = np.stack([
    np.exp(-0.5 * ((z_nz - 0.55) / 0.18) ** 2),
    np.exp(-0.5 * ((z_nz - 0.95) / 0.22) ** 2),
])

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 1.8, 8)),
    "z_nz": z_nz, "nz": nz, "nside": 32, "lmax": 40,
    "ra": ra, "dec": dec, "tomo_bin": rng.integers(0, 2, n_gal), "weight": np.ones(n_gal),
    "ell_edges": np.array([4, 12, 20, 28, 36]),
    "sigma_e": 0.26, "sigma_meas": 0.02, "response": 0.85,
    "observe": analytic.observe, "draw_observe_latents": analytic.draw_latents,
    "cosmo_fixed": {"omega_b": 0.049, "h": 0.674, "n_s": 0.965, "m_nu": 0.06},
    "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
}
theta = {
    "omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811),
    "a_ia": jnp.asarray(0.5), "m": jnp.zeros(2), "dz": jnp.zeros(2),
}

latents = shear.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: shear.simulate(th, z, cond))(theta, latents)
grads = jax.jit(jax.grad(lambda th: shear.log_density(th, latents, trace["f_hat"], cond)))(theta)
# trace["f"]["kappa"]: (2, 12288), trace["c_hat"]["e"]: (4000, 2), trace["d"]: (3, 4)
# grads["sigma_8"] = 0.34, grads["omega_m"] = -0.16
```

To replace the analytic observation step with a fitted transfer-function emulator without changing the recipe, set `"observe": emulated.observe`, `"draw_observe_latents": emulated.draw_latents`, and `"transfer": model` in `cond`.

## Installation

You need Python 3.12 or later.

```bash
pip install -e .                 # core: JAX, ducc0, jaxbind, jaxtyping, numpyro, pyarrow, scipy
pip install -e ".[theory]"       # power spectra via cloelib and cosmopower-jax
pip install -e ".[pixel]"        # rendering, injection, and coaddition with GalSim
pip install -e ".[jax-galsim]"   # optional differentiable JAX renderer
pip install -e ".[measure,psf]"  # measurement adapters and PSF modeling (Piff, treegp)
pip install -e ".[emulators]"    # Equinox, Optax, and FlowJAX for transfer and population emulators
pip install -e ".[inference]"    # BlackJAX, Nautilus, FlowJAX, and Optax for sampling and NPE
pip install -e ".[clustering]"   # TreeCorr correlation functions and PSF rho statistics
pip install -e ".[dev]"          # reference codes (GLASS, CAMB, healpy), beartype, and pytest
```

To install on an offline HPC cluster or run the tests through Slurm, see [development](https://cailmdaley.github.io/narcissus/development/).

## Acknowledgments

We couldn't have written `narcissus` without the scientists and developers whose packages we build on, benchmark against, and take inspiration from.
We list them on the [benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/#acknowledgments) page.

License: [GPL-3.0-or-later](LICENSE).
