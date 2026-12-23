# Benchmarks and references

We measure each `narcissus` component against the established code for the same job.
This page reports the comparison of the core lightcone with [GLASS](https://github.com/glass-dev/glass), and lists the main comparison for each other component.

## The lightcone against GLASS

The task is one lensing realization: draw correlated lognormal matter shells, sum them into a Born convergence, and convert the convergence to shear.

### Agreement

When we give both codes the same Gaussian harmonic coefficients, their matter shells agree to $10^{-13}$ relative RMS, and their convergence and shear agree to $6 \times 10^{-12}$, at `nside` 256 and 1024.
Over independent ensembles, the convergence and shear power spectra of the two codes agree to 0.07%, which is within sample variance.

### Speed and memory

From a random seed to a full-sky HEALPix shear map in double precision, `narcissus` runs 6.6 to 8.0 times faster than GLASS and uses about the same memory.
To [paint shear at galaxy positions](tools/catalog.md), you need only the shear harmonic coefficients.
If you stop there, in single precision, and stream the shells one at a time, `narcissus` runs 11 to 14 times faster than GLASS in 26% to 46% of its memory.

| `nside` | GLASS | `narcissus`, shear map, `float64` | `narcissus`, streamed shear $a_{\ell m}$, `float32` |
|---:|---:|---:|---:|
| 1024 | 2.35 s, 1.34 GiB | 0.297 s, 1.36 GiB | 0.206 s, 0.61 GiB |
| 2048 | 10.46 s, 4.85 GiB | 1.311 s, 4.34 GiB | 0.773 s, 1.47 GiB |
| 4096 | 50.71 s, 18.77 GiB | 7.70 s, 16.29 GiB | 4.17 s, 4.93 GiB |

![Wall time per realization against nside for GLASS and two narcissus modes](figures/benchmark_time.png)

*Wall time per realization. Each label gives the speedup over GLASS.*

![Peak memory per realization against nside for GLASS and two narcissus modes](figures/benchmark_memory.png)

*Peak memory per realization. Each label gives the fraction of GLASS's peak memory.*

### Conditions

- **Problem:** five correlated shells on $z \in [0, 1.5]$ with `lmax = 2 nside`. We solve the input spectra beforehand.
- **Hardware:** one 32-core AMD EPYC 7532 node per resolution. We run every code in the same job.
- **Versions:** `glass 2026.5`, `healpy 1.19.0`, `jax 0.12.1`, and `ducc0 0.42.0`. GLASS runs in its default configuration.
- **Timing:** seconds per realization after one compilation, including the time to draw the random numbers.
- **Memory:** the peak resident set size of a fresh process.

To reproduce the numbers, run `validation/bench_speed.sh` and `validation/validate_glass.py`.
To redraw the figures, run `validation/plot_benchmarks.py`.

### Sources of the speedup, and its costs

- `narcissus` synthesizes the shells on a Gauss-Legendre grid, where one transform gives exact shear, and it runs the stages between transforms on all threads.
- JAX compiles the code during the first realization. Compilation plus that realization takes 0.8 s, 1.8 s, and 8.2 s at `nside` 1024, 2048, and 4096.
- In double precision with every shell in memory, `narcissus` saves no memory over GLASS. To save memory, use single precision and stream the shells.
- `narcissus` computes a reverse-mode gradient with respect to every latent variable in about twice the time of a forward pass (0.50 s, 2.6 s, and 15.0 s). GLASS doesn't compute gradients.

## Other components

Each component's page reports how we validated it.
These are the main comparisons:

| Component | Reference | Result |
|---|---|---|
| [Angular power spectra](tools/spectra.md) | LSST DESC N5K non-Limber challenge | $\Delta\chi^2 = 0.54$ (target: below 1) in 43 ms per data vector on one CPU core |
| [Particle-mesh lightcones](tools/nbody.md) | `jax-fli`, `pmwd`, DISCO-DJ | A full-sky lightcone from $512^3$ particles in 24 s on one A100 GPU; 22 times faster than `jax-fli` where both run |
| [Ray tracing](tools/raytrace.md) | Dorian | Convergence power within $10^{-4}$ of Dorian's exact mode, at 4.4 times its speed |
| [Clustered galaxies](tools/clustering.md) | GLASS, FLASK, CoLoRe | $10^8$ galaxies at `nside` 4096 in 13.7 s on 32 CPU threads, against 81.1 s for GLASS |
| [Intrinsic alignments](tools/alignments.md) | CCL with FAST-PT | Alignment spectra within 0.8% (NLA) and 1.7% (DES Y3-like TATT) |
| [Survey-property maps](tools/skymaps.md) | `decasu` | Identical maps from 990 CCDs at `nside` 32768, in 19 s on one core against 1,970 s on eight |
| [Clustering systematics](tools/selection.md) | NaMaster, CARDiAC | Expected spectra within $2 \times 10^{-5}$ of NaMaster's mode coupling |
| [Transfer-function emulator](tools/transfer.md) | DES Y6 Balrog, `edelweiss` | Shear response of 0.8435, against metadetect's $0.8431 \pm 0.0008$ |
| [3×2pt analysis, end to end](studies/closure.md) | 64 UNIONS-scale mocks | All seven parameters within $0.13\sigma$ of their inputs |

## Acknowledgments

We couldn't have written `narcissus` without the hard work of the many scientists and developers who wrote the packages that we build on, benchmark against, and take inspiration from:
[JAX](https://github.com/jax-ml/jax), [ducc](https://github.com/mreineck/ducc), [JAXbind](https://github.com/NIFTy-PPL/JAXbind), [SHTns](https://bitbucket.org/nschaeff/shtns), [healpy](https://github.com/healpy/healpy), [s2fft](https://github.com/astro-informatics/s2fft), [jax-healpy](https://github.com/CMBSciPol/jax-healpy), [torch-harmonics](https://github.com/NVIDIA/torch-harmonics), [GLASS](https://github.com/glass-dev/glass), [FLASK](https://github.com/hsxavier/flask), [CoLoRe](https://github.com/damonge/CoLoRe), [CAMB](https://github.com/cmbant/CAMB), [CCL](https://github.com/LSSTDESC/CCL), [jax-cosmo](https://github.com/DifferentiableUniverseInitiative/jax_cosmo), [LimberJack.jl](https://github.com/JaimeRZP/LimberJack.jl), [N5K](https://github.com/LSSTDESC/N5K), [FAST-PT](https://github.com/jablazek/FAST-PT), [cosmopower-jax](https://github.com/dpiras/cosmopower-jax), [NaMaster](https://github.com/LSSTDESC/NaMaster), [JaxPM](https://github.com/DifferentiableUniverseInitiative/JaxPM), [pmwd](https://github.com/eelregit/pmwd), [DISCO-DJ](https://github.com/cosmo-sims/DISCO-DJ), [jax-fli](https://github.com/DifferentiableUniverseInitiative/jax-fli), [FastPM](https://github.com/fastpm/fastpm), [BornRaytrace](https://github.com/NiallJeffrey/BornRaytrace), [lenspyx](https://github.com/carronj/lenspyx), [plancklens](https://github.com/carronj/plancklens), [pixell](https://github.com/simonsobs/pixell), [BCemu](https://github.com/sambit-giri/BCemu), [BaryonForge](https://github.com/DhayaaAnbajagane/BaryonForge), [decasu](https://github.com/erykoff/decasu), [HealSparse](https://github.com/LSSTDESC/healsparse), [dustmaps](https://github.com/gregreen/dustmaps), [photerr](https://github.com/jfcrenshaw/photerr), [regressis](https://github.com/echaussidon/regressis), [CARDiAC](https://github.com/abaleato/CARDiAC), [SkyPy](https://github.com/skypyproject/skypy), [diffsky](https://github.com/ArgonneCPAC/diffsky), [dsps](https://github.com/ArgonneCPAC/dsps), [pop-cosmos](https://github.com/Cosmo-Pop/pop-cosmos), [pzflow](https://github.com/jfcrenshaw/pzflow), [XGBoost](https://github.com/dmlc/xgboost), [GalSim](https://github.com/GalSim-developers/GalSim), [JAX-GalSim](https://github.com/GalSim-developers/JAX-GalSim), [PSFEx](https://github.com/astromatic/psfex), [SExtractor](https://github.com/astromatic/sextractor), [SWarp](https://github.com/astromatic/swarp), [ShapePipe](https://github.com/CosmoStat/shapepipe), [metadetect](https://github.com/esheldon/metadetect), [The Tractor](https://github.com/dstndstn/tractor), [TreeCorr](https://github.com/rmjarvis/TreeCorr), [yet_another_wizz](https://github.com/jlvdb/yet_another_wizz), [FOLPS-nu](https://github.com/henoriega/FOLPS-nu), [pypower](https://github.com/cosmodesi/pypower), [Corrfunc](https://github.com/manodeep/Corrfunc), [Equinox](https://github.com/patrick-kidger/equinox), [FlowJAX](https://github.com/danielward27/flowjax), [NumPyro](https://github.com/pyro-ppl/numpyro), Dorian, UFalcon, pylevin, GalSBI, and `sompz`.
