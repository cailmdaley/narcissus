# Validation

Each script produces numbers in `validation/results/` and figures in `docs/figures/` for one docs page.
Run them from the repository root through `validation/slurm/run.sh`; each docs page gives the exact `sbatch` command and resources.
The `.sh` files are sweeps that call the matching `.py` once per case, in a fresh process, so peak-memory readings stay clean.

Subdirectories:

- `validation/slurm/`: Slurm launchers (`run.sh`, `run_tests.sh`, and two full-shape launchers).
- `validation/results/`: tracked JSON, JSONL, and NPZ files cited by `docs/` or read by plotting and validation scripts.
- `validation/staging/`: cluster data-staging scripts and manifests for external survey catalogs (`desy6/`, `unions_nz/`).
- `validation/upstream/`: minimal reproductions of upstream library bugs.

| Script | What it checks | Feeds |
|---|---|---|
| `validate_theory.py` | Shell spectra, $P(k)$ and parameter derivatives against CAMB | [`theory`](../docs/tools/theory.md) |
| `validate_theory_cloelib.py` | The `cloelib@cmbx` $P(k, z)$ source against CAMB | [`theory`](../docs/tools/theory.md) |
| `validate_glass.py` | Lognormal shells, Born lensing and shear against GLASS, map for map and in ensembles; end-to-end gradients | [GLASS](../docs/benchmarks.md) |
| `validate_speed.py`, `validate_thin_shells.py` | Accuracy of the fast modes: shear quadrature, Gauss-Legendre aliasing (including thin shells at $\ell_{\max} = 8192$), `float32` | [speed](../docs/benchmarks.md) |
| `bench_speed.py`, `bench_speed.sh`, `bench_stream_4096.py` | Seed-to-shear wall time and memory per realisation against GLASS (also with JAX arrays), a `healpy` pipeline, FLASK, CoLoRe and `jax-fli`, including the streamed mode and `--sht-backend`; streamed 20-shell gradient at `nside` 4096 | [speed](../docs/benchmarks.md), [GLASS](../docs/benchmarks.md), [lightcone engines](../docs/benchmarks.md) |
| `bench_stream_key.py` | UNIONS-scale wall time and peak RSS for ring-buffered `stream_born_lensing_from_key` | [`lensing`](../docs/tools/lensing.md) |
| `plot_benchmarks.py` | Wall-time and memory figures against GLASS | [benchmarks](../docs/benchmarks.md) |
| `plot_speed.py` | Figures for the speed page | [speed](../docs/benchmarks.md) |
| `bench_scaling.py`, `bench_scaling.sh` | Isolated transforms, per-stage cost and reverse-mode memory up to `nside = 8192` | [scaling](../docs/benchmarks.md) |
| `plot_scaling.py` | Figures and `validation/results/scaling_summary.json` for the scaling page | [scaling](../docs/benchmarks.md) |
| `validate_neutrinos.py` | What CAMB "counts" shells contain, and the lensing bias from weighting them by total $\Omega_m$ | [neutrinos](../docs/studies/neutrinos.md) |
| `validate_born_weights.py` | Shell-discretisation bias of point and 16-node Born weights across shell widths and source redshifts | [`lensing`](../docs/tools/lensing.md) |
| `validate_shear_to_kappa.py` | Kaiser-Squires inverse against GLASS and healpy, and its error near a survey edge | [`lensing`](../docs/tools/lensing.md) |
| `validate_gen_lmax.py` | Band-limit aliasing of the lognormal transform and `gen_lmax` oversampling | [`lognormal`](../docs/tools/lognormal.md) |
| `validate_cmb.py` | CMB-lensing plane, high-redshift tail and observation model against CAMB and GLASS | [`cmb`](../docs/tools/cmb.md), [`lensing`](../docs/tools/lensing.md) |
| `validate_condition.py` | Harmonic and gradient-based conditioning against analytic posteriors and earlier codes | [`condition`](../docs/tools/condition.md) |
| `validate_catalog.py` | Off-grid shear painting against healpy, GLASS and `sp_validation` | [`catalog`](../docs/tools/catalog.md), [`sht`](../docs/tools/sht.md) |
| `validate_galaxies.py`, `bench_galaxies.py`, `bench_galaxies.sh`, `plot_galaxies.py` | Clustered galaxy positions (exact sub-pixel vs uniform), quadratic/tidal bias, HOD, RSD, per-galaxy lensing magnification, and survey-scale CPU/GPU benchmarks against GLASS, FLASK and CoLoRe | [`clustering`](../docs/tools/clustering.md), [galaxy sampling](../docs/tools/clustering.md) |
| `validate_closure_3x2pt.py`, `plot_closure_3x2pt.py` | End-to-end 3×2pt closure: mock lens and source catalogues, NaMaster bandpowers and analytic covariance, NUTS fits to `spectra`, scale cuts and two mis-specified controls | [3×2pt closure](../docs/studies/closure.md) |
| `validate_redshift_clustering.py` | Clustering redshifts against `yet_another_wizz` and 12-sky mock closure with bias, magnification and scale-cut ablations | [`redshift_clustering`](../docs/tools/redshift_clustering.md) |
| `bench_catalog.py`, `bench_catalog.sh`, `bench_catalog_parity.py` | Painting wall time, memory up to $1.4 \times 10^8$ galaxies, and chunked-vs-single parity | [`catalog`](../docs/tools/catalog.md) |
| `plot_catalog.py` | Painting scaling figure | [`catalog`](../docs/tools/catalog.md) |
| `validate_render.py` | JAX-GalSim against C++ GalSim: pixels, shapes, gradients, CPU throughput | [`images`](../docs/tools/images.md) |
| `validate_render_traps.py` | Known JAX-GalSim gradient traps (`Moffat` `beta`, real-space fallback) | [`images`](../docs/tools/images.md) |
| `bench_render_gpu.py` | JAX-GalSim throughput on a GPU slice | [`images`](../docs/tools/images.md) |
| `plot_render.py` | Figures for the rendering section | [`images`](../docs/tools/images.md) |
| `validate_neighbours.py` | Neighbour mask against an exhaustive search, companion pairs against astropy, and the deblended fraction of simulated blends detected with SEP | [`neighbours`](../docs/tools/neighbours.md) |
| `validate_response.py` | Shear and selection response against closed forms and in image simulations with sheared and unsheared companions | [`response`](../docs/tools/response.md), [`contracts`](../docs/tools/contracts.md) |
| `validate_bright_stars.py` | Light left around real bright stars after drawing them, along their rows and columns too, and rows of saturated pixels | [`bright_stars`](../docs/tools/bright_stars.md) |
| `validate_blending.py` | Parity against `sp_validation`, synthetic `(m, n_eff(z))` recovery, jackknife pulls and tile scaling | [`blending`](../docs/tools/blending.md), [`sampling`](../docs/tools/sampling.md) |
| `validate_redshift.py` | SOMs, direct & two-SOM calibration, 3sDir, cosmic-shear $C_\ell$ and WL-modes against `sp_validation`, `sompz_y6`, CAMB and closed-form mocks | [`calibration`](../docs/tools/calibration.md) |
| `bench_redshift.py` | CPU wall time, throughput and memory of SOM assignment and 3sDir up to $10^8$ objects | [`calibration`](../docs/tools/calibration.md) |
| `run_desy6_som.py`, `validate_desy6.py` | DES Y6 public-data SOMPZ reproduction, 18 ablations, 3sDir/ZPU/RU uncertainty budget and WL-modes | [DES Y6](../docs/studies/des-y6.md) |
| `validate_unions_photometry.py` | UNIONS DR6 `ugriz` + CANFAR `zensus/20261122` SOM direct calibration, ZP autodiff, WL-modes, and SDSS/DESI clustering-redshift ablations | [UNIONS photometry](../docs/studies/unions-photometry.md) |
| `validate_nbody.py` | 2LPT and particle-mesh shells against the Takahashi et al. (2017) N-body lightcones; lognormal shells with fitted and perturbation-theory shifts | [`nbody`](../docs/tools/nbody.md) |
| `bench_nbody.py` | Box and lightcone wall time, memory and accuracy against JaxPM, `pmwd`, DISCO-DJ, `jax-fli` and FastPM | [particle lightcones](../docs/tools/nbody.md) |
| `plot_nbody.py` | Figures for the `nbody` and particle-lightcone pages | [`nbody`](../docs/tools/nbody.md), [particle lightcones](../docs/tools/nbody.md) |
| `bench_sht.py`, `bench_sht.sh` | Spherical harmonic transform libraries (`ducc0`, `healpy`, `jax-healpy`, SHTns, `s2fft`, `torch-harmonics`) on CPUs and an A100 | [lightcone engines](../docs/benchmarks.md) |
| `bench_cmb.py` | Gaussian CMB-lensing planes against `lenspyx`, `pixell` and `healpy` | [lightcone engines](../docs/benchmarks.md) |
| `validate_lognormal.py`, `bench_lognormal.py` | Latent draw speed and reproducibility, and lognormal shell statistics against input spectra | [`lognormal`](../docs/tools/lognormal.md), [lightcone engines](../docs/benchmarks.md) |
| `validate_gptg.py`, `validate_gptg_takahashi.py` | `gptg` exact lognormal limit, gradients, speed, and 5 arcmin convergence PDF, moments, peaks and minima against Takahashi et al. (2017) `zs16` | [`gptg`](../docs/tools/gptg.md) |
| `plot_lognormal.py` | Figures for the `lognormal` page and the lightcone-engine benchmark | [`lognormal`](../docs/tools/lognormal.md), [lightcone engines](../docs/benchmarks.md) |
| `validate_spectra.py` | Tomographic spectra against the N5K benchmark, CCL (including TATT and one-loop bias) and CAMB, and against lognormal mocks | [`spectra`](../docs/tools/spectra.md) |
| `bench_spectra.py`, `bench_spectra.sh`, `bench_spectra_limberjack.jl` | Data-vector and Jacobian wall time, memory and N5K accuracy against CCL, LimberJack and the other codes | [angular power spectra](../docs/tools/spectra.md) |
| `bench_spectra_n5k_entries.py`, `bench_spectra_n5k_entries.sh` | The N5K challenge entries rerun on the same problem | [angular power spectra](../docs/tools/spectra.md) |
| `plot_spectra.py` | Figures for the `spectra` pages | [`spectra`](../docs/tools/spectra.md), [angular power spectra](../docs/tools/spectra.md) |
| `validate_skymaps.py` | Survey-property maps against `decasu`, foreground maps against `dustmaps`, footprints and randoms against HealSparse | [`skymaps`](../docs/tools/skymaps.md) |
| `bench_skymaps.py` | Map-making wall time and memory against `decasu` and HealSparse, from Legacy Surveys BASS CCDs | [survey-property maps](../docs/tools/skymaps.md) |
| `plot_skymaps.py` | Figures for the `skymaps` pages | [`skymaps`](../docs/tools/skymaps.md), [survey-property maps](../docs/tools/skymaps.md) |
| `validate_unions_exposures.py` | UNIONS exposure lists, CCD headers and site seeing, SkyProbe and air mass against the CADC archive | [`skymaps`](../docs/tools/skymaps.md), [`surveys`](../docs/tools/surveys.md) |
| `plot_unions_exposures.py` | UNIONS depth and seeing maps built from the archive exposures | [`skymaps`](../docs/tools/skymaps.md) |
| `validate_selection.py` | Expected spectra against contaminated mocks and NaMaster, the physical selection against DESI ELG trends on DR9, randoms, and CARDiAC's variable-depth prediction | [`selection`](../docs/tools/selection.md), [DR9 selection](../docs/studies/desi-selection.md) |
| `validate_selection_mitigation.py` | Closure of forward-modelled contamination with the field's mitigation codes | [DR9 selection](../docs/studies/desi-selection.md) |
| `bench_selection.py` | Wall time and memory against NaMaster, `photerr`, `sys_mapping`, `regressis` and CARDiAC | [clustering-systematics selection](../docs/tools/selection.md) |
| `plot_selection.py` | Figures for the selection pages | [`selection`](../docs/tools/selection.md), [DR9 selection](../docs/studies/desi-selection.md) |
| `validate_raytrace.py` | Born against full ray tracing through true-frame particle-mesh and lognormal shells and the Takahashi et al. (2017) image-frame shells; painting positions; tomography and CMB lensing | [`raytrace`](../docs/tools/raytrace.md), [Born against ray tracing](../docs/studies/born-vs-raytrace.md) |
| `bench_raytrace.py`, `bench_raytrace.sh` | Wall time, memory and accuracy against Dorian, jax-fli, UFalcon and BornRaytrace on the same shells | [ray tracing](../docs/tools/raytrace.md) |
| `plot_raytrace.py` | Figures for the ray-tracing pages | [`raytrace`](../docs/tools/raytrace.md), [Born against ray tracing](../docs/studies/born-vs-raytrace.md) |
| `validate_sky_noise.py` | White noise of MegaCam chips (`unions_conditions.sky_stats`) against the sky that explains it, and against the noise of a drawn chip | [`surveys`](../docs/tools/surveys.md) |
| `validate_shapepipe.py` | ShapePipe on two drawn UNIONS tiles with opposite shears: calibrated shear against the input | [`measure`](../docs/tools/measure.md) |
| `validate_transfer.py`, `bench_transfer.py`, `plot_transfer.py` | DES Y6 Balrog transfer-function emulator validation (detection, measurements, shapes, shear/magnification response, MagLim++ trends, joint `selection` check) and benchmarks against `edelweiss`, XGBoost, `photerr` and a lookup | [`transfer`](../docs/tools/transfer.md), [transfer-function emulator](../docs/tools/transfer.md) |
| `validate_transfer_shape_noise.py` | Shape noise, shear response, and number of weighted samples through `transfer`, and weights optimized through it or directly, against ShapePipe on simulated UNIONS tiles | [Shape noise of a weighted sample](../docs/studies/shape-noise-of-weights.md) |
| `validate_selection_optimise.py` | Gradient-based cosmic-shear cut and per-object weight optimisation through the DES Y6 transfer emulator, brute-force gradient check, fixed-prior failure mode, and held-out Balrog oracle closure | [Selection optimization](../docs/studies/selection-optimisation.md), [`selection`](../docs/tools/selection.md) |
| `validate_alignments.py`, `bench_alignments.py`, `validate_baryons.py`, `validate_sources.py`, `plot_landscape_ia_baryons.py` | NLA and TATT intrinsic alignments against CCL/GLASS/BornRaytrace/UFalcon, `BCemu2025`/$A_{\rm mod}$/HMcode feedback against hydro simulations and CCL, and higher-order source effects | [`alignments`](../docs/tools/alignments.md), [`baryons`](../docs/tools/baryons.md), [`sources`](../docs/tools/sources.md), [IA and baryons](../docs/tools/alignments.md) |
| `build_population_seds.py`, `validate_population.py`, `bench_population.py`, `bench_population_competitors.py`, `plot_population_landscape.py` | Build SED/filter archive, gradient-tune against UNIONS DR6 and cross-check DES deep fields, and benchmark against GalSBI, SkyPy, `diffsky`+`dsps`, `pop-cosmos`, `photerr` and `pzflow` | [`population`](../docs/tools/population.md), [galaxy populations](../docs/tools/population.md) |
| `validate_tomographic_weights.py` | Tomographic weights from each galaxy's $p(z)$ and the shot-noise matrix of bins that share galaxies, on clustered and random mock catalogues measured with healpy | [`frostz`](../docs/tools/frostz.md) |
| `validate_fullshape_sigma3.py` | $\sigma_3^2(k)$ of the `b3nl` bias term against direct quadrature of McDonald & Roy (2009) and FAST-PT `sig3nl` | [`fullshape.eft`](../docs/tools/fullshape_eft.md) |
| `benchmark_fullshape_joint.py` | Fit of `fullshape.joint` to the public DESI DR1 LRG power spectrum, and forecasts of clustering with galaxy-galaxy lensing | [full-shape clustering](../docs/fullshape.md) |
| `validate_sky_conditions.py` | `HealpixSkyConditions` query parity, solid angle, timing vs `healpy` and UNIONS sky-map loaders | [`contracts`](../docs/tools/contracts.md), [`surveys`](../docs/tools/surveys.md) |
| `validate_magnification_response.py` | `magnification_response` and `noise_from_maps` against analytic noisy power-law closure and 5-bin `population` + `frostz` selection | [`selection`](../docs/tools/selection.md) |
| `validate_sersic_morphology.py` | `sersic_morphology` against C++ GalSim 2D rendered Sérsic profiles and HSM adaptive moments | [`population`](../docs/tools/population.md) |
| `validate_psf_chromatic.py` | PSF averaged over a spectrum (`psf.chromatic`) against GalSim's `ChromaticAtmosphere`, for stars and galaxies | [`psf`](../docs/tools/psf.md) |
| `validate_psf_screen_resolution.py` | `PhysicalPsfField` size and ellipticity scatter against the analytic von Kármán PSF as a function of screen pixel and `kcrit` | [`psf`](../docs/tools/psf.md) |
| `validate_psf_physical.py` | Size of `PhysicalPsfField` with a dome layer against the analytic von Kármán PSF, `exposure_ellipticity`, and DCR ellipticity | [`psf`](../docs/tools/psf.md) |
| `validate_coadd_psf.py` | `coadd_psf_stamps` against analytic Gaussian mixtures, a NumPy Lanczos-3 and unresampled GalSim profiles | [`images`](../docs/tools/images.md) |
| `calibrate_pixel_psf_sky_gate.py` | 32-exposure 40-CCD pixel-level MegaCam twin against UNIONS `v2.1.0-rc.2` reserve-star metrics and real PSFEx 3.21.1 | [pixel-level PSF loop](../docs/studies/pixel-psf-loop.md) |
| `run_pixel_crb_floor.py` | Exact single-star pixel Fisher vs HSM efficiency, 40-CCD spatial Wiener CRB, and multi-epoch $C_\ell^{BB}$ floors | [pixel-level PSF loop](../docs/studies/pixel-psf-loop.md) |
| `run_pixel_psf_loop_benchmark.py` | 16-exposure 10-arm candidate PSF benchmark on reserve stars and bluer galaxy positions/colours against exact ground truth | [pixel-level PSF loop](../docs/studies/pixel-psf-loop.md) |
| [`leakage_sims/`](leakage_sims/README.md) | UNIONS tiles with realistic PSF-model errors, drawn several times: galaxies turned by 90° and noise sign flipped, for PSF leakage, or one redshift slice sheared at a time, for blending across redshift | [`psf`](../docs/tools/psf.md) |
| `run_star_split_metacal_proof.py` | 16-survey multi-epoch star-split metacalibration proof of zero multiplicative shear bias $m$, 2-point fit-noise cancellation, and metacal transfer | [pixel-level PSF loop](../docs/studies/pixel-psf-loop.md) |
| `plot_pixel_psf_loop.py` | Generates the four figures for the pixel-level MegaCam PSF study | [pixel-level PSF loop](../docs/studies/pixel-psf-loop.md) |
| `validate_fast_jax.py` | Pixel/shape parity, paired REGAUSS shear response (analytic and image PSF), and CPU/GPU throughput of `render_batch(backend="fast_jax")` against untruncated C++ GalSim | [`images.fast_jax`](../docs/tools/fast_jax.md) |
| `validate_bias_closure.py`, `validate_bias_closure_halos.py` | PM and `jax_nbody_emulator` N-body lightcone closure of `hybrid_bias` against both Poisson-shell (`sample_halo_galaxies`) and real particle-found N-body halo (`populate_halos_hod`) HOD oracles | [hybrid bias closure](../docs/studies/bias-closure.md) |
| `validate_observe_real_pixels.py`, `plot_observe_real_pixels.py` | Real `SWarp` + `SExtractor` pixel-oracle validation on `tests/fixtures/one_tile`, multi-exposure dithered tile closure vs `observe.emulated`, and head-to-head comparison against `python` + `sep` | [`observe`](../docs/tools/observe.md) |
| `validate_field_coverage.py`, `plot_field_coverage.py` | 100-trial `nside = 32` field-level simulation-based coverage calibration of `recipes.shear` with MCLMC ($\Omega_m$, $\sigma_8$, $S_8$, and $\kappa$ map reconstruction) | [`inference`](../docs/tools/inference.md), [`recipes`](../docs/recipes.md) |
| `validate_subgrid.py`, `plot_subgrid.py`, `bench_nbody_gpu_gradients.py` | $512^3$ GPU validation of `nbody.emulator_shells`, `pm_shells`, and PGD against Takahashi et al. (2017) and HMcode-2020, plus forward and reverse-mode GPU memory benchmarks | [`nbody` beyond the mesh](../docs/tools/nbody-subgrid.md) |
| `validate_halos.py` | `halos.find_halos` HMF and linear halo bias validation on $512^3$ emulator and PM boxes against Tinker et al. (2008, 2010) | [`halos`](../docs/tools/halos.md) |
| `study_mm_foreground_bias.py`, `study_mm_foreground_bias_halos.py` | Millimeter foreground bias in CMB lensing × galaxies (CIB, tSZ, radio; plain and point-source-hardened TT QE; $Q(f,f)$ vs $2Q(T,f)$) on lognormal and real particle-found N-body halo lightcones | [millimeter foregrounds](../docs/studies/mm-foreground-bias.md) |
