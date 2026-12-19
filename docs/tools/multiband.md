# `images.multiband` & `observe.shapepipe_oracle`: 6-band UNIONS forward model and 5-stage pixel oracle

`narcissus.images.multiband` and `narcissus.observe.shapepipe_oracle` render 6-band UNIONS (`u, g, r, i, z, z2`) pixel tiles on the shared `0.1857″/px` TAN grid and measure them with a self-contained GPU JAX pixel oracle matching `interface-contract` v1.
Every module runs end-to-end on synthetic blended skies (`bg="synthetic"`) and on matched-PSF real-sky 6-band Balrog injections (`bg="real"`), with explicit continuous knobs for all six UNIONS systematic and mitigation pairs.

## Usage

```python
from narcissus.images.multiband import default_unions_band_conditions
from narcissus.images.sampling import sample_multiband_tile
from narcissus.observe import pixels
from narcissus.observe.shapepipe_oracle import SelfContainedConfig

cat = sample_multiband_tile(tile_id="187.257", nx=2048, ny=2048, seed=42)
cond = default_unions_band_conditions(tile_id="187.257", seeing_r=0.68)
cfg = SelfContainedConfig(
    detection_mode="option_a",
    counter_psf_strength=0.60,
    mit_chromatic_psf=1.0,
    mit_fixnoise=1.0,
)
out = pixels.observe(
    cat,
    {"measure": "shapepipe_5stage", "multiband": cond, "oracle_config": cfg},
    seed=42,
)
```

For real-sky 6-band Balrog, call `load_real_unions_6band_patch(tile_dir, "187.257")` to extract matched empirical PSFs across all six bands from the tile's `r`-band stellar locus, then call `inject_real_sky_balrog_6band(cat, real_bg)` to inject sources with `NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND`.

## Method

- **6-band population (`images.sampling`)**: Pure-NumPy Blanton & Roweis (2007) blue and red galaxy populations with bulge-plus-disc colour gradients, Pickles main-sequence stars, close-pair spatial clustering, faint undetected `r ∈ [24.5, 27.5]` background galaxies, PhotoPipe extinction ratios, and exact photon-weighted MegaCam `r.MP9602` chromatic moments `(b_ln_true, v_dcr_true)` at `644.20 nm`.
- **GPU multiband renderer (`images.multiband`)**: Signed FFTLog 2D Hankel Sérsic lookup table (`n ∈ [0.3, 6.2]`, Catmull-Rom interpolation), exact Fourier Lie-derivative chromatic PSF shifts (12-parameter WFC + Maunakea DCR), bounds-safe `scatter_add_to_frame` with exact even/odd centering (`stamp_origin_and_offset`), correlated Lanczos-3 sky noise, Galactic cirrus, and flat/ramp stray-light pedestals with `i`-band scattered-light spikes.
- **5-stage pixel oracle (`observe.shapepipe_oracle`)**:
  1. **Stage 2**: Option A counter-stretched segmentation (`counter_psf_strength ∈ [0, 1]`, default `0.60` at `FWHM = 3.0 px`) with correlated-noise-calibrated `4.0σ` PSF-matched gating (`PSF_DET ∈ {1..4}`, `OBJECT_ID = 10¹² + TILE_ID × 10⁶ + NUMBER`, `BLEND_ID`, `N_BLEND`, `MASK_NATIVE`, `STAR_FLAG`), plus an isotropic `sep` baseline mode.
  2. **Stage 3**: GPU-batched Kaufman variable-projection 6-band JAX Tractor forced photometry with joint neighbour deblending, fixed-shape `FLUXERR_b`, Schur-complement `FLUXERR_TOT_b`, pixel-PSF-homogenized `FLUX_GAAP_b`, `RCHISQ_b`, `FRACFLUX_b`, `SKYSIG_b`, and optional `SKYSIG`-gated local sky refit (`mit_tractor_sky`).
  3. **Stage 4**: Cached 72-template GPU JAX `frostz` photo-`z` and exact joint-posterior-averaged `(B_LN, V_DCR)` through `r.MP9602`, alongside baseline GAaP-only photo-`z`.
  4. **Stage 5**: GalSim/ngmix-parity 5-view Metacalibration (`nosym`, `FusionFilter`, or `fixnoise` via `mit_fixnoise`) with UberSeg weighting, tile-grid CRN Metacal noise, Stage-4 chromatic PSF shifts (`mit_chromatic_psf`), finite-star PSF-fit noise (`mit_star_split`), optional homogenized reconvolution PSF (`mit_homog_psf`), and active-lane analytical-Jacobian Gaussian LM emitting both `s2n` (matched-filter `NGMIX_SNR`) and `snr_flux_err` (`FLUX / FLUX_ERR`), `niter`, `e_score`, and `w_score`.

## Validation

Verified on NVIDIA H100 GPUs against untruncated C++ GalSim (`folding_threshold = 1e-4`, `maximum_fft_size = 32768`) and staged real 6-band UNIONS tile `187.257`:

- **Sérsic FFTLog parity (`tests/test_multiband_oracle.py`)**: `< 3.3 × 10⁻⁶` shear and `< 1.8 × 10⁻⁶` flux parity across `n ∈ [0.3, 6.2]`, `< 10⁻⁸` autodiff vs central finite differences across all seven profile parameters, and `7.92M stamps/s` on H100.
- **Noiseless Stage 5 shear closure**: `m₁ = +0.37 × 10⁻³`, `m₂ = +0.36 × 10⁻³` on isolated Sérsic stamps (`|de/2δg − R₁₁| ~ 6 × 10⁻⁵` on isolated full-tile bulge+disc galaxies).
- **Throughput**: `5.5–8.6 s` per `2048 × 2048` 6-band tile across all 10 paired arms (`noshear, 1p, 1m, 2p, 2m` × `rot0, rot90`) on one H100 (`~7.5 s/tile` steady single-process with 12 Stage-2 CPU workers; `~5.5 s/tile` aggregate with 2 shards sharing one H100 and 16 CPU cores; `~2.3 GB` VRAM).
  Real-sky 6-band Balrog injection runs at `0.085 s/arm` on H100.
  CPU-only execution (`JAX_PLATFORMS=cpu`) runs at `127–255 s/tile` on 32 EPYC 9654 cores (`~4,500 core-s/tile`, dominated by Stage 5 float64 LM fitting).
- **Real-sky `187.257` 6-band Balrog (`5,470` paired rows across 5 patches)**: `F_r / F_true = 1.0085`, matched-PSF `m_iso = −28.9 ± 18.5 × 10⁻³` (all WL), `−301.9 ± 76.6 × 10⁻³` (`r_near < 1.5″`), and `−140.7 ± 38.7 × 10⁻³` (faint compact `r ≥ 23, hlr < 0.3″`), shifting to `−136.7 ± 12.1 × 10⁻³` under a `+8%` `dT/T` PSF mismatch.

Reproduce with `pytest tests/test_multiband_oracle.py` and `python -u validation/validate_multiband_oracle.py --mode pilot` (or `--mode full`, `--mode real_balrog`, `--mode science_ab`) inside a GPU Slurm allocation.

## Throughput and Execution

The 6-band renderer stays device-resident in JAX (`_render_band_noiseless_jax`) with power-of-two object chunking and cached tile-grid CRN noise planes shared with Stage 5.
In multi-tile runs, `stream_paired_arms_oracle` pipelines tiles one deep: it renders tile `t + 1` on GPU and dispatches its 10 Stage 2 (`sep`) detections to a `spawn` CPU worker pool while the GPU executes Stages 3–5 for tile `t`.

- **`--workers N`**: Size the Stage 2 `sep` CPU process pool (use `10–12` workers for a single GPU process, or `6` workers per shard when running 2 shards on 16 cores).
- **`--shard i/K`**: Partition the tile list into `K` disjoint shards (`0 <= i < K`) to run multiple processes concurrently on one GPU; manifest updates use a file lock.
- **`JAX_COMPILATION_CACHE_DIR=/path/to/cache`**: Persist compiled XLA kernels across fresh Python processes so cold-start compilation drops from `~30–40 s` to a few seconds (also cuts Pillar 5 emulator refits from `43.7 s` to `6.4 s`).
- **Benchmarking**: Run `python -u validation/bench_oracle_e2e.py` to profile per-stage wall times, CPU core-seconds, host RSS, and peak GPU VRAM on a synthetic tile.

## Limitations

- **Single-tile empirical PSF**: `load_real_unions_6band_patch` stacks stars across each `2048 × 2048` patch into a spatially constant patch PSF rather than fitting a spatially varying PSFEx polynomial across the full `10,000 × 10,000` tile; spatial PSF-fit noise is injected via `psf_fit_noise_var`.
- **Fixed neighbour shapes in Stage 3**: Tractor optimizes the target's 4-parameter shared Sérsic shape jointly with linear per-band fluxes for up to 6 neighbours whose own shapes remain fixed to their Stage-2 exponential initializations.
- **Optical-only high-`z` degeneracy**: UNIONS `u, g, r, i, z, z2` lacks near-infrared bands, so blue galaxies above `z ≈ 1.25` exhibit intrinsic optical colour degeneracy with low-redshift templates in `frostz`.
