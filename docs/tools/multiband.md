# `images.multiband`: 6-band UNIONS GPU forward model and ShapePipe FITS export

`narcissus.images.sampling` and `narcissus.images.multiband` sample and render 6-band UNIONS (`u, g, r, i, z, z2`) pixel tiles on the shared `0.1857″/px` TAN grid, and export standard TAN-WCS FITS science, weight, and PSF products ready for real ShapePipe (`v2.1.0-rc.2` SExtractor, `ngmix_jax`, Tractor, and `frostz`) or `narcissus.measure.sextractor`.
The renderer runs on synthetic blended skies (`BackgroundMode.SYNTHETIC`) and on matched-PSF real-sky 6-band Balrog injections (`BackgroundMode.REAL`).

## Usage

```python
from narcissus.images.multiband import (
    default_unions_band_conditions,
    export_multiband_tile_fits,
    render_multiband_tile,
)
from narcissus.images.sampling import make_multiband_paired_arms, sample_multiband_tile

cat = sample_multiband_tile(tile_id="187.257", nx=2048, ny=2048, seed=42)
cond = default_unions_band_conditions(tile_id="187.257", seeing_r=0.68)
arms = make_multiband_paired_arms(cat, dg=0.02, include_rot90=True)

for arm_name, arm_cat in arms.items():
    tile = render_multiband_tile(arm_cat, cond, arm_name=arm_name)
    exported = export_multiband_tile_fits(tile, f"tiles/{arm_name}")
    # Pass exported.coadds["r"] and exported.psf_paths["r"] directly to real ShapePipe
```

For real-sky 6-band Balrog, call `load_real_unions_6band_patch(tile_dir, "187.257")` to extract matched empirical PSFs across all six bands from the tile's `r`-band stellar locus, then call `inject_real_sky_balrog_6band(cat, real_bg)` to inject sources with `NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND`.

## Method

- **6-band population (`images.sampling`)**: Pure-NumPy Blanton & Roweis (2007) blue and red galaxy populations with bulge-plus-disc color gradients, Pickles main-sequence stars, close-pair spatial clustering, faint undetected `r ∈ [24.5, 27.5]` background galaxies, PhotoPipe extinction ratios, and exact photon-weighted MegaCam `r.MP9602` chromatic moments `(b_ln_true, v_dcr_true)` at `644.20 nm`.
- **GPU multiband renderer (`images.multiband`)**: Signed FFTLog 2D Hankel Sérsic lookup table (`n ∈ [0.3, 6.2]`, Catmull-Rom interpolation), exact Fourier Lie-derivative chromatic PSF shifts (12-parameter WFC + Maunakea DCR), bounds-safe `scatter_add_to_frame` with exact even/odd centering (`stamp_origin_and_offset`), correlated Lanczos-3 sky noise, Galactic cirrus, and flat/ramp stray-light pedestals with `i`-band scattered-light spikes.
- **ShapePipe handoff (`export_multiband_tile_fits`)**: Writes per-band TAN-WCS FITS science, weight, and unit-sum PSF stamps (`PHOTZP` / `MAGZP`, `TILE_ID`, `BAND`, `ARM`, `SKY_RMS`) wrapped in `CoaddSet` records so measurement runs directly through real ShapePipe rather than a reimplemented measurement pipeline.

## Validation

Verified on NVIDIA H100 GPUs against untruncated C++ GalSim (`folding_threshold = 1e-4`, `maximum_fft_size = 32768`):

- **Sérsic FFTLog parity (`tests/test_multiband.py`)**: `< 3.3 × 10⁻⁶` shear and `< 1.8 × 10⁻⁶` flux parity across `n ∈ [0.3, 6.2]`, `< 10⁻⁸` autodiff vs central finite differences across all seven profile parameters, and `7.92M stamps/s` on H100.

Reproduce the unit and GalSim-parity checks with `pytest tests/test_multiband.py`.

## Limitations

- **Single-tile empirical PSF**: `load_real_unions_6band_patch` stacks stars across each `2048 × 2048` patch into a spatially constant patch PSF rather than fitting a spatially varying PSFEx polynomial across the full `10,000 × 10,000` tile; spatial PSF-fit noise is injected via `psf_fit_noise_var`.
- **Crowding and noise defaults**: `sample_multiband_tile` defaults to `cluster_pair_fraction=0.22` (higher close-pair fraction than UNIONS data) and `MultibandTileConditions` defaults to `correlated_noise_rho=0.15`; set these explicitly when matching UNIONS sky density or white-noise ShapePipe benchmarks.
