"""Five-band UNIONS forward-modeling pipeline: truth, bright stars, r exposures, coadds, and HSC PSFs.

Clean library entry points for the five-band UNIONS image-simulation forward model:

- `truth`: SKiLLS galaxies with deep COSMOS2020+CANDELS counts, five-band COSMOS2020 colors,
  Milky Way dust, bulge-plus-disk morphology, TRILEGAL stars with colors, and shear/slice/turn arms.
- `bright_stars`: offline-first Gaia DR3 / TRILEGAL bright stars (`r = 7-17.5`) and per-exposure
  wing/halo parameters.
- `draw_r`: batched JAX MegaCam `r` single-exposure rendering with chromatic PSF (`g_psf` dilution),
  smooth PSF wings, delivered CFIS exposures with cosmic rays and `1/rms^2` weights, and SWarp coadds.
- `draw_coadd`: `u, g, i, z` coadds with donor PSF (`StackedPsf` / `HscPsf` with `entry_weight`),
  `lanczos=False` batched JAX rendering, donor correlated noise, photon noise, steepness weights,
  and bright-star wings.
- `hsc_psf`: rotated donor HSC `CoaddPsf` archive attachment for Subaru `g` and `z` coadds.
- `pipeline`: `draw_five_band_block` and `write_constant_dust_map` composing all stages for one block.
"""

from ..._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["truth", "bright_stars", "draw_r", "draw_coadd", "hsc_psf", "pipeline"],
    {
        "truth": [
            "ARMS",
            "COLOR_MORPH_RHO",
            "COLOR_R_EDGES",
            "COLOR_Z_EDGES",
            "DEFAULT_COUNTS_NAMES",
            "DUST_BANDS",
            "MAUNAKEA_AIR",
            "N_SLICES",
            "R_ANCHOR",
            "R_MAX",
            "SHEAR",
            "SLICES",
            "build_truth",
            "like_deep_colors",
            "like_deep_counts",
            "milky_way_dust",
            "near_exposures",
            "quarter_turns",
            "read_skills",
            "resolve_counts_path",
            "sample_stars",
            "shears",
            "slices",
            "tangent_plane",
        ],
        "bright_stars": [
            "BORDER",
            "BRIGHTEST",
            "FAINTEST",
            "build_bright_stars",
            "default_gaia_paths",
            "load_block_stars",
            "psf_wing",
        ],
        "draw_r": [
            "BRIGHT_MARGIN",
            "FAINT_LIGHT",
            "STAR_MAG",
            "STAR_RADIUS",
            "arms_of",
            "chip_header",
            "displaced_wcs",
            "draw_r_band",
            "exposure_psf",
            "exposure_sky",
            "load_held_out_stars",
            "on_chip",
            "should_apply_chromatic",
            "swarp_command",
            "tile_header",
            "zoom",
        ],
        "draw_coadd": [
            "CELL",
            "HSC",
            "MARGIN",
            "N",
            "PATCH",
            "SATURATION",
            "SKY_I",
            "WING_JOIN",
            "WING_REACH",
            "HscPsf",
            "StackedPsf",
            "bright_star_magnitudes",
            "correlated_noise",
            "draw_coadd_bands",
            "draw_light",
            "galaxies_of",
            "galaxy_magnitudes",
            "pixel_correlation",
            "read_donor",
            "star_magnitudes",
            "star_wing",
            "steepness",
            "write_coadd",
        ],
        "hsc_psf": [
            "PIXELS",
            "attach_hsc_psf",
            "attach_hsc_psf_in_place",
            "axes",
            "premultiply_ap12",
            "rotated",
        ],
        "pipeline": [
            "POSITION_ERRORS",
            "draw_five_band_block",
            "write_constant_dust_map",
        ],
    },
)
