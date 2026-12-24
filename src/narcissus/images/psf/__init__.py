"""True point-spread functions for simulations, from physics or from the survey's own PSF models.

- `physical`: a ground-based PSF from phase screens, telescope optics, wavelength, refraction, chip
  heights and guiding jitter (`PhysicalPsfField`), and its star moments split by cause
  (`simulate_star_moments`).
- `drawn_star_moments`: those star moments under drawn UNIONS-like conditions (`draw_star_moments`).
- `pixel_sim`: noisy star stamps of a 40-chip MegaCam exposure whose PSF is known at every position
  and color (`simulate_pixel_exposure`), and the score of a fitted PSF model against that truth
  (`score_pixel_model_on_exposure`).
- `chromatic`: the PSF averaged over an object's spectrum.
- `focal_plane`: chip pixels to focal-plane positions (`FocalPlaneLayout`).
- `residual_draw`: random draws of a chip-wise PSF model's error over an exposure, conditional on
  its held-out stars (`draw_residual_grids`).
- `star_residuals`: grids of such errors, and the pattern common to all exposures.
- `wings`: a fitted model's images with the same core and noiseless wings (`smooth_wings`).

ShapePipe fits PSF models to stars; `survey.surveys.unions_conditions.PsfExField` evaluates its PSFEx
models. The names of each module are also available from the package itself.
"""

from ..._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    [
        "physical",
        "drawn_star_moments",
        "pixel_sim",
        "chromatic",
        "focal_plane",
        "residual_draw",
        "star_residuals",
        "wings",
    ],
    {
        "physical": [
            "DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2",
            "DEFAULT_JITTER_SIGMA_ANISO_ARCSEC",
            "DEFAULT_JITTER_SIGMA_ISO_ARCSEC",
            "AtmosphereConfig",
            "AtmosphereLayer",
            "ChromaticConfig",
            "DriftConfig",
            "FreshSpatialConfig",
            "JitterKernel",
            "OpticsConfig",
            "PhysicalPsfConfig",
            "PhysicalPsfField",
            "SiteConfig",
            "StarContaminationConfig",
            "binary_moments_from_latents",
            "brighter_fatter_moments",
            "bufton_wind",
            "build_atmosphere_layers",
            "ccd_pathologies_from_latents",
            "chip_flatness_delta_t",
            "chip_flatness_from_latents",
            "chromatic_size_factor",
            "cn2_from_seeing",
            "draw_psf_latents",
            "enu_sky_basis",
            "fresh_spatial_from_latents",
            "instrument_drift_from_latents",
            "jitter_from_latents",
            "megacam_layout",
            "noll_zernikes",
            "powerlaw_lam_eff",
            "project_enu_to_sky",
            "r0_from_cn2",
            "sed_beta_from_gi",
            "simulate_star_moments",
            "unweighted_moments",
            "zenith_direction_sky",
        ],
        "drawn_star_moments": ["draw_star_moments"],
        "pixel_sim": [
            "PixelExposure",
            "PixelPsfSimConfig",
            "WingAndFourthMomentConfig",
            "is_megacam_top_ccd",
            "measure_higher_moments_batch",
            "megacam_40_layout",
            "noll_zernikes_extended",
            "pupil_optical_otf",
            "score_pixel_model_on_exposure",
            "simulate_pixel_exposure",
        ],
        "chromatic": [
            "ChromaticPsfMoments",
            "MEGACAM_CHROMATIC_PARAMS",
            "MEGACAM_LAM_REF_NM",
            "MEGACAM_MEAN_STAR_BLN",
            "MEGACAM_MEAN_STAR_VDCR",
            "MegacamChromaticParams",
            "chip_psf_trace_arcsec2",
            "chromatic_psf_moments",
            "exposure_observing_geometry",
            "load_bandpass",
            "megacam_chromatic_distortion",
            "sed_photon_weights",
            "sed_weighted_psf",
            "star_bp_rp_from_bln",
            "star_spectral_moments",
        ],
        "focal_plane": ["FocalPlaneLayout"],
        "residual_draw": ["ResidualPrior", "draw_residual_grids", "fit_residual_prior", "residual_pairs"],
        "star_residuals": ["interp_grid", "static_residual_grids"],
        "wings": ["smooth_wings"],
    },
)
