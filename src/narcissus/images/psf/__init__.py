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
models. What you call to simulate a PSF is also available from the package itself; the parts it is
built from are in the modules.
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
            "AtmosphereConfig",
            "ChromaticConfig",
            "DriftConfig",
            "FreshSpatialConfig",
            "JitterKernel",
            "OpticsConfig",
            "PhysicalPsfConfig",
            "PhysicalPsfField",
            "SiteConfig",
            "StarContaminationConfig",
            "cn2_from_seeing",
            "megacam_layout",
            "r0_from_cn2",
            "simulate_star_moments",
            "unweighted_moments",
        ],
        "drawn_star_moments": ["draw_star_moments"],
        "pixel_sim": [
            "PixelExposure",
            "PixelPsfSimConfig",
            "WingAndFourthMomentConfig",
            "score_pixel_model_on_exposure",
            "simulate_pixel_exposure",
        ],
        "chromatic": [
            "chip_psf_moments",
            "chromatic_psf_moments",
            "load_bandpass",
            "megacam_chromatic_distortion",
            "sed_photon_weights",
            "sed_weighted_psf",
            "star_bp_rp_from_bln",
            "star_spectral_moments",
            "subaru_growth",
            "subaru_star_moments",
        ],
        "focal_plane": ["FocalPlaneLayout"],
        "residual_draw": ["ResidualPrior", "draw_residual_grids", "fit_residual_prior", "residual_pairs"],
        "star_residuals": ["interp_grid", "static_residual_grids"],
        "wings": ["smooth_wings"],
    },
)
