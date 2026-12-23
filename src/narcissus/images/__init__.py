"""Images: from a truth catalogue and observing conditions to survey pixels.

- `psf`: point-spread-function models and physical PSF simulation.
- `sampling`: paired truth catalogues of sources to inject into a tile.
- `multiband_sampling`: 6-band UNIONS Blanton-Roweis/Pickles population and chromatic truth sampler.
- `rendering`: galaxy and star stamps, with GalSim, the differentiable JAX-GalSim, or
  batched Sersic stamps on a fixed FFT grid (`fast_jax`).
- `multiband`: how the PSF changes with color, and the PSF of a tile's six bands from its stars.
- `pairing`: further draws of a sky: turned by 90 degrees or with flipped noise, to cancel shape and pixel noise, or with some galaxies sheared.
- `chip`: point sources and Sérsic galaxies added to one chip in batches, each with the PSF of its own position.
- `bright_stars`: a star's light beyond its PSF's core (halo, spikes, reflection) and the charge that bleeds from it.
- `injection`: sources added to single exposures, with GalSim or `chip`.
- `coaddition`: injected exposures coadded with SWarp.
- `delivered`: a noise-free chip turned into one as CFHT delivers it: sky, noise, cosmic rays, saturation.

The functions of `rendering`, `injection` and `coaddition` are also available from the package itself.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["psf", "sampling", "multiband_sampling", "rendering", "multiband", "pairing", "chip", "bright_stars", "injection", "coaddition", "delivered"],
    {
        "rendering": [
            "JAX_SUPPORTED_PROFILES",
            "JAX_SUPPORTED_PSFS",
            "FAST_JAX_SERSIC_N",
            "GalaxyParams",
            "PsfSpec",
            "get_backend_module",
            "render_batch",
            "render_stamp",
        ],
        "pairing": ["friends_of_friends", "noise_sign", "quarter_turn", "shear_in_groups"],
        "chip": ["ChipDrawer", "stamp_index"],
        "bright_stars": ["add_stars", "bleed", "star_light"],
        "injection": [
            "DEFAULT_FOLDING_THRESHOLD",
            "DEFAULT_MAX_FFT_SIZE",
            "DEFAULT_STAMP_MAX",
            "ImageSet",
            "InjectedExposure",
            "default_gsparams",
            "inject",
            "inject_arms",
        ],
        "coaddition": ["CoaddSet", "coadd", "coadd_psf_stamps"],
        "delivered": ["as_delivered", "cosmic_rays", "pixel_noise", "sky_level"],
    },
)
