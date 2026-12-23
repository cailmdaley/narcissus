"""Sky-level survey conditions: property maps, foreground templates, footprint geometry and a synthetic survey.

- `coverage`: survey-property maps (exposure count and time, seeing, airmass,
  sky brightness, point-source depth) accumulated from per-CCD exposure rows.
- `foregrounds`: Galactic extinction, HI and stellar-density templates, and
  per-band extinction coefficients.
- `geometry`: tile and CCD polygons, bright-star masks, uniform randoms.
- `synthetic`: a dithered synthetic survey with weather, producing an
  `ExposureTable`.

Maps are sparse NEST HEALPix pixel sets with aligned value arrays;
`to_healpix` and `to_healsparse` convert them.
"""

from .coverage import (
    Coverage,
    ccd_corners,
    ccd_coverage,
    ccd_coverage_by_region,
    coverage_max,
    coverage_mean,
    coverage_min,
    coverage_sum,
    depth_mag,
    flux_ivar,
    property_maps,
    to_healpix,
    to_healsparse,
)
from .foregrounds import (
    extinction_coefficient,
    fitzpatrick99,
    gaia_star_density,
    pixel_average,
    read_healpix_template,
    sfd_ebv,
    star_density,
)
from .geometry import (
    bright_star_mask,
    in_pixels,
    tangent_plane_to_sky,
    tile_corners,
    uniform_randoms,
)
from .synthetic import (
    Camera,
    SyntheticSurvey,
    Weather,
    camera_grid,
    dither_pointings,
    observe,
    project_camera,
)

__all__ = [
    "Camera",
    "Coverage",
    "SyntheticSurvey",
    "Weather",
    "bright_star_mask",
    "camera_grid",
    "ccd_corners",
    "ccd_coverage",
    "ccd_coverage_by_region",
    "coverage_max",
    "coverage_mean",
    "coverage_min",
    "coverage_sum",
    "depth_mag",
    "dither_pointings",
    "extinction_coefficient",
    "fitzpatrick99",
    "flux_ivar",
    "gaia_star_density",
    "in_pixels",
    "observe",
    "pixel_average",
    "project_camera",
    "property_maps",
    "read_healpix_template",
    "sfd_ebv",
    "star_density",
    "tangent_plane_to_sky",
    "tile_corners",
    "to_healpix",
    "to_healsparse",
    "uniform_randoms",
]
