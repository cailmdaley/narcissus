"""UNIONS tiles: their size and centres, and the galaxy shapes that can be drawn."""

import numpy as np

# Axis-ratio and Sersic-index clipping matching GalSim / MultiBand_ImSim bounds.
Q_MIN = 0.05
Q_MAX = 1.0
SERSIC_N_MIN = 0.3
SERSIC_N_MAX = 6.2

TILE_SIZE_DEG = 10_000 * 0.187 / 3600.0
"""Side of a CFIS coadd tile (10,000 pixels of 0.187 arcsec), degrees; tiles overlap slightly."""


def tile_centers(tile_ids: list[str] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres of CFIS tiles named `"xxx.yyy"`: `dec = yyy / 2 - 90`, `ra = xxx / (2 cos dec)` (degrees).

    The naming of ShapePipe's `get_tile_coord_from_nixy`; pair with
    `narcissus.survey.skymaps.tile_corners(ra, dec, size=TILE_SIZE_DEG)` for footprints.
    """
    parts = np.array([str(t).split(".") for t in tile_ids], dtype=np.int64).reshape(-1, 2)
    dec = parts[:, 1] / 2.0 - 90.0
    ra = parts[:, 0] / 2.0 / np.cos(np.radians(dec))
    return ra, dec
