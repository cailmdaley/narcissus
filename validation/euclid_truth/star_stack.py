"""The VIS PSF with its wings: the archive's stamps end at 1.05" and leave out 3% of a star's light."""
import numpy as np

from narcissus.measure.star_psf import isolated, stack_stars


def bright_stars(c, lo, hi):
    mag = 23.9 - 2.5 * np.log10(np.maximum(np.array(c["FLUX_VIS_PSF"]), 1e-9))
    return np.flatnonzero((np.array(c["POINT_LIKE_PROB"]) > 0.9) & (mag > lo) & (mag < hi) & (np.array(c["SPURIOUS_FLAG"]) == 0))


def vis_psf_stack(V, c):
    xy = np.column_stack(V.pixel(c["RIGHT_ASCENSION"], c["DECLINATION"]))
    p, n = stack_stars(V.cut, xy, isolated(xy, bright_stars(c, 18.7, 21.0), np.array(c["FLUX_VIS_PSF"]), np.array(c["FLUX_DETECTION_TOTAL"]), 60))
    print(n, "stars in the VIS PSF")
    return p
