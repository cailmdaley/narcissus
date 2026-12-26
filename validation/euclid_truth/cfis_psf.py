"""A PSF for the CFIS mosaic from its own stars, and how well each order of its polynomial predicts stars it never saw.

The PSF stamps that Euclid ships for this mosaic are 7% larger in area than its stars and don't follow their shapes.
"""
import numpy as np

from narcissus.measure import star_psf
from star_stack import bright_stars


def StarPSF(C, c, order=2):
    xy = np.column_stack(C.pixel(c["RIGHT_ASCENSION"], c["DECLINATION"]))
    return star_psf.StarPSF(C.cut, xy, star_psf.isolated(xy, bright_stars(c, 18.0, 21.0), np.array(c["FLUX_VIS_PSF"]), np.array(c["FLUX_DETECTION_TOTAL"]), 45), order)


if __name__ == "__main__":
    import galsim

    from sky import catalog, cfis

    C, c = cfis(), catalog()
    moments = lambda s: galsim.hsm.FindAdaptiveMom(galsim.Image(s, scale=0.1))
    measure = lambda s: (lambda m: (m.moments_sigma**2, m.observed_shape.g1, m.observed_shape.g2))(moments(s))
    for order in range(4):
        P = StarPSF(C, c, order)
        star = np.array([measure(s) for s in P.stamps])
        own = np.array([measure(P.of(i, x)) for i, x in zip(P.row, P.xy)])
        ship = np.array([measure(C.psf(*x)) for x in P.xy])
        line = lambda m: "dT/T %+.4f sd %.3f   dg1 %+.4f sd %.4f r %.2f   dg2 %+.4f sd %.4f r %.2f" % (
            np.mean(star[:, 0] / m[:, 0] - 1), np.std(star[:, 0] / m[:, 0] - 1), np.mean(star[:, 1] - m[:, 1]), np.std(star[:, 1] - m[:, 1]), np.corrcoef(star[:, 1], m[:, 1])[0, 1],
            np.mean(star[:, 2] - m[:, 2]), np.std(star[:, 2] - m[:, 2]), np.corrcoef(star[:, 2], m[:, 2])[0, 1])
        print("order", order, len(P.row), "stars, held out:", line(own))
    print("shipped stamps:             ", line(ship))
