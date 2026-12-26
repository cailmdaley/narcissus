"""The leftover of every object of a Euclid tile in the UNIONS r mosaic, after `narcissus.measure.leftover`. usage: leftover.py TILE OUT.fits"""
import argparse

from astropy.table import Table
import numpy as np

from euclid import ground_stars, magnitude, open_tile, vis_psf
from narcissus.measure.leftover import CUT, FIT, SCALE, GroundPSF, distort, leftovers, transform

KEEP = ("OBJECT_ID", "RIGHT_ASCENSION", "DECLINATION", "POINT_LIKE_PROB", "FLUX_DETECTION_TOTAL", "FLUX_VIS_PSF", "DEBLENDED_FLAG", "SEMIMAJOR_AXIS",
        "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_INDEX", "SERSIC_SERSIC_VIS_AXIS_RATIO", "SERSIC_ANGLE",
        "FLUX_G_EXT_HSC_TEMPLFIT", "FLUX_R_EXT_MEGACAM_TEMPLFIT", "FLUX_I_EXT_PANSTARRS_TEMPLFIT", "FLUX_Z_EXT_HSC_TEMPLFIT", "FLUX_Y_TEMPLFIT", "FLUX_H_TEMPLFIT")


class Shipped:
    """The archive's own PSF stamps of the ground-based mosaic."""

    def __init__(self, U):
        self.U = U

    def of(self, rows, xy):
        return np.array([transform(self.U.psf(*p)) for p in xy])


def sersic(c, vpsf, change):
    """Draws an object as Euclid's Sersic fit (a point if a star), through the VIS PSF and through the ground's PSF changed by ``change``."""
    import galsim

    gs = lambda p: galsim.InterpolatedImage(galsim.Image(np.asarray(p, float), scale=SCALE), x_interpolant="lanczos15", flux=1)

    def draw(row, o, upsf):
        if c["POINT_LIKE_PROB"][row] > 0.9:
            g = galsim.DeltaFunction(flux=float(c["FLUX_VIS_PSF"][row]))
        else:
            n, re, q, f = (float(c[k][row]) for k in ("SERSIC_SERSIC_VIS_INDEX", "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_AXIS_RATIO", "FLUX_VIS_SERSIC"))
            if not (0.31 < n < 5.4 and 0.05 < re < 3 and q > 0.05 and f > 0):
                return None
            g = galsim.Sersic(n=n, half_light_radius=re * np.sqrt(q), flux=f).shear(q=q, beta=(float(c["SERSIC_ANGLE"][row]) + 90) * galsim.degrees)
        at = lambda p, side: galsim.Convolve(g, gs(p)).drawImage(nx=side, ny=side, scale=SCALE, offset=o, method="no_pixel", dtype=float).array
        return at(vpsf, CUT), at(distort(upsf[None], *(change(row) if callable(change) else change))[0], FIT)

    return draw


def run(tile, limit=24.5, order=2, wrong=None, known=None, most=None, shipped=False, seed=1, band="CFIS-R", vis_half=None):
    """``wrong`` = (g1, g2, dT) spoils the PSF model that predicts. ``known`` replaces both images by Sersic fits on real empty sky, with the
    UNIONS image drawn through a PSF that differs from the model by ``known`` (a triple, or a function of the row): the psf fit should return it."""
    V, U, c = open_tile(tile, band)
    mag = np.where(np.array(c["SPURIOUS_FLAG"]) == 0, magnitude(c["FLUX_DETECTION_TOTAL"]), np.nan)
    vpsf, model = vis_psf(V, c, vis_half), ground_stars(U, c, order)
    print(tile, len(model.row), "UNIONS PSF stars", flush=True)
    psfs = Shipped(U) if shipped else GroundPSF(model, wrong)
    out, noise = leftovers(V.cut, U.cut, len(V.image), U.pixel(c), mag, vpsf, psfs, limit, most, None if known is None else sersic(c, vpsf, known), seed)
    print("sky rms per pixel: UNIONS %.4f, VIS %.4f uJy" % (noise["ground"], noise["sharp"]), flush=True)
    t = Table(out)
    for k in KEEP:
        if k in c.colnames:
            t[k] = np.asarray(c[k])[t["row"]]
    t["psf_star"] = np.isin(t["row"], model.row)
    t.meta.update(TILE=str(tile), SKYU=noise["ground"], SKYV=noise["sharp"])
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tile"), a.add_argument("out")
    a.add_argument("--limit", type=float, default=24.5), a.add_argument("--order", type=int, default=2), a.add_argument("--most", type=int)
    a.add_argument("--wrong", type=float, nargs=3), a.add_argument("--known", type=float, nargs=3), a.add_argument("--shipped", action="store_true"), a.add_argument("--band", default="CFIS-R")
    a.add_argument("--vis-half", type=int, choices=(0, 1))
    a = a.parse_args()
    run(a.tile, a.limit, a.order, a.wrong, a.known, a.most, a.shipped, band=a.band, vis_half=a.vis_half).write(a.out, overwrite=True)
