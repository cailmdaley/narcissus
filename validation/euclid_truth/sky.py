"""The Euclid DR1 deep VIS tile, Q1's CFIS-r mosaic of the same sky, and the PSF of each at any place."""
from functools import cached_property
from pathlib import Path

from astropy.io import fits
from astropy.table import Table, hstack
from astropy.wcs import WCS
import numpy as np
import warnings
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", message=".*did not parse as fits unit.*")
DATA = Path.home() / "data/public/euclid"
VIS_DIR, CFIS_DIR = DATA / "dr1/MER/101834045", DATA / "q1/MER/102159192"
SCALE = 0.1  # arcsec per pixel of both mosaics


def one(folder, pattern):
    (path,) = folder.glob(pattern)
    return path


class Mosaic:
    """A mosaic in microjansky, its noise map, and the stamps of its PSF."""

    def __init__(self, folder, image, rms, psf, zero=None):
        hdu = fits.open(one(folder, image), memmap=True)[0]
        self.header, self.wcs = hdu.header, WCS(hdu.header)
        self.unit = 10 ** (-0.4 * ((zero or hdu.header["MAGZERO"]) - 23.9))
        self.image, self.rms_map = hdu.data, fits.open(one(folder, rms), memmap=True)[0].data
        self.psf_file = one(folder, psf)

    @cached_property
    def psfs(self):
        h = fits.open(self.psf_file, memmap=True)
        t = h[2].data
        return h[1].data, np.asarray(t["x_center"], float), np.asarray(t["y_center"], float), cKDTree(np.column_stack([t["x"], t["y"]])), h[1].header["STMPSIZE"], np.asarray(t["FWHM"])

    def pixel(self, ra, dec):
        """0-based."""
        return self.wcs.all_world2pix(ra, dec, 0)

    def psf(self, x, y):
        """The archive's PSF stamp nearest to 0-based ``x, y``, unit sum."""
        images, xc, yc, tree, side, _ = self.psfs
        i = tree.query([x + 1, y + 1])[1]
        cx, cy, half = round(xc[i]) - 1, round(yc[i]) - 1, side // 2
        p = np.asarray(images[cy - half : cy + half + 1, cx - half : cx + half + 1], float)
        return p / p.sum()

    def cut(self, x, y, side, data=None):
        """``side`` x ``side`` pixels centered on 0-based ``x, y`` itself: the nearest pixel, and the offset left over."""
        ix, iy, half = int(np.rint(x)), int(np.rint(y)), side // 2
        a = self.image if data is None else data
        if ix < half or iy < half or ix + half >= a.shape[1] or iy + half >= a.shape[0]:
            return None, None
        return np.asarray(a[iy - half : iy + half + 1, ix - half : ix + half + 1], float) * self.unit, (x - ix, y - iy)


def vis():
    return Mosaic(VIS_DIR, "*BGSUB-MOSAIC-VIS*", "*VIS-RMS*", "*CATALOG-PSF-VIS*")


def cfis():
    return Mosaic(CFIS_DIR, "*BGSUB-MOSAIC-CFIS-R*", "*CFIS-R-RMS*", "*CATALOG-PSF-CFIS-R*")


def catalog():
    c = Table.read(one(VIS_DIR, "*FINAL-CAT*"), hdu=1)
    m = Table.read(one(VIS_DIR, "*MORPH-CAT*"), hdu=1)
    assert (c["OBJECT_ID"] == m["OBJECT_ID"]).all()
    m.remove_column("OBJECT_ID")
    return hstack([c, m])
