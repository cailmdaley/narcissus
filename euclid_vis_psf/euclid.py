"""One tile of Euclid's public archive: the VIS mosaic, a ground-based mosaic on the same pixels, and the catalog."""
from functools import cached_property
from pathlib import Path
import os
import warnings

from astropy.io import fits
from astropy.table import Table, hstack
from astropy.wcs import WCS
import numpy as np
from scipy.spatial import cKDTree

from star_psf import StarPSF, isolated, stack_stars

warnings.filterwarnings("ignore", message=".*did not parse as fits unit.*")
DATA = Path(os.environ.get("EUCLID_TILES", str(Path.home() / "data/public/euclid/dr1/MER")))


class Stamps:
    """The archive's own PSF stamps of a mosaic."""

    def __init__(self, path):
        h = fits.open(path, memmap=True)
        t = h[2].data
        self.images, self.side, self.tree = h[1].data, h[1].header["STMPSIZE"], cKDTree(np.column_stack([t["x"], t["y"]]))
        self.x, self.y = np.asarray(t["x_center"], float), np.asarray(t["y_center"], float)

    def psf(self, x, y):
        """The stamp nearest to this 0-based place, unit sum."""
        i = self.tree.query([x + 1, y + 1])[1]
        cx, cy, h = round(self.x[i]) - 1, round(self.y[i]) - 1, self.side // 2
        p = np.asarray(self.images[cy - h : cy + h + 1, cx - h : cx + h + 1], float)
        return p / p.sum()


class Mosaic:
    """A mosaic in microjansky."""

    def __init__(self, folder, image, psf):
        hdu = fits.open(one(folder, image), memmap=True)[0]
        self.wcs, self.image, self.folder, self.pattern = WCS(hdu.header), hdu.data, folder, psf
        self.unit = 10 ** (-0.4 * (hdu.header["MAGZERO"] - 23.9))

    def pixel(self, c):
        """0-based places of the catalog's objects."""
        return np.column_stack(self.wcs.all_world2pix(np.array(c["RIGHT_ASCENSION"]), np.array(c["DECLINATION"]), 0))

    def cut(self, x, y, side):
        ix, iy, h = int(np.rint(x)), int(np.rint(y)), side // 2
        if ix < h or iy < h or ix + h >= self.image.shape[1] or iy + h >= self.image.shape[0]:
            return None, None
        return np.asarray(self.image[iy - h : iy + h + 1, ix - h : ix + h + 1], float) * self.unit, (x - ix, y - iy)

    @cached_property
    def stamps(self):  # another 0.5 GB a tile, and only the comparison with the archive's PSF needs them
        return Stamps(one(self.folder, self.pattern))

    def psf(self, x, y):
        return self.stamps.psf(x, y)


def one(folder, pattern):
    """The file of this pattern as the archive names it, not a part cut from it."""
    (path,) = (f for f in folder.glob(pattern) if not f.stem.endswith("_rows"))
    return path


def catalog(tile):
    d = DATA / str(tile)
    c, m = Table.read(one(d, "*FINAL-CAT*"), hdu=1), Table.read(one(d, "*FINAL-MORPH-CAT*"), hdu=1)
    assert (c["OBJECT_ID"] == m["OBJECT_ID"]).all()
    m.remove_column("OBJECT_ID")
    return hstack([c, m])


def open_tile(tile, band="CFIS-R"):
    """VIS, the ground-based mosaic to predict, and the catalog. ``band``: CFIS-R is UNIONS r; WISHES-R2 and WISHES-I2 are Subaru's, in deep tiles."""
    d = DATA / str(tile)
    return Mosaic(d, "*BGSUB-MOSAIC-VIS*", "*CATALOG-PSF-VIS*"), Mosaic(d, f"*BGSUB-MOSAIC-{band}_*", f"*CATALOG-PSF-{band}_*"), catalog(tile)


def magnitude(flux):
    return 23.9 - 2.5 * np.log10(np.maximum(np.array(flux, float), 1e-9))


def stars(c, lo, hi):
    """Rows of point sources by VIS PSF magnitude."""
    m = magnitude(c["FLUX_VIS_PSF"])
    return np.flatnonzero((np.array(c["POINT_LIKE_PROB"]) > 0.9) & (m > lo) & (m < hi) & (np.array(c["SPURIOUS_FLAG"]) == 0))


def ground_stars(U, c, order=2):
    """The PSF of the ground-based mosaic from the tile's stars of VIS 18 to 21."""
    xy, light = U.pixel(c), [np.array(c[k]) for k in ("FLUX_VIS_PSF", "FLUX_DETECTION_TOTAL")]
    return StarPSF(U.cut, xy, isolated(xy, stars(c, 18.0, 21.0), *light, 45), order)


def vis_psf(V, c, half=None):
    """The VIS PSF with its wings, which the archive's stamps leave out. ``half`` 0 or 1 takes every other star."""
    xy = V.pixel(c)
    s = isolated(xy, stars(c, 18.7, 21.0), np.array(c["FLUX_VIS_PSF"]), np.array(c["FLUX_DETECTION_TOTAL"]), 60)
    if half is not None:
        s = np.random.default_rng(5).permutation(s)[half::2]
    p, n = stack_stars(V.cut, xy, s)
    print(n, "stars in the VIS PSF")
    return p
