"""Public fields that Euclid's VIS and UNIONS r both saw, and detection on the UNIONS side.

``python validation/blends/fields.py`` downloads the strips of `WIDE` that are missing (6 x 0.4 GB). Any other DR1 wide tile is read
from the archive into memory (0.7 GB) and never stored."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import re, time, urllib.request, warnings

from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import numpy as np
import sep
from scipy.ndimage import shift
from scipy.spatial import cKDTree

from narcissus.measure.sep import DETECTION_KERNEL

warnings.filterwarnings("ignore")
DATA = Path.home() / "data/public/euclid"
HOST = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/"
DR1 = HOST + "dr1/MER/"
WIDE = {
    "102164284": "102164284/MEGACAM/EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102164284-911D47_20250803T101641.460383Z_00.00.fits",
    "102158520": "102158520/MEGACAM/EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102158520-C94CF5_20250725T185746.582426Z_00.00.fits",
    "102152918": "102152918/MEGACAM/EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102152918-9FF2E_20250804T001419.923683Z_00.00.fits",
    "102163952": "102163952/MEGACAM/EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102163952-D31883_20250806T080253.798511Z_00.00.fits",
    "102162351": "102162351/MEGACAM/EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102162351-83F9DA_20250809T110746.209905Z_00.00.fits",
    "102164437": "102164437/MEGACAM/EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102164437-397956_20250730T000054.360940Z_00.00.fits",
}
ROWS = (7000, 12000)  # of 19200


def _get(url, a, b):
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60).read()
            if len(r) == b - a:
                return r
        except OSError as e:
            print("retry", e, flush=True)
        time.sleep(2 * k + 1)
    raise OSError(url)


def _strip(url):
    """`ROWS` of a mosaic as a FITS file: the header, then an iterator over the bytes."""
    y0, y1 = ROWS
    h = fits.Header.fromstring(_get(url, 0, 2880 * 40).decode("latin1"))
    end, row = len(h.tostring()), h["NAXIS1"] * abs(h["BITPIX"]) // 8
    h["NAXIS2"] = y1 - y0
    h["CRPIX2"] -= y0
    h["ROW0"] = (y0, "first row kept of the archive's mosaic")
    yield h.tostring().encode("latin1")
    yield from _chunks(url, end + y0 * row, end + y1 * row)
    yield b"\0" * (-(y1 - y0) * row % 2880)


def _chunks(url, a, b, step=8 << 20):
    with ThreadPoolExecutor(6) as pool:
        yield from pool.map(lambda s: _get(url, s, min(s + step, b)), range(a, b, step))


def fetch(tile):
    url = DR1 + WIDE[tile]
    out = DATA / "dr1/MER" / tile / (Path(url).stem + "_rows.fits")
    if out.exists():
        return
    with open(out.with_suffix(".part"), "wb") as f:
        f.writelines(_strip(url))
    out.with_suffix(".part").rename(out)
    print("done", out, flush=True)


def stream(tile):
    """The strip of UNIONS r, and Euclid's final and morphology catalogues, of any DR1 wide tile, as open FITS files in memory."""
    out = []
    for folder, kind in (("MER/{}/MEGACAM/", "BGSUB-MOSAIC-CFIS-R"), ("catalogs/MER_FINAL_CATALOG/{}/", "FINAL-CAT"), ("catalogs/MER_FINAL_CATALOG/{}/", "FINAL-MORPH-CAT")):
        page = urllib.request.urlopen(f"{HOST}?list-type=2&prefix=dr1/{folder.format(tile)}", timeout=60).read().decode()
        key, size = next((k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)", page) if f"EUC_MER_{kind}_TILE" in k and k.endswith(".fits"))
        print("read", HOST + key, flush=True)
        out.append(fits.open(BytesIO(b"".join(_strip(HOST + key) if "MOSAIC" in kind else _chunks(HOST + key, 0, size)))))
    return out


class Field:
    """A UNIONS r mosaic in microjansky on 0.1" pixels, and Euclid's catalogue of the same sky."""

    def __init__(self, name):
        self.name = name
        cat_dir = DATA / "dr1/MER" / ("101834045" if name == "deep" else name)
        if name != "deep" and name not in WIDE:
            image, final, morph = stream(name)
        else:
            path = next((DATA / "q1/MER/102159192").glob("*BGSUB*rows.fits")) if name == "deep" else next(cat_dir.glob("*CFIS-R*_rows.fits"))
            image, final, morph = (fits.open(p, memmap=True) for p in (path, next(cat_dir.glob("*FINAL-CAT*")), next(cat_dir.glob("*MORPH-CAT*"))))
        hdu = image[0]
        self.header, self.wcs = hdu.header, WCS(hdu.header)
        c, m = Table(final[1].data), Table(morph[1].data)
        assert (c["OBJECT_ID"] == m["OBJECT_ID"]).all()
        x, y = self.wcs.all_world2pix(c["RIGHT_ASCENSION"], c["DECLINATION"], 0)
        if name == "deep":  # the Q1 rows reach beyond the DR1 tile
            x0, x1 = int(np.percentile(x, 0.05)), int(np.percentile(x, 99.95))
            y0, y1 = int(max(0, np.percentile(y, 0.05))), int(min(hdu.data.shape[0], np.percentile(y, 99.95)))
        else:
            x0, x1, y0, y1 = 300, hdu.data.shape[1] - 300, 0, hdu.data.shape[0]
        x1, y1 = x0 + (x1 - x0) // 2 * 2, y0 + (y1 - y0) // 2 * 2
        self.image = np.array(hdu.data[y0:y1, x0:x1], np.float32) * 10 ** (-0.4 * (hdu.header["MAGZERO"] - 23.9))
        x, y = x - x0, y - y0
        self.ny, self.nx = self.image.shape
        ok = (np.array(c["VIS_DET"]) == 1) & (np.array(c["SPURIOUS_FLAG"]) == 0) & (x > -40) & (y > -40) & (x < self.nx + 40) & (y < self.ny + 40)
        flux = np.array(c["FLUX_DETECTION_TOTAL"], float)
        ok &= flux > 0
        col = lambda t, k: np.array(t[k], float)[ok]
        self.x, self.y, self.flux = x[ok], y[ok], flux[ok]
        vis = self.flux
        if name == "deep":  # DR1 has no UNIONS r there; Q1 has
            import pyarrow.parquet as pq

            q = pq.read_table(DATA / "q1/edfn_mer_morph.parquet", columns=["ra", "dec", "flux_r_ext_megacam_templfit"]).to_pandas()
            to = lambda ra, dec: np.column_stack([(ra - 270.26) * np.cos(np.radians(66)), dec - 66]) * 3600
            dist, j = cKDTree(to(q.ra.values, q.dec.values)).query(to(np.array(c["RIGHT_ASCENSION"], float)[ok], np.array(c["DECLINATION"], float)[ok]))
            r = np.where(dist < 0.3, q.flux_r_ext_megacam_templfit.values[j], np.nan)
        else:
            r = col(c, "FLUX_R_EXT_MEGACAM_TEMPLFIT")
        self.measured_r = r > 0
        usual = np.median((r / vis)[self.measured_r & (vis > 1) & (vis < 20)])
        self.flux = np.where(self.measured_r, np.clip(r / vis, 0.25, 1.3), usual) * vis  # r, with VIS's depth
        self.vis = vis
        self.star = col(c, "POINT_LIKE_PROB") > 0.9
        self.sersic = {k: col(m, v) for k, v in dict(re="SERSIC_SERSIC_VIS_RADIUS", q="SERSIC_SERSIC_VIS_AXIS_RATIO", n="SERSIC_SERSIC_VIS_INDEX", angle="SERSIC_ANGLE").items()}
        s = self.sersic
        good = np.isfinite(s["re"]) & (s["re"] > 0.03) & (s["re"] < 4) & (s["q"] > 0.05) & (s["n"] > 0.3) & (s["n"] < 5.6)
        self.hlr = np.where(good, s["re"] * np.sqrt(np.clip(s["q"], 0.05, 1)), 0.2)
        self.hlr[self.star] = 0.01
        self.profile = good

    @property
    def mag(self):
        return 23.9 - 2.5 * np.log10(self.flux)

    def psf(self, side=65):
        """The mean star at 0.1" pixels, unit sum, from single stars at VIS 18 to 20.5."""
        tree = cKDTree(np.column_stack([self.x, self.y]))
        half, out = side // 2, []
        r = np.hypot(*np.mgrid[-half : half + 1, -half : half + 1])
        for i in np.flatnonzero(self.star & (self.mag > 18) & (self.mag < 20.5) & self.measured_r):
            near = [j for j in tree.query_ball_point([self.x[i], self.y[i]], 45) if j != i and self.flux[j] > 0.01 * self.flux[i]]
            ix, iy = int(round(self.x[i])), int(round(self.y[i]))
            if near or min(ix, iy) < half or ix + half >= self.nx or iy + half >= self.ny:
                continue
            s = np.array(self.image[iy - half : iy + half + 1, ix - half : ix + half + 1], float)
            s -= np.median(s[r > half - 4])
            w = np.exp(-0.5 * (r / 4) ** 2) * s
            yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
            cx, cy = 2 * (w * xx).sum() / w.sum(), 2 * (w * yy).sum() / w.sum()
            if np.hypot(cx, cy) < 3:
                s = shift(s, (-cy, -cx), order=3)
                out.append(s / s[r <= 15].sum())
        p = np.median(out, 0)
        p = np.where(r <= 30, p, 0)
        return np.maximum(p, 0) / np.maximum(p, 0).sum(), len(out)


def fwhm(psf, scale=0.1):
    import galsim

    return galsim.InterpolatedImage(galsim.Image(np.asarray(psf, float), scale=scale)).calculateFWHM()


def detect(image):
    """Detections on ``image`` (0.1" pixels), binned to 0.2" as UNIONS's 0.187": positions in the image's pixels, flux, flags."""
    ny, nx = image.shape
    a = image.reshape(ny // 2, 2, nx // 2, 2).sum((1, 3)).astype(np.float64)
    bad = ~np.isfinite(a) | (a == 0)
    a[bad] = 0
    background = sep.Background(a, mask=bad, bw=128, bh=128)
    a -= background.back()
    sep.set_extract_pixstack(8_000_000)
    sep.set_sub_object_limit(8192)
    o = sep.extract(a, 1.0, err=background.rms(), mask=bad, minarea=3, filter_kernel=DETECTION_KERNEL / DETECTION_KERNEL.sum(), filter_type="conv", deblend_nthresh=32, deblend_cont=0.002)
    k, _ = sep.kron_radius(a, o["x"], o["y"], o["a"], o["b"], o["theta"], 6.0)
    k = np.clip(np.where(np.isfinite(k), k, 3), 1.4, 10)
    # MAG_AUTO masks neighbors' pixels; a circle of 1.5" holds a fixed share of small objects and needs no mask.
    flux, _, _ = sep.sum_circle(a, o["x"], o["y"], 7.5, subpix=5)
    return dict(x=2 * o["x"] + 0.5, y=2 * o["y"] + 0.5, flux=flux, peak=o["peak"], flag=o["flag"], npix=o["npix"])


if __name__ == "__main__":
    for t in WIDE:
        fetch(t)
