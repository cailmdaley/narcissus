"""Draw every bright Gaia star of real UNIONS exposures with `narcissus.images.bright_stars` and measure what is left.

    validate_bright_stars.py WORK EXPOSURE.fits.fz PSF.tar [EXPOSURE.fits.fz PSF.tar ...] [--chips 0 5 10] [--save]

The flag and weight maps lie beside each exposure (`p.flag.fits.fz`, `p.weight.fits.fz`), and PSF.tar holds
ShapePipe's PSFEx models, one per chip. Gaia tables are kept in WORK. An exposure's two numbers, wing and
halo, are fitted to the rings of its own stars of r = 8 to 12; nothing else is. It prints

- the score: the median |real - drawn| in rings from 40 to 320 pixels around stars of r = 8 to 12, in units
  of the pixel noise, with the light itself and random places beside it;
- the same along the rows and the columns of each star, over 8 pixels;
- the rows with a saturated pixel within 10 pixels of a star's column, real and drawn, by magnitude.

One exposure takes one to three minutes on one core. WORK/two_numbers.json keeps `{exposure: [wing, halo]}`."""
import argparse
import io
import json
import tarfile
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.images.bright_stars import add_stars, bleed, star_light
from narcissus.images.chip import ChipDrawer
from narcissus.images.delivered import CEILING
from narcissus.images.psf.wings import smooth_wings
from narcissus.survey.surveys.stars import GAIA_EPOCH_MJD, fetch_gaia_dr3, gaia_r_mag, propagate
from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips

warnings.filterwarnings("ignore")
RINGS = np.array([40, 50, 65, 80, 100, 130, 160, 190, 215, 235, 255, 280, 320])
SKY = (420, 560)
X0, NY, NX = 32, 4608, 2048  # the part of a chip that sees the sky, in whole cells of 8 x 8
YY, XX = np.mgrid[: NY // 8, : NX // 8] * 8 + 3.5
FAINTEST = 17.5  # stars brighter than this are drawn


def gaia(work, exposure, header):
    """Positions at the exposure's epoch and r magnitudes of the Gaia stars in its field."""
    path = work / f"gaia_{exposure}.npz"
    if not path.exists():
        ra, dec = header["CRVAL1"], header["CRVAL2"]
        half = 0.7 / np.cos(np.radians(dec))
        table = fetch_gaia_dr3(ra - half, ra + half, dec - 0.7, dec + 0.7, 19.8)
        g = {k: table[k].to_numpy() for k in ("ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp")}
        x, y = propagate(g["ra"], g["dec"], g["pmra"], g["pmdec"], (header["MJD-OBS"] - GAIA_EPOCH_MJD) / 365.25)
        np.savez(path, ra=x, dec=y, g=g["phot_g_mean_mag"], r=gaia_r_mag(g["phot_g_mean_mag"], g["bp_rp"]))
    return dict(np.load(path))


def psf_models(path):
    models = {}
    with tarfile.open(path) as tar:
        for name in tar.getnames():
            if name.endswith(".psf"):
                models[int(name.split("-")[-1][:-4])] = PsfExModel.from_hdul(fits.open(io.BytesIO(tar.extractfile(name).read())))
    return {c: models[c] for c in usable_chips(models)}


def offset(image, x, y):
    """Median shift from predicted to brightest pixel, for stars of middling brightness."""
    d = []
    for a, b in zip(x, y):
        i, j = int(round(a)), int(round(b))
        if 45 < i < 2065 and 15 < j < 4595:
            cut = image[j - 10 : j + 11, i - 10 : i + 11]
            k = np.unravel_index(np.argmax(cut), cut.shape)
            d.append((k[1] - 10 + i - a, k[0] - 10 + j - b))
    return np.median(d, 0) if len(d) > 4 else np.zeros(2)


def cells(image):
    """Medians of 8 x 8 pixels, NaN where half of them are."""
    c = image.reshape(NY // 8, 8, NX // 8, 8).transpose(0, 2, 1, 3).reshape(NY // 8, NX // 8, 64)
    out = np.nanmedian(c, -1)
    out[np.isfinite(c).sum(-1) < 32] = np.nan
    return out


class Chip:
    """One real chip on the part that sees the sky, with its stars in 0-based pixels of that part."""

    def __init__(self, hdus, ccd, stars, model, rng):
        self.header, self.model = hdus[0][ccd + 1].header, model
        wcs = WCS(self.header)
        self.x, self.y = wcs.all_world2pix(np.stack([stars["ra"], stars["dec"]], 1), 0).T
        raw, self.r = hdus[0][ccd + 1].data.astype(np.float32), stars["r"]
        middling = (self.r > 17.5) & (self.r < 19.5) & np.isfinite(self.x + self.y)
        dx, dy = offset(raw, self.x[middling], self.y[middling])
        self.x, self.y = self.x + dx - X0, self.y + dy
        self.center = wcs.all_world2pix([[self.header["CRVAL1"], self.header["CRVAL2"]]], 0)[0] - [X0, 0]
        cut = np.s_[:NY, X0 : X0 + NX]
        self.saturated = raw[cut] > CEILING - 60
        image = raw[cut] + rng.uniform(-0.5, 0.5, (NY, NX)).astype(np.float32)
        image[(hdus[1][ccd + 1].data[cut] != 0) | (hdus[2][ccd + 1].data[cut] == 0)] = np.nan
        v = image[np.isfinite(image)][::50]
        self.sky, self.noise = np.median(v), np.median(v) - np.percentile(v, 15.87)
        self.flux = 10 ** (-0.4 * (self.r - self.header["PHOTZP"]))
        self.cells, self.usable = cells(image), np.isfinite(image)
        self.free = np.isfinite(self.cells)
        for h in hdus:
            del h[ccd + 1].data  # astropy would keep every chip of the exposure in memory
        self.mask = {}
        for i in np.flatnonzero((self.r < 19) & (self.x > -260) & (self.x < NX + 260) & (self.y > -260) & (self.y < NY + 260)):
            self.mask[i] = np.hypot(XX - self.x[i], YY - self.y[i]) < min(8 * 1.5 ** max(19 - self.r[i], 0), 250) + 4

    def on(self, low, high):
        return np.flatnonzero((self.r >= low) & (self.r < high) & (self.x > 0) & (self.x < NX) & (self.y > 0) & (self.y < NY))

    def around(self, x, y, own=()):
        """Cells free of other stars, distance, and offsets from a place; None without enough sky."""
        free = self.free.copy()
        for i, m in self.mask.items():
            if i not in own:
                free &= ~m
        dx, dy = XX - x, YY - y
        q = np.hypot(dx, dy)
        sky = free & (q > SKY[0]) & (q < SKY[1]) & (np.minimum(abs(dx), abs(dy)) > 8)
        return None if sky.sum() < 300 else (free, q, dx, dy, sky)


def rings(values, place, arm=None):
    """Median of ``values`` in rings less the sky, off the star's rows and columns, or the mean of the cells on them."""
    free, q, dx, dy, sky = place
    on = {None: np.minimum(abs(dx), abs(dy)) > 8, "rows": abs(dy) < 4, "columns": abs(dx) < 4}[arm]
    least, mean = (6, np.median) if arm is None else (2, np.mean)
    v = values - np.median(values[sky])
    return np.array([mean(v[m]) if (m := free & on & (q >= a) & (q < b)).sum() >= least else np.nan for a, b in zip(RINGS[:-1], RINGS[1:])])


def two_numbers(chips):
    """Wing and halo of an exposure from the rings of its stars of r = 8 to 12.

    A ring's median is not linear in the light: which cells it picks depends on how the round light
    compares with the spikes' tails. So the fit is repeated around its own result."""
    stars = [(chip, i, place) for chip in chips for i in chip.on(8, 12) if (place := chip.around(chip.x[i], chip.y[i], (i,))) is not None]
    seen = np.array([rings(chip.cells, place) / chip.flux[i] * 1e8 for chip, i, place in stars])
    y = np.nanmedian(seen, 0)
    error = np.hypot(1.25 * np.nanstd(seen, 0) / len(seen) ** 0.5, 0.02 * (y + 1))
    numbers = np.array([100.0, 15.0])
    for _ in range(3):
        step = 0.05 * numbers
        light = lambda wing, halo: np.array([rings(star_light(p[2], p[3], wing, halo, tuple(c.center - [c.x[i], c.y[i]])) * 1e8, p) for c, i, p in stars])
        now, *more = light(*numbers), light(numbers[0] + step[0], numbers[1]), light(numbers[0], numbers[1] + step[1])
        slope = np.array([np.nanmedian(m - now, 0) / s for m, s in zip(more, step)])
        numbers = np.maximum(numbers + np.linalg.lstsq((slope / error).T, np.nanmedian(seen - now, 0) / error, rcond=None)[0], 0.1)
    return numbers


def draw(chip, wing, halo):
    """The chip's bright stars, without sky, on the part that sees the sky."""
    basis = smooth_wings(chip.model.basis)
    canvas = np.zeros((chip.header["NAXIS2"], chip.header["NAXIS1"]), np.float32)
    near = (chip.r < FAINTEST) & (abs(chip.x - NX / 2) < NX / 2 + 1500) & (abs(chip.y - NY / 2) < NY / 2 + 1500)
    add_stars(canvas, ChipDrawer(chip.header, basis, chip.model.frame), chip.x[near] + X0 + 1, chip.y[near] + 1, chip.flux[near],
              wing, halo, tuple(chip.center + [X0 + 1, 1]))
    return canvas[:NY, X0 : X0 + NX]


def saturated_rows(saturated, x, y):
    """Rows with a saturated pixel within 10 pixels of the star's column, counted from the star until 3 rows have none."""
    column = saturated[:, max(int(x) - 10, 0) : int(x) + 11].any(1)
    n = 0
    for side in (column[int(y) :], column[: int(y)][::-1]):
        gap = np.convolve(~side, np.ones(3), "full")[2 : len(side)] == 3
        n += np.argmax(gap) if gap.any() else len(side)
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path), p.add_argument("files", nargs="+")
    p.add_argument("--chips", nargs="+", type=int, default=list(range(40)))
    p.add_argument("--save", action="store_true", help="keep the drawn chips in WORK")
    a = p.parse_args()
    left, rows, numbers, median = {}, [], {}, lambda v: np.nanmedian(np.abs(np.concatenate(v)))
    for image, psf in zip(a.files[::2], a.files[1::2]):
        exposure, rng = Path(image).name[:7], np.random.default_rng(0)
        hdus = [fits.open(image.replace("p.fits", f"p{s}.fits")) for s in ("", ".flag", ".weight")]
        stars, models = gaia(a.work, exposure, hdus[0][18].header), psf_models(psf)
        chips = [Chip(hdus, c, stars, models[min(models, key=lambda k: abs(k - c))], rng) for c in a.chips]
        wing, halo = numbers[exposure] = two_numbers(chips).tolist()
        (a.work / "two_numbers.json").write_text(json.dumps(numbers))
        mine = {}
        for ccd, chip in zip(a.chips, chips):
            light = draw(chip, wing, halo)
            full = bleed(light + chip.sky)
            drawn = cells(np.where(chip.usable, light, np.nan))
            if a.save:
                np.savez(a.work / f"drawn_{exposure}_{ccd:02d}.npz", drawn=np.minimum(full, CEILING), x=chip.x, y=chip.y, r=chip.r, noise=chip.noise)
            for i in chip.on(9, 15.5):
                if abs(chip.y[i] - NY / 2) > NY / 2 - 700:
                    continue
                rows.append((chip.r[i], saturated_rows(chip.saturated, chip.x[i], chip.y[i]), saturated_rows(full > CEILING - 60, chip.x[i], chip.y[i])))
            for i in chip.on(8, 12):
                if (place := chip.around(chip.x[i], chip.y[i], (i,))) is not None:
                    for arm in (None, "rows", "columns"):
                        mine.setdefault((arm, "light"), []).append(rings(chip.cells, place, arm) / chip.noise)
                        mine.setdefault((arm, "left"), []).append(rings(chip.cells - drawn, place, arm) / chip.noise)
            for x, y in rng.uniform((0, 0), (NX, NY), (3, 2)):
                if (place := chip.around(x, y)) is not None:
                    mine.setdefault((None, "random"), []).append(rings(chip.cells - drawn, place) / chip.noise)
        print(f"{exposure} wing {wing:.0f} halo {halo:.1f} | {len(mine[None, 'left'])} stars, score {median(mine[None, 'left']):.3f}, rows {median(mine['rows', 'left']):.3f}, "
              f"columns {median(mine['columns', 'left']):.3f} | light {median(mine[None, 'light']):.3f} | random {median(mine[None, 'random']):.3f}", flush=True)
        for k, v in mine.items():
            left.setdefault(k, []).extend(v)
    print(f"\nall: score {median(left[None, 'left']):.3f}   light itself {median(left[None, 'light']):.3f}   random places {median(left[None, 'random']):.3f}")
    print("ring from       ", *(f"{v:6d}" for v in RINGS[:-1]))
    for arm in (None, "rows", "columns"):
        for kind in ("light", "left"):
            print(f"{arm or 'off axis':9s}{kind:6s} ", *(f"{v:6.2f}" for v in np.nanmedian(left[arm, kind], 0)), f"  median size {median(left[arm, kind]):.3f}")
    rows = np.array(rows)
    print("\nsaturated rows   stars    real   drawn   (medians; stars at least 700 pixels from the chip's upper and lower edges)")
    for low, high in ((9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 15.5)):
        m = (rows[:, 0] >= low) & (rows[:, 0] < high)
        if m.any():
            print(f"r = {low:4.1f} to {high:4.1f} {m.sum():6d} {np.median(rows[m, 1]):7.0f} {np.median(rows[m, 2]):7.0f}")


if __name__ == "__main__":
    main()
