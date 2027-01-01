"""Write a cirrus map that `narcissus.images.cirrus` draws, from UNIONS's sky-preserving `r` tiles around one place.

    python library.py MAP.fits RA DEC --tiles DIR --chips CHIPS.json --gaia GAIA.h5 [--workers 8]

``DIR`` holds ``CFIS_LSB.XXX.YYY.r.fits`` and ``.r.weight.fits.fz`` (VOSpace, ``tiles_LSB_DR6``) of all tiles to join; ``CHIPS.json``
maps every exposure behind them to the corners of its 40 chips, ``[[ra, dec], ...]`` with four corners per chip.

1. `reduce_tile` masks everything detected and averages what is left in cells of 16 pixels (3 arcsec).
2. `own_light` takes off the halos and spikes of Gaia's stars.
3. `leftover_light` measures the mean light that the masks leave around objects and stars, and takes it off.
4. `join` matches the levels of the tiles in their overlaps and averages them on one tangent plane.
5. `row_levels` takes off the level of each row of chips, fitted to the steps across chip edges alone.
6. `separate` keeps, scale by scale, the share of the local variance that noise doesn't explain.
7. `finish` fills the share below 12 arcsec that noise hid with the cirrus's own structure at four times larger scales.

Of filaments put into an almost dust-free tile, 11% comes back at 6 arcsec, 49% at 12, 81% at 24, 95% at 48 and 98% at 95, before step 7.
"""

import argparse
import io
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.path import Path as Polygon
from scipy import fft, sparse
from scipy import ndimage as nd

from narcissus.images.bright_stars import (
    DISC_RADIUS,
    HALO_SLOPE,
    JOIN,
    SHELF_SCALE,
    SPIKE_START,
    _spike,
    _step,
)
from narcissus.survey.surveys.stars import gaia_r_mag, read_gaia_hdf5

PIXEL, CELL = 0.1857, 16  # arcsec; pixels on a side
STEP = CELL * PIXEL  # arcsec
ZP_TILE, ZP_NJY = 30.0, 31.4
HALF_WIDTH = 1.55  # degrees, of the map
SCALES = (1, 2, 4, 8, 16, 32)  # Gaussian sigma [cells] that split the map into details
OBJECTS = ((18, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 25), (25, 27))  # r, with leftover light of sigma 2, 4, 8 cells
STARS = ((6, 11), (11, 13), (13, 14), (14, 15), (15, 16), (16, 17), (17, 18))  # Gaia stars, with 4, 8, 16 cells
BRIGHT = 2500.0  # nJy/arcsec^2 (22.9 mag/arcsec^2), which no cirrus reaches
# (area [pixel], growth of the mask [pixel]) of what stands out, and of what is brighter than BRIGHT: about four radii, which holds the
# halo of a large galaxy. What is wider than 2,000 pixels and not as bright is cirrus.
GROW = ((1, 4), (60, 8), (400, 14), (2000, 0))
GROW_BRIGHT = ((1, 8), (60, 16), (200, 30), (600, 56), (2000, 104), (6000, 184), (20_000, 320), (60_000, 560))
# What each survey's own sky subtraction leaves of the cirrus in its coadd, over the r light, per scale and for the rest: mean of three
# dusty fields (z: one of them, over its i). Subaru (g, z) keeps nothing beyond 24 arcsec, Pan-STARRS (i, z2) most of it up to 48.
COADD_SHARE = {
    "u": (0.14, 0.15, 0.12, 0.08, 0.02, 0.0, 0.0),
    "g": (0.35, 0.43, 0.24, 0.06, 0.0, 0.0, 0.0),
    "r": (1.0,) * 7,
    "i": (0.78, 0.98, 0.86, 0.87, 0.71, 0.35, 0.03),
    "z": (0.90, 0.95, 0.51, 0.13, 0.0, 0.0, 0.0),
    "z2": (0.74, 0.85, 0.71, 0.68, 0.53, 0.28, 0.01),
}


def blur(a, sigma):
    """Gaussian smoothing with reflecting borders, by cosine transform."""
    f = fft.dctn(a)
    for axis, n in enumerate(a.shape):
        f *= np.expand_dims(np.exp(-0.5 * (sigma * np.pi * np.arange(n) / n) ** 2), 1 - axis)
    return fft.idctn(f)


def blur_seen(a, weight, sigma):
    """Smoothing of ``a`` where it has weight."""
    return blur(a * weight, sigma) / np.maximum(blur(weight, sigma), 1e-6)


def spread(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


# ---------------------------------------------------------------- 1. tiles to cells


def _blocks(image, good, size):
    """At most 256 good pixels of each square of ``size`` pixels; NaN for the rest."""
    sample = np.where(good, image, np.nan)[:: size // 16, :: size // 16]
    n = len(image) // size + 1
    v = np.full((16 * n, 16 * n), np.nan, np.float32)
    v[: len(sample), : len(sample)] = sample
    return v.reshape(n, 16, n, 16).transpose(0, 2, 1, 3).reshape(n, n, 256)


def _median(v):
    """Median of the finite numbers on the last axis."""
    last = np.isfinite(v).sum(-1, keepdims=True) - 1
    return np.take_along_axis(np.sort(v, -1), np.maximum(last, 0) // 2, -1)


def _interpolate(mesh, n, size):
    """A mesh of squares on ``n`` x ``n`` pixels, smoothed by a median of 3 x 3 squares."""
    nearest = nd.distance_transform_edt(~np.isfinite(mesh), return_distances=False, return_indices=True)
    mesh = nd.median_filter(mesh[tuple(nearest)], 3)
    at = (np.arange(n) + 0.5) / size - 0.5
    return nd.map_coordinates(mesh, np.meshgrid(at, at, indexing="ij"), order=1, mode="nearest", output=np.float32)


def sky_mesh(image, good, size):
    """Clipped median in squares of ``size`` pixels, interpolated."""
    v = _blocks(image, good, size)
    for _ in range(4):
        off = abs(v - _median(v))
        v[off > 3 * 1.4826 * _median(off)] = np.nan
    return _interpolate(np.where(np.isfinite(v).sum(-1) > 60, _median(v)[..., 0], np.nan), len(image), size)


def _mask(light, threshold, peak, grow):
    """Groups of pixels above ``threshold`` whose brightest is above ``peak``: labels, brightest pixels, areas, and their mask, grown by
    their area."""
    label, n = nd.label(light > threshold)
    area = np.bincount(label.ravel())
    top = nd.maximum(light, label, np.arange(n + 1))
    keep = top > peak
    keep[0] = False
    mask = np.zeros(light.shape, bool)
    for (low, by), (high, _) in zip(grow, (*grow[1:], (np.inf, 0))):
        objects = (keep & (area >= low) & (area < high))[label]
        if not by or not objects.any():
            continue
        if by <= 8:
            mask |= nd.binary_dilation(objects, nd.generate_binary_structure(2, 1), by)
        else:  # in blocks of 8 pixels
            edges = np.arange(0, len(objects), 8)
            block = np.logical_or.reduceat(np.logical_or.reduceat(objects, edges, 0), edges, 1)
            near = nd.distance_transform_edt(~block) <= by / 8
            mask |= np.repeat(np.repeat(near, 8, 0), 8, 1)[: len(objects), : len(objects)]
    return label, top, area, mask


def detect(image, weight):
    """Mask of all objects, grown with the size of each, and their x, y [pixel] and magnitude.

    A filament can be brighter than a faint galaxy, and is told from it by its width and its low surface brightness. An object is what
    stands out from the sky within 6 arcsec by more than that sky varies within 48 arcsec, at any of three thresholds that take blends
    apart; or what is brighter than ``BRIGHT``."""
    good = weight > 0
    even = np.sqrt(weight / np.median(weight[good]))
    light = np.where(good, image - sky_mesh(image, good, 32), 0)
    s = nd.gaussian_filter(light, 2.0) * even
    noise = 1.4826 * np.median(abs(s[::7, ::7][good[::7, ::7]]))
    rough = np.maximum(_interpolate(1.4826 * _median(abs(_blocks(s, good, 256)))[..., 0], len(image), 256), noise)
    bright = nd.gaussian_filter(np.where(good, image - sky_mesh(image, good, 256), 0), 2.0)
    mask = _mask(bright, BRIGHT, BRIGHT, GROW_BRIGHT)[-1]
    s /= rough
    for threshold in (6.0, 3.0, 1.5):
        label, top, area, objects = _mask(s, threshold, max(threshold, 2.5), GROW)
        mask |= objects
    index = np.arange(1, len(top))
    flux = nd.sum_labels(light, label, index)
    y, x = np.array(nd.center_of_mass(np.maximum(light, 0), label, index)).T
    found = (top[1:] > 2.5) & (flux > 0) & ((area[1:] < GROW[-1][0]) | (nd.maximum(bright, label, index) > BRIGHT))
    return mask, np.stack([x, y, ZP_NJY - 2.5 * np.log10(np.maximum(flux, 1e-9) * PIXEL**2)])[:, found]


def star_shapes(x, y, r_mag, n):
    """Light of Gaia's stars on ``n`` x ``n`` cells [nJy/arcsec^2] for unit amplitudes: wing, halo, shelf, disk, spikes."""
    at = (np.arange(n) + 0.5) * CELL - 0.5
    out = np.zeros((5, n, n))
    for a, b, flux in zip(x, y, 10 ** (-0.4 * (r_mag - ZP_NJY))):
        reach = min(4000, 250 * (flux / 3631e9 * 10 ** (0.4 * 16)) ** 0.5 + 300)
        i, j = (slice(*np.searchsorted(at, [c - reach, c + reach])) for c in (a, b))
        dx, dy = at[i] - a, (at[j] - b)[:, None]
        r = np.maximum(np.hypot(dx, dy), 6)
        join = _step(r, *JOIN)
        disk = 1 / (1 + np.exp(np.clip((r - DISC_RADIUS) / 8, -50, 50)))
        spikes = (_spike(dx, dy) + _spike(dy, dx)) * _step(r, *SPIKE_START)
        smooth = [(r / 30) ** (-11 / 3), (r / 60) ** -HALO_SLOPE, np.exp(-r / SHELF_SCALE), disk]
        out[:, j, i] += flux * 1e-8 / PIXEL**2 * np.stack([*(join * s for s in smooth), spikes])
    return out


def reduce_tile(path, gaia, add=None):
    """One sky-preserving tile as cells: mean light [nJy/arcsec^2] and number of the pixels free of objects, star shapes, and the
    positions of objects and stars. ``add`` puts an image into the tile first, to test what comes back."""
    hdu = fits.open(path, memmap=False)[0]
    image = hdu.data.astype(np.float32) * 10 ** (-0.4 * (ZP_TILE - ZP_NJY)) / PIXEL**2
    packed = path.with_name(path.name.replace(".fits", ".weight.fits.fz")).read_bytes()
    weight = fits.open(io.BytesIO(packed))[-1].data.astype(np.float32)
    if add is not None:
        image += add
    mask, objects = detect(image, weight)
    wcs, size = WCS(hdu.header), image.shape[0]
    ra, dec = wcs.all_pix2world([[size / 2, size / 2]], 0)[0]
    half = 0.5 / np.cos(np.radians(dec))
    g = read_gaia_hdf5(gaia, ra - half, ra + half, dec - 0.5, dec + 0.5, 18.0)
    stars = np.stack([*wcs.all_world2pix(np.stack([g["ra"], g["dec"]], 1), 0).T, gaia_r_mag(g["phot_g_mean_mag"], g["bp_rp"])])
    n = size // CELL
    cells = lambda a: a[: n * CELL, : n * CELL].reshape(n, CELL, n, CELL).sum((1, 3), dtype=np.float64)
    free = (weight > 0) & ~mask
    count = cells(free)
    return {
        "mean": cells(np.where(free, image, 0)) / np.maximum(count, 1),
        "count": count,
        "shapes": star_shapes(*stars, n),
        "objects": objects,
        "stars": stars,
        "header": hdu.header.tostring(),
        "key": int("".join(c for c in path.name if c.isdigit())),
    }


# ---------------------------------------------------------------- 2. and 3. light of stars and objects


def own_light(tile, wide=40.0, limit=120.0):
    """Light of a tile without that of its stars, its weight (1 for a cell without masked pixels), and noise like that of the cells."""
    mean, shapes = tile["mean"], tile["shapes"]
    weight = np.where(tile["count"] >= 200, tile["count"], 0) / CELL**2
    use = weight * (shapes.sum(0) < 400)
    shapes = shapes[1:]  # the masks cover the wing
    y = mean - blur_seen(mean, use, wide)
    A = np.stack([s - blur_seen(s, use, wide) for s in shapes])
    ok = use > 0
    for _ in range(6):
        M = A[:, ok] * use[ok]
        amplitude = np.linalg.lstsq(M @ A[:, ok].T, M @ y[ok], rcond=None)[0]
        rest = y - np.tensordot(amplitude, A, 1)
        ok = (use > 0) & (abs(rest) < 4 * 1.4826 * np.median(abs(rest[ok])))
    star = np.tensordot(amplitude, shapes, 1)
    light = mean - star
    weight = np.where(star > limit, 0, weight)
    for s in (0, 1, 2):  # cells that stand out
        d = np.where(weight > 0, light - blur_seen(light, weight, 8), 0)
        d = blur(d, s) if s else d
        usual = np.maximum(1.4826 * np.median(abs(d[weight > 0])), np.sqrt(blur_seen(d**2, weight, 20.0)))  # larger in bright cirrus
        weight = np.where(nd.binary_dilation(abs(d) > 4.5 * usual, iterations=1 + s), 0, weight)
    weight = np.where(blur((weight > 0).astype(float), 5) > 0.2, weight, 0)  # islands inside a large mask
    full = weight > 0.8
    white = np.random.default_rng(tile["key"]).standard_normal(light.shape) / np.sqrt(np.maximum(weight, 0.15))
    rough = [np.median(abs((a - blur_seen(a, weight, 1.0))[full])) for a in (light, white)]
    return np.where(weight > 0, light, 0), weight, white * rough[0] / rough[1]


def around_objects(tile):
    """Number of objects and stars per cell in each bin of magnitude, smoothed to three sizes: 1 is 1 nJy/arcsec^2 at an object's center."""
    n, out = tile["mean"].shape[0], []
    for (x, y, mag), bins, sigmas in ((tile["objects"], OBJECTS, (2, 4, 8)), (tile["stars"], STARS, (4, 8, 16))):
        for low, high in bins:
            k = (mag >= low) & (mag < high)
            number = np.histogram2d((y[k] + 0.5) / CELL, (x[k] + 0.5) / CELL, bins=n, range=((0, n), (0, n)))[0]
            out += [2 * np.pi * s**2 * blur(number, float(s)) for s in sigmas]
    return np.array(out)


def _normal_equations(tile):
    light, weight, _ = own_light(tile)
    ok = weight > 0
    A = np.array([a - blur_seen(a, weight, 40.0) for a in around_objects(tile)])[:, ok]
    y = (light - blur_seen(light, weight, 40.0))[ok]
    return (A * weight[ok]) @ A.T, (A * weight[ok]) @ np.clip(y, *np.percentile(y, [0.5, 99.5]))


def leftover_light(tiles, pool):
    """Amplitudes of `around_objects` over all tiles [nJy/arcsec^2], with a prior of 10 on each."""
    M, b = (sum(v) for v in zip(*pool.map(_normal_equations, tiles)))
    return np.linalg.solve(M + 2.5 * np.eye(len(b)), b)


# ---------------------------------------------------------------- 4. and 5. one map


def plane(ra, dec, step=STEP):
    n = round(2 * HALF_WIDTH * 3600 / STEP) * round(STEP / step)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [ra, dec], [(n + 1) / 2] * 2
    w.wcs.cdelt = -step / 3600, step / 3600
    return w, n


def _on_plane(tile, ra, dec, leftover):
    light, weight, noise = own_light(tile)
    light = light - np.tensordot(leftover, around_objects(tile), 1)
    w, n = plane(ra, dec)
    y, x = np.mgrid[:n, :n]
    sky = w.all_pix2world(np.stack([x.ravel(), y.ravel()], 1), 0)
    own, size = WCS(fits.Header.fromstring(tile["header"])), weight.shape[0]
    centre = own.all_pix2world([[size * CELL / 2] * 2], 0)[0]
    offset = ((sky - centre + 180) % 360 - 180) * [np.cos(np.radians(centre[1])), 1]
    i = np.flatnonzero((abs(offset) < 0.3).all(1))
    at = ((own.all_world2pix(sky[i], 0) + 0.5) / CELL - 0.5)[:, ::-1].T
    inside = ((at > 0) & (at < size - 1)).all(0)
    i, at = i[inside], at[:, inside]
    seen = nd.map_coordinates(weight, at, order=1)
    return i, seen, *(nd.map_coordinates(a * weight, at, order=1) / np.maximum(seen, 1e-9) for a in (light, noise))


def join(tiles, ra, dec, leftover, pool):
    """Light, weight and noise on the map's cells; the tiles' levels are those that close the gaps in their overlaps."""
    n = plane(ra, dec)[1]
    parts = [p for p in pool.map(partial(_on_plane, ra=ra, dec=dec, leftover=leftover), tiles) if p[0].size]
    full = np.full((len(parts), n * n), np.nan, np.float32)
    for f, (i, seen, light, _) in zip(full, parts):
        f[i] = np.where(seen > 0.3, light, np.nan)
    M, b = 1e-3 * np.eye(len(parts)), np.zeros(len(parts))
    for j, k in zip(*np.tril_indices(len(parts), -1)):
        gap = full[j] - full[k]
        gap = gap[np.isfinite(gap)]
        if gap.size > 1500:
            pair = np.zeros(len(parts))
            pair[[j, k]] = 1, -1
            M += np.outer(pair, pair)
            b += pair * np.median(gap)
    total = np.zeros((3, n * n))
    for level, (i, seen, light, noise) in zip(np.linalg.solve(M, b), parts):
        total[:, i] += seen * (light - level), seen, seen * noise
    light, weight, noise = total
    return tuple(a.reshape(n, n) for a in (light / np.maximum(weight, 1e-9), weight, noise / np.maximum(weight, 1e-9)))


def _under_rows(chips, w, n):
    """Cells under each exposure's four rows of chips, as a sparse matrix (cells, rows)."""
    columns = []
    for corners in chips.values():
        corners = np.asarray(corners, float).reshape(-1, 4, 2)
        dec = corners[..., 1].mean(1)
        cuts = np.sort(dec)[np.sort(np.argsort(np.diff(np.sort(dec)))[-3:]) + 1]
        row = np.searchsorted(cuts, dec, side="right")
        xy = w.all_world2pix(corners.reshape(-1, 2), 0).reshape(-1, 4, 2)
        for k in range(4):
            cells = [np.empty(0, int)]
            for chip in xy[row == k]:
                (x0, y0), (x1, y1) = np.clip([chip.min(0), chip.max(0) + 1], 0, n - 1).astype(int)
                y, x = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
                inside = Polygon(chip[[0, 1, 3, 2]]).contains_points(np.column_stack([x.ravel(), y.ravel()]))
                cells.append((y * n + x).ravel()[inside])
            cells = np.unique(np.concatenate(cells))
            if cells.size:
                columns.append(cells)
    row = np.repeat(np.arange(len(columns)), [len(c) for c in columns])
    return sparse.csr_matrix((np.ones(len(row), np.float32), (np.concatenate(columns), row)), (n * n, len(columns)))


def row_levels(light, weight, chips, w, lag=4):
    """Map of the levels of the chip rows, one per exposure and row. Each row sits at its own level in the sky-preserving images, and
    the coadd steps where one ends. The levels are fitted to the differences across such edges, by least absolute deviations."""
    n = light.shape[0]
    under = _under_rows(chips, w, n)
    mean = sparse.diags(1 / np.maximum(np.asarray(under.sum(1)).ravel(), 1)) @ under
    cell, flat, seen = np.arange(n * n).reshape(n, n), light.ravel(), np.minimum(weight, 1).ravel()
    A, step, trust = [], [], []
    for a, b in ((cell[2 * lag :], cell[: -2 * lag]), (cell[:, 2 * lag :], cell[:, : -2 * lag])):
        a, b = a.ravel(), b.ravel()
        both = np.minimum(seen[a], seen[b])
        a, b, both = (v[both > 0.3] for v in (a, b, both))
        change = (mean[a] - mean[b]).tocsr()
        edge = abs(change).max(1).toarray().ravel() > 0.05
        A.append(change[edge])
        step.append((flat[a] - flat[b])[edge])
        trust.append(both[edge])
    A, step, trust = sparse.vstack(A).tocsr(), np.concatenate(step), np.concatenate(trust)
    q = trust
    for _ in range(25):
        level = np.linalg.solve((A.T @ sparse.diags(q) @ A).toarray() + 1e-6 * len(step) * np.eye(A.shape[1]), A.T @ (q * step))
        q = trust / np.maximum(abs(step - A @ level), 3.0)
    print(f"{A.shape[1]} rows of chips, levels rms {level.std():.1f}; median step {np.median(abs(step)):.1f}, left {np.median(abs(step - A @ level)):.1f}")
    return (mean @ level).reshape(n, n)


# ---------------------------------------------------------------- 6. and 7. cirrus


def _fill(a, weight):
    """``a`` where there are data, else a smoothing that gets finer toward the data."""
    out = np.full(a.shape, np.average(a, weights=weight))
    for s in (64, 32, 16, 8, 4, 2, 1):
        near = blur(weight, s)
        out += np.clip(near / 0.2, 0, 1) * (blur(a * weight, s) / np.maximum(near, 1e-9) - out)
    return np.where(weight > 0, a, out)


def separate(light, weight, noise):
    """The cirrus as a smooth base plus details of each scale, the kept share and the variance of each detail without the noise's."""
    weight = np.minimum(weight, 1.0)
    above, above_noise = _fill(light, weight), _fill(noise, weight)
    details, kept, variance = [], [], []
    for s in SCALES:
        below, below_noise = blur(above, s), blur(above_noise, s)
        d, dn = above - below, above_noise - below_noise
        v, vn = (blur_seen(a * a, np.maximum(weight, 0.02), 3 * s) for a in (d, dn))
        kept.append(np.clip(1 - vn / np.maximum(v, 1e-9), 0, 1))
        details.append(kept[-1] * d)
        variance.append(np.maximum(v - vn, 0))
        above, above_noise = below, below_noise
    return above, details, kept, variance


def _shrunk(a, factor, n):
    """``a`` seen ``factor`` times smaller, repeated in mirror images on ``n`` x ``n`` cells."""
    a = a[::factor, ::factor]
    i = np.arange(n) % (2 * len(a))
    i = np.where(i < len(a), i, 2 * len(a) - 1 - i)
    return a[np.ix_(i, i)]


def finish(base, details, kept, variance, weight, share):
    """The map of each band in ``share``, on cells half as large, with the part that noise and masks hid and a last detail at 1.5 arcsec.
    The strength of what is added follows that of the local cirrus at 12 arcsec and falls toward smaller scales as it does from 48 to 12."""
    n, seen = len(weight), (weight > 0).astype(float)
    rms = np.array([np.sqrt(v[weight > 0].mean()) for v in variance])
    slope = np.polyfit(np.log2(SCALES[2:5]), np.log2(rms[2:5]), 1)[0]
    unit = [d / np.sqrt(np.maximum(blur(d**2, 3.0 * s), 1e-6)) for d, s in zip(details, SCALES)]
    strength, details = np.sqrt(variance[2]), list(details)
    for j in range(3):
        hidden = np.sqrt(np.clip(1 - kept[j] * blur(seen, float(SCALES[j])), 0, 1))
        details[j] = details[j] + hidden * strength * 2 ** (slope * (j - 2)) * _shrunk(unit[j + 2], 4, n)
    fine = nd.zoom(strength * 2 ** (-3 * slope), 2, order=1, mode="nearest", grid_mode=True) * _shrunk(unit[1], 2, 2 * n)
    print("rms per scale", rms.round(1), f"falls as scale^{slope:.2f}")
    base = base - np.percentile((base + sum(details))[weight > 0], 1)
    for band, (*part, rest) in share.items():
        coarse = rest * base + sum(s * d for s, d in zip(part, details))
        yield band, (nd.zoom(coarse, 2, order=3, mode="nearest", grid_mode=True) + part[0] * fine).astype(np.float32)


def write(path, bands, ra, dec):
    header = plane(ra, dec, STEP / 2)[0].to_header()
    header["BUNIT"] = "nJy/arcsec2"
    fits.HDUList([fits.PrimaryHDU(), *(fits.ImageHDU(image, header, name=band) for band, image in bands)]).writeto(path, overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("ra", type=float)
    parser.add_argument("dec", type=float)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--chips", type=Path, required=True)
    parser.add_argument("--gaia", required=True)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    w, n = plane(a.ra, a.dec)
    with Pool(a.workers) as pool:
        tiles = pool.map(partial(reduce_tile, gaia=a.gaia), sorted(a.tiles.glob("CFIS_LSB.*.r.fits")), chunksize=1)
        light, weight, noise = join(tiles, a.ra, a.dec, leftover_light(tiles, pool), pool)
    light -= row_levels(light, weight, json.loads(a.chips.read_text()), w)
    write(a.out, finish(*separate(light, weight, noise), weight, COADD_SHARE), a.ra, a.dec)
    print(a.out, f"from {len(tiles)} tiles, {(weight > 0).mean():.0%} covered")
