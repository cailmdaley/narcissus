"""Find the cosmic rays of the ``r`` exposures of a UNIONS tile, without the mask that ShapePipe makes for them.

    python find.py TILE OUT.pkl --flats DIR --exposures DIR [DIR ...] [--sim DIR]

CADC rejects cosmic rays when it stacks exposures, so a ray is light that one exposure holds and the coadd of its
tile doesn't. Each chip goes through ShapePipe's own steps first (readout pickup, serial CTI, ``weightmask``), which
also gives the flags that ``weightmask`` sets on each ray. ``--sim`` reads a drawn arm instead, and compares it
with the coadd of the arm without cosmic rays.

A chip, in units of its sky noise, is compared with the coadd at the same place. Where the coadd has light and the
exposure has no more than 2.5 times as much, the light belongs to a source. In the rest, a ray is what hangs
together above 2.5 sigma and reaches 8 sigma. Pieces at most 4 pixels apart count as one ray, because a faint
stretch can cut a track in two. Each piece must reach 10 sigma and be sharper than the PSF, which leaves
out asteroids, satellite trails, and glints.

A ray is ``clean`` if neither its pixels nor the two rings around them touch a source, another flag, or an
edge. ``free`` is the share of the chip where a ray of its shape would be clean. Each clean ray therefore stands for
``1 / free`` rays, so long tracks, which seldom miss every source, keep their share.
"""

import argparse
import os
import pickle
import re
import tempfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, find_objects, label, map_coordinates, median_filter, uniform_filter
from shapepipe.modules.split_exp_package.readout_pickup import subtract_pickup
from shapepipe.modules.split_exp_package.serial_cti import correct_serial_cti
from shapepipe.modules.weightmask_package.weightmask import WeightMaskProcessor

NY, NX = 4612, 2048
SQUARE = np.ones((3, 3), bool)
COSMIC = 4  # weightmask's flag for cosmic rays
LOW, JOIN, HIGH, PIECE = 2.5, 5.0, 8.0, 10.0  # sigma: a ray's pixels; a piece that can be joined; a ray's peak; each piece's peak
SHARP = 1.4  # light of a pixel over the mean of its 3 x 3 pixels, averaged over a piece; a star in 0.5" seeing has 1.2
PAD = 3  # pixels around a ray that its patch keeps
TRIES = 400
COLUMNS = (
    "y x n length bend flux peak sharp coadd flagged left left1 other source edge free ra dec"
).split()


def sky_and_noise(image, ok, box=128):
    """Median sky in boxes, smoothed over 3 x 3 of them, and the noise of the chip."""
    boxes = np.where(ok, image, np.nan)[: NY // box * box].reshape(NY // box, box, NX // box, box)
    level = np.nanmedian(boxes.swapaxes(1, 2).reshape(NY // box, NX // box, -1), -1)
    level = median_filter(np.where(np.isfinite(level), level, np.nanmedian(level)), 3)
    at = np.meshgrid((np.arange(NY) + 0.5) / box - 0.5, (np.arange(NX) + 0.5) / box - 0.5, indexing="ij")
    sky = map_coordinates(level, at, order=1, mode="nearest")
    rest = (image - sky)[ok]
    return sky, 1.4826 * np.median(np.abs(rest - np.median(rest)))


def coadd_on_chip(coadd, weight, wcs, chip_wcs, x0, step=32):
    """The coadd's light at each pixel of the chip, and whether the coadd has data there."""
    grid = np.meshgrid(np.arange(0, NY + step, step), np.arange(0, NX + step, step), indexing="ij")
    sky = chip_wcs.all_pix2world(grid[1].ravel() + x0, grid[0].ravel(), 0)
    fine = np.meshgrid(np.arange(NY) / step, np.arange(NX) / step, indexing="ij")
    x, y = (map_coordinates(v.reshape(grid[0].shape), fine, order=1) for v in wcs.all_world2pix(*sky, 0))
    have = (x > 2) & (x < coadd.shape[1] - 4) & (y > 2) & (y < coadd.shape[0] - 4)
    at = [y[have], x[have]]
    light = np.zeros((NY, NX), np.float32)
    light[have] = map_coordinates(coadd, at, order=1)
    have[have] = map_coordinates((weight > 0).astype(np.uint8), at, order=0) > 0
    return light, have


def weightmask_flags(image, header, flag, weight, name, flats):
    """ShapePipe's flags for a chip."""
    with tempfile.TemporaryDirectory() as tmp:
        for kind, data in (("image", image), ("flag", flag.astype(np.int16)), ("weight", weight)):
            fits.PrimaryHDU(data, header).writeto(f"{tmp}/{kind}.fits", output_verify="silentfix")
        paths = {f"{kind}_path": f"{tmp}/{kind}.fits" for kind in ("weight", "flag")}
        out = WeightMaskProcessor(f"{tmp}/image.fits", f"{tmp}/out", name, flat_dir=flats, **paths).process()
        return fits.getdata(out["flag_path"]).astype(np.int16)


def sharpness(d, pixels):
    """Light of a pixel over the mean of its 3 x 3 pixels, averaged over the light in ``pixels``."""
    near = np.maximum(uniform_filter(np.where(d > 1, d, 1), 3), 1)
    return np.average((d / near)[pixels], weights=d[pixels])


def sharp_pieces(d, pixels):
    """The pieces of ``pixels`` that are rays: bright, sharp, and, from 12 pixels on, bright throughout, as a muon's track is."""
    pieces, n = label(pixels, SQUARE)
    d = np.maximum(d, 0)
    good = []
    for k in range(1, n + 1):
        p = pieces == k
        if d[p].max() > PIECE and sharpness(d, p) > SHARP and (p.sum() < 12 or d[p].mean() > HIGH):
            good.append(k)
    return np.isin(pieces, good)


def length_and_bend(pixels):
    """Largest distance between two pixels of a ray, plus 1, and how far the ray strays from the line between them."""
    p = np.argwhere(pixels).astype(float)
    apart = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
    i, j = np.unravel_index(apart.argmax(), apart.shape)
    line = (p[j] - p[i]) / max(apart[i, j], 1)
    return apart[i, j] + 1, np.abs((p - p[i]) @ [line[1], -line[0]]).max()


def free_share(bad, ray, rng):
    """Share of the chip where none of the pixels ``ray`` is ``bad``, from random places."""
    room = np.array(bad.shape) - ray.max(0)
    at = ray[None] + rng.integers(0, room, (TRIES, 2))[:, None]
    return (~bad[at[..., 0], at[..., 1]]).all(1).mean() * np.prod(room / np.array(bad.shape))


def rays_of_chip(image, header, flag, weight, name, tile, flats):
    """What the chip is like, a row of `COLUMNS` for each ray, and each ray's patch: light, pixels, flags."""
    x0 = (image.shape[1] - NX) // 2
    chip_wcs, cut = WCS(header), np.s_[:NY, x0 : x0 + NX]
    light, have = coadd_on_chip(*tile, chip_wcs, x0)
    if have.mean() < 0.03:
        return None
    flags = weightmask_flags(image, header, flag, weight, name, flats)[cut]
    image = image[cut].astype(np.float32)
    ok = (flags == 0) & (image > 0) & (image < 30000)
    sky, rms = sky_and_noise(image, ok & (np.abs(light) < np.percentile(np.abs(light[have]), 60) + 1e-3))
    d = (image - sky) / rms

    # The coadd in the chip's units, from its brighter pixels but not the brightest: those hold bleed trails of other exposures.
    low, high = np.percentile(light[ok & have], (98, 99.3))
    middle = ok & have & (light > low) & (light < high)
    scale = np.median(d[middle] / light[middle])
    light = light * scale

    d3, light3 = uniform_filter(np.where(flags == 0, d, np.minimum(d, 1e4)), 3), uniform_filter(light, 3)
    lit = binary_dilation(light3 > 0.5, SQUARE, iterations=2)
    source = binary_dilation((light3 > 0.5) & (d3 < 2.5 * light3), SQUARE, iterations=2)
    above = (d > LOW) & have & ~source
    piece, n = label(above, SQUARE)
    top = np.zeros(n + 1)
    np.maximum.at(top, piece[above], d[above])
    joined = (top >= JOIN) | (np.bincount(piece.ravel()) >= 4)
    joined[0] = False
    above = joined[piece]
    rays = np.where(above, label(binary_dilation(above, SQUARE, iterations=2), SQUARE)[0], 0)

    other = (flags & ~COSMIC) != 0
    bad = lit | other | ~have
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    rows, patches = [], []
    for k, (sy, sx) in enumerate(find_objects(rays), 1):
        box = np.s_[max(sy.start - PAD, 0) : sy.stop + PAD, max(sx.start - PAD, 0) : sx.stop + PAD]
        v, whole = d[box].astype(float), rays[box] == k
        if v[whole].max() < HIGH or whole.sum() > 3000:
            continue
        ray = sharp_pieces(v, whole)
        if not ray.any():
            continue
        soft = (whole & ~ray).sum()
        f, wide = flags[box], binary_dilation(ray, SQUARE, iterations=2)
        cosmic = (f & COSMIC) != 0
        out, far = ray & (f == 0), ray & (f == 0) & ~binary_dilation(cosmic, SQUARE)
        where = far if far.any() else ray
        y, x = (np.average(c, weights=np.maximum(v[where], 0.01)) for c in np.nonzero(where))
        ra, dec = chip_wcs.all_pix2world(x + box[1].start + x0, y + box[0].start, 0)
        rows.append([
            box[0].start, box[1].start, ray.sum(), *length_and_bend(ray), v[ray].sum(), v[ray].max(), sharpness(v, ray),
            light[box][ray].sum(), (cosmic & ray).sum(), v[out].sum(), v[far].sum(),
            (other[box] & wide).sum() + soft * (soft > 8), (lit[box] & wide).sum(), (~have[box] & wide).sum(),
            free_share(bad, np.argwhere(wide), rng), ra, dec,
        ])  # fmt: skip
        patches.append((v.astype(np.float16), ray, f))
    info = dict(
        name=name, rms=float(rms), scale=float(scale), free=float((~bad).mean()), exptime=float(header["EXPTIME"]),
        flagged=int(((flags & COSMIC) != 0).sum()), islands=int(label((flags & COSMIC) != 0, SQUARE)[1]),
        usable=float((~other).mean()),
    )  # fmt: skip
    return info, np.array(rows, float).reshape(-1, len(COLUMNS)), patches


def rays_of_exposure(task):
    """`rays_of_chip` for every chip of an exposure that covers the tile."""
    exposure, files, flats = task
    with fits.open(files[0], memmap=False) as f:
        headers, chips = [h.header.copy() for h in f[1:41]], [h.data.astype(np.int16) for h in f[1:41]]
    subtract_pickup(chips)
    correct_serial_cti(chips)
    found = []
    with fits.open(files[1], memmap=False) as flags, fits.open(files[2], memmap=False) as weights:
        for i, (chip, header) in enumerate(zip(chips, headers)):
            corners = WCS(header).all_pix2world([32, 2080, 32, 2080, 1056], [0, 0, NY, NY, NY / 2], 0)
            x, y = TILE[2].all_world2pix(*corners, 0)
            if x.max() > 300 and x.min() < 9700 and y.max() > 300 and y.min() < 9700:
                found.append(rays_of_chip(chip, header, flags[i + 1].data, weights[i + 1].data, f"-{exposure}-{i}", TILE, flats))
    print(exposure, len(found), "chips", flush=True)
    return [r for r in found if r]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tile")
    parser.add_argument("out")
    parser.add_argument("--flats", required=True, help="ShapePipe's directory of master flats")
    parser.add_argument("--exposures", nargs="*", default=[], help="directories that hold the exposures and the coadds")
    parser.add_argument("--sim", default="", help="images/ directory of a drawn arm with cosmic rays")
    parser.add_argument("-j", type=int, default=8)
    args = parser.parse_args()
    on_disk = lambda name: next(p for d in args.exposures if (p := Path(d) / name).exists())
    if args.sim:
        clean = Path(args.sim.replace("-rays/", "/"))
        coadd, weight = (clean / f"SP_tiles/CFIS_simu_{k}-{args.tile.replace('.', '-')}.fits" for k in ("image", "weight"))
        files = lambda e: [f"{args.sim}/SP_exp/simu_{k}-{e}.fits" for k in ("image", "flag", "weight")]
    else:
        coadd, weight = on_disk(f"CFIS.{args.tile}.r.fits"), on_disk(f"CFIS.{args.tile}.r.weight.fits.fz")
        files = lambda e: [on_disk(f"{e}p.{k}fits.fz") for k in ("", "flag.", "weight.")]
    with fits.open(coadd, memmap=False) as f:
        hdu = f[0] if f[0].data is not None else f[1]
        header, light = hdu.header, hdu.data.astype(np.float32)
    with fits.open(weight, memmap=False) as f:
        TILE = light, next(h.data for h in f if h.data is not None).astype(np.float32), WCS(header)
    exposures = sorted({e for line in header["HISTORY"] for e in re.findall(r"(\d{7})p?\.fits", str(line))})
    with Pool(args.j) as pool:
        chips = [r for c in pool.imap_unordered(rays_of_exposure, [(e, files(e), args.flats) for e in exposures]) for r in c]
    with open(args.out, "wb") as f:
        pickle.dump(dict(tile=args.tile, columns=COLUMNS, chips=chips), f)
    print(args.tile, len(chips), "chips,", sum(len(rows) for _, rows, _ in chips), "rays")
