"""Draw a block's tiles in another band, as the coadd that ShapePipe's photometry reads.

    draw_coadd.py BLOCK.json TRUTH.npz OUT --bands u g i z --donor 254.289 --real TILES --catalogue final_cat.hdf5 -j 16

`draw.py` draws the r exposures of the same block and truth. Here every galaxy and star keeps its place, shape and
shear, and takes its own magnitude in the band (SKiLLS, TRILEGAL). Each is drawn with a PSF image of its own, not by
`narcissus.images.chip`, whose PSF is a polynomial over the image: a coadd's PSF jumps where its exposures end. OUT/<arm>/bands gets the survey's file names: MegaCam u
and Pan-STARRS i with a weight, Hyper Suprime-Cam (HSC) g and z with a mask and a variance plane.

A real tile, the donor, gives each band what the sky gave it, pixel for pixel:
- the PSF at every object: HSC's own coadd PSF for g and z, a smooth fit to stacked stars for u and i;
- the depth across the tile, unusable pixels, and how the noise of neighboring pixels is correlated;
- photon noise of the objects, correlated like the rest, and what the survey's weights make of bright pixels: nothing in u, their photon noise in
  g and z, and far more than that in i, where Pan-STARRS weights drop wherever the image is steep, up to 200-fold in a star.
The noise is the same in every arm. Galactic extinction is left out, so run the photometry with `dust_scale: 0`."""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import galsim
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace

from block import K, tile_header
from draw import arms_of
from narcissus.images.chip import MARGIN as REACH, STAMPS, pin_worker, stamp_index
from narcissus.images.morphology import band_bulge_fraction
from shapepipe.modules.tractor_package import tile as survey
from shapepipe.modules.tractor_package.constants import BAND_ZP
from truth import tangent_plane

N = 10000  # tile side, pixels
PATCH, CELL, MARGIN = 1250, 100, 260  # pixels: one task, faint galaxies sharing a PSF, light over a task's edge
SKILLS = os.environ.get("SKILLS", "/n17data/cdaley/scratch/zslice/skills/galaxies/skills_v07Ds_input_part*.feather")
HSC = ("g", "z")
SKY_I = 19.4  # sky brightness of Pan-STARRS i, AB mag per square arcsec; an assumption good to about 0.4 mag


# What the donor's coadd is like ---------------------------------------------------------------------------------------


class StackedPsf:
    """PSF of a coadd without a PSF model: ShapePipe's stacks of the stars nearest each of 10 x 10 cells, each pixel a quadratic in position."""

    def __init__(self, image, ivar, x, y):
        stacks, n = survey.nearest_star_psfs(image, ivar, x, y)[0], survey.PSF_CELLS
        at = (np.arange(n * n) % n + 0.5) / n, (np.arange(n * n) // n + 0.5) / n
        self.basis = np.linalg.lstsq(self.terms(*at), stacks.reshape(n * n, -1), rcond=None)[0].reshape(6, *stacks.shape[1:])

    @staticmethod
    def terms(u, v):
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)

    def evaluate(self, x, y):
        p = np.tensordot(self.terms(np.float64(x / N), np.float64(y / N)), self.basis, 1)
        return p / p.sum()


class HscPsf:
    """The PSF model inside an HSC coadd, read in each process that asks."""

    def __init__(self, path):
        self.path, self.model = path, None

    def evaluate(self, x, y):
        if self.model is None:
            from shapepipe.utilities.hsc import HscCoaddPsf

            self.model = HscCoaddPsf(self.path)
        return self.model.evaluate(x, y, 51)


def pixel_correlation(image, sky, n=3):
    """Variance and correlation of the noise at lags up to ``n`` pixels; what is left at 4 and 5 is faint sources."""
    v = np.where(sky, image, 0.0).astype("f4")
    width = v.shape[1]

    def pair(j, i):
        return (slice(j, None), slice(max(i, 0), width + min(i, 0))), (slice(None, len(v) - j), slice(max(-i, 0), width - max(i, 0)))

    cov = {}
    for j in range(6):
        for i in range(-5, 6):
            a, b = pair(j, i)
            cov[j, i] = cov[-j, -i] = float((v[a] * v[b]).sum(dtype=float) / (sky[a] & sky[b]).sum())
    floor = np.mean([c for (j, i), c in cov.items() if max(abs(j), abs(i)) > n])
    near = {k: c - floor for k, c in cov.items() if max(map(abs, k)) <= n}
    return near[0, 0], {k: c / near[0, 0] for k, c in near.items()}


def steepness(image):
    """Slope and curvature of an image, in counts per pixel: the variance in Pan-STARRS weights follows it, for stars and galaxies alike."""
    return np.hypot(gaussian_gradient_magnitude(image, 1.0), gaussian_laplace(image, 1.0))


def read_donor(real, tile, band, catalogue):
    """Depth, unusable pixels, noise correlation, photon noise and PSF of one real coadd."""
    import h5py

    with h5py.File(catalogue) as f:
        first = np.unique(f["NUMBER"][:], return_index=True)[1]
        cat = {k: f[k][:][first] for k in ("XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "FLUX_RADIUS", "FLAGS")}
    r, w, header, good = survey.load_band_image(tile, "r", [real])
    smooth = gaussian_filter(survey.calibrate_band(r, w, good)[0], 2.0)
    limit = 1.4826 * np.median(np.abs(smooth - np.median(smooth)))
    sky = ~binary_dilation(smooth - np.median(smooth) > 2 * limit, iterations=6)

    image, weight, own, good = survey.load_band_image(tile, band, [real])
    path, gain = survey.find_band_files(tile, band, [real])[0], own.get("GAIN")
    bad = weight <= 0
    x, y = survey.pixel_xy(header, cat["XWIN_WORLD"], cat["YWIN_WORLD"])
    stars = survey.select_stars(cat["MAG_AUTO"], cat["FLUX_RADIUS"], cat["FLAGS"], x, y)[0]
    image, ivar, _ = survey.calibrate_band(image, weight.copy(), good)
    psf = HscPsf(path) if band in HSC else StackedPsf(image, ivar, x[stars], y[stars])

    # The survey's variance on empty sky, in cells of 100 pixels, then every pixel's.
    sky &= ~bad
    variance = np.where(bad, 0, 1 / np.where(bad, 1, weight))
    cells = np.where(sky, variance, np.nan).reshape(N // CELL, CELL, N // CELL, CELL).transpose(0, 2, 1, 3).reshape(N // CELL, N // CELL, -1)
    with np.errstate(all="ignore"):
        depth = np.nanmedian(cells, -1)
    depth[~np.isfinite(depth)] = np.nanmedian(depth)
    at = (np.arange(N) + 0.5) / CELL - 0.5
    depth = np.stack([np.interp(at, np.arange(N // CELL), c) for c in np.stack([np.interp(at, np.arange(N // CELL), row) for row in depth]).T], 1)
    # What a source adds to the survey's variance, by its brightness in the pixel, and the photon noise of one count.
    level, excess = image / np.sqrt(depth), variance - depth
    steps = [5, 10, 20, 50, 100, 200, 300, 500, 1000, 5000]
    pixels = [~bad & (level > a) & (level < b) for a, b in zip(steps, steps[1:])]
    counts, added = (np.array([0, *(np.median(v[k]) for k in pixels)]) for v in (image, excess))
    per_count = 1 / gain if band == "u" else np.nanmin(added[1:] / counts[1:])
    if band == "i":
        steep, cores = steepness(image), np.zeros((N, N), bool)
        clean = (cat["FLAGS"] == 0) & (cat["MAG_AUTO"] > 18) & (cat["MAG_AUTO"] < 23)
        cores[np.clip(np.rint(y[clean]).astype(int), 0, N - 1), np.clip(np.rint(x[clean]).astype(int), 0, N - 1)] = True
        cores = binary_dilation(cores, iterations=5) & ~bad
        steps = [4, 7, 12, 20, 35, 60, 100, 170, 1000]
        pixels = [cores & (steep > a) & (steep < b) for a, b in zip(steps, steps[1:])]
        counts, added = (np.array([0, *(np.median(v[k]) for k in pixels)]) for v in (steep, excess))
    scale, correlation = pixel_correlation(np.clip(image / np.sqrt(depth), -5, 5), sky)
    if band == "i":  # the weights hide the photon noise; the sky's own noise and brightness give it
        per_count = np.median(depth) * scale / (10 ** (-0.4 * (SKY_I - BAND_ZP["i"])) * survey.PIX_SCALE**2)
    return dict(path=str(path), psf=psf, depth=depth.astype("f4"), bad=bad, scale=scale, correlation=correlation, per_count=per_count, in_weight=(counts, added))


def correlated_noise(rng, correlation):
    """Gaussian noise of unit variance with the given correlation between pixels."""
    from scipy.fft import irfft2, rfft2

    c = np.zeros((N, N), "f4")
    for k, v in correlation.items():
        c[k] = v
    power = np.sqrt(np.maximum(rfft2(c).real, 0))
    out = irfft2(rfft2(rng.standard_normal((N, N), "f4")) * power, s=(N, N))
    return (out / out.std()).astype("f4")


# The objects ----------------------------------------------------------------------------------------------------------


def galaxy_magnitudes(index, bands):
    import pyarrow.feather as feather

    out = {b: np.full(len(index), np.nan, "f4") for b in bands}
    for path in sorted(glob.glob(SKILLS)):
        t = feather.read_table(path, columns=["index", *(f"{b}_SDSS_apparent_corr" for b in bands)])
        k = t["index"].to_numpy()
        order = np.argsort(k)
        at = order[np.clip(np.searchsorted(k, index, sorter=order), 0, len(k) - 1)]
        hit = k[at] == index
        for b in bands:
            out[b][hit] = t[f"{b}_SDSS_apparent_corr"].to_numpy()[at[hit]]
    return out


def star_magnitudes(r, bands, cfg):
    """Each star's colors are those of a TRILEGAL star of its r magnitude, from the field its magnitude came from."""
    import pyarrow.feather as feather

    pops = np.load(cfg["star_magnitudes"])
    field = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    t = feather.read_table(f"{K}/kit/skills/stars/trilegal_9band_{field}_10deg2_default.feather").sort_by("r")
    at = np.clip(np.searchsorted(t["r"].to_numpy(), r) + np.random.default_rng([cfg["seed"], 3]).integers(-20, 21, len(r)), 0, t.num_rows - 1)
    column = lambda b: t["Z" if b == "z" else b].to_numpy()[at]
    return {b: r + column(b) - column("r") for b in bands}


def galaxies_of(truth, layers, parts, component=None):
    """Position and shape of every galaxy in one arm: a layer moves its own slice of redshift, or all galaxies.

    ``component`` selects total catalog shape (``None``), ``"disk"`` (``DISK_G*``), or ``"bulge"`` (``BG*``).
    """
    out = np.zeros((4, len(truth["gal_MAG"])))
    for part in parts:
        columns, only = layers[part]
        mine = slice(None) if only is None else truth["gal_SLICE"] == only
        if component == "disk":
            cols = [columns[0], columns[1], f"DISK_{columns[2]}", f"DISK_{columns[3]}"]
        elif component == "bulge":
            cols = [columns[0], columns[1], f"B{columns[2]}", f"B{columns[3]}"]
        else:
            cols = columns
        for v, c in zip(out, cols):
            v[mine] = truth[f"gal_{c}"][mine]
    return out


# Drawing --------------------------------------------------------------------------------------------------------------


def start(psf):
    global PSF
    PSF = psf
    pin_worker()


def patch(task):
    """Light of the objects centred in one square of the tile, for every arm: ``(corner, {arm: canvas})``."""
    header, x0, y0, (sx, sy, sf), gal, arms = task
    n = PATCH + 2 * MARGIN
    from narcissus.images.fast_jax import render_batch

    jac = galsim.GSFitsWCS(header=header).local(galsim.PositionD(x0 + PATCH / 2, y0 + PATCH / 2)).getMatrix().astype("f4")
    cells = {}

    def psfs_of(x, y, own):
        def at(a, b):
            return PSF.evaluate(np.clip(a, 0, N - 1), np.clip(b, 0, N - 1))

        stamps = []
        for a, b, o in zip(x, y, own):
            if not o:
                a, b = (np.floor(a / CELL) + 0.5) * CELL, (np.floor(b / CELL) + 0.5) * CELL
                if (a, b) not in cells:
                    cells[a, b] = at(a, b)
            stamps.append(at(a, b) if o else cells[a, b])
        size = next(len(s) for s in stamps if s is not None)
        seen = np.array([s is not None for s in stamps])  # no HSC exposure covers the others
        return np.array([np.zeros((size, size)) if s is None else s for s in stamps], "f4"), seen

    def draw(canvas, x, y, flux, psfs, size, sersic):
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        for s, (side, fft) in enumerate(STAMPS):
            todo, nb = np.flatnonzero((size == s) & (flux > 0)), 64 >> (2 * s)
            for k in range(0, len(todo), nb):
                i = todo[k : k + nb]
                j = np.resize(i, nb)
                f = lambda v: np.asarray(v[j], "f4")
                stamps = np.asarray(render_batch(f(flux), f(x - ix), f(y - iy), f(psfs), None if sersic is None else tuple(f(v) for v in sersic),
                                                 np.broadcast_to(jac, (nb, 2, 2)), nx=side, ny=side, fft_size=fft))
                h = side // 2
                for q, a in zip(stamps, i):
                    r, c = iy[a] - y0 + MARGIN - h, ix[a] - x0 + MARGIN - h
                    r0, r1, c0, c1 = max(r, 0), min(r + side, n), max(c, 0), min(c + side, n)
                    canvas[r0:r1, c0:c1] += q[r0 - r : r1 - r, c0 - c : c1 - c]

    base = np.zeros((n, n), "f4")
    if len(sx):
        p, seen = psfs_of(sx, sy, np.ones(len(sx), bool))
        draw(base, sx, sy, seen * sf, p, np.zeros(len(sx)), None)
    out = {arm: base.copy() for arm in arms}
    if len(gal["flux"]):
        x, y, _, _ = gal[arms[0]]
        p, seen = psfs_of(x, y, gal["bright"])
        for arm in arms:
            x, y, g1, g2 = gal[arm]
            if "bf" in gal:
                bg1, bg2 = gal[f"b_{arm}"]
                draw(out[arm], x, y, seen * gal["flux"] * (1.0 - gal["bf"]), p, gal["size"], (gal["d_hlr"], gal["d_n"], g1, g2))
                draw(out[arm], x, y, seen * gal["flux"] * gal["bf"], p, gal["size"], (gal["b_hlr"], gal["b_n"], bg1, bg2))
            else:
                draw(out[arm], x, y, seen * gal["flux"], p, gal["size"], (gal["hlr"], gal["n"], g1, g2))
    return x0, y0, out


def draw_light(pool, cfg, k, truth, arms, layers, gal_mag, star_mag, band, single_component=False):
    """Noiseless image of tile ``k`` in every arm."""
    header = tile_header(cfg["tiles"][k])[0]
    wcs, plane = WCS(header), tangent_plane(*truth["centre"])
    pixel = lambda x, y: wcs.all_world2pix(plane.all_pix2world(np.stack([x, y], 1).astype(float) / 3600, 0), 0).T
    centre = plane.all_world2pix([cfg["tile_centres"][k]], 0)[0] * 3600
    near = lambda x, y: np.flatnonzero((np.abs(x - centre[0]) < 960) & (np.abs(y - centre[1]) < 960))
    flux = lambda m: 10 ** (-0.4 * (m - BAND_ZP[band]))
    i = near(truth["gal_X0"], truth["gal_Y0"])
    r, hlr = truth["gal_MAG"][i], truth["gal_HLR"][i]
    use_bd = ("gal_BULGE_FRAC" in truth) and not single_component
    if use_bd:
        d_hlr, b_hlr = truth["gal_DISK_HLR"][i], truth["gal_BULGE_HLR"][i]
        gal = dict(
            flux=flux(gal_mag[i]), bright=(r < 25) | (gal_mag[i] < 24.5),
            bf=band_bulge_fraction(truth["gal_BULGE_FRAC"][i], band).astype("f4"),
            d_hlr=d_hlr, b_hlr=b_hlr, d_n=truth["gal_DISK_N"][i], b_n=truth["gal_BULGE_N"][i],
            size=stamp_index(np.minimum(r, gal_mag[i]), np.maximum(d_hlr, b_hlr)),
        )
    else:
        gal = dict(flux=flux(gal_mag[i]), bright=(r < 25) | (gal_mag[i] < 24.5), hlr=hlr, n=truth["gal_N"][i],
                   size=stamp_index(r, hlr))
    for arm, (parts, _) in arms.items():
        x, y, g1, g2 = galaxies_of(truth, layers, parts, component="disk" if use_bd else None)[:, i]
        gal[arm] = np.stack([*pixel(x, y), g1, g2])
        if use_bd:
            _, _, bg1, bg2 = galaxies_of(truth, layers, parts, component="bulge")[:, i]
            gal[f"b_{arm}"] = np.stack([bg1, bg2])
    i = near(truth["star_X"], truth["star_Y"])
    stars = np.stack([*pixel(truth["star_X"][i], truth["star_Y"][i]), flux(star_mag[i])])

    # An object belongs to one patch in every arm: that of its place in the first.
    def patch_of(x, y):
        on = (np.abs(x - N / 2) < N / 2 + REACH) & (np.abs(y - N / 2) < N / 2 + REACH)
        return np.where(on, np.clip(x // PATCH, 0, 7) + 8 * np.clip(y // PATCH, 0, 7), -1)

    names = list(arms)
    gi, si = patch_of(*gal[names[0]][:2]), patch_of(*stars[:2])
    tasks = [(header, b % 8 * PATCH, b // 8 * PATCH, stars[:, si == b], {q: v[..., gi == b] for q, v in gal.items()}, names) for b in range(64)]
    full = {arm: np.zeros((N + 2 * MARGIN,) * 2, "f4") for arm in names}
    for x0, y0, light in pool.map(patch, tasks):
        for arm in names:
            full[arm][y0 : y0 + PATCH + 2 * MARGIN, x0 : x0 + PATCH + 2 * MARGIN] += light[arm]
    return header, {arm: f[MARGIN:-MARGIN, MARGIN:-MARGIN] for arm, f in full.items()}, (gi >= 0).sum()


def write(out, tile, band, header, image, donor, variance):
    """The band's files, named and laid out as the survey's."""
    out.mkdir(parents=True, exist_ok=True)
    keys = "EQUINOX RADESYS CTYPE1 CUNIT1 CRVAL1 CRPIX1 CD1_1 CD1_2 CTYPE2 CUNIT2 CRVAL2 CRPIX2 CD2_1 CD2_2".split()
    wcs = fits.Header([(k, header[k]) for k in keys])
    path = out / survey.band_filenames(tile, band)[0]
    if band in HSC:
        mask = donor["bad"].astype("i4")
        planes = fits.Header([*wcs.cards, ("MP_BAD", 0)])
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, wcs), fits.ImageHDU(mask, planes), fits.ImageHDU(variance, wcs)]).writeto(path, overwrite=True)
    else:
        fits.PrimaryHDU(image, wcs).writeto(path, overwrite=True)
        fits.PrimaryHDU(np.where(donor["bad"], 0, 1 / variance).astype("f4"), wcs).writeto(path.with_suffix(".weight.fits"), overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("out", type=Path)
    p.add_argument("--bands", nargs="+", default=["u", "g", "i", "z"])
    p.add_argument("--arms", nargs="+", help="draw only these")
    p.add_argument("--donor", required=True, help="real tile that gives PSF and noise")
    p.add_argument("--real", required=True, help="directory of the real tiles' coadds")
    p.add_argument("--catalogue", required=True, help="the donor's final_cat from ShapePipe, for its stars")
    p.add_argument("--single-component", action="store_true", help="draw single-Sérsic galaxies even if truth carries bulge+disk columns")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    cfg, truth = json.load(open(a.block)), dict(np.load(a.truth))
    layers, arms = arms_of(truth, a.arms)
    missing_gal = [b for b in a.bands if f"gal_MAG_{b}" not in truth]
    gal_mag = {b: truth[f"gal_MAG_{b}"] for b in a.bands if f"gal_MAG_{b}" in truth}
    if missing_gal:
        gal_mag |= galaxy_magnitudes(truth["gal_SKILLS_INDEX"], missing_gal)
    missing_star = [b for b in a.bands if f"star_MAG_{b}" not in truth]
    star_mag = {b: truth[f"star_MAG_{b}"] for b in a.bands if f"star_MAG_{b}" in truth}
    if missing_star:
        star_mag |= star_magnitudes(truth["star_MAG"], missing_star, cfg)
    for band in a.bands:
        donor = read_donor(a.real, a.donor, band, a.catalogue)
        print(f"{band}: {Path(donor['path']).name}, sky rms {np.median(donor['depth']) ** 0.5:.3f} in the weights, {donor['scale'] ** 0.5:.3f} times that in the pixels, "
              f"correlation with the next pixel {donor['correlation'][0, 1]:.3f}, photon noise {donor['per_count']:.4f} per count, "
              f"variance added at {'steepness' if band == 'i' else 'counts'} {np.round(donor['in_weight'][0], 1)}: {np.round(donor['in_weight'][1], 3)}, unusable {donor['bad'].mean():.4f}", flush=True)
        with ProcessPoolExecutor(a.j, mp_context=get_context("spawn"), initializer=start, initargs=(donor["psf"],)) as pool:
            for k, tile in enumerate(cfg["tiles"]):
                header, light, n = draw_light(pool, cfg, k, truth, arms, layers, gal_mag[band], star_mag[band], band,
                                              single_component=a.single_component)
                rng = np.random.default_rng([cfg["seed"], k, ord(band)])
                sky = correlated_noise(rng, donor["correlation"]) * np.sqrt(donor["depth"] * donor["scale"])
                photons = correlated_noise(rng, donor["correlation"])
                for arm in arms:
                    steps = steepness(light[arm]) if band == "i" else light[arm]
                    noise = sky + photons * np.sqrt(np.maximum(light[arm], 0) * donor["per_count"])
                    write(a.out / arm / "bands", tile, band, header, (light[arm] + noise).astype("f4"), donor,
                          (donor["depth"] + np.interp(steps, *donor["in_weight"])).astype("f4"))
                print(f"{band} {tile}: {n} galaxies in {len(arms)} arms", flush=True)
