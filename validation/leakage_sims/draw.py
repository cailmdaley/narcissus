"""Draw one block in every arm of its truth file and leave it as ShapePipe's image-simulation input.

    draw.py BLOCK.json TRUTH.npz PRIOR.npz OUT -j 64 [--arms z1p z1m] [--delivered RAYS.npz]

An arm is a sum of galaxy layers under a noise sign (`truth.py`). A layer is some of the galaxies at
one set of positions and shapes; each is drawn once, so arms that differ in one layer cost only that one.
An arm takes about 1.5 GB per exposure; --arms draws some of them, for a disk that cannot hold all.
Stars are the same in every arm, and flipped noise keeps its sign within 26 pixels of every star
brighter than r = 22.5, so the PSF fits agree.

The true PSF of each exposure is its real PSFEx model times one random draw of that model's error,
conditional on the exposure's held-out stars (`narcissus.images.psf.residual_draw`); every galaxy and
star gets the PSF of its own position. OUT/truepsf/<exposure>.npz keeps what `true_psf` needs to
evaluate it anywhere. Geometry, zero points and flag maps are the real exposure's. The noise is Gaussian,
with the variance of the chip's sky plus that of each arm's own light at the amplifier's gain; every
pixel has one random number, shared by all arms.

--delivered draws exposures as CFHT delivers them (`narcissus.images.delivered`), with a sky level that
explains the exposure's noise, and each arm a second time as ARM-rays, with cosmic rays from the library.
The tile of ARM-rays is that of ARM: free of cosmic rays, as if the coadd had masked them all."""
import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import current_process, get_context
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import galsim
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from block import K, NX, NY, OVERSCAN, chip_header, tile_header
from fit_residual_prior import load
from narcissus.images.delivered import amplifiers, as_delivered, cosmic_rays, sky_level
from narcissus.images.pairing import noise_sign
from narcissus.images.psf.residual_draw import ResidualPrior, draw_residual_grids
from narcissus.images.psf.star_residuals import interp_grid
from truth import tangent_plane

MARGIN = 128  # pixels off the chip from which objects still leave light on it
STAR_MAG, STAR_RADIUS = 22.5, 26
CELLS = (4, 8)  # chip cells sharing one WCS Jacobian
STAMPS = ((65, 128), (129, 256), (255, 512))  # stamp side, FFT side


def exposure_sky(cfg, exp, heads):
    """Sky level [ADU] of an exposure, zero for images without one: the median of what its chips' noise asks for."""
    return float(np.median([sky_level(rms, *amplifiers(h)) for rms, h in zip(cfg["rms"][exp], heads)])) if cfg["rays"] else 0.0


def read_psfex(raw):
    """A real PSFEx model as (basis images, polynomial zero points and scales on trimmed pixels, passes ShapePipe's gate).

    None for a chip with so few stars that PSFEx lowered the polynomial's degree; those fail the gate too."""
    hdu = fits.HDUList.fromstring(raw.tobytes())[1]
    h = hdu.header
    if h["POLDEG1"] != 2:
        return None
    assert h["PSF_SAMP"] == 1.0
    basis = np.asarray(hdu.data["PSF_MASK"][0], np.float32)
    frame = [h["POLZERO1"] - OVERSCAN, h["POLSCAL1"], h["POLZERO2"], h["POLSCAL2"]]
    return basis, frame, h["ACCEPTED"] >= 22 and h["CHI2"] <= 2


def psfex_poly(frame, x1, y1):
    """PSFEx's polynomial terms 1, x, x^2, y, xy, y^2 at 1-based pixels."""
    x, y = (np.asarray(x1) - frame[0]) / frame[1], (np.asarray(y1) - frame[2]) / frame[3]
    return np.stack([np.ones_like(x), x, x * x, y, x * y, y * y], 1)


def true_psf(psf, ccd, x1, y1):
    """The PSF the images were drawn with: polynomial terms and ``(g1, g2, dT/T)`` at 1-based pixels."""
    return psfex_poly(psf["frame"][ccd], x1, y1), interp_grid(psf["grids"][ccd], x1, y1)


def exposure_psf(exp, cfg, prior, stars):
    """Real PSFEx models of an exposure (a failed chip takes the nearest good one's) and one draw of their error."""
    kit = np.load(f"{K}/kit/exp/{exp}.npz")
    heads = [chip_header(t) for t in kit["heads"][1:]]
    wcs = [WCS(h) for h in heads]
    models = [read_psfex(kit[f"psf{c}"]) if f"psf{c}" in kit.files and kit[f"psf{c}"].size else None for c in range(40)]
    good = [c for c in range(40) if models[c] and models[c][2]]
    centre = np.array([w.all_pix2world([[NX / 2, NY / 2]], 1)[0] for w in wcs])
    plane = tangent_plane(*centre.mean(0))
    at = plane.all_world2pix(centre, 0)
    source = np.array([good[int(np.argmin(np.hypot(*(at[good] - at[c]).T)))] for c in range(40)])

    def focal(w):
        return lambda x, y: plane.all_world2pix(w.all_pix2world(np.stack([x, y], 1), 1), 0) * 60.0

    m = (stars["exposure"] == int(exp)) & np.isin(stars["ccd"], good)
    grids = draw_residual_grids({k: stars[k][m] for k in ("x1", "y1", "ccd", "snr", "d")}, {c: focal(w) for c, w in enumerate(wcs)},
                                tuple(ResidualPrior(**json.loads(str(prior[f"prior_{k}"]))) for k in "et"),
                                static=dict(enumerate(prior["static"])), seed=[cfg["seed"], int(exp), 7])
    return dict(basis=np.stack([models[c][0] for c in source]), frame=np.array([models[c][1] for c in source]),
                grids=np.stack([grids[c] for c in range(40)]).astype("f4"), source=source, n_stars=m.sum())


def on_chip(wcs, plane, x, y):
    """Objects near one chip, from tangent-plane arcsec: their indices and 1-based pixels."""
    edge = plane.all_world2pix(wcs.all_pix2world([[1, 1], [NX, 1], [1, NY], [NX, NY]], 1), 0) * 3600
    lo, hi = edge.min(0) - 30, edge.max(0) + 30
    i = np.flatnonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))
    px, py = wcs.all_world2pix(plane.all_pix2world(np.stack([x[i], y[i]], 1).astype(float) / 3600, 0), 1).T
    ok = (px > 1 - MARGIN) & (px < NX + MARGIN) & (py > 1 - MARGIN) & (py < NY + MARGIN)
    return i[ok], px[ok], py[ok]


def add_stamps(canvas, stamps, ix, iy):
    half = stamps.shape[1] // 2
    for s, x0, y0 in zip(stamps, ix - 1 - half, iy - 1 - half):
        xl, xh, yl, yh = max(0, x0), min(NX, x0 + s.shape[1]), max(0, y0), min(NY, y0 + s.shape[0])
        if xl < xh and yl < yh:
            canvas[yl:yh, xl:xh] += s[yl - y0 : yh - y0, xl - x0 : xh - x0]


class ChipDrawer:
    """Draws objects on one chip, each with the true PSF at its position."""

    def __init__(self, psf, ccd, header):
        from narcissus.images.fast_jax import psf_basis_kspace

        self.psf, self.ccd = psf, ccd
        w = galsim.GSFitsWCS(header=header)
        centres = [np.array([[w.local(galsim.PositionD((i + 0.5) * NX / CELLS[0], (j + 0.5) * NY / CELLS[1])).getMatrix()
                              for i in range(CELLS[0])] for j in range(CELLS[1])])]
        self.jac = centres[0].astype(np.float32)
        middle = w.local(galsim.PositionD(NX / 2, NY / 2)).getMatrix()
        self.basis_k = {f: psf_basis_kspace(psf["basis"][ccd].astype(np.float32), middle, f) for _, f in STAMPS}

    def add(self, canvas, x, y, flux, size, sersic=None, batch=128):
        """Add objects at 1-based pixels ``x, y``; ``size`` indexes `STAMPS`; ``sersic = (hlr, n, g1, g2)``."""
        from narcissus.images.fast_jax import psf_basis_coefficients, render_batch_psf_basis

        poly, distortion = true_psf(self.psf, self.ccd, x, y)
        coef = psf_basis_coefficients(self.psf["basis"][self.ccd].sum((1, 2)), poly, distortion).astype(np.float32)
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        cell = (np.clip((y / NY * CELLS[1]).astype(int), 0, CELLS[1] - 1), np.clip((x / NX * CELLS[0]).astype(int), 0, CELLS[0] - 1))
        jac = self.jac[cell]
        for s, (side, fft) in enumerate(STAMPS):
            todo = np.flatnonzero(size == s)
            nb = batch >> (2 * s)
            for k in range(0, len(todo), nb):
                i = todo[k : k + nb]
                j = np.resize(i, nb)  # a fixed batch length compiles once; the repeats are dropped below
                f = lambda v: np.asarray(v[j], np.float32)
                stamps = render_batch_psf_basis(f(flux), f(x - ix), f(y - iy), coef[j], self.basis_k[fft],
                                                None if sersic is None else tuple(f(v) for v in sersic), jac[j],
                                                nx=side, ny=side, fft_size=fft)
                add_stamps(canvas, np.asarray(stamps)[: len(i)], ix[i], iy[i])


def start_worker(path, wanted):
    """Pin a worker to one core, which also keeps XLA from opening a thread per core of the node in each, and load the input catalogue."""
    global TRUTH, LAYERS, ARMS
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[current_process()._identity[0] % len(cores)]})
    TRUTH = dict(np.load(path))
    LAYERS, ARMS = arms_of(TRUTH, wanted)


def arms_of(truth, wanted=None):
    """The arms of a truth file (or those ``wanted``) and the layers they need:
    ``{layer: (columns, slice or None)}, {arm: (layers, noise sign)}``."""
    d = json.loads(str(truth["arms"]))
    arms = {arm: d["arms"][arm] for arm in wanted or d["arms"]}
    used = {name for names, _ in arms.values() for name in names}
    return {name: layer for name, layer in d["layers"].items() if name in used}, arms


def draw_chip(task):
    exp, ccd, cfg, out = task
    psf = dict(np.load(out / f"truepsf/{exp}.npz"))
    heads = [chip_header(t) for t in np.load(f"{K}/kit/exp/{exp}.npz")["heads"][1:]]
    header = heads[ccd]
    wcs, plane, zp = WCS(header), tangent_plane(*TRUTH["centre"]), header["PHOTZP"]
    drawer = ChipDrawer(psf, ccd, header)
    flux = lambda mag: 10 ** (-0.4 * (mag.astype(float) - zp))

    i, sx, sy = on_chip(wcs, plane, TRUTH["star_X"], TRUTH["star_Y"])
    mag = TRUTH["star_MAG"][i]
    stars = np.zeros((NY, NX), np.float32)
    drawer.add(stars, sx, sy, flux(mag), np.zeros(len(i), int))
    unit = np.random.default_rng([cfg["seed"], int(exp), ccd]).normal(size=(NY, NX)).astype(np.float32)
    bright = mag < STAR_MAG
    signs = {1: 1.0, -1: noise_sign((NY, NX), sx[bright] - 1, sy[bright] - 1, STAR_RADIUS)}
    drawn, n_gal = {}, 0
    for name, (columns, part) in LAYERS.items():
        x, y, g1, g2 = (TRUTH[f"gal_{c}"] for c in columns)
        i, px, py = on_chip(wcs, plane, x, y)
        if part is not None:
            mine = TRUTH["gal_SLICE"][i] == part
            i, px, py = i[mine], px[mine], py[mine]
        mag, hlr, n = (TRUTH[f"gal_{k}"][i] for k in ("MAG", "HLR", "N"))
        size = np.where((hlr > 1.2) | ((mag < 19.5) & (hlr > 0.5)), 2, np.where((hlr > 0.5) | (mag < 21), 1, 0))
        drawn[name] = np.zeros((NY, NX), np.float32)
        drawer.add(drawn[name], px, py, flux(mag), size, (hlr, n, g1[i], g2[i]))
        n_gal += len(i)
    rms, (gain, read_noise) = cfg["rms"][exp][ccd], amplifiers(header)
    if cfg["rays"]:
        level = exposure_sky(cfg, exp, heads)
        rays = rms * cosmic_rays(np.load(cfg["rays"]), np.random.default_rng([cfg["seed"], int(exp), ccd, 1]))
    for arm, (parts, sign) in ARMS.items():
        light, normal = stars + sum(drawn[p] for p in parts), unit * signs[sign]
        if cfg["rays"]:
            images = {arm: as_delivered(light, level, gain, read_noise, normal), f"{arm}-rays": as_delivered(light, level, gain, read_noise, normal, rays)}
        else:
            images = {arm: (light + normal * np.sqrt(rms**2 + np.maximum(light, 0) / gain.astype(np.float32))).astype(np.float32)}
        for name, image in images.items():
            np.save(out / f"tmp/{exp}-{ccd:02d}-{name}.npy", image)
    return exp, ccd, n_gal, int(bright.sum())


def replace(hdus, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, path)


def assemble(task):
    """Exposure files in ShapePipe's layout: one image per arm, one weight and flag map for all."""
    exp, part, arms, out = task
    kit = np.load(f"{K}/kit/exp/{exp}.npz")
    heads = [chip_header(t) for t in kit["heads"][1:]]
    if part in arms:
        files = [out / f"tmp/{exp}-{c:02d}-{part}.npy" for c in range(40)]
        data, path = map(np.load, files), out / f"{part}/images/SP_exp/simu_image-{exp}.fits"
    else:
        flag = kit["flag"]
        data = flag.astype(np.int16) if part == "flag" else (flag == 0).astype(np.float32)
        files, path = [], out / f"shared/simu_{part}-{exp}.fits"
    replace([fits.PrimaryHDU(header=fits.Header.fromstring(str(kit["heads"][0])))] + [fits.ImageHDU(d, header=h) for d, h in zip(data, heads)], path)
    for f in files:
        f.unlink()
    if part not in arms:
        for arm in arms:
            link = out / f"{arm}/images/SP_exp/{path.name}"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)
            os.link(path, link)


def coadd(task):
    """The arm's tile on the real tile's pixel grid, coadded by SWarp as the real one is, sky removed."""
    tile, arm, out, threads, cfg = task
    header, exps = tile_header(tile)
    name = tile.replace(".", "-")
    tmp, sp = out / f"tmp/swarp-{name}-{arm}", out / f"{arm}/images"
    tmp.mkdir(parents=True, exist_ok=True)
    (sp / "SP_tiles").mkdir(parents=True, exist_ok=True)
    image, weight = tmp / f"CFIS_simu_image-{name}.fits", tmp / f"CFIS_simu_weight-{name}.fits"
    keys = "NAXIS NAXIS1 NAXIS2 EQUINOX RADESYS CTYPE1 CUNIT1 CRVAL1 CRPIX1 CD1_1 CD1_2 CTYPE2 CUNIT2 CRVAL2 CRPIX2 CD2_1 CD2_2".split()
    image.with_suffix(".head").write_text(fits.Header([(k, header[k]) for k in keys]).tostring(sep="\n", endcard=True) + "\n")
    files = lambda kind: ",".join(str(sp / f"SP_exp/simu_{kind}-{e}.fits") for e in exps)
    skies = [exposure_sky(cfg, e, [chip_header(t) for t in np.load(f"{K}/kit/exp/{e}.npz")["heads"][1:]]) for e in exps]
    options = dict(IMAGEOUT_NAME=image, WEIGHTOUT_NAME=weight, WEIGHT_TYPE="MAP_WEIGHT", WEIGHT_IMAGE=files("weight"), COMBINE_TYPE="WEIGHTED",
                   RESAMPLING_TYPE="LANCZOS3", SUBTRACT_BACK="Y", BACK_TYPE="MANUAL", BACK_DEFAULT=",".join(map(str, skies)), FSCALE_KEYWORD="FSCALE", GAIN_KEYWORD="GAIN", COPY_KEYWORDS="OBJECT,FILTER",
                   RESAMPLE_DIR=tmp, VMEM_DIR=tmp, MEM_MAX=4096, COMBINE_BUFSIZE=4096, NTHREADS=threads, WRITE_XML="N", VERBOSE_TYPE="QUIET")
    subprocess.run(["/softs/astromatic/bin/swarp", files("image"), *(str(v) for k, o in options.items() for v in (f"-{k}", o))],
                   check=True, cwd=tmp, env=dict(os.environ, LD_LIBRARY_PATH=f"{K}/lib"))  # SWarp's own cfitsio
    with fits.open(image, mode="update") as f:
        h = f[0].header
        h.remove("HISTORY", ignore_missing=True, remove_all=True)
        for line in header["HISTORY"]:
            h.add_history(re.sub(r"(\d{7})p\.fits", r"simu_image-\1.fits", str(line).strip()))
    for f in (weight, image):
        shutil.move(f, sp / "SP_tiles" / f.name)
        if cfg["rays"]:
            (out / f"{arm}-rays/images/SP_tiles").mkdir(parents=True, exist_ok=True)
            os.link(sp / "SP_tiles" / f.name, out / f"{arm}-rays/images/SP_tiles" / f.name)
    shutil.rmtree(tmp)


def make_psf(task):
    exp, cfg, prior, stars, out = task
    np.savez(out / f"truepsf/{exp}.npz", **exposure_psf(exp, cfg, prior, stars))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("prior"), p.add_argument("out", type=Path)
    p.add_argument("-j", type=int, default=os.cpu_count())
    p.add_argument("--arms", nargs="+", help="draw only these")
    p.add_argument("--delivered", default="", metavar="RAYS.npz", help="exposures as CFHT delivers them; arms without and with these cosmic rays")
    p.add_argument("--exposures", nargs="+", help="draw only these, and coadd nothing")
    a = p.parse_args()
    cfg = json.load(open(a.block)) | dict(rays=a.delivered)
    exps = a.exposures or list(cfg["rms"])
    for d in ("truepsf", "tmp", "shared"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    clean = list(arms_of(np.load(a.truth), a.arms)[1])
    arms = clean + [f"{arm}-rays" for arm in clean if a.delivered]
    (a.out / "arms.txt").write_text("".join(f"{arm}\n" for arm in arms))
    stars, prior = load(f"{K}/kit/trial/val.npz"), dict(np.load(a.prior))
    stars = {k: v[np.isin(stars["exposure"], [int(e) for e in exps])] for k, v in stars.items()}
    with ProcessPoolExecutor(a.j, mp_context=get_context("spawn"), initializer=start_worker, initargs=(a.truth, a.arms)) as pool:
        list(pool.map(make_psf, [(e, cfg, prior, stars, a.out) for e in exps]))
        print("true PSFs drawn", flush=True)
        for r in pool.map(draw_chip, [(e, c, cfg, a.out) for e in exps for c in range(40)]):
            if r[1] == 39:
                print("exposure %s drawn (last chip: %d galaxies in all layers, %d stars with r < 22.5)" % (r[0], *r[2:]), flush=True)
        list(pool.map(assemble, [(e, part, arms, a.out) for e in exps for part in ("weight", "flag", *arms)]))
        if not a.exposures:
            list(pool.map(coadd, [(t, arm, a.out, 4, cfg) for t in cfg["tiles"] for arm in clean]))
    shutil.rmtree(a.out / "tmp")
    print("done", flush=True)
