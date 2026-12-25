"""Draw one block in every arm of its truth file and leave it as ShapePipe's image-simulation input.

    draw.py BLOCK.json TRUTH.npz PRIOR.npz OUT -j 64 [--arms z1p z1m] [--delivered RAYS.npz] [--raw-wings]
            [--bright-stars STARS.npz] [--swarp PATH]

An arm is a sum of galaxy layers under a noise sign (`truth.py`). A layer is some of the galaxies at
one set of positions and shapes; each is drawn once, so arms that differ in one layer cost only that one.
An arm takes about 1.5 GB per exposure; --arms draws some of them, for a disk that cannot hold all.
Stars are the same in every arm, and flipped noise keeps its sign within 26 pixels of every star
brighter than r = 22.5, so the PSF fits agree.

The true PSF of each exposure is its real PSFEx model times one random draw of that model's error,
conditional on the exposure's held-out stars (`narcissus.images.psf.residual_draw`); every galaxy and
star gets the PSF of its own position. By default `narcissus.images.psf.smooth_wings` replaces the
pixel noise in the wings of the PSFEx model (`--raw-wings` keeps the fitted model's noisy wings).
OUT/truepsf/<exposure>.npz keeps each chip's model (`basis`, `frame`) and its error (`grids`), to
evaluate it anywhere. Geometry, zero points and flag maps are the real exposure's. The noise is
Gaussian (`narcissus.images.delivered.pixel_noise`), with the variance of the chip's sky plus that
of each arm's own light; every pixel has one random number, shared by all arms.

--delivered draws exposures as CFHT delivers them (`narcissus.images.delivered`), with a sky level that
explains the exposure's noise, and each arm a second time as ARM-rays, with cosmic rays from the library.
The tile of ARM-rays is that of ARM: free of cosmic rays, as if the coadd had masked them all.

--bright-stars adds the stars of `bright_stars.py` to every arm, with their halos, spikes, reflections,
and bled charge (`narcissus.images.bright_stars`), and pixels stop at the ceiling of a delivered chip.
Nothing flags them; it requires smooth wings."""
import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from block import FAINT_LIGHT, K, NX, NY, chip_header, tile_header
from fit_residual_prior import load
from narcissus.images.bright_stars import add_stars, bleed
from narcissus.images.chip import MARGIN, ChipDrawer, pin_worker, stamp_index
from narcissus.images.delivered import CEILING, cosmic_rays, pixel_noise, sky_level
from narcissus.images.pairing import noise_sign
from narcissus.images.psf.chromatic import chip_psf_moments, megacam_chromatic_distortion
from shapepipe.modules.jax_psf_package.colour_term import exposure_geometry_from_header
from narcissus.images.psf.residual_draw import ResidualPrior, draw_residual_grids
from narcissus.images.psf.star_residuals import interp_grid
from narcissus.images.psf.wings import smooth_wings
from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips
from truth import tangent_plane

STAR_MAG, STAR_RADIUS = 22.5, 26
BRIGHT_MARGIN = 3000  # pixels off the chip from which a bright star's light still counts


def exposure_sky(cfg, exp):
    """Sky level [ADU] of an exposure, zero for images without one."""
    return sky_level(np.median(cfg["rms"][exp])) if cfg["rays"] else 0.0


def zoom(basis, s):
    """PSF basis images of the same exposure in seeing ``s`` times wider: each image is zoomed by s about its centre,
    keeping its flux, and the pixel response it holds, zoomed with it, is set back to one pixel's (sinc(k) / sinc(s k))."""
    from scipy.ndimage import affine_transform

    c = (basis.shape[-1] - 1) / 2
    zoomed = np.stack([affine_transform(b, np.eye(2) / s, offset=c - c / s, order=3) / s**2 for b in basis])
    k = np.fft.fftfreq(basis.shape[-1])
    pixel = np.sinc(k) / np.sinc(s * k)
    return np.fft.ifft2(np.fft.fft2(zoomed) * np.outer(pixel, pixel)).real


def exposure_psf(exp, cfg, prior, stars, smooth=False):
    """Real PSFEx models of an exposure (a chip whose model is unusable, or of another polynomial degree than most, takes the nearest usable one's) and one draw of their error.
    A block's ``psf_zoom: {exposure: s}`` grows that exposure's models by s."""
    kit = np.load(f"{K}/kit/exp/{exp}.npz")
    heads = [chip_header(t) for t in kit["heads"][1:]]
    wcs = [WCS(h) for h in heads]
    models = {c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes())) for c in range(40) if f"psf{c}" in kit.files and kit[f"psf{c}"].size}
    good = usable_chips(models)
    common = max({models[c].basis.shape for c in good}, key=[models[c].basis.shape for c in good].count)
    good = [c for c in good if models[c].basis.shape == common]  # the exposure's models are drawn stacked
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
    basis = [smooth_wings(models[c].basis) if smooth else models[c].basis for c in source]
    if s := cfg.get("psf_zoom", {}).get(exp):
        basis = [zoom(b, s) for b in basis]
    return dict(basis=np.stack(basis).astype("f4"), frame=np.array([models[c].frame for c in source]),
                grids=np.stack([grids[c] for c in range(40)]).astype("f4"), source=source, n_stars=m.sum())


def on_chip(wcs, plane, x, y):
    """Objects near one chip, from tangent-plane arcsec: their indices and 1-based pixels."""
    edge = plane.all_world2pix(wcs.all_pix2world([[1, 1], [NX, 1], [1, NY], [NX, NY]], 1), 0) * 3600
    lo, hi = edge.min(0) - 30, edge.max(0) + 30
    i = np.flatnonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))
    px, py = wcs.all_world2pix(plane.all_pix2world(np.stack([x[i], y[i]], 1).astype(float) / 3600, 0), 1).T
    ok = (px > 1 - MARGIN) & (px < NX + MARGIN) & (py > 1 - MARGIN) & (py < NY + MARGIN)
    return i[ok], px[ok], py[ok]


_EXP_CACHE = None
_RAYS_CACHE = None
_BRIGHT_CACHE = None
PLANE = None


def start_worker(path, wanted, rays_path="", bright_path=""):
    """Pin a worker to one core and load the input catalogue."""
    global TRUTH, LAYERS, ARMS, PLANE, _RAYS_CACHE, _BRIGHT_CACHE
    pin_worker()
    TRUTH = dict(np.load(path))
    LAYERS, ARMS = arms_of(TRUTH, wanted)
    centre_key = tuple(float(v) for v in TRUTH["centre"])
    PLANE = (centre_key, tangent_plane(*centre_key))
    if rays_path:
        _RAYS_CACHE = (rays_path, dict(np.load(rays_path)))
    if bright_path:
        _BRIGHT_CACHE = (bright_path, dict(np.load(bright_path)))


def _load_exposure_cache(exp, out):
    global _EXP_CACHE
    key = (exp, str(out))
    if _EXP_CACHE is None or _EXP_CACHE[0] != key:
        psf = dict(np.load(out / f"truepsf/{exp}.npz"))
        heads = np.load(f"{K}/kit/exp/{exp}.npz")["heads"]
        _EXP_CACHE = (key, psf, heads)
    return _EXP_CACHE[1], _EXP_CACHE[2]


def _load_rays(path):
    global _RAYS_CACHE
    if _RAYS_CACHE is None or _RAYS_CACHE[0] != path:
        _RAYS_CACHE = (path, dict(np.load(path)))
    return _RAYS_CACHE[1]


def _load_bright(path):
    global _BRIGHT_CACHE
    if _BRIGHT_CACHE is None or _BRIGHT_CACHE[0] != path:
        _BRIGHT_CACHE = (path, dict(np.load(path)))
    return _BRIGHT_CACHE[1]


def arms_of(truth, wanted=None):
    """The arms of a truth file (or those ``wanted``) and the layers they need:
    ``{layer: (columns, slice or None)}, {arm: (layers, noise sign)}``."""
    d = json.loads(str(truth["arms"]))
    arms = {arm: d["arms"][arm] for arm in wanted or d["arms"]}
    used = {name for names, _ in arms.values() for name in names}
    return {name: layer for name, layer in d["layers"].items() if name in used}, arms


def should_apply_chromatic(truth, achromatic=False):
    """Apply chromatic PSF distortions only when both stars and galaxies carry spectral moments."""
    if achromatic:
        return False
    return all(k in truth for k in ("star_B_LN", "star_V_DCR", "gal_B_LN", "gal_V_DCR"))


def draw_chip(task):
    exp, ccd, cfg, out = task
    psf, heads = _load_exposure_cache(exp, out)
    header = chip_header(heads[ccd + 1])
    wcs = WCS(header)
    centre_key = tuple(float(v) for v in TRUTH["centre"])
    plane = PLANE[1] if (PLANE is not None and PLANE[0] == centre_key) else tangent_plane(*centre_key)
    zp = header["PHOTZP"]
    drawer = ChipDrawer(header, psf["basis"][ccd], psf["frame"][ccd])
    error = lambda x, y: interp_grid(psf["grids"][ccd], x, y)
    flux = lambda mag: 10 ** (-0.4 * (mag.astype(float) - zp))

    use_chromatic = should_apply_chromatic(TRUTH, cfg.get("achromatic", False))
    obs_geom = exposure_geometry_from_header(header) if use_chromatic else None
    g1_psf, g2_psf, t_psf = chip_psf_moments(psf["basis"][ccd, 0]) if use_chromatic else (0.0, 0.0, 0.18)
    g_psf = np.array([g1_psf, g2_psf], dtype=np.float64)

    def chrom_shift(x, y, b_ln, v_dcr):
        if not use_chromatic:
            return 0.0
        return megacam_chromatic_distortion(b_ln, v_dcr, ccd, x, y, obs_geom, t_psf, g_psf=g_psf)

    i, sx, sy = on_chip(wcs, plane, TRUTH["star_X"], TRUTH["star_Y"])
    mag = TRUTH["star_MAG"][i]
    star_dist = error(sx, sy) + (
        chrom_shift(sx, sy, TRUTH["star_B_LN"][i], TRUTH["star_V_DCR"][i]) if use_chromatic else 0.0
    )
    stars = np.zeros((NY, NX), np.float32)
    drawer.add(stars, sx, sy, flux(mag), np.zeros(len(i), int), distortion=star_dist)
    if cfg["bright_stars"]:
        b = _load_bright(cfg["bright_stars"])
        bx, by = wcs.all_world2pix(np.stack([b["star_ra"], b["star_dec"]], 1), 1).T
        near = (bx > -BRIGHT_MARGIN) & (bx < NX + BRIGHT_MARGIN) & (by > -BRIGHT_MARGIN) & (by < NY + BRIGHT_MARGIN)
        if near.any():
            bx, by = bx[near], by[near]
            center = wcs.all_world2pix([[header["CRVAL1"], header["CRVAL2"]]], 1)[0]
            add_stars(stars, drawer, bx, by, flux(b["star_r"][near]), *b["light"][list(b["exposure"]).index(exp)], tuple(center), error(bx, by))
    unit = np.random.default_rng([cfg["seed"], int(exp), ccd]).normal(size=(NY, NX)).astype(np.float32)
    bright = mag < STAR_MAG
    signs = {1: 1.0}
    if any(sign == -1 for _, sign in ARMS.values()):
        signs[-1] = noise_sign((NY, NX), sx[bright] - 1, sy[bright] - 1, STAR_RADIUS)
    use_bd = ("gal_BULGE_FRAC" in TRUTH) and not cfg.get("single_component", False)
    drawn, n_gal = {}, 0
    for name, (columns, part) in LAYERS.items():
        x, y, g1, g2 = (TRUTH[f"gal_{c}"] for c in columns)
        i, px, py = on_chip(wcs, plane, x, y)
        if part is not None:
            mine = TRUTH["gal_SLICE"][i] == part
            i, px, py = i[mine], px[mine], py[mine]
        mag = TRUTH["gal_MAG"][i]
        gal_dist = error(px, py) + (
            chrom_shift(px, py, TRUTH["gal_B_LN"][i], TRUTH["gal_V_DCR"][i]) if use_chromatic else 0.0
        )
        drawn[name] = np.zeros((NY, NX), np.float32)
        if use_bd:
            bf = TRUTH["gal_BULGE_FRAC"][i]
            d_hlr, b_hlr = TRUTH["gal_DISK_HLR"][i], TRUTH["gal_BULGE_HLR"][i]
            d_n, b_n = TRUTH["gal_DISK_N"][i], TRUTH["gal_BULGE_N"][i]
            dg1, dg2 = TRUTH[f"gal_DISK_{columns[2]}"][i], TRUTH[f"gal_DISK_{columns[3]}"][i]
            bg1, bg2 = TRUTH[f"gal_B{columns[2]}"][i], TRUTH[f"gal_B{columns[3]}"][i]
            f_tot = flux(mag)
            size_idx = stamp_index(mag, np.maximum(d_hlr, b_hlr))
            drawer.add(
                drawn[name], px, py, f_tot, size_idx,
                ((1.0 - bf, d_hlr, d_n, dg1, dg2), (bf, b_hlr, b_n, bg1, bg2)),
                gal_dist,
            )
        else:
            hlr, n = TRUTH["gal_HLR"][i], TRUTH["gal_N"][i]
            drawer.add(drawn[name], px, py, flux(mag), stamp_index(mag, hlr), (hlr, n, g1[i], g2[i]), gal_dist)
        n_gal += len(i)
    rms, level = cfg["rms"][exp][ccd], exposure_sky(cfg, exp)
    if cfg["rays"]:
        rays = rms * cosmic_rays(_load_rays(cfg["rays"]), np.random.default_rng([cfg["seed"], int(exp), ccd, 1]))
    for arm, (parts, sign) in ARMS.items():
        light = stars + sum(drawn[p] for p in parts)
        normal = unit if sign == 1 else unit * signs[sign]
        if cfg["bright_stars"]:
            sky = level if cfg["rays"] else sky_level(rms)
            light = bleed(light + sky) - sky
        if cfg["rays"]:
            base = light + level + pixel_noise(light, rms) * normal
            images = {
                arm: np.clip(np.rint(base), 0, CEILING).astype(np.int16),
                f"{arm}-rays": np.clip(np.rint(base + rays), 0, CEILING).astype(np.int16),
            }
        else:
            images = {arm: (light + pixel_noise(light, rms) * normal).astype(np.float32)}
            if cfg["bright_stars"]:
                images[arm] = np.minimum(images[arm], np.float32(CEILING - sky))
        for name, image in images.items():
            np.save(out / f"tmp/{exp}-{ccd:02d}-{name}.npy", image)
    return exp, ccd, n_gal, int(bright.sum())


def replace(hdus, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, path)


def assemble(task):
    """Exposure files in ShapePipe's layout: one image per arm, one 1/rms^2 weight and flag map for all."""
    exp, part, arms, out, rms = task
    kit = np.load(f"{K}/kit/exp/{exp}.npz")
    heads = [chip_header(t) for t in kit["heads"][1:]]
    if part in arms:
        files = [out / f"tmp/{exp}-{c:02d}-{part}.npy" for c in range(40)]
        data, path = map(np.load, files), out / f"{part}/images/SP_exp/simu_image-{exp}.fits"
    else:
        flag = kit["flag"]
        if part == "flag":
            data = flag.astype(np.int16)
        else:
            inv_var = (1.0 / np.square(np.asarray(rms, dtype=np.float32)))[:, None, None]
            data = np.where(flag == 0, inv_var, np.float32(0.0)).astype(np.float32)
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


def swarp_command(cfg):
    """SWarp binary and environment: explicit ``--swarp`` / ``$SWARP``, then PATH, then Candide's path."""
    exe = cfg.get("swarp") or os.environ.get("SWARP") or shutil.which("swarp") or "/softs/astromatic/bin/swarp"
    env = dict(os.environ)
    lib_dir = Path(f"{K}/lib")
    if lib_dir.is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
    return exe, env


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
    skies = [exposure_sky(cfg, e) for e in exps]
    options = dict(IMAGEOUT_NAME=image, WEIGHTOUT_NAME=weight, WEIGHT_TYPE="MAP_WEIGHT", WEIGHT_IMAGE=files("weight"), COMBINE_TYPE="WEIGHTED",
                   RESAMPLING_TYPE="LANCZOS3", SUBTRACT_BACK="Y", BACK_TYPE="MANUAL", BACK_DEFAULT=",".join(map(str, skies)), FSCALE_KEYWORD="FSCALE", GAIN_KEYWORD="GAIN", COPY_KEYWORDS="OBJECT,FILTER",
                   RESAMPLE_DIR=tmp, VMEM_DIR=tmp, MEM_MAX=4096, COMBINE_BUFSIZE=4096, NTHREADS=threads, WRITE_XML="N", VERBOSE_TYPE="QUIET")
    swarp_exe, swarp_env = swarp_command(cfg)
    subprocess.run([swarp_exe, files("image"), *(str(v) for k, o in options.items() for v in (f"-{k}", o))],
                   check=True, cwd=tmp, env=swarp_env)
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
    exp, cfg, prior, stars, smooth, out = task
    np.savez(out / f"truepsf/{exp}.npz", **exposure_psf(exp, cfg, prior, stars, smooth))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("prior"), p.add_argument("out", type=Path)
    p.add_argument("-j", type=int, default=os.cpu_count())
    p.add_argument("--arms", nargs="+", help="draw only these")
    p.add_argument("--delivered", default="", metavar="RAYS.npz", help="exposures as CFHT delivers them; arms without and with these cosmic rays")
    p.add_argument("--exposures", nargs="+", help="draw only these, and coadd nothing")
    p.add_argument("--smooth-wings", dest="smooth_wings", action="store_true", default=True, help="draw with the PSFEx models' cores and noiseless wings (default)")
    p.add_argument("--raw-wings", dest="smooth_wings", action="store_false", help="keep the raw fitted PSFEx model wings with their pixel noise")
    p.add_argument("--bright-stars", default="", metavar="STARS.npz", help="add the stars of bright_stars.py")
    p.add_argument("--achromatic", action="store_true", help="disable chromatic PSF distortion even if truth carries B_LN/V_DCR")
    p.add_argument("--single-component", action="store_true", help="draw single-Sérsic galaxies even if truth carries bulge+disk columns")
    p.add_argument("--swarp", default="", help="SWarp binary (defaults to $SWARP, PATH, or /softs/astromatic/bin/swarp)")
    a = p.parse_args()
    if a.bright_stars and not a.smooth_wings:
        p.error("--bright-stars cannot be combined with --raw-wings")
    cfg = json.load(open(a.block)) | dict(rays=a.delivered, bright_stars=a.bright_stars,
                                          achromatic=a.achromatic, single_component=a.single_component, swarp=a.swarp)
    cfg["rms"] = {e: [r / FAINT_LIGHT for r in rms] for e, rms in cfg["rms"].items()}
    exps = a.exposures or list(cfg["rms"])
    for d in ("truepsf", "tmp", "shared"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    clean = list(arms_of(np.load(a.truth), a.arms)[1])
    arms = clean + [f"{arm}-rays" for arm in clean if a.delivered]
    (a.out / "arms.txt").write_text("".join(f"{arm}\n" for arm in arms))
    stars, prior = load(f"{K}/kit/trial/val.npz"), dict(np.load(a.prior))
    stars = {k: v[np.isin(stars["exposure"], [int(e) for e in exps])] for k, v in stars.items()}
    mp_ctx = get_context("spawn")
    with ProcessPoolExecutor(max(1, min(a.j, len(exps))), mp_context=mp_ctx) as pool:
        list(pool.map(make_psf, [(e, cfg, prior, stars, a.smooth_wings, a.out) for e in exps]))
    print("true PSFs drawn", flush=True)
    with ProcessPoolExecutor(
        max(1, min(a.j, len(exps) * 40)),
        mp_context=mp_ctx,
        initializer=start_worker,
        initargs=(a.truth, a.arms, a.delivered, a.bright_stars),
    ) as pool:
        for r in pool.map(draw_chip, [(e, c, cfg, a.out) for e in exps for c in range(40)]):
            if r[1] == 39:
                print("exposure %s drawn (last chip: %d galaxies in all layers, %d stars with r < 22.5)" % (r[0], *r[2:]), flush=True)
    assemble_tasks = [(e, part, arms, a.out, cfg["rms"][e]) for e in exps for part in ("weight", "flag", *arms)]
    with ProcessPoolExecutor(max(1, min(a.j, len(assemble_tasks))), mp_context=mp_ctx) as pool:
        list(pool.map(assemble, assemble_tasks))
    if not a.exposures:
        coadd_pairs = [(t, arm) for t in cfg["tiles"] for arm in clean]
        if coadd_pairs:
            swarp_threads = max(1, min(8, a.j // len(coadd_pairs)))
            coadd_workers = max(1, min(len(coadd_pairs), max(1, a.j // swarp_threads)))
            # Run SWarp in an unpinned pool so its threads use all allocated cores rather than fighting over one pinned core.
            with ProcessPoolExecutor(coadd_workers, mp_context=mp_ctx) as pool:
                list(pool.map(coadd, [(t, arm, a.out, swarp_threads, cfg) for t, arm in coadd_pairs]))
    shutil.rmtree(a.out / "tmp")
    print("done", flush=True)
