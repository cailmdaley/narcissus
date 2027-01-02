"""Draw MegaCam `r` exposures and SWarp tile coadds for one simulated UNIONS block.

Draws every arm of a block's truth file in ShapePipe's `image_sims` layout, using the batched JAX
`ChipDrawer` with chromatic MegaCam PSF (`g_psf` dilution), smooth PSF wings, delivered CFIS
exposures with cosmic rays and `1/rms^2` weights, and optional offline bright stars.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.images.artifacts import asteroids_in_exposure, sample_cirrus_wcs
from narcissus.images.bright_stars import add_stars, bleed
from narcissus.images.chip import MARGIN, ChipDrawer, pin_worker, stamp_index
from narcissus.images.delivered import (
    BRIGHTER_FATTER_SLOPE,
    CEILING,
    COSMIC_RAY_REF_EXPTIME,
    SAT_TRAIL_CCD_RATE,
    apply_serial_cti,
    brighter_fatter_dt,
    cosmic_rays,
    pad_megacam_untrimmed,
    paired_sky_noise,
    satellite_trails,
    sky_gradient,
    sky_level,
    sky_photon_noise,
    slow_sky,
)
from narcissus.images.five_band.truth import sky_centre, tangent_plane
from narcissus.images.pairing import noise_sign
from narcissus.images.psf.chromatic import (
    chip_psf_moments,
    megacam_chromatic_distortion,
)
from narcissus.images.psf.residual_draw import ResidualPrior, draw_residual_grids
from narcissus.images.psf.star_residuals import interp_grid
from narcissus.images.psf.wings import smooth_wings
from narcissus.images.swarp import run_swarp
from narcissus.survey.surveys.unions_conditions import CCD_NX as NX
from narcissus.survey.surveys.unions_conditions import CCD_NY as NY
from narcissus.survey.surveys.unions_conditions import (
    GAIN,
    OVERSCAN_X,
    PsfExModel,
    parse_history_exposures,
    trim_megacam_header,
    usable_chips,
)

FAINT_LIGHT = 1.05  # a block's "rms", 1.4826 times the median absolute deviation of a chip in whole ADU, over its white noise
STAR_MAG, STAR_RADIUS = 22.5, 26
DEAD_PIXEL = 1  # its bit in the delivered flags
BRIGHT_MARGIN = 3000  # pixels off the chip from which a bright star's light still counts


def _kit_root(kit_dir: str | Path | None = None) -> Path:
    if kit_dir is not None:
        return Path(kit_dir)
    return Path(os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims"))


def chip_header(text: str) -> fits.Header:
    """A real chip's header, moved to the trimmed 2048 x 4612 pixels."""
    return trim_megacam_header(fits.Header.fromstring(str(text)))


def tile_header(tile: str, *, kit_dir: str | Path | None = None) -> tuple[fits.Header, list[str]]:
    """Header cards of a real tile (the kit keeps the header alone) and the exposures it coadds."""
    path = _kit_root(kit_dir) / f"kit/dark/inputs/tiles/CFIS.{tile}.r.fits"
    h = fits.Header.fromstring(path.read_bytes().decode("latin1"))
    exps = [str(e) for e in parse_history_exposures(h)]
    return h, exps


def _load_held_out_stars(path: str | Path | None) -> dict[str, np.ndarray]:
    """Usable held-out stars with residuals ``d = (de1, de2, dT/T)``, pixels on the trimmed chip."""
    if path is None or not Path(path).is_file():
        return {
            "exposure": np.empty(0, dtype=np.int64),
            "ccd": np.empty(0, dtype=np.int32),
            "x1": np.empty(0, dtype=np.float64),
            "y1": np.empty(0, dtype=np.float64),
            "ra": np.empty(0, dtype=np.float64),
            "dec": np.empty(0, dtype=np.float64),
            "snr": np.empty(0, dtype=np.float64),
            "d": np.empty((0, 3), dtype=np.float64),
        }
    c = dict(np.load(path))
    d = np.stack(
        [
            c["HSM_G1_STAR"] - c["HSM_G1_PSF"],
            c["HSM_G2_STAR"] - c["HSM_G2_PSF"],
            c["HSM_T_STAR"] / c["HSM_T_PSF"] - 1.0,
        ],
        1,
    ).astype(float)
    ok = (c["HSM_FLAG_PSF"] == 0) & (c["HSM_FLAG_STAR"] == 0) & (c["ACCEPTED"] == 1)
    ok &= (np.abs(d[:, :2]) < 0.05).all(1) & (np.abs(d[:, 2]) < 0.15)
    s = {
        "exposure": c["EXPOSURE"],
        "ccd": c["CCD"],
        "x1": c["X"].astype(float) - OVERSCAN_X,
        "y1": c["Y"].astype(float),
        "ra": c["RA"],
        "dec": c["DEC"],
        "snr": c["SNR"].astype(float),
        "d": d,
    }
    print(f"{len(ok)} stars, {ok.mean():.3f} kept; x {s['x1'][ok].min():.0f}..{s['x1'][ok].max():.0f}")
    return {k: v[ok] for k, v in s.items()}


def exposure_sky(cfg: dict[str, Any], exp: str) -> float:
    """Sky level [ADU] of an exposure, zero for images without one."""
    return sky_level(np.median(cfg["rms"][exp])) if cfg["rays"] else 0.0


def zoom(basis: np.ndarray, s: float) -> np.ndarray:
    """PSF basis images of the same exposure in seeing ``s`` times wider, restoring the single-pixel response."""
    from scipy.ndimage import affine_transform

    c = (basis.shape[-1] - 1) / 2
    zoomed = np.stack([affine_transform(b, np.eye(2) / s, offset=c - c / s, order=3) / s**2 for b in basis])
    k = np.fft.fftfreq(basis.shape[-1])
    pixel = np.sinc(k) / np.sinc(s * k)
    return np.fft.ifft2(np.fft.fft2(zoomed) * np.outer(pixel, pixel)).real


def _extract_kit_val_stars(kit: Any) -> dict[str, np.ndarray] | None:
    """Read per-exposure held-out validation stars embedded in ``kit/exp/<exp>.npz`` when present."""
    required = ("val_x1", "val_y1", "val_ccd", "val_snr", "val_d")
    if not all(k in kit.files for k in required):
        return None
    return {
        "x1": np.asarray(kit["val_x1"], dtype=np.float64),
        "y1": np.asarray(kit["val_y1"], dtype=np.float64),
        "ccd": np.asarray(kit["val_ccd"], dtype=np.int32),
        "snr": np.asarray(kit["val_snr"], dtype=np.float64),
        "d": np.asarray(kit["val_d"], dtype=np.float64),
    }


def _resample_basis_to_native(basis: np.ndarray, psf_samp: float) -> np.ndarray:
    """Resample a subsampled PSF basis ``(B, P, P)`` to native pixels when ``psf_samp != 1``."""
    if np.isclose(psf_samp, 1.0):
        return basis
    from tael.evaluate import native_psf_stamps

    return np.asarray(native_psf_stamps(basis, float(psf_samp)), dtype=np.float64)


def exposure_psf(
    exp: str,
    cfg: dict[str, Any],
    prior: dict[str, Any],
    stars: dict[str, np.ndarray],
    smooth: bool = False,
    *,
    kit_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Real PSF models of an exposure (ShapePipe ``PixelPsfField`` or PSFEx) and one conditional draw of their spatial residual error."""
    from dataclasses import replace

    kit_root = _kit_root(kit_dir if kit_dir is not None else cfg.get("_kit_dir"))
    kit = np.load(kit_root / f"kit/exp/{exp}.npz")
    heads = [chip_header(t) for t in kit["heads"][1:]]
    wcs = [WCS(h) for h in heads]
    models: dict[int, PsfExModel] = {}
    star_fields: dict[int, np.ndarray] = {}
    is_pixel_field = False
    for c in range(40):
        key = f"psf{c}"
        if key not in kit.files or not kit[key].size:
            continue
        hdul = fits.HDUList.fromstring(kit[key].tobytes())
        hdr1 = hdul[1].header
        has_jpsf = bool(hdr1.get("JPSF_MOD"))
        if has_jpsf:
            is_pixel_field = True
        # ShapePipe's PixelPsfField writes POLZERO1 = 1024.5 already in trimmed chip coordinates.
        trim_x = 0.0 if has_jpsf else -float(OVERSCAN_X)
        models[c] = PsfExModel.from_hdul(hdul, trim_offset_x=trim_x)
        if "STAR_FIELD" in hdul:
            # Slot 0 (GALAXY_SLOT): zero-flux GP correction (dg1, dg2, dlnT) on (19, 9) CCD grid.
            sf = np.asarray(hdul["STAR_FIELD"].data[0, :3], dtype=np.float64).copy()
            sf[2] = np.expm1(sf[2])
            star_fields[c] = sf

    good = usable_chips(models)
    native_bases = {c: _resample_basis_to_native(models[c].basis, models[c].psf_samp) for c in good}
    common = max({native_bases[c].shape for c in good}, key=[native_bases[c].shape for c in good].count)
    good = [c for c in good if native_bases[c].shape == common]
    centre = np.array([w.all_pix2world([[NX / 2, NY / 2]], 1)[0] for w in wcs])
    plane = tangent_plane(*sky_centre(centre))
    at = plane.all_world2pix(centre, 0)
    source = np.array([good[int(np.argmin(np.hypot(*(at[good] - at[c]).T)))] for c in range(40)])

    def focal(w):
        return lambda x, y: plane.all_world2pix(w.all_pix2world(np.stack([x, y], 1), 1), 0) * 60.0

    kit_val = _extract_kit_val_stars(kit)
    if kit_val is not None and len(kit_val["ccd"]) > 0:
        m_k = np.isin(kit_val["ccd"], good)
        exp_stars = {k: v[m_k] for k, v in kit_val.items()}
    else:
        m = (stars["exposure"] == int(exp)) & np.isin(stars["ccd"], good)
        exp_stars = {k: stars[k][m] for k in ("x1", "y1", "ccd", "snr", "d")}

    priors_et = tuple(ResidualPrior(**json.loads(str(prior[f"prior_{k}"]))) for k in "et")
    if is_pixel_field:
        # Cross-CCD PixelPsfField does not carry per-CCD PSFEx polynomial fit noise.
        priors_et = tuple(replace(p, poly_var=0.0) for p in priors_et)
        static = None
    else:
        static = dict(enumerate(prior["static"]))

    grids = draw_residual_grids(
        exp_stars,
        {c: focal(w) for c, w in enumerate(wcs)},
        priors_et,
        static=static,
        seed=[cfg["seed"], int(exp), 7],
        project_poly=not is_pixel_field,
    )
    if star_fields:
        from tael import psfex_reg

        ny_g, nx_g = grids[0].shape[1:]
        xg = psfex_reg.XC + psfex_reg.LX * np.linspace(-1.0, 1.0, nx_g)
        yg = psfex_reg.YC + psfex_reg.LY * np.linspace(-1.0, 1.0, ny_g)
        gx, gy = (a.ravel() for a in np.meshgrid(xg, yg))
        for c in range(40):
            src_c = int(source[c])
            if src_c in star_fields:
                grids[c] = grids[c] + interp_grid(star_fields[src_c], gx, gy).T.reshape(3, ny_g, nx_g)

    basis = [smooth_wings(native_bases[c]) if smooth else native_bases[c] for c in source]
    if s := cfg.get("psf_zoom", {}).get(exp):
        basis = [zoom(b, s) for b in basis]
    return {
        "basis": np.stack(basis).astype("f4"),
        "frame": np.array([models[c].frame for c in source]),
        "grids": np.stack([grids[c] for c in range(40)]).astype("f4"),
        "source": source,
        "n_stars": len(exp_stars["ccd"]),
    }


def on_chip(wcs: WCS, plane: WCS, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Objects near one chip, from tangent-plane arcsec: their indices and 1-based pixels."""
    edge = plane.all_world2pix(wcs.all_pix2world([[1, 1], [NX, 1], [1, NY], [NX, NY]], 1), 0) * 3600
    lo, hi = edge.min(0) - 30, edge.max(0) + 30
    i = np.flatnonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))
    px, py = wcs.all_world2pix(plane.all_pix2world(np.stack([x[i], y[i]], 1).astype(float) / 3600, 0), 1).T
    ok = (px > 1 - MARGIN) & (px < NX + MARGIN) & (py > 1 - MARGIN) & (py < NY + MARGIN)
    return i[ok], px[ok], py[ok]


def displaced_wcs(header: fits.Header, mas: float, seed: Sequence[int]) -> WCS:
    """The header's WCS with a random shift of the whole image, ``mas`` rms per axis.

    Objects drawn through it sit off the positions that the header, which is written unchanged, gives them.
    """
    wcs = WCS(header)
    pixel = 3600e3 * abs(np.linalg.det(wcs.pixel_scale_matrix)) ** 0.5
    wcs.wcs.crpix += np.random.default_rng(seed).normal(0, mas / pixel, 2)
    return wcs


ASTROMETRY_LENGTH_ARCMIN = 2.0  # coherence length of MegaCam archive astrometric errors [arcmin]


def _chip_astrometry_shift(
    x: np.ndarray, y: np.ndarray, header: fits.Header, mas: float, seed: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Spatially correlated astrometric displacement ``(dx, dy)`` [pixels] on one CCD (Matérn-5/6, ``mas`` rms per axis)."""
    if mas <= 0.0 or len(x) == 0:
        return x, y
    from scipy.ndimage import map_coordinates

    from narcissus.images.psf.residual_draw import _FFT_STEP, _matern_field

    wcs = WCS(header)
    pixel_mas = 3600e3 * abs(np.linalg.det(wcs.pixel_scale_matrix)) ** 0.5
    pixel_arcmin = pixel_mas / 60e3
    pad_arcmin = 6.0 * ASTROMETRY_LENGTH_ARCMIN
    ny_fft = int(np.ceil((NY * pixel_arcmin + pad_arcmin) / _FFT_STEP))
    nx_fft = int(np.ceil((NX * pixel_arcmin + pad_arcmin) / _FFT_STEP))
    rng = np.random.default_rng(seed)
    fields = _matern_field((ny_fft, nx_fft), ASTROMETRY_LENGTH_ARCMIN, 2, rng) * (mas / pixel_mas)
    scale = pixel_arcmin / _FFT_STEP
    coords = [np.clip((np.asarray(y, dtype=np.float64) - 1.0) * scale, 0.0, ny_fft - 1.0),
              np.clip((np.asarray(x, dtype=np.float64) - 1.0) * scale, 0.0, nx_fft - 1.0)]
    dx = map_coordinates(fields[0], coords, order=1)
    dy = map_coordinates(fields[1], coords, order=1)
    return x + dx, y + dy


TRUTH: dict[str, Any] = {}
LAYERS: dict[str, Any] = {}
ARMS: dict[str, Any] = {}
_EXP_CACHE = None
_RAYS_CACHE = None
_BRIGHT_CACHE = None
PLANE = None


def arms_of(truth: Any, wanted: Sequence[str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The arms of a truth file (or those ``wanted``) and the layers they need."""
    d = json.loads(str(truth["arms"]))
    arms = {arm: d["arms"][arm] for arm in wanted or d["arms"]}
    used = {name for names, _ in arms.values() for name in names}
    return {name: layer for name, layer in d["layers"].items() if name in used}, arms


def should_apply_chromatic(truth: Any, achromatic: bool = False) -> bool:
    """Apply chromatic PSF distortions only when both stars and galaxies carry spectral moments."""
    if achromatic:
        return False
    return all(k in truth for k in ("star_B_LN", "star_V_DCR", "gal_B_LN", "gal_V_DCR"))


def _start_worker(path: str | Path, wanted: Sequence[str] | None, rays_path: str = "", bright_path: str = "") -> None:
    """Pin a worker to one core and load the input catalogue."""
    global TRUTH, LAYERS, ARMS, PLANE, _RAYS_CACHE, _BRIGHT_CACHE
    pin_worker()
    TRUTH = dict(np.load(path))
    LAYERS, ARMS = arms_of(TRUTH, wanted)
    centre_key = tuple(float(v) for v in TRUTH["centre"])
    PLANE = (centre_key, tangent_plane(*centre_key))
    if rays_path:
        _RAYS_CACHE = (str(rays_path), dict(np.load(rays_path)))
    if bright_path:
        _BRIGHT_CACHE = (str(bright_path), dict(np.load(bright_path)))


def _load_exposure_cache(exp: str, out: Path, kit_dir: str | Path | None = None):
    global _EXP_CACHE
    kit_root = _kit_root(kit_dir)
    key = (exp, str(out), str(kit_root))
    if _EXP_CACHE is None or _EXP_CACHE[0] != key:
        psf = dict(np.load(out / f"truepsf/{exp}.npz"))
        kit = np.load(kit_root / f"kit/exp/{exp}.npz")
        heads = kit["heads"]
        sky_slope = np.asarray(kit["sky_slope"], dtype=np.float64) if "sky_slope" in kit.files else None
        _EXP_CACHE = (key, psf, heads, sky_slope)
    return _EXP_CACHE[1], _EXP_CACHE[2], _EXP_CACHE[3]


def _load_rays(path: str | Path):
    global _RAYS_CACHE
    key = str(path)
    if _RAYS_CACHE is None or _RAYS_CACHE[0] != key:
        _RAYS_CACHE = (key, dict(np.load(path)))
    return _RAYS_CACHE[1]


def _load_bright(path: str | Path):
    global _BRIGHT_CACHE
    key = str(path)
    if _BRIGHT_CACHE is None or _BRIGHT_CACHE[0] != key:
        _BRIGHT_CACHE = (key, dict(np.load(path)))
    return _BRIGHT_CACHE[1]


def draw_chip(task: tuple[str, int, dict[str, Any], Path]) -> tuple[str, int, int, int]:
    """Render one CCD of one exposure across all arms and write temporary ``.npy`` files."""
    from tael.colour_term import (
        exposure_geometry_from_header,
    )

    exp, ccd, cfg, out = task
    psf, heads, kit_sky_slope = _load_exposure_cache(exp, out, cfg.get("_kit_dir"))
    header = chip_header(heads[ccd + 1])
    pos_err = float(cfg.get("position_errors", 0.0))
    wcs = WCS(header)
    astro_seed = [cfg["seed"], int(exp), ccd, 2]
    centre_key = tuple(float(v) for v in TRUTH["centre"])
    plane = PLANE[1] if (PLANE is not None and PLANE[0] == centre_key) else tangent_plane(*centre_key)
    zp = header["PHOTZP"]
    drawer = ChipDrawer(header, psf["basis"][ccd], psf["frame"][ccd], lanczos=cfg.get("lanczos", 7))
    error = lambda x, y: interp_grid(psf["grids"][ccd], x, y)
    flux = lambda mag: 10 ** (-0.4 * (mag.astype(float) - zp))
    bf_slope = float(cfg.get("brighter_fatter_slope", BRIGHTER_FATTER_SLOPE))

    def bf_dist(mag_arr: np.ndarray) -> np.ndarray | float:
        if bf_slope == 0.0 or len(mag_arr) == 0:
            return 0.0
        d = np.zeros((len(mag_arr), 3), dtype=np.float64)
        d[:, 2] = brighter_fatter_dt(mag_arr, bf_slope)
        return d

    use_chromatic = should_apply_chromatic(TRUTH, cfg.get("achromatic", False))
    obs_geom = exposure_geometry_from_header(header) if use_chromatic else None
    g1_psf, g2_psf, t_psf = chip_psf_moments(psf["basis"][ccd, 0]) if use_chromatic else (0.0, 0.0, 0.18)
    g_psf = np.array([g1_psf, g2_psf], dtype=np.float64)
    color_shift = cfg.get("color_law_shift")

    def chrom_shift(x, y, b_ln, v_dcr):
        if not use_chromatic:
            return 0.0
        return megacam_chromatic_distortion(
            b_ln, v_dcr, ccd, x, y, obs_geom, t_psf, g_psf=g_psf, shift=color_shift
        )

    i, sx, sy = on_chip(wcs, plane, TRUTH["star_X"], TRUTH["star_Y"])
    sx, sy = _chip_astrometry_shift(sx, sy, header, pos_err, astro_seed)
    mag = TRUTH["star_MAG"][i]
    star_dist = (
        error(sx, sy)
        + bf_dist(mag)
        + (chrom_shift(sx, sy, TRUTH["star_B_LN"][i], TRUTH["star_V_DCR"][i]) if use_chromatic else 0.0)
    )
    stars = np.zeros((NY, NX), np.float32)
    drawer.add(stars, sx, sy, flux(mag), np.zeros(len(i), int), distortion=star_dist)
    if cfg.get("asteroids", False):
        ax, ay, amag = asteroids_in_exposure(
            wcs, (NY, NX), header["MJD-OBS"], header["EXPTIME"], plane, [cfg["seed"], 5]
        )
        if len(ax):
            drawer.add(stars, ax, ay, flux(amag), np.zeros(len(ax), int), distortion=error(ax, ay))
    if cfg["bright_stars"]:
        b = _load_bright(cfg["bright_stars"])
        bx, by = wcs.all_world2pix(np.stack([b["star_ra"], b["star_dec"]], 1), 1).T
        near = (bx > -BRIGHT_MARGIN) & (bx < NX + BRIGHT_MARGIN) & (by > -BRIGHT_MARGIN) & (by < NY + BRIGHT_MARGIN)
        if near.any():
            bx, by = bx[near], by[near]
            bx, by = _chip_astrometry_shift(bx, by, header, pos_err, astro_seed)
            center = wcs.all_world2pix([[header["CRVAL1"], header["CRVAL2"]]], 1)[0]
            add_stars(
                stars,
                drawer,
                bx,
                by,
                flux(b["star_r"][near]),
                *b["light"][list(b["exposure"]).index(exp)],
                tuple(center),
                error(bx, by),
            )
    rms, level = cfg["rms"][exp][ccd], exposure_sky(cfg, exp)
    rng = np.random.default_rng([cfg["seed"], int(exp), ccd])
    sky_noise = sky_photon_noise(rms, rng, (NY, NX))
    uneven = slow_sky(rms, np.random.default_rng([cfg["seed"], int(exp), ccd, 6]), (NY, NX))
    unit = rng.standard_normal(size=(NY, NX), dtype=np.float32)
    bright = mag < STAR_MAG
    signs = {1: 1.0}
    sky_flipped = None
    if any(sign == -1 for _, sign in ARMS.values()):
        signs[-1] = noise_sign((NY, NX), sx[bright] - 1, sy[bright] - 1, STAR_RADIUS)
        sky_flipped = np.where(signs[-1] < 0, paired_sky_noise(sky_noise, rms), sky_noise)
    use_bd = ("gal_BULGE_FRAC" in TRUTH) and not cfg.get("single_component", False)
    drawn, n_gal = {}, 0
    for name, (columns, part) in LAYERS.items():
        x, y, g1, g2 = (TRUTH[f"gal_{c}"] for c in columns)
        i, px, py = on_chip(wcs, plane, x, y)
        if part is not None:
            mine = TRUTH["gal_SLICE"][i] == part
            i, px, py = i[mine], px[mine], py[mine]
        px, py = _chip_astrometry_shift(px, py, header, pos_err, astro_seed)
        mag = TRUTH["gal_MAG"][i]
        base_dist = error(px, py) + bf_dist(mag)
        drawn[name] = np.zeros((NY, NX), np.float32)
        if use_bd:
            bf = TRUTH["gal_BULGE_FRAC"][i]
            d_hlr, b_hlr = TRUTH["gal_DISK_HLR"][i], TRUTH["gal_BULGE_HLR"][i]
            d_n, b_n = TRUTH["gal_DISK_N"][i], TRUTH["gal_BULGE_N"][i]
            dg1, dg2 = TRUTH[f"gal_DISK_{columns[2]}"][i], TRUTH[f"gal_DISK_{columns[3]}"][i]
            bg1, bg2 = TRUTH[f"gal_B{columns[2]}"][i], TRUTH[f"gal_B{columns[3]}"][i]
            f_tot = flux(mag)
            if use_chromatic and "gal_B_LN_BULGE" in TRUTH and "gal_B_LN_DISK" in TRUTH:
                disk_m = (1.0 - bf) > 0.0
                if disk_m.any():
                    d_dist = base_dist[disk_m] + chrom_shift(
                        px[disk_m], py[disk_m], TRUTH["gal_B_LN_DISK"][i[disk_m]], TRUTH["gal_V_DCR_DISK"][i[disk_m]]
                    )
                    drawer.add(
                        drawn[name],
                        px[disk_m],
                        py[disk_m],
                        f_tot[disk_m] * (1.0 - bf[disk_m]),
                        stamp_index(mag[disk_m], d_hlr[disk_m]),
                        (d_hlr[disk_m], d_n[disk_m], dg1[disk_m], dg2[disk_m]),
                        d_dist,
                    )
                bulge_m = bf > 0.0
                if bulge_m.any():
                    b_dist = base_dist[bulge_m] + chrom_shift(
                        px[bulge_m], py[bulge_m], TRUTH["gal_B_LN_BULGE"][i[bulge_m]], TRUTH["gal_V_DCR_BULGE"][i[bulge_m]]
                    )
                    drawer.add(
                        drawn[name],
                        px[bulge_m],
                        py[bulge_m],
                        f_tot[bulge_m] * bf[bulge_m],
                        stamp_index(mag[bulge_m], b_hlr[bulge_m]),
                        (b_hlr[bulge_m], b_n[bulge_m], bg1[bulge_m], bg2[bulge_m]),
                        b_dist,
                    )
            else:
                gal_dist = base_dist + (
                    chrom_shift(px, py, TRUTH["gal_B_LN"][i], TRUTH["gal_V_DCR"][i]) if use_chromatic else 0.0
                )
                size_idx = stamp_index(mag, np.maximum(d_hlr, b_hlr))
                drawer.add(
                    drawn[name],
                    px,
                    py,
                    f_tot,
                    size_idx,
                    ((1.0 - bf, d_hlr, d_n, dg1, dg2), (bf, b_hlr, b_n, bg1, bg2)),
                    gal_dist,
                )
        else:
            gal_dist = base_dist + (
                chrom_shift(px, py, TRUTH["gal_B_LN"][i], TRUTH["gal_V_DCR"][i]) if use_chromatic else 0.0
            )
            hlr, n = TRUTH["gal_HLR"][i], TRUTH["gal_N"][i]
            drawer.add(drawn[name], px, py, flux(mag), stamp_index(mag, hlr), (hlr, n, g1[i], g2[i]), gal_dist)
        n_gal += len(i)
    if cfg["rays"]:
        exptime = float(header.get("EXPTIME", 0.0) or 0.0)
        cr_scale = exptime / COSMIC_RAY_REF_EXPTIME if exptime > 0.0 else 1.0
        rays = rms * cosmic_rays(
            _load_rays(cfg["rays"]),
            np.random.default_rng([cfg["seed"], int(exp), ccd, 1]),
            scale=cr_scale,
            rms=rms,
        )
        trail_rate = float(cfg.get("satellite_trail_rate", SAT_TRAIL_CCD_RATE))
        trails = satellite_trails(rms, np.random.default_rng([cfg["seed"], int(exp), ccd, 4]), rate=trail_rate)
        exp_slopes = cfg.get("sky_slopes", {}).get(exp)
        if exp_slopes is not None:
            chip_slope = exp_slopes[ccd]
        elif kit_sky_slope is not None and ccd < len(kit_sky_slope):
            chip_slope = kit_sky_slope[ccd]
        else:
            chip_slope = None
        sky_grad = (
            sky_gradient(level, np.random.default_rng([cfg["seed"], int(exp), ccd, 3]), slope=chip_slope)
            if cfg.get("sky_slope", True)
            else 0.0
        )
    else:
        trails = 0.0
        sky_grad = 0.0
    extra_sky: np.ndarray | float = 0.0
    if cfg.get("cirrus_glow", False):
        ebv_med = float(np.median(TRUTH["gal_EBV"])) if "gal_EBV" in TRUTH else 0.0
        if ebv_med > 0.0:
            extra_sky = extra_sky + sample_cirrus_wcs(
                (NY, NX), wcs, plane, float(cfg["cirrus_glow"]) * ebv_med, "r", zp, [cfg["seed"], 9], high_pass_arcmin=0.0
            )
    do_cti = bool(cfg.get("serial_cti", bool(cfg.get("untrimmed", False))))
    for arm, (parts, sign) in ARMS.items():
        light = stars + sum(drawn[p] for p in parts) + extra_sky
        if cfg["bright_stars"]:
            sky = level if cfg["rays"] else sky_level(rms)
            light = bleed(light + sky) - sky
        src_noise = np.sqrt(np.maximum(light, np.float32(0.0)) / np.float32(GAIN)) * unit
        if sign == 1:
            noise = sky_noise + uneven + src_noise
        else:
            noise = sky_flipped + (uneven + src_noise) * signs[sign]
        if cfg["rays"]:
            base = light + level + sky_grad + noise
            with_rays = base + rays + trails
            if do_cti:
                with_rays = apply_serial_cti(with_rays, ccd, sky=level, rms=rms)
            images = {
                arm: np.clip(np.rint(base), 0, CEILING).astype(np.int16),
                f"{arm}-rays": np.clip(np.rint(with_rays), 0, CEILING).astype(np.int16),
            }
        else:
            images = {arm: (light + noise).astype(np.float32)}
            if cfg["bright_stars"]:
                images[arm] = np.minimum(images[arm], np.float32(CEILING - sky))
        for name, image in images.items():
            np.save(out / f"tmp/{exp}-{ccd:02d}-{name}.npy", image)
    return exp, ccd, n_gal, int(bright.sum())


def _replace(hdus: list[fits.PrimaryHDU | fits.ImageHDU], path: Path) -> None:
    """Atomically write an HDUList to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, path)


# @sc [decision:images_and_psf.dead_pixels]
def _assemble(task: tuple) -> None:
    """Exposure files in ShapePipe's layout: one image per arm, one 1/rms^2 weight and flag map for all.

    The dead pixels of the real chip are 0 in a delivered image, as CFHT leaves them. When
    ``untrimmed`` is True, science chips are embedded into untrimmed ``(4644, 2112)`` MegaCam
    geometry so ShapePipe's ``input_type: data`` pipeline runs readout pickup, serial CTI,
    overscan trimming, and amplifier-step checks identically to real exposures.
    """
    exp, part, arms, out, rms, kit_dir, untrimmed = task
    kit = np.load(_kit_root(kit_dir) / f"kit/exp/{exp}.npz")
    heads = [chip_header(t) for t in kit["heads"][1:]]
    if part in arms:
        files = [out / f"tmp/{exp}-{c:02d}-{part}.npy" for c in range(40)]
        data, path = list(map(np.load, files)), out / f"{part}/images/SP_exp/simu_image-{exp}.fits"
        if data[0].dtype == np.int16:
            for image, flag in zip(data, kit["flag"]):
                image[flag & DEAD_PIXEL != 0] = 0
        if untrimmed and part.endswith("-rays"):
            padded, padded_heads = [], []
            for ccd, (image, hdr) in enumerate(zip(data, heads)):
                img_u, hdr_u = pad_megacam_untrimmed(image, hdr, rng=np.random.default_rng([int(exp), ccd, 9]))
                padded.append(img_u)
                padded_heads.append(hdr_u)
            data, heads = padded, padded_heads
    else:
        flag = kit["flag"]
        if part == "flag":
            data = flag.astype(np.int16)
        else:
            inv_var = (1.0 / np.square(np.asarray(rms, dtype=np.float32)))[:, None, None]
            data = np.where(flag == 0, inv_var, np.float32(0.0)).astype(np.float32)
        trimmed_arms = [a for a in arms if not (untrimmed and a.endswith("-rays"))]
        untrimmed_arms = [a for a in arms if untrimmed and a.endswith("-rays")]
        primary = fits.PrimaryHDU(header=fits.Header.fromstring(str(kit["heads"][0])))
        if trimmed_arms:
            path = out / f"shared/simu_{part}-{exp}.fits"
            _replace([primary] + [fits.ImageHDU(d, header=h) for d, h in zip(data, heads)], path)
            for arm in trimmed_arms:
                link = out / f"{arm}/images/SP_exp/simu_{part}-{exp}.fits"
                link.parent.mkdir(parents=True, exist_ok=True)
                link.unlink(missing_ok=True)
                os.link(path, link)
        if untrimmed_arms:
            padded, padded_heads = [], []
            for d, h in zip(data, heads):
                d_u, h_u = pad_megacam_untrimmed(d, h, rng=None)
                padded.append(d_u)
                padded_heads.append(h_u)
            path_u = out / f"shared/simu_{part}_untrimmed-{exp}.fits"
            _replace([primary] + [fits.ImageHDU(d, header=h) for d, h in zip(padded, padded_heads)], path_u)
            for arm in untrimmed_arms:
                link = out / f"{arm}/images/SP_exp/simu_{part}-{exp}.fits"
                link.parent.mkdir(parents=True, exist_ok=True)
                link.unlink(missing_ok=True)
                os.link(path_u, link)
        return
    _replace(
        [fits.PrimaryHDU(header=fits.Header.fromstring(str(kit["heads"][0])))]
        + [fits.ImageHDU(d, header=h) for d, h in zip(data, heads)],
        path,
    )
    for f in files:
        f.unlink()


def _coadd(task: tuple[str, str, Path, int, dict[str, Any]]) -> None:
    """The arm's tile on the real tile's pixel grid, coadded by SWarp as the real one is, from the arm's own exposures."""
    tile, arm, out, threads, cfg = task
    header, exps = tile_header(tile, kit_dir=cfg.get("_kit_dir"))
    exps = [e for e in exps if e in cfg["rms"]]
    kept = set(exps)
    name = tile.replace(".", "-")
    tmp, sp = out / f"tmp/swarp-{name}-{arm}", out / f"{arm}/images"
    tmp.mkdir(parents=True, exist_ok=True)
    (sp / "SP_tiles").mkdir(parents=True, exist_ok=True)
    image, weight = tmp / f"CFIS_simu_image-{name}.fits", tmp / f"CFIS_simu_weight-{name}.fits"
    files = lambda kind: [sp / f"SP_exp/simu_{kind}-{e}.fits" for e in exps]
    run_swarp(
        files("image"), files("weight"), image, weight, header,
        sky="mesh" if cfg["rays"] else None, threads=threads, swarp=cfg["swarp"], libraries=_kit_root(cfg["_kit_dir"]) / "lib",
    )
    with fits.open(image, mode="update") as f:
        h = f[0].header
        h.remove("HISTORY", ignore_missing=True, remove_all=True)
        for line in header["HISTORY"]:
            s = str(line).strip()
            m = re.search(r"(\d{7})p\.fits", s)
            if m and m.group(1) not in kept:
                continue
            h.add_history(re.sub(r"(\d{7})p\.fits", r"simu_image-\1.fits", s))
    for f in (weight, image):
        shutil.move(f, sp / "SP_tiles" / f.name)
    shutil.rmtree(tmp)


def _make_psf(task: tuple) -> None:
    """Worker computing and saving ``truepsf/<exp>.npz`` for one exposure."""
    exp, cfg, prior, stars, smooth, out = task
    np.savez(out / f"truepsf/{exp}.npz", **exposure_psf(exp, cfg, prior, stars, smooth))


def draw_r_band(
    cfg: dict[str, Any],
    truth_path: str | Path,
    prior_path: str | Path,
    out: str | Path,
    *,
    arms: Sequence[str] | None = None,
    exposures: Sequence[str] | None = None,
    delivered: str | Path = "",
    smooth_wings: bool = True,
    bright_stars: str | Path = "",
    achromatic: bool = False,
    single_component: bool = False,
    position_errors: float = 0.0,
    color_law_shift: tuple[float, float] | None = None,
    lanczos: bool | int = 7,
    brighter_fatter_slope: float = BRIGHTER_FATTER_SLOPE,
    sky_slope: bool = True,
    satellite_trail_rate: float = SAT_TRAIL_CCD_RATE,
    serial_cti: bool | None = None,
    untrimmed: bool = False,
    asteroids: bool = False,
    cirrus_glow: float = 0.0,
    swarp: str = "",
    workers: int | None = None,
    kit_dir: str | Path | None = None,
    val_stars_path: str | Path | None = None,
) -> list[str]:
    """Draw MegaCam ``r`` exposures and SWarp tile coadds for one block into ``out``.

    ``position_errors`` [mas, rms per axis] displaces objects on each chip with a spatially correlated
    astrometric field (`ASTROMETRY_LENGTH_ARCMIN`). ``untrimmed=True`` writes untrimmed ``(4644, 2112)``
    MegaCam ``-rays`` MEFs with forward serial CTI applied so ShapePipe's ``input_type: data`` pipeline
    runs readout pickup, CTI inversion, overscan trimming, master flats, and amplifier-step checks.
    Returns the list of drawn arm names (including ``<arm>-rays`` when ``delivered`` is set).
    """
    if bright_stars and not smooth_wings:
        raise ValueError("bright_stars cannot be combined with smooth_wings=False")
    out_dir = Path(out)
    kit_root = _kit_root(kit_dir)
    n_workers = int(workers) if workers is not None else (os.cpu_count() or 1)
    run_cfg = dict(cfg) | {
        "rays": str(delivered) if delivered else "",
        "bright_stars": str(bright_stars) if bright_stars else "",
        "achromatic": bool(achromatic),
        "single_component": bool(single_component),
        "position_errors": float(position_errors),
        "color_law_shift": color_law_shift,
        "lanczos": lanczos,
        "brighter_fatter_slope": float(brighter_fatter_slope),
        "sky_slope": bool(sky_slope),
        "satellite_trail_rate": float(satellite_trail_rate),
        "serial_cti": bool(untrimmed) if serial_cti is None else bool(serial_cti),
        "untrimmed": bool(untrimmed),
        "asteroids": bool(asteroids),
        "cirrus_glow": float(cirrus_glow),
        "swarp": str(swarp),
        "_kit_dir": str(kit_root),
    }
    run_cfg["rms"] = cfg.get("white_rms") or {e: [r / FAINT_LIGHT for r in rms] for e, rms in cfg["rms"].items()}
    exps = list(exposures) if exposures else list(run_cfg["rms"])
    for d in ("truepsf", "tmp", "shared"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    clean = list(arms_of(np.load(truth_path), arms)[1])
    drawn_arms = clean + [f"{arm}-rays" for arm in clean if delivered]
    (out_dir / "arms.txt").write_text("".join(f"{arm}\n" for arm in drawn_arms))

    val_path = Path(val_stars_path) if val_stars_path is not None else (kit_root / "kit/trial/val.npz")
    stars, prior = _load_held_out_stars(val_path if val_path.is_file() else None), dict(np.load(prior_path))
    stars = {k: v[np.isin(stars["exposure"], [int(e) for e in exps])] for k, v in stars.items()}

    mp_ctx = get_context("spawn")
    with ProcessPoolExecutor(max(1, min(n_workers, len(exps))), mp_context=mp_ctx) as pool:
        list(pool.map(_make_psf, [(e, run_cfg, prior, stars, smooth_wings, out_dir) for e in exps]))
    print("true PSFs drawn", flush=True)
    with ProcessPoolExecutor(
        max(1, min(n_workers, len(exps) * 40)),
        mp_context=mp_ctx,
        initializer=_start_worker,
        initargs=(str(truth_path), arms, run_cfg["rays"], run_cfg["bright_stars"]),
    ) as pool:
        for r in pool.map(draw_chip, [(e, c, run_cfg, out_dir) for e in exps for c in range(40)]):
            if r[1] == 39:
                print(
                    f"exposure {r[0]} drawn (last chip: {r[2]} galaxies in all layers, {r[3]} stars with r < 22.5)",
                    flush=True,
                )
    assemble_tasks = [
        (e, part, drawn_arms, out_dir, run_cfg["rms"][e], str(kit_root), bool(untrimmed))
        for e in exps
        for part in ("weight", "flag", *drawn_arms)
    ]
    with ProcessPoolExecutor(max(1, min(n_workers, len(assemble_tasks))), mp_context=mp_ctx) as pool:
        list(pool.map(_assemble, assemble_tasks))
    if not exposures:
        coadd_pairs = [(t, arm) for t in run_cfg["tiles"] for arm in clean]
        if coadd_pairs:
            swarp_threads = max(1, min(8, max(1, n_workers // len(coadd_pairs))))
            coadd_workers = max(1, min(len(coadd_pairs), max(1, n_workers // swarp_threads)))
            with ProcessPoolExecutor(coadd_workers, mp_context=mp_ctx) as pool:
                list(pool.map(_coadd, [(t, arm, out_dir, swarp_threads, run_cfg) for t, arm in coadd_pairs]))
            if delivered:
                for t, arm in coadd_pairs:
                    name = t.replace(".", "-")
                    src_dir = out_dir / arm / "images/SP_tiles"
                    dst_dir = out_dir / f"{arm}-rays/images/SP_tiles"
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    for kind in ("image", "weight"):
                        src = src_dir / f"CFIS_simu_{kind}-{name}.fits"
                        dst = dst_dir / src.name
                        dst.unlink(missing_ok=True)
                        try:
                            os.link(src, dst)
                        except OSError:
                            shutil.copy2(src, dst)
    shutil.rmtree(out_dir / "tmp")
    print("done", flush=True)
    return drawn_arms
