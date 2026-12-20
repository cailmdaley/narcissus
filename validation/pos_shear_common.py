"""Shared real ShapePipe v2.1.0-rc.2 driver and padded-sky simulator for position-shearing calibration tests.

Every measurement uses real SExtractor 2.25.0 (inside ``shapepipe-develop-240b37e4.sif``)
and real ShapePipe ``v2.1.0-rc.2`` GPU ``JaxEngine`` (``FusionFilter``, ``fitgauss``,
``STAMP_SIZE=51``, ``dilate_neighbour=1``) with exact UNIONS ``v2.1.0-rc.2`` cuts
(``S/N > 10``, ``T/T_PSF > 0.4``, ``T < 10``, ``|g| < 1``, ``R_joint = R_g + R_S``).

All SExtractor temporary FITS and checkimages stay inside ``$SLURM_TMPDIR``.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.images.multiband import (
    MultibandTileConditions,
    _render_band_noiseless_jax,
    _stamp_second_moments,
    default_unions_band_conditions,
    make_moffat_psf_stamp,
)
from narcissus.images.sampling import (
    UNIONS_BANDS,
    MultibandTruthCatalog,
    _draw_unions_6band_galaxies_np,
    _load_unions_sed_tables_np,
    build_seed_manifest,
    compute_galaxy_chromatic_moments,
    native_object_id,
)

PIXEL_SCALE: float = 0.1857
SP_STAMP_SIZE: int = 51
SP_DILATE_NEIGHBOUR: int = 1
MCAL_STEP: float = 0.01
MCAL_TYPES: tuple[str, ...] = ("noshear", "1p", "1m", "2p", "2m")
UNIONS_DARK_RC2_TOMO_EDGES: tuple[float, ...] = (0.10, 0.38, 0.55, 0.75, 1.20)

DEFAULT_SIF = Path("/scratch/cdaley/v2-1-0-edge/assets/shapepipe-develop-240b37e4.sif")
DEFAULT_SP_DIR = Path("/scratch/cdaley/pos-shear-cal/shapepipe-v2.1.0-rc.2")

_SEX_PARAM_CONTENT = """NUMBER
X_IMAGE
Y_IMAGE
XWIN_IMAGE
YWIN_IMAGE
FLUX_AUTO
FLUXERR_AUTO
MAG_AUTO
FLUX_RADIUS
SNR_WIN
FLAGS
"""


# ---------------------------------------------------------------------------
# ShapePipe v2.1.0-rc.2 JaxEngine & Batched SExtractor 2.25.0
# ---------------------------------------------------------------------------


def import_v210_jax_engine(sp_dir: Path = DEFAULT_SP_DIR):
    """Import ShapePipe v2.1.0-rc.2 JaxEngine without ngmix/numba dependencies."""
    src_dir = str(sp_dir / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if "shapepipe" not in sys.modules:
        pkg = types.ModuleType("shapepipe")
        pkg.__path__ = [str(sp_dir / "src" / "shapepipe")]
        sys.modules["shapepipe"] = pkg
    from shapepipe.modules.ngmix_package.jax_backend import JaxEngine  # noqa: E402

    return JaxEngine


_ENGINE_CACHE: dict[tuple[str, str, int], Any] = {}


def get_sp_jax_engine(
    *,
    metacal_noise: str = "fusion",
    metacal_psf: str = "fitgauss",
    batch_size: int = 512,
    sp_dir: Path = DEFAULT_SP_DIR,
):
    key = (metacal_noise, metacal_psf, batch_size)
    if key not in _ENGINE_CACHE:
        JaxEngine = import_v210_jax_engine(sp_dir)
        _ENGINE_CACHE[key] = JaxEngine(
            metacal_noise=metacal_noise,
            metacal_psf=metacal_psf,
            batch_size=batch_size,
            fp32_metacal=False,
        )
    return _ENGINE_CACHE[key]


def write_fits_with_wcs(path: Path, data: np.ndarray, pixel_scale: float = PIXEL_SCALE) -> None:
    hdu = fits.PrimaryHDU(np.ascontiguousarray(data, dtype=np.float32))
    ny, nx = data.shape
    hdr = hdu.header
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = 0.5 * (nx + 1)
    hdr["CRPIX2"] = 0.5 * (ny + 1)
    hdr["CRVAL1"] = 187.0
    hdr["CRVAL2"] = 38.5
    cd = pixel_scale / 3600.0
    hdr["CD1_1"] = -cd
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = cd
    hdr["EQUINOX"] = 2000.0
    hdr["MAGZP"] = 30.0
    hdu.writeto(path, overwrite=True)


def run_sextractor_v210_batch(
    arm_data: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
    work_root: Path | None = None,
    border_px: int = 16,
    max_concurrent: int = 8,
) -> dict[str, dict[str, Any]]:
    """Run real SExtractor 2.25.0 across multiple arms in ONE Apptainer SIF call."""
    tmp_base = Path(work_root or os.environ.get("SLURM_TMPDIR", "/tmp"))
    tmp_base.mkdir(parents=True, exist_ok=True)
    cfg_dir = sp_dir / "workflow" / "config" / "cfis"
    dot_sex = cfg_dir / "default_tile.sex"
    dot_conv = cfg_dir / "gauss_3.0_7x7.conv"

    arm_names = list(arm_data.keys())
    with tempfile.TemporaryDirectory(dir=tmp_base, prefix="sp_sex_") as td:
        tdir = Path(td)
        par_f = tdir / "pos_shear.param"
        par_f.write_text(_SEX_PARAM_CONTENT)

        cmds = []
        for idx, an in enumerate(arm_names):
            img, wht = arm_data[an]
            img_f = tdir / f"img_{idx}.fits"
            wht_f = tdir / f"wht_{idx}.fits"
            cat_f = tdir / f"cat_{idx}.fits"
            bkg_f = tdir / f"bkg_{idx}.fits"
            seg_f = tdir / f"seg_{idx}.fits"
            write_fits_with_wcs(img_f, img)
            write_fits_with_wcs(wht_f, wht)
            cmds.append(
                f"/usr/bin/source-extractor {img_f} -c {dot_sex} "
                f"-PARAMETERS_NAME {par_f} -FILTER_NAME {dot_conv} "
                f"-STARNNW_NAME /usr/share/source-extractor/default.nnw "
                f"-CATALOG_TYPE FITS_1.0 -CATALOG_NAME {cat_f} "
                f"-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE {wht_f} "
                f"-CHECKIMAGE_TYPE BACKGROUND,SEGMENTATION "
                f"-CHECKIMAGE_NAME {bkg_f},{seg_f} -VERBOSE_TYPE QUIET"
            )

        # Bounded concurrency inside one container invocation
        lines = ["set -u", "FAIL=0", "PIDS=()"]
        for c in cmds:
            lines.append(f"({c}) & PIDS+=($!)")
            lines.append(
                f'while [ "$(jobs -r | wc -l)" -ge {int(max_concurrent)} ]; do sleep 0.05; done'
            )
        lines.append('for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done; exit $FAIL')
        batch_script = "\n".join(lines) + "\n"

        binds = {str(tdir), str(cfg_dir)}
        cmd = [
            "apptainer",
            "exec",
            "--cleanenv",
            *[arg for b in sorted(binds) for arg in ("--bind", b)],
            str(sif_path),
            "bash",
            "-c",
            batch_script,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"batched SExtractor failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )

        results: dict[str, dict[str, Any]] = {}
        for idx, an in enumerate(arm_names):
            img, _ = arm_data[an]
            ny, nx = img.shape
            with fits.open(tdir / f"cat_{idx}.fits") as hdul:
                tab = hdul[1].data
                number = np.asarray(tab["NUMBER"], dtype=np.int32)
                x0 = np.asarray(tab["XWIN_IMAGE"], dtype=np.float64) - 1.0
                y0 = np.asarray(tab["YWIN_IMAGE"], dtype=np.float64) - 1.0
                x_bary = np.asarray(tab["X_IMAGE"], dtype=np.float64) - 1.0
                y_bary = np.asarray(tab["Y_IMAGE"], dtype=np.float64) - 1.0
                bad_win = (~np.isfinite(x0)) | (~np.isfinite(y0))
                x0 = np.where(bad_win, x_bary, x0)
                y0 = np.where(bad_win, y_bary, y0)
                flux_auto = np.asarray(tab["FLUX_AUTO"], dtype=np.float32)
                mag_auto = np.asarray(tab["MAG_AUTO"], dtype=np.float32)
                flux_radius = np.asarray(tab["FLUX_RADIUS"], dtype=np.float32)
                snr_win = np.asarray(tab["SNR_WIN"], dtype=np.float32)
                flags = np.asarray(tab["FLAGS"], dtype=np.int32)
            with fits.open(tdir / f"bkg_{idx}.fits") as hb:
                bkg = np.asarray(hb[0].data, dtype=np.float32)
            with fits.open(tdir / f"seg_{idx}.fits") as hs:
                seg = np.asarray(hs[0].data, dtype=np.int32)

            keep = (x0 >= border_px) & (x0 < nx - border_px) & (y0 >= border_px) & (y0 < ny - border_px)
            results[an] = {
                "number": number[keep],
                "x0": x0[keep],
                "y0": y0[keep],
                "flux_auto": flux_auto[keep],
                "mag_auto": mag_auto[keep],
                "flux_radius": flux_radius[keep],
                "snr_win": snr_win[keep],
                "flags": flags[keep],
                "bkg": bkg,
                "seg": seg,
            }
    return results


def pad_psf_to_size(psf: np.ndarray, target_size: int = SP_STAMP_SIZE) -> np.ndarray:
    p = np.asarray(psf, dtype=np.float64)
    p = p / max(float(np.sum(p)), 1e-30)
    py, px = p.shape
    if py == target_size and px == target_size:
        return p.copy()
    out = np.zeros((target_size, target_size), dtype=np.float64)
    if target_size >= py and (target_size - py) % 2 == 0 and (target_size - px) % 2 == 0:
        dy = (target_size - py) // 2
        dx = (target_size - px) // 2
        out[dy : dy + py, dx : dx + px] = p
        return out
    cy_in, cx_in = py // 2, px // 2
    cy_out, cx_out = target_size // 2, target_size // 2
    h = min(cy_in, cy_out)
    out[cy_out - h : cy_out + h + 1, cx_out - h : cx_out + h + 1] = p[
        cy_in - h : cy_in + h + 1, cx_in - h : cx_in + h + 1
    ]
    out /= max(float(np.sum(out)), 1e-30)
    return out


def extract_sp_stamps(
    img_sub: np.ndarray,
    wht: np.ndarray,
    seg: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    number: np.ndarray,
    stamp_size: int = SP_STAMP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = len(x0)
    s = int(stamp_size)
    half = 0.5 * (s - 1)
    ix0 = np.rint(x0 - half).astype(np.int32)
    iy0 = np.rint(y0 - half).astype(np.int32)
    off_col = (x0 - (ix0 + half)).astype(np.float64)
    off_row = (y0 - (iy0 + half)).astype(np.float64)
    offsets = np.column_stack([off_row, off_col])

    ny, nx = img_sub.shape
    gals = np.zeros((m, s, s), dtype=np.float64)
    whts = np.zeros((m, s, s), dtype=np.float64)
    segs = np.zeros((m, s, s), dtype=np.int32)
    has_fp = np.zeros(m, dtype=bool)
    for i in range(m):
        y_s, x_s = int(iy0[i]), int(ix0[i])
        y_e, x_e = y_s + s, x_s + s
        sy0, sy1 = max(0, y_s), min(ny, y_e)
        sx0, sx1 = max(0, x_s), min(nx, x_e)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        dy0, dx0 = sy0 - y_s, sx0 - x_s
        sl_d = (slice(dy0, dy0 + (sy1 - sy0)), slice(dx0, dx0 + (sx1 - sx0)))
        sl_s = (slice(sy0, sy1), slice(sx0, sx1))
        gals[i][sl_d] = img_sub[sl_s]
        whts[i][sl_d] = wht[sl_s]
        segs[i][sl_d] = seg[sl_s]
        has_fp[i] = bool(np.any(segs[i] == int(number[i])))
    return gals, whts, segs, offsets, has_fp


def sp_position_seed(x0: float, y0: float, tile_seed: int) -> int:
    bx = int(math.floor(x0 * PIXEL_SCALE / 3.0))
    by = int(math.floor(y0 * PIXEL_SCALE / 3.0))
    return int(((bx * 73856093) ^ (by * 19349663) ^ (tile_seed * 83492791)) & 0x7FFFFFFF)


def uberseg_mask_v210(seg: np.ndarray, object_number: int, dilate_neighbour: int = SP_DILATE_NEIGHBOUR) -> np.ndarray:
    """Exact port of ShapePipe v2.1.0-rc.2 ngmix.uberseg_mask."""
    masked = np.zeros(seg.shape, dtype=bool)
    nz = seg != 0
    if not np.any(nz):
        return masked
    labels = seg[nz]
    if np.all(labels == object_number):
        return masked
    obj_pix = np.argwhere(nz)
    grid = np.indices(seg.shape).reshape(2, -1).T
    _, nearest = cKDTree(obj_pix).query(grid)
    masked |= labels[nearest].reshape(seg.shape) != object_number
    if dilate_neighbour > 0:
        masked |= binary_dilation((seg != 0) & (seg != object_number), iterations=dilate_neighbour)
    return masked


def build_v210_obs_dict(
    gal: np.ndarray,
    wht: np.ndarray,
    seg: np.ndarray,
    object_number: int,
    psf_s: np.ndarray,
    offset: np.ndarray,
    seed: int,
    *,
    pixel_scale: float = PIXEL_SCALE,
    dilate_neighbour: int = SP_DILATE_NEIGHBOUR,
    noise_sign: float = 1.0,
) -> dict[str, np.ndarray] | None:
    """Exact pure-NumPy equivalent of v2.1.0-rc.2 sp_obs_arrays([make_ngmix_observation(...)])."""
    rng = np.random.RandomState(int(seed))
    defect = (~np.isfinite(wht)) | (wht <= 0)
    clean = ~defect
    if not np.any(clean):
        return None
    neighbour_side = uberseg_mask_v210(seg, object_number, dilate_neighbour)
    weighted = clean & (~neighbour_side)

    wmap = np.zeros_like(gal, dtype=np.float64)
    wmap[weighted] = wht[weighted]
    valid_w = np.isfinite(wht) & (wht > 0)
    safe_w = np.where(valid_w, wht, 1.0).astype(np.float64)
    inv_sqrt_w = 1.0 / np.sqrt(safe_w)
    sig_noise = np.where(valid_w, inv_sqrt_w, float(np.median(inv_sqrt_w[clean])))
    if not np.all(sig_noise > 0):
        return None

    noise_img = float(noise_sign) * rng.standard_normal(gal.shape) * sig_noise
    noise_img_gal = float(noise_sign) * rng.standard_normal(gal.shape) * sig_noise
    gal_filled = np.where(clean, gal, noise_img_gal).astype(np.float64)

    jac = np.array([[pixel_scale, 0.0], [0.0, pixel_scale]], dtype=np.float64)
    return {
        "image": gal_filled[None, :, :],
        "weight": wmap[None, :, :],
        "noise": noise_img[None, :, :],
        "psf": psf_s[None, :, :],
        "jac": jac[None, :, :],
        "offset": np.asarray(offset, dtype=np.float64)[None, :],
        "psf_offset": np.zeros((1, 2), dtype=np.float64),
    }


def unpack_jax_results(m: int, kept_i: list[int], jax_res: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    g_out = np.full((m, 5, 2), np.nan, dtype=np.float32)
    T_out = np.full((m, 5), np.nan, dtype=np.float32)
    s2n_out = np.full((m, 5), np.nan, dtype=np.float32)
    flux_out = np.full((m, 5), np.nan, dtype=np.float32)
    T_rec_out = np.full(m, np.nan, dtype=np.float32)
    mcal_fl = np.ones(m, dtype=np.int32)

    for idx_i, r in zip(kept_i, jax_res):
        rd = r["resdict"]
        all_ok = True
        for k, tname in enumerate(MCAL_TYPES):
            rt = rd.get(tname, {})
            if int(rt.get("flags", 1)) == 0:
                g_out[idx_i, k] = rt["g"]
                T_out[idx_i, k] = rt["T"]
                s2n_out[idx_i, k] = rt["s2n"]
                flux_out[idx_i, k] = rt["flux"]
            else:
                all_ok = False
        mcal_fl[idx_i] = 0 if all_ok else 1
        T_rec_out[idx_i] = float(r["reconv"]["T_psf"])

    R11 = ((g_out[:, 1, 0] - g_out[:, 2, 0]) / (2.0 * MCAL_STEP)).astype(np.float32)
    R22 = ((g_out[:, 3, 1] - g_out[:, 4, 1]) / (2.0 * MCAL_STEP)).astype(np.float32)
    return {
        "g": g_out,
        "T": T_out,
        "s2n": s2n_out,
        "flux": flux_out,
        "T_psf_reconv": T_rec_out,
        "R11": R11,
        "R22": R22,
        "mcal_flags": mcal_fl,
    }


def run_sp_jax_on_det(
    img_sub: np.ndarray,
    wht: np.ndarray,
    seg: np.ndarray,
    psf_stamp: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    number: np.ndarray,
    *,
    pixel_scale: float = PIXEL_SCALE,
    stamp_size: int = SP_STAMP_SIZE,
    metacal_noise: str = "fusion",
    dilate_neighbour: int = SP_DILATE_NEIGHBOUR,
    tile_seed: int = 0,
    noise_sign: float = 1.0,
    sp_dir: Path = DEFAULT_SP_DIR,
) -> dict[str, np.ndarray]:
    """Run real ShapePipe v2.1.0-rc.2 GPU JaxEngine on detected objects."""
    m = len(number)
    if m == 0:
        return unpack_jax_results(0, [], [])

    psf_s = pad_psf_to_size(psf_stamp, stamp_size)
    gals, whts, segs, offsets, has_fp = extract_sp_stamps(
        img_sub, wht, seg, x0, y0, number, stamp_size=stamp_size
    )
    seeds = np.array([sp_position_seed(float(x0[i]), float(y0[i]), tile_seed) for i in range(m)], dtype=np.int64)
    valid_idx = np.flatnonzero(has_fp & (np.sum(whts > 0, axis=(1, 2)) > 20))

    objs_arr = []
    cen_sigmas = []
    kept_i = []
    for idx_i in valid_idx:
        od = build_v210_obs_dict(
            gals[idx_i],
            whts[idx_i],
            segs[idx_i],
            int(number[idx_i]),
            psf_s,
            offsets[idx_i],
            int(seeds[idx_i]),
            pixel_scale=pixel_scale,
            dilate_neighbour=dilate_neighbour,
            noise_sign=noise_sign,
        )
        if od is not None:
            objs_arr.append(od)
            cen_sigmas.append(pixel_scale)
            kept_i.append(int(idx_i))

    if not objs_arr:
        return unpack_jax_results(m, [], [])
    engine = get_sp_jax_engine(metacal_noise=metacal_noise, metacal_psf="fitgauss", sp_dir=sp_dir)
    jax_res = engine.run(objs_arr, cen_sigmas)
    return unpack_jax_results(m, kept_i, jax_res)


# ---------------------------------------------------------------------------
# Padded Stationary Sky Catalog Generator (Unclustered Poisson OR Clustered SKiLLS)
# ---------------------------------------------------------------------------


def sample_padded_tile(
    *,
    tile_id: str,
    nx: int = 2048,
    ny: int = 2048,
    pad_px: int = 128,
    pixel_scale: float = PIXEL_SCALE,
    seed: int = 42,
    gal_density_arcmin2: float = 22.0,
    star_density_arcmin2: float = 1.8,
    cluster_mode: str = "poisson",
    cluster_pair_fraction: float = 0.0,
    powerlaw_gamma: float = 0.8,
    powerlaw_r_range_arcsec: tuple[float, float] = (0.25, 8.0),
    same_z_pair_frac: float = 0.85,
    mag_r_range: tuple[float, float] = (18.5, 25.0),
    include_faint_bg: bool = False,
    faint_bg_density_arcmin2: float = 90.0,
    faint_bg_mag_range: tuple[float, float] = (24.5, 27.5),
    bulge_disc: bool = True,
) -> MultibandTruthCatalog:
    """Sample a padded ``[-pad_px, nx+pad_px) x [-pad_px, ny+pad_px)`` stationary sky.

    Because sources extend ``pad_px`` (=128 px > 2% * 1152 px = 23 px) beyond all four
    tile boundaries, global astrometric shear ``A(±gamma)`` around the tile center produces
    ZERO boundary clipping or edge-density anisotropy inside ``[0, nx) x [0, ny)``.

    Supported ``cluster_mode`` values:
      - ``"poisson"``: strictly unclustered uniform Poisson positions (``w(theta) == 0``).
      - ``"powerlaw_skills"``: Neyman-Scott physical pair/group clustering with radial PDF
        ``p(r) ~ r^(1 - powerlaw_gamma)`` over ``powerlaw_r_range_arcsec`` (reproducing
        ``w(theta) ~ theta^-0.8``) and ``same_z_pair_frac`` of clustered companions sharing
        their host's redshift (within ``sigma_z = 0.015``), calibrated to match UNIONS
        ``~7.6%`` ``r_near < 1.5"`` density.
      - ``"uniform_pair"``: uniform-in-radius pairs matching ``sample_multiband_tile``.
    """
    seed_manifest = build_seed_manifest(seed, tile_id)
    rng_layout = np.random.default_rng(seed_manifest["layout"])
    rng_pop = np.random.default_rng(seed_manifest["population"])

    w_full = nx + 2 * pad_px
    h_full = ny + 2 * pad_px
    area_arcmin2 = (w_full * pixel_scale / 60.0) * (h_full * pixel_scale / 60.0)

    n_gal = max(int(round(gal_density_arcmin2 * area_arcmin2)), 10)
    n_stars = max(int(round(star_density_arcmin2 * area_arcmin2)), 0)
    n_faint = (
        max(int(round(faint_bg_density_arcmin2 * area_arcmin2)), 0)
        if (include_faint_bg and faint_bg_density_arcmin2 > 0)
        else 0
    )

    g_prim = _draw_unions_6band_galaxies_np(
        n_gal, rng_pop, mag_r_range=mag_r_range, z_range=(0.04, 2.2), bulge_disc=bulge_disc
    )

    lo_x, hi_x = -float(pad_px), float(nx + pad_px)
    lo_y, hi_y = -float(pad_px), float(ny + pad_px)

    if cluster_mode == "poisson" or cluster_pair_fraction <= 0.0:
        x_gal = rng_layout.uniform(lo_x, hi_x, size=n_gal)
        y_gal = rng_layout.uniform(lo_y, hi_y, size=n_gal)
    else:
        n_paired = int(round(cluster_pair_fraction * n_gal))
        n_field = n_gal - n_paired
        x_field = rng_layout.uniform(lo_x, hi_x, size=n_field)
        y_field = rng_layout.uniform(lo_y, hi_y, size=n_field)
        host_idx = rng_layout.integers(0, n_field, size=n_paired)
        r_lo, r_hi = powerlaw_r_range_arcsec
        u = rng_layout.random(n_paired)
        if cluster_mode == "powerlaw_skills":
            # p(r) dr ~ r^(1 - gamma) dr  =>  CDF(r) ~ r^(2 - gamma)
            alpha = 2.0 - float(powerlaw_gamma)
            sep_arcsec = (r_lo**alpha + u * (r_hi**alpha - r_lo**alpha)) ** (1.0 / alpha)
            # Physically correlated redshifts for 3D halo pairs
            same_z = rng_layout.random(n_paired) < float(same_z_pair_frac)
            z_host = g_prim["z"][host_idx]
            z_comp = np.clip(z_host + rng_layout.normal(0.0, 0.015, size=n_paired), 0.04, 2.2)
            g_prim["z"][n_field:] = np.where(same_z, z_comp, g_prim["z"][n_field:])
        else:
            sep_arcsec = r_lo + u * (r_hi - r_lo)
        sep_px = sep_arcsec / pixel_scale
        ang = rng_layout.uniform(0.0, 2.0 * math.pi, size=n_paired)
        # Periodic wrap inside the padded box preserves exact stationarity & density!
        x_pair = lo_x + np.mod(x_field[host_idx] + sep_px * np.cos(ang) - lo_x, w_full)
        y_pair = lo_y + np.mod(y_field[host_idx] + sep_px * np.sin(ang) - lo_y, h_full)
        x_gal = np.concatenate([x_field, x_pair])
        y_gal = np.concatenate([y_field, y_pair])

    tab = _load_unions_sed_tables_np()
    if n_stars > 0:
        x_star = rng_layout.uniform(lo_x, hi_x, size=n_stars)
        y_star = rng_layout.uniform(lo_y, hi_y, size=n_stars)
        star_type_idx = rng_pop.integers(0, tab["star_colours"].shape[0], size=n_stars)
        u_s = rng_pop.random(n_stars)
        slope = 0.28
        lo_s, hi_s = 10.0 ** (slope * (16.5 - 20.0)), 10.0 ** (slope * (22.5 - 20.0))
        v_mag = np.log10(lo_s + u_s * (hi_s - lo_s)) / slope + 20.0
        star_mags = v_mag[:, None] + tab["star_colours"][star_type_idx]
        star_flux_nmgy = 10.0 ** (-0.4 * (star_mags - 22.5))
        star_bln = tab["star_bln"][star_type_idx]
        star_vdcr = tab["star_vdcr"][star_type_idx]
    else:
        x_star = np.empty(0, dtype=np.float64)
        y_star = np.empty(0, dtype=np.float64)
        star_flux_nmgy = np.empty((0, 6), dtype=np.float64)
        star_bln = np.empty(0, dtype=np.float64)
        star_vdcr = np.empty(0, dtype=np.float64)

    if n_faint > 0:
        g_faint = _draw_unions_6band_galaxies_np(
            n_faint, rng_pop, mag_r_range=faint_bg_mag_range, z_range=(0.5, 3.0), bulge_disc=False
        )
        g_faint["hlr"] = np.clip(g_faint["hlr"] * 0.65, 0.08, 0.40)
        x_faint = rng_layout.uniform(lo_x, hi_x, size=n_faint)
        y_faint = rng_layout.uniform(lo_y, hi_y, size=n_faint)
    else:
        g_faint = None
        x_faint = np.empty(0, dtype=np.float64)
        y_faint = np.empty(0, dtype=np.float64)

    n_total = n_gal + n_stars + n_faint
    x_px = np.concatenate([x_gal, x_star, x_faint]).astype(np.float64)
    y_px = np.concatenate([y_gal, y_star, y_faint]).astype(np.float64)

    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    ra_center, dec_center = 187.0, 38.5
    cos_d = max(math.cos(math.radians(dec_center)), 1e-6)
    ra = np.mod(ra_center - (x_px - cx) * pixel_scale / (3600.0 * cos_d), 360.0).astype(np.float64)
    dec = (dec_center + (y_px - cy) * pixel_scale / 3600.0).astype(np.float64)

    object_id = native_object_id(tile_id, np.arange(1, n_total + 1, dtype=np.int64))
    object_type = np.concatenate(
        [
            np.full(n_gal, int(ObjectType.GALAXY), dtype=np.uint8),
            np.full(n_stars, int(ObjectType.STAR), dtype=np.uint8),
            np.full(n_faint, int(ObjectType.GALAXY), dtype=np.uint8),
        ]
    )
    is_faint_bg = np.concatenate(
        [np.zeros(n_gal + n_stars, dtype=bool), np.ones(n_faint, dtype=bool)]
    )
    pop_type = np.concatenate(
        [
            g_prim["pop"].astype(np.int8),
            np.full(n_stars, -1, dtype=np.int8),
            g_faint["pop"].astype(np.int8) if g_faint is not None else np.empty(0, dtype=np.int8),
        ]
    )
    z_true = np.concatenate(
        [
            g_prim["z"],
            np.zeros(n_stars, dtype=np.float64),
            g_faint["z"] if g_faint is not None else np.empty(0, dtype=np.float64),
        ]
    ).astype(np.float32)
    sed_weights = np.vstack(
        [
            g_prim["sed_w"],
            np.zeros((n_stars, 5), dtype=np.float64),
            g_faint["sed_w"] if g_faint is not None else np.empty((0, 5), dtype=np.float64),
        ]
    ).astype(np.float32)
    flux_ext = np.vstack(
        [
            g_prim["flux_nmgy"],
            star_flux_nmgy,
            g_faint["flux_nmgy"] if g_faint is not None else np.empty((0, 6), dtype=np.float64),
        ]
    ).astype(np.float32)
    bulge_ext = np.vstack(
        [
            g_prim["bulge_flux"],
            np.zeros((n_stars, 6), dtype=np.float64),
            g_faint["bulge_flux"] if g_faint is not None else np.empty((0, 6), dtype=np.float64),
        ]
    ).astype(np.float32)
    disc_ext = np.vstack(
        [
            g_prim["disc_flux"],
            star_flux_nmgy,
            g_faint["disc_flux"] if g_faint is not None else np.empty((0, 6), dtype=np.float64),
        ]
    ).astype(np.float32)

    gal_bln, gal_vdcr = compute_galaxy_chromatic_moments(z_true[:n_gal], sed_weights[:n_gal])
    if n_faint > 0:
        f_bln, f_vdcr = compute_galaxy_chromatic_moments(
            z_true[n_gal + n_stars :], sed_weights[n_gal + n_stars :]
        )
    else:
        f_bln, f_vdcr = np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    b_ln_true = np.concatenate([gal_bln, star_bln.astype(np.float32), f_bln]).astype(np.float32)
    v_dcr_true = np.concatenate([gal_vdcr, star_vdcr.astype(np.float32), f_vdcr]).astype(np.float32)

    morph_gal = int(MorphType.BDF) if bulge_disc else int(MorphType.SERSIC)
    morph_type = np.concatenate(
        [
            np.full(n_gal, morph_gal, dtype=np.uint8),
            np.full(n_stars, int(MorphType.POINT), dtype=np.uint8),
            np.full(n_faint, int(MorphType.SERSIC), dtype=np.uint8),
        ]
    )
    hlr = np.concatenate(
        [g_prim["hlr"], np.full(n_stars, np.nan), g_faint["hlr"] if g_faint is not None else np.empty(0)]
    ).astype(np.float32)
    sersic_n = np.concatenate(
        [g_prim["sersic_n"], np.full(n_stars, np.nan), g_faint["sersic_n"] if g_faint is not None else np.empty(0)]
    ).astype(np.float32)
    bulge_frac = np.concatenate(
        [g_prim["bulge_frac"], np.full(n_stars, np.nan), g_faint["bulge_frac"] if g_faint is not None else np.empty(0)]
    ).astype(np.float32)
    bulge_hlr = np.concatenate(
        [g_prim["bulge_hlr"], np.full(n_stars, np.nan), g_faint["bulge_hlr"] if g_faint is not None else np.empty(0)]
    ).astype(np.float32)
    e1_int = np.concatenate(
        [g_prim["e1"], np.zeros(n_stars), g_faint["e1"] if g_faint is not None else np.empty(0)]
    ).astype(np.float32)
    e2_int = np.concatenate(
        [g_prim["e2"], np.zeros(n_stars), g_faint["e2"] if g_faint is not None else np.empty(0)]
    ).astype(np.float32)

    edges = np.asarray(UNIONS_DARK_RC2_TOMO_EDGES, dtype=np.float64)
    tomo_bin = np.full(n_total, -1, dtype=np.int16)
    is_gal_any = object_type == int(ObjectType.GALAXY)
    in_z = is_gal_any & (z_true >= edges[0]) & (z_true < edges[-1])
    tomo_bin[in_z] = (np.searchsorted(edges, z_true[in_z], side="right") - 1).astype(np.int16)

    # Pre-shear r_near_arcsec among bright objects (primary galaxies + stars)
    r_near, f_near = compute_r_near(x_px, y_px, flux_ext[:, 2], ~is_faint_bg, pixel_scale)

    cols: dict[str, np.ndarray] = {
        "object_id": object_id,
        "object_type": object_type,
        "ra": ra,
        "dec": dec,
        "prelensed_ra": ra.copy(),
        "prelensed_dec": dec.copy(),
        "z_true": z_true,
        "e1_int": e1_int,
        "e2_int": e2_int,
        "gamma1": np.zeros(n_total, dtype=np.float32),
        "gamma2": np.zeros(n_total, dtype=np.float32),
        "kappa": np.zeros(n_total, dtype=np.float32),
        "weight": np.ones(n_total, dtype=np.float32),
        "sed_id": np.argmax(sed_weights, axis=1).astype(np.int32),
        "morph_type": morph_type,
        "hlr": hlr,
        "sersic_n": sersic_n,
        "bulge_frac": bulge_frac,
        "bulge_hlr": bulge_hlr,
        "tomo_bin": tomo_bin,
        "inj_tier": np.zeros(n_total, dtype=np.uint8),
        "inj_weight": np.ones(n_total, dtype=np.float32),
        "pair_id": np.arange(n_total, dtype=np.int64),
        "rot_angle": np.zeros(n_total, dtype=np.float32),
        "parent_id": np.arange(1, n_total + 1, dtype=np.int64),
    }
    for ib, b in enumerate(UNIONS_BANDS):
        cols[f"flux_{b}"] = flux_ext[:, ib]

    metadata = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=UNIONS_BANDS,
        seed_manifest=seed_manifest,
    )
    truth = TruthCatalog.from_arrays(cols, metadata=metadata)
    return MultibandTruthCatalog(
        truth=truth,
        tile_id=tile_id,
        pixel_scale=pixel_scale,
        nx=nx,
        ny=ny,
        x_px=x_px,
        y_px=y_px,
        sed_weights=sed_weights,
        b_ln_true=b_ln_true,
        v_dcr_true=v_dcr_true,
        ebv=np.zeros(n_total, dtype=np.float32),
        extinction=np.zeros((n_total, 6), dtype=np.float32),
        bulge_flux_nmgy=bulge_ext,
        disc_flux_nmgy=disc_ext,
        is_faint_bg=is_faint_bg,
        population_type=pop_type,
        r_near_arcsec=r_near,
        f_near_ratio=f_near,
        n_blend_1p5=np.zeros(n_total, dtype=np.int32),
        n_blend_3p0=np.zeros(n_total, dtype=np.int32),
        faint_bg_sb_r=np.zeros(n_total, dtype=np.float32),
        dcolor_near_gr=np.zeros(n_total, dtype=np.float32),
    )


def compute_r_near(
    x_px: np.ndarray,
    y_px: np.ndarray,
    flux_r: np.ndarray,
    bright_mask: np.ndarray,
    pixel_scale: float = PIXEL_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact nearest bright-neighbour distance [arcsec] and flux ratio."""
    n = len(x_px)
    r_near = np.full(n, 99.0, dtype=np.float32)
    f_near = np.zeros(n, dtype=np.float32)
    xy_all = np.column_stack([x_px, y_px]) * pixel_scale
    xy_b = xy_all[bright_mask]
    if xy_b.shape[0] < 2:
        return r_near, f_near
    fr_b = flux_r[bright_mask].astype(np.float64)
    tree = cKDTree(xy_b)
    dists, idxs = tree.query(xy_all, k=2)
    is_self = dists[:, 0] < 1e-9
    d_n = np.where(is_self, dists[:, 1], dists[:, 0])
    i_n = np.where(is_self, idxs[:, 1], idxs[:, 0])
    r_near = d_n.astype(np.float32)
    f_near = (fr_b[i_n] / np.maximum(flux_r.astype(np.float64), 1e-30)).astype(np.float32)
    return r_near, f_near


# ---------------------------------------------------------------------------
# Fast r-band Rendering (White Sky Noise, Optional Antithetic ±N)
# ---------------------------------------------------------------------------


def make_r_band_conditions(
    *,
    tile_id: str,
    seeing_r: float = 0.68,
    psf_g1_r: float = 0.015,
    psf_g2_r: float = -0.010,
) -> tuple[MultibandTileConditions, np.ndarray, float]:
    """Return clean white-noise r-band conditions, unit-sum Moffat PSF, and pixel sky RMS [ADU]."""
    cb = default_unions_band_conditions(
        tile_id=tile_id,
        seeing_r=seeing_r,
        psf_g1_r=psf_g1_r,
        psf_g2_r=psf_g2_r,
        use_chromatic_psf=False,
    )
    cond = MultibandTileConditions(
        tile_id=cb.tile_id,
        bands=cb.bands,
        pixel_scale=PIXEL_SCALE,
        correlated_noise_rho=0.0,
        cirrus_rms_r_ujy_arcsec2=0.0,
        stray_light_amp_ujy_arcsec2=0.0,
        use_chromatic_psf=False,
    )
    bc = cond.bands["r"]
    psf_s = make_moffat_psf_stamp(
        fwhm_arcsec=bc.seeing_fwhm,
        pixel_scale=PIXEL_SCALE,
        beta=bc.psf_beta,
        g1=bc.psf_g1,
        g2=bc.psf_g2,
        stamp_size=cond.psf_stamp_size,
    )
    f5_adu = 10.0 ** (-0.4 * (bc.mag5_depth - bc.zeropoint))
    sigma_pix = float((f5_adu / 5.0) * math.sqrt(float(np.sum(psf_s * psf_s))))
    return cond, psf_s, sigma_pix


def render_r_noiseless(
    cat: MultibandTruthCatalog,
    psf_s: np.ndarray,
    *,
    stamp_size: int = 64,
    fft_size: int = 128,
) -> np.ndarray:
    """Render noiseless r-band signal image on GPU (crops automatically to [0, ny) x [0, nx))."""
    return _render_band_noiseless_jax(
        cat,
        "r",
        psf_s,
        chromatic_shifts=None,
        stamp_size=stamp_size,
        fft_size=fft_size,
        dtype=jnp.float32,
    )


def add_white_noise_antithetic(
    sig: np.ndarray,
    sigma_pix: float,
    sky_unit: np.ndarray,
    shot_unit: np.ndarray,
    *,
    gain_eff: float = 10.0,
    noise_sign: float = 1.0,
) -> np.ndarray:
    """Add exact i.i.d. white sky + source shot noise scaled by ``noise_sign`` (+1 or -1)."""
    lam_e = np.maximum(sig.astype(np.float64), 0.0) * float(gain_eff)
    shot = np.where(lam_e > 0.0, shot_unit * np.sqrt(lam_e) / float(gain_eff), 0.0)
    return (sig.astype(np.float64) + float(noise_sign) * (sky_unit * float(sigma_pix) + shot)).astype(np.float32)


# ---------------------------------------------------------------------------
# Measurement Packaging & Exact UNIONS v2.1.0-rc.2 Paired Jackknife Scoring
# ---------------------------------------------------------------------------


def package_det_catalog(
    cat_arm: MultibandTruthCatalog,
    sex: dict[str, Any],
    sp_meas: dict[str, np.ndarray],
    *,
    interior_margin_px: int = 100,
    match_radius_arcsec: float = 0.5,
) -> dict[str, np.ndarray]:
    """Package ALL SExtractor detections inside ``[margin, nx-margin)`` with optional truth metadata.

    Critically, ``det_all`` scoring uses ONLY observed SExtractor + ShapePipe columns
    (zero truth conditioning!). Truth columns are attached purely for slicing by
    ``z_true``, ``r_near_pre``, ``r_near_post``, ``mag_true_r``, and ``hlr_true``.
    """
    x0 = sex["x0"]
    y0 = sex["y0"]
    nx, ny = cat_arm.nx, cat_arm.ny
    in_box = (
        (x0 >= interior_margin_px)
        & (x0 < nx - interior_margin_px)
        & (y0 >= interior_margin_px)
        & (y0 < ny - interior_margin_px)
    )
    idx_d = np.flatnonzero(in_box)
    m = idx_d.size

    g = sp_meas["g"][idx_d]
    T = sp_meas["T"][idx_d]
    s2n = sp_meas["s2n"][idx_d]
    T_rec = sp_meas["T_psf_reconv"][idx_d]
    mfl = sp_meas["mcal_flags"][idx_d]
    R11 = sp_meas["R11"][idx_d]
    R22 = sp_meas["R22"][idx_d]

    # Attach 1-to-1 matched primary truth (against THIS arm's exact sheared positions!)
    keep_t = ~cat_arm.is_faint_bg
    idx_t = np.flatnonzero(keep_t)
    t = cat_arm.truth
    r_near_post_all, _ = compute_r_near(
        cat_arm.x_px, cat_arm.y_px, t["flux_r"], keep_t, cat_arm.pixel_scale
    )

    matched_t = np.full(m, -1, dtype=np.int64)
    if m > 0 and idx_t.size > 0:
        xy_d = np.column_stack([x0[idx_d], y0[idx_d]]) * cat_arm.pixel_scale
        xy_t = np.column_stack([cat_arm.x_px[idx_t], cat_arm.y_px[idx_t]]) * cat_arm.pixel_scale
        tree_t = cKDTree(xy_t)
        dists, ti_near = tree_t.query(xy_d, k=1, distance_upper_bound=float(match_radius_arcsec))
        best_for_t: dict[int, tuple[float, int]] = {}
        for di in range(m):
            ti = int(ti_near[di])
            if ti < idx_t.size and np.isfinite(dists[di]):
                prev = best_for_t.get(ti)
                if prev is None or dists[di] < prev[0]:
                    best_for_t[ti] = (float(dists[di]), di)
        for ti, (_, di) in best_for_t.items():
            matched_t[di] = idx_t[ti]

    has_t = matched_t >= 0
    safe_t = np.where(has_t, matched_t, 0)
    mags_r_all = 22.5 - 2.5 * np.log10(np.maximum(t["flux_r"].astype(np.float64), 1e-30))

    return {
        "x_det": x0[idx_d].astype(np.float32),
        "y_det": y0[idx_d].astype(np.float32),
        "sex_flags": sex["flags"][idx_d].astype(np.int32),
        "g": g.astype(np.float32),
        "T": T.astype(np.float32),
        "s2n": s2n.astype(np.float32),
        "T_psf_reconv": T_rec.astype(np.float32),
        "R11": R11.astype(np.float32),
        "R22": R22.astype(np.float32),
        "mcal_flags": mfl.astype(np.int32),
        "has_truth": has_t,
        "truth_id": np.where(has_t, t["object_id"][safe_t].astype(np.int64), np.int64(-1)),
        "object_type": np.where(has_t, t["object_type"][safe_t].astype(np.int16), np.int16(-1)),
        "z_true": np.where(has_t, t["z_true"][safe_t], np.nan).astype(np.float32),
        "mag_true_r": np.where(has_t, mags_r_all[safe_t], np.nan).astype(np.float32),
        "hlr_true": np.where(has_t, t["hlr"][safe_t], np.nan).astype(np.float32),
        "r_near_pre": np.where(has_t, cat_arm.r_near_arcsec[safe_t], np.nan).astype(np.float32),
        "r_near_post": np.where(has_t, r_near_post_all[safe_t], np.nan).astype(np.float32),
    }


def wl_select_mask(
    cat: dict[str, np.ndarray],
    view_idx: int = 0,
    *,
    snr_min: float = 10.0,
    tratio_min: float = 0.4,
    T_max: float = 10.0,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Exact UNIONS v2.1.0-rc.2 weak-lensing selection on a MetaCal view (0=ns, 1=1p, 2=1m, 3=2p, 4=2m)."""
    g_v = cat["g"][:, view_idx, :]
    T_v = cat["T"][:, view_idx]
    s2n_v = cat["s2n"][:, view_idx]
    T_psf = np.maximum(cat["T_psf_reconv"], 1e-6)
    g_mag = np.hypot(g_v[:, 0], g_v[:, 1])
    m = (
        (cat["mcal_flags"] == 0)
        & np.isfinite(g_v[:, 0])
        & np.isfinite(g_v[:, 1])
        & np.isfinite(T_v)
        & np.isfinite(s2n_v)
        & np.isfinite(cat["R11"])
        & np.isfinite(cat["R22"])
        & (s2n_v > snr_min)
        & ((T_v / T_psf) > tratio_min)
        & (T_v < T_max)
        & (g_mag < 1.0)
    )
    if extra is not None:
        m = m & extra
    return m


def _des_weight(s2n: np.ndarray) -> np.ndarray:
    """Smooth DES/UNIONS-like inverse-variance weight ``w(S/N) = 1 / (0.26^2 + (3.0/S/N)^2)``."""
    s = np.maximum(np.asarray(s2n, dtype=np.float64), 1.0)
    return 1.0 / (0.26 * 0.26 + (3.0 / s) ** 2)


def _tile_component_suff(
    tile_rec: dict[str, dict[str, np.ndarray]],
    comp: int,
    *,
    dg: float = 0.02,
    suffixes: Sequence[str] = ("_pN", "_mN", "_rot90_pN", "_rot90_mN"),
    extra_fn=None,
    weighted: bool = False,
) -> np.ndarray:
    """Return 17 sufficient statistics for exact Sheldon & Huff (2017) R_joint & fixed-sample scoring.

    Layout:
      [0] sum_w_ep,   [1] sum_w_p,
      [2] sum_w_em,   [3] sum_w_m,
      [4] sum_w_rp,   [5] sum_w_rm,
      [6] sum_w_ep1p, [7] sum_w_p1p,  [8] sum_w_ep1m, [9] sum_w_p1m,
      [10] sum_w_em1p,[11] sum_w_m1p, [12] sum_w_em1m,[13] sum_w_m1m,
      [14] sum_de_fix, [15] sum_rg_fix, [16] n_raw_mean
    """
    p_base = "1p" if comp == 1 else "2p"
    m_base = "1m" if comp == 1 else "2m"
    c_idx = 0 if comp == 1 else 1
    r_key = "R11" if comp == 1 else "R22"
    v_p = 1 if comp == 1 else 3
    v_m = 2 if comp == 1 else 4

    s = np.zeros(17, dtype=np.float64)
    for suf in suffixes:
        kp = f"{p_base}{suf}"
        km = f"{m_base}{suf}"
        if kp not in tile_rec or km not in tile_rec:
            continue
        dp = tile_rec[kp]
        dm = tile_rec[km]
        ex_p = None if extra_fn is None else extra_fn(dp)
        ex_m = None if extra_fn is None else extra_fn(dm)

        sp = wl_select_mask(dp, 0, extra=ex_p)
        sm = wl_select_mask(dm, 0, extra=ex_m)
        sp_vp = wl_select_mask(dp, v_p, extra=ex_p)
        sp_vm = wl_select_mask(dp, v_m, extra=ex_p)
        sm_vp = wl_select_mask(dm, v_p, extra=ex_m)
        sm_vm = wl_select_mask(dm, v_m, extra=ex_m)

        wp = _des_weight(dp["s2n"][sp, 0]) if weighted else np.ones(int(np.sum(sp)), dtype=np.float64)
        wm = _des_weight(dm["s2n"][sm, 0]) if weighted else np.ones(int(np.sum(sm)), dtype=np.float64)
        wp_vp = _des_weight(dp["s2n"][sp_vp, v_p]) if weighted else np.ones(int(np.sum(sp_vp)), dtype=np.float64)
        wp_vm = _des_weight(dp["s2n"][sp_vm, v_m]) if weighted else np.ones(int(np.sum(sp_vm)), dtype=np.float64)
        wm_vp = _des_weight(dm["s2n"][sm_vp, v_p]) if weighted else np.ones(int(np.sum(sm_vp)), dtype=np.float64)
        wm_vm = _des_weight(dm["s2n"][sm_vm, v_m]) if weighted else np.ones(int(np.sum(sm_vm)), dtype=np.float64)

        s[0] += float(np.sum(wp * dp["g"][sp, 0, c_idx]))
        s[1] += float(np.sum(wp))
        s[2] += float(np.sum(wm * dm["g"][sm, 0, c_idx]))
        s[3] += float(np.sum(wm))
        s[4] += float(np.sum(wp * dp[r_key][sp]))
        s[5] += float(np.sum(wm * dm[r_key][sm]))

        s[6] += float(np.sum(wp_vp * dp["g"][sp_vp, 0, c_idx]))
        s[7] += float(np.sum(wp_vp))
        s[8] += float(np.sum(wp_vm * dp["g"][sp_vm, 0, c_idx]))
        s[9] += float(np.sum(wp_vm))
        s[10] += float(np.sum(wm_vp * dm["g"][sm_vp, 0, c_idx]))
        s[11] += float(np.sum(wm_vp))
        s[12] += float(np.sum(wm_vm * dm["g"][sm_vm, 0, c_idx]))
        s[13] += float(np.sum(wm_vm))
        s[16] += 0.5 * (float(np.sum(sp)) + float(np.sum(sm)))

        # Common truth_id fixed-sample (diagnostic only!)
        sp_t = sp & dp["has_truth"] & (dp["truth_id"] >= 0)
        sm_t = sm & dm["has_truth"] & (dm["truth_id"] >= 0)
        if np.any(sp_t) and np.any(sm_t):
            ids_p = dp["truth_id"][sp_t]
            ids_m = dm["truth_id"][sm_t]
            common, ip, im = np.intersect1d(ids_p, ids_m, return_indices=True)
            if common.size > 0:
                ep_c = dp["g"][sp_t, 0, c_idx][ip]
                em_c = dm["g"][sm_t, 0, c_idx][im]
                rp_c = dp[r_key][sp_t][ip]
                rm_c = dm[r_key][sm_t][im]
                wc = (
                    0.5 * (_des_weight(dp["s2n"][sp_t, 0][ip]) + _des_weight(dm["s2n"][sm_t, 0][im]))
                    if weighted
                    else np.ones(common.size, dtype=np.float64)
                )
                s[14] += float(np.sum(wc * (ep_c - em_c) / (2.0 * dg)))
                s[15] += float(np.sum(wc * 0.5 * (rp_c + rm_c)))
    return s


def _eval_suff(s: np.ndarray, dg: float) -> tuple[float, float, float, float, float]:
    """Compute ``(m_full, m_fix, R_g, R_S, n_wl)`` from summed sufficient statistics ``(17,)``."""
    w_p, w_m = s[1], s[3]
    if w_p <= 0 or w_m <= 0 or s[16] < 2:
        return np.nan, np.nan, np.nan, np.nan, 0.0
    de = (s[0] / w_p - s[2] / w_m) / (2.0 * dg)
    rg = 0.5 * (s[4] / w_p + s[5] / w_m)
    rs_p = (s[6] / s[7] - s[8] / s[9]) / (2.0 * MCAL_STEP) if (s[7] > 0 and s[9] > 0) else 0.0
    rs_m = (s[10] / s[11] - s[12] / s[13]) / (2.0 * MCAL_STEP) if (s[11] > 0 and s[13] > 0) else 0.0
    rs = 0.5 * (rs_p + rs_m)
    r_tot = rg + rs
    m_full = de / r_tot - 1.0 if abs(r_tot) > 1e-12 else np.nan
    m_fix = s[14] / s[15] - 1.0 if abs(s[15]) > 1e-12 else np.nan
    return float(m_full), float(m_fix), float(rg), float(rs), float(s[16])


def _eval_multi_comp(suff_per_c: dict[int, np.ndarray], dg: float) -> tuple[float, float, float, float, float]:
    """Average ``m_full, m_fix, R_g, R_S`` over shear components weighted by count."""
    ws, mfs, mxs, rgs, rss = [], [], [], [], []
    for s in suff_per_c.values():
        mf, mx, rg, rs, nw = _eval_suff(s, dg)
        if np.isfinite(mf) and nw > 0:
            ws.append(nw)
            mfs.append(mf)
            mxs.append(mx)
            rgs.append(rg)
            rss.append(rs)
    if not ws:
        return np.nan, np.nan, np.nan, np.nan, 0.0
    w = np.asarray(ws)
    wt = float(np.sum(w))
    mf_out = float(np.sum(w * np.asarray(mfs)) / wt)
    ok_mx = np.isfinite(mxs)
    mx_out = float(np.sum(w[ok_mx] * np.asarray(mxs)[ok_mx]) / np.sum(w[ok_mx])) if np.any(ok_mx) else np.nan
    rg_out = float(np.sum(w * np.asarray(rgs)) / wt)
    rs_out = float(np.sum(w * np.asarray(rss)) / wt)
    return mf_out, mx_out, rg_out, rs_out, wt


def _jk_err(vals: list[float]) -> float:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    k = arr.size
    if k < 2:
        return float("nan")
    return float(math.sqrt((k - 1.0) / k * float(np.sum((arr - np.mean(arr)) ** 2))))


def score_paired_arms(
    recs_pos: list[dict[str, dict[str, np.ndarray]]],
    recs_shp: list[dict[str, dict[str, np.ndarray]]],
    *,
    dg: float = 0.02,
    comps: tuple[int, ...] = (1, 2),
    suffixes: tuple[str, ...] = ("_pN", "_mN", "_rot90_pN", "_rot90_mN"),
    extra_fn=None,
    weighted: bool = False,
) -> dict[str, Any]:
    """Score ``pos+shape``, ``shape-only``, and exact paired ``Δm_pos = m(pos) - m(shape)``."""
    n_t = len(recs_pos)
    assert len(recs_shp) == n_t

    p_tiles = {c: np.stack([_tile_component_suff(r, c, dg=dg, suffixes=suffixes, extra_fn=extra_fn, weighted=weighted) for r in recs_pos]) for c in comps}
    s_tiles = {c: np.stack([_tile_component_suff(r, c, dg=dg, suffixes=suffixes, extra_fn=extra_fn, weighted=weighted) for r in recs_shp]) for c in comps}

    p_tot = {c: p_tiles[c].sum(axis=0) for c in comps}
    s_tot = {c: s_tiles[c].sum(axis=0) for c in comps}

    mp, mpf, rgp, rsp, nwp = _eval_multi_comp(p_tot, dg)
    ms, msf, rgs, rss, nws = _eval_multi_comp(s_tot, dg)
    dm = mp - ms
    dmf = mpf - msf

    jk_mp, jk_ms, jk_dm, jk_mpf, jk_msf, jk_dmf = [], [], [], [], [], []
    for i in range(n_t):
        pl = {c: p_tot[c] - p_tiles[c][i] for c in comps}
        sl = {c: s_tot[c] - s_tiles[c][i] for c in comps}
        a, af, *_ = _eval_multi_comp(pl, dg)
        b, bf, *_ = _eval_multi_comp(sl, dg)
        jk_mp.append(a)
        jk_ms.append(b)
        jk_dm.append(a - b)
        jk_mpf.append(af)
        jk_msf.append(bf)
        jk_dmf.append(af - bf)

    dm_err = _jk_err(jk_dm)
    out: dict[str, Any] = {
        "n_tiles": n_t,
        "n_wl_pos": int(round(nwp)),
        "n_wl_shp": int(round(nws)),
        "m_pos_e3": round(mp * 1e3, 2) if np.isfinite(mp) else None,
        "m_pos_err_e3": round(_jk_err(jk_mp) * 1e3, 2) if np.isfinite(_jk_err(jk_mp)) else None,
        "m_shp_e3": round(ms * 1e3, 2) if np.isfinite(ms) else None,
        "m_shp_err_e3": round(_jk_err(jk_ms) * 1e3, 2) if np.isfinite(_jk_err(jk_ms)) else None,
        "dm_pos_e3": round(dm * 1e3, 2) if np.isfinite(dm) else None,
        "dm_pos_err_e3": round(dm_err * 1e3, 2) if np.isfinite(dm_err) else None,
        "dm_pos_sigma": round(dm / dm_err, 2) if (np.isfinite(dm) and np.isfinite(dm_err) and dm_err > 0) else None,
        "m_pos_fix_e3": round(mpf * 1e3, 2) if np.isfinite(mpf) else None,
        "m_pos_fix_err_e3": round(_jk_err(jk_mpf) * 1e3, 2) if np.isfinite(_jk_err(jk_mpf)) else None,
        "m_shp_fix_e3": round(msf * 1e3, 2) if np.isfinite(msf) else None,
        "m_shp_fix_err_e3": round(_jk_err(jk_msf) * 1e3, 2) if np.isfinite(_jk_err(jk_msf)) else None,
        "dm_fix_e3": round(dmf * 1e3, 2) if np.isfinite(dmf) else None,
        "dm_fix_err_e3": round(_jk_err(jk_dmf) * 1e3, 2) if np.isfinite(_jk_err(jk_dmf)) else None,
        "R_g_pos": round(rgp, 4) if np.isfinite(rgp) else None,
        "R_S_pos": round(rsp, 4) if np.isfinite(rsp) else None,
        "R_g_shp": round(rgs, 4) if np.isfinite(rgs) else None,
        "R_S_shp": round(rss, 4) if np.isfinite(rss) else None,
    }
    for c in comps:
        mpc, *_ = _eval_suff(p_tot[c], dg)
        msc, *_ = _eval_suff(s_tot[c], dg)
        jk_d_c = [
            _eval_suff(p_tot[c] - p_tiles[c][i], dg)[0] - _eval_suff(s_tot[c] - s_tiles[c][i], dg)[0]
            for i in range(n_t)
        ]
        dc_err = _jk_err(jk_d_c)
        out[f"m{c}_pos_e3"] = round(mpc * 1e3, 2) if np.isfinite(mpc) else None
        out[f"m{c}_shp_e3"] = round(msc * 1e3, 2) if np.isfinite(msc) else None
        out[f"dm{c}_pos_e3"] = round((mpc - msc) * 1e3, 2) if (np.isfinite(mpc) and np.isfinite(msc)) else None
        out[f"dm{c}_pos_err_e3"] = round(dc_err * 1e3, 2) if np.isfinite(dc_err) else None
    return out
