"""Same-pixel head-to-head parity test: narcissus.observe.shapepipe_oracle vs ShapePipe v2.1.0-rc.2.

Measures exact identical rendered 2048^2 narcissus tiles (paired +gamma, -gamma, 0 arms with
rot90 shape-noise-cancelled twins, >=20,000 WL galaxies / >=100,000 rendered galaxy instances)
through:
  1. narcissus.observe.shapepipe_oracle (eff7c24, unchanged: Option A and baseline SEP,
     fixnoise and FusionFilter, raw and SEP-background-subtracted),
  2. Real ShapePipe v2.1.0-rc.2 stock CPU pipeline (SExtractor 2.25.0 with v2.1.0-rc.2
     default_tile.sex + gauss_3.0_7x7.conv + BACKGROUND subtraction + real ngmix 2.4.1 /
     esheldon metacal FusionFilter & fixnoise via shapepipe.modules.ngmix_package.ngmix,
     invoked in batched workers inside the ShapePipe SIF container),
  3. Real ShapePipe v2.1.0-rc.2 GPU JaxEngine (SExtractor 2.25.0 + v2.1.0-rc.2
     shapepipe.modules.ngmix_package.jax_backend.JaxEngine).

Also executes:
  - Controlled single-stamp parity (noiseless, noisy white/correlated, sky pedestal,
    48x48 vs 51x51, sub-pixel offset vs integer center) isolating Stage 5 differences per object,
  - A 17-rung CRN causal ablation waterfall decomposing the Pillar 4/5 m = -129e-3 discrepancy
    into sky/scene vs measurement-stage contributions on both codes,
  - A 6-band Stage 3 Tractor sky-subtraction check (clean vs dirty raw vs dirty mesh-subtracted),
  - A real-sky UNIONS tile 187.257 matched-PSF Balrog head-to-head cross-check.

All SExtractor FITS/checkimage and SIF batch intermediates stay strictly inside $SLURM_TMPDIR.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
from typing import Any

import numpy as np

DEFAULT_SIF = Path("/scratch/cdaley/v2-1-0-edge/assets/shapepipe-develop-240b37e4.sif")
DEFAULT_SP_DIR = Path("/scratch/cdaley/narcissus-parity-work/shapepipe-v2.1.0-rc.2")
DEFAULT_METACAL_DIR = Path("/scratch/cdaley/ngmix-jax-redesign/repos/metacal")
DEFAULT_REAL_TILE_DIR = Path("/scratch/cdaley/narcissus-multiband/real_tiles/187.257")
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "oracle_vs_shapepipe_results.json"

SHEAR_STEP = 0.02
PIXEL_SCALE = 0.1857
SP_STAMP_SIZE = 51
SP_DILATE_NEIGHBOUR = 1
MCAL_TYPES = ("noshear", "1p", "1m", "2p", "2m")


# ---------------------------------------------------------------------------
# SIF Stock-CPU Worker Mode (runs inside ShapePipe SIF without JAX/narcissus)
# ---------------------------------------------------------------------------


def _sif_stock_chunk_worker(args: tuple) -> dict[str, np.ndarray]:
    """Run real ShapePipe v2.1.0-rc.2 stock CPU ngmix + esheldon/metacal on a chunk."""
    import galsim
    import ngmix
    from shapepipe.modules.ngmix_package import ngmix as sp_ngmix

    (
        gals,
        whts,
        segs,
        numbers,
        offsets,
        seeds,
        psfs,
        pixel_scale,
        noise_modes,
        blend_handling,
        dilate_neighbour,
        has_custom_noise,
        custom_noises,
    ) = args

    n = len(numbers)
    g_arr = np.full((n, 5, 2), np.nan, dtype=np.float32)
    T_arr = np.full((n, 5), np.nan, dtype=np.float32)
    s2n_arr = np.full((n, 5), np.nan, dtype=np.float32)
    snr_fe_arr = np.full((n, 5), np.nan, dtype=np.float32)
    flux_arr = np.full((n, 5), np.nan, dtype=np.float32)
    T_rec_arr = np.full(n, np.nan, dtype=np.float32)
    mcal_fl = np.ones(n, dtype=np.int32)

    wcs = galsim.JacobianWCS(float(pixel_scale), 0.0, 0.0, float(pixel_scale))
    flags_zero = np.zeros_like(gals[0], dtype=np.int32)
    psf_is_shared = psfs.ndim == 2

    for i in range(n):
        rng = np.random.RandomState(int(seeds[i]))
        prior = sp_ngmix.get_prior(float(pixel_scale), rng)
        mn = str(noise_modes[i])
        psf_i = psfs if psf_is_shared else psfs[i]
        try:
            obs = sp_ngmix.make_ngmix_observation(
                gal=gals[i],
                weight=whts[i],
                flag=flags_zero,
                psf=psf_i,
                wcs=wcs,
                rng=rng,
                centroid_source="wcs",
                offset=offsets[i],
                blend_handling=blend_handling,
                seg=segs[i],
                object_number=int(numbers[i]),
                dilate_neighbour=int(dilate_neighbour),
                neighbour=(segs[i] > 0) & (segs[i] != int(numbers[i])),
                weight_source="exposure_weight",
                metacal_noise=mn,
            )
            if has_custom_noise:
                obs.noise = custom_noises[i].copy()
            obs_list = ngmix.ObsList()
            obs_list.append(obs)
            runner, psf_runner = sp_ngmix.make_runners(prior, rng)
            if mn == "nofixnoise":
                boot = ngmix.metacal.MetacalBootstrapper(
                    runner=runner,
                    psf_runner=psf_runner,
                    ignore_failed_psf=True,
                    rng=rng,
                    types=list(MCAL_TYPES),
                    step=0.01,
                    psf="fitgauss",
                    fixnoise=False,
                    use_noise_image=False,
                )
                resdict, obsdict = boot.go(obs_list)
            elif mn == "fixnoise":
                boot = ngmix.metacal.MetacalBootstrapper(
                    runner=runner,
                    psf_runner=psf_runner,
                    ignore_failed_psf=True,
                    rng=rng,
                    types=list(MCAL_TYPES),
                    step=0.01,
                    psf="fitgauss",
                    fixnoise=True,
                    use_noise_image=True,
                )
                resdict, obsdict = boot.go(obs_list)
            else:
                resdict, obsdict = sp_ngmix._run_fusion_metacal(
                    gal_obs_list=obs_list,
                    runner=runner,
                    psf_runner=psf_runner,
                    rng=rng,
                    metacal_psf="fitgauss",
                    full=(mn == "fusion_full"),
                )
            reconv = sp_ngmix.average_multiepoch_psf(obsdict)
            mcal_fl[i] = int(sp_ngmix.get_mcal_flags(resdict))
            T_rec_arr[i] = float(reconv["T_psf"])
            for k, tname in enumerate(MCAL_TYPES):
                r = resdict.get(tname, {})
                if sp_ngmix.get_type_flags(r) == 0:
                    g_arr[i, k] = r["g"]
                    T_arr[i, k] = r["T"]
                    s2n_arr[i, k] = r["s2n"]
                    flux_arr[i, k] = r["flux"]
                    ferr = float(r.get("flux_err", np.nan))
                    snr_fe_arr[i, k] = r["flux"] / ferr if ferr > 0 else np.nan
        except Exception:
            mcal_fl[i] = 1

    return {
        "g": g_arr,
        "T": T_arr,
        "s2n": s2n_arr,
        "snr_flux_err": snr_fe_arr,
        "flux": flux_arr,
        "T_psf_reconv": T_rec_arr,
        "mcal_flags": mcal_fl,
    }


def _run_sif_stock_worker_cli(argv: list[str]) -> None:
    """Entry point executed inside ShapePipe SIF container."""
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--in-npz", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--n-workers", type=int, default=12)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    data = np.load(args.in_npz, allow_pickle=False)
    gals = data["gals"]
    whts = data["whts"]
    segs = data["segs"]
    numbers = data["numbers"]
    offsets = data["offsets"]
    seeds = data["seeds"]
    psfs = data["psfs"]
    pixel_scale = float(data["pixel_scale"])
    noise_modes = data["noise_modes"].astype(str)
    blend_handling = str(data["blend_handling"])
    dilate_neighbour = int(data["dilate_neighbour"])
    has_custom_noise = bool(int(data["has_custom_noise"]))
    custom_noises = data["custom_noises"] if has_custom_noise else None

    n = len(numbers)
    n_w = min(max(int(args.n_workers), 1), max(n, 1))
    chunks = [c for c in np.array_split(np.arange(n), n_w) if c.size > 0]
    psf_is_shared = psfs.ndim == 2
    tasks = [
        (
            gals[ch],
            whts[ch],
            segs[ch],
            numbers[ch],
            offsets[ch],
            seeds[ch],
            psfs if psf_is_shared else psfs[ch],
            pixel_scale,
            noise_modes[ch],
            blend_handling,
            dilate_neighbour,
            has_custom_noise,
            None if custom_noises is None else custom_noises[ch],
        )
        for ch in chunks
    ]
    if len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=mp.get_context("fork")) as pool:
            parts = list(pool.map(_sif_stock_chunk_worker, tasks))
    else:
        parts = [_sif_stock_chunk_worker(tasks[0])]

    out = {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in parts[0]}
    out["wall_sec"] = np.array(time.perf_counter() - t0, dtype=np.float64)
    np.savez(args.out_npz, **out)


# Fast early exit before heavy JAX / narcissus imports when invoked inside SIF
if "--mode" in sys.argv and "_sif_stock_worker" in sys.argv:
    _run_sif_stock_worker_cli(sys.argv[1:])
    sys.exit(0)


# ---------------------------------------------------------------------------
# GPU / Main-Process Imports (zero ngmix / galsim / numba dependency!)
# ---------------------------------------------------------------------------

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from astropy.io import fits  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import sep  # noqa: E402

jax.config.update("jax_enable_x64", True)

from narcissus.images.multiband import (  # noqa: E402
    BackgroundMode,
    MultibandTileConditions,
    MultibandTileImage,
    _make_cirrus_field,
    _make_correlated_sky_noise,
    _render_band_noiseless_jax,
    _stamp_second_moments,
    compute_chromatic_psf_shifts,
    default_unions_band_conditions,
    inject_real_sky_balrog_6band,
    load_real_unions_6band_patch,
    make_moffat_psf_stamp,
    psf_stamp_to_rfft,
    render_fft_batched,
    render_multiband_tile,
)
from narcissus.images.sampling import (  # noqa: E402
    UNIONS_BANDS,
    MultibandTruthCatalog,
    make_multiband_paired_arms,
    native_object_id,
    sample_multiband_tile,
)
from narcissus.observe.shapepipe_oracle import (  # noqa: E402
    SelfContainedConfig,
    Stage2Detection,
    Stage4Frostz,
    _cached_stage5_solver,
    run_stage2_detection,
    run_stage3_tractor,
    run_stage5_shapes,
)


def _import_v210_jax_engine(sp_dir: Path = DEFAULT_SP_DIR):
    """Import ShapePipe v2.1.0-rc.2 JaxEngine via lightweight package stub (zero ngmix/numba)."""
    src_dir = str(sp_dir / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if "shapepipe" not in sys.modules:
        pkg = types.ModuleType("shapepipe")
        pkg.__path__ = [str(sp_dir / "src" / "shapepipe")]
        sys.modules["shapepipe"] = pkg
    from shapepipe.modules.ngmix_package.jax_backend import JaxEngine  # noqa: E402

    return JaxEngine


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
# Real ShapePipe v2.1.0-rc.2 SExtractor 2.25.0 (Batched Multi-Arm Container Call)
# ---------------------------------------------------------------------------


def _write_fits_with_wcs(path: Path, data: np.ndarray, pixel_scale: float = PIXEL_SCALE) -> None:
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


def run_real_sextractor_v210_batch(
    arm_data: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
    work_root: Path | None = None,
    border_px: int = 16,
) -> dict[str, dict[str, Any]]:
    """Run real SExtractor 2.25.0 in parallel over all arms of a tile in ONE SIF call."""
    tmp_base = Path(work_root or os.environ.get("SLURM_TMPDIR", "/tmp"))
    tmp_base.mkdir(parents=True, exist_ok=True)
    cfg_dir = sp_dir / "workflow" / "config" / "cfis"
    dot_sex = cfg_dir / "default_tile.sex"
    dot_conv = cfg_dir / "gauss_3.0_7x7.conv"

    arm_names = list(arm_data.keys())
    with tempfile.TemporaryDirectory(dir=tmp_base, prefix="sp_sex_b_") as td:
        tdir = Path(td)
        par_f = tdir / "parity.param"
        par_f.write_text(_SEX_PARAM_CONTENT)

        shell_cmds = []
        for idx, an in enumerate(arm_names):
            img, wht = arm_data[an]
            img_f = tdir / f"img_{idx}.fits"
            wht_f = tdir / f"wht_{idx}.fits"
            cat_f = tdir / f"cat_{idx}.fits"
            bkg_f = tdir / f"bkg_{idx}.fits"
            seg_f = tdir / f"seg_{idx}.fits"
            _write_fits_with_wcs(img_f, img)
            _write_fits_with_wcs(wht_f, wht)
            shell_cmds.append(
                f"/usr/bin/source-extractor {img_f} -c {dot_sex} "
                f"-PARAMETERS_NAME {par_f} -FILTER_NAME {dot_conv} "
                f"-STARNNW_NAME /usr/share/source-extractor/default.nnw "
                f"-CATALOG_TYPE FITS_1.0 -CATALOG_NAME {cat_f} "
                f"-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE {wht_f} "
                f"-CHECKIMAGE_TYPE BACKGROUND,SEGMENTATION "
                f"-CHECKIMAGE_NAME {bkg_f},{seg_f} -VERBOSE_TYPE QUIET &"
            )
        batch_script = "\n".join(shell_cmds) + "\nFAIL=0; for p in $(jobs -p); do wait $p || FAIL=1; done; exit $FAIL\n"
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
                f"batched source-extractor failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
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


# ---------------------------------------------------------------------------
# Exact Pure-NumPy v2.1.0-rc.2 Observation Prep + JaxEngine & Batched SIF Stock
# ---------------------------------------------------------------------------


def _pad_psf_to_size(psf: np.ndarray, target_size: int) -> np.ndarray:
    """Center-pad or center-crop a unit-sum PSF stamp to (target_size, target_size)."""
    p = np.asarray(psf, dtype=np.float64)
    p = p / max(float(np.sum(p)), 1e-30)
    py, px = p.shape
    if py == target_size and px == target_size:
        return p.copy()
    if target_size > py and (target_size - py) % 2 == 0 and (target_size - px) % 2 == 0:
        dy = (target_size - py) // 2
        dx = (target_size - px) // 2
        out = np.zeros((target_size, target_size), dtype=np.float64)
        out[dy : dy + py, dx : dx + px] = p
        return out
    out = np.zeros((target_size, target_size), dtype=np.float64)
    cy_in, cx_in = py // 2, px // 2
    cy_out, cx_out = target_size // 2, target_size // 2
    h = min(cy_in, cy_out)
    out[cy_out - h : cy_out + h + 1, cx_out - h : cx_out + h + 1] = p[
        cy_in - h : cy_in + h + 1, cx_in - h : cx_in + h + 1
    ]
    out /= max(float(np.sum(out)), 1e-30)
    return out


def _extract_sp_stamps(
    img_sub: np.ndarray,
    wht: np.ndarray,
    seg: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    number: np.ndarray,
    stamp_size: int = SP_STAMP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract odd (51x51) stamps matching ShapePipe vignetmaker conventions."""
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


def _sp_position_seed(x0: float, y0: float, tile_seed: int) -> int:
    """CRN-locked 3-arcsec position seed across paired shear arms (matches ngmix#796)."""
    bx = int(math.floor(x0 * PIXEL_SCALE / 3.0))
    by = int(math.floor(y0 * PIXEL_SCALE / 3.0))
    return int(((bx * 73856093) ^ (by * 19349663) ^ (tile_seed * 83492791)) & 0x7FFFFFFF)


def _uberseg_mask_v210(seg: np.ndarray, object_number: int, dilate_neighbour: int = 1) -> np.ndarray:
    """Exact port of ShapePipe v2.1.0-rc.2 ngmix.uberseg_mask (lines 2624-2646)."""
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


def _build_v210_obs_dict(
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
    custom_noise: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """Exact pure-NumPy equivalent of v2.1.0-rc.2 sp_obs_arrays([make_ngmix_observation(...)])."""
    rng = np.random.RandomState(int(seed))
    defect = (~np.isfinite(wht)) | (wht <= 0)
    clean = ~defect
    if not np.any(clean):
        return None
    neighbour_side = _uberseg_mask_v210(seg, object_number, dilate_neighbour)
    weighted = clean & (~neighbour_side)

    wmap = np.zeros_like(gal, dtype=np.float64)
    wmap[weighted] = wht[weighted]
    valid_w = np.isfinite(wht) & (wht > 0)
    safe_w = np.where(valid_w, wht, 1.0).astype(np.float64)
    inv_sqrt_w = 1.0 / np.sqrt(safe_w)
    sig_noise = np.where(valid_w, inv_sqrt_w, float(np.median(inv_sqrt_w[clean])))
    if not np.all(sig_noise > 0):
        return None

    # Exact same RNG draw sequence as v2.1.0-rc.2 prepare_ngmix_weights
    noise_img = rng.standard_normal(gal.shape) * sig_noise
    noise_img_gal = rng.standard_normal(gal.shape) * sig_noise
    gal_filled = np.where(clean, gal, noise_img_gal).astype(np.float64)
    if custom_noise is not None:
        noise_img = np.asarray(custom_noise, dtype=np.float64).copy()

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


_SP_JAX_ENGINE_CACHE: dict[tuple[str, str], Any] = {}


def _get_sp_jax_engine(
    metacal_noise: str = "fusion",
    metacal_psf: str = "fitgauss",
    sp_dir: Path = DEFAULT_SP_DIR,
):
    key = (metacal_noise, metacal_psf)
    if key not in _SP_JAX_ENGINE_CACHE:
        SpJaxEngine = _import_v210_jax_engine(sp_dir)
        _SP_JAX_ENGINE_CACHE[key] = SpJaxEngine(
            metacal_noise=metacal_noise,
            metacal_psf=metacal_psf,
            batch_size=512,
            fp32_metacal=False,
        )
    return _SP_JAX_ENGINE_CACHE[key]


def _unpack_jax_results_to_arrays(
    m: int, kept_i: list[int], jax_res: list[dict[str, Any]]
) -> dict[str, np.ndarray]:
    g_out = np.full((m, 5, 2), np.nan, dtype=np.float32)
    T_out = np.full((m, 5), np.nan, dtype=np.float32)
    s2n_out = np.full((m, 5), np.nan, dtype=np.float32)
    snr_fe_out = np.full((m, 5), np.nan, dtype=np.float32)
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
                ferr = float(rt.get("flux_err", np.nan))
                snr_fe_out[idx_i, k] = rt["flux"] / ferr if ferr > 0 else np.nan
            else:
                all_ok = False
        mcal_fl[idx_i] = 0 if all_ok else 1
        T_rec_out[idx_i] = float(r["reconv"]["T_psf"])

    R11 = ((g_out[:, 1, 0] - g_out[:, 2, 0]) / 0.02).astype(np.float32)
    R22 = ((g_out[:, 3, 1] - g_out[:, 4, 1]) / 0.02).astype(np.float32)
    return {
        "g": g_out,
        "T": T_out,
        "s2n": s2n_out,
        "snr_flux_err": snr_fe_out,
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
    sp_dir: Path = DEFAULT_SP_DIR,
) -> dict[str, np.ndarray]:
    """Run real ShapePipe v2.1.0-rc.2 GPU JaxEngine on detected objects."""
    m = len(number)
    if m == 0:
        return _unpack_jax_results_to_arrays(0, [], [])

    psf_s = _pad_psf_to_size(psf_stamp, stamp_size)
    gals, whts, segs, offsets, has_fp = _extract_sp_stamps(
        img_sub, wht, seg, x0, y0, number, stamp_size=stamp_size
    )
    seeds = np.array([_sp_position_seed(float(x0[i]), float(y0[i]), tile_seed) for i in range(m)], dtype=np.int64)
    valid_idx = np.flatnonzero(has_fp & (np.sum(whts > 0, axis=(1, 2)) > 20))

    objs_arr = []
    cen_sigmas = []
    kept_i = []
    for idx_i in valid_idx:
        od = _build_v210_obs_dict(
            gals[idx_i], whts[idx_i], segs[idx_i], int(number[idx_i]), psf_s, offsets[idx_i],
            int(seeds[idx_i]), pixel_scale=pixel_scale, dilate_neighbour=dilate_neighbour,
        )
        if od is not None:
            objs_arr.append(od)
            cen_sigmas.append(pixel_scale)
            kept_i.append(int(idx_i))

    if not objs_arr:
        return _unpack_jax_results_to_arrays(m, [], [])
    engine = _get_sp_jax_engine(metacal_noise=metacal_noise, metacal_psf="fitgauss", sp_dir=sp_dir)
    jax_res = engine.run(objs_arr, cen_sigmas)
    return _unpack_jax_results_to_arrays(m, kept_i, jax_res)


def run_sif_stock_batch(
    gals: np.ndarray,
    whts: np.ndarray,
    segs: np.ndarray,
    numbers: np.ndarray,
    offsets: np.ndarray,
    seeds: np.ndarray,
    psfs: np.ndarray,
    noise_modes: np.ndarray,
    *,
    pixel_scale: float = PIXEL_SCALE,
    blend_handling: str = "uberseg",
    dilate_neighbour: int = SP_DILATE_NEIGHBOUR,
    custom_noises: np.ndarray | None = None,
    n_workers: int = 12,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
    metacal_dir: Path = DEFAULT_METACAL_DIR,
    work_root: Path | None = None,
) -> dict[str, np.ndarray]:
    """Invoke real ShapePipe v2.1.0-rc.2 stock CPU ngmix + metacal inside the SIF container."""
    tmp_base = Path(work_root or os.environ.get("SLURM_TMPDIR", "/tmp"))
    tmp_base.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()

    with tempfile.TemporaryDirectory(dir=tmp_base, prefix="sp_stock_") as td:
        tdir = Path(td)
        in_npz = tdir / "in.npz"
        out_npz = tdir / "out.npz"
        save_kw: dict[str, Any] = {
            "gals": np.asarray(gals, dtype=np.float64),
            "whts": np.asarray(whts, dtype=np.float64),
            "segs": np.asarray(segs, dtype=np.int32),
            "numbers": np.asarray(numbers, dtype=np.int32),
            "offsets": np.asarray(offsets, dtype=np.float64),
            "seeds": np.asarray(seeds, dtype=np.int64),
            "psfs": np.asarray(psfs, dtype=np.float64),
            "pixel_scale": np.array(pixel_scale, dtype=np.float64),
            "noise_modes": np.asarray(noise_modes, dtype="<U16"),
            "blend_handling": np.array(blend_handling),
            "dilate_neighbour": np.array(int(dilate_neighbour), dtype=np.int32),
            "has_custom_noise": np.array(1 if custom_noises is not None else 0, dtype=np.int32),
        }
        if custom_noises is not None:
            save_kw["custom_noises"] = np.asarray(custom_noises, dtype=np.float64)
        np.savez(in_npz, **save_kw)

        binds = {str(tdir), str(sp_dir), str(metacal_dir), str(script_path.parent)}
        py_path = f"{sp_dir / 'src'}:{metacal_dir}"
        cmd = [
            "apptainer",
            "exec",
            "--cleanenv",
            *[arg for b in sorted(binds) for arg in ("--bind", b)],
            "--env",
            f"PYTHONPATH={py_path}",
            "--env",
            "OMP_NUM_THREADS=1",
            "--env",
            "OPENBLAS_NUM_THREADS=1",
            str(sif_path),
            "python3",
            str(script_path),
            "--mode",
            "_sif_stock_worker",
            "--in-npz",
            str(in_npz),
            "--out-npz",
            str(out_npz),
            "--n-workers",
            str(int(n_workers)),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"SIF stock ngmix failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        loaded = np.load(out_npz, allow_pickle=False)
        out = {k: loaded[k] for k in loaded.files}
        out["R11"] = ((out["g"][:, 1, 0] - out["g"][:, 2, 0]) / 0.02).astype(np.float32)
        out["R22"] = ((out["g"][:, 3, 1] - out["g"][:, 4, 1]) / 0.02).astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# Oracle Helpers, Matching, and Shear-Bias Statistics
# ---------------------------------------------------------------------------


def _dummy_frostz(object_id: np.ndarray) -> Stage4Frostz:
    m = len(object_id)
    nan1 = np.full(m, np.nan, dtype=np.float32)
    return Stage4Frostz(
        object_id=object_id,
        z_phot=nan1,
        z_mc=nan1,
        z_sigma=nan1,
        odds=nan1,
        chi2_min=nan1,
        nband=np.zeros(m, dtype=np.int8),
        b_ln=np.zeros(m, dtype=np.float32),
        v_dcr=np.full(m, 47.86e-4, dtype=np.float32),
        chrom_valid=np.zeros(m, dtype=bool),
        tomo_bin=np.full(m, -1, dtype=np.int16),
        z_phot_gaap=nan1,
        tomo_bin_gaap=np.full(m, -1, dtype=np.int16),
    )


def _sex_to_stage2(sex: dict[str, Any], tile_id: str) -> Stage2Detection:
    m = len(sex["number"])
    return Stage2Detection(
        object_id=native_object_id(tile_id, sex["number"]),
        number=sex["number"],
        x0=sex["x0"],
        y0=sex["y0"],
        psf_det=np.zeros(m, dtype=np.int32),
        blend_id=sex["number"].copy(),
        n_blend=np.ones(m, dtype=np.int32),
        mask_native=np.zeros(m, dtype=np.int32),
        star_flag=np.zeros(m, dtype=bool),
        mag_auto=sex["mag_auto"],
        flux_radius=sex["flux_radius"],
        flags=sex["flags"],
        snr_det=sex["snr_win"],
        segmap=sex["seg"],
        detection_mode="sextractor_v210",
    )


def _subtract_sep_bkg(tile_img: MultibandTileImage, *, all_bands: bool = False) -> MultibandTileImage:
    """Return a copy of tile_img with 2D SEP background subtracted (bw=128) on r or all bands."""
    bands_to_sub = tile_img.bands if all_bands else ("r",)
    imgs = dict(tile_img.images)
    for b in bands_to_sub:
        arr = np.ascontiguousarray(tile_img.images[b], dtype=np.float32)
        wht = np.ascontiguousarray(tile_img.weights[b], dtype=np.float32)
        valid = (wht > 0.0) & np.isfinite(arr)
        clean = np.ascontiguousarray(np.where(valid, arr, 0.0), dtype=np.float32)
        bkg = sep.Background(clean, mask=(~valid), bw=128, bh=128, fw=3, fh=3)
        imgs[b] = np.where(valid, clean - bkg.back(), 0.0).astype(np.float32)
    return MultibandTileImage(
        tile_id=tile_img.tile_id,
        bands=tile_img.bands,
        pixel_scale=tile_img.pixel_scale,
        images=imgs,
        weights=tile_img.weights,
        sky_rms=tile_img.sky_rms,
        psf_stamps=tile_img.psf_stamps,
        psf_T_arcsec2=tile_img.psf_T_arcsec2,
        psf_g=tile_img.psf_g,
        zeropoints=tile_img.zeropoints,
        background_mode=tile_img.background_mode,
        arm_name=tile_img.arm_name,
        metadata=dict(tile_img.metadata),
    )


def _match_measurements_to_truth(
    cat: MultibandTruthCatalog,
    x0: np.ndarray,
    y0: np.ndarray,
    meas: dict[str, np.ndarray],
    *,
    flux_auto: np.ndarray | None = None,
    match_radius_arcsec: float = 0.5,
) -> dict[str, np.ndarray]:
    """1-to-1 nearest-neighbour match from any detector+shape measurement back to primary truth."""
    keep = ~cat.is_faint_bg
    idx_t = np.flatnonzero(keep)
    n = idx_t.size
    m_det = len(x0)

    matched_idx = np.full(n, -1, dtype=np.int64)
    match_sep = np.full(n, np.nan, dtype=np.float32)
    if m_det > 0 and n > 0:
        xy_t = np.column_stack([cat.x_px[idx_t], cat.y_px[idx_t]]) * cat.pixel_scale
        xy_d = np.column_stack([x0, y0]) * cat.pixel_scale
        tree_d = cKDTree(xy_d)
        dists, d_idx = tree_d.query(xy_t, k=1, distance_upper_bound=float(match_radius_arcsec))
        best_for_det: dict[int, tuple[float, int]] = {}
        for ti in range(n):
            di = int(d_idx[ti])
            if di < m_det and np.isfinite(dists[ti]):
                prev = best_for_det.get(di)
                if prev is None or dists[ti] < prev[0]:
                    best_for_det[di] = (float(dists[ti]), ti)
        for di, (sep_v, ti) in best_for_det.items():
            matched_idx[ti] = di
            match_sep[ti] = np.float32(sep_v)

    is_det = matched_idx >= 0
    safe_di = np.where(is_det, matched_idx, 0)

    def _gather(arr, fill=np.nan):
        if m_det == 0:
            return np.full((n, *arr.shape[1:]), fill, dtype=arr.dtype)
        vals = arr[safe_di]
        mask = is_det.reshape((n,) + (1,) * (arr.ndim - 1))
        return np.where(mask, vals, fill)

    g = meas["g"]
    T = meas["T"]
    s2n = meas["s2n"]
    snr_fe = meas["snr_flux_err"]
    T_rec = meas["T_psf_reconv"]
    mfl = meas["mcal_flags"]
    R11 = meas["R11"]
    R22 = meas["R22"]

    t = cat.truth
    mags_true = cat.mags_ab(dereddened=True)[idx_t]
    return {
        "object_type": t["object_type"][idx_t],
        "mag_true_r": mags_true[:, 2],
        "hlr_true": t["hlr"][idx_t],
        "r_near_arcsec": cat.r_near_arcsec[idx_t],
        "f_near_ratio": cat.f_near_ratio[idx_t],
        "faint_bg_sb_r": cat.faint_bg_sb_r[idx_t],
        "detected": is_det,
        "match_sep_arcsec": match_sep,
        "x_det": _gather(x0, np.nan),
        "y_det": _gather(y0, np.nan),
        "e1_hat": _gather(g[:, 0, 0], np.nan),
        "e2_hat": _gather(g[:, 0, 1], np.nan),
        "R11": _gather(R11, np.nan),
        "R22": _gather(R22, np.nan),
        "T_hat": _gather(T[:, 0], np.nan),
        "T_1p": _gather(T[:, 1], np.nan),
        "T_1m": _gather(T[:, 2], np.nan),
        "T_psf_reconv": _gather(T_rec, np.nan),
        "T_ratio": _gather(T[:, 0] / np.maximum(T_rec, 1e-6), np.nan),
        "s2n_hat": _gather(s2n[:, 0], np.nan),
        "s2n_1p": _gather(s2n[:, 1], np.nan),
        "s2n_1m": _gather(s2n[:, 2], np.nan),
        "snr_flux_err_hat": _gather(snr_fe[:, 0], np.nan),
        "mcal_flags": _gather(mfl, 1),
        "flux_mcal_r": _gather(meas["flux"][:, 0], np.nan) if "flux" in meas else np.full(n, np.nan, dtype=np.float32),
        "flux_auto_r": _gather(flux_auto, np.nan) if flux_auto is not None else np.full(n, np.nan, dtype=np.float32),
    }


def _wl_mask(
    d: dict[str, np.ndarray],
    view: str = "noshear",
    *,
    snr_min: float = 10.0,
    t_min: float = 0.5,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    s_key = "s2n_hat" if view == "noshear" else f"s2n_{view}"
    t_rat = d["T_ratio"] if view == "noshear" else d[f"T_{view}"] / np.maximum(d["T_psf_reconv"], 1e-6)
    m = (
        d["detected"]
        & (d["object_type"] == 0)
        & (d["mcal_flags"] == 0)
        & np.isfinite(d["e1_hat"])
        & np.isfinite(d["R11"])
        & np.isfinite(d[s_key])
        & (d[s_key] > snr_min)
        & (t_rat > t_min)
    )
    if extra is not None:
        m = m & extra
    return m


def compute_m_summary(
    tile_records: list[dict[str, dict[str, np.ndarray]]],
    *,
    dg: float = SHEAR_STEP,
    extra_fn=None,
) -> dict[str, Any]:
    """Delete-one-tile jackknife full Metacal m (R_g + R_sel) AND R_g-only fixed-selection m."""
    n_t = len(tile_records)
    tile_de_full = np.zeros(n_t)
    tile_rg_full = np.zeros(n_t)
    tile_rs_full = np.zeros(n_t)
    tile_cnt_full = np.zeros(n_t)

    tile_de_fix = np.zeros(n_t)
    tile_rg_fix = np.zeros(n_t)
    tile_cnt_fix = np.zeros(n_t)

    # Also compute Pillar-5 closure.regime_shear_closure definition:
    # total arm mean response (unfixed selection) divided by R_g ONLY (no R_sel)!
    tile_de_unfix = np.zeros(n_t)
    tile_rg_unfix = np.zeros(n_t)

    n_det_tot = 0
    n_gal_tot = 0
    s2n_all, trat_all = [], []

    for it, rec in enumerate(tile_records):
        for suf in ("", "_rot90"):
            if f"noshear{suf}" not in rec:
                continue
            ns = rec[f"noshear{suf}"]
            p1 = rec[f"1p{suf}"]
            m1 = rec[f"1m{suf}"]
            ex_n = None if extra_fn is None else extra_fn(ns)
            ex_p = None if extra_fn is None else extra_fn(p1)
            ex_m = None if extra_fn is None else extra_fn(m1)

            is_gal = ns["object_type"] == 0
            if ex_n is not None:
                is_gal = is_gal & ex_n
            n_gal_tot += int(np.sum(is_gal))
            n_det_tot += int(np.sum(is_gal & ns["detected"]))

            sel_n = _wl_mask(ns, "noshear", extra=ex_n)
            sel_p = _wl_mask(p1, "noshear", extra=ex_p)
            sel_m = _wl_mask(m1, "noshear", extra=ex_m)
            sel_1p = _wl_mask(ns, "1p", extra=ex_n)
            sel_1m = _wl_mask(ns, "1m", extra=ex_n)

            if np.sum(sel_n) >= 2 and np.sum(sel_p) >= 2 and np.sum(sel_m) >= 2:
                cnt = float(np.sum(sel_n))
                de = (float(np.mean(p1["e1_hat"][sel_p])) - float(np.mean(m1["e1_hat"][sel_m]))) / (2.0 * dg)
                rg = float(np.mean(ns["R11"][sel_n]))
                rs = (
                    (float(np.mean(ns["e1_hat"][sel_1p])) - float(np.mean(ns["e1_hat"][sel_1m]))) / 0.02
                    if (np.sum(sel_1p) >= 2 and np.sum(sel_1m) >= 2)
                    else 0.0
                )
                tile_de_full[it] += cnt * de
                tile_rg_full[it] += cnt * rg
                tile_rs_full[it] += cnt * rs
                tile_cnt_full[it] += cnt

                tile_de_unfix[it] += cnt * de
                tile_rg_unfix[it] += cnt * rg

                s2n_all.append(ns["s2n_hat"][sel_n])
                trat_all.append(ns["T_ratio"][sel_n])

            fix = (
                sel_n
                & p1["detected"]
                & m1["detected"]
                & (p1["mcal_flags"] == 0)
                & (m1["mcal_flags"] == 0)
                & np.isfinite(p1["e1_hat"])
                & np.isfinite(m1["e1_hat"])
            )
            if np.sum(fix) >= 2:
                de_f = (p1["e1_hat"][fix] - m1["e1_hat"][fix]) / (2.0 * dg)
                tile_de_fix[it] += float(np.sum(de_f))
                tile_rg_fix[it] += float(np.sum(ns["R11"][fix]))
                tile_cnt_fix[it] += float(np.sum(fix))

    def _jk_ratio(num_arr, den_arr):
        tot_n = float(num_arr.sum())
        tot_d = float(den_arr.sum())
        if abs(tot_d) < 1e-12:
            return float("nan"), float("nan")
        val = tot_n / tot_d - 1.0
        jks = []
        for i in range(len(num_arr)):
            if abs(den_arr[i]) <= 0:
                continue
            d_loo = tot_d - den_arr[i]
            if abs(d_loo) > 1e-12:
                jks.append((tot_n - num_arr[i]) / d_loo - 1.0)
        if len(jks) >= 2:
            k = len(jks)
            err = math.sqrt((k - 1) / k * float(np.sum((np.asarray(jks) - np.mean(jks)) ** 2)))
        else:
            err = float("nan")
        return float(val), float(err)

    m_full, m_full_err = _jk_ratio(tile_de_full, tile_rg_full + tile_rs_full)
    m_fix, m_fix_err = _jk_ratio(tile_de_fix, tile_rg_fix)
    m_rg_only, m_rg_only_err = _jk_ratio(tile_de_unfix, tile_rg_unfix)
    cnt_f = max(float(tile_cnt_full.sum()), 1.0)
    s2n_cat = np.concatenate(s2n_all) if s2n_all else np.array([np.nan])
    trat_cat = np.concatenate(trat_all) if trat_all else np.array([np.nan])

    return {
        "n_gal_primary": int(n_gal_tot),
        "n_det": int(n_det_tot),
        "det_frac": round(float(n_det_tot / max(n_gal_tot, 1)), 4),
        "n_wl": int(tile_cnt_full.sum()),
        "n_wl_fixed": int(tile_cnt_fix.sum()),
        "m_full_e3": round(m_full * 1e3, 2) if np.isfinite(m_full) else None,
        "m_full_err_e3": round(m_full_err * 1e3, 2) if np.isfinite(m_full_err) else None,
        "m_rg_only_e3": round(m_rg_only * 1e3, 2) if np.isfinite(m_rg_only) else None,
        "m_rg_only_err_e3": round(m_rg_only_err * 1e3, 2) if np.isfinite(m_rg_only_err) else None,
        "m_fixed_e3": round(m_fix * 1e3, 2) if np.isfinite(m_fix) else None,
        "m_fixed_err_e3": round(m_fix_err * 1e3, 2) if np.isfinite(m_fix_err) else None,
        "R_g": round(float(tile_rg_full.sum() / cnt_f), 4),
        "R_sel": round(float(tile_rs_full.sum() / cnt_f), 4),
        "R_tot": round(float((tile_rg_full.sum() + tile_rs_full.sum()) / cnt_f), 4),
        "med_s2n": round(float(np.nanmedian(s2n_cat)), 2),
        "med_T_ratio": round(float(np.nanmedian(trat_cat)), 3),
        "q90_T_ratio": round(float(np.nanpercentile(trat_cat, 90)), 3),
    }


def compute_per_object_comparison(
    recs_a: list[dict[str, dict[str, np.ndarray]]],
    recs_b: list[dict[str, dict[str, np.ndarray]]],
    *,
    extra_fn=None,
) -> dict[str, Any]:
    """Compare per-object detection, shapes, sizes, S/N, and R_g between pipelines A and B."""
    det_a_l, det_b_l, wl_a_l, wl_b_l = [], [], [], []
    dg1_l, dg2_l, dR11_l, dR22_l, dT_rel_l, dTrat_l, ds2n_rel_l, dflux_rel_l, sep_ab_l = (
        [], [], [], [], [], [], [], [], []
    )
    for ra, rb in zip(recs_a, recs_b):
        for suf in ("", "_rot90"):
            if f"noshear{suf}" not in ra:
                continue
            a = ra[f"noshear{suf}"]
            b = rb[f"noshear{suf}"]
            gal = a["object_type"] == 0
            if extra_fn is not None:
                gal = gal & extra_fn(a)
            da = gal & a["detected"]
            db = gal & b["detected"]
            det_a_l.append(da)
            det_b_l.append(db)
            ex = None if extra_fn is None else extra_fn(a)
            wa = _wl_mask(a, "noshear", extra=ex)
            wb = _wl_mask(b, "noshear", extra=ex)
            wl_a_l.append(wa)
            wl_b_l.append(wb)
            both_wl = wa & wb
            if np.any(both_wl):
                dg1_l.append(a["e1_hat"][both_wl] - b["e1_hat"][both_wl])
                dg2_l.append(a["e2_hat"][both_wl] - b["e2_hat"][both_wl])
                dR11_l.append(a["R11"][both_wl] - b["R11"][both_wl])
                dR22_l.append(a["R22"][both_wl] - b["R22"][both_wl])
                dT_rel_l.append(
                    (a["T_hat"][both_wl] - b["T_hat"][both_wl]) / np.maximum(np.abs(b["T_hat"][both_wl]), 1e-4)
                )
                dTrat_l.append(a["T_ratio"][both_wl] - b["T_ratio"][both_wl])
                ds2n_rel_l.append(
                    (a["s2n_hat"][both_wl] - b["s2n_hat"][both_wl]) / np.maximum(b["s2n_hat"][both_wl], 1e-4)
                )
                fa = a["flux_auto_r"][both_wl]
                fb = b["flux_auto_r"][both_wl]
                okf = np.isfinite(fa) & np.isfinite(fb) & (fb > 0)
                if np.any(okf):
                    dflux_rel_l.append((fa[okf] - fb[okf]) / fb[okf])
                sep_ab_l.append(
                    np.hypot(a["x_det"][both_wl] - b["x_det"][both_wl], a["y_det"][both_wl] - b["y_det"][both_wl])
                    * PIXEL_SCALE
                )

    da = np.concatenate(det_a_l)
    db = np.concatenate(det_b_l)
    wa = np.concatenate(wl_a_l)
    wb = np.concatenate(wl_b_l)
    n_det_union = max(int(np.sum(da | db)), 1)
    n_det_both = int(np.sum(da & db))
    n_wl_both = int(np.sum(wa & wb))

    def _stats(arr_list):
        if not arr_list:
            return {}
        x = np.concatenate(arr_list)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {}
        return {
            "mean": round(float(np.mean(x)), 5),
            "median": round(float(np.median(x)), 5),
            "mad": round(float(1.4826 * np.median(np.abs(x - np.median(x)))), 5),
            "p90_abs": round(float(np.percentile(np.abs(x), 90)), 5),
        }

    return {
        "n_det_a": int(np.sum(da)),
        "n_det_b": int(np.sum(db)),
        "n_det_both": n_det_both,
        "det_jaccard": round(n_det_both / n_det_union, 4),
        "det_recall_a_of_b": round(n_det_both / max(int(np.sum(db)), 1), 4),
        "n_wl_a": int(np.sum(wa)),
        "n_wl_b": int(np.sum(wb)),
        "n_wl_both": n_wl_both,
        "wl_overlap_of_b": round(n_wl_both / max(int(np.sum(wb)), 1), 4),
        "delta_g1": _stats(dg1_l),
        "delta_g2": _stats(dg2_l),
        "delta_R11": _stats(dR11_l),
        "delta_R22": _stats(dR22_l),
        "rel_delta_T": _stats(dT_rel_l),
        "delta_T_ratio": _stats(dTrat_l),
        "rel_delta_s2n": _stats(ds2n_rel_l),
        "rel_delta_flux_auto": _stats(dflux_rel_l),
        "centroid_sep_arcsec": _stats(sep_ab_l),
    }


def _dump_scatter_npz(
    path: Path,
    recs_a: list[dict[str, dict[str, np.ndarray]]],
    recs_b: list[dict[str, dict[str, np.ndarray]]],
    max_n: int = 4000,
) -> None:
    """Save compact matched per-object arrays outside git repo for plotting."""
    keys = ("e1_hat", "e2_hat", "R11", "R22", "T_ratio", "s2n_hat", "mag_true_r", "r_near_arcsec", "hlr_true")
    buf_a = {k: [] for k in keys}
    buf_b = {k: [] for k in keys}
    for ra, rb in zip(recs_a, recs_b):
        a = ra["noshear"]
        b = rb["noshear"]
        m = _wl_mask(a, "noshear") & _wl_mask(b, "noshear")
        if np.any(m):
            for k in keys:
                buf_a[k].append(a[k][m])
                buf_b[k].append(b[k][m])
    if not buf_a["e1_hat"]:
        return
    a_cat = {k: np.concatenate(v) for k, v in buf_a.items()}
    b_cat = {k: np.concatenate(v) for k, v in buf_b.items()}
    n = len(a_cat["e1_hat"])
    if n > max_n:
        idx = np.linspace(0, n - 1, max_n, dtype=int)
        a_cat = {k: v[idx] for k, v in a_cat.items()}
        b_cat = {k: v[idx] for k, v in b_cat.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    save = {f"a_{k}": v for k, v in a_cat.items()}
    save.update({f"b_{k}": v for k, v in b_cat.items()})
    np.savez(path, **save)


# ---------------------------------------------------------------------------
# Experiment 1: Single-Stamp Exact Parity (Stage 5 Oracle vs ShapePipe v2.1.0-rc.2)
# ---------------------------------------------------------------------------


def run_stamp_parity(
    n_stamps: int = 200,
    *,
    n_workers: int = 12,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
    scatter_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Stage 5 oracle vs ShapePipe v2.1.0-rc.2 stock ngmix & JaxEngine on identical stamps."""
    print(f"\n=== EXP 1: Single-Stamp Parity (N={n_stamps} identical stamps, 7 cases) ===")
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261219)
    scale = PIXEL_SCALE
    psf_45 = make_moffat_psf_stamp(
        fwhm_arcsec=0.68, pixel_scale=scale, beta=3.5, g1=0.018, g2=-0.012, stamp_size=45
    )
    psf_51 = _pad_psf_to_size(psf_45, 51)
    psf_k = psf_stamp_to_rfft(psf_45, fft_size=128, includes_pixel=True, dtype=jnp.float64)

    hlr = rng.uniform(0.25, 0.75, size=n_stamps)
    sersic_n = rng.uniform(0.8, 3.5, size=n_stamps)
    g1_true = rng.uniform(-0.35, 0.35, size=n_stamps)
    g2_true = rng.uniform(-0.35, 0.35, size=n_stamps)
    flux = 10.0 ** rng.uniform(2.5, 4.0, size=n_stamps)
    dx = rng.uniform(-0.4, 0.4, size=n_stamps)
    dy = rng.uniform(-0.4, 0.4, size=n_stamps)

    stamps_51_clean = np.asarray(
        render_fft_batched(
            profile="sersic",
            flux=flux,
            hlr=hlr,
            sersic_n=sersic_n,
            g1=g1_true,
            g2=g2_true,
            dx=dx,
            dy=dy,
            psf_rfft=psf_k,
            nx=51,
            ny=51,
            scale=scale,
            fft_size=128,
            dtype=jnp.float64,
        )
    )
    sigma_sky = 4.5
    wht_val = 1.0 / (sigma_sky ** 2)
    sky_white = rng.standard_normal((n_stamps, 51, 51)) * sigma_sky
    mcal_noise_white = rng.standard_normal((n_stamps, 51, 51)) * sigma_sky
    sky_corr = np.stack(
        [_make_correlated_sky_noise(51, 51, sigma_sky, 0.15, rng) for _ in range(n_stamps)], axis=0
    ).astype(np.float64)
    mcal_noise_corr = np.stack(
        [_make_correlated_sky_noise(51, 51, sigma_sky, 0.15, rng) for _ in range(n_stamps)], axis=0
    ).astype(np.float64)

    cases = [
        ("noiseless_51_fixnoise", stamps_51_clean, np.zeros_like(stamps_51_clean), "fixnoise", 0.0, 51, True),
        ("noiseless_51_fixnoise_zero_off", stamps_51_clean, np.zeros_like(stamps_51_clean), "fixnoise", 0.0, 51, False),
        ("noisy_white_51_fixnoise", stamps_51_clean + sky_white, mcal_noise_white, "fixnoise", 0.0, 51, True),
        ("noisy_white_48_fixnoise", stamps_51_clean + sky_white, mcal_noise_white, "fixnoise", 0.0, 48, True),
        ("noisy_white_51_fusion", stamps_51_clean + sky_white, mcal_noise_white, "fusion", 0.0, 51, True),
        ("noisy_corr_48_fusion", stamps_51_clean + sky_corr, mcal_noise_corr, "fusion", 0.0, 48, True),
        ("pedestal_1adu_48_fixnoise", stamps_51_clean + sky_white, mcal_noise_white, "fixnoise", 1.0, 48, True),
    ]

    # 1. Batch ALL 7 cases into ONE single SIF container call for real stock CPU ngmix!
    n_cases = len(cases)
    tot_n = n_cases * n_stamps
    wht_51 = np.full((n_stamps, 51, 51), wht_val, dtype=np.float64)
    seg_one = np.ones((n_stamps, 51, 51), dtype=np.int32)
    nums_one = np.ones(n_stamps, dtype=np.int32)
    seeds_base = np.arange(n_stamps, dtype=np.int64) + 1000

    all_gals = np.concatenate([c[1] + c[4] for c in cases], axis=0)
    all_whts = np.concatenate([wht_51 for _ in cases], axis=0)
    all_segs = np.concatenate([seg_one for _ in cases], axis=0)
    all_nums = np.concatenate([nums_one for _ in cases], axis=0)
    all_offs = np.concatenate(
        [np.column_stack([dy, dx]) if c[6] else np.zeros((n_stamps, 2)) for c in cases], axis=0
    )
    all_seeds = np.concatenate([seeds_base for _ in cases], axis=0)
    all_modes = np.concatenate(
        [np.full(n_stamps, "nofixnoise" if c[0].startswith("noiseless_") else c[3], dtype="<U16") for c in cases],
        axis=0,
    )
    all_noises = np.concatenate([c[2] for c in cases], axis=0)

    t_st = time.perf_counter()
    stock_all = run_sif_stock_batch(
        all_gals, all_whts, all_segs, all_nums, all_offs, all_seeds, psf_51, all_modes,
        pixel_scale=scale, blend_handling="uberseg", dilate_neighbour=0,
        custom_noises=all_noises, n_workers=n_workers, sif_path=sif_path, sp_dir=sp_dir,
    )
    dt_stock_total = time.perf_counter() - t_st
    print(f"  SIF stock CPU ngmix finished all {tot_n} stamps in {dt_stock_total:.2f}s (in-container {float(stock_all['wall_sec']):.2f}s)")

    out: dict[str, Any] = {
        "n_stamps": n_stamps,
        "sif_stock_total_sec": round(dt_stock_total, 2),
        "sif_stock_compute_sec": round(float(stock_all["wall_sec"]), 2),
    }

    for ci, (cname, st_51, mc_51, mn, ped, s_or, use_off) in enumerate(cases):
        sl = slice(ci * n_stamps, (ci + 1) * n_stamps)
        imgs_in = st_51 + ped
        offs = np.column_stack([dy, dx]) if use_off else np.zeros((n_stamps, 2))

        st_d = {
            "g1": stock_all["g"][sl, 0, 0],
            "g2": stock_all["g"][sl, 0, 1],
            "R11": stock_all["R11"][sl],
            "R22": stock_all["R22"][sl],
            "T": stock_all["T"][sl, 0],
            "s2n": stock_all["s2n"][sl, 0],
            "Trec": stock_all["T_psf_reconv"][sl],
            "ok": stock_all["mcal_flags"][sl] == 0,
        }

        # 2. v2.1.0-rc.2 GPU JaxEngine on exact same 51x51 stamps
        t_jx = time.perf_counter()
        objs_arr = [
            _build_v210_obs_dict(
                imgs_in[i], wht_51[i], seg_one[i], 1, psf_51, offs[i], 1000 + i,
                pixel_scale=scale, dilate_neighbour=0, custom_noise=mc_51[i],
            )
            for i in range(n_stamps)
        ]
        engine = _get_sp_jax_engine(metacal_noise=mn, metacal_psf="fitgauss", sp_dir=sp_dir)
        jax_res = engine.run(objs_arr, [scale] * n_stamps)
        dt_jax = time.perf_counter() - t_jx
        jx_arr = _unpack_jax_results_to_arrays(n_stamps, list(range(n_stamps)), jax_res)
        jx_d = {
            "g1": jx_arr["g"][:, 0, 0],
            "g2": jx_arr["g"][:, 0, 1],
            "R11": jx_arr["R11"],
            "R22": jx_arr["R22"],
            "T": jx_arr["T"][:, 0],
            "s2n": jx_arr["s2n"][:, 0],
            "Trec": jx_arr["T_psf_reconv"],
            "ok": jx_arr["mcal_flags"] == 0,
        }

        # 3. shapepipe_oracle Stage 5 solver directly on exact stamps (51x51 or cropped 48x48)
        t_or = time.perf_counter()
        if s_or == 51:
            im_or = imgs_in.copy()
            no_or = mc_51.copy()
            wt_or = wht_51.copy()
        else:
            im_or = np.zeros((n_stamps, s_or, s_or), dtype=np.float64)
            no_or = np.zeros((n_stamps, s_or, s_or), dtype=np.float64)
            wt_or = np.full((n_stamps, s_or, s_or), wht_val, dtype=np.float64)
            half = 0.5 * (s_or - 1)
            for i in range(n_stamps):
                ix0 = int(round(25.0 + dx[i] - half))
                iy0 = int(round(25.0 + dy[i] - half))
                im_or[i] = imgs_in[i, iy0 : iy0 + s_or, ix0 : ix0 + s_or]
                no_or[i] = mc_51[i, iy0 : iy0 + s_or, ix0 : ix0 + s_or]
        psfs_or = np.broadcast_to(psf_45[None, :, :], (n_stamps, 45, 45)).copy()
        solver = _cached_stage5_solver(s_or, 45, 192, 128, scale, 0.01, mn, 100)
        res_or = solver(
            jnp.asarray(im_or), jnp.asarray(no_or), jnp.asarray(psfs_or), jnp.asarray(wt_or), jnp.float64(0.0)
        )
        gb, Tb, s2nb, _, flb, _, _, _, Trecb, _, _ = [np.asarray(x) for x in res_or]
        dt_or = time.perf_counter() - t_or
        or_d = {
            "g1": gb[:, 0, 0],
            "g2": gb[:, 0, 1],
            "R11": (gb[:, 1, 0] - gb[:, 2, 0]) / 0.02,
            "R22": (gb[:, 3, 1] - gb[:, 4, 1]) / 0.02,
            "T": Tb[:, 0],
            "s2n": s2nb[:, 0],
            "Trec": Trecb,
            "ok": np.all(flb == 0, axis=1),
        }

        def _diff_summary(a, b, *, wl_only: bool = False):
            m_ok = a["ok"] & b["ok"]
            if wl_only:
                m_ok = m_ok & (b["s2n"] > 10.0) & ((b["T"] / np.maximum(b["Trec"], 1e-6)) > 0.5)
            if np.sum(m_ok) < 5:
                return {"n_both_ok": int(np.sum(m_ok)), "ok_a": int(np.sum(a["ok"])), "ok_b": int(np.sum(b["ok"]))}
            dg1 = a["g1"][m_ok] - b["g1"][m_ok]
            dR = 0.5 * ((a["R11"][m_ok] - b["R11"][m_ok]) + (a["R22"][m_ok] - b["R22"][m_ok]))
            rel_R = float((np.mean(a["R11"][m_ok]) - np.mean(b["R11"][m_ok])) / np.mean(b["R11"][m_ok]))
            rel_T = (a["T"][m_ok] - b["T"][m_ok]) / np.maximum(np.abs(b["T"][m_ok]), 1e-4)
            rel_s2n = (a["s2n"][m_ok] - b["s2n"][m_ok]) / np.maximum(b["s2n"][m_ok], 1e-4)
            return {
                "n_both_ok": int(np.sum(m_ok)),
                "ok_a": int(np.sum(a["ok"])),
                "ok_b": int(np.sum(b["ok"])),
                "med_abs_dg1": round(float(np.median(np.abs(dg1))), 6),
                "p90_abs_dg1": round(float(np.percentile(np.abs(dg1), 90)), 6),
                "med_abs_dR": round(float(np.median(np.abs(dR))), 6),
                "mean_rel_dR_e3": round(rel_R * 1e3, 3),
                "med_rel_dT": round(float(np.median(rel_T)), 6),
                "med_rel_ds2n": round(float(np.median(rel_s2n)), 6),
                "med_Trat_a": round(float(np.median(a["T"][m_ok] / a["Trec"][m_ok])), 3),
                "med_Trat_b": round(float(np.median(b["T"][m_ok] / b["Trec"][m_ok])), 3),
                "mean_R11_a": round(float(np.mean(a["R11"][m_ok])), 5),
                "mean_R11_b": round(float(np.mean(b["R11"][m_ok])), 5),
            }

        res = {
            "wall_sec": {"sp_jax": round(dt_jax, 3), "oracle_stage5": round(dt_or, 3)},
            "sp_jax_vs_sp_stock": _diff_summary(jx_d, st_d, wl_only=False),
            "sp_jax_vs_sp_stock_wl": _diff_summary(jx_d, st_d, wl_only=True),
            "oracle_vs_sp_stock": _diff_summary(or_d, st_d, wl_only=False),
            "oracle_vs_sp_stock_wl": _diff_summary(or_d, st_d, wl_only=True),
            "oracle_vs_sp_jax": _diff_summary(or_d, jx_d, wl_only=False),
            "oracle_vs_sp_jax_wl": _diff_summary(or_d, jx_d, wl_only=True),
        }
        out[cname] = res
        print(
            f"  [{cname:30s}] WL sp_jax-stock: med|dg1|={res['sp_jax_vs_sp_stock_wl'].get('med_abs_dg1')}, "
            f"dR/R={res['sp_jax_vs_sp_stock_wl'].get('mean_rel_dR_e3')}e-3 | "
            f"WL oracle-stock: med|dg1|={res['oracle_vs_sp_stock_wl'].get('med_abs_dg1')}, "
            f"dR/R={res['oracle_vs_sp_stock_wl'].get('mean_rel_dR_e3')}e-3, "
            f"Trat(or/st)={res['oracle_vs_sp_stock_wl'].get('med_Trat_a')}/{res['oracle_vs_sp_stock_wl'].get('med_Trat_b')}"
        )
        if scatter_dir is not None and cname in ("noisy_white_51_fixnoise", "pedestal_1adu_48_fixnoise"):
            scatter_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                scatter_dir / f"stamp_{cname}.npz",
                g1_true=g1_true, flux_true=flux, hlr_true=hlr,
                **{f"st_{k}": v for k, v in st_d.items()},
                **{f"jx_{k}": v for k, v in jx_d.items()},
                **{f"or_{k}": v for k, v in or_d.items()},
            )

    out["wall_total_sec"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Fast Single-Band r-Band Tile Render (Exact Match to render_multiband_tile)
# ---------------------------------------------------------------------------


def _render_r_only_tile(
    cat: MultibandTruthCatalog,
    cond: MultibandTileConditions,
    *,
    arm_name: str = "noshear",
) -> MultibandTileImage:
    """Bit-for-bit identical r-band render to render_multiband_tile (ib=2)."""
    seed_manifest = dict(cat.truth.metadata.seed_manifest or {})
    shot_seed = int(seed_manifest.get("shot_noise", 1001))
    bg_seed = int(seed_manifest.get("background", 2002))

    ib = 2
    band = "r"
    bc = cond.bands[band]
    if bc.psf_stamp is not None:
        psf_s = np.asarray(bc.psf_stamp, dtype=np.float64)
        psf_s = psf_s / float(np.sum(psf_s))
    else:
        psf_s = make_moffat_psf_stamp(
            fwhm_arcsec=bc.seeing_fwhm,
            pixel_scale=cond.pixel_scale,
            beta=bc.psf_beta,
            g1=bc.psf_g1,
            g2=bc.psf_g2,
            stamp_size=cond.psf_stamp_size,
        )
    T_p, pg1, pg2 = _stamp_second_moments(psf_s, cond.pixel_scale)
    f5_adu = 10.0 ** (-0.4 * (bc.mag5_depth - bc.zeropoint))
    p2_sqrt = math.sqrt(float(np.sum(psf_s * psf_s)))
    sigma_pix = float((f5_adu / 5.0) * p2_sqrt)

    chrom_shifts = None
    if cond.use_chromatic_psf:
        chrom_shifts = compute_chromatic_psf_shifts(
            cat.b_ln_true,
            cat.v_dcr_true,
            T_psf_arcsec2=T_p,
            zenith_deg=cond.zenith_deg,
            parallactic_rad=cond.parallactic_rad,
            x_fp_deg=cond.x_fp_deg,
            y_fp_deg=cond.y_fp_deg,
            model=cond.chrom_model,
        )
    sig = _render_band_noiseless_jax(
        cat,
        band,
        psf_s,
        chromatic_shifts=chrom_shifts,
        stamp_size=cond.stamp_size,
        fft_size=cond.fft_size,
        dtype=jnp.float32,
    )
    if cond.cirrus_rms_r_ujy_arcsec2 > 0.0:
        rng_cirrus = np.random.default_rng(bg_seed + 777)
        cirrus_unit = _make_cirrus_field(cat.ny, cat.nx, 1.0, rng_cirrus)
        sb_r_adu_px = (
            cond.cirrus_rms_r_ujy_arcsec2
            * (cond.pixel_scale ** 2)
            * (10.0 ** (0.4 * (bc.zeropoint - 23.9)))
        )
        sig = sig + (cirrus_unit * sb_r_adu_px).astype(np.float32)

    if cond.stray_light_amp_ujy_arcsec2 > 0.0:
        rng_sl = np.random.default_rng(bg_seed + 911 + 37 * ib)
        yy_n = np.linspace(-1.0, 1.0, cat.ny, dtype=np.float32)[:, None]
        xx_n = np.linspace(-1.0, 1.0, cat.nx, dtype=np.float32)[None, :]
        theta_sl = float(rng_sl.uniform(0.0, 2.0 * math.pi))
        ramp = 0.5 + 0.5 * (math.cos(theta_sl) * xx_n + math.sin(theta_sl) * yy_n)
        sl_adu_px = (
            cond.stray_light_amp_ujy_arcsec2
            * 0.7
            * (cond.pixel_scale ** 2)
            * (10.0 ** (0.4 * (bc.zeropoint - 23.9)))
        )
        sig = sig + (ramp * sl_adu_px).astype(np.float32)

    rng_shot = np.random.default_rng(shot_seed + 101 * (ib + 1))
    z_shot = rng_shot.standard_normal((cat.ny, cat.nx))
    lam_e = np.maximum(sig.astype(np.float64), 0.0) * float(bc.gain_eff)
    shot_adu = np.where(lam_e > 0.0, z_shot * np.sqrt(lam_e) / float(bc.gain_eff), 0.0)
    rng_sky = np.random.default_rng(bg_seed + 211 * (ib + 1))
    sky_noise = _make_correlated_sky_noise(cat.ny, cat.nx, sigma_pix, cond.correlated_noise_rho, rng_sky)
    img = (sig.astype(np.float64) + shot_adu + sky_noise.astype(np.float64)).astype(np.float32)
    wht = np.full((cat.ny, cat.nx), 1.0 / max(sigma_pix * sigma_pix, 1e-20), dtype=np.float32)

    return MultibandTileImage(
        tile_id=cond.tile_id,
        bands=("r",),
        pixel_scale=cond.pixel_scale,
        images={"r": img},
        weights={"r": wht},
        sky_rms={"r": sigma_pix},
        psf_stamps={"r": psf_s},
        psf_T_arcsec2={"r": T_p},
        psf_g={"r": (pg1, pg2)},
        zeropoints={"r": float(bc.zeropoint)},
        background_mode=BackgroundMode.SYNTHETIC,
        arm_name=arm_name,
        metadata={
            "use_chromatic_psf": cond.use_chromatic_psf,
            "correlated_noise_rho": cond.correlated_noise_rho,
            "cirrus_rms_r_ujy_arcsec2": cond.cirrus_rms_r_ujy_arcsec2,
            "stray_light_amp_ujy_arcsec2": cond.stray_light_amp_ujy_arcsec2,
            "psf_fit_noise_var": cond.psf_fit_noise_var,
        },
    )


def _run_oracle_s2_s5_matched(
    cat_a: MultibandTruthCatalog,
    ti: MultibandTileImage,
    cond: MultibandTileConditions | None,
    seed: int,
    cfg: SelfContainedConfig,
    *,
    det_override: Stage2Detection | None = None,
    subtract_bkg_for_s5: bool = False,
) -> dict[str, np.ndarray]:
    det = run_stage2_detection(ti, cfg=cfg) if det_override is None else det_override
    ti_s5 = _subtract_sep_bkg(ti, all_bands=False) if subtract_bkg_for_s5 else ti
    fz = _dummy_frostz(det.object_id)
    sh = run_stage5_shapes(ti_s5, det, fz, cond=cond, seed=seed, cfg=cfg)
    meas = {
        "g": sh.g,
        "T": sh.T,
        "s2n": sh.s2n,
        "snr_flux_err": sh.snr_flux_err,
        "T_psf_reconv": sh.T_psf_reconv,
        "R11": sh.R11,
        "R22": sh.R22,
        "mcal_flags": sh.mcal_flags,
    }
    flux_sep = (10.0 ** (-0.4 * (det.mag_auto.astype(np.float64) - float(ti.zeropoints["r"])))).astype(np.float32)
    return _match_measurements_to_truth(
        cat_a, det.x0, det.y0, meas, flux_auto=flux_sep, match_radius_arcsec=cfg.match_radius_arcsec
    )


# ---------------------------------------------------------------------------
# Experiment 2: Same-Pixel Head-to-Head Parity (>= 20,000 WL galaxies!)
# ---------------------------------------------------------------------------


def _flush_stock_queue(
    stock_queue: list[dict[str, Any]],
    recs: dict[str, list[dict[str, dict[str, np.ndarray]]]],
    *,
    n_workers: int,
    sif_path: Path,
    sp_dir: Path,
) -> float:
    """Execute queued tiles through real SIF stock CPU ngmix (fusion + fixnoise) in ONE call."""
    if not stock_queue:
        return 0.0
    t0 = time.perf_counter()
    gals_l, whts_l, segs_l, nums_l, offs_l, seeds_l, psfs_l, modes_l = [], [], [], [], [], [], [], []
    meta_slices: list[tuple[int, str, str, int, np.ndarray, int, int, MultibandTruthCatalog, dict[str, Any]]] = []
    cursor = 0

    for item in stock_queue:
        ti_pos = item["ti_pos"]
        an = item["arm"]
        cat_a = item["cat_a"]
        sex = item["sex"]
        m = len(sex["number"])
        v_idx = item["valid_idx"]
        nv = len(v_idx)
        for mn, pkey in (("fusion", "shapepipe_v210_stock_fusion"), ("fixnoise", "shapepipe_v210_stock_fixnoise")):
            if nv > 0:
                gals_l.append(item["gals"][v_idx])
                whts_l.append(item["whts"][v_idx])
                segs_l.append(item["segs"][v_idx])
                nums_l.append(sex["number"][v_idx])
                offs_l.append(item["offsets"][v_idx])
                seeds_l.append(item["seeds"][v_idx])
                psfs_l.append(np.broadcast_to(item["psf_s"][None], (nv, SP_STAMP_SIZE, SP_STAMP_SIZE)))
                modes_l.append(np.full(nv, mn, dtype="<U16"))
            meta_slices.append((ti_pos, an, pkey, m, v_idx, cursor, cursor + nv, cat_a, sex))
            cursor += nv

    if cursor > 0:
        res_all = run_sif_stock_batch(
            np.concatenate(gals_l, axis=0),
            np.concatenate(whts_l, axis=0),
            np.concatenate(segs_l, axis=0),
            np.concatenate(nums_l, axis=0),
            np.concatenate(offs_l, axis=0),
            np.concatenate(seeds_l, axis=0),
            np.concatenate(psfs_l, axis=0),
            np.concatenate(modes_l, axis=0),
            pixel_scale=PIXEL_SCALE,
            blend_handling="uberseg",
            dilate_neighbour=SP_DILATE_NEIGHBOUR,
            n_workers=n_workers,
            sif_path=sif_path,
            sp_dir=sp_dir,
        )
    else:
        res_all = {}

    for ti_pos, an, pkey, m, v_idx, s0, s1, cat_a, sex in meta_slices:
        meas = _unpack_jax_results_to_arrays(m, [], [])
        if s1 > s0:
            for k in ("g", "T", "s2n", "snr_flux_err", "flux", "T_psf_reconv", "R11", "R22", "mcal_flags"):
                meas[k][v_idx] = res_all[k][s0:s1]
        while len(recs[pkey]) <= ti_pos:
            recs[pkey].append({})
        recs[pkey][ti_pos][an] = _match_measurements_to_truth(
            cat_a, sex["x0"], sex["y0"], meas, flux_auto=sex["flux_auto"]
        )

    stock_queue.clear()
    return time.perf_counter() - t0


def run_tile_parity_regime(
    regime_name: str,
    *,
    n_tiles: int,
    n_stock_tiles: int,
    seed_base: int,
    cluster_pair_fraction: float,
    faint_bg_density: float,
    cirrus_rms: float,
    stray_light_amp: float,
    shear_positions: bool,
    correlated_noise_rho: float = 0.15,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
    n_workers: int = 12,
    scatter_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full same-pixel head-to-head parity on N identical 2048^2 tiles."""
    print(
        f"\n=== EXP 2 ({regime_name}): {n_tiles} tiles (stock CPU on {n_stock_tiles}), "
        f"pair={cluster_pair_fraction}, fbg={faint_bg_density}, cir={cirrus_rms}, str={stray_light_amp}, "
        f"shear_pos={shear_positions}, rho={correlated_noise_rho} ==="
    )
    t0 = time.perf_counter()
    arm_names = ("noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90")

    cfg_optA_fix = SelfContainedConfig(
        detection_mode="option_a", counter_psf_strength=0.60, mit_chromatic_psf=0.0, mit_fixnoise=1.0
    )
    cfg_optA_fus = SelfContainedConfig(
        detection_mode="option_a", counter_psf_strength=0.60, mit_chromatic_psf=0.0, mit_fixnoise=0.5
    )
    cfg_base_fix = SelfContainedConfig(
        detection_mode="baseline", mit_chromatic_psf=0.0, mit_fixnoise=1.0
    )

    recs: dict[str, list[dict[str, dict[str, np.ndarray]]]] = {
        "oracle_optA_fixnoise": [],
        "oracle_optA_fusion": [],
        "oracle_baseline_fixnoise": [],
        "oracle_optA_fixnoise_bkgsub": [],
        "cross_sex_det_oracle_s5_fixnoise": [],
        "shapepipe_v210_jax_fusion": [],
        "shapepipe_v210_jax_fixnoise": [],
        "shapepipe_v210_stock_fusion": [],
        "shapepipe_v210_stock_fixnoise": [],
    }
    timings = {k: 0.0 for k in ("render", "sextractor", "oracle_s2_s5", "sp_jax", "sp_stock")}
    stock_queue: list[dict[str, Any]] = []
    stock_chunk_tiles = 4

    for ti_idx in range(n_tiles):
        sd = seed_base + ti_idx
        tid = f"187.{sd % 1000:03d}"
        cat = sample_multiband_tile(
            tile_id=tid,
            nx=2048,
            ny=2048,
            seed=sd,
            gal_density_arcmin2=22.0,
            star_density_arcmin2=1.8,
            cluster_pair_fraction=cluster_pair_fraction,
            include_faint_bg=(faint_bg_density > 0.0),
            faint_bg_density_arcmin2=faint_bg_density,
            bulge_disc=True,
        )
        cond_base = default_unions_band_conditions(
            tile_id=tid,
            seeing_r=0.68,
            psf_g1_r=0.018 if (ti_idx % 2 == 0) else -0.018,
            psf_g2_r=-0.012 if (ti_idx % 2 == 0) else 0.012,
            cirrus_rms_r_ujy_arcsec2=cirrus_rms,
            stray_light_amp_ujy_arcsec2=stray_light_amp,
            use_chromatic_psf=False,
        )
        cond = MultibandTileConditions(
            tile_id=cond_base.tile_id,
            bands=cond_base.bands,
            pixel_scale=cond_base.pixel_scale,
            zenith_deg=cond_base.zenith_deg,
            parallactic_rad=cond_base.parallactic_rad,
            correlated_noise_rho=correlated_noise_rho,
            cirrus_rms_r_ujy_arcsec2=cirrus_rms,
            stray_light_amp_ujy_arcsec2=stray_light_amp,
            use_chromatic_psf=False,
        )
        arms = make_multiband_paired_arms(
            cat, dg=SHEAR_STEP, include_g2=False, include_rot90=True, shear_positions=shear_positions
        )

        # Render all 6 arms
        ta = time.perf_counter()
        rendered = {an: _render_r_only_tile(arms[an], cond, arm_name=an) for an in arm_names}
        timings["render"] += time.perf_counter() - ta

        # Batched SExtractor 2.25.0 across all 6 arms in ONE SIF call!
        tb = time.perf_counter()
        sex_arms = run_real_sextractor_v210_batch(
            {an: (rendered[an].images["r"], rendered[an].weights["r"]) for an in arm_names},
            sif_path=sif_path,
            sp_dir=sp_dir,
        )
        timings["sextractor"] += time.perf_counter() - tb

        t_rec: dict[str, dict[str, dict[str, np.ndarray]]] = {
            k: {} for k in recs if not k.startswith("shapepipe_v210_stock_")
        }
        run_stock_here = ti_idx < n_stock_tiles

        for an in arm_names:
            cat_a = arms[an]
            ti = rendered[an]
            sex = sex_arms[an]
            img_sub_sex = (ti.images["r"] - sex["bkg"]).astype(np.float64)

            # Oracle pipelines
            tc = time.perf_counter()
            det_optA = run_stage2_detection(ti, cfg=cfg_optA_fix)
            t_rec["oracle_optA_fixnoise"][an] = _run_oracle_s2_s5_matched(
                cat_a, ti, cond, sd, cfg_optA_fix, det_override=det_optA, subtract_bkg_for_s5=False
            )
            t_rec["oracle_optA_fusion"][an] = _run_oracle_s2_s5_matched(
                cat_a, ti, cond, sd, cfg_optA_fus, det_override=det_optA, subtract_bkg_for_s5=False
            )
            t_rec["oracle_optA_fixnoise_bkgsub"][an] = _run_oracle_s2_s5_matched(
                cat_a, ti, cond, sd, cfg_optA_fix, det_override=det_optA, subtract_bkg_for_s5=True
            )
            t_rec["oracle_baseline_fixnoise"][an] = _run_oracle_s2_s5_matched(
                cat_a, ti, cond, sd, cfg_base_fix, subtract_bkg_for_s5=False
            )
            ti_sex_sub = MultibandTileImage(
                tile_id=ti.tile_id, bands=ti.bands, pixel_scale=ti.pixel_scale,
                images={"r": img_sub_sex.astype(np.float32)}, weights=ti.weights, sky_rms=ti.sky_rms,
                psf_stamps=ti.psf_stamps, psf_T_arcsec2=ti.psf_T_arcsec2, psf_g=ti.psf_g,
                zeropoints=ti.zeropoints, background_mode=ti.background_mode, arm_name=an, metadata=ti.metadata,
            )
            t_rec["cross_sex_det_oracle_s5_fixnoise"][an] = _run_oracle_s2_s5_matched(
                cat_a, ti_sex_sub, cond, sd, cfg_optA_fix, det_override=_sex_to_stage2(sex, tid), subtract_bkg_for_s5=False
            )
            timings["oracle_s2_s5"] += time.perf_counter() - tc

            # Real ShapePipe v2.1.0-rc.2 GPU JaxEngine (fusion & fixnoise)
            td = time.perf_counter()
            sp_jx_fus = run_sp_jax_on_det(
                img_sub_sex, ti.weights["r"], sex["seg"], ti.psf_stamps["r"],
                sex["x0"], sex["y0"], sex["number"],
                metacal_noise="fusion", dilate_neighbour=SP_DILATE_NEIGHBOUR, tile_seed=sd, sp_dir=sp_dir,
            )
            t_rec["shapepipe_v210_jax_fusion"][an] = _match_measurements_to_truth(
                cat_a, sex["x0"], sex["y0"], sp_jx_fus, flux_auto=sex["flux_auto"]
            )
            sp_jx_fix = run_sp_jax_on_det(
                img_sub_sex, ti.weights["r"], sex["seg"], ti.psf_stamps["r"],
                sex["x0"], sex["y0"], sex["number"],
                metacal_noise="fixnoise", dilate_neighbour=SP_DILATE_NEIGHBOUR, tile_seed=sd, sp_dir=sp_dir,
            )
            t_rec["shapepipe_v210_jax_fixnoise"][an] = _match_measurements_to_truth(
                cat_a, sex["x0"], sex["y0"], sp_jx_fix, flux_auto=sex["flux_auto"]
            )
            timings["sp_jax"] += time.perf_counter() - td

            # Queue stamps for batched real SIF stock CPU ngmix
            if run_stock_here:
                psf_s = _pad_psf_to_size(ti.psf_stamps["r"], SP_STAMP_SIZE)
                gals, whts, segs, offsets, has_fp = _extract_sp_stamps(
                    img_sub_sex, ti.weights["r"], sex["seg"], sex["x0"], sex["y0"], sex["number"],
                    stamp_size=SP_STAMP_SIZE,
                )
                seeds = np.array(
                    [_sp_position_seed(float(sex["x0"][i]), float(sex["y0"][i]), sd) for i in range(len(sex["number"]))],
                    dtype=np.int64,
                )
                v_idx = np.flatnonzero(has_fp & (np.sum(whts > 0, axis=(1, 2)) > 20))
                stock_queue.append({
                    "ti_pos": ti_idx,
                    "arm": an,
                    "cat_a": cat_a,
                    "sex": {k: v for k, v in sex.items() if k not in ("bkg", "seg")},
                    "gals": gals.astype(np.float32),
                    "whts": whts.astype(np.float32),
                    "segs": segs,
                    "offsets": offsets,
                    "seeds": seeds,
                    "psf_s": psf_s,
                    "valid_idx": v_idx,
                })

        for k, v in t_rec.items():
            recs[k].append(v)

        if run_stock_here and (((ti_idx + 1) % stock_chunk_tiles == 0) or (ti_idx + 1 == n_stock_tiles)):
            dt_st = _flush_stock_queue(
                stock_queue, recs, n_workers=n_workers, sif_path=sif_path, sp_dir=sp_dir
            )
            timings["sp_stock"] += dt_st
            print(f"  [{regime_name}] flushed SIF stock batch through tile {ti_idx + 1}/{n_stock_tiles} ({dt_st:.1f}s)")

        if (ti_idx + 1) % max(1, n_tiles // 5) == 0 or ti_idx == 0 or (ti_idx + 1) == n_tiles:
            print(f"  [{regime_name}] tile {ti_idx + 1}/{n_tiles} done ({time.perf_counter() - t0:.1f}s)")

    summaries = {}
    for pname, rlist in recs.items():
        if not rlist:
            continue
        summaries[pname] = {
            "all_wl": compute_m_summary(rlist),
            "close_r_lt_1p5": compute_m_summary(rlist, extra_fn=lambda d: d["r_near_arcsec"] < 1.5),
            "non_close_r_ge_1p5": compute_m_summary(rlist, extra_fn=lambda d: d["r_near_arcsec"] >= 1.5),
            "isolated_r_ge_3p0": compute_m_summary(rlist, extra_fn=lambda d: d["r_near_arcsec"] >= 3.0),
            "bright_iso_r22p5_3arcsec": compute_m_summary(
                rlist, extra_fn=lambda d: (d["mag_true_r"] < 22.5) & (d["r_near_arcsec"] >= 3.0)
            ),
            "faint_compact_r23p5_hlr0p25": compute_m_summary(
                rlist, extra_fn=lambda d: (d["mag_true_r"] >= 23.5) & (d["hlr_true"] < 0.25)
            ),
            "bright_s2n_gt_20": compute_m_summary(rlist, extra_fn=lambda d: d["s2n_hat"] > 20.0),
        }
        s = summaries[pname]["all_wl"]
        sc = summaries[pname]["close_r_lt_1p5"]
        si = summaries[pname]["isolated_r_ge_3p0"]
        print(
            f"  {pname:34s}: N_wl={s['n_wl']:5d} | m_full={s['m_full_e3']:+6.1f}±{s['m_full_err_e3'] or 0:4.1f} "
            f"| m_rg={s['m_rg_only_e3']:+6.1f} | m_fix={s['m_fixed_e3']:+6.1f}±{s['m_fixed_err_e3'] or 0:4.1f} "
            f"| close={sc['m_fixed_e3']} iso={si['m_fixed_e3']} | med_Trat={s['med_T_ratio']:.2f} q90={s['q90_T_ratio']:.2f}"
        )

    per_obj = {
        "oracle_optA_fix_vs_sp_jax_fix": compute_per_object_comparison(
            recs["oracle_optA_fixnoise"], recs["shapepipe_v210_jax_fixnoise"]
        ),
        "oracle_optA_fix_vs_sp_jax_fix_bright_iso": compute_per_object_comparison(
            recs["oracle_optA_fixnoise"],
            recs["shapepipe_v210_jax_fixnoise"],
            extra_fn=lambda d: (d["mag_true_r"] < 22.5) & (d["r_near_arcsec"] >= 3.0),
        ),
        "oracle_optA_fus_vs_sp_jax_fus": compute_per_object_comparison(
            recs["oracle_optA_fusion"], recs["shapepipe_v210_jax_fusion"]
        ),
        "oracle_optA_bkgsub_vs_sp_jax_fix": compute_per_object_comparison(
            recs["oracle_optA_fixnoise_bkgsub"], recs["shapepipe_v210_jax_fixnoise"]
        ),
        "cross_sex_oracle_s5_vs_sp_jax_fix": compute_per_object_comparison(
            recs["cross_sex_det_oracle_s5_fixnoise"], recs["shapepipe_v210_jax_fixnoise"]
        ),
        "cross_sex_oracle_s5_vs_sp_jax_fix_bright_iso": compute_per_object_comparison(
            recs["cross_sex_det_oracle_s5_fixnoise"],
            recs["shapepipe_v210_jax_fixnoise"],
            extra_fn=lambda d: (d["mag_true_r"] < 22.5) & (d["r_near_arcsec"] >= 3.0),
        ),
    }
    if recs["shapepipe_v210_stock_fusion"]:
        ns = len(recs["shapepipe_v210_stock_fusion"])
        per_obj["sp_jax_fus_vs_sp_stock_fus"] = compute_per_object_comparison(
            recs["shapepipe_v210_jax_fusion"][:ns], recs["shapepipe_v210_stock_fusion"]
        )
        per_obj["sp_jax_fix_vs_sp_stock_fix"] = compute_per_object_comparison(
            recs["shapepipe_v210_jax_fixnoise"][:ns], recs["shapepipe_v210_stock_fixnoise"]
        )
        per_obj["oracle_optA_fix_vs_sp_stock_fix"] = compute_per_object_comparison(
            recs["oracle_optA_fixnoise"][:ns], recs["shapepipe_v210_stock_fixnoise"]
        )
        summaries["stock_subset_matched_tiles"] = {
            "n_tiles": ns,
            "oracle_optA_fixnoise": compute_m_summary(recs["oracle_optA_fixnoise"][:ns]),
            "oracle_optA_fixnoise_bkgsub": compute_m_summary(recs["oracle_optA_fixnoise_bkgsub"][:ns]),
            "shapepipe_v210_jax_fixnoise": compute_m_summary(recs["shapepipe_v210_jax_fixnoise"][:ns]),
            "shapepipe_v210_stock_fixnoise": compute_m_summary(recs["shapepipe_v210_stock_fixnoise"]),
            "shapepipe_v210_jax_fusion": compute_m_summary(recs["shapepipe_v210_jax_fusion"][:ns]),
            "shapepipe_v210_stock_fusion": compute_m_summary(recs["shapepipe_v210_stock_fusion"]),
        }

    if scatter_dir is not None:
        _dump_scatter_npz(
            scatter_dir / f"scatter_{regime_name}_oracle_vs_spjax.npz",
            recs["oracle_optA_fixnoise"],
            recs["shapepipe_v210_jax_fixnoise"],
        )
        _dump_scatter_npz(
            scatter_dir / f"scatter_{regime_name}_crosssex_vs_spjax.npz",
            recs["cross_sex_det_oracle_s5_fixnoise"],
            recs["shapepipe_v210_jax_fixnoise"],
        )
        if recs["shapepipe_v210_stock_fixnoise"]:
            ns = len(recs["shapepipe_v210_stock_fixnoise"])
            _dump_scatter_npz(
                scatter_dir / f"scatter_{regime_name}_spjax_vs_spstock.npz",
                recs["shapepipe_v210_jax_fixnoise"][:ns],
                recs["shapepipe_v210_stock_fixnoise"],
            )

    r_near_all = np.concatenate([
        r["noshear"]["r_near_arcsec"][_wl_mask(r["noshear"], "noshear")]
        for r in recs["shapepipe_v210_jax_fixnoise"]
    ])
    return {
        "regime": regime_name,
        "config": {
            "n_tiles": n_tiles,
            "n_stock_tiles": n_stock_tiles,
            "cluster_pair_fraction": cluster_pair_fraction,
            "faint_bg_density": faint_bg_density,
            "cirrus_rms": cirrus_rms,
            "stray_light_amp": stray_light_amp,
            "shear_positions": shear_positions,
            "correlated_noise_rho": correlated_noise_rho,
            "frac_wl_r_near_lt_1p5": round(float(np.mean(r_near_all < 1.5)), 4),
            "frac_wl_r_near_lt_3p0": round(float(np.mean(r_near_all < 3.0)), 4),
        },
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
        "wall_total_sec": round(time.perf_counter() - t0, 2),
        "pipelines": summaries,
        "per_object": per_obj,
    }


# ---------------------------------------------------------------------------
# Experiment 3: 17-Rung CRN Causal Waterfall from Pillar 4 (-129e-3) to UNIONS (-20e-3)
# ---------------------------------------------------------------------------


def run_crn_waterfall(
    n_tiles: int = 24,
    *,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
) -> dict[str, Any]:
    """Run CRN-locked 17-rung ablation waterfall isolating every contributor to m = -129e-3."""
    print(f"\n=== EXP 3: 17-Rung CRN Causal Waterfall ({n_tiles} tiles) ===")
    t0 = time.perf_counter()
    arm_names = ("noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90")

    rungs = [
        ("R0_pillar4_default_fusion",    "Pillar 4 default (cir/str, pair=0.22, fbg=90, pos=F, fusion, no S5 bkg)", 0.22, 90.0, 0.06, 0.14, False, 0.15, "oracle_fus"),
        ("R0b_pillar4_default_fixnoise", "Pillar 4 default (cir/str, pair=0.22, fbg=90, pos=F, fixnoise, no S5 bkg)", 0.22, 90.0, 0.06, 0.14, False, 0.15, "oracle_fix"),
        ("R1_add_s5_bkgsub_fixnoise",    "+ Stage-5 SEP bkg subtraction (identical dirty sky, fixnoise)",            0.22, 90.0, 0.06, 0.14, False, 0.15, "oracle_fix_bkg"),
        ("R1b_add_s5_bkgsub_fusion",     "+ Stage-5 SEP bkg subtraction (identical dirty sky, fusion)",              0.22, 90.0, 0.06, 0.14, False, 0.15, "oracle_fus_bkg"),
        ("R2_clean_sky_posF",            "Clean sky (cir=0, str=0), pair=0.22, fbg=90, pos=False, oracle fixnoise", 0.22, 90.0, 0.00, 0.00, False, 0.15, "oracle_fix"),
        ("R2b_clean_sky_posF_sp_v210",   "Clean sky (cir=0, str=0), pair=0.22, fbg=90, pos=False, ShapePipe v2.1.0",0.22, 90.0, 0.00, 0.00, False, 0.15, "sp_jax_fix"),
        ("R3_co_sheared_posT",           "+ Co-sheared positions (shear_positions=True), pair=0.22, fbg=90, oracle",0.22, 90.0, 0.00, 0.00, True,  0.15, "oracle_fix"),
        ("R3b_co_sheared_posT_sp_v210",  "+ Co-sheared positions (shear_positions=True), pair=0.22, fbg=90, SP v2.1",0.22, 90.0, 0.00, 0.00, True,  0.15, "sp_jax_fix"),
        ("R4_unions_density_pair0",      "+ UNIONS crowding (pair=0.0 -> ~7.5% r<1.5\"), fbg=90, pos=True",          0.00, 90.0, 0.00, 0.00, True,  0.15, "oracle_fix"),
        ("R5_no_faint_bg",               "+ Faint BG off (fbg=0), pair=0.0, pos=True, oracle fixnoise",              0.00,  0.0, 0.00, 0.00, True,  0.15, "oracle_fix"),
        ("R5b_white_noise_fusion",       "+ White sky noise (rho=0.0), oracle fusion",                               0.00,  0.0, 0.00, 0.00, True,  0.00, "oracle_fus"),
        ("R5c_corr_noise_fusion",        "Correlated sky noise (rho=0.15), oracle fusion (clean UNIONS sky)",        0.00,  0.0, 0.00, 0.00, True,  0.15, "oracle_fus"),
        ("R6_real_sex_oracle_s5",        "+ Real SExtractor 2.25.0 + oracle Stage 5 (UNIONS clean, pos=True)",       0.00,  0.0, 0.00, 0.00, True,  0.15, "sex_oracle_fix"),
        ("R7_real_sp_v210_fixnoise",     "+ Real ShapePipe v2.1.0-rc.2 JaxEngine fixnoise (UNIONS clean, pos=True)", 0.00,  0.0, 0.00, 0.00, True,  0.15, "sp_jax_fix"),
        ("R7b_real_sp_v210_fusion",      "+ Real ShapePipe v2.1.0-rc.2 JaxEngine fusion (UNIONS clean, pos=True)",   0.00,  0.0, 0.00, 0.00, True,  0.15, "sp_jax_fus"),
        ("R7c_real_sp_v210_white_fus",   "+ Real ShapePipe v2.1.0-rc.2 JaxEngine fusion (white sky noise rho=0)",    0.00,  0.0, 0.00, 0.00, True,  0.00, "sp_jax_fus"),
        ("R7d_real_sp_v210_fbg90_fus",   "+ Real ShapePipe v2.1.0-rc.2 JaxEngine fusion (UNIONS + fbg=90, pos=True)",0.00, 90.0, 0.00, 0.00, True,  0.15, "sp_jax_fus"),
    ]

    cfg_fix = SelfContainedConfig(
        detection_mode="option_a", counter_psf_strength=0.60, mit_chromatic_psf=0.0, mit_fixnoise=1.0
    )
    cfg_fus = SelfContainedConfig(
        detection_mode="option_a", counter_psf_strength=0.60, mit_chromatic_psf=0.0, mit_fixnoise=0.5
    )

    rung_recs: dict[str, list[dict[str, dict[str, np.ndarray]]]] = {r[0]: [] for r in rungs}

    for ti_idx in range(n_tiles):
        sd = 8000 + ti_idx
        tid = f"187.{sd % 1000:03d}"
        scene_cache: dict[tuple, tuple[dict, dict, MultibandTileConditions]] = {}
        sex_cache: dict[tuple, dict] = {}
        det_cache: dict[tuple, dict] = {}

        for rkey, _lbl, pair_f, fbg, cir, str_a, spos, rho, mkind in rungs:
            skey = (pair_f, fbg, cir, str_a, spos, rho)
            if skey not in scene_cache:
                cat = sample_multiband_tile(
                    tile_id=tid, nx=2048, ny=2048, seed=sd,
                    gal_density_arcmin2=22.0, star_density_arcmin2=1.8,
                    cluster_pair_fraction=pair_f, include_faint_bg=(fbg > 0), faint_bg_density_arcmin2=fbg,
                    bulge_disc=True,
                )
                cb = default_unions_band_conditions(
                    tile_id=tid, seeing_r=0.68,
                    psf_g1_r=0.018 if (ti_idx % 2 == 0) else -0.018,
                    psf_g2_r=-0.012 if (ti_idx % 2 == 0) else 0.012,
                    cirrus_rms_r_ujy_arcsec2=cir, stray_light_amp_ujy_arcsec2=str_a,
                    use_chromatic_psf=False,
                )
                cond = MultibandTileConditions(
                    tile_id=cb.tile_id, bands=cb.bands, pixel_scale=cb.pixel_scale,
                    correlated_noise_rho=rho, cirrus_rms_r_ujy_arcsec2=cir,
                    stray_light_amp_ujy_arcsec2=str_a, use_chromatic_psf=False,
                )
                arms = make_multiband_paired_arms(
                    cat, dg=SHEAR_STEP, include_g2=False, include_rot90=True, shear_positions=spos
                )
                rendered = {an: _render_r_only_tile(arms[an], cond, arm_name=an) for an in arm_names}
                scene_cache[skey] = (arms, rendered, cond)

            arms, rendered, cond = scene_cache[skey]
            need_sex = mkind not in ("oracle_fix", "oracle_fus", "oracle_fix_bkg", "oracle_fus_bkg")
            if need_sex and skey not in sex_cache:
                sex_cache[skey] = run_real_sextractor_v210_batch(
                    {an: (rendered[an].images["r"], rendered[an].weights["r"]) for an in arm_names},
                    sif_path=sif_path,
                    sp_dir=sp_dir,
                )

            rec = {}
            for an in arm_names:
                ti = rendered[an]
                cat_a = arms[an]
                if not need_sex:
                    dkey = (skey, an)
                    if dkey not in det_cache:
                        det_cache[dkey] = run_stage2_detection(ti, cfg=cfg_fix)
                    cfg_u = cfg_fix if "fix" in mkind else cfg_fus
                    rec[an] = _run_oracle_s2_s5_matched(
                        cat_a, ti, cond, sd, cfg_u, det_override=det_cache[dkey],
                        subtract_bkg_for_s5=mkind.endswith("_bkg"),
                    )
                else:
                    sex = sex_cache[skey][an]
                    img_sub = (ti.images["r"] - sex["bkg"]).astype(np.float64)
                    if mkind == "sex_oracle_fix":
                        ti_s = MultibandTileImage(
                            tile_id=ti.tile_id, bands=ti.bands, pixel_scale=ti.pixel_scale,
                            images={"r": img_sub.astype(np.float32)}, weights=ti.weights, sky_rms=ti.sky_rms,
                            psf_stamps=ti.psf_stamps, psf_T_arcsec2=ti.psf_T_arcsec2, psf_g=ti.psf_g,
                            zeropoints=ti.zeropoints, background_mode=ti.background_mode, arm_name=an, metadata=ti.metadata,
                        )
                        rec[an] = _run_oracle_s2_s5_matched(
                            cat_a, ti_s, cond, sd, cfg_fix, det_override=_sex_to_stage2(sex, tid), subtract_bkg_for_s5=False
                        )
                    else:
                        mn = "fusion" if mkind == "sp_jax_fus" else "fixnoise"
                        sp_m = run_sp_jax_on_det(
                            img_sub, ti.weights["r"], sex["seg"], ti.psf_stamps["r"],
                            sex["x0"], sex["y0"], sex["number"],
                            metacal_noise=mn, dilate_neighbour=SP_DILATE_NEIGHBOUR, tile_seed=sd, sp_dir=sp_dir,
                        )
                        rec[an] = _match_measurements_to_truth(cat_a, sex["x0"], sex["y0"], sp_m, flux_auto=sex["flux_auto"])
            rung_recs[rkey].append(rec)

        if (ti_idx + 1) % max(1, n_tiles // 4) == 0 or ti_idx == 0 or (ti_idx + 1) == n_tiles:
            print(f"  [waterfall] tile {ti_idx + 1}/{n_tiles} done ({time.perf_counter() - t0:.1f}s)")

    out_rungs = {}
    for rkey, lbl, *_ in rungs:
        s_all = compute_m_summary(rung_recs[rkey])
        s_iso = compute_m_summary(rung_recs[rkey], extra_fn=lambda d: d["r_near_arcsec"] >= 3.0)
        s_clo = compute_m_summary(rung_recs[rkey], extra_fn=lambda d: d["r_near_arcsec"] < 1.5)
        s_fc = compute_m_summary(
            rung_recs[rkey], extra_fn=lambda d: (d["mag_true_r"] >= 23.5) & (d["hlr_true"] < 0.25)
        )
        s_bi = compute_m_summary(
            rung_recs[rkey], extra_fn=lambda d: (d["mag_true_r"] < 22.5) & (d["r_near_arcsec"] >= 3.0)
        )
        out_rungs[rkey] = {
            "label": lbl,
            "all_wl": s_all,
            "isolated_r_ge_3p0": s_iso,
            "close_r_lt_1p5": s_clo,
            "faint_compact_r23p5_hlr0p25": s_fc,
            "bright_iso_r22p5_3arcsec": s_bi,
        }
        print(
            f"  {rkey:30s} | N={s_all['n_wl']:5d} | m_full={s_all['m_full_e3']:+6.1f}±{s_all['m_full_err_e3'] or 0:4.1f} "
            f"| m_rg={s_all['m_rg_only_e3']:+6.1f} | m_fix={s_all['m_fixed_e3']:+6.1f}±{s_all['m_fixed_err_e3'] or 0:4.1f} "
            f"| iso={s_iso['m_fixed_e3']} close={s_clo['m_fixed_e3']} | q90_Trat={s_all['q90_T_ratio']:.2f}"
        )

    return {"n_tiles": n_tiles, "wall_total_sec": round(time.perf_counter() - t0, 2), "rungs": out_rungs}


# ---------------------------------------------------------------------------
# Experiment 4: Stage 3 Tractor 6-Band Sky-Subtraction Verification
# ---------------------------------------------------------------------------


def run_tractor_bkg_check(n_tiles: int = 4) -> dict[str, Any]:
    """Verify Stage 3 Tractor 6-band flux bias under clean, dirty-raw, and dirty+SEP-bkg-sub."""
    print(f"\n=== EXP 4: Stage 3 Tractor 6-Band Sky-Subtraction Check ({n_tiles} tiles) ===")
    t0 = time.perf_counter()
    cfg_raw = SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.60, mit_tractor_sky=0.0)
    cfg_sky = SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.60, mit_tractor_sky=1.0)

    modes = [
        ("clean_sky_raw", 0.0, 0.0, False, cfg_raw),
        ("dirty_sky_raw_mit0", 0.06, 0.14, False, cfg_raw),
        ("dirty_sky_raw_mit1", 0.06, 0.14, False, cfg_sky),
        ("dirty_sky_bkgsub_mit0", 0.06, 0.14, True, cfg_raw),
    ]
    ratios: dict[str, dict[str, list[np.ndarray]]] = {
        m[0]: {b: [] for b in UNIONS_BANDS} for m in modes
    }
    ratios_iso: dict[str, dict[str, list[np.ndarray]]] = {
        m[0]: {b: [] for b in UNIONS_BANDS} for m in modes
    }
    skysig_r: dict[str, list[np.ndarray]] = {m[0]: [] for m in modes}

    for ti_idx in range(n_tiles):
        sd = 9200 + ti_idx
        tid = f"187.{sd % 1000:03d}"
        cat = sample_multiband_tile(
            tile_id=tid, nx=2048, ny=2048, seed=sd,
            gal_density_arcmin2=22.0, star_density_arcmin2=1.8,
            cluster_pair_fraction=0.22, include_faint_bg=True, faint_bg_density_arcmin2=90.0,
            bulge_disc=True,
        )
        rendered_cache: dict[tuple[float, float], MultibandTileImage] = {}
        det_cache: dict[tuple[float, float], Stage2Detection] = {}
        keep_t = ~cat.is_faint_bg
        idx_t = np.flatnonzero(keep_t)
        xy_t = np.column_stack([cat.x_px[idx_t], cat.y_px[idx_t]]) * cat.pixel_scale
        f_true_all = cat.fluxes_ujy(dereddened=True)[idx_t]
        r_near_t = cat.r_near_arcsec[idx_t]
        is_gal_t = cat.truth["object_type"][idx_t] == 0

        for mname, cir, str_a, do_sub, cfg in modes:
            ck = (cir, str_a)
            if ck not in rendered_cache:
                cb = default_unions_band_conditions(
                    tile_id=tid, seeing_r=0.68, cirrus_rms_r_ujy_arcsec2=cir,
                    stray_light_amp_ujy_arcsec2=str_a, use_chromatic_psf=False,
                )
                cond = MultibandTileConditions(
                    tile_id=cb.tile_id, bands=cb.bands, pixel_scale=cb.pixel_scale,
                    correlated_noise_rho=0.15, cirrus_rms_r_ujy_arcsec2=cir,
                    stray_light_amp_ujy_arcsec2=str_a, use_chromatic_psf=False,
                )
                rendered_cache[ck] = render_multiband_tile(cat, cond, arm_name="noshear")
                det_cache[ck] = run_stage2_detection(rendered_cache[ck], cfg=cfg_raw)

            ti = _subtract_sep_bkg(rendered_cache[ck], all_bands=True) if do_sub else rendered_cache[ck]
            det = det_cache[ck]
            tr = run_stage3_tractor(ti, det, cfg=cfg)

            xy_d = np.column_stack([det.x0, det.y0]) * cat.pixel_scale
            dists, d_idx = cKDTree(xy_d).query(xy_t, k=1, distance_upper_bound=0.5)
            ok_m = np.isfinite(dists) & (d_idx < len(det.x0)) & is_gal_t
            ti_sel = np.flatnonzero(ok_m)
            di_sel = d_idx[ti_sel]
            iso_sel = r_near_t[ti_sel] >= 3.0
            skysig_r[mname].append(tr.skysig[di_sel, 2])
            for ib, b in enumerate(UNIONS_BANDS):
                ft = f_true_all[ti_sel, ib]
                fm = tr.flux[di_sel, ib]
                ok_f = tr.ok[di_sel, ib] & np.isfinite(fm) & (ft > 0.1)
                if np.any(ok_f):
                    ratios[mname][b].append(fm[ok_f] / ft[ok_f])
                ok_iso = ok_f & iso_sel
                if np.any(ok_iso):
                    ratios_iso[mname][b].append(fm[ok_iso] / ft[ok_iso])

    out: dict[str, Any] = {"n_tiles": n_tiles, "wall_total_sec": round(time.perf_counter() - t0, 2), "modes": {}}
    for mname, *_ in modes:
        band_med_all = {b: round(float(np.nanmedian(np.concatenate(ratios[mname][b]))), 4) for b in UNIONS_BANDS}
        band_med_iso = {b: round(float(np.nanmedian(np.concatenate(ratios_iso[mname][b]))), 4) for b in UNIONS_BANDS}
        ss = np.concatenate(skysig_r[mname])
        out["modes"][mname] = {
            "med_flux_ratio_all": band_med_all,
            "med_flux_ratio_iso_r_ge_3": band_med_iso,
            "med_skysig_r": round(float(np.nanmedian(ss)), 3),
            "frac_skysig_r_gt_2": round(float(np.mean(ss > 2.0)), 4),
        }
        print(
            f"  {mname:24s} | iso flux/true r={band_med_iso['r']:.3f} "
            f"(u={band_med_iso['u']:.2f}, g={band_med_iso['g']:.2f}, i={band_med_iso['i']:.2f}, z={band_med_iso['z']:.2f}) "
            f"| med skysig_r={out['modes'][mname]['med_skysig_r']:.2f}"
        )
    return out


# ---------------------------------------------------------------------------
# Experiment 5: Real-Sky UNIONS Tile 187.257 Matched-PSF Balrog Parity
# ---------------------------------------------------------------------------


def run_real_balrog_parity(
    *,
    real_tile_dir: Path = DEFAULT_REAL_TILE_DIR,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
    n_workers: int = 12,
) -> dict[str, Any]:
    """Compare shapepipe_oracle vs real ShapePipe v2.1.0-rc.2 on real UNIONS 187.257 Balrog patches."""
    if not real_tile_dir.exists():
        return {"skipped": f"{real_tile_dir} not found"}
    print("\n=== EXP 5: Real-Sky UNIONS 187.257 Matched-PSF Balrog Parity (4 patches) ===")
    t0 = time.perf_counter()
    patches = [(2000, 2000, 5001), (2000, 5000, 5002), (5000, 2000, 5003), (5000, 5000, 5004)]
    arm_names = ("noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90")
    cfg_or = SelfContainedConfig(
        detection_mode="option_a", counter_psf_strength=0.60, mit_chromatic_psf=0.0, mit_fixnoise=1.0
    )

    recs: dict[str, list[dict[str, dict[str, np.ndarray]]]] = {
        "oracle_optA_fixnoise": [],
        "oracle_optA_fixnoise_bkgsub": [],
        "shapepipe_v210_jax_fusion": [],
        "shapepipe_v210_jax_fixnoise": [],
        "shapepipe_v210_stock_fusion": [],
        "shapepipe_v210_stock_fixnoise": [],
    }
    stock_queue: list[dict[str, Any]] = []

    for p_idx, (x0, y0, sd) in enumerate(patches):
        rb = load_real_unions_6band_patch(real_tile_dir, "187.257", x0=x0, y0=y0, size=2048)
        rb.metadata["correlated_noise_rho"] = 0.15
        cat = sample_multiband_tile(
            tile_id="187.257", nx=2048, ny=2048, seed=sd,
            gal_density_arcmin2=14.0, star_density_arcmin2=1.0,
            cluster_pair_fraction=0.0, include_faint_bg=False, bulge_disc=True,
        )
        arms = make_multiband_paired_arms(
            cat, dg=SHEAR_STEP, include_g2=False, include_rot90=True, shear_positions=False
        )
        rendered = {
            an: inject_real_sky_balrog_6band(
                arms[an], rb, arm_name=an, use_chromatic_psf=False, psf_mismatch_dT_over_T=0.0
            )
            for an in arm_names
        }
        sex_arms = run_real_sextractor_v210_batch(
            {an: (rendered[an].images["r"], rendered[an].weights["r"]) for an in arm_names},
            sif_path=sif_path,
            sp_dir=sp_dir,
        )
        t_rec: dict[str, dict[str, dict[str, np.ndarray]]] = {
            k: {} for k in recs if not k.startswith("shapepipe_v210_stock_")
        }
        for an in arm_names:
            ti = rendered[an]
            sex = sex_arms[an]
            det_or = run_stage2_detection(ti, cfg=cfg_or)
            t_rec["oracle_optA_fixnoise"][an] = _run_oracle_s2_s5_matched(
                arms[an], ti, None, sd, cfg_or, det_override=det_or, subtract_bkg_for_s5=False
            )
            t_rec["oracle_optA_fixnoise_bkgsub"][an] = _run_oracle_s2_s5_matched(
                arms[an], ti, None, sd, cfg_or, det_override=det_or, subtract_bkg_for_s5=True
            )
            img_sub = (ti.images["r"] - sex["bkg"]).astype(np.float64)
            for key_j, mn in (("shapepipe_v210_jax_fusion", "fusion"), ("shapepipe_v210_jax_fixnoise", "fixnoise")):
                spm = run_sp_jax_on_det(
                    img_sub, ti.weights["r"], sex["seg"], ti.psf_stamps["r"],
                    sex["x0"], sex["y0"], sex["number"],
                    metacal_noise=mn, dilate_neighbour=SP_DILATE_NEIGHBOUR, tile_seed=sd, sp_dir=sp_dir,
                )
                t_rec[key_j][an] = _match_measurements_to_truth(
                    arms[an], sex["x0"], sex["y0"], spm, flux_auto=sex["flux_auto"]
                )
            if p_idx < 1:
                psf_s = _pad_psf_to_size(ti.psf_stamps["r"], SP_STAMP_SIZE)
                gals, whts, segs, offsets, has_fp = _extract_sp_stamps(
                    img_sub, ti.weights["r"], sex["seg"], sex["x0"], sex["y0"], sex["number"],
                    stamp_size=SP_STAMP_SIZE,
                )
                seeds = np.array(
                    [_sp_position_seed(float(sex["x0"][i]), float(sex["y0"][i]), sd) for i in range(len(sex["number"]))],
                    dtype=np.int64,
                )
                v_idx = np.flatnonzero(has_fp & (np.sum(whts > 0, axis=(1, 2)) > 20))
                stock_queue.append({
                    "ti_pos": p_idx,
                    "arm": an,
                    "cat_a": arms[an],
                    "sex": {k: v for k, v in sex.items() if k not in ("bkg", "seg")},
                    "gals": gals.astype(np.float32),
                    "whts": whts.astype(np.float32),
                    "segs": segs,
                    "offsets": offsets,
                    "seeds": seeds,
                    "psf_s": psf_s,
                    "valid_idx": v_idx,
                })
        for k, v in t_rec.items():
            recs[k].append(v)
        print(f"  [real 187.257] patch {p_idx + 1}/{len(patches)} ({x0},{y0}) done ({time.perf_counter() - t0:.1f}s)")

    if stock_queue:
        dt_st = _flush_stock_queue(stock_queue, recs, n_workers=n_workers, sif_path=sif_path, sp_dir=sp_dir)
        print(f"  [real 187.257] SIF stock CPU ngmix finished 1 patch in {dt_st:.1f}s")

    out = {
        "wall_total_sec": round(time.perf_counter() - t0, 2),
        "pipelines": {k: compute_m_summary(v) for k, v in recs.items() if v},
        "per_object_oracle_vs_sp_jax_fix": compute_per_object_comparison(
            recs["oracle_optA_fixnoise"], recs["shapepipe_v210_jax_fixnoise"]
        ),
        "per_object_oracle_bkgsub_vs_sp_jax_fix": compute_per_object_comparison(
            recs["oracle_optA_fixnoise_bkgsub"], recs["shapepipe_v210_jax_fixnoise"]
        ),
        "per_object_sp_jax_vs_sp_stock_fix": compute_per_object_comparison(
            recs["shapepipe_v210_jax_fixnoise"][:1], recs["shapepipe_v210_stock_fixnoise"]
        ),
    }
    for k, s in out["pipelines"].items():
        print(
            f"  {k:32s}: N_wl={s['n_wl']:4d} | m_full={s['m_full_e3']}±{s['m_full_err_e3']} "
            f"| m_fix={s['m_fixed_e3']}±{s['m_fixed_err_e3']}"
        )
    return out


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Head-to-head parity: narcissus.observe.shapepipe_oracle vs ShapePipe v2.1.0-rc.2"
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "stamp_parity", "tile_parity", "waterfall", "tractor_check", "real_balrog", "all"),
        default="all",
    )
    parser.add_argument("--n-tiles", type=int, default=32, help="Tiles per regime in tile_parity (32x2=64 -> >25k WL)")
    parser.add_argument("--n-stock-tiles", type=int, default=12, help="Tiles run through real SIF stock CPU ngmix per regime")
    parser.add_argument("--n-waterfall-tiles", type=int, default=24, help="Tiles for the 17-rung CRN waterfall")
    parser.add_argument("--n-tractor-tiles", type=int, default=4, help="6-band tiles for Stage 3 Tractor bkg check")
    parser.add_argument("--n-stamps", type=int, default=200, help="Stamps for single-stamp parity")
    parser.add_argument("--n-workers", type=int, default=12, help="CPU workers inside SIF stock ngmix")
    parser.add_argument("--sif", type=Path, default=DEFAULT_SIF)
    parser.add_argument("--sp-dir", type=Path, default=DEFAULT_SP_DIR)
    parser.add_argument("--scatter-dir", type=Path, default=None, help="Optional dir outside git repo for plot scatter npz")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    results: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {}
    results["meta"] = {
        "narcissus_oracle_ref": "eff7c24",
        "shapepipe_ref": "v2.1.0-rc.2 (0bb1c1ca)",
        "sextractor_sif": str(args.sif),
        "jax_devices": [str(d) for d in jax.devices()],
        "shear_step": SHEAR_STEP,
        "pixel_scale": PIXEL_SCALE,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.mode == "smoke":
        results["smoke_stamp"] = run_stamp_parity(
            n_stamps=32, n_workers=min(args.n_workers, 8), sif_path=args.sif, sp_dir=args.sp_dir
        )
        results["smoke_tile_pillar4"] = run_tile_parity_regime(
            "smoke_pillar4",
            n_tiles=2,
            n_stock_tiles=1,
            seed_base=7000,
            cluster_pair_fraction=0.22,
            faint_bg_density=90.0,
            cirrus_rms=0.06,
            stray_light_amp=0.14,
            shear_positions=False,
            sif_path=args.sif,
            sp_dir=args.sp_dir,
            n_workers=args.n_workers,
        )
        _save_json(args.out, results)
        return

    if args.mode in ("stamp_parity", "all"):
        results["stamp_parity"] = run_stamp_parity(
            n_stamps=args.n_stamps,
            n_workers=args.n_workers,
            sif_path=args.sif,
            sp_dir=args.sp_dir,
            scatter_dir=args.scatter_dir,
        )
        _save_json(args.out, results)

    if args.mode in ("tractor_check", "all"):
        results["tractor_bkg_check"] = run_tractor_bkg_check(n_tiles=args.n_tractor_tiles)
        _save_json(args.out, results)

    if args.mode in ("waterfall", "all"):
        results["crn_waterfall"] = run_crn_waterfall(
            n_tiles=args.n_waterfall_tiles, sif_path=args.sif, sp_dir=args.sp_dir
        )
        _save_json(args.out, results)

    if args.mode in ("tile_parity", "all"):
        results["tile_parity_pillar4_scene"] = run_tile_parity_regime(
            "pillar4_default_scene",
            n_tiles=args.n_tiles,
            n_stock_tiles=args.n_stock_tiles,
            seed_base=7100,
            cluster_pair_fraction=0.22,
            faint_bg_density=90.0,
            cirrus_rms=0.06,
            stray_light_amp=0.14,
            shear_positions=False,
            correlated_noise_rho=0.15,
            sif_path=args.sif,
            sp_dir=args.sp_dir,
            n_workers=args.n_workers,
            scatter_dir=args.scatter_dir,
        )
        _save_json(args.out, results)

        results["tile_parity_unions_scene"] = run_tile_parity_regime(
            "unions_clean_coherent_scene",
            n_tiles=args.n_tiles,
            n_stock_tiles=args.n_stock_tiles,
            seed_base=7500,
            cluster_pair_fraction=0.0,
            faint_bg_density=0.0,
            cirrus_rms=0.0,
            stray_light_amp=0.0,
            shear_positions=True,
            correlated_noise_rho=0.15,
            sif_path=args.sif,
            sp_dir=args.sp_dir,
            n_workers=args.n_workers,
            scatter_dir=args.scatter_dir,
        )
        _save_json(args.out, results)

    if args.mode in ("real_balrog", "all"):
        results["real_balrog_187_257"] = run_real_balrog_parity(
            sif_path=args.sif, sp_dir=args.sp_dir, n_workers=args.n_workers
        )
        _save_json(args.out, results)

    print(f"\nSaved complete parity results -> {args.out}")


if __name__ == "__main__":
    main()
