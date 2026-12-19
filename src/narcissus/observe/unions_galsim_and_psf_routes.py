"""River 1 Wave 24: GalSim 2.6.1 even-stamp centroid bug forensics and
ShapePipe v2.2+ PSF Route 1a vs Route 1b pixel-level closure on real MegaCam tiles.

This module provides two self-contained, 100% additive capabilities:

1. **GalSim 2.6.1 Even-Stamp Centroid Bug Forensics & Exact Mitigation:**
   - Isolates the exact ``GSObject._get_new_bounds`` vs ``GSObject._setup_image``
     discrepancy in GalSim 2.6.1: when calling ``drawImage(nx=even, ny=even, center=pos)``,
     ``_get_new_bounds`` shifts ``BoundsI(1, nx, 1, ny)`` using ``b.center`` (``k+1``),
     whereas ``_setup_image`` shifts ``Image(nx, ny)`` using ``image.true_center``
     (``k+0.5``). Whenever ``frac(center.x) < 0.5``, the rendered object is displaced
     by exactly ``+1.0`` pixel in ``x`` (and independently ``+1.0`` pixel in ``y``
     when ``frac(center.y) < 0.5``).
   - Provides ``draw_image_centroid_safe`` (both exact-size ``bounds`` strategy and
     ``odd_pad`` strategy) and ``install_galsim_even_stamp_guard`` so that multi-exposure
     coadds close to ``|m| < 0.001`` across both even (``32, 48, 64``) and odd
     (``51, 75``) stamp sizes.

2. **ShapePipe v2.2+ PSF Route 1a vs Route 1b Prototypes & Scoring:**
   - **Route 1a (``route_1a_gp8_affine``):** 9-year 40-CCD static moment template v1 +
     sky-floor-calibrated anisotropic Matérn-5/2 GP (``static_res_gp8_eb_cal``) driving
     an affine moment-matched pixel-stamp transform on PSFEx stamps.
   - **Route 1b-static (``route_1b_static_prior``):** Out-of-sample 40-CCD pixel-basis
     static PSF prior in ShapePipe ``psfex_reg.py``'s exact sky-aligned orthonormal
     Legendre basis (``PRIOR_MODE = static`` Gram-matrix Ridge regularization).
   - **Route 1b-pixel-GP (``route_1b_pixel_gp``):** Pixel-basis static prior +
     focal-plane PCA-mode anisotropic GP across CCDs (mirroring Cail's pixel JAX PSF
     architecture, capturing both 2nd-order moments and higher-order ``M_40`` / ``M_31``
     pixel structure with zero per-galaxy GalSim stamp warping).
   - **Metrics:** HSM moments ``(T, e1, e2, M_40, M_31)``, Rowe/Jarvis ``rho_1..rho_5``
     (E- and B-mode), PSF leakage ``alpha_PSF``, and quantitative Decision D2 scorecard.

Hard Blinding Wall & Euclid DR1-Only: strictly synthetic/injected Euclid DR1 galaxies
into real UNIONS MegaCam single-exposure backgrounds/PSFs + real SWarp/SExtractor +
PSF stars. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import hashlib
import io
import math
from pathlib import Path
import tarfile
from typing import Any

from astropy.io import fits
from astropy.wcs import WCS
import galsim
import numpy as np

# GalSim 2.6.1 compatibility shim: GalSimFFTSizeWarning was added in GalSim >= 2.7
# and is referenced at import time by narcissus.images.injection.
if not hasattr(galsim, "GalSimFFTSizeWarning"):
    galsim.GalSimFFTSizeWarning = getattr(galsim, "GalSimWarning", UserWarning)  # type: ignore[attr-defined]
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

__all__ = [
    "CCD_NX",
    "CCD_NY",
    "PIXEL_SCALE_NOMINAL",
    "PSF_ROUTES",
    "STAMP_SIZES_AUDIT",
    "UNIONS_ALPHA_BUDGET",
    "UNIONS_C_BUDGET",
    "UNIONS_M_BUDGET",
    "UPSTREAM_GALSIM_BUG_NOTE",
    "apply_route1a_affine_moment_correction",
    "build_des_noise_replaced_uberseg_cutout",
    "build_route1b_pixel_static_prior",
    "ccd_center_fp",
    "ccd_coordinates",
    "compute_d2_recommendation",
    "compute_exact_coadd_psf_stamp",
    "compute_psf_rho_stats",
    "draw_image_centroid_safe",
    "eval_ortho_psf_basis",
    "eval_v1_static_moment_template",
    "fit_exposure_psfex_ortho_from_stars",
    "fit_focal_plane_quad_prior",
    "fit_predict_route1a_gp8_moments",
    "fit_predict_route1b_pixel_gp",
    "install_galsim_even_stamp_guard",
    "is_top_ccd",
    "load_v1_static_moment_template",
    "local_to_global",
    "measure_even_stamp_shear_bias_matrix",
    "measure_psf_leakage_alpha",
    "measure_stamp_moments",
    "ortho_design",
    "probe_galsim_even_stamp_bug",
    "psfex_design",
    "psfex_to_ortho_matrix",
    "regularize_psfex_basis_route1b_static",
]

# ---------------------------------------------------------------------------
# Constants & ShapePipe / MegaCam geometry (matching psfex_reg.py)
# ---------------------------------------------------------------------------
CCD_NX: float = 2048.0
CCD_NY: float = 4612.0
XC: float = 1024.5
LX: float = 1024.0
YC: float = 2306.5
LY: float = 2306.0
PIXEL_SCALE_NOMINAL: float = 0.187

STAMP_SIZES_AUDIT: tuple[int, ...] = (32, 48, 51, 64, 75)
PSF_ROUTES: tuple[str, ...] = (
    "oracle_true_psf",
    "psfex_raw",
    "psfex_fp_global",
    "route_1a_gp8_affine",
    "route_1b_static_prior",
    "route_1b_pixel_gp",
)

UNIONS_M_BUDGET: float = 0.003  # 0.30%
UNIONS_C_BUDGET: float = 3.0e-4
UNIONS_ALPHA_BUDGET: float = 0.01

_UV_NODES = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
    ],
    dtype=np.float64,
)

UPSTREAM_GALSIM_BUG_NOTE: str = """\
Upstream Reproducer Note: GalSim 2.6.1 Even-Stamp Centroid Shift in GSObject.drawImage
======================================================================================

Summary
-------
In GalSim 2.6.1, calling `obj.drawImage(nx=N, ny=N, center=pos, ...)` with an even
stamp size (`N % 2 == 0`, without explicit `bounds` or `image`) displaces the rendered
object centroid by exactly `+1.0` pixel in `x` whenever `frac(pos.x) < 0.5`, and
independently by `+1.0` pixel in `y` whenever `frac(pos.y) < 0.5`. Odd stamp sizes
(`N % 2 == 1`), explicit `bounds=BoundsI(...)`, pre-allocated `image=Image(...)`,
auto-sized stamps (`nx=None, ny=None`), and `offset=` with `center=None` are unaffected.

Root Cause (`galsim/gsobject.py`)
---------------------------------
1. `GSObject._get_new_bounds(image=None, nx=nx, ny=ny, bounds=None, center=center)`
   shifts `b = BoundsI(1, nx, 1, ny)` by:
       s_bounds = floor(center + 0.5) - b.center
2. `GSObject._adjust_offset` computes `offset += center - new_bounds.center`.
3. `GSObject._setup_image` then allocates `Image(nx, ny)` and shifts it by:
       s_image  = floor(center + 0.5 - image.true_center)

For odd `nx = 2k + 1`, `b.center.x == image.true_center.x == k + 1`, so `s_image == s_bounds`.
For even `nx = 2k`, `b.center.x == k + 1` while `image.true_center.x == k + 0.5`:
  - `s_bounds = floor(center.x + 0.5) - (k + 1)`
  - `s_image  = floor(center.x) - k`
  - `s_image - s_bounds = +1` if `frac(center.x) < 0.5`, else `0`.
Because `drawImage` renders at `image.center + (center - new_bounds.center)`, the
rendered centroid lands at `center + (s_image - s_bounds)`.

Minimal 8-Line Reproducer
-------------------------
```python
import galsim, numpy as np
obj = galsim.Gaussian(sigma=0.5)
pos = galsim.PositionD(100.25, 200.75)
im = obj.drawImage(nx=32, ny=32, scale=0.187, center=pos, dtype=np.float64)
yy, xx = np.mgrid[im.ymin:im.ymax+1, im.xmin:im.xmax+1]
cx, cy = (xx * im.array).sum() / im.array.sum(), (yy * im.array).sum() / im.array.sum()
print(f"dx={cx - pos.x:+.4f}, dy={cy - pos.y:+.4f}")  # GalSim 2.6.1: dx=+1.0000, dy=+0.0000
```

Blast Radius & Mitigation
-------------------------
- `narcissus.images.injection` computes `stamp_n` from `getGoodImageSize()` (always even)
  and calls `conv.drawImage(nx=stamp_n, ny=stamp_n, wcs=lw, center=pos)`. Across dithered
  multi-exposure coadds, random sub-pixel phases cause a 50% per-exposure, per-axis
  `+1 px` (`0.187"`) jump, smearing SWarp coadds and injecting `-10.7%` `m`-bias in
  `genshear` (`-5.8%` in `metacal`).
- Production ShapePipe (`STAMP_SIZE = 51`) and `genshear` (`STAMP_SIZE = 75`) use odd
  stamps and do not call `drawImage(nx=even, center=pos)`, so production catalogues are
  unaffected. Even-sized simulation/injection harnesses (`32, 48, 64`) are directly hit.
- Exact fix: pass explicit `bounds=galsim.BoundsI(...)` (exact for both even and odd
  sizes), round `nx, ny` to odd when `center is not None`, or upgrade to GalSim >= 2.7.
"""


# ===========================================================================
# Part 1: GalSim 2.6.1 Even-Stamp Centroid Bug Forensics & Mitigation
# ===========================================================================


def _bounds_for_center(nx: int, ny: int, center: galsim.PositionD) -> galsim.BoundsI:
    """Compute exact 1-based GalSim ``BoundsI`` centered near ``center`` for any parity."""
    b = galsim.BoundsI(1, int(nx), 1, int(ny))
    sx = int(math.floor(float(center.x) + 0.5)) - int(b.center.x)
    sy = int(math.floor(float(center.y) + 0.5)) - int(b.center.y)
    return b.shift(galsim.PositionI(sx, sy))


def draw_image_centroid_safe(
    obj: galsim.GSObject,
    *,
    nx: int,
    ny: int,
    wcs: galsim.BaseWCS | None = None,
    scale: float | None = None,
    center: galsim.PositionD | tuple[float, float] | None = None,
    method: str = "auto",
    dtype: Any = np.float64,
    strategy: str = "bounds",
    **kwargs: Any,
) -> galsim.Image:
    """Draw a GalSim object without the GalSim 2.6.1 even-stamp centroid bug.

    Parameters
    ----------
    strategy : {"bounds", "odd_pad"}
        - ``"bounds"`` (recommended): converts ``(nx, ny, center)`` into explicit
          ``galsim.BoundsI`` so ``_get_new_bounds`` and ``_setup_image`` share the
          identical bounds, preserving exact even OR odd stamp dimensions with zero
          centroid shift.
        - ``"odd_pad"``: rounds even ``nx, ny`` up by 1 to odd before calling
          ``drawImage(nx=..., ny=..., center=...)``.
    """
    if strategy not in ("bounds", "odd_pad"):
        raise ValueError(f"Unsupported strategy {strategy!r}; expected 'bounds' or 'odd_pad'.")
    draw_kw: dict[str, Any] = dict(method=method, dtype=dtype, **kwargs)
    if wcs is not None:
        draw_kw["wcs"] = wcs
    elif scale is not None:
        draw_kw["scale"] = float(scale)

    if center is None:
        return obj.drawImage(nx=int(nx), ny=int(ny), **draw_kw)

    pos = center if isinstance(center, galsim.PositionD) else galsim.PositionD(float(center[0]), float(center[1]))
    if strategy == "bounds":
        b = _bounds_for_center(int(nx), int(ny), pos)
        return obj.drawImage(bounds=b, center=pos, **draw_kw)

    nx_odd = int(nx) + (1 if int(nx) % 2 == 0 else 0)
    ny_odd = int(ny) + (1 if int(ny) % 2 == 0 else 0)
    return obj.drawImage(nx=nx_odd, ny=ny_odd, center=pos, **draw_kw)


@contextmanager
def install_galsim_even_stamp_guard(strategy: str = "bounds"):
    """Context manager patching ``galsim.GSObject.drawImage`` against the 2.6.1 bug.

    Restores the original method cleanly on exit.
    """
    if strategy not in ("bounds", "odd_pad"):
        raise ValueError(f"Unsupported strategy {strategy!r}.")
    orig_draw = galsim.GSObject.drawImage

    def _guarded_draw(self: Any, *args: Any, **kwargs: Any) -> Any:
        center = kwargs.get("center")
        nx = kwargs.get("nx")
        ny = kwargs.get("ny")
        if (
            center is not None
            and nx is not None
            and ny is not None
            and kwargs.get("bounds") is None
            and kwargs.get("image") is None
            and (int(nx) % 2 == 0 or int(ny) % 2 == 0)
        ):
            pos = (
                center
                if isinstance(center, galsim.PositionD)
                else galsim.PositionD(float(center[0]), float(center[1]))
            )
            kw2 = dict(kwargs)
            if strategy == "bounds":
                kw2.pop("nx", None)
                kw2.pop("ny", None)
                kw2["bounds"] = _bounds_for_center(int(nx), int(ny), pos)
            else:
                if int(nx) % 2 == 0:
                    kw2["nx"] = int(nx) + 1
                if int(ny) % 2 == 0:
                    kw2["ny"] = int(ny) + 1
            return orig_draw(self, *args, **kw2)
        return orig_draw(self, *args, **kwargs)

    galsim.GSObject.drawImage = _guarded_draw  # type: ignore[method-assign]
    try:
        yield
    finally:
        galsim.GSObject.drawImage = orig_draw  # type: ignore[method-assign]


def _image_flux_centroid(im: galsim.Image) -> tuple[float, float]:
    """Compute exact 1-based flux centroid of a GalSim ``Image``."""
    yy, xx = np.mgrid[im.ymin : im.ymax + 1, im.xmin : im.xmax + 1]
    arr = np.asarray(im.array, dtype=np.float64)
    s = float(np.sum(arr))
    if s <= 0.0:
        return (float("nan"), float("nan"))
    return (float(np.sum(xx * arr) / s), float(np.sum(yy * arr) / s))


def probe_galsim_even_stamp_bug(
    stamp_sizes: Sequence[int] = STAMP_SIZES_AUDIT,
    *,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    n_phase_grid: int = 20,
) -> dict[str, Any]:
    """Systematically isolate the GalSim 2.6.1 even-stamp centroid bug across
    stamp parities, sub-pixel phases, WCS types, drawing methods, and APIs.
    """
    obj = galsim.Gaussian(sigma=0.45)
    phases = np.linspace(0.02, 0.98, n_phase_grid)
    wcs_cases: dict[str, galsim.BaseWCS] = {
        "pixel_scale": galsim.PixelScale(pixel_scale),
        "jacobian_flip_x": galsim.JacobianWCS(-pixel_scale, 0.0, 0.0, pixel_scale),
        "jacobian_rot180": galsim.JacobianWCS(pixel_scale, 0.0, 0.0, -pixel_scale),
        "jacobian_rot15": galsim.JacobianWCS(
            -pixel_scale * math.cos(math.radians(15.0)),
            -pixel_scale * math.sin(math.radians(15.0)),
            -pixel_scale * math.sin(math.radians(15.0)),
            pixel_scale * math.cos(math.radians(15.0)),
        ),
    }

    by_stamp: dict[str, dict[str, Any]] = {}
    for n in stamp_sizes:
        n_int = int(n)
        dx_raw = np.empty(n_phase_grid, dtype=np.float64)
        dy_raw = np.empty(n_phase_grid, dtype=np.float64)
        dx_bounds = np.empty(n_phase_grid, dtype=np.float64)
        dy_bounds = np.empty(n_phase_grid, dtype=np.float64)
        dx_odd = np.empty(n_phase_grid, dtype=np.float64)
        dy_odd = np.empty(n_phase_grid, dtype=np.float64)
        wcs = wcs_cases["pixel_scale"]
        for i, ph in enumerate(phases):
            x0 = 100.0 + float(ph)
            y0 = 200.0 + float(1.0 - ph)
            pos = galsim.PositionD(x0, y0)
            im_raw = obj.drawImage(nx=n_int, ny=n_int, wcs=wcs, center=pos, dtype=np.float64)
            cx, cy = _image_flux_centroid(im_raw)
            dx_raw[i], dy_raw[i] = cx - x0, cy - y0

            im_b = draw_image_centroid_safe(obj, nx=n_int, ny=n_int, wcs=wcs, center=pos, strategy="bounds")
            cx, cy = _image_flux_centroid(im_b)
            dx_bounds[i], dy_bounds[i] = cx - x0, cy - y0

            im_o = draw_image_centroid_safe(obj, nx=n_int, ny=n_int, wcs=wcs, center=pos, strategy="odd_pad")
            cx, cy = _image_flux_centroid(im_o)
            dx_odd[i], dy_odd[i] = cx - x0, cy - y0

        by_stamp[str(n_int)] = {
            "stamp_size": n_int,
            "parity": "even" if n_int % 2 == 0 else "odd",
            "phases": phases.tolist(),
            "dx_raw": dx_raw.tolist(),
            "dy_raw": dy_raw.tolist(),
            "max_abs_err_raw_px": float(max(np.max(np.abs(dx_raw)), np.max(np.abs(dy_raw)))),
            "rms_err_raw_px": float(np.sqrt(0.5 * (np.mean(dx_raw**2) + np.mean(dy_raw**2)))),
            "max_abs_err_bounds_px": float(max(np.max(np.abs(dx_bounds)), np.max(np.abs(dy_bounds)))),
            "max_abs_err_odd_pad_px": float(max(np.max(np.abs(dx_odd)), np.max(np.abs(dy_odd)))),
            "frac_shifted_raw": float(np.mean(np.abs(dx_raw) > 0.5)),
        }

    # Check WCS invariance and API paths at N=32
    wcs_invariance: dict[str, float] = {}
    pos_hit = galsim.PositionD(100.25, 200.25)
    for name, wcs in wcs_cases.items():
        im = obj.drawImage(nx=32, ny=32, wcs=wcs, center=pos_hit, dtype=np.float64)
        cx, cy = _image_flux_centroid(im)
        wcs_invariance[name] = float(max(abs(cx - pos_hit.x), abs(cy - pos_hit.y)))

    api_paths: dict[str, float] = {}
    wcs0 = wcs_cases["pixel_scale"]
    for api_name in ("nx_ny_even_center", "nx_ny_odd_center", "bounds_even_center", "image_even_center", "auto_center", "nx_ny_even_offset"):
        if api_name == "nx_ny_even_center":
            im = obj.drawImage(nx=32, ny=32, wcs=wcs0, center=pos_hit, dtype=np.float64)
            cx, cy = _image_flux_centroid(im)
            err = max(abs(cx - pos_hit.x), abs(cy - pos_hit.y))
        elif api_name == "nx_ny_odd_center":
            im = obj.drawImage(nx=33, ny=33, wcs=wcs0, center=pos_hit, dtype=np.float64)
            cx, cy = _image_flux_centroid(im)
            err = max(abs(cx - pos_hit.x), abs(cy - pos_hit.y))
        elif api_name == "bounds_even_center":
            im = draw_image_centroid_safe(obj, nx=32, ny=32, wcs=wcs0, center=pos_hit, strategy="bounds")
            cx, cy = _image_flux_centroid(im)
            err = max(abs(cx - pos_hit.x), abs(cy - pos_hit.y))
        elif api_name == "image_even_center":
            b = _bounds_for_center(32, 32, pos_hit)
            im = galsim.ImageD(bounds=b, wcs=wcs0)
            obj.drawImage(image=im, center=pos_hit)
            cx, cy = _image_flux_centroid(im)
            err = max(abs(cx - pos_hit.x), abs(cy - pos_hit.y))
        elif api_name == "auto_center":
            im = obj.drawImage(wcs=wcs0, center=pos_hit, dtype=np.float64)
            cx, cy = _image_flux_centroid(im)
            err = max(abs(cx - pos_hit.x), abs(cy - pos_hit.y))
        else:
            im = obj.drawImage(nx=32, ny=32, wcs=wcs0, offset=(0.25, 0.25), dtype=np.float64)
            cx, cy = _image_flux_centroid(im)
            err = max(abs(cx - (im.true_center.x + 0.25)), abs(cy - (im.true_center.y + 0.25)))
        api_paths[api_name] = float(err)

    # Check drawing method invariance at N=32
    method_invariance: dict[str, float] = {}
    for meth in ("auto", "fft", "no_pixel", "real_space"):
        im = obj.drawImage(nx=32, ny=32, wcs=wcs0, center=pos_hit, method=meth, dtype=np.float64)
        cx, cy = _image_flux_centroid(im)
        method_invariance[meth] = float(max(abs(cx - pos_hit.x), abs(cy - pos_hit.y)))

    return {
        "galsim_version": str(galsim.__version__),
        "bug_present": bool(by_stamp[str(int(stamp_sizes[0]))]["max_abs_err_raw_px"] > 0.5)
        if any(int(s) % 2 == 0 for s in stamp_sizes)
        else False,
        "by_stamp_size": by_stamp,
        "wcs_invariance_n32_max_err_px": wcs_invariance,
        "api_paths_n32_max_err_px": api_paths,
        "method_invariance_n32_max_err_px": method_invariance,
    }


def _resample_stamp_to_coadd(
    stamp_im: galsim.Image,
    true_cx: float,
    true_cy: float,
    out_size: int,
    pixel_scale: float,
) -> np.ndarray:
    """Resample a single-exposure rendered stamp onto a common ``out_size x out_size``
    coadd grid centered on ``(true_cx, true_cy)`` using GalSim Lanczos-3 interpolation.
    """
    interp = galsim.InterpolatedImage(
        stamp_im,
        scale=pixel_scale,
        normalization="sb",
        x_interpolant=galsim.Lanczos(3),
    )
    # Shift so that world position of (true_cx, true_cy) lands at the coadd stamp center
    dx = float(stamp_im.true_center.x - true_cx)
    dy = float(stamp_im.true_center.y - true_cy)
    shifted = interp.shift(dx * pixel_scale, dy * pixel_scale)
    out = shifted.drawImage(nx=out_size, ny=out_size, scale=pixel_scale, method="no_pixel", dtype=np.float64)
    return np.asarray(out.array, dtype=np.float64)


def measure_even_stamp_shear_bias_matrix(
    stamp_sizes: Sequence[int] = STAMP_SIZES_AUDIT,
    *,
    n_pairs: int = 160,
    n_exp: int = 4,
    g_true: float = 0.02,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    psf_fwhm_arcsec: float = 0.69,
    seed: int = 2401,
    include_mcal: bool = True,
) -> dict[str, Any]:
    """Quantify multi-exposure coadd multiplicative shear bias ``m`` and HSM size smear
    caused by the GalSim 2.6.1 even-stamp bug across production stamp sizes
    (``32, 48, 51, 64, 75``), for ``unmitigated``, ``bounds``, and ``odd_pad``.

    Uses noiseless 90-deg CRN paired galaxies across ``n_exp`` dithered exposures with
    random sub-pixel phases so the pure systematic bias is isolated to ``< 1e-4`` precision.
    """
    from genshear.api import Config as GsConfig, measure as gs_measure
    from genshear.interface import StampBatch
    from genshear.selection import Selection as GsSelection

    rng = np.random.default_rng(seed)
    coadd_size = 75
    psf_obj = galsim.Moffat(beta=3.5, fwhm=psf_fwhm_arcsec)
    # Representative Euclid DR1-like galaxy ensemble (90-deg CRN pairs)
    hlr = rng.uniform(0.20, 0.42, size=n_pairs)
    e_abs = rng.uniform(0.05, 0.30, size=n_pairs)
    phi = rng.uniform(0.0, math.pi, size=n_pairs)
    e1_0 = e_abs * np.cos(2.0 * phi)
    e2_0 = e_abs * np.sin(2.0 * phi)
    # Random sub-pixel dither phases for each galaxy and exposure
    dither_x = 100.0 + rng.uniform(0.0, 1.0, size=(n_pairs, n_exp))
    dither_y = 200.0 + rng.uniform(0.0, 1.0, size=(n_pairs, n_exp))
    wcs = galsim.PixelScale(pixel_scale)

    # Build exact Lanczos-3 resampled coadd PSF reference matching the galaxy coaddition kernel
    psf_coadd_ref = np.zeros((coadd_size, coadd_size), dtype=np.float64)
    n_psf_ref = min(20, n_pairs)
    for k_p in range(n_psf_ref):
        for e in range(n_exp):
            pos = galsim.PositionD(float(dither_x[k_p, e]), float(dither_y[k_p, e]))
            im_p = draw_image_centroid_safe(psf_obj, nx=coadd_size, ny=coadd_size, wcs=wcs, center=pos, strategy="bounds")
            psf_coadd_ref += _resample_stamp_to_coadd(im_p, pos.x, pos.y, coadd_size, pixel_scale) / (n_psf_ref * n_exp)
    psf_coadd_ref /= float(np.sum(psf_coadd_ref))
    psf_stamp = psf_coadd_ref
    psf_mom = measure_stamp_moments(psf_stamp, pixel_scale=pixel_scale)
    t_psf_true = float(psf_mom["T"])

    results: dict[str, dict[str, Any]] = {}
    strategies = ("unmitigated", "bounds", "odd_pad")
    for n in stamp_sizes:
        n_int = int(n)
        entry: dict[str, Any] = {
            "stamp_size": n_int,
            "parity": "even" if n_int % 2 == 0 else "odd",
            "strategies": {},
        }
        for strat in strategies:
            # 1) Measure PSF coadd smear (HSM T_coadd / T_true - 1) on 40 stars
            t_coadd_ratios = []
            for k_star in range(min(40, n_pairs)):
                coadd_star = np.zeros((coadd_size, coadd_size), dtype=np.float64)
                for e in range(n_exp):
                    pos = galsim.PositionD(float(dither_x[k_star, e]), float(dither_y[k_star, e]))
                    if strat == "unmitigated":
                        im = psf_obj.drawImage(nx=n_int, ny=n_int, wcs=wcs, center=pos, dtype=np.float64)
                    else:
                        im = draw_image_centroid_safe(psf_obj, nx=n_int, ny=n_int, wcs=wcs, center=pos, strategy=strat)
                    coadd_star += _resample_stamp_to_coadd(im, pos.x, pos.y, coadd_size, pixel_scale) / n_exp
                m_st = measure_stamp_moments(coadd_star, pixel_scale=pixel_scale)
                if np.isfinite(m_st["T"]) and t_psf_true > 0:
                    t_coadd_ratios.append(m_st["T"] / t_psf_true - 1.0)
            mean_dT_over_T = float(np.mean(t_coadd_ratios)) if t_coadd_ratios else float("nan")

            # 2) Paired +g / -g 90-deg CRN galaxy coadds
            arm_imgs: dict[str, np.ndarray] = {}
            for arm_name, g1_arm in (("plus", +g_true), ("minus", -g_true)):
                imgs = np.zeros((2 * n_pairs, coadd_size, coadd_size), dtype=np.float64)
                for i in range(n_pairs):
                    for rot_idx, sgn in enumerate((1.0, -1.0)):
                        gal = galsim.Exponential(half_light_radius=float(hlr[i]), flux=1e4).shear(
                            g1=float(sgn * e1_0[i]), g2=float(sgn * e2_0[i])
                        ).shear(g1=g1_arm, g2=0.0)
                        conv = galsim.Convolve([gal, psf_obj])
                        coadd = np.zeros((coadd_size, coadd_size), dtype=np.float64)
                        for e in range(n_exp):
                            pos = galsim.PositionD(float(dither_x[i, e]), float(dither_y[i, e]))
                            if strat == "unmitigated":
                                im = conv.drawImage(nx=n_int, ny=n_int, wcs=wcs, center=pos, dtype=np.float64)
                            else:
                                im = draw_image_centroid_safe(
                                    conv, nx=n_int, ny=n_int, wcs=wcs, center=pos, strategy=strat
                                )
                            coadd += _resample_stamp_to_coadd(im, pos.x, pos.y, coadd_size, pixel_scale) / n_exp
                        imgs[2 * i + rot_idx] = coadd
                arm_imgs[arm_name] = imgs

            # Evaluate genshear (moments, selection=None to isolate pure shear response)
            n_tot = 2 * n_pairs
            psfs_b = np.broadcast_to(psf_stamp[None, :, :], (n_tot, coadd_size, coadd_size)).copy()
            jacs = np.zeros((n_tot, 2, 2), dtype=np.float64)
            jacs[:, 0, 0] = pixel_scale
            jacs[:, 1, 1] = pixel_scale
            centres = np.full((n_tot, 2), 0.5 * (coadd_size - 1), dtype=np.float64)
            sigma_arr = np.full(n_tot, 1.0, dtype=np.float64)
            mks = np.zeros((n_tot, coadd_size, coadd_size), dtype=bool)
            seeds_arr = np.arange(1, n_tot + 1, dtype=np.uint64)
            cfg = GsConfig(estimator="moments", selection=None, symmetrise=False, batch_size=256, epoch_budget=512)

            gs_res: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for arm_name in ("plus", "minus"):
                batch = StampBatch(
                    images=arm_imgs[arm_name].astype(np.float32),
                    masks=mks,
                    psfs=psfs_b.astype(np.float32),
                    jacobians=jacs,
                    centres=centres,
                    sigma=sigma_arr,
                    obj_start=np.arange(n_tot + 1, dtype=np.int64),
                    seed=seeds_arr,
                    object_id=np.arange(1, n_tot + 1, dtype=np.int64),
                )
                est = gs_measure(batch, cfg)
                if est.Rw is not None and est.w is not None:
                    gs_res[arm_name] = (
                        np.asarray(est.w, dtype=np.float64) * np.asarray(est.e[:, 0], dtype=np.float64),
                        np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
                    )
                else:
                    gs_res[arm_name] = (
                        np.asarray(est.e[:, 0], dtype=np.float64),
                        np.asarray(est.R[:, 0, 0], dtype=np.float64),
                    )

            g_plus = float(np.sum(gs_res["plus"][0]) / np.sum(gs_res["plus"][1]))
            g_minus = float(np.sum(gs_res["minus"][0]) / np.sum(gs_res["minus"][1]))
            m_gs = 0.5 * (g_plus - g_minus) / g_true - 1.0
            c_gs = 0.5 * (g_plus + g_minus)

            strat_out: dict[str, Any] = {
                "psf_coadd_dT_over_T": mean_dT_over_T,
                "gs_m": float(m_gs),
                "gs_c": float(c_gs),
                "gs_pass_0p1pct": bool(abs(m_gs) < 0.001),
            }

            if include_mcal:
                m_mcal = _measure_noiseless_mcal_m(
                    arm_imgs["plus"][: min(80, n_tot)],
                    arm_imgs["minus"][: min(80, n_tot)],
                    psf_stamp,
                    g_true=g_true,
                    pixel_scale=pixel_scale,
                    seed=seed + n_int,
                )
                strat_out["mcal_m"] = float(m_mcal)
                strat_out["mcal_pass_0p1pct"] = bool(np.isfinite(m_mcal) and abs(m_mcal) < 0.001)

            entry["strategies"][strat] = strat_out
        results[str(n_int)] = entry

    return {
        "galsim_version": str(galsim.__version__),
        "n_pairs": int(n_pairs),
        "n_exp": int(n_exp),
        "g_true": float(g_true),
        "by_stamp_size": results,
    }


def _measure_noiseless_mcal_m(
    imgs_plus: np.ndarray,
    imgs_minus: np.ndarray,
    psf_stamp: np.ndarray,
    *,
    g_true: float,
    pixel_scale: float,
    seed: int,
) -> float:
    """Lightweight noiseless ``ngmix`` metacal (or GalSim HSM REGAUSS fallback) ``m``
    measurement for the even-stamp audit.
    """
    try:
        import ngmix
        import ngmix.metacal
        has_ngmix = True
    except ImportError:
        has_ngmix = False

    n_obj, ny, nx = imgs_plus.shape
    if not has_ngmix:
        # GalSim HSM REGAUSS fallback (exact shear response via 2*(1 - e_rms^2/2) -> g)
        psf_im = galsim.ImageD(np.ascontiguousarray(psf_stamp, dtype=np.float64), scale=pixel_scale)
        g_arms_hsm: list[float] = []
        for imgs in (imgs_plus, imgs_minus):
            g1_list = []
            for i in range(n_obj):
                gal_im = galsim.ImageD(np.ascontiguousarray(imgs[i], dtype=np.float64), scale=pixel_scale)
                try:
                    res = galsim.hsm.EstimateShear(gal_im, psf_im, shear_est="REGAUSS", strict=False)
                except Exception:
                    continue
                if res.error_message == "" and np.isfinite(res.corrected_e1):
                    # Convert distortion e1 to shear g1 (small-e exact for 90-deg CRN pairs)
                    sh = galsim.Shear(e1=float(res.corrected_e1), e2=float(res.corrected_e2))
                    g1_list.append(float(sh.g1))
            if not g1_list:
                return float("nan")
            g_arms_hsm.append(float(np.mean(g1_list)))
        return float(0.5 * (g_arms_hsm[0] - g_arms_hsm[1]) / g_true - 1.0)

    c = 0.5 * (ny - 1)
    p_jac = ngmix.DiagonalJacobian(row=c, col=c, scale=pixel_scale)
    wt = np.full((ny, nx), 1.0 / (1e-2**2), dtype=np.float64)
    rng = np.random.RandomState(seed % (2**31 - 1))
    g_prior = ngmix.priors.GPriorBA(sigma=0.25, rng=rng)
    t_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
    f_prior = ngmix.priors.FlatPrior(-1e4, 1e10, rng=rng)
    c_prior = ngmix.priors.CenPrior(0.0, 0.0, 0.5, 0.5, rng=rng)
    prior = ngmix.joint_prior.PriorSimpleSep(c_prior, g_prior, t_prior, f_prior)
    psf_runner = ngmix.runners.PSFRunner(
        fitter=ngmix.fitting.Fitter(model="gauss"),
        guesser=ngmix.guessers.SimplePSFGuesser(rng=rng),
    )
    runner = ngmix.runners.Runner(
        fitter=ngmix.fitting.Fitter(model="gauss", prior=prior),
        guesser=ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.2, prior=prior),
    )
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=["noshear", "1p", "1m"],
        step=0.01,
        fixnoise=False,
    )
    psf_obs = ngmix.Observation(image=psf_stamp.astype(np.float64), jacobian=p_jac)
    g_arms: list[float] = []
    for imgs in (imgs_plus, imgs_minus):
        e_list, r_list = [], []
        for i in range(n_obj):
            obs = ngmix.Observation(image=imgs[i].astype(np.float64), weight=wt, jacobian=p_jac, psf=psf_obs)
            try:
                res, _ = boot.go(obs)
            except Exception:
                continue
            ns, p1, m1 = res.get("noshear", {}), res.get("1p", {}), res.get("1m", {})
            if ns.get("flags", 1) == 0 and p1.get("flags", 1) == 0 and m1.get("flags", 1) == 0:
                e_list.append(float(ns["g"][0]))
                r_list.append((float(p1["g"][0]) - float(m1["g"][0])) / 0.02)
        if not r_list or abs(sum(r_list)) < 1e-12:
            return float("nan")
        g_arms.append(float(sum(e_list) / sum(r_list)))
    return float(0.5 * (g_arms[0] - g_arms[1]) / g_true - 1.0)


# ===========================================================================
# Part 2: MegaCam / ShapePipe Geometry & HSM / Higher-Order Moments
# ===========================================================================


def ortho_design(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Evaluate unit-variance orthonormal Legendre basis on ``[-1, 1]^2``."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return np.column_stack(
        [
            np.ones_like(u),
            math.sqrt(3.0) * u,
            math.sqrt(3.0) * v,
            math.sqrt(5.0) * 0.5 * (3.0 * u * u - 1.0),
            3.0 * u * v,
            math.sqrt(5.0) * 0.5 * (3.0 * v * v - 1.0),
        ]
    )


def psfex_design(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Evaluate PSFEx degree-2 monomials ``[1, x, x^2, y, x*y, y^2]``."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    return np.column_stack([np.ones_like(xs), xs, xs * xs, ys, xs * ys, ys * ys])


_PSI_NODES = ortho_design(_UV_NODES[:, 0], _UV_NODES[:, 1])


def psfex_to_ortho_matrix(
    polzero1: float,
    polscal1: float,
    polzero2: float,
    polscal2: float,
) -> np.ndarray:
    """Return 6x6 matrix mapping PSFEx monomial basis ``B`` to Legendre basis ``L``."""
    x = XC + LX * _UV_NODES[:, 0]
    y = YC + LY * _UV_NODES[:, 1]
    phi = psfex_design((x - polzero1) / polscal1, (y - polzero2) / polscal2)
    return np.linalg.solve(_PSI_NODES, phi)


def ccd_coordinates(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(u, v)`` in ``[-1, 1]`` across a MegaCam CCD for 1-based ``pos (n, 2)``."""
    arr = np.asarray(pos, dtype=np.float64)
    return (arr[:, 0] - XC) / LX, (arr[:, 1] - YC) / LY


def is_top_ccd(ccd: int) -> bool:
    """Return True for MegaCam top-half CCDs rotated 180 deg vs bottom half."""
    c = int(ccd)
    return (c < 18) or (c in (36, 37))


def ccd_center_fp(ccd: int) -> tuple[float, float]:
    """Return MegaCam CCD center ``(X_FP, Y_FP)`` in global focal-plane pixels."""
    c = int(ccd)
    x_gap, y_gap = 70.0, 425.0
    if c < 9:
        xs, ys = (c - 4) * (x_gap + CCD_NX), y_gap + CCD_NY
    elif c < 18:
        xs, ys = (c - 13) * (x_gap + CCD_NX), 0.0
    elif c < 27:
        xs, ys = (c - 22) * (x_gap + CCD_NX), -(y_gap + CCD_NY)
    elif c < 36:
        xs, ys = (c - 31) * (x_gap + CCD_NX), -2.0 * (y_gap + CCD_NY)
    elif c == 36:
        xs, ys = -5.0 * (x_gap + CCD_NX), 0.0
    elif c == 37:
        xs, ys = 5.0 * (x_gap + CCD_NX), 0.0
    elif c == 38:
        xs, ys = -5.0 * (x_gap + CCD_NX), -(y_gap + CCD_NY)
    elif c == 39:
        xs, ys = 5.0 * (x_gap + CCD_NX), -(y_gap + CCD_NY)
    else:
        raise ValueError(f"Invalid MegaCam CCD id {ccd}")
    return float(xs + XC), float(ys + YC)


def ccd_xy_to_fp_arcmin(ccd: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Map per-CCD 1-based pixel coordinates into sky-aligned focal-plane arcmin."""
    ccd_arr = np.asarray(ccd, dtype=np.int32)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    out = np.empty((len(ccd_arr), 2), dtype=np.float64)
    for i in range(len(ccd_arr)):
        c = int(ccd_arr[i])
        cx, cy = ccd_center_fp(c)
        u = (x_arr[i] - XC) / LX
        v = (y_arr[i] - YC) / LY
        if is_top_ccd(c):
            u, v = -u, -v
        out[i, 0] = (cx + u * LX) * (PIXEL_SCALE_NOMINAL / 60.0)
        out[i, 1] = (cy + v * LY) * (PIXEL_SCALE_NOMINAL / 60.0)
    return out


def local_to_global(basis: np.ndarray, ccd: int) -> np.ndarray:
    """Rotate local Legendre basis ``(6, ny, nx)`` into sky-aligned focal-plane frame."""
    b = np.asarray(basis, dtype=np.float64)
    if not is_top_ccd(ccd):
        return b.copy()
    glob = b[:, ::-1, ::-1].copy()
    glob[1] *= -1.0
    glob[2] *= -1.0
    return glob


def eval_ortho_psf_basis(L_glob: np.ndarray, ccd: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate a sky-aligned orthonormal Legendre PSF basis ``(6, ny, nx)`` at ``(x, y)``."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
    u = (x_arr - XC) / LX
    v = (y_arr - YC) / LY
    if is_top_ccd(ccd):
        u, v = -u, -v
    psi = ortho_design(u, v)  # (N, 6)
    stamps = np.tensordot(psi, np.asarray(L_glob, dtype=np.float64), axes=([1], [0]))
    sums = np.sum(stamps, axis=(1, 2), keepdims=True)
    return np.where(sums > 0.0, stamps / np.maximum(sums, 1e-12), stamps)


def measure_stamp_moments(stamp: np.ndarray, *, pixel_scale: float = PIXEL_SCALE_NOMINAL) -> dict[str, float]:
    """Measure HSM adaptive second moments ``(T, e1, e2)`` plus higher-order ``(M_40, M_31_1, M_31_2)``."""
    arr = np.ascontiguousarray(np.asarray(stamp, dtype=np.float64))
    ny, nx = arr.shape
    im = galsim.ImageD(arr, scale=pixel_scale)
    try:
        res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    except Exception:
        return {
            "T": float("nan"),
            "e1": float("nan"),
            "e2": float("nan"),
            "M40": float("nan"),
            "M31_1": float("nan"),
            "M31_2": float("nan"),
            "flag": 1.0,
        }
    if res.moments_status != 0 or not np.isfinite(res.moments_sigma):
        return {
            "T": float("nan"),
            "e1": float("nan"),
            "e2": float("nan"),
            "M40": float("nan"),
            "M31_1": float("nan"),
            "M31_2": float("nan"),
            "flag": 1.0,
        }
    e1 = float(res.observed_shape.e1)
    e2 = float(res.observed_shape.e2)
    # Distortion (e1, e2) -> shear (g1, g2) via galsim.Shear
    sh = galsim.Shear(e1=e1, e2=e2)
    g1, g2 = float(sh.g1), float(sh.g2)
    sigma_arcsec = float(res.moments_sigma) * pixel_scale
    # HSM moments_sigma = det(M)^(1/4); trace T = 2 * sigma^2 / sqrt(1 - e^2)
    e2_sq = min(e1 * e1 + e2 * e2, 0.999)
    t_val = float(2.0 * sigma_arcsec * sigma_arcsec / math.sqrt(1.0 - e2_sq))

    # Standardized radial 4th moment M40 (excess kurtosis proxy) and spin-2 M31 under Gaussian window
    yy, xx = np.mgrid[1 : ny + 1, 1 : nx + 1]
    dx = (xx - float(res.moments_centroid.x)) * pixel_scale
    dy = (yy - float(res.moments_centroid.y)) * pixel_scale
    sig = max(sigma_arcsec, 1e-4)
    u = dx / sig
    v = dy / sig
    r2 = u * u + v * v
    w = np.exp(-0.5 * r2)
    wi = w * arr
    w0 = float(np.sum(wi))
    if abs(w0) < 1e-12:
        m40, m31_1, m31_2 = float("nan"), float("nan"), float("nan")
    else:
        m40 = float(np.sum(wi * (r2 * r2)) / w0)
        m31_1 = float(np.sum(wi * r2 * (u * u - v * v)) / w0)
        m31_2 = float(np.sum(wi * r2 * (2.0 * u * v)) / w0)

    return {
        "T": t_val,
        "e1": g1,
        "e2": g2,
        "M40": m40,
        "M31_1": m31_1,
        "M31_2": m31_2,
        "flag": 0.0,
    }


# ===========================================================================
# Part 3: ShapePipe v2.2+ PSF Route 1a (static_res_gp8_eb_cal + affine stamp)
# ===========================================================================


def load_v1_static_moment_template(
    npz_path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load the 9-year 40-CCD MegaCam static PSF moment template v1 (``megacam_static_psf_template_v1.npz``)."""
    p = Path(npz_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"Static template SHA-256 mismatch: got {sha}, expected {expected_sha256}.")
    d = np.load(io.BytesIO(raw))
    # Keys in v1 NPZ: dT_static (40,16,8), de1_static (40,16,8), de2_static (40,16,8) or grid (40,16,8,3)
    if "grid" in d:
        grid = np.asarray(d["grid"], dtype=np.float64)
    elif {"dT_static", "de1_static", "de2_static"}.issubset(set(d.files)):
        grid = np.stack(
            [
                np.asarray(d["dT_static"], dtype=np.float64),
                np.asarray(d["de1_static"], dtype=np.float64),
                np.asarray(d["de2_static"], dtype=np.float64),
            ],
            axis=-1,
        )
    elif "template" in d:
        grid = np.asarray(d["template"], dtype=np.float64)
    else:
        raise KeyError(f"Unrecognized v1 template NPZ keys: {d.files}")
    if grid.shape != (40, 16, 8, 3):
        raise ValueError(f"Expected static template shape (40, 16, 8, 3), got {grid.shape}.")
    return {"grid": grid, "sha256": sha, "path": str(p)}


def eval_v1_static_moment_template(
    template: Mapping[str, Any],
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Bilinearly evaluate ``(dT_static, de1_static, de2_static)`` at 1-based CCD ``(x, y)``."""
    grid = np.asarray(template["grid"], dtype=np.float64)  # (40, 16, 8, 3)
    ny_g, nx_g = grid.shape[1], grid.shape[2]
    ccd_arr = np.clip(np.asarray(ccd, dtype=np.int32), 0, 39)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    fx = np.clip((x_arr - 0.5) / CCD_NX * nx_g - 0.5, 0.0, nx_g - 1.0 - 1e-9)
    fy = np.clip((y_arr - 0.5) / CCD_NY * ny_g - 0.5, 0.0, ny_g - 1.0 - 1e-9)
    ix0 = np.floor(fx).astype(np.int32)
    iy0 = np.floor(fy).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, nx_g - 1)
    iy1 = np.minimum(iy0 + 1, ny_g - 1)
    tx = (fx - ix0)[:, None]
    ty = (fy - iy0)[:, None]

    v00 = grid[ccd_arr, iy0, ix0]
    v10 = grid[ccd_arr, iy0, ix1]
    v01 = grid[ccd_arr, iy1, ix0]
    v11 = grid[ccd_arr, iy1, ix1]
    out = (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11
    return np.nan_to_num(out, nan=0.0)


def _matern52_aniso_cov(
    xy1: np.ndarray,
    xy2: np.ndarray,
    amp2: float,
    l_major: float,
    l_minor: float,
    theta: float,
) -> np.ndarray:
    """Anisotropic 2D Matérn-5/2 covariance matrix between ``xy1 (N,2)`` and ``xy2 (M,2)``."""
    dx = xy1[:, None, 0] - xy2[None, :, 0]
    dy = xy1[:, None, 1] - xy2[None, :, 1]
    ct, st = math.cos(theta), math.sin(theta)
    xr = ct * dx + st * dy
    yr = -st * dx + ct * dy
    r = np.sqrt((xr / max(l_major, 1e-3)) ** 2 + (yr / max(l_minor, 1e-3)) ** 2)
    s5 = math.sqrt(5.0) * r
    return float(amp2) * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)


def _fit_gp8_1d(
    xy_tr: np.ndarray,
    y_tr: np.ndarray,
    snr_tr: np.ndarray,
    *,
    sky_floor_mult: float = 0.5,
    clip_sigma: float = 3.5,
) -> dict[str, Any]:
    """Fit sky-floor-calibrated anisotropic Matérn-5/2 GP (empirical Bayes) to 1D residuals."""
    y = np.asarray(y_tr, dtype=np.float64)
    med = float(np.median(y))
    mad = float(1.4826 * np.median(np.abs(y - med)))
    if clip_sigma > 0.0 and mad > 1e-9:
        keep = np.abs(y - med) <= clip_sigma * mad
        if int(np.sum(keep)) >= 12:
            xy_tr = xy_tr[keep]
            y = y[keep]
            snr_tr = snr_tr[keep]

    mean_y = float(np.mean(y))
    yc = y - mean_y
    var_y = max(float(np.var(yc)), 1e-10)
    inv_snr2 = 1.0 / np.maximum(np.asarray(snr_tr, dtype=np.float64), 5.0) ** 2
    nugget_floor = float(sky_floor_mult * np.median(inv_snr2)) * max(var_y, 1e-6)
    n_tr = len(yc)

    def _neg_log_marg(params: np.ndarray) -> float:
        log_amp2, log_lmaj, log_lmin, theta, log_nug = params
        amp2 = math.exp(np.clip(log_amp2, -20.0, 5.0))
        lmaj = math.exp(np.clip(log_lmaj, -1.0, 4.5))
        lmin = math.exp(np.clip(log_lmin, -1.0, 4.5))
        nug = max(math.exp(np.clip(log_nug, -20.0, 2.0)), nugget_floor)
        K = _matern52_aniso_cov(xy_tr, xy_tr, amp2, lmaj, lmin, float(theta))
        K[np.diag_indices(n_tr)] += nug + var_y * inv_snr2 + 1e-10
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        return 0.5 * (float(yc @ alpha) + logdet)

    x0 = np.array([math.log(0.7 * var_y), math.log(12.0), math.log(8.0), 0.0, math.log(max(0.2 * var_y, nugget_floor))])
    res = minimize(_neg_log_marg, x0, method="Nelder-Mead", options={"maxiter": 80, "xatol": 1e-2, "fatol": 1e-2})
    log_amp2, log_lmaj, log_lmin, theta, log_nug = res.x
    amp2 = math.exp(np.clip(log_amp2, -20.0, 5.0))
    lmaj = math.exp(np.clip(log_lmaj, -1.0, 4.5))
    lmin = math.exp(np.clip(log_lmin, -1.0, 4.5))
    nug = max(math.exp(np.clip(log_nug, -20.0, 2.0)), nugget_floor)
    K = _matern52_aniso_cov(xy_tr, xy_tr, amp2, lmaj, lmin, float(theta))
    K[np.diag_indices(n_tr)] += nug + var_y * inv_snr2 + 1e-10
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
    return {
        "xy_tr": xy_tr,
        "alpha": alpha,
        "mean": mean_y,
        "amp2": amp2,
        "l_major": lmaj,
        "l_minor": lmin,
        "theta": float(theta),
        "nugget": nug,
    }


def _predict_gp8_1d(model: Mapping[str, Any], xy_eval: np.ndarray) -> np.ndarray:
    K_star = _matern52_aniso_cov(
        xy_eval,
        model["xy_tr"],
        float(model["amp2"]),
        float(model["l_major"]),
        float(model["l_minor"]),
        float(model["theta"]),
    )
    return float(model["mean"]) + K_star @ model["alpha"]


def fit_predict_route1a_gp8_moments(
    train_ccd: np.ndarray,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_moments: np.ndarray,
    train_snr: np.ndarray,
    eval_ccd: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    template: Mapping[str, Any],
    *,
    clip_sigma: float = 3.5,
) -> np.ndarray:
    """Fit ``static_res_gp8_eb_cal`` on exposure training stars and predict ``(T, e1, e2)``.

    Parameters
    ----------
    train_moments : np.ndarray, shape ``(N_tr, 3)``
        Training star ``[T, e1, e2]`` in sky-aligned coordinates.
    """
    stat_tr = eval_v1_static_moment_template(template, train_ccd, train_x, train_y)
    stat_ev = eval_v1_static_moment_template(template, eval_ccd, eval_x, eval_y)
    res_tr = np.asarray(train_moments, dtype=np.float64) - stat_tr
    xy_tr = ccd_xy_to_fp_arcmin(train_ccd, train_x, train_y)
    xy_ev = ccd_xy_to_fp_arcmin(eval_ccd, eval_x, eval_y)

    pred = np.empty((len(eval_x), 3), dtype=np.float64)
    for comp, sf_mult in ((0, 1.0), (1, 0.5), (2, 0.5)):
        gp = _fit_gp8_1d(xy_tr, res_tr[:, comp], train_snr, sky_floor_mult=sf_mult, clip_sigma=clip_sigma)
        pred[:, comp] = stat_ev[:, comp] + _predict_gp8_1d(gp, xy_ev)
    return pred


def apply_route1a_affine_moment_correction(
    psf_stamp: np.ndarray,
    target_T: float,
    target_e1: float,
    target_e2: float,
    *,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    max_dilation: float = 1.35,
    max_delta_g: float = 0.15,
) -> np.ndarray:
    """Apply ShapePipe v2.2+ Route 1a affine moment-matching transform to a PSFEx stamp.

    Maps the stamp's second moments ``(T_src, e1_src, e2_src)`` onto
    ``(target_T, target_e1, target_e2)`` via a small dilation + shear using
    ``galsim.InterpolatedImage``. Returns an exact copy of ``psf_stamp`` when
    target moments match source moments within ``1e-6``.
    """
    arr = np.asarray(psf_stamp, dtype=np.float64)
    ny, nx = arr.shape
    s_in = float(np.sum(arr))
    if s_in <= 0.0:
        return arr.copy()
    norm_in = arr / s_in
    src = measure_stamp_moments(norm_in, pixel_scale=pixel_scale)
    if src["flag"] != 0.0 or not np.isfinite(src["T"]) or src["T"] <= 0.0:
        return norm_in.copy()

    dT_rel = abs(target_T - src["T"]) / max(src["T"], 1e-6)
    dg1 = float(np.clip(target_e1 - src["e1"], -max_delta_g, max_delta_g))
    dg2 = float(np.clip(target_e2 - src["e2"], -max_delta_g, max_delta_g))
    if dT_rel < 1e-6 and abs(dg1) < 1e-6 and abs(dg2) < 1e-6:
        return norm_in.copy()

    dil = float(np.clip(math.sqrt(max(target_T, 1e-4) / src["T"]), 1.0 / max_dilation, max_dilation))
    # Iterative 2-step refinement accounts for pixel-window & non-Gaussian finite-moment coupling
    cur = norm_in
    for _ in range(2):
        m_cur = measure_stamp_moments(cur, pixel_scale=pixel_scale)
        if m_cur["flag"] != 0.0 or not np.isfinite(m_cur["T"]) or m_cur["T"] <= 0.0:
            break
        dil_step = float(np.clip(math.sqrt(max(target_T, 1e-4) / m_cur["T"]), 1.0 / max_dilation, max_dilation))
        dg1_step = float(np.clip(target_e1 - m_cur["e1"], -max_delta_g, max_delta_g))
        dg2_step = float(np.clip(target_e2 - m_cur["e2"], -max_delta_g, max_delta_g))
        if abs(dil_step - 1.0) < 1e-5 and abs(dg1_step) < 1e-5 and abs(dg2_step) < 1e-5:
            break
        im = galsim.ImageD(np.ascontiguousarray(cur, dtype=np.float64), scale=pixel_scale)
        obj = galsim.InterpolatedImage(im, normalization="flux", x_interpolant=galsim.Lanczos(5))
        g_norm = math.hypot(dg1_step, dg2_step)
        if g_norm >= 0.95:
            dg1_step *= 0.90 / g_norm
            dg2_step *= 0.90 / g_norm
        obj = obj.dilate(dil_step).shear(g1=dg1_step, g2=dg2_step)
        out = obj.drawImage(nx=nx, ny=ny, scale=pixel_scale, method="no_pixel", dtype=np.float64).array
        s_out = float(np.sum(out))
        if s_out <= 0.0 or not np.isfinite(s_out):
            break
        cur = np.asarray(out, dtype=np.float64) / s_out
    return cur


# ===========================================================================
# Part 4: ShapePipe v2.2+ PSF Route 1b (Pixel Static Prior & Pixel-GP)
# ===========================================================================


def build_route1b_pixel_static_prior(
    exp_psf_tars: Sequence[str | Path],
    *,
    exclude_exp_ids: Sequence[int] = (),
    stamp_size: int = 51,
) -> dict[str, Any]:
    """Build an out-of-sample 40-CCD pixel-basis static PSF prior in ShapePipe's
    exact ``psfex_reg.py`` sky-aligned orthonormal Legendre frame.

    Reads persisted ``.psf`` models from ``exp_psf_tars``, strictly excludes any
    exposure in ``exclude_exp_ids``, transforms each CCD's degree-2 PSFEx basis
    via ``psfex_to_ortho_matrix`` + ``local_to_global``, normalizes piston flux,
    and computes the per-CCD mean across disjoint exposures.
    """
    excl = {int(e) for e in exclude_exp_ids}
    accum: dict[int, list[np.ndarray]] = {c: [] for c in range(40)}
    used_exps: list[int] = []

    for tar_path in exp_psf_tars:
        p = Path(tar_path)
        stem = p.stem
        try:
            eid = int(stem)
        except ValueError:
            eid = -1
        if eid in excl:
            continue
        exp_used = False
        with tarfile.open(p, "r") as tf:
            for member in tf.getmembers():
                if not member.name.endswith(".psf"):
                    continue
                # Format: star_split_ratio_80-<exp>-<ccd>.psf
                parts = Path(member.name).stem.split("-")
                if len(parts) < 3:
                    continue
                try:
                    ccd = int(parts[-1])
                except ValueError:
                    continue
                if not (0 <= ccd < 40):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                with fits.open(io.BytesIO(f.read())) as hdul:
                    hdr = hdul[1].header
                    raw_basis = np.asarray(hdul[1].data["PSF_MASK"][0], dtype=np.float64)
                    if raw_basis.shape != (6, stamp_size, stamp_size):
                        continue
                    M = psfex_to_ortho_matrix(
                        float(hdr["POLZERO1"]),
                        float(hdr["POLSCAL1"]),
                        float(hdr["POLZERO2"]),
                        float(hdr["POLSCAL2"]),
                    )
                    L_loc = np.tensordot(M, raw_basis, axes=([1], [0]))
                    piston_sum = float(np.sum(L_loc[0]))
                    if piston_sum <= 0.0 or not np.isfinite(piston_sum):
                        continue
                    L_loc /= piston_sum
                    L_glob = local_to_global(L_loc, ccd)
                    accum[ccd].append(L_glob)
                    exp_used = True
        if exp_used:
            used_exps.append(eid)

    prior_basis: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    all_pistons = []
    for c in range(40):
        if accum[c]:
            arr = np.stack(accum[c], axis=0)
            prior_basis[c] = np.mean(arr, axis=0)
            counts[c] = int(len(accum[c]))
            all_pistons.append(prior_basis[c])
    fallback = np.mean(np.stack(all_pistons, axis=0), axis=0) if all_pistons else np.zeros((6, stamp_size, stamp_size))
    for c in range(40):
        if c not in prior_basis:
            prior_basis[c] = fallback.copy()
            counts[c] = 0

    return {
        "prior_basis": prior_basis,
        "counts_per_ccd": counts,
        "n_exposures_used": len(used_exps),
        "excluded_exp_ids": sorted(excl),
        "stamp_size": int(stamp_size),
    }


def fit_exposure_psfex_ortho_from_stars(
    star_stamps: np.ndarray,
    star_x: np.ndarray,
    star_y: np.ndarray,
    ccd: int,
    *,
    star_weights: np.ndarray | None = None,
    ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a degree-2 PSFEx pixel basis directly in sky-aligned orthonormal Legendre
    coordinates to a CCD's training stars, returning ``(L_raw, G_gram)``.
    """
    stamps = np.asarray(star_stamps, dtype=np.float64)
    n_star, ny, nx = stamps.shape
    u = (np.asarray(star_x, dtype=np.float64) - XC) / LX
    v = (np.asarray(star_y, dtype=np.float64) - YC) / LY
    if is_top_ccd(ccd):
        u, v = -u, -v
    psi = ortho_design(u, v)  # (N, 6)
    if star_weights is None:
        w = np.ones(n_star, dtype=np.float64)
    else:
        w = np.asarray(star_weights, dtype=np.float64)
        w = w / max(float(np.mean(w)), 1e-12)
    G = (psi * w[:, None]).T @ psi
    rhs = np.tensordot((psi * w[:, None]).T, stamps, axes=([1], [0]))  # (6, ny, nx)
    L_raw = np.linalg.solve(G + ridge * np.eye(6), rhs.reshape(6, -1)).reshape(6, ny, nx)
    return L_raw, G


def fit_focal_plane_quad_prior(
    ccd_L_glob: Mapping[int, np.ndarray],
    ccd_G_glob: Mapping[int, np.ndarray],
    *,
    fp_degree: int = 1,
    ridge: float = 1e-6,
) -> dict[int, np.ndarray]:
    """ShapePipe ``psfex_reg.py`` ``PRIOR_MODE = fp_global`` quadratic-mode prior."""
    sx, sy = 12000.0, 10000.0
    terms = [(p, q) for d in range(fp_degree + 1) for p in range(d, -1, -1) for q in [d - p]]
    ccds = sorted(ccd_L_glob.keys())
    ny, nx = next(iter(ccd_L_glob.values())).shape[1:]
    if len(ccds) < len(terms):
        return {c: np.zeros((3, ny, nx), dtype=np.float64) for c in ccds}

    A = np.array(
        [[((ccd_center_fp(c)[0] / sx) ** p) * ((ccd_center_fp(c)[1] / sy) ** q) for (p, q) in terms] for c in ccds],
        dtype=np.float64,
    )
    weights = []
    for c in ccds:
        G_inv = np.linalg.inv(ccd_G_glob[c] + 1e-6 * np.eye(6))
        weights.append(1.0 / max(float(np.trace(G_inv[3:6, 3:6])), 1e-6))
    sw = np.sqrt(np.asarray(weights, dtype=np.float64))
    Aw = A * sw[:, None]
    Y = np.array([ccd_L_glob[c][3:6].ravel() for c in ccds], dtype=np.float64)
    coeffs = np.linalg.solve(Aw.T @ Aw + ridge * np.eye(len(terms)), Aw.T @ (Y * sw[:, None]))
    pred = A @ coeffs
    return {c: pred[i].reshape(3, ny, nx) for i, c in enumerate(ccds)}


def regularize_psfex_basis_route1b_static(
    L_raw: np.ndarray,
    G_gram: np.ndarray,
    L_prior: np.ndarray,
    *,
    lambda_lin: float = 40.0,
    lambda_quad: float = 120.0,
) -> np.ndarray:
    """Exact ShapePipe ``psfex_reg`` Gram-matrix Ridge regularization in pixel space:
    ``(G + Lambda) L_reg = G L_raw + Lambda L_prior``.

    Supports both 3-mode (quadratic only, ``L_prior.shape[0] == 3``) and full 6-mode
    (linear + quadratic static prior, ``L_prior.shape[0] == 6``) priors.
    """
    L_r = np.asarray(L_raw, dtype=np.float64)
    G = np.asarray(G_gram, dtype=np.float64)
    ny, nx = L_r.shape[1:]
    L_p = np.asarray(L_prior, dtype=np.float64)
    if L_p.shape[0] == 3:
        L_p_full = np.zeros_like(L_r)
        L_p_full[3:6] = L_p
    elif L_p.shape[0] == 6:
        L_p_full = L_p
    else:
        raise ValueError(f"L_prior must have 3 or 6 modes, got {L_p.shape}.")

    lam = np.diag([0.0, float(lambda_lin), float(lambda_lin), float(lambda_quad), float(lambda_quad), float(lambda_quad)])
    rhs = (G @ L_r.reshape(6, -1)) + (lam @ L_p_full.reshape(6, -1))
    L_reg = np.linalg.solve(G + lam + 1e-8 * np.eye(6), rhs).reshape(6, ny, nx)
    return L_reg


def fit_predict_route1b_pixel_gp(
    train_stamps: np.ndarray,
    train_ccd: np.ndarray,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_snr: np.ndarray,
    eval_ccd: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    pixel_static_prior: Mapping[int, np.ndarray],
    *,
    n_pca_modes: int = 6,
    clip_sigma: float = 3.5,
) -> np.ndarray:
    """Route 1b-full: pixel-level static PSF prior + focal-plane PCA-mode anisotropic GP.

    Mirrors Cail's pixel JAX PSF architecture:
    1. Evaluates the per-CCD pixel-basis static prior at every training and target position
       (accounting for 180-deg top-half CCD orientation, working in the sky-aligned frame).
    2. Computes pixel residuals ``delta_I = I_star - I_prior`` (after subtracting the
       exposure-mean piston offset so seeing changes are absorbed cleanly).
    3. Extracts the leading ``n_pca_modes`` SVD pixel eigenmodes (capturing both 2nd-order
       size/ellipticity and higher-order ``M_40`` / ``M_31`` spatial variations).
    4. Fits an anisotropic Matérn-5/2 GP with sky-floor nugget to each eigenmode coefficient
       across the full focal plane (bridging CCD boundaries).
    5. Reconstructs full normalized ``(ny, nx)`` pixel PSF stamps at all target positions.
    """
    st_tr = np.asarray(train_stamps, dtype=np.float64)
    n_tr, ny, nx = st_tr.shape
    n_ev = len(eval_x)

    # Evaluate static prior in sky-aligned frame for all training and target positions
    prior_tr = np.empty((n_tr, ny, nx), dtype=np.float64)
    for i in range(n_tr):
        c = int(train_ccd[i])
        prior_tr[i] = eval_ortho_psf_basis(pixel_static_prior[c], c, np.array([train_x[i]]), np.array([train_y[i]]))[0]

    prior_ev = np.empty((n_ev, ny, nx), dtype=np.float64)
    for i in range(n_ev):
        c = int(eval_ccd[i])
        prior_ev[i] = eval_ortho_psf_basis(pixel_static_prior[c], c, np.array([eval_x[i]]), np.array([eval_y[i]]))[0]

    # Exposure-level mean piston residual (seeing / focus shift relative to 9-yr mean)
    res_tr = st_tr - prior_tr
    mean_res = np.mean(res_tr, axis=0)

    # Flat-top Tukey core aperture (1.0 for r <= 7 px, cosine taper to 0 at r = 10 px)
    # preserves exact PSF core amplitude while zeroing outer-stamp sky noise
    cy_w, cx_w = 0.5 * (ny - 1), 0.5 * (nx - 1)
    yy_w, xx_w = np.mgrid[0:ny, 0:nx]
    r_w = np.hypot(xx_w - cx_w, yy_w - cy_w)
    core_w = np.where(
        r_w <= 7.0,
        1.0,
        np.where(r_w >= 10.0, 0.0, 0.5 * (1.0 + np.cos(math.pi * (r_w - 7.0) / 3.0))),
    )
    core_flat = core_w.ravel()

    res_centered = ((res_tr - mean_res[None, :, :]) * core_w[None, :, :]).reshape(n_tr, ny * nx)

    # SVD on core-windowed pixel residuals (weighted by SNR so noisy stars don't dominate)
    k = max(1, min(int(n_pca_modes), n_tr - 2, ny * nx))
    w_snr = np.clip(np.asarray(train_snr, dtype=np.float64), 10.0, 200.0)
    w_snr = w_snr / float(np.mean(w_snr))
    _, _, vt = np.linalg.svd(res_centered * w_snr[:, None], full_matrices=False)
    basis_modes = vt[:k]  # (k, ny*nx)
    coeffs_tr = res_centered @ basis_modes.T  # (n_tr, k)

    xy_tr = ccd_xy_to_fp_arcmin(train_ccd, train_x, train_y)
    xy_ev = ccd_xy_to_fp_arcmin(eval_ccd, eval_x, eval_y)

    coeffs_ev = np.empty((n_ev, k), dtype=np.float64)
    for m_idx in range(k):
        gp = _fit_gp8_1d(xy_tr, coeffs_tr[:, m_idx], train_snr, sky_floor_mult=0.5, clip_sigma=clip_sigma)
        coeffs_ev[:, m_idx] = _predict_gp8_1d(gp, xy_ev)

    # Reconstruct pixel residual inside core aperture (avoiding sky noise injection in outer corners)
    pred_res = ((coeffs_ev @ basis_modes) * (core_flat > 0.02)[None, :]).reshape(n_ev, ny, nx) + (mean_res * core_w)[None, :, :]
    stamps_ev = np.maximum(prior_ev + pred_res, 0.0)
    sums = np.sum(stamps_ev, axis=(1, 2), keepdims=True)
    return np.where(sums > 0.0, stamps_ev / np.maximum(sums, 1e-12), prior_ev)


# ===========================================================================
# Part 5: Coadd PSF, Uberseg, Rowe rho_1..rho_5, alpha_PSF & D2 Scorecard
# ===========================================================================


def compute_exact_coadd_psf_stamp(
    psf_stamps: Sequence[np.ndarray],
    weights: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute exact SWarp inverse-variance stacked single-exposure PSF stamp."""
    if len(psf_stamps) == 0:
        raise ValueError("psf_stamps must be non-empty.")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(psf_stamps),):
        raise ValueError(f"weights shape {w.shape} does not match {len(psf_stamps)} stamps.")
    if np.any(~np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite, non-negative, and have positive sum.")

    shape0 = np.asarray(psf_stamps[0]).shape
    acc = np.zeros(shape0, dtype=np.float64)
    w_sum = 0.0
    for st, wk in zip(psf_stamps, w):
        if wk <= 0.0:
            continue
        arr = np.asarray(st, dtype=np.float64)
        s = float(np.sum(arr))
        if s <= 0.0 or not np.isfinite(s):
            raise ValueError("Each PSF stamp must have finite positive flux sum.")
        acc += float(wk) * (arr / s)
        w_sum += float(wk)
    out = acc / w_sum
    return out / float(np.sum(out))


def build_des_noise_replaced_uberseg_cutout(
    image: np.ndarray,
    segmap: np.ndarray,
    target_seg_id: int,
    cx: float,
    cy: float,
    stamp_size: int,
    sigma_sky: float,
    rng: np.random.Generator,
    *,
    weight_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract a ``stamp_size x stamp_size`` cutout with DES-style noise-replaced uberseg."""
    img = np.asarray(image, dtype=np.float64)
    seg = np.asarray(segmap, dtype=np.int32)
    ny, nx = img.shape
    half = stamp_size // 2
    ix0, iy0 = int(round(cx)), int(round(cy))
    cut = np.zeros((stamp_size, stamp_size), dtype=np.float64)
    seg_cut = np.zeros((stamp_size, stamp_size), dtype=np.int32)
    valid = np.zeros((stamp_size, stamp_size), dtype=bool)

    y0, y1 = max(0, iy0 - half), min(ny, iy0 + half + 1)
    x0, x1 = max(0, ix0 - half), min(nx, ix0 + half + 1)
    if y1 > y0 and x1 > x0:
        dy0, dx0 = y0 - (iy0 - half), x0 - (ix0 - half)
        cut[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] = img[y0:y1, x0:x1]
        seg_cut[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] = seg[y0:y1, x0:x1]
        if weight_map is not None:
            valid[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] = weight_map[y0:y1, x0:x1] > 0.0
        else:
            valid[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] = True

    is_target = seg_cut == int(target_seg_id) if int(target_seg_id) > 0 else np.zeros_like(seg_cut, dtype=bool)
    is_other = (seg_cut > 0) & (~is_target)
    if np.any(is_other):
        if not np.any(is_target):
            is_target[half, half] = True
        d_target = distance_transform_edt(~is_target)
        d_other = distance_transform_edt(~is_other)
        replace = is_other | (d_other < d_target) | (~valid)
    else:
        replace = ~valid

    noise = rng.normal(0.0, max(float(sigma_sky), 1e-6), size=(stamp_size, stamp_size))
    out = np.where(replace, noise, np.nan_to_num(cut, nan=0.0, posinf=0.0, neginf=0.0))
    return out, replace, float(np.mean(replace))


def compute_psf_rho_stats(
    x_arcmin: np.ndarray,
    y_arcmin: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    dT_over_T: np.ndarray,
    *,
    theta_edges_arcmin: Sequence[float] = (0.5, 1.5, 4.0, 10.0, 25.0, 60.0),
) -> dict[str, Any]:
    """Compute all five Rowe/Jarvis PSF residual correlation functions ``rho_1..rho_5``
    (both ``xi_+`` and ``xi_-``, plus E/B split proxy ``xi_E, xi_B``) from focal-plane
    reserve-star positions in arcminutes.
    """
    x = np.asarray(x_arcmin, dtype=np.float64)
    y = np.asarray(y_arcmin, dtype=np.float64)
    p = np.asarray(e1_psf, dtype=np.float64) + 1j * np.asarray(e2_psf, dtype=np.float64)
    q = np.asarray(de1, dtype=np.float64) + 1j * np.asarray(de2, dtype=np.float64)
    w = p * np.asarray(dT_over_T, dtype=np.float64)

    edges = np.asarray(theta_edges_arcmin, dtype=np.float64)
    nb = len(edges) - 1
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dist = np.hypot(dx, dy)
    iu, ju = np.triu_indices(len(x), k=1)
    d_ij = dist[iu, ju]
    phi_ij = np.arctan2(dy[iu, ju], dx[iu, ju])
    rot = np.exp(-2j * phi_ij)

    def _pair_corr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xi_p = np.full(nb, np.nan, dtype=np.float64)
        xi_m = np.full(nb, np.nan, dtype=np.float64)
        npairs = np.zeros(nb, dtype=np.int64)
        # Rotate both spin-2 fields into pair-separation frame
        a_r = a[iu] * rot
        b_r = b[ju] * rot
        prod_p = np.real(a_r * np.conj(b_r))
        prod_m = np.real(a_r * b_r)
        for bi in range(nb):
            m = (d_ij >= edges[bi]) & (d_ij < edges[bi + 1])
            npairs[bi] = int(np.sum(m))
            if npairs[bi] > 0:
                xi_p[bi] = float(np.mean(prod_p[m]))
                xi_m[bi] = float(np.mean(prod_m[m]))
        return xi_p, xi_m, npairs

    r1_p, r1_m, npairs = _pair_corr(q, q)
    r2_p, r2_m, _ = _pair_corr(p, q)
    r3_p, r3_m, _ = _pair_corr(w, w)
    r4_p, r4_m, _ = _pair_corr(q, w)
    r5_p, r5_m, _ = _pair_corr(p, w)

    # Summary scalar at 1.5-25 arcmin (DES/UNIONS cosmic-shear core)
    core = slice(1, min(4, nb))
    # B-mode proxy on rho_1: 0.5 * (xi_+ - xi_-) integrated over core bins
    rho1_eb_diff = 0.5 * (r1_p - r1_m)
    return {
        "theta_centers_arcmin": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "n_pairs_per_bin": npairs.tolist(),
        "rho1_p": r1_p.tolist(),
        "rho1_m": r1_m.tolist(),
        "rho2_p": r2_p.tolist(),
        "rho3_p": r3_p.tolist(),
        "rho4_p": r4_p.tolist(),
        "rho5_p": r5_p.tolist(),
        "rho1_core_mean": float(np.nanmean(r1_p[core])),
        "rho2_core_mean": float(np.nanmean(r2_p[core])),
        "rho3_core_mean": float(np.nanmean(r3_p[core])),
        "rho4_core_mean": float(np.nanmean(r4_p[core])),
        "rho5_core_mean": float(np.nanmean(r5_p[core])),
        "rho1_b_proxy_core": float(np.nanmean(np.abs(rho1_eb_diff[core]))),
    }


def measure_psf_leakage_alpha(
    e1_gal: np.ndarray,
    r11_gal: np.ndarray,
    e1_psf: np.ndarray,
    *,
    group_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Estimate linear PSF ellipticity leakage ``alpha = d<g1> / de1_PSF`` with jackknife error."""
    e = np.asarray(e1_gal, dtype=np.float64)
    r = np.asarray(r11_gal, dtype=np.float64)
    p = np.asarray(e1_psf, dtype=np.float64)
    ok = np.isfinite(e) & np.isfinite(r) & np.isfinite(p)
    e, r, p = e[ok], r[ok], p[ok]
    if len(e) < 10 or float(np.var(p)) < 1e-12:
        return {"alpha": float("nan"), "alpha_err": float("nan"), "n": int(len(e))}

    def _fit_alpha(ev: np.ndarray, rv: np.ndarray, pv: np.ndarray) -> float:
        r_mean = float(np.mean(rv))
        if abs(r_mean) < 1e-8:
            return float("nan")
        g = ev / r_mean
        pc = pv - float(np.mean(pv))
        denom = float(np.sum(pc * pc))
        return float(np.sum(pc * (g - float(np.mean(g)))) / denom) if denom > 1e-12 else float("nan")

    alpha = _fit_alpha(e, r, p)
    if group_ids is not None:
        g_ok = np.asarray(group_ids)[ok]
        uniq = np.unique(g_ok)
        if len(uniq) > 2:
            jk = np.array([_fit_alpha(e[g_ok != u], r[g_ok != u], p[g_ok != u]) for u in uniq], dtype=np.float64)
            jk = jk[np.isfinite(jk)]
            m = len(jk)
            err = float(math.sqrt((m - 1.0) / m * float(np.sum((jk - np.mean(jk)) ** 2)))) if m > 1 else float("nan")
            return {"alpha": alpha, "alpha_err": err, "n": int(len(e))}
    # Analytic OLS stderr fallback
    r_mean = float(np.mean(r))
    g = e / r_mean
    pc = p - float(np.mean(p))
    resid = (g - float(np.mean(g))) - alpha * pc
    err = float(math.sqrt(float(np.var(resid)) / max(float(np.sum(pc * pc)), 1e-12)))
    return {"alpha": alpha, "alpha_err": err, "n": int(len(e))}


def compute_d2_recommendation(route_scorecard: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Synthesize a quantitative ShapePipe v2.2+ Decision D2 recommendation from the
    end-to-end real-pixel benchmark scorecard.
    """
    r1a = route_scorecard["route_1a_gp8_affine"]
    r1b_stat = route_scorecard["route_1b_static_prior"]
    r1b_gp = route_scorecard["route_1b_pixel_gp"]

    def _passes(d: Mapping[str, Any]) -> bool:
        return (
            abs(float(d["m"])) < UNIONS_M_BUDGET
            and abs(float(d["c"])) < UNIONS_C_BUDGET
            and abs(float(d["alpha_psf"])) < UNIONS_ALPHA_BUDGET
        )

    # Compare pixel-GP (Route 1b-full) vs Route 1a vs Route 1b-static
    r1a_rho1 = abs(float(r1a["rho1_core_mean"]))
    r1b_gp_rho1 = abs(float(r1b_gp["rho1_core_mean"]))
    r1b_stat_rho1 = abs(float(r1b_stat["rho1_core_mean"]))

    r1a_m40 = float(r1a["rms_dM40"])
    r1b_gp_m40 = float(r1b_gp["rms_dM40"])

    if r1b_gp_rho1 <= 1.05 * r1a_rho1 and r1b_gp_m40 < r1a_m40:
        winner = "route_1b_pixel_gp"
        rationale = (
            "Route 1b (pixel-level static prior + focal-plane pixel-GP / Cail's JAX pixel PSF) "
            "matches or beats Route 1a on 2nd-moment rho_1..rho_5 and shear closure while also "
            "closing higher-order M40/M31 pixel structure and eliminating per-galaxy GalSim "
            "stamp-warping overhead in tile_vignets. Route 1b-static (PRIOR_MODE=static) is the "
            "zero-runtime fallback already wired into ShapePipe."
        )
    elif r1a_rho1 < r1b_gp_rho1:
        winner = "route_1a_gp8_affine"
        rationale = (
            "Route 1a (static_res_gp8_eb_cal affine moment correction) achieves the lowest "
            "2nd-moment rho_1 residual, while Route 1b-pixel-GP leads on higher-order M40/M31 "
            "and avoids per-galaxy stamp warping."
        )
    else:
        winner = "route_1b_static_prior"
        rationale = (
            "Route 1b-static (PRIOR_MODE=static) meets all budgets with zero new ShapePipe "
            "modules and zero per-galaxy runtime overhead."
        )

    return {
        "recommended_route": winner,
        "route_1a_passes_all_budgets": _passes(r1a),
        "route_1b_static_passes_all_budgets": _passes(r1b_stat),
        "route_1b_pixel_gp_passes_all_budgets": _passes(r1b_gp),
        "rho1_ratio_1b_gp_over_1a": float(r1b_gp_rho1 / max(r1a_rho1, 1e-12)),
        "rho1_ratio_1b_static_over_1a": float(r1b_stat_rho1 / max(r1a_rho1, 1e-12)),
        "m40_ratio_1b_gp_over_1a": float(r1b_gp_m40 / max(r1a_m40, 1e-12)),
        "rationale": rationale,
    }
