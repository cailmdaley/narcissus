"""Comprehensive audit of JAX-GalSim vs C++ GalSim on Narval CPU.

Covers:
  1. Inventory & jit/vmap/grad empirical support matrix
  2. Pixel & HSM adaptive-moment agreement across size, concentration/Sersic n,
     B+D morphology, FFT size, and float32/float64
  3. Pixel-level Jacobians vs finite differences + autodiff vs FD/metacal shear response
  4. CPU throughput (stamps/s) for C++ GalSim (1, 4, 16 cores) vs JAX-GalSim vmap
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import galsim
import jax
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax_galsim as jgs

MEGAMCAM_SCALE = 0.187  # arcsec / pixel
PSF_OVERSAMP_SCALE = 0.187 * 0.7  # UNIONS 0.7-px PSFEx sampling
STAMP_N = 64
BENCH_STAMP_N = 48


def make_megacam_psf_array(n: int = 45, scale: float = PSF_OVERSAMP_SCALE) -> np.ndarray:
    """Render a realistic slightly elliptical MegaCam r-band PSF stamp (Moffat + mild wing)."""
    core = galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92).shear(g1=0.02, g2=-0.015)
    wing = galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08).shear(g1=-0.01, g2=0.01)
    psf_obj = core + wing
    im = psf_obj.drawImage(nx=n, ny=n, scale=scale, method="no_pixel", dtype=np.float64)
    arr = im.array.astype(np.float64)
    arr /= arr.sum()
    return arr


def make_synthetic_psfex_file(path: Path, psf_arr: np.ndarray, scale: float = PSF_OVERSAMP_SCALE) -> None:
    """Create a minimal valid 2nd-order PSFEx FITS file for testing jax_galsim.des.DES_PSFEx."""
    from astropy.io import fits

    ny, nx = psf_arr.shape
    # Degree-1 polynomial -> 3 basis components (1, x, y)
    basis = np.zeros((3, ny, nx), dtype=np.float32)
    basis[0] = psf_arr.astype(np.float32)
    # Mild linear spatial variation
    yy, xx = np.mgrid[:ny, :nx] - (ny - 1) / 2.0
    basis[1] = (0.01 * xx / nx * psf_arr).astype(np.float32)
    basis[2] = (0.01 * yy / ny * psf_arr).astype(np.float32)

    col = fits.Column(name="PSF_MASK", format=f"{basis.size}E", dim=f"({nx},{ny},3)", array=[basis])
    hdu = fits.BinTableHDU.from_columns([col])
    hdr = hdu.header
    hdr["POLNAXIS"] = 2
    hdr["POLNAME1"] = "X_IMAGE"
    hdr["POLNAME2"] = "Y_IMAGE"
    hdr["POLZERO1"] = 1000.0
    hdr["POLZERO2"] = 1000.0
    hdr["POLSCAL1"] = 1000.0
    hdr["POLSCAL2"] = 1000.0
    hdr["POLNGRP"] = 1
    hdr["POLGRP1"] = 1
    hdr["POLGRP2"] = 1
    hdr["POLDEG1"] = 1
    hdr["PSFNAXIS"] = 3
    hdr["PSFAXIS1"] = nx
    hdr["PSFAXIS2"] = ny
    hdr["PSFAXIS3"] = 3
    hdr["PSF_SAMP"] = float(scale / MEGAMCAM_SCALE)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


# ---------------------------------------------------------------------------
# Part 1: Empirical Inventory & jit / vmap / grad matrix
# ---------------------------------------------------------------------------

def run_inventory(psf_arr: np.ndarray) -> dict:
    print("=== Part 1: Inventory & jit/vmap/grad matrix ===", flush=True)
    fixed_gs = jgs.GSParams(minimum_fft_size=64, maximum_fft_size=64)
    psf_ii = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=fixed_gs,
    )

    def try_run(fn):
        try:
            out = fn()
            arr = np.asarray(out)
            if not np.all(np.isfinite(arr)):
                return f"NON-FINITE ({arr})"
            return "OK"
        except Exception as exc:
            return f"FAIL: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"

    rows = []

    def test_case(name, fn_scalar, arg_scalar, arg_batch, grad_note=""):
        res = {"name": name, "grad_param": grad_note}
        res["eager"] = try_run(lambda: fn_scalar(arg_scalar))
        res["jit"] = try_run(lambda: jax.jit(fn_scalar)(arg_scalar))
        res["vmap"] = try_run(lambda: jax.jit(jax.vmap(fn_scalar))(arg_batch))
        if grad_note:
            res["grad"] = try_run(lambda: jax.jit(jax.grad(lambda x: jnp.sum(fn_scalar(x) ** 2)))(arg_scalar))
        else:
            res["grad"] = "N/A"
        rows.append(res)
        print(f"  {name:42s} | eager={res['eager'][:12]:12s} | jit={res['jit'][:12]:12s} | vmap={res['vmap'][:12]:12s} | grad={res['grad'][:28]}", flush=True)

    # 1. Profiles (fixed FFT)
    test_case(
        "Gaussian (fixed FFT)",
        lambda hlr: jgs.Gaussian(half_light_radius=hlr, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.5), jnp.array([0.3, 0.5, 0.8]), "hlr",
    )
    test_case(
        "Exponential (fixed FFT)",
        lambda hlr: jgs.Exponential(half_light_radius=hlr, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.5), jnp.array([0.3, 0.5, 0.8]), "hlr",
    )
    test_case(
        "Exponential (default dynamic FFT)",
        lambda hlr: jgs.Exponential(half_light_radius=hlr, flux=1.0).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.5), jnp.array([0.3, 0.5, 0.8]), "hlr",
    )
    test_case(
        "Spergel (fixed FFT, grad hlr)",
        lambda hlr: jgs.Spergel(nu=-0.5, half_light_radius=hlr, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.5), jnp.array([0.3, 0.5, 0.8]), "hlr",
    )
    test_case(
        "Spergel (fixed FFT, grad nu, scale_radius)",
        lambda nu: jgs.Spergel(nu=nu, scale_radius=0.4, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.0), jnp.array([-0.5, 0.0, 0.5]), "nu (k-space)",
    )
    test_case(
        "Spergel (fixed FFT, grad nu via hlr)",
        lambda nu: jgs.Spergel(nu=nu, half_light_radius=0.5, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.0), jnp.array([-0.5, 0.0, 0.5]), "nu via hlr",
    )
    test_case(
        "Moffat (fixed FFT, grad fwhm)",
        lambda fwhm: jgs.Moffat(beta=3.5, fwhm=fwhm, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.7), jnp.array([0.5, 0.7, 0.9]), "fwhm",
    )
    test_case(
        "Moffat (fixed FFT, grad beta)",
        lambda beta: jgs.Moffat(beta=beta, fwhm=0.7, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(3.5), jnp.array([2.5, 3.5, 4.5]), "beta",
    )
    test_case(
        "DeltaFunction + PSF (point source)",
        lambda flux: jgs.Convolve([jgs.DeltaFunction(flux=flux), psf_ii], gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(10.0), jnp.array([5.0, 10.0, 20.0]), "flux",
    )
    test_case(
        "Box / Pixel (no_pixel draw)",
        lambda w: jgs.Box(width=w, height=w, flux=1.0, gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE, method="no_pixel").array,
        jnp.float64(0.5), jnp.array([0.4, 0.5, 0.6]), "width",
    )
    test_case(
        "InterpolatedImage (PSF stamp, grad flux)",
        lambda f: jgs.InterpolatedImage(jgs.Image(jnp.asarray(psf_arr) * f, scale=PSF_OVERSAMP_SCALE), x_interpolant=jgs.Lanczos(3), gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(1.0), jnp.array([0.8, 1.0, 1.2]), "pixel array",
    )

    # 2. Transforms + Convolve + Sum + Deconvolve
    test_case(
        "Shear + Magnify + Shift + Convolve(II)",
        lambda g1: jgs.Convolve([
            jgs.Exponential(half_light_radius=0.5, flux=10.0).shear(g1=g1, g2=-0.05).magnify(1.04).shift(0.05, -0.03),
            psf_ii,
        ], gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.1), jnp.array([-0.1, 0.0, 0.1]), "g1",
    )
    test_case(
        "Sum (Bulge Spergel + Disc Exp) + PSF",
        lambda bf: jgs.Convolve([
            jgs.Add([
                jgs.Spergel(nu=-0.6, half_light_radius=0.3, flux=bf),
                jgs.Exponential(half_light_radius=0.7, flux=1.0 - bf),
            ]).shear(g1=0.1, g2=-0.05),
            psf_ii,
        ], gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.3), jnp.array([0.1, 0.3, 0.6]), "bulge_frac",
    )
    test_case(
        "Deconvolve + Shear + Reconvolve (metacal)",
        lambda g1: jgs.Convolve([
            psf_ii.dilate(1.04),
            jgs.Convolve([psf_ii, jgs.Deconvolve(psf_ii)]).shear(g1=g1, g2=0.0),
        ], gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
        jnp.float64(0.01), jnp.array([-0.01, 0.0, 0.01]), "g1",
    )

    # 3. DES_PSFEx
    with tempfile.TemporaryDirectory() as td:
        psf_path = Path(td) / "test.psf"
        make_synthetic_psfex_file(psf_path, psf_arr)
        wcs_tan = jgs.PixelScale(MEGAMCAM_SCALE)
        psfex = jgs.des.DES_PSFEx(str(psf_path), wcs=wcs_tan)
        test_case(
            "DES_PSFEx.getPSF(pos) + Convolve",
            lambda x: jgs.Convolve([
                jgs.Exponential(half_light_radius=0.5, flux=1.0),
                psfex.getPSF(jgs.PositionD(x, 1000.0), gsparams=fixed_gs),
            ], gsparams=fixed_gs).drawImage(nx=32, ny=32, scale=MEGAMCAM_SCALE).array,
            jnp.float64(1050.0), jnp.array([500.0, 1050.0, 1500.0]), "image_pos.x",
        )

    # 4. WCS types
    test_case(
        "WCS: JacobianWCS (non-trivial CD)",
        lambda g1: jgs.Convolve([jgs.Exponential(half_light_radius=0.5).shear(g1=g1, g2=0.0), psf_ii], gsparams=fixed_gs).drawImage(
            nx=32, ny=32, wcs=jgs.JacobianWCS(0.186, 0.004, -0.003, 0.188),
        ).array,
        jnp.float64(0.1), jnp.array([-0.1, 0.0, 0.1]), "g1",
    )
    test_case(
        "WCS: AffineTransform",
        lambda dx: jgs.Convolve([jgs.Exponential(half_light_radius=0.5), psf_ii], gsparams=fixed_gs).drawImage(
            nx=32, ny=32, wcs=jgs.AffineTransform(0.187, 0.002, -0.002, 0.187, origin=jgs.PositionD(16.0 + dx, 16.0)),
        ).array,
        jnp.float64(0.2), jnp.array([-0.2, 0.0, 0.2]), "origin.x",
    )
    tan_wcs = jgs.TanWCS(
        jgs.AffineTransform(0.187, 0.001, -0.001, 0.187, origin=jgs.PositionD(1000.0, 1000.0)),
        jgs.CelestialCoord(180.0 * jgs.degrees, 35.0 * jgs.degrees),
        units=jgs.arcsec,
    )
    test_case(
        "WCS: TanWCS (celestial)",
        lambda g1: jgs.Convolve([jgs.Exponential(half_light_radius=0.5).shear(g1=g1, g2=0.0), psf_ii], gsparams=fixed_gs).drawImage(
            nx=32, ny=32, wcs=tan_wcs,
        ).array,
        jnp.float64(0.1), jnp.array([-0.1, 0.0, 0.1]), "g1",
    )

    # 5. Drawing methods
    for m in ["fft", "auto", "no_pixel", "sb", "real_space"]:
        test_case(
            f"drawImage(method='{m}')",
            lambda hlr, _m=m: jgs.Convolve([jgs.Exponential(half_light_radius=hlr), psf_ii], gsparams=fixed_gs).drawImage(
                nx=32, ny=32, scale=MEGAMCAM_SCALE, method=_m,
            ).array,
            jnp.float64(0.5), jnp.array([0.3, 0.5, 0.8]), "hlr",
        )
    # Photon shooting (requires fixed_photon_array_size under jit/vmap)
    def _phot_fn(hlr):
        with jgs.photon_array.fixed_photon_array_size(500):
            return jgs.Convolve([jgs.Exponential(half_light_radius=hlr, flux=500.0), psf_ii], gsparams=fixed_gs).drawImage(
                nx=32, ny=32, scale=MEGAMCAM_SCALE, method="phot", n_photons=500, rng=jgs.BaseDeviate(42),
            ).array
    test_case("drawImage(method='phot', fixed_phot)", _phot_fn, jnp.float64(0.5), jnp.array([0.3, 0.5, 0.8]), "hlr")

    # 6. Noise models
    def _gauss_noise(sigma):
        im = jgs.Image(jnp.zeros((16, 16)), scale=MEGAMCAM_SCALE)
        im.addNoise(jgs.GaussianNoise(rng=jgs.BaseDeviate(123), sigma=sigma))
        return im.array
    test_case("Noise: GaussianNoise", _gauss_noise, jnp.float64(1.5), jnp.array([1.0, 1.5, 2.0]), "sigma")

    def _poisson_noise(sky):
        im = jgs.Image(jnp.full((16, 16), 10.0), scale=MEGAMCAM_SCALE)
        im.addNoise(jgs.PoissonNoise(rng=jgs.BaseDeviate(123), sky_level=sky))
        return im.array
    test_case("Noise: PoissonNoise", _poisson_noise, jnp.float64(100.0), jnp.array([50.0, 100.0, 200.0]), "sky_level")

    def _ccd_noise(rn):
        im = jgs.Image(jnp.full((16, 16), 10.0), scale=MEGAMCAM_SCALE)
        im.addNoise(jgs.CCDNoise(rng=jgs.BaseDeviate(123), sky_level=100.0, gain=1.6, read_noise=rn))
        return im.array
    test_case("Noise: CCDNoise", _ccd_noise, jnp.float64(5.0), jnp.array([3.0, 5.0, 7.0]), "read_noise")

    # Check missing classes explicitly against galsim
    missing_check = [
        "Sersic", "DeVaucouleurs", "Kolmogorov", "Airy", "OpticalPSF", "VonKarman",
        "PhaseScreenPSF", "ChromaticObject", "SED", "Bandpass", "RealGalaxy",
        "COSMOSCatalog", "InterpolatedKImage", "CorrelatedNoise", "SiliconSensor",
        "hsm",
    ]
    availability = {name: {"galsim": hasattr(galsim, name), "jax_galsim": hasattr(jgs, name)} for name in missing_check}
    return {"matrix": rows, "availability": availability}


# ---------------------------------------------------------------------------
# Part 2: Pixel & HSM Adaptive-Moment Agreement vs C++ GalSim
# ---------------------------------------------------------------------------

def measure_hsm(arr: np.ndarray, scale: float = MEGAMCAM_SCALE) -> dict:
    im = galsim.ImageD(np.ascontiguousarray(arr, dtype=np.float64), scale=scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        return {"ok": False}
    return {
        "ok": True,
        "e1": float(res.observed_shape.e1),
        "e2": float(res.observed_shape.e2),
        "g1": float(res.observed_shape.g1),
        "g2": float(res.observed_shape.g2),
        "sigma": float(res.moments_sigma),
        "x0": float(res.moments_centroid.x),
        "y0": float(res.moments_centroid.y),
        "amp": float(res.moments_amp),
    }


def compare_stamps(ref: np.ndarray, test: np.ndarray, scale: float = MEGAMCAM_SCALE) -> dict:
    diff = test - ref
    peak = float(np.max(np.abs(ref)))
    l2_ref = float(np.linalg.norm(ref))
    m_ref = measure_hsm(ref, scale)
    m_test = measure_hsm(test, scale)
    out = {
        "max_abs_over_peak": float(np.max(np.abs(diff)) / peak),
        "rms_over_peak": float(np.sqrt(np.mean(diff ** 2)) / peak),
        "rel_l2": float(np.linalg.norm(diff) / l2_ref),
        "rel_flux_diff": float((test.sum() - ref.sum()) / ref.sum()),
    }
    if m_ref["ok"] and m_test["ok"]:
        out.update({
            "hsm_ok": True,
            "de1": float(m_test["e1"] - m_ref["e1"]),
            "de2": float(m_test["e2"] - m_ref["e2"]),
            "dg1": float(m_test["g1"] - m_ref["g1"]),
            "dg2": float(m_test["g2"] - m_ref["g2"]),
            "dsigma_rel": float((m_test["sigma"] - m_ref["sigma"]) / m_ref["sigma"]),
            "dx_px": float(m_test["x0"] - m_ref["x0"]),
            "dy_px": float(m_test["y0"] - m_ref["y0"]),
        })
    else:
        out["hsm_ok"] = False
    return out


def run_agreement(psf_arr: np.ndarray) -> dict:
    print("\n=== Part 2: Pixel & HSM Agreement vs C++ GalSim ===", flush=True)
    psf_gs = galsim.InterpolatedImage(
        galsim.ImageD(psf_arr.copy(), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=galsim.Lanczos(3),
    )
    psf_jgs_f64 = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float64), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
    )
    psf_jgs_f32 = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float32), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
    )

    g1, g2, mu = 0.18, -0.12, 1.06
    offset_px = (0.31, -0.24)  # sub-pixel offset in pixels
    flux = 100.0

    # 2A. Single Exponential across size & FFT size & precision
    hlrs = [0.15, 0.25, 0.4, 0.6, 1.0, 1.5]
    exp_results = []
    for hlr in hlrs:
        gal_gs = galsim.Exponential(half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu)
        ref_im = galsim.Convolve([gal_gs, psf_gs]).drawImage(
            nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=np.float64,
        ).array

        # 1) Dynamic gsparams float64
        gal_j = jgs.Exponential(half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu)
        dyn_im = np.asarray(jgs.Convolve([gal_j, psf_jgs_f64]).drawImage(
            nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64,
        ).array)
        rec = {"hlr": hlr, "dynamic_f64": compare_stamps(ref_im, dyn_im)}

        # 2) Fixed FFT sizes (needed for jit/vmap!) in float64 and float32
        for fft_n in [64, 128, 256, 512]:
            gs_fix = jgs.GSParams(minimum_fft_size=fft_n, maximum_fft_size=fft_n)
            psf_f64_fix = jgs.InterpolatedImage(
                jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float64), scale=PSF_OVERSAMP_SCALE),
                x_interpolant=jgs.Lanczos(3),
                gsparams=gs_fix,
            )
            im_f64 = np.asarray(jgs.Convolve([gal_j, psf_f64_fix], gsparams=gs_fix).drawImage(
                nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64,
            ).array)
            rec[f"fft{fft_n}_f64"] = compare_stamps(ref_im, im_f64)

            if fft_n in (128, 256):
                psf_f32_fix = jgs.InterpolatedImage(
                    jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float32), scale=PSF_OVERSAMP_SCALE),
                    x_interpolant=jgs.Lanczos(3),
                    gsparams=gs_fix,
                )
                gal_j32 = jgs.Exponential(half_light_radius=jnp.float32(hlr), flux=jnp.float32(flux)).shear(
                    g1=jnp.float32(g1), g2=jnp.float32(g2)
                ).magnify(jnp.float32(mu))
                im_f32 = np.asarray(jgs.Convolve([gal_j32, psf_f32_fix], gsparams=gs_fix).drawImage(
                    nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float32,
                ).array, dtype=np.float64)
                rec[f"fft{fft_n}_f32"] = compare_stamps(ref_im, im_f32)

        exp_results.append(rec)
        print(
            f"  Exp hlr={hlr:.2f}\" | dyn_f64 max/pk={rec['dynamic_f64']['max_abs_over_peak']:.2e} "
            f"| fft128 max/pk={rec['fft128_f64']['max_abs_over_peak']:.2e} de1={rec['fft128_f64']['de1']:+.2e} "
            f"| fft256 max/pk={rec['fft256_f64']['max_abs_over_peak']:.2e} de1={rec['fft256_f64']['de1']:+.2e} "
            f"| fft256_f32 max/pk={rec['fft256_f32']['max_abs_over_peak']:.2e} de1={rec['fft256_f32']['de1']:+.2e}",
            flush=True,
        )

    # 2B. Spergel exact agreement across nu and hlr (galsim.Spergel vs jax_galsim.Spergel)
    spergel_results = []
    gs_256 = jgs.GSParams(minimum_fft_size=256, maximum_fft_size=256)
    psf_f64_256 = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float64), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=gs_256,
    )
    for nu in [-0.6, -0.3, 0.0, 0.5, 1.5, 3.0]:
        for hlr in [0.25, 0.5, 1.0]:
            ref_im = galsim.Convolve([
                galsim.Spergel(nu=nu, half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                psf_gs,
            ]).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=np.float64).array
            j_dyn = np.asarray(jgs.Convolve([
                jgs.Spergel(nu=nu, half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                psf_jgs_f64,
            ]).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64).array)
            j_256 = np.asarray(jgs.Convolve([
                jgs.Spergel(nu=nu, half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                psf_f64_256,
            ], gsparams=gs_256).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64).array)
            spergel_results.append({
                "nu": nu,
                "hlr": hlr,
                "dynamic_f64": compare_stamps(ref_im, j_dyn),
                "fft256_f64": compare_stamps(ref_im, j_256),
            })
    print("  Spergel exact agreement max(max/pk) dynamic_f64:",
          f"{max(r['dynamic_f64']['max_abs_over_peak'] for r in spergel_results):.2e}",
          "fft256_f64:",
          f"{max(r['fft256_f64']['max_abs_over_peak'] for r in spergel_results):.2e}", flush=True)

    # 2C. Bulge+Disc (exact matched: Spergel(nu=-0.6) bulge + Exponential disc)
    bd_results = []
    for bf in [0.0, 0.2, 0.5, 0.8, 1.0]:
        for hlr_d in [0.3, 0.6, 1.0]:
            hlr_b = 0.5 * hlr_d
            gal_gs = galsim.Add([
                galsim.Spergel(nu=-0.6, half_light_radius=hlr_b, flux=flux * bf),
                galsim.Exponential(half_light_radius=hlr_d, flux=flux * (1.0 - bf)),
            ]).shear(g1=g1, g2=g2).magnify(mu)
            gal_j = jgs.Add([
                jgs.Spergel(nu=-0.6, half_light_radius=hlr_b, flux=flux * bf),
                jgs.Exponential(half_light_radius=hlr_d, flux=flux * (1.0 - bf)),
            ]).shear(g1=g1, g2=g2).magnify(mu)
            ref_im = galsim.Convolve([gal_gs, psf_gs]).drawImage(
                nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=np.float64,
            ).array
            j_dyn = np.asarray(jgs.Convolve([gal_j, psf_jgs_f64]).drawImage(
                nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64,
            ).array)
            j_256 = np.asarray(jgs.Convolve([gal_j, psf_f64_256], gsparams=gs_256).drawImage(
                nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64,
            ).array)
            bd_results.append({
                "bulge_frac": bf,
                "hlr_disc": hlr_d,
                "hlr_bulge": hlr_b,
                "dynamic_f64": compare_stamps(ref_im, j_dyn),
                "fft256_f64": compare_stamps(ref_im, j_256),
            })
    print("  B+D (Spergel+Exp) max(max/pk) dynamic_f64:",
          f"{max(r['dynamic_f64']['max_abs_over_peak'] for r in bd_results):.2e}",
          "fft256_f64:",
          f"{max(r['fft256_f64']['max_abs_over_peak'] for r in bd_results):.2e}", flush=True)

    # 2D. Sersic(n) in C++ GalSim vs JAX-GalSim exact matches (n=0.5, 1.0) and best-fit Spergel surrogate
    sersic_ns = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    sersic_surrogate = []
    for n_s in sersic_ns:
        for hlr in [0.3, 0.6, 1.0]:
            ref_im = galsim.Convolve([
                galsim.Sersic(n=n_s, half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                psf_gs,
            ]).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=np.float64).array

            entry = {"sersic_n": n_s, "hlr": hlr}
            # Exact identities for n=0.5 (Gaussian) and n=1.0 (Exponential)
            if abs(n_s - 0.5) < 1e-9:
                j_ex = np.asarray(jgs.Convolve([
                    jgs.Gaussian(half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                    psf_jgs_f64,
                ]).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64).array)
                entry["exact_match_type"] = "Gaussian"
                entry["exact_match"] = compare_stamps(ref_im, j_ex)
            elif abs(n_s - 1.0) < 1e-9:
                j_ex = np.asarray(jgs.Convolve([
                    jgs.Exponential(half_light_radius=hlr, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                    psf_jgs_f64,
                ]).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64).array)
                entry["exact_match_type"] = "Exponential"
                entry["exact_match"] = compare_stamps(ref_im, j_ex)

            # Best-fit Spergel surrogate (fit nu and hlr_spergel on the convolved stamp)
            def _render_spergel(nu_val, hlr_val):
                return np.asarray(jgs.Convolve([
                    jgs.Spergel(nu=float(nu_val), half_light_radius=float(hlr_val), flux=flux).shear(g1=g1, g2=g2).magnify(mu),
                    psf_f64_256,
                ], gsparams=gs_256).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64).array)

            nu_init = {0.5: 3.0, 1.0: 0.5, 1.5: 0.0, 2.0: -0.3, 3.0: -0.55, 4.0: -0.68}[n_s]
            opt = minimize(
                lambda x: float(np.sum((_render_spergel(x[0], x[1]) - ref_im) ** 2)),
                x0=np.array([nu_init, hlr]),
                bounds=[(-0.84, 3.99), (0.05, 3.0)],
                method="Nelder-Mead",
                options={"maxiter": 80, "xatol": 1e-3, "fatol": 1e-6},
            )
            best_nu, best_hlr = float(np.clip(opt.x[0], -0.84, 3.99)), float(np.clip(opt.x[1], 0.05, 3.0))
            best_im = _render_spergel(best_nu, best_hlr)
            entry["best_spergel_nu"] = best_nu
            entry["best_spergel_hlr"] = best_hlr
            entry["spergel_surrogate"] = compare_stamps(ref_im, best_im)
            sersic_surrogate.append(entry)
            ex_str = f"exact={entry['exact_match']['max_abs_over_peak']:.2e}" if "exact_match" in entry else "exact=MISSING"
            print(
                f"  Sersic n={n_s:.1f} hlr={hlr:.1f}\" | {ex_str:16s} | "
                f"best Spergel(nu={best_nu:+.2f}, hlr={best_hlr:.3f}) max/pk={entry['spergel_surrogate']['max_abs_over_peak']:.2e} "
                f"de1={entry['spergel_surrogate']['de1']:+.2e} dsig/sig={entry['spergel_surrogate']['dsigma_rel']:+.2e}",
                flush=True,
            )

    # Also store one pair of stamps (Exp hlr=0.5" + B+D + Sersic n=4 vs Spergel) for visual residual plots!
    sample_stamps = {}
    for label, gs_gal, jgs_gal in [
        ("exp_hlr0.5",
         galsim.Exponential(half_light_radius=0.5, flux=flux).shear(g1=g1, g2=g2).magnify(mu),
         jgs.Exponential(half_light_radius=0.5, flux=flux).shear(g1=g1, g2=g2).magnify(mu)),
        ("bd_spergel_exp",
         galsim.Add([galsim.Spergel(nu=-0.6, half_light_radius=0.3, flux=40.0), galsim.Exponential(half_light_radius=0.6, flux=60.0)]).shear(g1=g1, g2=g2).magnify(mu),
         jgs.Add([jgs.Spergel(nu=-0.6, half_light_radius=0.3, flux=40.0), jgs.Exponential(half_light_radius=0.6, flux=60.0)]).shear(g1=g1, g2=g2).magnify(mu)),
    ]:
        ref_im = galsim.Convolve([gs_gal, psf_gs]).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=np.float64).array
        j_im = np.asarray(jgs.Convolve([jgs_gal, psf_f64_256], gsparams=gs_256).drawImage(nx=STAMP_N, ny=STAMP_N, scale=MEGAMCAM_SCALE, offset=offset_px, method="fft", dtype=jnp.float64).array)
        sample_stamps[label] = {"ref": ref_im, "jgs": j_im}

    return {
        "exp_sweep": exp_results,
        "spergel_sweep": spergel_results,
        "bd_sweep": bd_results,
        "sersic_surrogate": sersic_surrogate,
        "_sample_stamps": sample_stamps,
    }


# ---------------------------------------------------------------------------
# Part 3: Gradients & Autodiff vs Finite-Difference / Metacal Shear Response
# ---------------------------------------------------------------------------

def adaptive_gaussian_moments_jax(img: jnp.ndarray, n_iter: int = 20) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure-JAX HSM/ngmix-like elliptical Gaussian-weighted adaptive moments.

    Returns (e1_distortion, e2_distortion, sigma_px) where
    e = (Mxx - Myy + 2i Mxy) / (Mxx + Myy), matching galsim.hsm.FindAdaptiveMom distortion e.
    """
    ny, nx = img.shape
    yy, xx = jnp.mgrid[0:ny, 0:nx].astype(img.dtype)
    xc = jnp.array((nx - 1) / 2.0, dtype=img.dtype)
    yc = jnp.array((ny - 1) / 2.0, dtype=img.dtype)
    # Initial circular Gaussian covariance M (in px^2)
    mxx = jnp.array(9.0, dtype=img.dtype)
    myy = jnp.array(9.0, dtype=img.dtype)
    mxy = jnp.array(0.0, dtype=img.dtype)

    def body(_, state):
        xc_, yc_, mxx_, myy_, mxy_ = state
        dx = xx - xc_
        dy = yy - yc_
        det = jnp.maximum(mxx_ * myy_ - mxy_ * mxy_, 1e-4)
        inv_xx = myy_ / det
        inv_yy = mxx_ / det
        inv_xy = -mxy_ / det
        q = dx * dx * inv_xx + 2.0 * dx * dy * inv_xy + dy * dy * inv_yy
        w = jnp.exp(-0.5 * q) * img
        wsum = jnp.sum(w)
        # Update centroid
        xc_new = xc_ + jnp.sum(w * dx) / wsum
        yc_new = yc_ + jnp.sum(w * dy) / wsum
        dx2 = xx - xc_new
        dy2 = yy - yc_new
        # Observed weighted second moments of (W * I)
        qxx = jnp.sum(w * dx2 * dx2) / wsum
        qyy = jnp.sum(w * dy2 * dy2) / wsum
        qxy = jnp.sum(w * dx2 * dy2) / wsum
        # For a Gaussian I ~ N(0, M) weighted by W ~ N(0, M), W*I ~ N(0, M/2),
        # so M_new = 2 * Q (HSM fixed-point relation: M_weight = M_gal => Q = (M^-1 + M^-1)^-1 = M/2)
        mxx_new = jnp.maximum(2.0 * qxx, 0.25)
        myy_new = jnp.maximum(2.0 * qyy, 0.25)
        mxy_new = 2.0 * qxy
        # Ensure positive-definite covariance
        max_mxy = 0.98 * jnp.sqrt(mxx_new * myy_new)
        mxy_new = jnp.clip(mxy_new, -max_mxy, max_mxy)
        return (xc_new, yc_new, mxx_new, myy_new, mxy_new)

    xc, yc, mxx, myy, mxy = jax.lax.fori_loop(0, n_iter, body, (xc, yc, mxx, myy, mxy))
    denom = mxx + myy
    e1 = (mxx - myy) / denom
    e2 = (2.0 * mxy) / denom
    sigma = jnp.power(jnp.maximum(mxx * myy - mxy * mxy, 1e-8), 0.25)
    return e1, e2, sigma


def distortion_to_reduced_shear_e(e1: jnp.ndarray, e2: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convert distortion chi=(1-q^2)/(1+q^2) to reduced-shear ellipticity g=(1-q)/(1+q)."""
    esq = e1 * e1 + e2 * e2
    fac = 1.0 / (1.0 + jnp.sqrt(jnp.maximum(1.0 - esq, 1e-12)))
    return e1 * fac, e2 * fac


def run_gradients(psf_arr: np.ndarray) -> dict:
    print("\n=== Part 3: Gradients & Autodiff vs FD/Metacal Shear Response ===", flush=True)
    fft_n = 128
    gs_fix = jgs.GSParams(minimum_fft_size=fft_n, maximum_fft_size=fft_n)
    psf_j = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float64), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=gs_fix,
    )
    psf_gs = galsim.InterpolatedImage(
        galsim.ImageD(psf_arr.copy(), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=galsim.Lanczos(3),
    )

    # 3A. d(stamp)/d(g1, g2, flux, hlr, dx, dy) against finite differences (both jgs and C++ galsim)
    param_names = ["g1", "g2", "flux", "hlr", "dx", "dy"]
    theta0 = jnp.array([0.15, -0.10, 100.0, 0.55, 0.25, -0.18], dtype=jnp.float64)

    def render_exp(theta):
        g1_, g2_, flux_, hlr_, dx_, dy_ = theta
        gal = jgs.Exponential(half_light_radius=hlr_, flux=flux_).shear(g1=g1_, g2=g2_).magnify(1.03)
        return jgs.Convolve([gal, psf_j], gsparams=gs_fix).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE, offset=(dx_, dy_), method="fft", dtype=jnp.float64,
        ).array

    def render_exp_gs(theta_np):
        g1_, g2_, flux_, hlr_, dx_, dy_ = [float(v) for v in theta_np]
        gal = galsim.Exponential(half_light_radius=hlr_, flux=flux_).shear(g1=g1_, g2=g2_).magnify(1.03)
        return galsim.Convolve([gal, psf_gs]).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE, offset=(dx_, dy_), method="fft", dtype=np.float64,
        ).array

    jac_fwd = np.asarray(jax.jit(jax.jacfwd(render_exp))(theta0))  # (48, 48, 6)
    jac_rev = np.asarray(jax.jit(jax.jacrev(render_exp))(theta0))  # (48, 48, 6)

    eps_vec = np.array([1e-6, 1e-6, 1e-4, 1e-6, 1e-6, 1e-6], dtype=np.float64)
    jac_fd_jgs = np.zeros_like(jac_fwd)
    jac_fd_gs = np.zeros_like(jac_fwd)
    theta0_np = np.asarray(theta0)
    for k in range(len(param_names)):
        step = np.zeros_like(theta0_np)
        step[k] = eps_vec[k]
        jac_fd_jgs[:, :, k] = (np.asarray(render_exp(jnp.asarray(theta0_np + step))) - np.asarray(render_exp(jnp.asarray(theta0_np - step)))) / (2.0 * eps_vec[k])
        jac_fd_gs[:, :, k] = (render_exp_gs(theta0_np + step) - render_exp_gs(theta0_np - step)) / (2.0 * eps_vec[k])

    grad_checks = []
    for k, name in enumerate(param_names):
        jf = jac_fwd[:, :, k]
        jr = jac_rev[:, :, k]
        jfd_j = jac_fd_jgs[:, :, k]
        jfd_g = jac_fd_gs[:, :, k]
        norm_jf = float(np.linalg.norm(jf))
        rec = {
            "param": name,
            "fwd_vs_rev_rel_l2": float(np.linalg.norm(jf - jr) / norm_jf),
            "ad_vs_jgs_fd_rel_l2": float(np.linalg.norm(jf - jfd_j) / norm_jf),
            "ad_vs_jgs_fd_max_rel": float(np.max(np.abs(jf - jfd_j)) / np.max(np.abs(jf))),
            "ad_vs_galsim_fd_rel_l2": float(np.linalg.norm(jf - jfd_g) / norm_jf),
            "ad_vs_galsim_fd_max_rel": float(np.max(np.abs(jf - jfd_g)) / np.max(np.abs(jf))),
        }
        grad_checks.append(rec)
        print(
            f"  dI/d{name:4s} | fwd-vs-rev={rec['fwd_vs_rev_rel_l2']:.2e} "
            f"| AD-vs-JGS_FD={rec['ad_vs_jgs_fd_rel_l2']:.2e} "
            f"| AD-vs-GalSim_FD={rec['ad_vs_galsim_fd_rel_l2']:.2e}",
            flush=True,
        )

    # 3B. Verify adaptive_gaussian_moments_jax against galsim.hsm.FindAdaptiveMom
    test_stamp = render_exp(theta0)
    e1_j, e2_j, sig_j = adaptive_gaussian_moments_jax(test_stamp)
    m_hsm = measure_hsm(np.asarray(test_stamp), MEGAMCAM_SCALE)
    moment_check = {
        "jax_e1": float(e1_j), "hsm_e1": m_hsm["e1"], "de1": float(e1_j) - m_hsm["e1"],
        "jax_e2": float(e2_j), "hsm_e2": m_hsm["e2"], "de2": float(e2_j) - m_hsm["e2"],
        "jax_sigma": float(sig_j), "hsm_sigma": m_hsm["sigma"], "dsigma": float(sig_j) - m_hsm["sigma"],
    }
    print(f"  JAX moments vs HSM: de1={moment_check['de1']:+.2e}, de2={moment_check['de2']:+.2e}, dsig={moment_check['dsigma']:+.2e}", flush=True)

    # 3C. Ensemble shear response: Autodiff through (render + measure) vs FD vs Metacalibration
    rng = np.random.default_rng(20261211)
    n_gal = 200
    # 100 pairs of 90-deg rotated galaxies for clean shape-noise cancellation in shear recovery
    n_pairs = n_gal // 2
    e_mag = rng.rayleigh(scale=0.18, size=n_pairs).clip(0.0, 0.55)
    phi = rng.uniform(0, np.pi, size=n_pairs)
    e1_int = np.concatenate([e_mag * np.cos(2 * phi), -e_mag * np.cos(2 * phi)])
    e2_int = np.concatenate([e_mag * np.sin(2 * phi), -e_mag * np.sin(2 * phi)])
    hlr_ens = np.tile(rng.uniform(0.25, 0.90, size=n_pairs), 2)
    bf_ens = np.tile(rng.uniform(0.0, 0.60, size=n_pairs), 2)
    flux_ens = np.tile(rng.uniform(60.0, 200.0, size=n_pairs), 2)
    dx_ens = np.tile(rng.uniform(-0.5, 0.5, size=n_pairs), 2)
    dy_ens = np.tile(rng.uniform(-0.5, 0.5, size=n_pairs), 2)

    gal_params = jnp.stack([e1_int, e2_int, hlr_ens, bf_ens, flux_ens, dx_ens, dy_ens], axis=-1)

    def render_bd_with_shear(p, g_ext):
        e1i, e2i, hlr_, bf_, flux_, dx_, dy_ = p
        gal = jgs.Add([
            jgs.Spergel(nu=-0.6, half_light_radius=0.5 * hlr_, flux=flux_ * bf_),
            jgs.Exponential(half_light_radius=hlr_, flux=flux_ * (1.0 - bf_)),
        ]).shear(g1=e1i, g2=e2i).shear(g1=g_ext[0], g2=g_ext[1])
        return jgs.Convolve([gal, psf_j], gsparams=gs_fix).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE, offset=(dx_, dy_), method="fft", dtype=jnp.float64,
        ).array

    def measure_g(img):
        e1d, e2d, _ = adaptive_gaussian_moments_jax(img)
        g1m, g2m = distortion_to_reduced_shear_e(e1d, e2d)
        return jnp.array([g1m, g2m])

    def render_and_measure(p, g_ext, noise_stamp):
        return measure_g(render_bd_with_shear(p, g_ext) + noise_stamp)

    # Also image-space Metacalibration reconvolution on an observed stamp (no knowledge of true profile!)
    def metacal_reconv_measure(obs_stamp, g_mcal, dilate_fac=1.025):
        # Deconvolve original PSF, apply shear g_mcal, reconvolve with dilated PSF (pure JAX-GalSim!)
        psf_dil = psf_j.dilate(dilate_fac)
        obs_ii = jgs.InterpolatedImage(
            jgs.Image(obs_stamp, scale=MEGAMCAM_SCALE),
            x_interpolant=jgs.Lanczos(3),
            gsparams=gs_fix,
        )
        sheared = jgs.Convolve([obs_ii, jgs.Deconvolve(psf_j)], gsparams=gs_fix).shear(g1=g_mcal[0], g2=g_mcal[1])
        reconv = jgs.Convolve([sheared, psf_dil], gsparams=gs_fix).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE, method="fft", dtype=jnp.float64,
        ).array
        return measure_g(reconv)

    g_zero = jnp.array([0.0, 0.0], dtype=jnp.float64)
    g_true = jnp.array([0.02, -0.015], dtype=jnp.float64)
    dg_small = 1e-4
    dg_mcal = 0.01

    v_ad = jax.jit(jax.vmap(jax.jacfwd(render_and_measure, argnums=1), in_axes=(0, None, 0)))
    v_meas = jax.jit(jax.vmap(render_and_measure, in_axes=(0, None, 0)))
    v_render = jax.jit(jax.vmap(render_bd_with_shear, in_axes=(0, None)))
    v_mcal_meas = jax.jit(jax.vmap(metacal_reconv_measure, in_axes=(0, None)))
    v_mcal_ad = jax.jit(jax.vmap(jax.jacfwd(metacal_reconv_measure, argnums=1), in_axes=(0, None)))

    # Warmup compile
    zeros_noise = jnp.zeros((n_gal, BENCH_STAMP_N, BENCH_STAMP_N), dtype=jnp.float64)
    _ = v_ad(gal_params, g_zero, zeros_noise).block_until_ready()
    _ = v_meas(gal_params, g_zero, zeros_noise).block_until_ready()
    _ = v_mcal_meas(v_render(gal_params, g_true), g_zero).block_until_ready()
    _ = v_mcal_ad(v_render(gal_params, g_true), g_zero).block_until_ready()

    shear_results = {}
    for case_name, noise_sigma in [("noiseless", 0.0), ("noisy_snr30", 0.35)]:
        if noise_sigma > 0:
            noise_arr = jnp.asarray(rng.normal(0.0, noise_sigma, size=(n_gal, BENCH_STAMP_N, BENCH_STAMP_N)))
        else:
            noise_arr = zeros_noise

        # 1. Exact autodiff through render + measure (at g=0 and at g=g_true)
        t0 = time.perf_counter()
        R_ad = np.asarray(v_ad(gal_params, g_zero, noise_arr).block_until_ready())  # (N, 2, 2)
        t_ad = time.perf_counter() - t0

        # 2. True-shear finite differences (4 renders: 1p, 1m, 2p, 2m) at dg=1e-4 and dg=0.01
        def fd_response(dg):
            t0_ = time.perf_counter()
            e_1p = np.asarray(v_meas(gal_params, jnp.array([dg, 0.0]), noise_arr).block_until_ready())
            e_1m = np.asarray(v_meas(gal_params, jnp.array([-dg, 0.0]), noise_arr).block_until_ready())
            e_2p = np.asarray(v_meas(gal_params, jnp.array([0.0, dg]), noise_arr).block_until_ready())
            e_2m = np.asarray(v_meas(gal_params, jnp.array([0.0, -dg]), noise_arr).block_until_ready())
            dt_ = time.perf_counter() - t0_
            R = np.stack([(e_1p - e_1m) / (2 * dg), (e_2p - e_2m) / (2 * dg)], axis=-1)
            return R, dt_

        R_fd_1e4, _ = fd_response(dg_small)
        R_fd_0p01, t_fd = fd_response(dg_mcal)

        # 3. Observed stamps at g_true
        obs_stamps = v_render(gal_params, g_true) + noise_arr
        e_obs = np.asarray(v_meas(gal_params, g_true, noise_arr).block_until_ready())

        # 4. Image-space Metacalibration (FD at dg=0.01 and AutoMetacal jacfwd at g=0)
        e_mcal_noshear = np.asarray(v_mcal_meas(obs_stamps, g_zero).block_until_ready())
        e_mcal_1p = np.asarray(v_mcal_meas(obs_stamps, jnp.array([dg_mcal, 0.0])).block_until_ready())
        e_mcal_1m = np.asarray(v_mcal_meas(obs_stamps, jnp.array([-dg_mcal, 0.0])).block_until_ready())
        e_mcal_2p = np.asarray(v_mcal_meas(obs_stamps, jnp.array([0.0, dg_mcal])).block_until_ready())
        e_mcal_2m = np.asarray(v_mcal_meas(obs_stamps, jnp.array([0.0, -dg_mcal])).block_until_ready())
        R_mcal_fd = np.stack([(e_mcal_1p - e_mcal_1m) / (2 * dg_mcal), (e_mcal_2p - e_mcal_2m) / (2 * dg_mcal)], axis=-1)
        R_mcal_ad = np.asarray(v_mcal_ad(obs_stamps, g_zero).block_until_ready())

        # Shear recovery g_hat = <R>^-1 <e>
        g_hat_ad = np.linalg.solve(R_ad.mean(axis=0), e_obs.mean(axis=0))
        g_hat_fd01 = np.linalg.solve(R_fd_0p01.mean(axis=0), e_obs.mean(axis=0))
        g_hat_mcal_fd = np.linalg.solve(R_mcal_fd.mean(axis=0), e_mcal_noshear.mean(axis=0))
        g_hat_mcal_ad = np.linalg.solve(R_mcal_ad.mean(axis=0), e_mcal_noshear.mean(axis=0))

        g_t = np.asarray(g_true)
        shear_results[case_name] = {
            "n_gal": n_gal,
            "noise_sigma": noise_sigma,
            "mean_R_ad": R_ad.mean(axis=0).tolist(),
            "mean_R_fd_1e4": R_fd_1e4.mean(axis=0).tolist(),
            "mean_R_fd_0p01": R_fd_0p01.mean(axis=0).tolist(),
            "mean_R_mcal_fd": R_mcal_fd.mean(axis=0).tolist(),
            "mean_R_mcal_ad": R_mcal_ad.mean(axis=0).tolist(),
            "per_gal_max_abs_R_ad_vs_fd1e4": float(np.max(np.abs(R_ad - R_fd_1e4))),
            "per_gal_rms_R_ad_vs_fd1e4": float(np.sqrt(np.mean((R_ad - R_fd_1e4) ** 2))),
            "per_gal_max_abs_R_ad_vs_fd0p01": float(np.max(np.abs(R_ad - R_fd_0p01))),
            "per_gal_rms_R_ad_vs_fd0p01": float(np.sqrt(np.mean((R_ad - R_fd_0p01) ** 2))),
            "per_gal_rms_mcal_ad_vs_fd0p01": float(np.sqrt(np.mean((R_mcal_ad - R_mcal_fd) ** 2))),
            "g_true": g_t.tolist(),
            "g_hat_ad": g_hat_ad.tolist(),
            "g_hat_fd01": g_hat_fd01.tolist(),
            "g_hat_mcal_fd": g_hat_mcal_fd.tolist(),
            "g_hat_mcal_ad": g_hat_mcal_ad.tolist(),
            "m_bias_ad": ((g_hat_ad - g_t) / g_t).tolist(),
            "m_bias_fd01": ((g_hat_fd01 - g_t) / g_t).tolist(),
            "m_bias_mcal_fd": ((g_hat_mcal_fd - g_t) / g_t).tolist(),
            "m_bias_mcal_ad": ((g_hat_mcal_ad - g_t) / g_t).tolist(),
            "time_ad_s": float(t_ad),
            "time_fd4_s": float(t_fd),
            # Per-galaxy arrays for scatter plot (noiseless only)
            "_R11_ad": R_ad[:, 0, 0].tolist() if case_name == "noiseless" else [],
            "_R11_fd01": R_fd_0p01[:, 0, 0].tolist() if case_name == "noiseless" else [],
            "_R11_mcal_ad": R_mcal_ad[:, 0, 0].tolist() if case_name == "noiseless" else [],
            "_R11_mcal_fd": R_mcal_fd[:, 0, 0].tolist() if case_name == "noiseless" else [],
        }
        sr = shear_results[case_name]
        print(
            f"  [{case_name}] <R11>: AD={sr['mean_R_ad'][0][0]:.5f}, FD(1e-4)={sr['mean_R_fd_1e4'][0][0]:.5f}, "
            f"FD(0.01)={sr['mean_R_fd_0p01'][0][0]:.5f}, McalAD={sr['mean_R_mcal_ad'][0][0]:.5f}, McalFD={sr['mean_R_mcal_fd'][0][0]:.5f}",
            flush=True,
        )
        print(
            f"    per-gal RMS(AD-FD1e-4)={sr['per_gal_rms_R_ad_vs_fd1e4']:.2e}, "
            f"RMS(AD-FD0.01)={sr['per_gal_rms_R_ad_vs_fd0p01']:.2e} | "
            f"m_bias(AD)={sr['m_bias_ad'][0]:+.2e},{sr['m_bias_ad'][1]:+.2e} | "
            f"t_AD={t_ad:.3f}s vs t_FD4={t_fd:.3f}s",
            flush=True,
        )

    return {
        "pixel_jacobian": grad_checks,
        "moment_check": moment_check,
        "shear_response": shear_results,
        "_jac_sample": {"fwd": jac_fwd, "fd_gs": jac_fd_gs},
    }


# ---------------------------------------------------------------------------
# Part 4A: CPU Throughput (C++ GalSim vs JAX-GalSim vmap)
# ---------------------------------------------------------------------------

_WORKER_PSF = None


def _init_galsim_worker(psf_arr: np.ndarray):
    global _WORKER_PSF
    _WORKER_PSF = galsim.InterpolatedImage(
        galsim.ImageD(psf_arr.copy(), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=galsim.Lanczos(3),
    )


def _galsim_chunk(args):
    profile, hlrs, g1s, g2s, mus, fluxes, dxs, dys, bfs = args
    psf = _WORKER_PSF
    acc = 0.0
    for i in range(len(hlrs)):
        if profile == "exp":
            gal = galsim.Exponential(half_light_radius=float(hlrs[i]), flux=float(fluxes[i]))
        else:
            bf = float(bfs[i])
            gal = galsim.Add([
                galsim.Spergel(nu=-0.6, half_light_radius=0.5 * float(hlrs[i]), flux=float(fluxes[i]) * bf),
                galsim.Exponential(half_light_radius=float(hlrs[i]), flux=float(fluxes[i]) * (1.0 - bf)),
            ])
        gal = gal.shear(g1=float(g1s[i]), g2=float(g2s[i])).magnify(float(mus[i]))
        im = galsim.Convolve([gal, psf]).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE,
            offset=(float(dxs[i]), float(dys[i])), method="fft", dtype=np.float32,
        )
        acc += float(im.array[BENCH_STAMP_N // 2, BENCH_STAMP_N // 2])
    return acc


def bench_galsim_cpu(psf_arr: np.ndarray, profile: str, n_gal: int, n_cores: int) -> dict:
    rng = np.random.default_rng(777)
    hlrs = rng.uniform(0.25, 0.90, size=n_gal)
    g1s = rng.uniform(-0.25, 0.25, size=n_gal)
    g2s = rng.uniform(-0.25, 0.25, size=n_gal)
    mus = rng.uniform(0.95, 1.05, size=n_gal)
    fluxes = rng.uniform(50.0, 200.0, size=n_gal)
    dxs = rng.uniform(-0.5, 0.5, size=n_gal)
    dys = rng.uniform(-0.5, 0.5, size=n_gal)
    bfs = rng.uniform(0.1, 0.6, size=n_gal)

    if n_cores == 1:
        _init_galsim_worker(psf_arr)
        t0 = time.perf_counter()
        _galsim_chunk((profile, hlrs, g1s, g2s, mus, fluxes, dxs, dys, bfs))
        dt = time.perf_counter() - t0
    else:
        n_chunks = n_cores * 4
        splits = np.array_split(np.arange(n_gal), n_chunks)
        tasks = [
            (profile, hlrs[idx], g1s[idx], g2s[idx], mus[idx], fluxes[idx], dxs[idx], dys[idx], bfs[idx])
            for idx in splits
        ]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_cores, initializer=_init_galsim_worker, initargs=(psf_arr,)) as pool:
            # tiny warmup so pool processes are ready before timing
            t0 = time.perf_counter()
            pool.map(_galsim_chunk, tasks)
            dt = time.perf_counter() - t0
    rate = n_gal / dt
    print(f"  C++ GalSim ({profile:3s}) | cores={n_cores:2d} | N={n_gal:7d} | dt={dt:6.2f}s | {rate:8.1f} stamps/s", flush=True)
    return {
        "backend": "galsim_cpp",
        "device": f"cpu_{n_cores}c",
        "n_cores": n_cores,
        "profile": profile,
        "dtype": "float64_fft_float32_out",
        "fft_size": "dynamic",
        "n_gal": n_gal,
        "compile_s": 0.0,
        "elapsed_s": float(dt),
        "stamps_per_s": float(rate),
    }


def bench_jax_cpu(psf_arr: np.ndarray, profile: str, dtype_str: str, fft_n: int, n_gal: int, batch_size: int = 1024) -> dict:
    dtype = jnp.float64 if dtype_str == "float64" else jnp.float32
    gs_fix = jgs.GSParams(minimum_fft_size=fft_n, maximum_fft_size=fft_n)
    psf_j = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=dtype), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=gs_fix,
    )

    def draw_one(hlr, g1, g2, mu, flux, dx, dy, bf):
        if profile == "exp":
            gal = jgs.Exponential(half_light_radius=hlr, flux=flux)
        else:
            gal = jgs.Add([
                jgs.Spergel(nu=-0.6, half_light_radius=0.5 * hlr, flux=flux * bf),
                jgs.Exponential(half_light_radius=hlr, flux=flux * (1.0 - bf)),
            ])
        gal = gal.shear(g1=g1, g2=g2).magnify(mu)
        return jgs.Convolve([gal, psf_j], gsparams=gs_fix).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE,
            offset=(dx, dy), method="fft", dtype=dtype,
        ).array

    draw_batch = jax.jit(jax.vmap(draw_one))

    rng = np.random.default_rng(777)
    n_batches = max(1, n_gal // batch_size)
    actual_n = n_batches * batch_size
    hlrs = jnp.asarray(rng.uniform(0.25, 0.90, size=(n_batches, batch_size)), dtype=dtype)
    g1s = jnp.asarray(rng.uniform(-0.25, 0.25, size=(n_batches, batch_size)), dtype=dtype)
    g2s = jnp.asarray(rng.uniform(-0.25, 0.25, size=(n_batches, batch_size)), dtype=dtype)
    mus = jnp.asarray(rng.uniform(0.95, 1.05, size=(n_batches, batch_size)), dtype=dtype)
    fluxes = jnp.asarray(rng.uniform(50.0, 200.0, size=(n_batches, batch_size)), dtype=dtype)
    dxs = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_batches, batch_size)), dtype=dtype)
    dys = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_batches, batch_size)), dtype=dtype)
    bfs = jnp.asarray(rng.uniform(0.1, 0.6, size=(n_batches, batch_size)), dtype=dtype)

    # Compile warmup
    t_c0 = time.perf_counter()
    _ = draw_batch(hlrs[0], g1s[0], g2s[0], mus[0], fluxes[0], dxs[0], dys[0], bfs[0]).block_until_ready()
    compile_s = time.perf_counter() - t_c0

    # Steady state
    t0 = time.perf_counter()
    acc = 0.0
    for b in range(n_batches):
        out = draw_batch(hlrs[b], g1s[b], g2s[b], mus[b], fluxes[b], dxs[b], dys[b], bfs[b]).block_until_ready()
        acc += float(out[0, BENCH_STAMP_N // 2, BENCH_STAMP_N // 2])
    dt = time.perf_counter() - t0
    rate = actual_n / dt
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    print(
        f"  JAX-GalSim CPU ({profile:3s}, {dtype_str}, fft={fft_n:3d}) | cpus={n_cpus:2d} | "
        f"N={actual_n:7d} | compile={compile_s:5.2f}s | dt={dt:6.2f}s | {rate:8.1f} stamps/s",
        flush=True,
    )
    return {
        "backend": "jax_galsim_vmap",
        "device": f"cpu_{n_cpus}c",
        "n_cores": n_cpus,
        "profile": profile,
        "dtype": dtype_str,
        "fft_size": fft_n,
        "batch_size": batch_size,
        "n_gal": actual_n,
        "compile_s": float(compile_s),
        "elapsed_s": float(dt),
        "stamps_per_s": float(rate),
    }


def main():
    out_dir = Path("validation/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    psf_arr = make_megacam_psf_array()

    inv = run_inventory(psf_arr)
    agr = run_agreement(psf_arr)
    sample_stamps = agr.pop("_sample_stamps")
    grd = run_gradients(psf_arr)
    jac_sample = grd.pop("_jac_sample")

    print("\n=== Part 4A: CPU Throughput Benchmarks ===", flush=True)
    cpu_bench = []
    # C++ GalSim: 1, 4, 16 cores
    cpu_bench.append(bench_galsim_cpu(psf_arr, "exp", 10_000, 1))
    cpu_bench.append(bench_galsim_cpu(psf_arr, "exp", 10_000, 4))
    cpu_bench.append(bench_galsim_cpu(psf_arr, "exp", 100_000, 16))
    cpu_bench.append(bench_galsim_cpu(psf_arr, "exp", 1_000_000, 16))
    cpu_bench.append(bench_galsim_cpu(psf_arr, "bd", 10_000, 1))
    cpu_bench.append(bench_galsim_cpu(psf_arr, "bd", 100_000, 16))

    # JAX-GalSim vmap on CPU (uses all SLURM_CPUS_PER_TASK via XLA Eigen threads)
    cpu_bench.append(bench_jax_cpu(psf_arr, "exp", "float64", 64, 10_240, batch_size=512))
    cpu_bench.append(bench_jax_cpu(psf_arr, "exp", "float32", 64, 10_240, batch_size=512))
    cpu_bench.append(bench_jax_cpu(psf_arr, "exp", "float64", 128, 10_240, batch_size=512))
    cpu_bench.append(bench_jax_cpu(psf_arr, "exp", "float32", 128, 10_240, batch_size=512))
    cpu_bench.append(bench_jax_cpu(psf_arr, "bd", "float64", 128, 10_240, batch_size=512))
    cpu_bench.append(bench_jax_cpu(psf_arr, "bd", "float32", 128, 10_240, batch_size=512))
    # Also run 100k for fastest JAX CPU config if fast enough
    fastest_cpu = max(
        [r for r in cpu_bench if r["backend"] == "jax_galsim_vmap" and r["profile"] == "exp"],
        key=lambda r: r["stamps_per_s"],
    )
    if fastest_cpu["stamps_per_s"] > 500:
        cpu_bench.append(bench_jax_cpu(psf_arr, "exp", fastest_cpu["dtype"], fastest_cpu["fft_size"], 102_400, batch_size=1024))

    payload = {
        "env": {
            "galsim_version": galsim.__version__,
            "jax_version": jax.__version__,
            "jax_galsim_version": jgs.__version__,
            "cpus": int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
            "host": os.uname().nodename,
        },
        "inventory": inv,
        "agreement": agr,
        "gradients": grd,
        "cpu_throughput": cpu_bench,
    }
    (out_dir / "render_audit_cpu.json").write_text(json.dumps(payload, indent=2))
    np.savez_compressed(
        out_dir / "render_audit_arrays.npz",
        psf_arr=psf_arr,
        exp_ref=sample_stamps["exp_hlr0.5"]["ref"],
        exp_jgs=sample_stamps["exp_hlr0.5"]["jgs"],
        bd_ref=sample_stamps["bd_spergel_exp"]["ref"],
        bd_jgs=sample_stamps["bd_spergel_exp"]["jgs"],
        jac_fwd=jac_sample["fwd"],
        jac_fd_gs=jac_sample["fd_gs"],
    )
    print("\nSaved validation/results/render_audit_cpu.json and validation/results/render_audit_arrays.npz", flush=True)


if __name__ == "__main__":
    main()
