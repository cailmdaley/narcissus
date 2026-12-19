"""GPU throughput benchmark for JAX-GalSim vmap on Narval MIG (a100_1g.5gb:1)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import galsim
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax_galsim as jgs

MEGAMCAM_SCALE = 0.187
PSF_OVERSAMP_SCALE = 0.187 * 0.7
BENCH_STAMP_N = 48


def make_megacam_psf_array(n: int = 45, scale: float = PSF_OVERSAMP_SCALE) -> np.ndarray:
    core = galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92).shear(g1=0.02, g2=-0.015)
    wing = galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08).shear(g1=-0.01, g2=0.01)
    im = (core + wing).drawImage(nx=n, ny=n, scale=scale, method="no_pixel", dtype=np.float64)
    arr = im.array.astype(np.float64)
    arr /= arr.sum()
    return arr


def bench_gpu(psf_arr: np.ndarray, profile: str, dtype_str: str, fft_n: int, n_gal: int, batch_size: int, psf_kind: str = "interp") -> dict:
    dtype = jnp.float64 if dtype_str == "float64" else jnp.float32
    gs_fix = jgs.GSParams(minimum_fft_size=fft_n, maximum_fft_size=fft_n)
    if psf_kind == "interp":
        psf_j = jgs.InterpolatedImage(
            jgs.Image(jnp.asarray(psf_arr, dtype=dtype), scale=PSF_OVERSAMP_SCALE),
            x_interpolant=jgs.Lanczos(3),
            gsparams=gs_fix,
        )
    else:
        psf_j = jgs.Moffat(beta=3.5, fwhm=0.65, flux=1.0, gsparams=gs_fix).shear(g1=0.02, g2=-0.015)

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

    # Return scalar reduction per batch so host sync does not dominate timing
    def draw_batch_reduce(hlr, g1, g2, mu, flux, dx, dy, bf):
        stamps = jax.vmap(draw_one)(hlr, g1, g2, mu, flux, dx, dy, bf)
        return jnp.sum(stamps[:, BENCH_STAMP_N // 2, BENCH_STAMP_N // 2])

    fn = jax.jit(draw_batch_reduce)

    rng = np.random.default_rng(777)
    n_batches = max(1, n_gal // batch_size)
    actual_n = n_batches * batch_size
    # Generate one pool of batch_size parameters and loop over chunks (keeps device param RAM tiny too)
    n_pool = min(n_batches, 64)
    hlrs = jnp.asarray(rng.uniform(0.25, 0.90, size=(n_pool, batch_size)), dtype=dtype)
    g1s = jnp.asarray(rng.uniform(-0.25, 0.25, size=(n_pool, batch_size)), dtype=dtype)
    g2s = jnp.asarray(rng.uniform(-0.25, 0.25, size=(n_pool, batch_size)), dtype=dtype)
    mus = jnp.asarray(rng.uniform(0.95, 1.05, size=(n_pool, batch_size)), dtype=dtype)
    fluxes = jnp.asarray(rng.uniform(50.0, 200.0, size=(n_pool, batch_size)), dtype=dtype)
    dxs = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_pool, batch_size)), dtype=dtype)
    dys = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_pool, batch_size)), dtype=dtype)
    bfs = jnp.asarray(rng.uniform(0.1, 0.6, size=(n_pool, batch_size)), dtype=dtype)

    # Compile warmup
    t_c0 = time.perf_counter()
    _ = fn(hlrs[0], g1s[0], g2s[0], mus[0], fluxes[0], dxs[0], dys[0], bfs[0]).block_until_ready()
    compile_s = time.perf_counter() - t_c0

    # Steady state
    t0 = time.perf_counter()
    acc = jnp.array(0.0, dtype=dtype)
    for b in range(n_batches):
        j = b % n_pool
        acc = acc + fn(hlrs[j], g1s[j], g2s[j], mus[j], fluxes[j], dxs[j], dys[j], bfs[j])
    acc.block_until_ready()
    dt = time.perf_counter() - t0
    rate = actual_n / dt
    print(
        f"  JAX-GalSim GPU ({profile:3s}, psf={psf_kind:6s}, {dtype_str}, fft={fft_n:3d}, bs={batch_size:3d}) | "
        f"N={actual_n:7d} | compile={compile_s:5.2f}s | dt={dt:6.3f}s | {rate:10.1f} stamps/s",
        flush=True,
    )
    return {
        "backend": "jax_galsim_vmap",
        "device": "gpu_a100_1g.5gb",
        "profile": profile,
        "psf_kind": psf_kind,
        "dtype": dtype_str,
        "fft_size": fft_n,
        "batch_size": batch_size,
        "n_gal": actual_n,
        "compile_s": float(compile_s),
        "elapsed_s": float(dt),
        "stamps_per_s": float(rate),
    }


def bench_gpu_autodiff_response(psf_arr: np.ndarray, n_gal: int = 10_240, batch_size: int = 512) -> dict:
    """Measure throughput of render + adaptive moments + jacfwd shear response on GPU."""
    dtype = jnp.float32
    fft_n = 128
    gs_fix = jgs.GSParams(minimum_fft_size=fft_n, maximum_fft_size=fft_n)
    psf_j = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=dtype), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=gs_fix,
    )
    yy, xx = jnp.mgrid[0:BENCH_STAMP_N, 0:BENCH_STAMP_N].astype(dtype)
    c0 = jnp.array((BENCH_STAMP_N - 1) / 2.0, dtype=dtype)

    def moments_g(img):
        def body(_, st):
            xc, yc, mxx, myy, mxy = st
            dx, dy = xx - xc, yy - yc
            det = jnp.maximum(mxx * myy - mxy * mxy, 1e-4)
            q = (dx * dx * myy - 2.0 * dx * dy * mxy + dy * dy * mxx) / det
            w = jnp.exp(-0.5 * q) * img
            ws = jnp.sum(w)
            xc2 = xc + jnp.sum(w * dx) / ws
            yc2 = yc + jnp.sum(w * dy) / ws
            dx2, dy2 = xx - xc2, yy - yc2
            mxx2 = jnp.maximum(2.0 * jnp.sum(w * dx2 * dx2) / ws, 0.25)
            myy2 = jnp.maximum(2.0 * jnp.sum(w * dy2 * dy2) / ws, 0.25)
            mxy2 = 2.0 * jnp.sum(w * dx2 * dy2) / ws
            lim = 0.98 * jnp.sqrt(mxx2 * myy2)
            return (xc2, yc2, mxx2, myy2, jnp.clip(mxy2, -lim, lim))
        _, _, mxx, myy, mxy = jax.lax.fori_loop(0, 15, body, (c0, c0, jnp.array(9.0, dtype=dtype), jnp.array(9.0, dtype=dtype), jnp.array(0.0, dtype=dtype)))
        den = mxx + myy
        e1, e2 = (mxx - myy) / den, 2.0 * mxy / den
        fac = 1.0 / (1.0 + jnp.sqrt(jnp.maximum(1.0 - e1 * e1 - e2 * e2, 1e-12)))
        return jnp.array([e1 * fac, e2 * fac])

    def single_meas(hlr, g1i, g2i, flux, dx, dy, g_ext):
        gal = jgs.Exponential(half_light_radius=hlr, flux=flux).shear(g1=g1i, g2=g2i).shear(g1=g_ext[0], g2=g_ext[1])
        img = jgs.Convolve([gal, psf_j], gsparams=gs_fix).drawImage(
            nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE, offset=(dx, dy), method="fft", dtype=dtype,
        ).array
        return moments_g(img)

    g_zero = jnp.zeros(2, dtype=dtype)
    fn_ad = jax.jit(jax.vmap(jax.jacfwd(single_meas, argnums=6), in_axes=(0, 0, 0, 0, 0, 0, None)))

    rng = np.random.default_rng(777)
    n_batches = n_gal // batch_size
    actual_n = n_batches * batch_size
    hlrs = jnp.asarray(rng.uniform(0.25, 0.90, size=(n_batches, batch_size)), dtype=dtype)
    g1s = jnp.asarray(rng.uniform(-0.25, 0.25, size=(n_batches, batch_size)), dtype=dtype)
    g2s = jnp.asarray(rng.uniform(-0.25, 0.25, size=(n_batches, batch_size)), dtype=dtype)
    fluxes = jnp.asarray(rng.uniform(50.0, 200.0, size=(n_batches, batch_size)), dtype=dtype)
    dxs = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_batches, batch_size)), dtype=dtype)
    dys = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_batches, batch_size)), dtype=dtype)

    t_c0 = time.perf_counter()
    _ = fn_ad(hlrs[0], g1s[0], g2s[0], fluxes[0], dxs[0], dys[0], g_zero).block_until_ready()
    compile_s = time.perf_counter() - t_c0

    t0 = time.perf_counter()
    acc = jnp.zeros((2, 2), dtype=dtype)
    for b in range(n_batches):
        acc = acc + jnp.mean(fn_ad(hlrs[b], g1s[b], g2s[b], fluxes[b], dxs[b], dys[b], g_zero), axis=0)
    acc.block_until_ready()
    dt = time.perf_counter() - t0
    rate = actual_n / dt
    print(f"  JAX-GalSim GPU AD render+moments+jacfwd (exp, float32, fft=128) | N={actual_n} | compile={compile_s:.2f}s | dt={dt:.3f}s | {rate:.1f} gal/s", flush=True)
    return {
        "task": "render_moments_jacfwd_response",
        "device": "gpu_a100_1g.5gb",
        "dtype": "float32",
        "fft_size": 128,
        "n_gal": actual_n,
        "compile_s": float(compile_s),
        "elapsed_s": float(dt),
        "stamps_per_s": float(rate),
    }


def main():
    devs = jax.devices()
    print("JAX devices:", devs, flush=True)
    gpu_info = [str(d) + " / " + getattr(d, "device_kind", "unknown") for d in devs]
    assert any(d.platform == "gpu" for d in devs), f"Expected GPU device, got {devs}"

    psf_arr = make_megacam_psf_array()
    results = []

    # InterpolatedImage k-interpolation uses a 2D Quintic stencil inside vmap (~2 MB/stamp at fft=64 f32),
    # so size batches to fit comfortably inside the 4.86 GiB a100_1g.5gb MIG slice.
    configs = [
        ("exp", "interp", "float32", 64, 102_400, 256),
        ("exp", "interp", "float32", 64, 1_000_448, 256),
        ("exp", "interp", "float64", 64, 102_400, 128),
        ("exp", "interp", "float64", 64, 1_000_448, 128),
        ("exp", "interp", "float32", 128, 102_400, 128),
        ("exp", "interp", "float32", 128, 1_000_448, 128),
        ("exp", "interp", "float64", 128, 102_400, 64),
        ("bd", "interp", "float32", 128, 102_400, 128),
        ("bd", "interp", "float64", 128, 102_400, 64),
        # Compare analytic Moffat PSF (no 2D k-interpolant stencil!)
        ("exp", "moffat", "float32", 128, 1_000_448, 512),
        ("exp", "moffat", "float64", 128, 1_000_448, 256),
    ]
    out_dir = Path("validation/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    for profile, psf_kind, dtype_str, fft_n, n_gal, bs in configs:
        results.append(bench_gpu(psf_arr, profile, dtype_str, fft_n, n_gal, bs, psf_kind=psf_kind))
        (out_dir / "render_audit_gpu.json").write_text(json.dumps({
            "env": {
                "galsim_version": galsim.__version__,
                "jax_version": jax.__version__,
                "jax_galsim_version": jgs.__version__,
                "devices": gpu_info,
                "host": os.uname().nodename,
            },
            "gpu_throughput": results,
        }, indent=2))

    ad_bench = bench_gpu_autodiff_response(psf_arr, n_gal=10_240, batch_size=64)

    payload = {
        "env": {
            "galsim_version": galsim.__version__,
            "jax_version": jax.__version__,
            "jax_galsim_version": jgs.__version__,
            "devices": gpu_info,
            "host": os.uname().nodename,
        },
        "gpu_throughput": results,
        "gpu_autodiff_response": ad_bench,
    }
    (out_dir / "render_audit_gpu.json").write_text(json.dumps(payload, indent=2))
    print("\nSaved validation/results/render_audit_gpu.json", flush=True)


if __name__ == "__main__":
    main()
