"""UNIONS-scale wall-time and peak-memory benchmark for `stream_born_lensing_from_key`.

Runs in a fresh Python process for uncontaminated Linux VmHWM / ru_maxrss peak RSS,
and writes a JSON summary to `validation/results/stream_key_bench.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import lensing, sht


def _vmhwm_kib() -> int:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    raise RuntimeError("VmHWM not found in /proc/self/status")


def _ru_maxrss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nshells", type=int, default=54)
    p.add_argument("--lmax", type=int, default=8192)
    p.add_argument("--ncorr", type=int, default=3)
    p.add_argument("--ncorr-full-below-ell", type=int, default=50)
    p.add_argument("--grid", choices=["GL", "healpix"], default="GL")
    p.add_argument("--nside", type=int, default=4096)
    p.add_argument("--gl-oversample", type=float, default=1.5)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--nbins", type=int, default=4)
    p.add_argument("--mode", choices=["jit", "eager"], default="jit")
    p.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "32")))
    p.add_argument("--out", type=str, default="validation/results/stream_key_bench.json")
    args = p.parse_args()

    rdtype = jnp.float32 if args.dtype == "float32" else jnp.float64
    itemsize = 4 if args.dtype == "float32" else 8
    n_shells = args.nshells
    lmax = args.lmax
    ncorr = args.ncorr
    l_cut = args.ncorr_full_below_ell
    nthreads = args.nthreads

    # Smooth SPD shell spectra: full below l_cut, banded to lag ncorr above l_cut
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[2:] = 2e-4 / (ell[2:] + 20.0) ** 1.3
    gls_np = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            lag = abs(i - j)
            corr = np.exp(-0.7 * lag) * np.exp(-lag * ell / (3.0 * lmax))
            if lag <= ncorr:
                gls_np[i, j] = corr * base
            elif l_cut > 0:
                gls_np[i, j, :l_cut] = corr[:l_cut] * base[:l_cut]

    gls = jnp.asarray(gls_np, dtype=jnp.float64)
    del gls_np

    om0 = 0.315
    z_eff = jnp.linspace(0.03, 3.0, n_shells, dtype=jnp.float64)
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
    edges = lensing.shell_cells(chi)
    w_lens = (edges[1:] - edges[:-1]) * h_over_h0

    chi_src = jnp.linspace(0.03, float(chi[-1]) * 0.95, 120, dtype=jnp.float64)
    centers = jnp.linspace(0.2, 0.8, args.nbins, dtype=jnp.float64) * chi[-1]
    nz_bins = jnp.exp(-0.5 * ((chi_src[None, :] - centers[:, None]) / (0.12 * chi[-1])) ** 2)

    def run_once(key):
        return lensing.stream_born_lensing_from_key(
            gls,
            key,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            ncorr=ncorr,
            ncorr_full_below_ell=l_cut,
            nside=args.nside if args.grid == "healpix" else None,
            lmax=lmax,
            grid=args.grid,
            gl_oversample=args.gl_oversample,
            dtype=rdtype,
            chi_sources=chi_src,
            nz_weights=nz_bins,
            checkpoint=True,
            nthreads=nthreads,
        ).kappa_sources

    def _rms(arr: jax.Array) -> float:
        # Reduce one bin at a time so diagnostics never allocate a full float64 copy.
        sq_sum = sum(float(jnp.sum(arr[b] * arr[b])) for b in range(arr.shape[0]))
        return float(np.sqrt(sq_sum / arr.size))

    key0 = jax.random.PRNGKey(0)
    key1 = jax.random.PRNGKey(1)

    if args.mode == "jit":
        fn = jax.jit(run_once)
        t0 = time.perf_counter()
        y0 = fn(key0)
        y0.block_until_ready()
        t_compile_and_run = time.perf_counter() - t0
        out_shape = list(y0.shape)
        out_rms_0 = _rms(y0)
        del y0

        t0 = time.perf_counter()
        y1 = fn(key1)
        y1.block_until_ready()
        t_run = time.perf_counter() - t0
        out_rms_1 = _rms(y1)
        del y1
    else:
        t0 = time.perf_counter()
        y0 = run_once(key0)
        y0.block_until_ready()
        t_compile_and_run = time.perf_counter() - t0
        out_shape = list(y0.shape)
        out_rms_0 = _rms(y0)
        del y0

        t0 = time.perf_counter()
        y1 = run_once(key1)
        y1.block_until_ready()
        t_run = time.perf_counter() - t0
        out_rms_1 = _rms(y1)
        del y1

    vmhwm_kib = _vmhwm_kib()
    ru_maxrss_kib = _ru_maxrss_kib()
    nalm = sht.nalm(lmax)
    n_real = 2 * nalm - lmax - 1
    latents_gb = n_shells * n_real * itemsize / 1e9
    alms_gb = n_shells * nalm * (2 * itemsize) / 1e9
    ring_gb = (ncorr + 1) * nalm * (2 * itemsize) / 1e9

    res = {
        "nshells": n_shells,
        "lmax": lmax,
        "ncorr": ncorr,
        "ncorr_full_below_ell": l_cut,
        "grid": args.grid,
        "gl_oversample": args.gl_oversample,
        "dtype": args.dtype,
        "nbins": args.nbins,
        "mode": args.mode,
        "nthreads": nthreads,
        "output_shape": out_shape,
        "kappa_rms_key0": out_rms_0,
        "kappa_rms_key1": out_rms_1,
        "t_compile_and_run_s": t_compile_and_run,
        "t_run_s": t_run,
        "peak_rss_vmhwm_gib": vmhwm_kib / (1024.0 * 1024.0),
        "peak_rss_vmhwm_gb": vmhwm_kib * 1024.0 / 1e9,
        "peak_rss_ru_maxrss_gib": ru_maxrss_kib / (1024.0 * 1024.0),
        "peak_rss_ru_maxrss_gb": ru_maxrss_kib * 1024.0 / 1e9,
        "ring_buffer_gb": ring_gb,
        "materialized_latents_plus_alms_gb": latents_gb + alms_gb,
        "baseline_materialized_peak_gb": 58.0,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
