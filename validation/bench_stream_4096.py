"""Verify streaming checkpointed value_and_grad memory and runtime on merged main.

Runs in a fresh Python process per invocation for uncontaminated Linux VmHWM peak RSS.
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht


def _peak_rss_mb() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    raise RuntimeError("VmHWM not found in /proc/self/status")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nside", type=int, default=4096)
    p.add_argument("--lmax", type=int, default=8192)
    p.add_argument("--nshells", type=int, default=20)
    p.add_argument("--ncorr", type=int, default=3)
    p.add_argument("--grid", choices=["healpix", "GL"], default="GL")
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--nthreads", type=int, default=32)
    args = p.parse_args()

    rdtype = jnp.float32 if args.dtype == "float32" else jnp.float64
    nside = args.nside
    lmax = args.lmax
    n_shells = args.nshells
    ncorr = args.ncorr
    nthreads = args.nthreads

    # Smooth positive-definite shell spectra matching bench_scaling.py
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    gls_np = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(max(0, i - ncorr), min(n_shells, i + ncorr + 1)):
            lag = abs(i - j)
            gls_np[i, j] = np.exp(-0.7 * lag) * np.exp(-lag * ell / (3.0 * lmax)) * base

    gls = jnp.asarray(gls_np, dtype=jnp.float64)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T).astype(rdtype)
    z_eff = jnp.linspace(0.08, 1.5, n_shells, dtype=jnp.float64)
    w_lens = jnp.full((n_shells,), 1.5 / n_shells, dtype=jnp.float64)
    om0 = 0.315
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)

    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(42)
    latents = jnp.asarray(
        rng.standard_normal((n_shells, n_real)).astype(np.float32 if args.dtype == "float32" else np.float64)
    )
    latents.block_until_ready()

    def forward_shear(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr)
        res = lensing.stream_born_lensing(
            alms,
            variances,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            nside=nside,
            lmax=lmax,
            grid=args.grid,
            checkpoint=True,
            nthreads=nthreads,
        )
        return lensing.kappa_to_shear(
            res.kappa_sources,
            lmax=lmax,
            nside=nside,
            niter=1 if args.grid == "healpix" else None,
            nthreads=nthreads,
        )

    def loss_fn(z):
        gamma = forward_shear(z)
        return 0.5 * jnp.mean(gamma * gamma)

    fwd_jit = jax.jit(forward_shear)
    vg_jit = jax.jit(jax.value_and_grad(loss_fn))

    t0 = time.perf_counter()
    y = fwd_jit(latents)
    y.block_until_ready()
    t_fwd_compile = time.perf_counter() - t0
    del y

    t0 = time.perf_counter()
    y = fwd_jit(latents)
    y.block_until_ready()
    t_fwd = time.perf_counter() - t0
    del y
    rss_fwd_mb = _peak_rss_mb()

    t0 = time.perf_counter()
    val, g = vg_jit(latents)
    g.block_until_ready()
    t_vg_compile = time.perf_counter() - t0
    del g

    t0 = time.perf_counter()
    val, g = vg_jit(latents)
    g.block_until_ready()
    t_vg = time.perf_counter() - t0
    g_norm = float(jnp.linalg.norm(g))
    del g
    rss_vg_mb = _peak_rss_mb()

    out = {
        "nside": nside,
        "lmax": lmax,
        "nshells": n_shells,
        "ncorr": ncorr,
        "grid": args.grid,
        "dtype": args.dtype,
        "nthreads": nthreads,
        "t_fwd_compile_s": t_fwd_compile,
        "t_fwd_s": t_fwd,
        "t_vg_compile_s": t_vg_compile,
        "t_vg_s": t_vg,
        "rss_fwd_gib": rss_fwd_mb / 1024.0,
        "rss_vg_gib": rss_vg_mb / 1024.0,
        "loss": float(val),
        "grad_norm": g_norm,
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
