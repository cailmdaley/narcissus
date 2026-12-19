"""Fresh-process wall-time and peak-RSS benchmark for off-grid painting.

Measures wall time and VmHWM peak RSS for 1e6, 1e7, and 1e8 points at
lmax = 2048 and 8192, across float32/float64 and chunk sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import lensing, sht
from narcissus.galaxies import catalog

jax.config.update("jax_enable_x64", True)


def _peak_rss_gb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return float("nan")


def _current_rss_gb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lmax", type=int, required=True)
    p.add_argument("--npts", type=int, required=True)
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--block-size", type=int, default=0)
    p.add_argument("--nbins", type=int, default=1)
    p.add_argument("--reduced-shear", action="store_true")
    p.add_argument("--nthreads", type=int, default=16)
    p.add_argument("--epsilon", type=float, default=0.0)
    args = p.parse_args()

    cdtype = np.complex128 if args.dtype == "float64" else np.complex64
    rdtype = np.float64 if args.dtype == "float64" else np.float32
    eps = args.epsilon if args.epsilon > 0 else (1e-10 if args.dtype == "float64" else 1e-5)

    rng = np.random.default_rng(12345)
    nalm = sht.nalm(args.lmax)
    # Build synthetic alms (keep memory light)
    kappa_alm = (
        rng.standard_normal((args.nbins, nalm)).astype(rdtype)
        + 1j * rng.standard_normal((args.nbins, nalm)).astype(rdtype)
    ).astype(cdtype) * rdtype(1e-5)
    kappa_alm[:, : args.lmax + 1] = kappa_alm[:, : args.lmax + 1].real
    kappa_alm[:, 0] = 0.0
    kappa_j = jnp.asarray(kappa_alm if args.nbins > 1 else kappa_alm[0])
    shear_j = (
        jnp.stack([lensing.kappa_alm_to_shear_alm(kappa_j[b], lmax=args.lmax) for b in range(args.nbins)])
        if args.nbins > 1
        else lensing.kappa_alm_to_shear_alm(kappa_j, lmax=args.lmax)
    )

    ra = rng.uniform(0.0, 360.0, size=args.npts)  # always float64 per contract
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=args.npts)))
    e_mod = rng.uniform(0.0, 0.5, size=args.npts).astype(rdtype)
    weight = np.ones(args.npts, dtype=rdtype)
    tomo_bin = rng.integers(0, args.nbins, size=args.npts, dtype=np.int16) if args.nbins > 1 else None
    key = jax.random.PRNGKey(7)
    block_size = None if args.block_size <= 0 else args.block_size

    rss_before_gb = _current_rss_gb()
    t0 = time.perf_counter()
    if args.reduced_shear:
        cat = catalog.paint_sources(
            ra,
            dec,
            e_mod,
            weight,
            kappa_alm=kappa_j,
            shear_alm=shear_j,
            tomo_bin=tomo_bin,
            key=key,
            reduced_shear=True,
            composition="seitz_schneider",
            spin2="IAU",
            lmax=args.lmax,
            epsilon=eps,
            nthreads=args.nthreads,
            block_size=block_size,
        )
    else:
        cat = catalog.paint_sources(
            ra,
            dec,
            e_mod,
            weight,
            kappa_alm=None,
            shear_alm=shear_j,
            tomo_bin=tomo_bin,
            key=key,
            reduced_shear=False,
            composition="seitz_schneider",
            spin2="IAU",
            lmax=args.lmax,
            epsilon=eps,
            nthreads=args.nthreads,
            block_size=block_size,
        )
    # Block until JAX finishes if unchunked
    if hasattr(cat.e1, "block_until_ready"):
        cat.e1.block_until_ready()
    elapsed_s = time.perf_counter() - t0
    peak_gb = _peak_rss_gb()

    result = {
        "lmax": args.lmax,
        "npts": args.npts,
        "dtype": args.dtype,
        "epsilon": eps,
        "block_size": block_size,
        "nbins": args.nbins,
        "reduced_shear": args.reduced_shear,
        "nthreads": args.nthreads,
        "wall_s": elapsed_s,
        "rss_before_gb": rss_before_gb,
        "peak_rss_gb": peak_gb,
        "sample_e1_std": float(np.std(np.asarray(cat.e1[:10000]))),
    }
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
