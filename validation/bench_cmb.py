"""Gaussian full-sky field generation, from a seed to a map: narcissus against healpy, pixell and lenspyx.

The CMB-lensing plane and the high-redshift tail are Gaussian fields drawn from an angular
power spectrum. Each call times one generator at one resolution in a fresh process
(steady state, after one warm-up draw) and checks the band powers of the map it returns
against the input spectrum. The spectrum is the CAMB CMB-lensing convergence spectrum.

- `narcissus`: `cmb.gaussian_map` under `jax.jit` (latents from `lognormal.white_noise_latents`).
- `healpy`: `healpy.synfast` (NumPy global generator, libsharp synthesis).
- `lenspyx`: `lenspyx.utils_hp.synalm` and a `ducc0` HEALPix synthesis, as `lenspyx.synfast` does.
- `pixell`: `curvedsky.rand_alm` and `curvedsky.alm2map` onto a full-sky CAR map with
  about as many pixels as the HEALPix map.

Usage, from the repository root inside `validation/slurm/run.sh`:

    python validation/bench_cmb.py --code narcissus --nside 2048 --nthreads 32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time

import numpy as np


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _kappa_cmb_cl(lmax: int) -> np.ndarray:
    import camb

    pars = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=0.0, ns=0.9649, As=2.1e-9,
                           lmax=lmax + 200, lens_potential_accuracy=1)
    res = camb.get_results(pars)
    cl_pp = res.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    ell = np.arange(lmax + 1)
    return 0.25 * (ell * (ell + 1.0)) ** 2 * cl_pp


def _band_ratio(alm_cl: np.ndarray, cl: np.ndarray, lmax: int) -> list[float]:
    edges = np.unique(np.round(np.geomspace(10, lmax + 1, 9)).astype(int))
    ell = np.arange(lmax + 1)
    w = 2 * ell + 1
    return [float(np.sum((w * alm_cl)[a:b]) / np.sum((w * cl)[a:b])) for a, b in zip(edges[:-1], edges[1:])]


def make_generator(code: str, cl: np.ndarray, nside: int, lmax: int, nthreads: int):
    """Return `draw(seed) -> map` and `measure(map) -> C_ell` for one code."""
    if code == "narcissus":
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        from narcissus.fields import cmb, sht

        cl_j = jnp.asarray(cl)
        fn = jax.jit(lambda key: cmb.gaussian_map(cl_j, nside, key=key, lmax=lmax, nthreads=nthreads))

        def draw(seed):
            return fn(jax.random.key(seed)).block_until_ready()

        def measure(m):
            a = sht.map2alm(jnp.asarray(m), lmax, niter=3, nthreads=nthreads)
            return np.asarray(sht.alm2cl(a, lmax=lmax))

        return draw, measure

    import healpy as hp

    def measure_hp(m):
        return hp.anafast(np.asarray(m), lmax=lmax, iter=3)

    if code == "healpy":
        def draw(seed):
            np.random.seed(seed)
            return hp.synfast(cl, nside, lmax=lmax, new=True)

        return draw, measure_hp

    if code == "lenspyx":
        import ducc0
        from lenspyx import utils_hp

        geom = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()

        def draw(seed):
            utils_hp.rng = np.random.default_rng(seed)  # synalm draws from this module-level generator
            alm = utils_hp.synalm(cl, lmax, lmax)
            return ducc0.sht.synthesis(alm=alm[None], lmax=lmax, spin=0, nthreads=nthreads, **geom)[0]

        return draw, measure_hp

    if code == "pixell":
        from pixell import curvedsky, enmap

        # Rings must divide the sky evenly; about 2 n^2 pixels match HEALPix's 12 nside^2.
        shape, wcs = enmap.fullsky_geometry(res=math.pi / round(math.sqrt(6.0) * nside))

        def draw(seed):
            alm = curvedsky.rand_alm(cl, lmax=lmax, seed=seed)
            omap = enmap.zeros(shape, wcs)
            return curvedsky.alm2map(alm, omap, spin=0, nthread=nthreads)

        def measure(m):
            alm = curvedsky.map2alm(m, lmax=lmax, spin=0, nthread=nthreads)
            return hp.alm2cl(alm)

        return draw, measure

    raise ValueError(code)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True, choices=["narcissus", "healpy", "lenspyx", "pixell"])
    p.add_argument("--nside", type=int, required=True)
    p.add_argument("--nthreads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--nruns", type=int, default=3)
    args = p.parse_args()
    lmax = 2 * args.nside
    cl = _kappa_cmb_cl(lmax)
    draw, measure = make_generator(args.code, cl, args.nside, lmax, args.nthreads)
    t0 = time.perf_counter()
    draw(1)
    t_first = time.perf_counter() - t0
    times = []
    for r in range(args.nruns):
        t0 = time.perf_counter()
        m = draw(2 + r)
        times.append(time.perf_counter() - t0)
    rss = _peak_rss_gib()
    ratio = _band_ratio(measure(m), cl, lmax)
    print(json.dumps({
        "code": args.code,
        "nside": args.nside,
        "lmax": lmax,
        "nthreads": args.nthreads,
        "npix": int(np.asarray(m).size),
        "t_first_s": t_first,
        "t_map_s": float(np.median(times)),
        "peak_rss_gib": rss,
        "band_power_ratio": ratio,
        "hostname": platform.node(),
    }), flush=True)


if __name__ == "__main__":
    main()
