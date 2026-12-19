"""Wall time and memory of narcissus.galaxies.population on the common intrinsic-catalogue problem.

The problem matches ``validation/bench_population_competitors.py``: every galaxy with true
CFHT MegaCam r < 24.5 over an area ``A`` (1 and 10 deg^2), with fluxes in the five UNIONS
bands. One run measures one area in a fresh process: building the band-flux tables and the
first (compiling) call are timed apart from the steady state (median of three calls). It
also times the photometric noise model on 10^6 objects (the problem ``photerr`` was timed
on) and one gradient of the importance-weighted r-band number counts with respect to every
galaxy parameter.

Writes ``<out>/narcissus_<area>deg2.json`` (rows with keys ``stage``, ``code``, ``version``,
``problem``, ``metric``, ``value``, ``units``, ``hardware``, ``command``, ``note``) and the
1 deg^2 catalogue as ``<out>/narcissus_1deg2.npz``.

Run with ``python validation/bench_population.py --area 1 --out <dir>`` through ``validation/slurm/run.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import socket
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.galaxies import population as pop

jax.config.update("jax_enable_x64", True)

BANDS = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z")
PROBLEM = "intrinsic galaxy catalogue, true CFHT r < 24.5, UNIONS ugriz"


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _hardware() -> str:
    device = jax.devices()[0]
    cpus = os.environ.get("SLURM_CPUS_PER_TASK", "?")
    kind = device.device_kind if device.platform == "gpu" else "CPU"
    return f"{socket.gethostname()} {kind}, {cpus} CPU threads"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--area", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    platform = jax.devices()[0].platform
    params = pop.default_params()
    kw = dict(mag_limit=24.5, band="cfht_megacam-r")

    t = time.perf_counter()
    tables = pop.sed_tables(BANDS)
    tables_s = time.perf_counter() - t
    t = time.perf_counter()
    p = pop.sample_population(params, tables, args.area, jax.random.key(0), **kw)
    first_s = time.perf_counter() - t
    walls = []
    for k in range(3):
        t = time.perf_counter()
        p = pop.sample_population(params, tables, args.area, jax.random.key(k + 1), **kw)
        walls.append(time.perf_counter() - t)
    wall = float(np.median(walls))
    galaxy = p.object_type == 0
    r = 22.5 - 2.5 * np.log10(np.maximum(p.flux[:, 2], 1e-30))
    selected = galaxy & (r < 24.5)
    n_gal = int(selected.sum())

    n_obs = 1_000_000
    flux = jnp.asarray(np.resize(p.flux, (n_obs, 5)))
    hlr = jnp.asarray(np.resize(p.hlr, n_obs))
    noise = pop.NoiseModel(
        sky_noise=jnp.array([0.043, 0.016, 0.027, 0.07, 0.05]), aperture=jnp.full(5, 1.0),
        poisson_scale=jnp.zeros(5), depth_scatter=jnp.full(5, 0.2), psf_hlr=jnp.array(0.35),
        psf_scatter=jnp.array(0.05), radius_scale=jnp.array(1.0), radius_noise=jnp.array(2.0),
    )
    pop.observe(flux, hlr, jax.random.key(0), noise, detection_band=2).flux.block_until_ready()
    t = time.perf_counter()
    pop.observe(flux, hlr, jax.random.key(1), noise, detection_band=2).flux.block_until_ready()
    observe_s = time.perf_counter() - t

    zg, mg, sg, rg, pg = (jnp.asarray(a) for a in (p.z[galaxy], p.abs_mag[galaxy], p.log_sed[galaxy], p.log_r50[galaxy], p.population[galaxy].astype(int)))
    log_q = pop.galaxy_log_density(params.galaxies, tables, zg, mg, sg, rg, pg)
    bins = jnp.asarray(np.clip(np.digitize(r[galaxy], np.linspace(18, 24.5, 66)) - 1, 0, 64))

    def counts(g):
        w = jnp.exp(pop.galaxy_log_density(g, tables, zg, mg, sg, rg, pg) - log_q)
        return jnp.sum(jax.ops.segment_sum(w, bins, num_segments=65) ** 2)

    grad = jax.jit(jax.grad(counts))
    jax.block_until_ready(grad(params.galaxies))
    t = time.perf_counter()
    jax.block_until_ready(grad(params.galaxies))
    grad_s = time.perf_counter() - t

    command = "python " + " ".join(sys.argv)
    note = f"{platform}; default parameters; steady state is the median of 3 calls after one compiling call"
    hw = _hardware()
    rows = [
        ("wall_time", wall, "s", note),
        ("compile_time", first_s - wall, "s", "first call minus steady state (JIT compilation)"),
        ("setup_time", tables_s, "s", "sed_tables: band-flux tables on a 3000-point redshift grid"),
        ("n_galaxies", n_gal, "galaxies", "galaxies with true r < 24.5"),
        ("galaxies_per_second", n_gal / wall, "galaxies/s", note),
        ("peak_rss", _peak_rss_mb(), "MB", "whole process"),
        ("threads", os.environ.get("SLURM_CPUS_PER_TASK", "?"), "threads", "XLA intra-op threads = allocation"),
        ("observe_objects_per_second", n_obs / observe_s, "objects/s", "observe() on 10^6 objects, 5 bands, steady state"),
        ("gradient_time", grad_s, "s", f"d(sum of squared r-count histogram)/d(all galaxy parameters) by reweighting {int(galaxy.sum())} draws"),
    ]
    out = [
        {"stage": "population", "code": "narcissus", "version": "narcissus.galaxies.population 0.1.0", "problem": PROBLEM,
         "metric": m, "value": v, "units": u, "hardware": hw, "command": command, "note": n}
        for m, v, u, n in rows
    ]
    tag = f"{args.area:g}deg2" + ("_gpu" if platform == "gpu" else "")
    (args.out / f"narcissus_{tag}.json").write_text(json.dumps(out, indent=1))
    if args.area == 1 and platform != "gpu":
        mags = 22.5 - 2.5 * np.log10(np.maximum(p.flux[selected], 1e-30))
        np.savez(
            args.out / "narcissus_1deg2.npz", z=p.z[selected], red=p.population[selected],
            **{f"mag_{b}": mags[:, i] for i, b in enumerate("ugriz")},
            hlr=p.hlr[selected], sersic_n=p.sersic_n[selected], e1=p.e1[selected], e2=p.e2[selected],
        )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
