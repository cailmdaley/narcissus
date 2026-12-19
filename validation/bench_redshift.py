"""CPU scaling benchmark for `narcissus.redshift.calibration` SOM assignment from 1e6 to 1e8 objects.

Measures wall time, throughput (objects/s), and peak RSS on CPU for:
  - Euclidean SOM assignment (32x32 and 101x101 grids, 11 features, float32)
  - DES noise-aware `AsinhMetric` SOM assignment (32x32 grid, 4 wide bands, float32)
  - Differentiable Gaussian `fuzzy_prob` soft cell weighting (32x32 grid, 4 bands, float32)
  - 3sDir sampling (10,000 draws, 4096 deep cells x 40 z bins)

Runs each case with a warmup call to separate compilation from steady-state throughput,
writes JSON results to `validation/results/redshift_bench.json`, and generates `docs/figures/redshift_scaling.png`.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.redshift import calibration as rz

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def bench_euclidean(n_obj: int, side: int, n_feat: int, batch_size: int, dtype=np.float32) -> dict:
    rng = np.random.default_rng(1)
    code = jnp.asarray(rng.normal(size=(side * side, n_feat)).astype(dtype))
    som = rz.SOM(
        code=code, shape=(side, side),
        center=jnp.zeros(n_feat, dtype=dtype),
        scale=jnp.ones(n_feat, dtype=dtype),
        metric="euclidean",
    )
    # Warmup compile on one batch
    warm = rng.normal(size=(batch_size, n_feat)).astype(dtype)
    c_w, d_w = rz.assign_som(som, warm, batch_size=batch_size)
    c_w.block_until_ready()

    # Allocate catalogue in memory only for <= 2e7; stream chunks of 1e7 for 1e8 to measure true streaming speed
    block = min(n_obj, 10_000_000)
    x = rng.normal(size=(block, n_feat)).astype(dtype)
    n_reps = n_obj // block
    assert n_reps * block == n_obj

    t0 = time.perf_counter()
    for _ in range(n_reps):
        cells, dsq = rz.assign_som(som, x, batch_size=batch_size)
        cells.block_until_ready()
    dt = time.perf_counter() - t0
    return {
        "kind": f"euclidean_{side}x{side}",
        "n_obj": n_obj,
        "side": side,
        "n_cells": side * side,
        "n_feat": n_feat,
        "dtype": np.dtype(dtype).name,
        "batch_size": batch_size,
        "seconds": dt,
        "obj_per_sec": n_obj / dt,
        "peak_rss_gb": _peak_rss_gb(),
    }


def bench_asinh(n_obj: int, side: int, n_bands: int, batch_size: int, dtype=np.float32) -> dict:
    rng = np.random.default_rng(2)
    code = jnp.asarray(np.exp(rng.uniform(1.0, 6.0, size=(side * side, n_bands))).astype(dtype))
    som = rz.SOM(
        code=code, shape=(side, side),
        center=jnp.zeros(n_bands, dtype=dtype),
        scale=jnp.ones(n_bands, dtype=dtype),
        metric="asinh",
    )
    warm_f = np.exp(rng.uniform(1.0, 6.0, size=(batch_size, n_bands))).astype(dtype)
    warm_e = (0.05 * warm_f + 2.0).astype(dtype)
    c_w, _ = rz.assign_som(som, warm_f, errors=warm_e, batch_size=batch_size)
    c_w.block_until_ready()

    block = min(n_obj, 1_000_000)
    f = np.exp(rng.uniform(1.0, 6.0, size=(block, n_bands))).astype(dtype)
    e = (0.05 * f + 2.0).astype(dtype)
    n_reps = n_obj // block
    assert n_reps * block == n_obj

    t0 = time.perf_counter()
    for _ in range(n_reps):
        cells, dsq = rz.assign_som(som, f, errors=e, batch_size=batch_size)
        cells.block_until_ready()
    dt = time.perf_counter() - t0
    return {
        "kind": f"asinh_{side}x{side}",
        "n_obj": n_obj,
        "side": side,
        "n_cells": side * side,
        "n_feat": n_bands,
        "dtype": np.dtype(dtype).name,
        "batch_size": batch_size,
        "seconds": dt,
        "obj_per_sec": n_obj / dt,
        "peak_rss_gb": _peak_rss_gb(),
    }


def bench_fuzzy_soft(n_obj: int, side: int, n_bands: int, batch_size: int, dtype=np.float32) -> dict:
    rng = np.random.default_rng(3)
    code = jnp.asarray(np.exp(rng.uniform(1.0, 6.0, size=(side * side, n_bands))).astype(dtype))
    som = rz.SOM(
        code=code, shape=(side, side),
        center=jnp.zeros(n_bands, dtype=dtype),
        scale=jnp.ones(n_bands, dtype=dtype),
        metric="asinh",
    )

    @jax.jit
    def _run_block(fb, eb, wb):
        return rz.soft_cell_weights(som, fb, wb, errors=eb, use_fuzzy_prob=True, batch_size=batch_size)

    block = min(n_obj, 1_000_000)
    f = jnp.asarray(np.exp(rng.uniform(1.0, 6.0, size=(block, n_bands))).astype(dtype))
    e = jnp.asarray((0.05 * np.asarray(f) + 2.0).astype(dtype))
    w = jnp.ones((block,), dtype=dtype)
    # Warmup
    _run_block(f[:batch_size], e[:batch_size], w[:batch_size]).block_until_ready()
    _run_block(f, e, w).block_until_ready()

    n_reps = n_obj // block
    assert n_reps * block == n_obj
    t0 = time.perf_counter()
    acc = jnp.zeros((side * side,), dtype=dtype)
    for _ in range(n_reps):
        acc = acc + _run_block(f, e, w)
    acc.block_until_ready()
    dt = time.perf_counter() - t0
    return {
        "kind": f"fuzzy_soft_{side}x{side}",
        "n_obj": n_obj,
        "side": side,
        "n_cells": side * side,
        "n_feat": n_bands,
        "dtype": np.dtype(dtype).name,
        "batch_size": batch_size,
        "seconds": dt,
        "obj_per_sec": n_obj / dt,
        "peak_rss_gb": _peak_rss_gb(),
    }


def bench_3sdir(n_deep: int = 4096, n_z: int = 40, n_bins: int = 4, n_draws: int = 10_000, batch_size: int = 200) -> dict:
    rng = np.random.default_rng(4)
    centers = np.linspace(2.0, n_z - 3.0, n_deep)
    z_idx = np.arange(n_z, dtype=float)
    probs = np.exp(-0.5 * ((z_idx[None, :] - centers[:, None]) / 3.0) ** 2)
    counts = rng.poisson(2.5 * probs).astype(np.float32)
    sup = rz.build_superphenotypes(counts, np.linspace(0.05, 2.0, n_z), n_super=10)
    lam = np.linspace(12.0, 3.0, n_z).astype(np.float32)
    p_cb = rng.uniform(0.0, 1.0, size=(n_bins, n_deep)).astype(np.float32)
    p_cb /= p_cb.sum(axis=1, keepdims=True)
    z_edges = np.linspace(0.0, 2.0, n_z + 1).astype(np.float32)

    # Warmup
    rz.sample_3sdir_nz(
        counts, sup, lam, p_cb, jax.random.PRNGKey(0),
        n_draws=batch_size, z_edges=z_edges, batch_size=batch_size,
    ).block_until_ready()
    t0 = time.perf_counter()
    draws = rz.sample_3sdir_nz(
        counts, sup, lam, p_cb, jax.random.PRNGKey(1),
        n_draws=n_draws, z_edges=z_edges, batch_size=batch_size,
    )
    draws.block_until_ready()
    dt = time.perf_counter() - t0
    return {
        "kind": "3sdir_nz",
        "n_deep": n_deep,
        "n_z": n_z,
        "n_bins": n_bins,
        "n_draws": n_draws,
        "batch_size": batch_size,
        "seconds": dt,
        "draws_per_sec": n_draws / dt,
        "peak_rss_gb": _peak_rss_gb(),
    }


def plot_scaling(records: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    series = [
        ("euclidean_32x32", "Euclidean 32×32 (11 feat.)"),
        ("euclidean_101x101", "Euclidean 101×101 (11 feat.)"),
        ("fuzzy_soft_32x32", "Gaussian fuzzyProb 32×32 (4 bands)"),
        ("asinh_32x32", "AsinhMetric 32×32 (4 bands)"),
    ]

    ax0, ax1 = axes
    for idx, (kind, label) in enumerate(series):
        pts = sorted([r for r in records if r["kind"] == kind], key=lambda r: r["n_obj"])
        if not pts:
            continue
        ns = np.array([p["n_obj"] for p in pts], dtype=float)
        ts = np.array([p["seconds"] for p in pts], dtype=float)
        tp = np.array([p["obj_per_sec"] for p in pts], dtype=float)
        ax0.loglog(ns, ts, "o-", color=f"C{idx}", label=label)
        ax1.semilogx(ns, tp / 1e6, "o-", color=f"C{idx}", label=label)

    ax0.set_xlabel("Catalogue size $N$")
    ax0.set_ylabel("Wall time [s]")
    ax0.set_title("CPU wall time (float32)")

    ax1.set_xlabel("Catalogue size $N$")
    ax1.set_ylabel("Throughput [$10^6$ objects / s]")
    ax1.set_yscale("log")
    ax1.set_title("Sustained CPU throughput")
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.36))

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "redshift_scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asinh-max", type=int, default=1_000_000, help="Max N for AsinhMetric sweep")
    p.add_argument("--fuzzy-max", type=int, default=10_000_000, help="Max N for fuzzyProb sweep")
    p.add_argument("--merge-log", type=Path, default=None, help="Reuse assignment records from an earlier run log")
    p.add_argument("--plot-only", action="store_true", help="Regenerate scaling figure from validation/results/redshift_bench.json")
    args = p.parse_args()

    if args.plot_only:
        payload = json.loads((RESULTS_DIR / "redshift_bench.json").read_text())
        plot_scaling(payload["assignment"])
        return

    records = []
    if args.merge_log is not None:
        for line in args.merge_log.read_text().splitlines():
            if line.startswith('{"kind":'):
                rec = json.loads(line)
                if "n_obj" in rec:
                    records.append(rec)
    else:
        # Euclidean 32x32 and 101x101 at 1e6, 1e7, 1e8
        for side, bs in [(32, 32768), (101, 16384)]:
            for n in (1_000_000, 10_000_000, 100_000_000):
                rec = bench_euclidean(n, side=side, n_feat=11, batch_size=bs)
                print(json.dumps(rec), flush=True)
                records.append(rec)

        # Gaussian fuzzyProb soft cell weights 32x32 at 1e6 .. fuzzy_max
        for n in (1_000_000, 10_000_000, 100_000_000):
            if n > args.fuzzy_max:
                continue
            rec = bench_fuzzy_soft(n, side=32, n_bands=4, batch_size=512)
            print(json.dumps(rec), flush=True)
            records.append(rec)

        # Noise-aware AsinhMetric 32x32 at 1e5, 1e6 (and higher if requested)
        for n in (100_000, 1_000_000, 10_000_000):
            if n > args.asinh_max:
                continue
            rec = bench_asinh(n, side=32, n_bands=4, batch_size=256)
            print(json.dumps(rec), flush=True)
            records.append(rec)

    rec_3s = bench_3sdir()
    print(json.dumps(rec_3s), flush=True)

    plot_scaling(records)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "assignment_source_log": str(args.merge_log) if args.merge_log else None,
        "cpus": int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)),
        "host": os.uname().nodename,
        "assignment": records,
        "3sdir": rec_3s,
    }
    out = RESULTS_DIR / "redshift_bench.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
