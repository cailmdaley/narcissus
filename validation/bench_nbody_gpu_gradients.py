"""Benchmark forward and reverse-mode gradient wall time and GPU peak memory for
`nbody.emulator_shells` and `nbody.pm_shells` (with all 10 Lagrangian operators) at high resolution.

Runs each configuration in a fresh subprocess so CUDA `peak_bytes_in_use` is measured cleanly.
Writes `validation/results/subgrid_gpu_gradients.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("NBODY_WORK", "/scratch/cdaley/narcissus-work/nbody-work"))
H = 0.7
COSMO_KW = dict(omega_m=0.279, omega_b=0.046, h=H, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0, w0=-1.0)


def _run_one(cfg: dict) -> dict:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    cosmo = theory.Cosmology(**COSMO_KW)
    k, pk = np.loadtxt(WORK / "takahashi" / "linear_matter_pk.txt", unpack=True)
    k_j, pk_j = jnp.asarray(k * H), jnp.asarray(pk / H**3)
    n = cfg["n"]
    box = cfg["box"] / H
    edges = np.arange(cfg["n_shells"] + 1) * 150.0 / H
    nside = cfg["nside"]
    ops = tuple(cfg["operators"]) if cfg.get("operators") else None

    def make_shells(latents, omega_m):
        c = theory.Cosmology(omega_m=omega_m, omega_b=COSMO_KW["omega_b"], h=H,
                             n_s=COSMO_KW["n_s"], sigma_8=COSMO_KW["sigma_8"], A_s=None, m_nu=0.0)
        delta = nbody.linear_field(latents, box, k_j, pk_j)
        kw = dict(box_size=box, chi_edges=edges, nside=nside, n_blocks=cfg.get("n_blocks", 8),
                  margin=64.0, chunk_particles=cfg.get("chunk", 2**22), operators=ops)
        if cfg["model"] == "emulator":
            return nbody.emulator_shells(c, delta, shells_per_node=cfg.get("shells_per_node", 2),
                                         tile=cfg.get("tile", 64), **kw)
        return nbody.pm_shells(c, delta, n_steps_init=cfg.get("steps_init", 4),
                               shells_per_step=cfg.get("shells_per_step", 1),
                               mesh_factor=cfg.get("mesh_factor", 2), neutrinos=False, **kw)

    latents = jax.random.normal(jax.random.key(0), (n, n, n), dtype=jnp.float32)
    om0 = jnp.asarray(COSMO_KW["omega_m"], dtype=jnp.float64)

    if cfg["mode"] == "forward":
        fn = jax.jit(lambda lat, om: make_shells(lat, om))
    else:
        def loss(lat, om):
            out = make_shells(lat, om)
            if isinstance(out, dict):
                return sum(jnp.sum(v.astype(jnp.float32) ** 2) for v in out.values())
            return jnp.sum(out.astype(jnp.float32) ** 2)
        fn = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))

    dev = jax.devices()[0]
    t0 = time.perf_counter()
    res = jax.block_until_ready(fn(latents, om0))
    t_first = time.perf_counter() - t0
    if cfg.get("single_call"):
        t_steady = t_first
    else:
        t0 = time.perf_counter()
        res = jax.block_until_ready(fn(latents, om0))
        t_steady = time.perf_counter() - t0
    stats = dev.memory_stats() or {}
    out = dict(
        **cfg,
        status="ok",
        first_s=t_first,
        steady_s=t_steady,
        peak_gpu_gb=stats.get("peak_bytes_in_use", 0) / 1e9,
        device=f"{dev.platform.upper()} {dev.device_kind}",
    )
    if cfg["mode"] == "grad":
        val, (g_lat, g_om) = res
        out["loss"] = float(val)
        out["grad_om"] = float(g_om)
        out["grad_lat_norm"] = float(jnp.linalg.norm(g_lat))
    return out


CONFIGS = [
    # PM with all 10 Lagrangian operators (15 channels)
    dict(label="pm_10ops_n256_ns1024_fwd", model="pm", mode="forward", n=256, box=1000.0, n_shells=16, nside=1024,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
    dict(label="pm_10ops_n256_ns1024_grad", model="pm", mode="grad", n=256, box=1000.0, n_shells=16, nside=1024,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
    dict(label="pm_10ops_n384_ns1024_grad", model="pm", mode="grad", n=384, box=1000.0, n_shells=16, nside=1024,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
    dict(label="pm_10ops_n512_ns1024_fwd", model="pm", mode="forward", n=512, box=1000.0, n_shells=16, nside=1024,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
    dict(label="pm_10ops_n512_ns1024_grad", model="pm", mode="grad", n=512, box=1000.0, n_shells=16, nside=1024,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
    dict(label="pm_10ops_n512_ns2048_fwd", model="pm", mode="forward", n=512, box=1000.0, n_shells=16, nside=2048,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
    dict(label="pm_matter_n512_ns2048_grad", model="pm", mode="grad", n=512, box=1000.0, n_shells=16, nside=2048),
    # Emulator forward and gradient
    dict(label="emu_n256_t64_ns1024_fwd", model="emulator", mode="forward", n=256, box=500.0, n_shells=16, nside=1024,
         shells_per_node=2, tile=64),
    dict(label="emu_n256_t64_ns1024_grad", model="emulator", mode="grad", n=256, box=500.0, n_shells=16, nside=1024,
         shells_per_node=2, tile=64),
    dict(label="emu_n512_t64_ns1024_fwd", model="emulator", mode="forward", n=512, box=1000.0, n_shells=16, nside=1024,
         shells_per_node=2, tile=64),
    dict(label="emu_n512_t128_ns1024_fwd", model="emulator", mode="forward", n=512, box=1000.0, n_shells=16, nside=1024,
         shells_per_node=2, tile=128),
    dict(label="emu_n512_t64_ns1024_grad", model="emulator", mode="grad", n=512, box=1000.0, n_shells=16, nside=1024,
         shells_per_node=2, tile=64, single_call=True),
    dict(label="emu_n512_t64_10ops_ns1024_fwd", model="emulator", mode="forward", n=512, box=1000.0, n_shells=16, nside=1024,
         shells_per_node=2, tile=64,
         operators=["1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s", "t", "nabla2s"]),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--single-json", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "validation" / "results" / "subgrid_gpu_gradients.json")
    args = p.parse_args()

    if args.single_json is not None:
        cfg = json.loads(args.single_json)
        res = _run_one(cfg)
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return

    results = json.loads(args.out.read_text()) if (args.resume and args.out.exists()) else []
    done = {r["label"] for r in results}
    for cfg in CONFIGS:
        if cfg["label"] in done:
            print(f"=== Skipping {cfg['label']} (already done) ===", flush=True)
            continue
        print(f"=== Running {cfg['label']} ===", flush=True)
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.92")
        proc = subprocess.run(
            [sys.executable, __file__, "--single-json", json.dumps(cfg)],
            capture_output=True, text=True, env=env,
        )
        found = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                found = json.loads(line[len("RESULT_JSON:"):])
        if found is None:
            err_tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-8:])
            found = dict(**cfg, status="failed", error=err_tail)
            print(f"  FAILED: {err_tail}", flush=True)
        else:
            print(f"  OK: steady={found['steady_s']:.2f}s (first={found['first_s']:.2f}s), "
                  f"peak_gpu={found['peak_gpu_gb']:.2f} GB", flush=True)
        results.append(found)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
