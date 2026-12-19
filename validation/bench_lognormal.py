"""Cost of drawing the white-noise latents of a lightcone: `white_noise_latents` against the alternatives.

Times drawing five shells' latents, `5 (lmax + 1)^2` standard normals, at `lmax` 2048 and
8192 on the threads of the allocation: `lognormal.white_noise_latents` (XLA's counter-based
`RngBitGenerator` seeded from the key), `jax.random.normal` with the default threefry key
(what narcissus used before), and NumPy's default generator, which GLASS and healpy draw
from on one thread. Steady state, best of three, `float64` and `float32`.

Writes `validation/results/landscape/latents.json`. Usage, from the repository root:

    sbatch --account=<account> --cpus-per-task=32 --mem=48G --time=0:30:00 validation/slurm/run.sh python validation/bench_lognormal.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import lognormal

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent.parent
N_SHELLS = 5


def _best(fn, *args, n=3):
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    nthreads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    rows = []
    for lmax in (2048, 8192):
        n = N_SHELLS * (lmax + 1) ** 2
        for dtype in (jnp.float64, jnp.float32):
            name = np.dtype(dtype).name
            cases = {
                "white_noise_latents": jax.jit(
                    lambda k, d=dtype: lognormal.white_noise_latents(k, lmax, shape=(N_SHELLS,), dtype=d)
                ),
                "jax.random.normal (threefry)": jax.jit(
                    lambda k, d=dtype: jax.random.normal(k, (N_SHELLS, (lmax + 1) ** 2), dtype=d)
                ),
            }
            for method, fn in cases.items():
                t = _best(fn, jax.random.key(0))
                rows.append(dict(lmax=lmax, dtype=name, method=method, seconds=t, ns_per_number=1e9 * t / n))
            rng = np.random.default_rng(0)
            t = _best(lambda: rng.standard_normal(n, dtype=dtype))
            rows.append(dict(lmax=lmax, dtype=name, method="numpy default_rng, one thread", seconds=t, ns_per_number=1e9 * t / n))
    out = ROOT / "validation" / "results" / "landscape" / "latents.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_shells": N_SHELLS, "nthreads": nthreads, "rows": rows}, indent=1))
    for r in rows:
        print(f"lmax {r['lmax']:5d} {r['dtype']:8s} {r['method']:32s} {r['seconds']:.4f} s  {r['ns_per_number']:.2f} ns/number")


if __name__ == "__main__":
    main()
