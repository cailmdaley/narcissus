"""Wall time and peak memory of `narcissus.fields.baryonify` on the validation shell and haloes.

    python validation/bench_baryonify.py <workdir> baryonify|paint [nside]

`<workdir>` is the one `validate_baryonify.py` uses (`shell.fits.fz`, `halos.npy`,
`setup.npz`). `nside` other than the shell's own regrades the shell (timing only).
Runs on 2 CPU threads unless `OMP_NUM_THREADS` and `XLA_FLAGS` say otherwise. Each
run is a fresh process, so its peak memory is that of one operation: pair finding,
table and one map. Appends a line to `validation/results/bench_baryonify.jsonl`.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import numpy as np
from astropy.io import fits

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

work, what = sys.argv[1], sys.argv[2]
cosmo = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9649, sigma_8=0.834, A_s=None, m_nu=0.0)
S, halos = np.load(f"{work}/setup.npz"), np.load(f"{work}/halos.npy")
hz, hM, hc = halos["z"].astype(np.float64), halos["M"].astype(np.float64), S["halo_c"]
ra, dec = halos["ra"].astype(np.float64), halos["dec"].astype(np.float64)
counts = fits.open(f"{work}/shell.fits.fz")[1].data.astype(np.float64)
nside = int(sys.argv[3]) if len(sys.argv) > 3 else hp.npix2nside(counts.size)
counts = hp.ud_grade(counts, nside, power=-2)
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # noqa: E731
out = dict(op=what, nside=nside, n_halos=int(hM.size), devices=str(jax.devices()),
           omp_threads=os.environ["OMP_NUM_THREADS"], rss_start_gb=peak())

t = time.time()
pairs = bfy.halo_pairs(cosmo, nside, ra, dec, hz, hM, min_pixels=4 if what == "baryonify" else 0)
out.update(t_pairs_s=time.time() - t, n_pairs=int(np.asarray(pairs.valid).sum()), rss_after_pairs_gb=peak())
make = jax.jit(lambda p: bfy.halo_table(p, cosmo, jnp.asarray(S["z"]), jnp.asarray(S["M"]), jnp.asarray(S["c"]),
                                        proj_cutoff=float(S["proj_cutoff"]), r=S["r"]))
params = {k: jnp.asarray(v) for k, v in bfy.S19_PARAMS.items()}
table = jax.block_until_ready(make(params))
t = time.time()
table = jax.block_until_ready(make(params))
out.update(t_table_s=time.time() - t)
z, M, c = jnp.asarray(hz), jnp.asarray(hM), jnp.asarray(hc)
if what == "baryonify":
    fn = jax.jit(lambda: bfy.baryonify_shell(jnp.asarray(counts), pairs, table, z, M, c))
else:
    fn = jax.jit(lambda: bfy.paint_shell(pairs, table, z, M, c, field="y"))
jax.block_until_ready(fn())
t = time.time()
jax.block_until_ready(fn())
out.update(t_map_s=time.time() - t, rss_peak_gb=peak())
print(json.dumps(out))
os.makedirs("validation/results", exist_ok=True)
with open("validation/results/bench_baryonify.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
