"""Validate `narcissus.fields.baryonify` against BaryonForge on a real N-body shell and halo lightcone.

Data: the nside-1024 particle-count shell (z = 0.213-0.240) and its 18,512 haloes above
1e14 Msun of BaryonForge's example notebooks 04 and 05, in `<workdir>`; halo
concentrations are Duffy et al. (2008) with 0.15 dex lognormal scatter.

    python validation/validate_baryonify.py --setup <workdir>      # grids, concentrations, xi for the reference
    bfvenv/bin/python validation/baryonify_reference.py <workdir>  # BaryonForge (its own environment)
    python validation/validate_baryonify.py <workdir>              # comparison, gradients, timing, figure

Checks:
1. `halo_pairs` against `healpy.query_disc` for every halo.
2. Displacement, y and tau tables against BaryonForge's Schneider19 tables, at its
   default precision and converged.
3. `baryonify_shell` and `paint_shell` reading BaryonForge's own tables against its
   `BaryonifyShell` and `PaintProfilesShell` maps (the runner alone).
4. End to end (narcissus tables and runner): pixel residuals, the ratio of
   baryonified to original power spectrum, the one-point PDF and peak counts.
5. Gradients of a map statistic with respect to the feedback parameters against
   central finite differences, on the 2,000 most massive haloes.
6. Wall time on 2 threads.

Writes `validation/results/baryonify_validation.json` and `docs/figures/baryonify_validation.png`.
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

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

setup_only = sys.argv[1] == "--setup"
work = sys.argv[-1]
COSMO = dict(Omega_m=0.3175, Omega_b=0.049, h=0.6711, sigma8=0.834, n_s=0.9649, w0=-1.0, wa=0.0)
cosmo = theory.Cosmology(omega_m=COSMO["Omega_m"], omega_b=COSMO["Omega_b"], h=COSMO["h"], n_s=COSMO["n_s"],
                         sigma_8=COSMO["sigma8"], A_s=None, m_nu=0.0)
Z_LO, Z_HI = 0.2129219, 0.2395602
EPS = 20.0
halos = np.load(f"{work}/halos.npy")
hz, hM = halos["z"].astype(np.float64), halos["M"].astype(np.float64)
ra, dec = halos["ra"].astype(np.float64), halos["dec"].astype(np.float64)
rng = np.random.default_rng(1)
hc = np.asarray(bfy.duffy08_concentration(hM, hz, COSMO["h"])) * 10 ** rng.normal(0, 0.15, hM.size)
chi_lo, chi_hi = np.asarray(theory.comoving_distance(cosmo, jnp.array([Z_LO, Z_HI])))
proj_cutoff = (chi_hi - chi_lo) / 2
zg = np.array([Z_LO, Z_HI])
Mg = np.geomspace(hM.min() * 0.99, hM.max() * 1.01, 20)
cg = np.linspace(hc.min() * 0.99, hc.max() * 1.01, 6)
rg = np.geomspace(1e-3, 300.0, 1024)

if setup_only:
    xi_r = np.geomspace(1e-9, 1e5, 8192)
    xi = np.asarray(bfy._xi_linear(cosmo, jnp.asarray(zg), jnp.asarray(xi_r)))
    np.savez(f"{work}/setup.npz", params=json.dumps(bfy.S19_PARAMS), cosmo=json.dumps(COSMO), z=zg, M=Mg, c=cg,
             r=rg, proj_cutoff=proj_cutoff, epsilon_max=EPS, halo_c=hc, xi_r=xi_r, xi_z=zg, xi=xi)
    print("proj_cutoff", proj_cutoff, "c range", hc.min(), hc.max())
    sys.exit()

from astropy.io import fits  # noqa: E402

ref = np.load(f"{work}/reference.npz")
counts = fits.open(f"{work}/shell.fits.fz")[1].data.astype(np.float64)
nside = hp.npix2nside(counts.size)
res: dict = dict(nside=nside, n_halos=int(hM.size), proj_cutoff_mpc=float(proj_cutoff), epsilon_max=EPS)


def timed(fn, *a, n=1):
    jax.block_until_ready(fn(*a))  # compile
    t = time.time()
    for _ in range(n):
        out = jax.block_until_ready(fn(*a))
    return out, (time.time() - t) / n


# ----------------------------------------------------------------------------- 1. pairs
t = time.time()
pairs = bfy.halo_pairs(cosmo, nside, ra, dec, hz, hM, epsilon_max=EPS)
res["t_pairs_s"] = time.time() - t
paint_pairs = bfy.halo_pairs(cosmo, nside, ra, dec, hz, hM, epsilon_max=EPS, min_pixels=0)
chi = np.asarray(pairs.chi)
radius = EPS * np.asarray(pairs.r200) / chi
mine = bfy._query_discs(nside, np.radians(90.0 - dec), np.radians(ra), radius)
mismatch = 0
order = np.argsort(mine[1], kind="stable")
p_sorted, h_sorted = mine[0][order], mine[1][order]
bounds = np.searchsorted(h_sorted, np.arange(hM.size + 1))
for i in range(hM.size):
    q = hp.query_disc(nside, hp.ang2vec(ra[i], dec[i], lonlat=True), radius[i], inclusive=False)
    mismatch += len(set(q.tolist()) ^ set(p_sorted[bounds[i]:bounds[i + 1]].tolist()))
res["pairs"] = dict(n_pairs=int(np.asarray(pairs.valid).sum()), n_pixels=int(pairs.pix.size),
                    pixels_differing_from_query_disc=int(mismatch))
print("pairs", res["pairs"], res["t_pairs_s"], flush=True)

# ----------------------------------------------------------------------------- 2. tables
params = {k: jnp.asarray(v) for k, v in bfy.S19_PARAMS.items()}


def make_table(p):
    return bfy.halo_table(p, cosmo, jnp.asarray(zg), jnp.asarray(Mg), jnp.asarray(cg), proj_cutoff=proj_cutoff,
                          r=rg)


table, res["t_table_s"] = timed(jax.jit(make_table), params)
R200 = np.asarray(bfy.r200c(cosmo, jnp.asarray(Mg)[None, :, None, None], jnp.asarray(zg)[:, None, None, None]))
x = rg[None, None, None, :] / R200
sel = (x > 0.01) & (x < 10) & np.ones(table.y.shape, bool)
res["tables"] = {}
for name in ("default", "converged"):
    d_ref = ref[f"disp_{name}"]
    entry = dict(max_abs_disp_diff_over_R200=float(np.max(np.abs(np.asarray(table.displacement) - d_ref)[sel]
                                                         / np.broadcast_to(R200, sel.shape)[sel])),
                 max_abs_disp_over_R200=float(np.max(np.abs(d_ref)[sel] / np.broadcast_to(R200, sel.shape)[sel])))
    for f in ("y", "tau"):
        a, b = np.asarray(getattr(table, f)), ref[f"{f}_{name}"]
        ok = sel & (b > 0)
        entry[f"max_rel_{f}_diff"] = float(np.max(np.abs(a[ok] / b[ok] - 1)))
        entry[f"median_rel_{f}_diff"] = float(np.median(np.abs(a[ok] / b[ok] - 1)))
    entry["bf_table_time_s"] = float(ref[f"t_table_disp_{name}"] + ref[f"t_table_y_{name}"] + ref[f"t_table_tau_{name}"])
    res["tables"][name] = entry
print("tables", res["tables"], res["t_table_s"], flush=True)

# ----------------------------------------------------------------------------- 3. runner on BaryonForge's tables
z, M, c = jnp.asarray(hz), jnp.asarray(hM), jnp.asarray(hc)
bary = jax.jit(bfy.baryonify_shell)
paint = jax.jit(bfy.paint_shell, static_argnames="field")
shell = jnp.asarray(counts)
bf_table = bfy.HaloTable(table.z, table.M, table.c, table.r, jnp.asarray(ref["disp_converged"]),
                         jnp.asarray(ref["y_converged"]), jnp.asarray(ref["tau_converged"]))
m_bft = np.asarray(bary(shell, pairs, bf_table, z, M, c))
y_bft = np.asarray(paint(paint_pairs, bf_table, z, M, c, field="y"))
bf_map, bf_y = ref["map_converged"], ref["y_map"]
res["runner_on_bf_table"] = dict(
    max_abs_pixel_diff=float(np.max(np.abs(m_bft - bf_map))),
    rms_pixel_diff=float(np.sqrt(np.mean((m_bft - bf_map) ** 2))),
    mean_count=float(counts.mean()),
    total_mass_rel_diff=float(m_bft.sum() / counts.sum() - 1),
    y_max_abs_diff_over_max_y=float(np.max(np.abs(y_bft - bf_y)) / bf_y.max()),
    y_rel_diff_sum=float(y_bft.sum() / bf_y.sum() - 1),
)
print("runner on BF table", res["runner_on_bf_table"], flush=True)

# ----------------------------------------------------------------------------- 4. end to end
m_nar, res["t_baryonify_s"] = timed(bary, shell, pairs, table, z, M, c)
m_nar = np.asarray(m_nar)
y_nar, res["t_paint_s"] = timed(lambda *a: paint(*a, field="y"), paint_pairs, table, z, M, c)
y_nar = np.asarray(y_nar)
lmax = 3 * nside - 1
cl0 = hp.anafast(counts, lmax=lmax)
cls = {k: hp.anafast(v, lmax=lmax) for k, v in
       dict(narcissus=m_nar, bf_converged=bf_map, bf_default=ref["map_default"]).items()}
ell = np.arange(lmax + 1)
band = (ell >= 100) & (ell <= 2000)
res["end_to_end"] = dict(
    max_abs_pixel_diff_vs_converged=float(np.max(np.abs(m_nar - bf_map))),
    rms_pixel_diff_vs_converged=float(np.sqrt(np.mean((m_nar - bf_map) ** 2))),
    rms_pixel_change_by_baryonification=float(np.sqrt(np.mean((bf_map - counts) ** 2))),
    max_abs_pixel_diff_vs_default=float(np.max(np.abs(m_nar - ref["map_default"]))),
    cl_ratio_max_diff_vs_converged_l100_2000=float(np.max(np.abs((cls["narcissus"] - cls["bf_converged"]) / cl0)[band])),
    cl_ratio_max_diff_vs_default_l100_2000=float(np.max(np.abs((cls["narcissus"] - cls["bf_default"]) / cl0)[band])),
    cl_ratio_at_l2000=float(cls["narcissus"][2000] / cl0[2000]),
    y_max_abs_diff_over_max_y=float(np.max(np.abs(y_nar - bf_y)) / bf_y.max()),
    y_rel_diff_where_y_gt_1e3th_of_max=float(np.max(np.abs(y_nar / bf_y - 1)[bf_y > 1e-3 * bf_y.max()])),
    y_rel_diff_sum=float(y_nar.sum() / bf_y.sum() - 1),
    y_cl_ratio_max_diff_l100_2000=float(np.max(np.abs(hp.anafast(y_nar, lmax=lmax) / hp.anafast(bf_y, lmax=lmax) - 1)[band])),
)

fwhm = np.radians(10 / 60)
del y_bft, bf_table, shell
sigma0 = np.std(hp.smoothing(counts / counts.mean() - 1, fwhm=fwhm, lmax=lmax))


def is_peak(s, step=1 << 20):
    """Pixels above all eight neighbours, in chunks of `step` pixels."""
    out = np.zeros(s.size, bool)
    for a in range(0, s.size, step):
        nb = hp.get_all_neighbours(nside, np.arange(a, min(a + step, s.size)))
        v = np.where(nb >= 0, s[np.maximum(nb, 0)], -np.inf)
        out[a:a + v.shape[1]] = np.all(s[a:a + v.shape[1]] > v, axis=0)
    return out


nu_edges = np.linspace(-3, 8, 45)
stats = {}
for k, m in dict(original=counts, narcissus=m_nar, bf_converged=bf_map).items():
    s = hp.smoothing(m / m.mean() - 1, fwhm=fwhm, lmax=lmax) / sigma0
    stats[k] = dict(pdf=np.histogram(s, nu_edges, density=True)[0], peaks=np.histogram(s[is_peak(s)], nu_edges)[0])
    del s
nu = 0.5 * (nu_edges[1:] + nu_edges[:-1])
hi = (nu > 2) & (stats["bf_converged"]["peaks"] > 50)
res["end_to_end"]["peak_count_max_rel_diff_nu_gt_2"] = float(
    np.max(np.abs(stats["narcissus"]["peaks"][hi] / stats["bf_converged"]["peaks"][hi] - 1)))
res["end_to_end"]["peak_count_change_by_baryonification_nu_gt_2"] = float(
    np.max(np.abs(stats["bf_converged"]["peaks"][hi] / stats["original"]["peaks"][hi] - 1)))
pdf_ok = stats["bf_converged"]["pdf"] > 1e-3
res["end_to_end"]["pdf_max_rel_diff"] = float(
    np.max(np.abs(stats["narcissus"]["pdf"][pdf_ok] / stats["bf_converged"]["pdf"][pdf_ok] - 1)))
print("end to end", res["end_to_end"], flush=True)

np.savez(f"{work}/narcissus_maps.npz", m_nar=m_nar, y_nar=y_nar, m_bft=m_bft, cl0=cl0, **{f"cl_{k}": v for k, v in cls.items()},
         **{f"{k}_{s}": v[s] for k, v in stats.items() for s in ("pdf", "peaks")}, nu=nu)
os.makedirs("validation/results", exist_ok=True)
json.dump(res, open("validation/results/baryonify_validation.json", "w"), indent=1)

# ----------------------------------------------------------------------------- 5. gradients
# On the 2,000 most massive haloes, so the reverse pass fits on a shared 29 GB machine.
del pairs, paint_pairs
sub = np.argsort(hM)[-2000:]
pairs = bfy.halo_pairs(cosmo, nside, ra[sub], dec[sub], hz[sub], hM[sub], epsilon_max=EPS)
paint_pairs = bfy.halo_pairs(cosmo, nside, ra[sub], dec[sub], hz[sub], hM[sub], epsilon_max=EPS, min_pixels=0)
z, M, c = jnp.asarray(hz[sub]), jnp.asarray(hM[sub]), jnp.asarray(hc[sub])
shell = jnp.asarray(counts)
w = jnp.asarray(np.random.default_rng(2).normal(size=counts.size))
names = ("M_c", "theta_ej", "eta")


def loss_bary(lp):
    p = dict(params, M_c=10 ** lp[0], theta_ej=lp[1], eta=lp[2])
    return jnp.sum(w * bfy.baryonify_shell(shell, pairs, make_table(p), z, M, c)) / counts.sum()


def loss_y(lp):
    p = dict(params, M_c=10 ** lp[0], theta_ej=lp[1], eta=lp[2])
    return jnp.sum(bfy.paint_shell(paint_pairs, make_table(p), z, M, c, field="y") ** 2) * 1e12


lp0 = jnp.array([np.log10(params["M_c"]), params["theta_ej"], params["eta"]])
res["gradients"] = {"n_halos": int(sub.size)}
for lname, fn in (("baryonify", loss_bary), ("paint_y", loss_y)):
    g, t_g = timed(jax.jit(jax.grad(fn)), lp0)
    f = jax.jit(fn)
    fd = []
    for i, h in enumerate((3e-5, 3e-5, 3e-5)):
        e = jnp.zeros(3).at[i].set(h)
        fd.append(float((f(lp0 + e) - f(lp0 - e)) / (2 * h)))
    res["gradients"][lname] = dict(params=["log10_M_c", "theta_ej", "eta"], grad=[float(v) for v in g], fd=fd,
                                   rel_diff=[float(abs(a / b - 1)) for a, b in zip(g, fd)], t_grad_s=t_g)
    print("grad", lname, res["gradients"][lname], flush=True)

# ----------------------------------------------------------------------------- 6. timing
res["timing"] = dict(
    narcissus=dict(pairs=res["t_pairs_s"], table=res["t_table_s"], baryonify=res["t_baryonify_s"],
                   paint_y=res["t_paint_s"]),
    baryonforge=dict(table_default=float(ref["t_table_disp_default"] + ref["t_table_y_default"] + ref["t_table_tau_default"]),
                     table_converged=float(ref["t_table_disp_converged"] + ref["t_table_y_converged"]
                                           + ref["t_table_tau_converged"]),
                     baryonify=float(ref["t_map_converged"]), paint_y=float(ref["t_y_map"])),
    threads=2, peak_rss_gb_this_process=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
)
json.dump(res, open("validation/results/baryonify_validation.json", "w"), indent=1)
print(json.dumps(res["timing"], indent=1))
