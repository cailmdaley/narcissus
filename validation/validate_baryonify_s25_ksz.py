"""Validate Schneider et al. (2025) profiles, linear-theory velocities, and kSZ painting.

Uses the same nside-1024 shell (z = 0.213-0.240) and 18,512 haloes above 1e14 Msun
as `validation/validate_baryonify.py`, plus a 6-shell Gaussian ensemble for the
linear-theory velocity field.

    python validation/validate_baryonify_s25_ksz.py --setup <workdir> [datadir]
    bfvenv/bin/python validation/baryonify_s25_reference.py <workdir> [datadir]
    python validation/validate_baryonify_s25_ksz.py <workdir> [datadir]

Writes `validation/results/baryonify_s25_ksz_validation.json` and
`docs/figures/baryonify_s25_ksz_validation.png`.
"""

from __future__ import annotations

import gc
import json
import math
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
import matplotlib
import numpy as np
from scipy.special import j0, spherical_jn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import lognormal, sht

args = sys.argv[1:]
setup_only = len(args) > 0 and args[0] == "--setup"
if setup_only:
    args = args[1:]
work = args[0]
data_dir = args[1] if len(args) > 1 else work

COSMO = dict(Omega_m=0.3175, Omega_b=0.049, h=0.6711, sigma8=0.834, n_s=0.9649, w0=-1.0, wa=0.0)
cosmo = theory.Cosmology(
    omega_m=COSMO["Omega_m"],
    omega_b=COSMO["Omega_b"],
    h=COSMO["h"],
    n_s=COSMO["n_s"],
    sigma_8=COSMO["sigma8"],
    A_s=None,
    m_nu=0.0,
)
Z_LO, Z_HI = 0.2129219, 0.2395602
EPS = 20.0
halos = np.load(f"{data_dir}/halos.npy")
hz, hM = halos["z"].astype(np.float64), halos["M"].astype(np.float64)
ra, dec = halos["ra"].astype(np.float64), halos["dec"].astype(np.float64)
rng = np.random.default_rng(1)
hc = np.asarray(bfy.duffy08_concentration(hM, hz, COSMO["h"])) * 10 ** rng.normal(0, 0.15, hM.size)
chi_lo, chi_hi = np.asarray(theory.comoving_distance(cosmo, jnp.array([Z_LO, Z_HI])))
proj_cutoff = float((chi_hi - chi_lo) / 2)
zg = np.array([Z_LO, Z_HI])
Mg = np.geomspace(hM.min() * 0.99, hM.max() * 1.01, 20)
cg = np.linspace(hc.min() * 0.99, hc.max() * 1.01, 6)
rg = np.geomspace(1e-3, 300.0, 1024)

if setup_only:
    os.makedirs(work, exist_ok=True)
    xi_r = np.geomspace(1e-9, 1e5, 8192)
    xi = np.asarray(bfy._xi_linear(cosmo, jnp.asarray(zg), jnp.asarray(xi_r)))
    np.savez(
        f"{work}/setup.npz",
        params=json.dumps(bfy.S25_PARAMS),
        cosmo=json.dumps(COSMO),
        z=zg,
        M=Mg,
        c=cg,
        r=rg,
        proj_cutoff=proj_cutoff,
        epsilon_max=EPS,
        halo_c=hc,
        xi_r=xi_r,
        xi_z=zg,
        xi=xi,
    )
    print("setup written, proj_cutoff =", proj_cutoff)
    sys.exit(0)

from astropy.io import fits  # noqa: E402

ref = np.load(f"{work}/reference_s25.npz")
counts = fits.open(f"{data_dir}/shell.fits.fz")[1].data.astype(np.float64)
nside = hp.npix2nside(counts.size)
res: dict = dict(nside=nside, n_halos=int(hM.size), proj_cutoff_mpc=proj_cutoff, epsilon_max=EPS)


def timed(fn, *a, n=1):
    jax.block_until_ready(fn(*a))
    t = time.time()
    for _ in range(n):
        out = jax.block_until_ready(fn(*a))
    return out, (time.time() - t) / n


# ----------------------------------------------------------------------------- 1. S25 tables
params = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S25_PARAMS.items()}


def make_table(p):
    return bfy.halo_table(
        p, cosmo, jnp.asarray(zg), jnp.asarray(Mg), jnp.asarray(cg), proj_cutoff=proj_cutoff, model="s25", r=rg
    )


table, res["t_table_s25_s"] = timed(jax.jit(make_table), params)
R200 = np.asarray(bfy.r200c(cosmo, jnp.asarray(Mg)[None, :, None, None], jnp.asarray(zg)[:, None, None, None]))
x = rg[None, None, None, :] / R200
sel = (x > 0.01) & (x < 10.0) & np.ones(table.y.shape, bool)
res["s25_tables"] = {}
for name in ("default", "converged"):
    d_ref = ref[f"disp_{name}"]
    entry = dict(
        max_abs_disp_diff_over_R200=float(
            np.max(np.abs(np.asarray(table.displacement) - d_ref)[sel] / np.broadcast_to(R200, sel.shape)[sel])
        ),
        max_abs_disp_over_R200=float(np.max(np.abs(d_ref)[sel] / np.broadcast_to(R200, sel.shape)[sel])),
    )
    for f in ("y", "tau"):
        a, b = np.asarray(getattr(table, f)), ref[f"{f}_{name}"]
        ok = sel & (b > 0)
        entry[f"max_rel_{f}_diff"] = float(np.max(np.abs(a[ok] / b[ok] - 1)))
        entry[f"median_rel_{f}_diff"] = float(np.median(np.abs(a[ok] / b[ok] - 1)))
    entry["bf_table_time_s"] = float(
        ref[f"t_table_disp_{name}"] + ref[f"t_table_y_{name}"] + ref[f"t_table_tau_{name}"]
    )
    res["s25_tables"][name] = entry
print("S25 tables:", json.dumps(res["s25_tables"], indent=1), "nar_s:", res["t_table_s25_s"], flush=True)

# ----------------------------------------------------------------------------- 2. S25 end-to-end maps
pairs = bfy.halo_pairs(cosmo, nside, ra, dec, hz, hM, epsilon_max=EPS)
z_j, M_j, c_j = jnp.asarray(hz), jnp.asarray(hM), jnp.asarray(hc)
bary = jax.jit(bfy.baryonify_shell)
m_nar, res["t_baryonify_s25_s"] = timed(bary, jnp.asarray(counts), pairs, table, z_j, M_j, c_j)
m_nar = np.asarray(m_nar)
bf_map = ref["map_converged"]
res["s25_maps"] = dict(
    rms_pixel_diff_vs_converged=float(np.sqrt(np.mean((m_nar - bf_map) ** 2))),
    rms_pixel_change=float(np.sqrt(np.mean((bf_map - counts) ** 2))),
    total_mass_rel_diff=float(m_nar.sum() / counts.sum() - 1),
    bf_baryonify_s=float(ref["t_map_converged"]),
)
del pairs, m_nar, bf_map

paint_pairs = bfy.halo_pairs(cosmo, nside, ra, dec, hz, hM, epsilon_max=EPS, min_pixels=0)
paint = jax.jit(bfy.paint_shell, static_argnames="field")
y_nar, res["t_paint_y_s25_s"] = timed(lambda *a: paint(*a, field="y"), paint_pairs, table, z_j, M_j, c_j)
y_nar = np.asarray(y_nar)
bf_y = ref["y_map"]
res["s25_maps"]["y_max_abs_diff_over_max"] = float(np.max(np.abs(y_nar - bf_y)) / bf_y.max())
res["s25_maps"]["y_rel_diff_sum"] = float(y_nar.sum() / bf_y.sum() - 1)
res["s25_maps"]["bf_paint_y_s"] = float(ref["t_y_map"])
del y_nar, bf_y

tau_nar, res["t_paint_tau_s25_s"] = timed(lambda *a: paint(*a, field="tau"), paint_pairs, table, z_j, M_j, c_j)
tau_nar = np.asarray(tau_nar)
bf_tau = ref["tau_map"]
res["s25_maps"]["tau_max_abs_diff_over_max"] = float(np.max(np.abs(tau_nar - bf_tau)) / bf_tau.max())
res["s25_maps"]["tau_rel_diff_sum"] = float(tau_nar.sum() / bf_tau.sum() - 1)
res["s25_maps"]["bf_paint_tau_s"] = float(ref["t_tau_map"])
print("S25 maps:", json.dumps(res["s25_maps"], indent=1), flush=True)
im_mid, ic_mid = 10, 3
ref_disp_mid = ref["disp_converged"][0, im_mid, ic_mid].copy()
ref_y_mid = ref["y_converged"][0, im_mid, ic_mid].copy()
ref_tau_mid = ref["tau_converged"][0, im_mid, ic_mid].copy()
ref_peak_rss = float(ref["peak_rss_gb"])
ref.close()
del tau_nar, bf_tau, ref
gc.collect()

# ----------------------------------------------------------------------------- 3. Linear-theory velocity field
zb = np.linspace(0.2, 0.8, 7)
windows = theory.tophat_windows(zb)
lmax_v = 192
nside_v = 128
t0 = time.time()
cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(cosmo, windows, lmax_v)
jax.block_until_ready(cl_vv)
t_vcls = time.time() - t0
cl_dd_np, cl_vd_np, cl_vv_np = np.asarray(cl_dd), np.asarray(cl_vd), np.asarray(cl_vv)

# Compare cl_dd against theory.shell_cls (linear)
cl_dd_ref = np.asarray(theory.shell_cls(cosmo, windows, lmax_v, nonlinear=False))
diag_dd = np.diagonal(cl_dd_np, axis1=0, axis2=1).T[:, 1:]
diag_ref = np.diagonal(cl_dd_ref, axis1=0, axis2=1).T[:, 1:]
dd_rel = float(np.max(np.abs(diag_dd / diag_ref - 1)))

# Compare cl_vv and cl_vd against direct spherical_jn quadrature at a few multipoles
k_q = np.geomspace(1e-4, 2.0, 4000)
dlnk_q = np.log(k_q[1] / k_q[0])
pk0_q = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k_q), jnp.array([0.0]))[0])
z_q = np.linspace(zb[2], zb[3], 64)
z_q_next = np.linspace(zb[3], zb[4], 64)


def _transfer_direct(z_arr, ell_val):
    chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_arr)))
    D = np.asarray(theory.linear_growth(cosmo, jnp.asarray(z_arr)))
    f = np.asarray(theory.growth_rate(cosmo, jnp.asarray(z_arr)))
    E = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_arr)))
    aHf = (100.0 * COSMO["h"] * E * f) / (1.0 + z_arr)
    w = np.ones_like(z_arr) / (z_arr[-1] - z_arr[0])
    x_kr = k_q[:, None] * chi[None, :]
    jl = spherical_jn(ell_val, x_kr)
    jlp = spherical_jn(ell_val, x_kr, derivative=True)
    td = np.trapezoid(w * D * jl, z_arr, axis=1)
    tv = np.trapezoid(w * D * aHf * jlp, z_arr, axis=1) / k_q
    return td, tv


quad_checks = {}
for lv in (2, 10, 30, 80):
    td2, tv2 = _transfer_direct(z_q, lv)
    td3, _ = _transfer_direct(z_q_next, lv)
    vv_q = float(np.sum((2.0 / math.pi) * dlnk_q * k_q**3 * pk0_q * tv2**2))
    vd_q = float(np.sum((2.0 / math.pi) * dlnk_q * k_q**3 * pk0_q * tv2 * td3))
    quad_checks[str(lv)] = dict(
        vv_rel_diff=float(abs(cl_vv_np[2, 2, lv] / vv_q - 1)),
        vd_rel_diff=float(abs(cl_vd_np[2, 3, lv] / vd_q - 1)),
        vv_fftlog=float(cl_vv_np[2, 2, lv]),
        vd_fftlog=float(cl_vd_np[2, 3, lv]),
    )

# 1D linear velocity RMS at z=0.226 (and for shell 2 at z~0.45)
z_mid_shell = 0.5 * (Z_LO + Z_HI)
D_s = float(theory.linear_growth(cosmo, jnp.array(z_mid_shell)))
f_s = float(theory.growth_rate(cosmo, jnp.array(z_mid_shell)))
E_s = float(theory.hubble_e(cosmo, jnp.array(z_mid_shell)))
aHf_s = 100.0 * COSMO["h"] * E_s * f_s / (1.0 + z_mid_shell)
sigma_v_3d = float(np.sqrt(np.sum(dlnk_q * k_q**3 * pk0_q * (D_s * aHf_s / k_q) ** 2) / (6.0 * math.pi**2)))
ell_v = np.arange(lmax_v + 1)
sigma_v_shell2 = float(np.sqrt(np.sum((2 * ell_v + 1) / (4 * math.pi) * cl_vv_np[2, 2])))

# Ensemble of 24 Gaussian realizations
n_ens = 24
vv_emp = np.zeros((n_ens, lmax_v + 1))
vd_fwd_emp = np.zeros((n_ens, lmax_v + 1))
vd_bwd_emp = np.zeros((n_ens, lmax_v + 1))
t_vshell_list = []
key = jax.random.key(42)
for i in range(n_ens):
    key, kd, kv = jax.random.split(key, 3)
    lat_d = lognormal.white_noise_latents(kd, lmax_v, (6,))
    d_alms = lognormal.correlate_latents(cl_dd, lat_d, lmax_v)
    d_maps = jnp.stack([sht.alm2map(d_alms[s], nside_v, lmax=lmax_v, nthreads=2) for s in range(6)], axis=0)
    lat_v = lognormal.white_noise_latents(kv, lmax_v, (6,))
    t0 = time.time()
    v_maps = bfy.linear_velocity_shells(d_maps, cl_dd, cl_vd, cl_vv, lat_v, lmax=lmax_v, nthreads=2)
    jax.block_until_ready(v_maps)
    t_vshell_list.append(time.time() - t0)
    v2_alm = sht.map2alm(v_maps[2], lmax_v, nthreads=2)
    d1_alm = sht.map2alm(d_maps[1], lmax_v, nthreads=2)
    d3_alm = sht.map2alm(d_maps[3], lmax_v, nthreads=2)
    vv_emp[i] = np.asarray(sht.alm2cl(v2_alm, lmax=lmax_v))
    vd_fwd_emp[i] = np.asarray(sht.alm2cl(v2_alm, d3_alm, lmax=lmax_v))
    vd_bwd_emp[i] = np.asarray(sht.alm2cl(v2_alm, d1_alm, lmax=lmax_v))

vv_mean = vv_emp.mean(axis=0)
vd_fwd_mean = vd_fwd_emp.mean(axis=0)
vd_bwd_mean = vd_bwd_emp.mean(axis=0)
band_v = (ell_v >= 5) & (ell_v <= 100)
# Chi-squared per dof for vv_mean vs cl_vv[2, 2]
var_vv = 2.0 / ((2 * ell_v + 1) * n_ens) * cl_vv_np[2, 2] ** 2
chi2_vv = float(np.mean((vv_mean[band_v] - cl_vv_np[2, 2, band_v]) ** 2 / var_vv[band_v]))
res["linear_velocity"] = dict(
    n_shells=6,
    z_edges=zb.tolist(),
    lmax=lmax_v,
    nside=nside_v,
    n_ensemble=n_ens,
    cl_dd_max_rel_diff_vs_theory=dd_rel,
    quadrature_checks=quad_checks,
    sigma_v_3d_z0226_kms=sigma_v_3d,
    sigma_v_shell2_kms=sigma_v_shell2,
    vv_chi2_per_dof_l5_100=chi2_vv,
    vv_mean_ratio_l5_100=float(np.mean(vv_mean[band_v] / cl_vv_np[2, 2, band_v])),
    vd_fwd_positive_sign=bool(np.mean(vd_fwd_mean[5:40]) > 0),
    vd_bwd_negative_sign=bool(np.mean(vd_bwd_mean[5:40]) < 0),
    vd_fwd_peak_ratio=float(np.max(vd_fwd_mean[5:40]) / np.max(cl_vd_np[2, 3, 5:40])),
    t_cls_s=t_vcls,
    t_shells_median_s=float(np.median(t_vshell_list)),
)
print("Linear velocity:", json.dumps(res["linear_velocity"], indent=1), flush=True)

# ----------------------------------------------------------------------------- 4. kSZ painting, power, and stacking
ksz_fn = jax.jit(lambda *a: 1e6 * bfy.paint_ksz(*a))  # microkelvin
rng_k = np.random.default_rng(7)
v_indep = rng_k.normal(0.0, sigma_v_3d, size=hM.size)
ksz_indep, res["t_paint_ksz_s"] = timed(ksz_fn, paint_pairs, table, z_j, M_j, c_j, jnp.asarray(v_indep))
ksz_indep = np.asarray(ksz_indep)

# Also draw a single-shell correlated linear velocity map on the real shell (at nside=128)
w_one = theory.tophat_windows(np.array([Z_LO, Z_HI]))
cdd1, cvd1, cvv1 = bfy.linear_velocity_cls(cosmo, w_one, lmax_v)
delta_real_128 = hp.ud_grade(counts / counts.mean() - 1.0, nside_v)
lat1 = lognormal.white_noise_latents(jax.random.key(99), lmax_v, (1,))
v_map_real = bfy.linear_velocity_shells(jnp.asarray(delta_real_128)[None, :], cdd1, cvd1, cvv1, lat1, lmax=lmax_v, nthreads=2)[0]
v_corr = np.asarray(bfy.halo_velocities(v_map_real, ra, dec))
ksz_corr = np.asarray(ksz_fn(paint_pairs, table, z_j, M_j, c_j, jnp.asarray(v_corr)))

# Exact 1-halo kSZ power spectrum prediction for this catalog
lmax_k = 2048
ell_k = np.arange(lmax_k + 1)
cl_ksz_indep = hp.anafast(ksz_indep, lmax=lmax_k)
cl_ksz_corr = hp.anafast(ksz_corr, lmax=lmax_k)
dl_factor = ell_k * (ell_k + 1) / (2.0 * math.pi)

# Compute Hankel transform of tau(R) on a subset of multipoles for the 1-halo prediction
ell_hm = np.unique(np.concatenate([np.arange(100, 500, 25), np.arange(500, lmax_k + 1, 50)]))
tau_curves = np.asarray(bfy._halo_curves(table, table.tau, z_j, M_j, c_j))
chi_h = np.asarray(paint_pairs.chi)
r_max_h = EPS * np.asarray(paint_pairs.r200)
dlnr = np.log(rg[1] / rg[0])
# Exact 1-halo Hankel transform in chunks of halos to keep memory small
cl_hm = np.zeros(ell_hm.size)
w_r = rg**2 * dlnr
for il, lv in enumerate(ell_hm):
    # Integrate in chunks of halos
    acc = 0.0
    for i in range(0, hM.size, 1000):
        sl = slice(i, min(i + 1000, hM.size))
        tc = tau_curves[sl] * (rg[None, :] <= r_max_h[sl, None])
        ch = chi_h[sl]
        u_l = 2.0 * math.pi / ch**2 * np.sum(tc * w_r[None, :] * j0(lv * rg[None, :] / ch[:, None]), axis=-1)
        acc += np.sum(v_indep[sl] ** 2 * u_l**2)
    cl_hm[il] = ((1e6 * theory.T_CMB) / theory.C_KMS) ** 2 / (4.0 * math.pi) * acc

# Bin empirical cl_ksz_indep around ell_hm
cl_indep_at_hm = np.array([np.mean(cl_ksz_indep[max(1, l - 12) : l + 13]) for l in ell_hm])
hm_band = (ell_hm >= 300) & (ell_hm <= 1000)
hm_ratio = cl_indep_at_hm[hm_band] / cl_hm[hm_band]

# Stacked kSZ profile recovery in mass bin 2e14 < M < 5e14
sel_m = (hM >= 2e14) & (hM < 5e14)
idx_m = np.flatnonzero(sel_m)
rb_edges = np.geomspace(1.0, 15.0, 11)
rb_mid = np.sqrt(rb_edges[:-1] * rb_edges[1:])
num_stack = np.zeros(rb_edges.size - 1)
den_stack = np.zeros(rb_edges.size - 1)
cnt_stack = np.zeros(rb_edges.size - 1)
num_corr = np.zeros(rb_edges.size - 1)
den_corr = np.zeros(rb_edges.size - 1)
# Use exact pair indices from paint_pairs
for h_idx in idx_m[:1500]:
    vec = hp.ang2vec(ra[h_idx], dec[h_idx], lonlat=True)
    rad = rb_edges[-1] / chi_h[h_idx]
    pixs = hp.query_disc(nside, vec, rad, inclusive=False)
    pvecs = np.array(hp.pix2vec(nside, pixs)).T
    r_p = np.linalg.norm(pvecs - vec[None, :], axis=-1) * chi_h[h_idx]
    b = np.searchsorted(rb_edges, r_p) - 1
    ok = (b >= 0) & (b < rb_edges.size - 1)
    b = b[ok]
    vi = v_indep[h_idx]
    vc = v_corr[h_idx]
    np.add.at(num_stack, b, vi * ksz_indep[pixs[ok]])
    np.add.at(den_stack, b, vi**2)
    np.add.at(num_corr, b, vc * ksz_corr[pixs[ok]])
    np.add.at(den_corr, b, vc**2)
    np.add.at(cnt_stack, b, 1)

tau_rec_indep = -(theory.C_KMS / (1e6 * theory.T_CMB)) * num_stack / np.maximum(den_stack, 1e-30)
tau_rec_corr = -(theory.C_KMS / (1e6 * theory.T_CMB)) * num_corr / np.maximum(den_corr, 1e-30)
# Exact mean input tau evaluated at rb_mid for those halos
tau_in_mean = np.mean(
    [np.interp(np.log(rb_mid), np.log(rg), tau_curves[h_idx]) for h_idx in idx_m[:1500]], axis=0
)
inner_ok = (rb_mid >= 1.5) & (rb_mid <= 6.0)
res["ksz"] = dict(
    sigma_v_indep_kms=float(np.std(v_indep)),
    sigma_v_corr_kms=float(np.std(v_corr)),
    dl_indep_at_l1000_uK2=float(dl_factor[1000] * np.mean(cl_ksz_indep[950:1050])),
    dl_indep_at_l2000_uK2=float(dl_factor[2000] * np.mean(cl_ksz_indep[1950:2048])),
    dl_corr_at_l1000_uK2=float(dl_factor[1000] * np.mean(cl_ksz_corr[950:1050])),
    dl_hm_at_l1000_uK2=float(1000 * 1001 / (2 * math.pi) * np.interp(1000, ell_hm, cl_hm)),
    hm_ratio_mean_l300_1000=float(np.mean(hm_ratio)),
    hm_ratio_max_dev_l300_1000=float(np.max(np.abs(hm_ratio - 1))),
    stack_n_halos=int(min(1500, idx_m.size)),
    stack_mass_range=[2e14, 5e14],
    stack_indep_median_rel_diff_1p5_6mpc=float(np.median(np.abs(tau_rec_indep[inner_ok] / tau_in_mean[inner_ok] - 1))),
    stack_corr_median_rel_diff_1p5_6mpc=float(np.median(np.abs(tau_rec_corr[inner_ok] / tau_in_mean[inner_ok] - 1))),
)
print("kSZ:", json.dumps(res["ksz"], indent=1), flush=True)
del paint_pairs, ksz_indep, ksz_corr, tau_curves

# ----------------------------------------------------------------------------- 5. Gradients (S25 + kSZ)
gc.collect()
sub = np.argsort(hM)[-500:]
pairs_g = bfy.halo_pairs(cosmo, nside, ra[sub], dec[sub], hz[sub], hM[sub], epsilon_max=EPS)
ppairs_g = bfy.halo_pairs(cosmo, nside, ra[sub], dec[sub], hz[sub], hM[sub], epsilon_max=EPS, min_pixels=0)
zs, Ms, cs = jnp.asarray(hz[sub]), jnp.asarray(hM[sub]), jnp.asarray(hc[sub])
vs = jnp.asarray(v_indep[sub])
shell_j = jnp.asarray(counts)
w_rand = jnp.asarray(np.random.default_rng(3).normal(size=counts.size))
pnames = ("log10_M_c", "theta_c", "mu_beta", "c_iga", "q2")
p0 = jnp.array([np.log10(bfy.S25_PARAMS["M_c"]), bfy.S25_PARAMS["theta_c"], bfy.S25_PARAMS["mu_beta"],
                bfy.S25_PARAMS["c_iga"], bfy.S25_PARAMS["q2"]])


def _pdict(pv):
    return dict(params, M_c=10.0 ** pv[0], theta_c=pv[1], mu_beta=pv[2], c_iga=pv[3], q2=pv[4])


def loss_bary(pv):
    return jnp.sum(w_rand * bfy.baryonify_shell(shell_j, pairs_g, make_table(_pdict(pv)), zs, Ms, cs)) / counts.sum()


def loss_y(pv):
    return jnp.sum(bfy.paint_shell(ppairs_g, make_table(_pdict(pv)), zs, Ms, cs, field="y") ** 2) * 1e12


def loss_ksz(pv):
    return jnp.sum(bfy.paint_ksz(ppairs_g, make_table(_pdict(pv)), zs, Ms, cs, vs) ** 2)


res["gradients"] = {"n_halos": int(sub.size)}
for lname, fn, step in (("baryonify_s25", loss_bary, 1e-6), ("paint_y_s25", loss_y, 1e-5), ("paint_ksz_s25", loss_ksz, 1e-5)):
    g, tg = timed(jax.jit(jax.grad(fn)), p0)
    f = jax.jit(fn)
    fd = []
    for i in range(p0.size):
        e = jnp.zeros_like(p0).at[i].set(step)
        fd.append(float((f(p0 + e) - f(p0 - e)) / (2 * step)))
    rel = [float(abs(a / b - 1)) if abs(b) > 1e-20 else float(abs(a - b)) for a, b in zip(g, fd)]
    res["gradients"][lname] = dict(params=list(pnames), grad=[float(v) for v in g], fd=fd, rel_diff=rel, t_grad_s=tg)
    print("grad", lname, rel, flush=True)

# Gradient w.r.t. v_los
t_fix = make_table(params)
gv = jax.grad(lambda vv: jnp.sum(bfy.paint_ksz(ppairs_g, t_fix, zs, Ms, cs, vv) ** 2))(vs)
e0 = jnp.zeros_like(vs).at[0].set(1e-3)
fd_v0 = float((jnp.sum(bfy.paint_ksz(ppairs_g, t_fix, zs, Ms, cs, vs + e0) ** 2)
               - jnp.sum(bfy.paint_ksz(ppairs_g, t_fix, zs, Ms, cs, vs - e0) ** 2)) / 2e-3)
res["gradients"]["ksz_v_los_0"] = dict(grad=float(gv[0]), fd=fd_v0, rel_diff=float(abs(gv[0] / fd_v0 - 1)))

res["peak_rss_gb_narcissus"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["peak_rss_gb_baryonforge"] = ref_peak_rss
os.makedirs("validation/results", exist_ok=True)
with open("validation/results/baryonify_s25_ksz_validation.json", "w") as f:
    json.dump(res, f, indent=1)

# ----------------------------------------------------------------------------- 6. Figure
plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))

# Panel A: S25 tables (disp/R200, y, tau) fractional residuals vs BaryonForge converged
ax = axes[0, 0]
xx = rg / R200[0, im_mid, 0, 0]
ok_p = (xx >= 0.01) & (xx <= 10.0)
ax.loglog(xx[ok_p], np.abs(np.asarray(table.displacement[0, im_mid, ic_mid])[ok_p] - ref_disp_mid[ok_p]) / R200[0, im_mid, 0, 0], label=r"$|\Delta d| / R_{200c}$")
ax.loglog(xx[ok_p], np.abs(np.asarray(table.y[0, im_mid, ic_mid])[ok_p] / ref_y_mid[ok_p] - 1), label=r"$|\Delta y / y|$")
ax.loglog(xx[ok_p], np.abs(np.asarray(table.tau[0, im_mid, ic_mid])[ok_p] / ref_tau_mid[ok_p] - 1), label=r"$|\Delta \tau / \tau|$")
ax.set_xlabel(r"$R / R_{200c}$")
ax.set_ylabel("Residual vs BaryonForge S25")
ax.set_title("Schneider et al. (2025) table residuals")
ax.set_ylim(1e-7, 1e-1)
ax.legend()

# Panel B: Linear-theory velocity power & cross-correlation
ax = axes[0, 1]
lb = ell_v[1:]
ax.loglog(lb, cl_vv_np[2, 2, 1:], label=r"Linear theory $C_\ell^{v_2 v_2}$")
ax.loglog(lb, vv_mean[1:], ls="--", label=f"Mean of {n_ens} realizations")
ax.loglog(lb, np.abs(cl_vd_np[2, 3, 1:]) * 1e3, label=r"$10^3\,|C_\ell^{v_2 \delta_3}|$ (theory)")
ax.loglog(lb, np.abs(vd_fwd_mean[1:]) * 1e3, ls=":", label=r"$10^3\,|C_\ell^{v_2 \delta_3}|$ (mean)")
ax.set_xlabel(r"Multipole $\ell$")
ax.set_ylabel(r"$C_\ell^{vv}$ [(km/s)$^2$] or $10^3 |C_\ell^{v\delta}|$")
ax.set_title("Linear-theory velocity spectra ($z \\in [0.4, 0.5]$)")
ax.set_xlim(2, lmax_v)
ax.legend(fontsize=8)

# Panel C: kSZ angular power spectrum vs 1-halo model
ax = axes[1, 0]
el_plot = np.arange(50, lmax_k + 1)
ax.loglog(el_plot, dl_factor[el_plot] * cl_ksz_indep[el_plot], alpha=0.35, lw=0.9, label="Painted kSZ (uncorr. $v$)")
ax.loglog(ell_hm, ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_indep_at_hm, "o", ms=3.5, label="Binned painted kSZ")
ax.loglog(ell_hm, ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_hm, lw=1.8, label="1-halo model (same halos)")
ax.loglog(el_plot, dl_factor[el_plot] * cl_ksz_corr[el_plot], alpha=0.35, lw=0.9, label="Painted kSZ (linear corr. $v$)")
ax.set_xlabel(r"Multipole $\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell^{\mathrm{kSZ}}$ [$\mu\mathrm{K}^2$]")
ax.set_title(r"Single-shell kSZ power ($M > 10^{14}\,M_\odot$, $z \approx 0.23$)")
ax.set_xlim(100, lmax_k)
ax.legend(fontsize=8)

# Panel D: Stacked kSZ profile recovery
ax = axes[1, 1]
ax.loglog(rb_mid, tau_in_mean, "k-", lw=1.8, label=r"Mean input $\tau(R)$")
ax.loglog(rb_mid, np.abs(tau_rec_indep), "o", label="Stacked (uncorr. $v$)")
ax.loglog(rb_mid, np.abs(tau_rec_corr), "s", ms=4, label="Stacked (linear corr. $v$)")
ax.set_xlabel(r"Comoving radius $R$ [Mpc]")
ax.set_ylabel(r"Optical depth $\tau$")
ax.set_title(r"Velocity-weighted kSZ stack ($2\text{--}5\times 10^{14}\,M_\odot$)")
ax.legend(fontsize=8)

fig.tight_layout()
os.makedirs("docs/figures", exist_ok=True)
fig.savefig("docs/figures/baryonify_s25_ksz_validation.png")
print("Done! Saved figure and results JSON. peak_rss_gb:", res["peak_rss_gb_narcissus"], flush=True)
