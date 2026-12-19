"""Validate full-variance linear halo velocities, omitted kSZ terms, and Websky kSZ comparison.

Runs under a 4 GB memory cap on 2 CPU threads:

    OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \
        systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \
        .venv/bin/python validation/validate_ksz_velocity_variance.py --part abc
    # then --part d, then --part plot (each stays well under 4 GB)

Writes `validation/results/ksz_velocity_variance.json` and `docs/figures/baryonify_ksz_variance_external.png`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import resource
import sys
import time
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import matplotlib
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.special import eval_legendre, j0, spherical_jn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import lognormal, sht

parser = argparse.ArgumentParser()
parser.add_argument("--part", choices=("abc", "d", "plot", "all"), default="all")
parser.add_argument("--data-dir", default="/mnt/cail/tmp/narcissus-builds/baryonify-shells/data")
parser.add_argument("--websky-pdf", default="/mnt/cail/tmp/narcissus-builds/gas-profiles-ksz/refs/websky/ksz.pdf")
parser.add_argument("--cache-dir", default="/mnt/cail/tmp/narcissus-builds/gas-profiles-ksz")
cli = parser.parse_args()
data_dir = cli.data_dir
websky_pdf = cli.websky_pdf
cache_dir = cli.cache_dir
os.makedirs(cache_dir, exist_ok=True)
pref = (bfy.T_CMB_UK / theory.C_KMS) ** 2 / (4.0 * math.pi)

# Cosmology matching the BaryonForge example shell (validate_baryonify_s25_ksz.py)
COSMO = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9649, sigma_8=0.834, A_s=None, m_nu=0.0)
# Websky cosmology (Stein et al. 2020, arXiv:2001.08787)
COSMO_WS = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)

res: dict = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_websky_ksz(pdf_path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract exact vector scatter points (ell, D_ell [uK^2]) from Websky Fig. 6 (ksz.pdf)."""
    raw = open(pdf_path, "rb").read()
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S)
    dec = zlib.decompress(streams[0]).decode("latin1")
    # Axis calibration from major ticks in ksz.pdf:
    # x (log10 ell): 100 -> 109.649063, 1000 -> 462.950645
    # y (linear D_ell [uK^2]): 0.5 -> 98.365421, step 65.232 per 0.5
    x100, dx = 109.649063, 462.950645 - 109.649063
    y0, dy = 33.133421, 130.464
    out = {}
    for name, col in (
        ("halo", "1 0.2705882353 0 rg"),
        ("field", "0.1215686275 0.4666666667 0.7058823529 rg"),
        ("total", "0.1843137255 0.3098039216 0.3098039216 rg"),
    ):
        idx = dec.find(col)
        q_block = dec[idx:].split("\nq\n", 1)[1].split("\nQ\n", 1)[0]
        pts = re.findall(r"1 0 0 1 ([\d\.\-]+) ([\d\.\-]+) cm /M\d+ Do", q_block)
        arr = np.cumsum(np.array([(float(x), float(y)) for x, y in pts]), axis=0)
        ell = 10.0 ** (2.0 + (arr[:, 0] - x100) / dx)
        dl = (arr[:, 1] - y0) / dy
        out[name] = (ell, dl)
    return out


# Tinker et al. (2008) Table 2 parameters for spherical overdensity Delta_m
_T08_DELTA = np.array([200, 300, 400, 600, 800, 1200, 1600, 2400, 3200], dtype=float)
_T08_A = np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260, 0.260, 0.260])
_T08_a = np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53, 2.66])
_T08_b = np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41])
_T08_c = np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24, 2.44])


def tinker08_dndlog10M_200c(cosmo: theory.Cosmology, M: np.ndarray, z: float) -> np.ndarray:
    """Tinker et al. (2008) halo mass function dn/dlog10(M_200c) in comoving Mpc^-3 dex^-1."""
    k = np.geomspace(1e-5, 1e2, 2048)
    pk = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k), jnp.array([z]))[0])
    lnk = np.log(k)
    rho_m0 = cosmo.omega_m * bfy._RHO_CRIT0_H2 * cosmo.h**2
    R = (3.0 * M / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)
    kr = R[:, None] * k[None, :]
    w = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3
    w = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, w)
    sig2 = np.trapezoid(k[None, :] ** 3 * pk[None, :] * w**2, lnk, axis=-1) / (2.0 * math.pi**2)
    sig = np.sqrt(sig2)
    dlnsig_inv_dlnM = -np.gradient(np.log(sig), np.log(M))

    ez = float(theory.hubble_e(cosmo, jnp.array(z)))
    om_z = cosmo.omega_m * (1.0 + z) ** 3 / ez**2
    delta_m = np.clip(200.0 / om_z, 200.0, 3200.0)
    ld = math.log10(delta_m)
    ld_tab = np.log10(_T08_DELTA)
    A = np.interp(ld, ld_tab, _T08_A) * (1.0 + z) ** -0.14
    a = np.interp(ld, ld_tab, _T08_a) * (1.0 + z) ** -0.06
    alpha = 10.0 ** (-((0.75 / math.log10(delta_m / 75.0)) ** 1.2))
    b = np.interp(ld, ld_tab, _T08_b) * (1.0 + z) ** (-alpha)
    c = np.interp(ld, ld_tab, _T08_c)
    f_sig = A * ((sig / b) ** (-a) + 1.0) * np.exp(-c / sig2)
    dn_dlnM = f_sig * (rho_m0 / M) * dlnsig_inv_dlnM
    return dn_dlnM * math.log(10.0)


def tinker10_bias_200c(cosmo: theory.Cosmology, M: np.ndarray, z: float) -> np.ndarray:
    """Tinker et al. (2010) halo bias b(M_200c, z)."""
    k = np.geomspace(1e-5, 1e2, 2048)
    pk = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k), jnp.array([z]))[0])
    lnk = np.log(k)
    rho_m0 = cosmo.omega_m * bfy._RHO_CRIT0_H2 * cosmo.h**2
    R = (3.0 * M / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)
    kr = R[:, None] * k[None, :]
    w = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3)
    sig = np.sqrt(np.trapezoid(k[None, :] ** 3 * pk[None, :] * w**2, lnk, axis=-1) / (2.0 * math.pi**2))
    dc = 1.686
    nu = dc / sig
    ez = float(theory.hubble_e(cosmo, jnp.array(z)))
    om_z = cosmo.omega_m * (1.0 + z) ** 3 / ez**2
    y = math.log10(200.0 / om_z)
    A = 1.0 + 0.24 * y * math.exp(-((4.0 / y) ** 4))
    a = 0.44 * y - 0.88
    B = 0.183
    b = 1.5
    C = 0.019 + 0.107 * y + 0.19 * math.exp(-((4.0 / y) ** 4))
    c = 2.4
    return 1.0 - A * nu**a / (nu**a + dc**a) + B * nu**b + C * nu**c


if cli.part in ("abc", "all"):
    # ---------------------------------------------------------------------------
    # A. Multi-shell variance recovery & cross-correlation preservation
    # ---------------------------------------------------------------------------
    print("=== A. Multi-shell variance recovery ===", flush=True)
    zb = np.linspace(0.2, 0.8, 7)
    windows = theory.tophat_windows(zb)
    lmax_v = 192
    nside_v = 128
    cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(COSMO, windows, lmax_v)
    cl_vv_np = np.asarray(cl_vv)
    ell_v = np.arange(lmax_v + 1)

    rng = np.random.default_rng(10)
    n_h = 20000
    theta_h = np.arccos(rng.uniform(-1.0, 1.0, n_h))
    phi_h = rng.uniform(0.0, 2.0 * math.pi, n_h)
    z_shells = [rng.uniform(zb[i], zb[i + 1], n_h) for i in range(6)]
    rms_3d_exp = np.array([math.sqrt(float(np.mean(np.asarray(bfy.linear_velocity_rms(COSMO, z_shells[i])) ** 2))) for i in range(6)])
    rms_shell_th = np.array([math.sqrt(float(np.sum((2 * ell_v + 1) / (4 * math.pi) * cl_vv_np[i, i]))) for i in range(6)])

    hv_shell = jax.jit(lambda m, t, p: bfy.halo_velocities(m, t, p))
    hv_full = jax.jit(lambda m, t, p, z, c, e: bfy.halo_velocities(m, t, p, cosmo=COSMO, z=z, cl_vv=c, latents=e))
    z_shells_j = [jnp.asarray(z) for z in z_shells]
    theta_hj, phi_hj = jnp.asarray(theta_h), jnp.asarray(phi_h)

    n_ens = 24
    var_sh = np.zeros((n_ens, 6))
    var_fl = np.zeros((n_ens, 6))
    cov_fwd_sh = np.zeros((n_ens, 5))
    cov_fwd_fl = np.zeros((n_ens, 5))
    key = jax.random.key(42)
    for r_idx in range(n_ens):
        key, kd, kv, ke = jax.random.split(key, 4)
        d_alms = lognormal.correlate_latents(cl_dd, lognormal.white_noise_latents(kd, lmax_v, (6,)), lmax_v)
        d_maps = jnp.stack([sht.alm2map(d_alms[s], nside_v, lmax=lmax_v, nthreads=2) for s in range(6)], axis=0)
        v_maps = bfy.linear_velocity_shells(d_maps, cl_dd, cl_vd, cl_vv,
                                            lognormal.white_noise_latents(kv, lmax_v, (6,)), lmax=lmax_v, nthreads=2)
        eta = jax.random.normal(ke, (6, n_h))
        dh_all = [np.asarray(hv_shell(d_maps[s], theta_hj, phi_hj)) for s in range(6)]
        for s in range(6):
            vs = np.asarray(hv_shell(v_maps[s], theta_hj, phi_hj))
            vf = np.asarray(hv_full(v_maps[s], theta_hj, phi_hj, z_shells_j[s], cl_vv[s, s], eta[s]))
            var_sh[r_idx, s] = np.var(vs)
            var_fl[r_idx, s] = np.var(vf)
            if s < 5:
                cov_fwd_sh[r_idx, s] = np.mean(vs * dh_all[s + 1])
                cov_fwd_fl[r_idx, s] = np.mean(vf * dh_all[s + 1])

    rms_sh_emp = np.sqrt(var_sh.mean(axis=0))
    rms_fl_emp = np.sqrt(var_fl.mean(axis=0))

    # Runtime of halo_velocities (jitted, already compiled)
    vm0 = v_maps[0]
    zj0 = z_shells_j[0]
    et0 = eta[0]
    t0 = time.time()
    for _ in range(20):
        jax.block_until_ready(hv_shell(vm0, theta_hj, phi_hj))
    t_hv_shell = (time.time() - t0) / 20
    t0 = time.time()
    for _ in range(20):
        jax.block_until_ready(hv_full(vm0, theta_hj, phi_hj, zj0, cl_vv[0, 0], et0))
    t_hv_full = (time.time() - t0) / 20

    # Gradients w.r.t. sigma_8 and omega_m
    def _loss_cosmo(x):
        c = theory.Cosmology(omega_m=x[0], omega_b=COSMO.omega_b, h=COSMO.h, n_s=COSMO.n_s, sigma_8=x[1], A_s=None, m_nu=0.0)
        return jnp.sum(bfy.halo_velocities(vm0, theta_h[:10], phi_h[:10], cosmo=c, z=zj0[:10],
                                           cl_vv=cl_vv[0, 0], latents=et0[:10]) ** 2)

    x0 = jnp.array([COSMO.omega_m, COSMO.sigma_8])
    gx = np.asarray(jax.grad(_loss_cosmo)(x0))
    eps = 1e-5
    fdx = np.array([float((_loss_cosmo(x0 + eps * jnp.eye(2)[i]) - _loss_cosmo(x0 - eps * jnp.eye(2)[i])) / (2 * eps)) for i in range(2)])
    grad_rel = np.abs(gx / fdx - 1.0).tolist()

    res["multishell_variance"] = dict(
        z_edges=zb.tolist(),
        n_ensemble=n_ens,
        n_halos_per_shell=n_h,
        rms_3d_theory_kms=rms_3d_exp.tolist(),
        rms_shell_theory_kms=rms_shell_th.tolist(),
        rms_shell_emp_kms=rms_sh_emp.tolist(),
        rms_full_emp_kms=rms_fl_emp.tolist(),
        full_to_3d_ratio=(rms_fl_emp / rms_3d_exp).tolist(),
        shell_to_3d_ratio=(rms_sh_emp / rms_3d_exp).tolist(),
        cov_fwd_shell_mean=cov_fwd_sh.mean(axis=0).tolist(),
        cov_fwd_full_mean=cov_fwd_fl.mean(axis=0).tolist(),
        cov_fwd_rel_diff=((cov_fwd_fl.mean(axis=0) - cov_fwd_sh.mean(axis=0)) / cov_fwd_sh.mean(axis=0)).tolist(),
        t_halo_velocities_shell_ms_20k=t_hv_shell * 1e3,
        t_halo_velocities_full_ms_20k=t_hv_full * 1e3,
        grad_rel_diff_omega_m_sigma_8=grad_rel,
    )
    print(json.dumps(res["multishell_variance"], indent=1), flush=True)
    del d_maps, v_maps, cl_dd, cl_vd, cl_vv
    gc.collect()

    # ---------------------------------------------------------------------------
    # B. Single-shell nside=1024 kSZ with full-variance correlated velocities
    # ---------------------------------------------------------------------------
    print("=== B. Single-shell nside=1024 kSZ ===", flush=True)
    Z_LO, Z_HI = 0.2129219, 0.2395602
    EPS = 20.0
    halos = np.load(f"{data_dir}/halos.npy")
    hz, hM = halos["z"].astype(np.float64), halos["M"].astype(np.float64)
    theta = np.radians(90.0 - halos["dec"].astype(np.float64))
    phi = np.radians(halos["ra"].astype(np.float64))
    rng_c = np.random.default_rng(1)
    hc = np.asarray(bfy.duffy08_concentration(hM, hz, COSMO.h)) * 10.0 ** rng_c.normal(0, 0.15, hM.size)
    chi_lo, chi_hi = np.asarray(theory.comoving_distance(COSMO, jnp.array([Z_LO, Z_HI])))
    proj_cutoff = float((chi_hi - chi_lo) / 2.0)

    with fits.open(f"{data_dir}/shell.fits.fz") as hdul:
        counts = hdul[1].data.astype(np.float64)
    nside = hp.npix2nside(counts.size)
    delta_128 = hp.ud_grade(counts / counts.mean() - 1.0, nside_v)
    del counts
    gc.collect()

    w_one = theory.tophat_windows(np.array([Z_LO, Z_HI]))
    cdd1, cvd1, cvv1 = bfy.linear_velocity_cls(COSMO, w_one, lmax_v)
    lat1 = lognormal.white_noise_latents(jax.random.key(99), lmax_v, (1,))
    v_map_real = bfy.linear_velocity_shells(jnp.asarray(delta_128)[None, :], cdd1, cvd1, cvv1, lat1, lmax=lmax_v, nthreads=2)[0]
    eta_h = jax.random.normal(jax.random.key(202), (hM.size,))
    v_shell = np.asarray(bfy.halo_velocities(v_map_real, theta, phi))
    v_full = np.asarray(bfy.halo_velocities(v_map_real, theta, phi, cosmo=COSMO, z=hz, cl_vv=cvv1[0, 0], latents=eta_h))
    sig_3d_h = np.asarray(bfy.linear_velocity_rms(COSMO, hz))
    v_indep = np.random.default_rng(7).normal(0.0, 1.0, size=hM.size) * sig_3d_h
    var_shell_th = float(np.sum((2 * ell_v + 1) / (4 * math.pi) * np.asarray(cvv1[0, 0])))
    dh_real = np.asarray(bfy.halo_velocities(jnp.asarray(delta_128), theta, phi))

    zg = np.array([Z_LO, Z_HI])
    Mg = np.geomspace(hM.min() * 0.99, hM.max() * 1.01, 20)
    cg = np.linspace(hc.min() * 0.99, hc.max() * 1.01, 6)
    rg = np.geomspace(1e-3, 300.0, 1024)
    params = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S25_PARAMS.items()}
    table = bfy.halo_table(params, COSMO, jnp.asarray(zg), jnp.asarray(Mg), jnp.asarray(cg),
                           proj_cutoff=proj_cutoff, model="s25", r=rg)
    paint_pairs = bfy.halo_pairs(COSMO, nside, theta, phi, hz, hM, epsilon_max=EPS, min_pixels=0)
    z_j, M_j, c_j = jnp.asarray(hz), jnp.asarray(hM), jnp.asarray(hc)
    ksz_fn = jax.jit(bfy.paint_ksz)

    lmax_k = 2048
    ell_k = np.arange(lmax_k + 1)
    dl_fac = ell_k * (ell_k + 1) / (2.0 * math.pi)

    cl_indep = hp.anafast(np.asarray(ksz_fn(paint_pairs, table, z_j, M_j, c_j, jnp.asarray(v_indep))), lmax=lmax_k)
    cl_shell = hp.anafast(np.asarray(ksz_fn(paint_pairs, table, z_j, M_j, c_j, jnp.asarray(v_shell))), lmax=lmax_k)
    ksz_full = np.asarray(ksz_fn(paint_pairs, table, z_j, M_j, c_j, jnp.asarray(v_full)))
    cl_full = hp.anafast(ksz_full, lmax=lmax_k)

    # Stacked profile recovery with v_full
    tau_curves = np.asarray(bfy._halo_curves(table, table.tau, z_j, M_j, c_j))
    chi_h = np.asarray(paint_pairs.chi)
    r_max_h = EPS * np.asarray(paint_pairs.r200)
    del paint_pairs
    gc.collect()

    # Exact 1-halo Hankel prediction
    ell_hm = np.array([100, 150, 200, 300, 400, 500, 700, 1000, 1300, 1600, 2000], dtype=float)
    dlnr = math.log(rg[1] / rg[0])
    w_r = rg**2 * dlnr
    u_l_all = np.zeros((hM.size, ell_hm.size))
    for il, lv in enumerate(ell_hm):
        for i in range(0, hM.size, 1000):
            sl = slice(i, min(i + 1000, hM.size))
            tc = tau_curves[sl] * (rg[None, :] <= r_max_h[sl, None])
            ch = chi_h[sl]
            u_l_all[sl, il] = 2.0 * math.pi / ch**2 * np.sum(tc * w_r[None, :] * j0(lv * rg[None, :] / ch[:, None]), axis=-1)
    pref = (bfy.T_CMB_UK / theory.C_KMS) ** 2 / (4.0 * math.pi)
    cl_1h_th = pref * np.sum(sig_3d_h[:, None] ** 2 * u_l_all**2, axis=0)
    cl_1h_real = pref * np.sum(v_full[:, None] ** 2 * u_l_all**2, axis=0)

    # Stack check (v_full)
    idx_m = np.flatnonzero((hM >= 2e14) & (hM < 5e14))[:1500]
    rb_edges = np.geomspace(1.0, 15.0, 11)
    rb_mid = np.sqrt(rb_edges[:-1] * rb_edges[1:])
    num_f = np.zeros(rb_mid.size)
    den_f = np.zeros(rb_mid.size)
    for h_idx in idx_m:
        vec = hp.ang2vec(theta[h_idx], phi[h_idx])
        pixs = hp.query_disc(nside, vec, rb_edges[-1] / chi_h[h_idx], inclusive=False)
        pvecs = np.array(hp.pix2vec(nside, pixs)).T
        r_p = np.linalg.norm(pvecs - vec[None, :], axis=-1) * chi_h[h_idx]
        b = np.searchsorted(rb_edges, r_p) - 1
        ok = (b >= 0) & (b < rb_mid.size)
        vf = v_full[h_idx]
        np.add.at(num_f, b[ok], vf * ksz_full[pixs[ok]])
        np.add.at(den_f, b[ok], vf**2)
    tau_rec_full = -(theory.C_KMS / bfy.T_CMB_UK) * num_f / np.maximum(den_f, 1e-30)
    tau_in_mean = np.mean([np.interp(np.log(rb_mid), np.log(rg), tau_curves[h_idx]) for h_idx in idx_m], axis=0)
    inner_ok = (rb_mid >= 1.5) & (rb_mid <= 6.0)
    del ksz_full, tau_curves
    gc.collect()

    cl_full_bin = np.array([np.mean(cl_full[max(1, int(l) - 25) : int(l) + 26]) for l in ell_hm])
    band = (ell_hm >= 300) & (ell_hm <= 1000)

    res["single_shell_ksz"] = dict(
        z_range=[Z_LO, Z_HI],
        dchi_mpc=float(chi_hi - chi_lo),
        n_halos=int(hM.size),
        sigma_v_3d_rms_kms=float(np.sqrt(np.mean(sig_3d_h**2))),
        sigma_v_shell_theory_kms=math.sqrt(var_shell_th),
        sigma_v_shell_emp_kms=float(np.std(v_shell)),
        sigma_v_full_emp_kms=float(np.std(v_full)),
        sigma_v_indep_emp_kms=float(np.std(v_indep)),
        shell_variance_fraction=float(var_shell_th / np.mean(sig_3d_h**2)),
        dl_indep_l1000_uK2=float(dl_fac[1000] * np.mean(cl_indep[950:1050])),
        dl_shell_l1000_uK2=float(dl_fac[1000] * np.mean(cl_shell[950:1050])),
        dl_full_l1000_uK2=float(dl_fac[1000] * np.mean(cl_full[950:1050])),
        dl_1h_th_l1000_uK2=float(1000 * 1001 / (2 * math.pi) * np.interp(1000, ell_hm, cl_1h_th)),
        dl_full_l2000_uK2=float(dl_fac[2000] * np.mean(cl_full[1950:2048])),
        full_to_1h_ratio_mean_l300_1000=float(np.mean(cl_full_bin[band] / cl_1h_th[band])),
        stack_full_median_rel_diff_1p5_6mpc=float(np.median(np.abs(tau_rec_full[inner_ok] / tau_in_mean[inner_ok] - 1.0))),
    )
    print(json.dumps(res["single_shell_ksz"], indent=1), flush=True)

    # ---------------------------------------------------------------------------
    # C. Quantify omitted terms: 2-halo residual velocity correlation & nonlinear v
    # ---------------------------------------------------------------------------
    print("=== C. Omitted terms (2-halo residual & nonlinear v) ===", flush=True)
    z_mid = 0.5 * (Z_LO + Z_HI)
    k_q = np.geomspace(2e-5, 40.0, 4096)
    lnk_q = np.log(k_q)
    pk0_q = np.asarray(theory.linear_matter_power(COSMO, jnp.asarray(k_q), jnp.array([0.0]))[0])
    D_m = float(theory.linear_growth(COSMO, jnp.array(z_mid)))
    f_m = float(theory.growth_rate(COSMO, jnp.array(z_mid)))
    E_m = float(theory.hubble_e(COSMO, jnp.array(z_mid)))
    aHfD = 100.0 * COSMO.h * E_m * f_m * D_m / (1.0 + z_mid)

    # 1) 3D linear velocity correlation functions Psi_perp(r) and Psi_par(r)
    r_corr = np.geomspace(0.5, 400.0, 200)
    kr = k_q[None, :] * r_corr[:, None]
    j0_kr = np.where(kr < 1e-4, 1.0 - kr**2 / 6.0, np.sin(kr) / np.where(kr < 1e-4, 1.0, kr))
    j1_over_kr = np.where(kr < 1e-4, 1.0 / 3.0 - kr**2 / 30.0, (np.sin(kr) / kr - np.cos(kr)) / kr**2)
    psi_perp = (aHfD**2 / (2.0 * math.pi**2)) * np.trapezoid(k_q[None, :] * pk0_q[None, :] * j1_over_kr, lnk_q, axis=-1)
    psi_par = (aHfD**2 / (2.0 * math.pi**2)) * np.trapezoid(k_q[None, :] * pk0_q[None, :] * (j0_kr - 2.0 * j1_over_kr), lnk_q, axis=-1)

    # Shell-map angular velocity correlation C_shell(theta)
    th_grid = np.linspace(0.0, 0.5, 200)
    cvv_1d = np.asarray(cvv1[0, 0])
    c_shell_th = np.zeros_like(th_grid)
    for l in range(1, lmax_v + 1):
        c_shell_th += (2 * l + 1) / (4 * math.pi) * cvv_1d[l] * eval_legendre(l, np.cos(th_grid))

    # Direct pairwise 2-halo kSZ sum on the 18,512 real halos (pairs within 120 Mpc)
    uvec = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    pos3d = uvec * chi_h[:, None]
    tree = cKDTree(pos3d)
    pair_idx = tree.query_pairs(r=120.0, output_type="ndarray")
    print(f"Pairwise count (r < 120 Mpc): {pair_idx.shape[0]}", flush=True)

    cl_2h_full = np.zeros(ell_hm.size)
    cl_2h_shell = np.zeros(ell_hm.size)
    # Process pairs in chunks to keep memory tiny
    for i0 in range(0, pair_idx.shape[0], 200_000):
        i1 = min(i0 + 200_000, pair_idx.shape[0])
        a, b = pair_idx[i0:i1, 0], pair_idx[i0:i1, 1]
        dr = pos3d[b] - pos3d[a]
        dist = np.linalg.norm(dr, axis=-1)
        n_hat = 0.5 * (uvec[a] + uvec[b])
        n_hat /= np.linalg.norm(n_hat, axis=-1, keepdims=True)
        mu = np.sum(dr * n_hat, axis=-1) / np.maximum(dist, 1e-12)
        pp = np.interp(dist, r_corr, psi_perp, left=psi_perp[0], right=0.0)
        pa = np.interp(dist, r_corr, psi_par, left=psi_par[0], right=0.0)
        vv_full = pp + (pa - pp) * mu**2
        cos_th = np.clip(np.sum(uvec[a] * uvec[b], axis=-1), -1.0, 1.0)
        ang = np.arccos(cos_th)
        vv_sh = np.interp(ang, th_grid, c_shell_th, right=0.0)
        uu = u_l_all[a] * u_l_all[b]  # (npair, n_ell)
        # Factor 2 for unordered pairs (a, b) and (b, a)
        j0_la = j0(ang[:, None] * ell_hm[None, :])
        cl_2h_full += 2.0 * np.sum(vv_full[:, None] * uu * j0_la, axis=0)
        cl_2h_shell += 2.0 * np.sum(vv_sh[:, None] * uu * j0_la, axis=0)
    cl_2h_full *= pref
    cl_2h_shell *= pref
    cl_2h_omitted = cl_2h_full - cl_2h_shell
    cl_tot_linear = cl_1h_th + cl_2h_full
    del pair_idx, tree, pos3d, uvec
    gc.collect()

    # 2) Nonlinear velocity scale breakdown
    cum_var = np.array([np.trapezoid((k_q * pk0_q)[k_q <= kc], lnk_q[k_q <= kc]) for kc in (0.05, 0.1, 0.2, 0.5, 1.0)])
    tot_int = np.trapezoid(k_q * pk0_q, lnk_q)
    frac_above = {str(kc): float(1.0 - cv / tot_int) for kc, cv in zip((0.05, 0.1, 0.2, 0.5, 1.0), cum_var)}
    # Bel et al. (2019) style damping P_tt ~ P_lin * exp(-k / k_theta) for k_theta = 0.2, 0.3 Mpc^-1
    # and nonlinear halofit matter power at z_mid
    pk_nl_z = np.asarray(theory.nonlinear_matter_power(COSMO, jnp.asarray(k_q), jnp.array([z_mid]))[0])
    pk_lin_z = pk0_q * D_m**2
    var_ratio_damped_02 = float(np.trapezoid(k_q * pk0_q * np.exp(-k_q / 0.2), lnk_q) / tot_int)
    var_ratio_damped_03 = float(np.trapezoid(k_q * pk0_q * np.exp(-k_q / 0.3), lnk_q) / tot_int)
    var_ratio_nl_matter = float(np.trapezoid(k_q * pk_nl_z, lnk_q) / np.trapezoid(k_q * pk_lin_z, lnk_q))

    res["omitted_terms"] = dict(
        ell=ell_hm.tolist(),
        dl_1h_uK2=(ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_1h_th).tolist(),
        dl_2h_full_uK2=(ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_2h_full).tolist(),
        dl_2h_shell_uK2=(ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_2h_shell).tolist(),
        dl_2h_omitted_uK2=(ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_2h_omitted).tolist(),
        omitted_frac_of_total=(cl_2h_omitted / cl_tot_linear).tolist(),
        full_2h_frac_of_total=(cl_2h_full / cl_tot_linear).tolist(),
        psi_perp_at_10mpc_ratio=float(np.interp(10.0, r_corr, psi_perp) / psi_perp[0]),
        psi_par_at_10mpc_ratio=float(np.interp(10.0, r_corr, psi_par) / psi_par[0]),
        psi_perp_at_30mpc_ratio=float(np.interp(30.0, r_corr, psi_perp) / psi_perp[0]),
        psi_par_at_30mpc_ratio=float(np.interp(30.0, r_corr, psi_par) / psi_par[0]),
        linear_var_frac_above_k_mpc_inv=frac_above,
        damped_ptt_var_ratio_ktheta_0p2=var_ratio_damped_02,
        damped_ptt_var_ratio_ktheta_0p3=var_ratio_damped_03,
        nonlinear_pdd_var_ratio=var_ratio_nl_matter,
    )
    print(json.dumps(res["omitted_terms"], indent=1), flush=True)

    # Save Part A-C cache if running split
    np.savez(f"{cache_dir}/val_abc.npz", ell_k=ell_k, cl_indep=cl_indep, cl_shell=cl_shell, cl_full=cl_full,
             cl_full_bin=cl_full_bin, ell_hm=ell_hm, cl_1h_th=cl_1h_th, cl_2h_full=cl_2h_full,
             cl_2h_shell=cl_2h_shell, cl_2h_omitted=cl_2h_omitted, cl_tot_linear=cl_tot_linear)
    with open(f"{cache_dir}/val_abc.json", "w") as f:
        json.dump(res, f, indent=1)
    if cli.part == "abc":
        print("Saved val_abc cache. peak_rss_gb:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        sys.exit(0)
    jax.clear_caches()
    gc.collect()


if cli.part in ("d", "all"):
    # ---------------------------------------------------------------------------
    # D. Multi-shell painted kSZ lightcone vs Websky Halo (arXiv:2001.08787)
    # ---------------------------------------------------------------------------
    print("=== D. Lightcone kSZ vs Websky Halo ===", flush=True)
    ws = extract_websky_ksz(websky_pdf)
    ws_ell_h, ws_dl_h = ws["halo"]
    ws_ell_t, ws_dl_t = ws["total"]
    ws_summary = {}
    for l0 in (500, 1000, 1500, 2000, 3000):
        sel = np.abs(ws_ell_h - l0) <= 25
        ws_summary[str(l0)] = dict(
            halo_uK2=float(np.mean(ws_dl_h[sel])),
            total_uK2=float(np.mean(ws_dl_t[sel])),
        )
    print("Websky Fig. 6 extracted:", ws_summary, flush=True)

    # Paint a 20-shell lightcone z in [0.05, 4.55] on a polar cap (f_sky = 0.015, ~619 deg^2)
    # at nside = 2048 using Websky's cosmology and cut: M_200c > 1e13 Msun, theta_200c > 0.5 arcmin.
    nside_lc = 2048
    f_sky = 0.015
    theta_cap = math.acos(1.0 - 2.0 * f_sky)  # ~14.0 deg
    z_edges_lc = np.geomspace(0.05, 4.55, 21)
    logM_grid = np.linspace(12.0, 15.8, 120)
    M_grid = 10.0**logM_grid
    rg_lc = np.geomspace(1e-3, 100.0, 256)
    ell_lc_hm = np.array([200, 300, 500, 700, 1000, 1500, 2000, 2500, 3000], dtype=float)
    dlnr_lc = math.log(rg_lc[1] / rg_lc[0])
    wr_lc = rg_lc**2 * dlnr_lc

    ksz_cap_map = np.zeros(12 * nside_lc**2, dtype=np.float32)
    cl_lc_1h_13 = np.zeros(ell_lc_hm.size)
    cl_lc_1h_13_comp = np.zeros(ell_lc_hm.size)  # Websky-style overdensity-3 sphere compensation
    cl_lc_1h_14 = np.zeros(ell_lc_hm.size)
    cl_lc_1h_12 = np.zeros(ell_lc_hm.size)
    n_painted_tot = 0
    rng_lc = np.random.default_rng(2026)

    # Pre-compute linear velocity RMS at shell midpoints and draw coherent shell velocities
    z_mids_lc = 0.5 * (z_edges_lc[:-1] + z_edges_lc[1:])
    w_lc = theory.tophat_windows(z_edges_lc)
    _, _, cvv_lc = bfy.linear_velocity_cls(COSMO_WS, w_lc, lmax=64, n_k=1024)
    cvv_lc_np = np.asarray(cvv_lc)
    ell_64 = np.arange(65)

    params_ws = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S25_PARAMS.items()}
    t_lc_start = time.time()
    for s in range(z_edges_lc.size - 1):
        z0, z1 = float(z_edges_lc[s]), float(z_edges_lc[s + 1])
        zm = 0.5 * (z0 + z1)
        chi0, chi1, chim = np.asarray(theory.comoving_distance(COSMO_WS, jnp.array([z0, z1, zm])))
        dV_full = 4.0 * math.pi / 3.0 * (chi1**3 - chi0**3)
        pcut = 0.5 * (chi1 - chi0)
        dndlM = tinker08_dndlog10M_200c(COSMO_WS, M_grid, zm)
        r200_g = np.asarray(bfy.r200c(COSMO_WS, jnp.asarray(M_grid), jnp.array(zm)))
        th_arcmin = r200_g / chim * (180.0 / math.pi * 60.0)
        sig_v = float(bfy.linear_velocity_rms(COSMO_WS, zm))

        # Build compact table for this shell (1 z, 20 M, 3 c)
        c_med = np.asarray(bfy.duffy08_concentration(jnp.asarray(M_grid), jnp.array(zm), COSMO_WS.h))
        Mg_s = np.geomspace(1e12, 6e15, 24)
        cg_s = np.linspace(max(1.0, c_med.min() * 0.8), c_med.max() * 1.2, 3)
        tab_s = bfy.halo_table(params_ws, COSMO_WS, jnp.array([zm]), jnp.asarray(Mg_s), jnp.asarray(cg_s),
                               proj_cutoff=pcut, model="s25", r=rg_lc, n_grid=1024)

        # Analytic 1-halo Hankel integral for this shell
        tau_g = np.asarray(bfy._halo_curves(tab_s, tab_s.tau, jnp.full_like(M_grid, zm), jnp.asarray(M_grid), jnp.asarray(c_med)))
        ez = float(theory.hubble_e(COSMO_WS, jnp.array(zm)))
        om_z = COSMO_WS.omega_m * (1.0 + zm) ** 3 / ez**2
        # Websky compensation sphere at overdensity 3 (mean matter) -> R_3 = (200 / (3 * om_z))^(1/3) R_200c
        r3_g = (200.0 / (3.0 * om_z)) ** (1.0 / 3.0) * r200_g
        # Total projected optical depth within 10 R_200c
        mask_r = rg_lc[None, :] <= (10.0 * r200_g[:, None])
        tau_tot = 2.0 * math.pi / chim**2 * np.sum(tau_g * mask_r * wr_lc[None, :], axis=-1)
        for il, lv in enumerate(ell_lc_hm):
            u_g = 2.0 * math.pi / chim**2 * np.sum(tau_g * mask_r * wr_lc[None, :] * j0(lv * rg_lc[None, :] / chim), axis=-1)
            x3 = lv * r3_g / chim
            w_sph = np.where(x3 < 1e-4, 1.0 - x3**2 / 10.0, 3.0 * (np.sin(x3) - x3 * np.cos(x3)) / np.maximum(x3, 1e-12) ** 3)
            u_comp = u_g - tau_tot * w_sph
            integrand = pref * dV_full * sig_v**2 * dndlM * u_g**2
            integrand_comp = pref * dV_full * sig_v**2 * dndlM * u_comp**2
            cl_lc_1h_12[il] += np.trapezoid(integrand, logM_grid)
            sel13 = (M_grid >= 1e13) & (th_arcmin > 0.5)
            cl_lc_1h_13[il] += np.trapezoid(integrand * sel13, logM_grid)
            cl_lc_1h_13_comp[il] += np.trapezoid(integrand_comp * sel13, logM_grid)
            sel14 = (M_grid >= 1e14) & (th_arcmin > 0.5)
            cl_lc_1h_14[il] += np.trapezoid(integrand * sel14, logM_grid)

        # Sample halos in the polar cap (M_200c > 1e13 Msun & theta_200c > 0.5 arcmin)
        sel_cut = (M_grid >= 1e13) & (th_arcmin > 0.5)
        if np.any(sel_cut):
            pdf = dndlM * sel_cut
            n_exp = dV_full * f_sky * np.trapezoid(pdf, logM_grid)
            n_draw = int(rng_lc.poisson(n_exp))
            if n_draw > 0:
                cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(logM_grid))
                cdf = np.concatenate([[0.0], cdf / cdf[-1]])
                u = rng_lc.random(n_draw)
                lM_d = np.interp(u, cdf, logM_grid)
                M_d = 10.0**lM_d
                z_d = np.full(n_draw, zm)
                c_d = np.asarray(bfy.duffy08_concentration(jnp.asarray(M_d), jnp.asarray(z_d), COSMO_WS.h))
                th_d = np.arccos(rng_lc.uniform(math.cos(theta_cap), 1.0, n_draw))
                ph_d = rng_lc.uniform(0.0, 2.0 * math.pi, n_draw)
                # Full-variance halo velocities (coherent low-l shell map + residual)
                lat_s = lognormal.white_noise_latents(jax.random.key(1000 + s), 64, (1,))
                v_alm_s = lognormal.correlate_latents(cvv_lc[s : s + 1, s : s + 1], lat_s, 64)[0]
                v_map_s = sht.alm2map(v_alm_s, 64, lmax=64, nthreads=2)
                eta_d = jax.random.normal(jax.random.key(2000 + s), (n_draw,))
                v_d = bfy.halo_velocities(v_map_s, th_d, ph_d, cosmo=COSMO_WS, z=z_d, cl_vv=cvv_lc[s, s], latents=eta_d)
                pairs_s = bfy.halo_pairs(COSMO_WS, nside_lc, th_d, ph_d, z_d, M_d, epsilon_max=10.0, min_pixels=0, chunk=1 << 19)
                ksz_cap_map += np.asarray(bfy.paint_ksz(pairs_s, tab_s, jnp.asarray(z_d), jnp.asarray(M_d), jnp.asarray(c_d), v_d), dtype=np.float32)
                n_painted_tot += n_draw
                del pairs_s, v_d, v_map_s
        del tab_s
        gc.collect()
        print(f"  shell {s:02d} z=[{z0:.2f},{z1:.2f}]: cum halos painted = {n_painted_tot}", flush=True)

    t_lc_s = time.time() - t_lc_start
    jax.clear_caches()
    # Smooth cosine apodization mask on the polar cap (touching only pixels inside theta_cap)
    cap_pix = hp.query_disc(nside_lc, np.array([0.0, 0.0, 1.0]), theta_cap)
    cap_th, _ = hp.pix2ang(nside_lc, cap_pix)
    th_in = theta_cap - math.radians(1.5)
    w_cap = np.where(cap_th <= th_in, 1.0,
                     0.5 * (1.0 + np.cos(math.pi * (cap_th - th_in) / (theta_cap - th_in))))
    f_sky_eff = float(np.sum(w_cap**2) / (12 * nside_lc**2))
    masked_cap = np.zeros(12 * nside_lc**2, dtype=np.float64)
    masked_cap[cap_pix] = ksz_cap_map[cap_pix].astype(np.float64) * w_cap
    del ksz_cap_map, cap_pix, cap_th, w_cap
    gc.collect()
    lmax_lc = 3000
    alm_cap = sht.map2alm(jnp.asarray(masked_cap), lmax_lc, nthreads=2)
    del masked_cap
    gc.collect()
    cl_cap = np.asarray(sht.alm2cl(alm_cap, lmax=lmax_lc)) / f_sky_eff
    del alm_cap
    gc.collect()

    dl_cap_at = {}
    for l0 in (500, 1000, 1500, 2000, 3000):
        sl = slice(max(1, l0 - 50), min(lmax_lc + 1, l0 + 51))
        dl_cap_at[str(l0)] = float(l0 * (l0 + 1) / (2 * math.pi) * np.mean(cl_cap[sl]))

    dl_lc_fac = ell_lc_hm * (ell_lc_hm + 1) / (2 * math.pi)
    res["websky_comparison"] = dict(
        reference="Stein et al. (2020), arXiv:2001.08787, Fig. 6 (WebSky Halo, M_200c > 1e13 Msun, theta_200c > 0.5 arcmin, 0 < z < 4.6)",
        nside=nside_lc,
        f_sky_cap=f_sky,
        f_sky_eff_apod=f_sky_eff,
        z_range=[0.05, 4.55],
        n_shells=20,
        n_halos_painted=n_painted_tot,
        t_paint_lightcone_s=t_lc_s,
        websky_dl=ws_summary,
        painted_dl_uK2=dl_cap_at,
        ell_hm=ell_lc_hm.tolist(),
        hm_1h_m1e12_uK2=(dl_lc_fac * cl_lc_1h_12).tolist(),
        hm_1h_m1e13_uK2=(dl_lc_fac * cl_lc_1h_13).tolist(),
        hm_1h_m1e13_comp_uK2=(dl_lc_fac * cl_lc_1h_13_comp).tolist(),
        hm_1h_m1e14_uK2=(dl_lc_fac * cl_lc_1h_14).tolist(),
    )
    print(json.dumps(res["websky_comparison"], indent=1), flush=True)
    np.savez(f"{cache_dir}/val_d.npz", ell_lc_hm=ell_lc_hm, cl_lc_1h_12=cl_lc_1h_12,
             cl_lc_1h_13=cl_lc_1h_13, cl_lc_1h_13_comp=cl_lc_1h_13_comp, cl_lc_1h_14=cl_lc_1h_14)
    with open(f"{cache_dir}/val_d.json", "w") as f:
        json.dump({"websky_comparison": res["websky_comparison"],
                   "peak_rss_gb_d": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}, f, indent=1)
    if cli.part == "d":
        print("Saved val_d cache. peak_rss_gb:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        sys.exit(0)


if cli.part == "plot":
    res = json.load(open(f"{cache_dir}/val_abc.json"))
    d_json = json.load(open(f"{cache_dir}/val_d.json"))
    res.update(d_json)
    abc = np.load(f"{cache_dir}/val_abc.npz")
    ell_k = abc["ell_k"]; lmax_k = int(ell_k[-1]); dl_fac = ell_k * (ell_k + 1) / (2.0 * math.pi)
    cl_indep, cl_shell, cl_full, cl_full_bin = abc["cl_indep"], abc["cl_shell"], abc["cl_full"], abc["cl_full_bin"]
    ell_hm, cl_1h_th, cl_2h_full, cl_2h_shell, cl_2h_omitted, cl_tot_linear = (
        abc["ell_hm"], abc["cl_1h_th"], abc["cl_2h_full"], abc["cl_2h_shell"], abc["cl_2h_omitted"], abc["cl_tot_linear"]
    )
    dd = np.load(f"{cache_dir}/val_d.npz")
    ell_lc_hm, cl_lc_1h_12, cl_lc_1h_13, cl_lc_1h_13_comp, cl_lc_1h_14 = (
        dd["ell_lc_hm"], dd["cl_lc_1h_12"], dd["cl_lc_1h_13"], dd["cl_lc_1h_13_comp"], dd["cl_lc_1h_14"]
    )
    dl_lc_fac = ell_lc_hm * (ell_lc_hm + 1) / (2.0 * math.pi)
    dl_cap_at = res["websky_comparison"]["painted_dl_uK2"]
    ws = extract_websky_ksz(websky_pdf)
    ws_ell_h, ws_dl_h = ws["halo"]

res["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
os.makedirs("validation/results", exist_ok=True)
with open("validation/results/ksz_velocity_variance.json", "w") as f:
    json.dump(res, f, indent=1)

# ---------------------------------------------------------------------------
# E. Figure (3 panels)
# ---------------------------------------------------------------------------
plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

# Panel 1: Single-shell kSZ power with shell-only vs full-variance correlated v
ax = axes[0]
ep = np.arange(80, lmax_k + 1)
ax.loglog(ep, dl_fac[ep] * cl_indep[ep], alpha=0.28, lw=0.8, color="C0", label="Uncorr. $v$ (3D linear RMS)")
ax.loglog(ep, dl_fac[ep] * cl_shell[ep], alpha=0.45, lw=0.8, color="C2", label="Shell-map $v$ only (203 km/s)")
ax.loglog(ep, dl_fac[ep] * cl_full[ep], alpha=0.35, lw=0.8, color="C1", label="Shell + residual $v$ (316 km/s)")
ax.loglog(ell_hm, ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_full_bin, "o", ms=3.8, color="C1", label="Binned shell + residual")
ax.loglog(ell_hm, ell_hm * (ell_hm + 1) / (2 * math.pi) * cl_1h_th, "k-", lw=1.6, label="1-halo model (same halos)")
ax.set_xlabel(r"Multipole $\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell^{\mathrm{kSZ}}$ [$\mu\mathrm{K}^2$]")
ax.set_title(r"Single shell ($M > 10^{14}\,M_\odot$, $z \approx 0.23$)")
ax.set_xlim(100, lmax_k)
ax.legend(fontsize=7.2, loc="lower left")

# Panel 2: Omitted 2-halo kSZ power fraction & linear velocity correlation
ax = axes[1]
ax.semilogx(ell_hm, 100.0 * cl_2h_full / cl_tot_linear, "k-o", ms=3.5, lw=1.5, label="Total 2-halo / total kSZ")
ax.semilogx(ell_hm, 100.0 * cl_2h_shell / cl_tot_linear, "C2--s", ms=3.2, lw=1.4, label="Captured by shell map")
ax.semilogx(ell_hm, 100.0 * cl_2h_omitted / cl_tot_linear, "C1-^", ms=3.5, lw=1.5, label="Omitted (residual pairs)")
ax.axhline(0.0, color="0.6", lw=0.7)
ax.set_xlabel(r"Multipole $\ell$")
ax.set_ylabel("Share of total kSZ power [%]")
ax.set_title("Two-halo kSZ budget (106 Mpc shell)")
ax.set_xlim(100, 2000)
ax.legend(fontsize=7.5)

# Panel 3: Painted lightcone kSZ vs Websky Halo (arXiv:2001.08787)
ax = axes[2]
# Bin Websky Halo for clean plotting
wb_edges = np.geomspace(200, 3200, 25)
wb_l, wb_d = [], []
for a, b in zip(wb_edges[:-1], wb_edges[1:]):
    sel = (ws_ell_h >= a) & (ws_ell_h < b)
    if sel.any():
        wb_l.append(np.mean(ws_ell_h[sel]))
        wb_d.append(np.mean(ws_dl_h[sel]))
ax.loglog(wb_l, wb_d, "s-", color="C3", ms=4, lw=1.5, label="WebSky Halo (arXiv:2001.08787)")
ax.loglog(ell_lc_hm, dl_lc_fac * cl_lc_1h_13, "C0-", lw=1.6, label=r"S25 1h ($M > 10^{13}$, $\theta_{200} > 0.5'$)")
ax.loglog(ell_lc_hm, dl_lc_fac * cl_lc_1h_13_comp, "C0--", lw=1.4, label="S25 1h (compensated, $\\Delta=3$)")
l_pts = np.array([500, 1000, 1500, 2000, 3000], dtype=float)
d_pts = np.array([dl_cap_at[str(int(l))] for l in l_pts])
ax.loglog(l_pts, d_pts, "ko", ms=4.5, label="Painted cap (nside=2048)")
ax.loglog(ell_lc_hm, dl_lc_fac * cl_lc_1h_14, "0.45", ls=":", lw=1.3, label=r"S25 1h ($M > 10^{14}$)")
ax.set_xlabel(r"Multipole $\ell$")
ax.set_ylabel(r"$\mathcal{D}_\ell^{\mathrm{kSZ}}$ [$\mu\mathrm{K}^2$]")
ax.set_title(r"Lightcone ($0.05 < z < 4.55$) vs WebSky")
ax.set_xlim(200, 3200)
ax.set_ylim(1e-2, 2.0)
ax.set_xticks([200, 500, 1000, 2000, 3000])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(fontsize=6.9, loc="lower right")

fig.tight_layout()
os.makedirs("docs/figures", exist_ok=True)
fig.savefig("docs/figures/baryonify_ksz_variance_external.png")
print("Done! peak_rss_gb:", res["peak_rss_gb"], flush=True)
