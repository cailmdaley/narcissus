"""Diagnose the 20-30% Websky kSZ offset and calibrate S19/S25 tSZ gas parameters against Websky/Battaglia.

Runs on cluster compute node using `/scratch/cdaley/narcissus-work/emulators-data/`:
- `websky_halos_sample.npz`: 1-in-331 strided sample of all Websky halos with M_200m > 8e12 Msun
  (exact Websky x, y, z, vx, vy, vz, R_200m from halos.pksc).
- `websky_cls.npz`: full-sky power spectra of Websky tSZ and CIB maps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import j0

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/scratch/cdaley/narcissus-work/emulators-data")
COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
RHO_M = 2.775e11 * COSMO.omega_m * COSMO.h**2
SIGMA_T = 6.6524587321e-29
M_P = 1.67262192e-27
MSUN_KG = 1.98847e30
MPC_M = 3.085677581491367e22
ME_C2 = 8.1871057769e-14
X_H = 0.76
MU_E = 1.0 / (1.0 - 0.24 / 2.0)  # 1.1363636... (fully ionized H+He)
MU_E_HE1 = 1.0 / (X_H + 0.24 / 4.0)  # 1.2195... (He singly ionized, z > 3)


def websky_z_of_chi():
    za = np.linspace(0.0, 6.0, 100000)
    hz = 100.0 * COSMO.h * np.sqrt(COSMO.omega_m * (1.0 + za) ** 3 + 1.0 - COSMO.omega_m)
    chia = np.cumsum(3e5 / hz) * (za[1] - za[0])
    return lambda chi: np.interp(chi, chia, za)


def m200m_to_m200c_fixed_c(M200m, z, c_val=7.0):
    """Exact NFW M_200m -> M_200c conversion using fixed concentration c (Websky uses c=7)."""
    # For NFW with c200m = c_val (Websky defines c = r200m / rs = 7),
    # M(<x rs) / M200m = m(x) / m(c), mean density inside x rs = 200 rho_m * (c/x)^3 * m(x)/m(c).
    # We want mean density = 200 rho_crit(z) = 200 rho_m / Omega_m(z).
    # So (c/x)^3 * m(x)/m(c) = 1 / Omega_m(z).
    ez = np.asarray(theory.hubble_e(COSMO, jnp.asarray(z)))
    om_z = COSMO.omega_m * (1.0 + z) ** 3 / ez**2
    m = lambda x: np.log1p(x) - x / (1.0 + x)
    mc = m(c_val)
    target = 1.0 / om_z
    lo = np.full_like(target, 1e-3)
    hi = np.full_like(target, c_val * 2.0)
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        val = (c_val / mid) ** 3 * (m(mid) / mc)
        lo = np.where(val > target, mid, lo)
        hi = np.where(val <= target, mid, hi)
    return M200m * m(lo) / mc


def m200m_to_m200c_duffy(M200m, z):
    zg = np.linspace(0.0, 5.0, 101)
    lmc = np.linspace(11.0, 16.5, 221)
    Mc, Z = np.meshgrid(10.0**lmc, zg, indexing="ij")
    Rc = np.asarray(bfy.r200c(COSMO, jnp.asarray(Mc), jnp.asarray(Z)))
    c = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mc), jnp.asarray(Z), COSMO.h))
    m = lambda x: np.log1p(x) - x / (1.0 + x)
    rho_s = Mc / (4.0 * math.pi * (Rc / c) ** 3 * m(c))
    lo, hi = np.full(Mc.shape, 1e-3), np.full(Mc.shape, 1e3)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        big = 3.0 * rho_s * m(mid) / mid**3 > 200.0 * RHO_M
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    Mm = 4.0 * math.pi * rho_s * (Rc / c) ** 3 * m(lo)
    iz = np.clip(np.searchsorted(zg, z), 1, zg.size - 1)
    out = np.empty_like(M200m)
    for k in np.unique(iz):
        s = iz == k
        w = (z[s] - zg[k - 1]) / (zg[k] - zg[k - 1])
        f = lambda j: np.interp(np.log10(M200m[s]), np.log10(Mm[:, j]), lmc)
        out[s] = 10.0 ** ((1.0 - w) * f(k - 1) + w * f(k))
    return out


def gnfw(x, xc, alpha, beta, gamma):
    xb = x / xc
    return xb**gamma * (1.0 + xb**alpha) ** (-beta)


def b16_density(x, M, z):
    m, zp = M / 1e14, 1.0 + z
    alpha = 0.88 * m**-0.03 * zp**0.19
    beta = 3.83 * m**0.04 * zp**-0.025
    return 4e3 * m**0.29 * zp**-0.66 * gnfw(x, 0.5, alpha, (beta - 0.2) / alpha, -0.2)


def b12_pressure(x, M, z):
    m, zp = M / 1e14, 1.0 + z
    xc = 0.497 * m**-0.00865 * zp**0.731
    beta = 4.35 * m**0.0393 * zp**0.415
    return 18.1 * m**0.154 * zp**-0.758 * gnfw(x, xc, 1.0, beta, -0.3)


def rho_crit(z):
    return theory.RHO_CRIT_H2 * COSMO.h**2 * np.asarray(theory.hubble_e(COSMO, jnp.asarray(z))) ** 2


def project_1d(shape_fn, X, cut):
    l = np.geomspace(1e-5, cut, 800)
    r = np.sqrt(l[None, :] ** 2 + X[:, None] ** 2)
    return 2.0 * np.trapezoid(shape_fn(r) * (r <= cut) * l[None, :], np.log(l), axis=-1)


def b16_tau(X, M, z, cut, *, use_he1_z3=False):
    R200 = float(bfy.r200c(COSMO, jnp.asarray(M), jnp.asarray(z))) / (1.0 + z)
    sigma = (COSMO.omega_b / COSMO.omega_m) * float(rho_crit(z)) * R200 * project_1d(lambda r: b16_density(r, M, z), X, cut)
    mu_e = MU_E_HE1 if (use_he1_z3 and z > 3.0) else MU_E
    return SIGMA_T * sigma * MSUN_KG / MPC_M**2 / (mu_e * M_P)


def b12_y(X, M, z, cut):
    G = 4.30091727e-9
    R200 = float(bfy.r200c(COSMO, jnp.asarray(M), jnp.asarray(z))) / (1.0 + z)
    f_b = COSMO.omega_b / COSMO.omega_m
    P200 = G * M * 200.0 * float(rho_crit(z)) * f_b / (2.0 * R200)
    P_los = P200 * R200 * project_1d(lambda r: b12_pressure(r, M, z), X, cut)
    return 0.5176 * SIGMA_T / ME_C2 * P_los * MSUN_KG * 1e6 / MPC_M**2


def hankel(profile, r, ell, chi):
    return 2.0 * math.pi / chi**2 * np.trapezoid(
        profile[None, :] * j0(ell[:, None] * r[None, :] / chi) * r[None, :] ** 2, np.log(r), axis=-1
    )


def camb_linear_vel_rms(z_arr):
    """Exact linear velocity RMS from CAMB P_lin(k) vs narcissus theory.linear_matter_power."""
    import camb

    pars = camb.set_params(
        H0=100.0 * COSMO.h,
        ombh2=COSMO.omega_b * COSMO.h**2,
        omch2=(COSMO.omega_m - COSMO.omega_b) * COSMO.h**2,
        mnu=0.0, ns=COSMO.n_s, As=2.1e-9, WantTransfer=True,
    )
    res0 = camb.get_results(pars)
    pars.InitPower.set_params(As=2.1e-9 * (COSMO.sigma_8 / res0.get_sigma8_0()) ** 2, ns=COSMO.n_s)
    pars.set_matter_power(redshifts=[0.0], kmax=40.0)
    res = camb.get_results(pars)
    kh, _, pk = res.get_matter_power_spectrum(minkh=2e-5 / COSMO.h, maxkh=40.0 / COSMO.h, npoints=2048)
    k = kh * COSMO.h
    pk0 = pk[0] / COSMO.h**3
    lnk = np.log(k)
    disp_rms = math.sqrt(float(np.trapezoid(k * pk0, lnk) / (6.0 * math.pi**2)))
    # Also compute top-hat filtered disp_rms as a function of Lagrangian radius R_L
    out_r = {}
    for M_val in (1e13, 3e13, 1e14, 3e14, 1e15):
        R_L = (3.0 * M_val / (4.0 * math.pi * RHO_M)) ** (1.0 / 3.0)
        kr = k * R_L
        w = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3)
        out_r[f"{M_val:.0e}"] = math.sqrt(float(np.trapezoid(k * pk0 * w**2, lnk) / (6.0 * math.pi**2))) / disp_rms
    h_z = 100.0 * COSMO.h * np.asarray(theory.hubble_e(COSMO, jnp.asarray(z_arr)))
    d_z = np.asarray(theory.linear_growth(COSMO, jnp.asarray(z_arr), normalized=True))
    f_z = np.asarray(theory.growth_rate(COSMO, jnp.asarray(z_arr)))
    return (h_z * f_z * d_z / (1.0 + z_arr)) * disp_rms, out_r, k, pk0


def diagnose_ksz():
    print("=" * 72)
    print("PART 1: DIAGNOSING THE 20-30% WEBSKY kSZ AMPLITUDE OFFSET")
    print("=" * 72)
    ksz_ref = json.load(open(ROOT / "validation" / "results" / "ksz_velocity_variance.json"))["websky_comparison"]
    ws_ells = np.array([500, 1000, 1500, 2000, 3000], dtype=float)
    ws_dl = np.array([ksz_ref["websky_dl"][str(int(L))]["halo_uK2"] for L in ws_ells])
    print("Websky Halo D_ell [uK^2]:", dict(zip(ws_ells.astype(int).tolist(), np.round(ws_dl, 4).tolist())))

    samp = np.load(DATA / "websky_halos_sample.npz")
    rows = samp["rows"].astype(np.float64)
    w_halo = samp["weights"].astype(np.float64)
    chi = np.linalg.norm(rows[:, :3], axis=1)
    vrad = np.sum(rows[:, :3] * rows[:, 3:6], axis=1) / chi
    M200m = 4.0 * math.pi / 3.0 * RHO_M * rows[:, 6] ** 3
    z = websky_z_of_chi()(chi)
    Mc_c7 = m200m_to_m200c_fixed_c(M200m, z, c_val=7.0)
    Mc_duffy = m200m_to_m200c_duffy(M200m, z)
    R200c_c7 = np.asarray(bfy.r200c(COSMO, jnp.asarray(Mc_c7), jnp.asarray(z)))
    R200c_duffy = np.asarray(bfy.r200c(COSMO, jnp.asarray(Mc_duffy), jnp.asarray(z)))
    th_arcmin_c7 = R200c_c7 / chi * (180.0 / math.pi) * 60.0
    th_arcmin_duffy = R200c_duffy / chi * (180.0 / math.pi) * 60.0

    # 1. Velocity RMS comparison: Websky halos.pksc vs narcissus linear_velocity_rms vs CAMB linear vs Lagrangian-filtered
    z_bins = np.array([0.1, 0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 4.5])
    z_mid = 0.5 * (z_bins[:-1] + z_bins[1:])
    sig_nar = np.asarray(bfy.linear_velocity_rms(COSMO, jnp.asarray(z_mid)))
    sig_camb, top_hat_ratios, k_camb, pk0_camb = camb_linear_vel_rms(z_mid)
    print("\n--- 1. Velocity RMS comparison (km/s) ---")
    print("Top-hat Lagrangian filter sigma_v(R_L) / sigma_v_lin:", {k: round(v, 4) for k, v in top_hat_ratios.items()})
    vel_table = []
    for i in range(z_mid.size):
        m_all = (z >= z_bins[i]) & (z < z_bins[i + 1]) & (Mc_c7 >= 1e13) & (th_arcmin_c7 > 0.5)
        m_hi = m_all & (Mc_c7 >= 1e14)
        wa = w_halo[m_all]
        whi = w_halo[m_hi]
        v_ws = math.sqrt(float(np.sum(wa * vrad[m_all] ** 2) / np.sum(wa))) if m_all.sum() > 20 else float("nan")
        v_ws_hi = math.sqrt(float(np.sum(whi * vrad[m_hi] ** 2) / np.sum(whi))) if m_hi.sum() > 20 else float("nan")
        # Mass-weighted velocity variance (weighting by w_halo * M^2 ~ tau^2)
        w2 = wa * Mc_c7[m_all] ** 2
        v_ws_mw = math.sqrt(float(np.sum(w2 * vrad[m_all] ** 2) / np.sum(w2))) if m_all.sum() > 20 else float("nan")
        row = dict(
            z_lo=float(z_bins[i]), z_hi=float(z_bins[i + 1]), n_samp=int(m_all.sum()),
            n_eff=float(np.sum(wa)),
            sig_nar=round(float(sig_nar[i]), 2), sig_camb=round(float(sig_camb[i]), 2),
            sig_ws_all=round(v_ws, 2), sig_ws_m14=round(v_ws_hi, 2), sig_ws_M2w=round(v_ws_mw, 2),
            var_ratio_ws_over_nar=round((v_ws / float(sig_nar[i])) ** 2, 4) if np.isfinite(v_ws) else None,
            var_ratio_mw_over_nar=round((v_ws_mw / float(sig_nar[i])) ** 2, 4) if np.isfinite(v_ws_mw) else None,
        )
        vel_table.append(row)
        print(
            f"  z=[{z_bins[i]:.1f},{z_bins[i+1]:.1f}] N={m_all.sum():6d} | nar={sig_nar[i]:5.1f} camb={sig_camb[i]:5.1f} "
            f"| ws={v_ws:5.1f} ws(M>1e14)={v_ws_hi:5.1f} ws(M^2w)={v_ws_mw:5.1f} | (ws/nar)^2={row['var_ratio_ws_over_nar']} (M2w: {row['var_ratio_mw_over_nar']})"
        )

    # 2. Direct Monte Carlo 1-halo kSZ spectrum on the ACTUAL Websky halos!
    # Tabulate u_l(z, M) on a fine grid for each variant so evaluating on 200k Websky halos takes seconds!
    print("\n--- 2. Exact 1-halo kSZ decomposition on ACTUAL Websky halos ---")
    X = np.geomspace(1e-3, 10.0, 200)
    dlnX = math.log(X[1] / X[0])
    zg = np.geomspace(0.03, 4.6, 24)
    Mg = np.geomspace(8e12, 4e15, 28)
    pref_k = (1e6 * theory.T_CMB / theory.C_KMS) ** 2 / (4.0 * math.pi)
    dl_fac = ws_ells * (ws_ells + 1.0) / (2.0 * math.pi)

    def eval_variant(
        label: str,
        *,
        cut: float = 10.0,
        comp_mode: str = "tau_tot",  # "none", "tau_tot", "m200c_fb", "m200m_fb"
        vel_mode: str = "websky",    # "websky", "linear_nar", "linear_camb", "linear_filtered"
        mass_conv: str = "c7",       # "c7", "duffy"
        fe: float = 1.0,
        use_he1_z3: bool = False,
        apply_pixwin_4096: bool = False,
    ):
        Mc = Mc_c7 if mass_conv == "c7" else Mc_duffy
        R200 = R200c_c7 if mass_conv == "c7" else R200c_duffy
        th_am = th_arcmin_c7 if mass_conv == "c7" else th_arcmin_duffy
        keep = (Mc >= 1e13) & (th_am > 0.5) & (z > 0.03) & (z < 4.55)
        zk, Mck, Mmk, chik, vk, wk = z[keep], Mc[keep], M200m[keep], chi[keep], vrad[keep], w_halo[keep]

        # Build u_l^2 table on (zg, Mg, ws_ells)
        u2_tab = np.zeros((zg.size, Mg.size, ws_ells.size))
        for iz, zv in enumerate(zg):
            chiv = float(theory.comoving_distance(COSMO, jnp.array(zv)))
            ez = float(theory.hubble_e(COSMO, jnp.array(zv)))
            om_z = COSMO.omega_m * (1.0 + zv) ** 3 / ez**2
            for im, Mv in enumerate(Mg):
                Rv = float(bfy.r200c(COSMO, jnp.array(Mv), jnp.array(zv)))
                r = X * Rv
                tau = b16_tau(X, Mv, zv, cut, use_he1_z3=use_he1_z3) * fe
                u = hankel(tau, r, ws_ells, chiv)
                if comp_mode != "none":
                    if comp_mode == "tau_tot":
                        tau_tot = 2.0 * math.pi / chiv**2 * float(np.sum(tau * r**2) * dlnX)
                        r3 = (200.0 / (3.0 * om_z)) ** (1.0 / 3.0) * Rv
                    elif comp_mode == "m200c_fb":
                        mu_e = MU_E_HE1 if (use_he1_z3 and zv > 3.0) else MU_E
                        # total optical depth integrated over sky = sigma_T * N_e / d_A^2 = sigma_T * (1+z)^2 * N_e / chi^2
                        N_e = fe * (COSMO.omega_b / COSMO.omega_m) * Mv * MSUN_KG / (mu_e * M_P)
                        tau_tot = SIGMA_T * (1.0 + zv) ** 2 * N_e / (chiv * MPC_M) ** 2
                        r3 = (200.0 / (3.0 * om_z)) ** (1.0 / 3.0) * Rv
                    elif comp_mode == "m200m_fb":
                        # Convert back M_200c -> M_200m using c=7 ratio
                        ratio_cm = float(m200m_to_m200c_fixed_c(np.array([1.0]), np.array([zv]), 7.0)[0])
                        M200m_v = Mv / ratio_cm
                        mu_e = MU_E_HE1 if (use_he1_z3 and zv > 3.0) else MU_E
                        N_e = fe * (COSMO.omega_b / COSMO.omega_m) * M200m_v * MSUN_KG / (mu_e * M_P)
                        tau_tot = SIGMA_T * (1.0 + zv) ** 2 * N_e / (chiv * MPC_M) ** 2
                        # Overdensity 3 wrt mean matter density: R_3 = (200/3)^(1/3) R_200m
                        r200m = (3.0 * M200m_v / (800.0 * math.pi * RHO_M)) ** (1.0 / 3.0)
                        r3 = (200.0 / 3.0) ** (1.0 / 3.0) * r200m
                    x3 = ws_ells * r3 / chiv
                    u = u - tau_tot * 3.0 * (np.sin(x3) - x3 * np.cos(x3)) / x3**3
                u2_tab[iz, im] = u**2

        # Bilinear interpolate log(u^2) in (ln z, ln M) for every sampled Websky halo
        lz_g, lM_g = np.log(zg), np.log(Mg)
        lz_h, lM_h = np.clip(np.log(zk), lz_g[0], lz_g[-1]), np.clip(np.log(Mck), lM_g[0], lM_g[-1])
        iz = np.clip(np.searchsorted(lz_g, lz_h) - 1, 0, zg.size - 2)
        im = np.clip(np.searchsorted(lM_g, lM_h) - 1, 0, Mg.size - 2)
        wz = (lz_h - lz_g[iz]) / (lz_g[iz + 1] - lz_g[iz])
        wm = (lM_h - lM_g[im]) / (lM_g[im + 1] - lM_g[im])
        u2_h = (
            (1 - wz)[:, None] * (1 - wm)[:, None] * u2_tab[iz, im]
            + (1 - wz)[:, None] * wm[:, None] * u2_tab[iz, im + 1]
            + wz[:, None] * (1 - wm)[:, None] * u2_tab[iz + 1, im]
            + wz[:, None] * wm[:, None] * u2_tab[iz + 1, im + 1]
        )

        if vel_mode == "websky":
            v2_h = vk**2
        elif vel_mode == "linear_nar":
            v2_h = np.asarray(bfy.linear_velocity_rms(COSMO, jnp.asarray(zk))) ** 2
        elif vel_mode == "linear_camb":
            v2_h = camb_linear_vel_rms(zk)[0] ** 2
        elif vel_mode == "linear_filtered":
            # Filter CAMB linear velocity variance by top-hat of each halo's Lagrangian radius R_L(M200m)
            lnk = np.log(k_camb)
            R_L_g = np.geomspace(1.0, 30.0, 64)
            kr = k_camb[None, :] * R_L_g[:, None]
            w_th = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3)
            disp2_g = np.trapezoid(k_camb[None, :] * pk0_camb[None, :] * w_th**2, lnk, axis=-1) / (6.0 * math.pi**2)
            R_L_h = (3.0 * Mmk / (4.0 * math.pi * RHO_M)) ** (1.0 / 3.0)
            disp2_h = np.interp(R_L_h, R_L_g, disp2_g)
            h_z = 100.0 * COSMO.h * np.asarray(theory.hubble_e(COSMO, jnp.asarray(zk)))
            d_z = np.asarray(theory.linear_growth(COSMO, jnp.asarray(zk), normalized=True))
            f_z = np.asarray(theory.growth_rate(COSMO, jnp.asarray(zk)))
            v2_h = (h_z * f_z * d_z / (1.0 + zk)) ** 2 * disp2_h
        else:
            raise ValueError(vel_mode)

        cl_k = pref_k * np.sum((wk * v2_h)[:, None] * u2_h, axis=0)
        if apply_pixwin_4096:
            omega_pix = 4.0 * math.pi / (12 * 4096**2)
            pw = np.exp(-ws_ells * (ws_ells + 1.0) * omega_pix / 24.0)
            cl_k = cl_k * pw**2
        dl_k = dl_fac * cl_k
        ratios = dl_k / ws_dl
        print(
            f"  {label:46s} | ratios @ 500..3000: "
            + " ".join(f"{r:5.3f}" for r in ratios)
            + f" | mean={ratios.mean():.3f}"
        )
        return dict(dl_uK2=dl_k.tolist(), ratio_to_websky=ratios.tolist(), mean_ratio=float(ratios.mean()), n_halos_eff=float(np.sum(wk)))

    variants = {}
    variants["1_websky_halos_lin_nar_cut10_tautot"] = eval_variant("1. WS halos(c=7) + lin_nar + cut10 + tau_tot", cut=10.0, comp_mode="tau_tot", vel_mode="linear_nar", mass_conv="c7")
    variants["2_websky_halos_lin_camb_cut10_tautot"] = eval_variant("2. WS halos(c=7) + lin_camb + cut10 + tau_tot", cut=10.0, comp_mode="tau_tot", vel_mode="linear_camb", mass_conv="c7")
    variants["3_websky_halos_ws_vel_cut10_tautot"] = eval_variant("3. WS halos(c=7) + WS_VEL + cut10 + tau_tot", cut=10.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="c7")
    variants["4_websky_halos_lin_filt_cut10_tautot"] = eval_variant("4. WS halos(c=7) + lin_filt(R_L) + cut10", cut=10.0, comp_mode="tau_tot", vel_mode="linear_filtered", mass_conv="c7")
    variants["5_websky_halos_ws_vel_cut4_tautot"] = eval_variant("5. WS halos(c=7) + WS_VEL + cut4 + tau_tot", cut=4.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="c7")
    variants["6_websky_halos_ws_vel_cut2_tautot"] = eval_variant("6. WS halos(c=7) + WS_VEL + cut2 + tau_tot", cut=2.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="c7")
    variants["7_websky_halos_ws_vel_cut4_m200m"] = eval_variant("7. WS halos(c=7) + WS_VEL + cut4 + comp_m200m", cut=4.0, comp_mode="m200m_fb", vel_mode="websky", mass_conv="c7")
    variants["8_websky_halos_ws_vel_cut4_m200c"] = eval_variant("8. WS halos(c=7) + WS_VEL + cut4 + comp_m200c", cut=4.0, comp_mode="m200c_fb", vel_mode="websky", mass_conv="c7")
    variants["9_websky_halos_ws_vel_cut4_fe09"] = eval_variant("9. WS halos(c=7) + WS_VEL + cut4 + fe=0.9", cut=4.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="c7", fe=0.9)
    variants["10_websky_halos_ws_vel_cut4_pix4096"] = eval_variant("10. WS halos(c=7) + WS_VEL + cut4 + pix4096", cut=4.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="c7", apply_pixwin_4096=True)
    variants["11_websky_halos_duffy_ws_vel_cut4"] = eval_variant("11. WS halos(duffy) + WS_VEL + cut4 + tau_tot", cut=4.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="duffy")
    variants["12_websky_halos_ws_vel_cut10_he1z3"] = eval_variant("12. WS halos(c=7) + WS_VEL + cut10 + HeI(z>3)", cut=10.0, comp_mode="tau_tot", vel_mode="websky", mass_conv="c7", use_he1_z3=True)

    # Check Tinker 2008 M200c HMF baseline (matching validation/battaglia_websky.py) with lin_nar vs lin_filt(R_L)
    print("\n--- 3. Bridge from validation/battaglia_websky.py (Tinker08 M200c HMF) ---")
    import sys
    sys.path.insert(0, str(ROOT))
    from validation.battaglia_websky import tinker08_dndlog10M_200c
    z_e = np.geomspace(0.05, 4.55, 21)
    logM_h = np.linspace(13.0, 15.8, 57)
    dlogM_h = logM_h[1] - logM_h[0]
    M_h = 10.0**logM_h
    lnk = np.log(k_camb)
    R_L_g = np.geomspace(1.0, 30.0, 64)
    kr_g = k_camb[None, :] * R_L_g[:, None]
    w_th_g = np.where(kr_g < 1e-3, 1.0 - 0.1 * kr_g**2, 3.0 * (np.sin(kr_g) - kr_g * np.cos(kr_g)) / np.maximum(kr_g, 1e-12) ** 3)
    disp2_unfilt = float(np.trapezoid(k_camb * pk0_camb, lnk) / (6.0 * math.pi**2))
    disp2_filt_g = np.trapezoid(k_camb[None, :] * pk0_camb[None, :] * w_th_g**2, lnk, axis=-1) / (6.0 * math.pi**2)
    cl_t08_lin = np.zeros(ws_ells.size)
    cl_t08_filt = np.zeros(ws_ells.size)
    cl_t08_filt_pix = np.zeros(ws_ells.size)
    omega_pix_4096 = 4.0 * math.pi / (12 * 4096**2)
    pw_4096 = np.exp(-ws_ells * (ws_ells + 1.0) * omega_pix_4096 / 24.0)
    for z0, z1 in zip(z_e[:-1], z_e[1:]):
        zm = 0.5 * (z0 + z1)
        chi0, chi1, chim = np.asarray(theory.comoving_distance(COSMO, jnp.array([z0, z1, zm])))
        ez = float(theory.hubble_e(COSMO, jnp.array(zm)))
        om_z = COSMO.omega_m * (1.0 + zm) ** 3 / ez**2
        w_m = (chi1**3 - chi0**3) / 3.0 * tinker08_dndlog10M_200c(M_h, zm) * dlogM_h
        R200_m = np.asarray(bfy.r200c(COSMO, jnp.asarray(M_h), jnp.array(zm)))
        sig_v = float(bfy.linear_velocity_rms(COSMO, zm))
        # M200m corresponding to M200c (c=7) for Lagrangian radius R_L
        ratio_cm = float(m200m_to_m200c_fixed_c(np.array([1.0]), np.array([zm]), 7.0)[0])
        R_L_m = (3.0 * (M_h / ratio_cm) / (4.0 * math.pi * RHO_M)) ** (1.0 / 3.0)
        filt_fac = np.interp(R_L_m, R_L_g, disp2_filt_g) / disp2_unfilt
        for i in range(M_h.size):
            if R200_m[i] / chim * 180.0 / math.pi * 60.0 <= 0.5:
                continue
            r = X * R200_m[i]
            tau = b16_tau(X, M_h[i], zm, 10.0)
            u = hankel(tau, r, ws_ells, chim)
            x3 = ws_ells * (200.0 / (3.0 * om_z)) ** (1.0 / 3.0) * R200_m[i] / chim
            tau_tot = 2.0 * math.pi / chim**2 * float(np.sum(tau * r**2) * dlnX)
            u_c = u - tau_tot * 3.0 * (np.sin(x3) - x3 * np.cos(x3)) / x3**3
            term = 4.0 * math.pi * pref_k * sig_v**2 * w_m[i] * u_c**2
            cl_t08_lin += term
            cl_t08_filt += term * filt_fac[i]
            cl_t08_filt_pix += term * filt_fac[i] * pw_4096**2
    for lbl, c_arr in [
        ("Tinker08 M200c + lin_nar (battaglia_websky.py)", cl_t08_lin),
        ("Tinker08 M200c + lin_filt(R_L)", cl_t08_filt),
        ("Tinker08 M200c + lin_filt(R_L) + pix4096", cl_t08_filt_pix),
    ]:
        r_arr = dl_fac * c_arr / ws_dl
        print(f"  {lbl:46s} | ratios @ 500..3000: " + " ".join(f"{r:5.3f}" for r in r_arr) + f" | mean={r_arr.mean():.3f}")
        variants[lbl] = dict(dl_uK2=(dl_fac * c_arr).tolist(), ratio_to_websky=r_arr.tolist(), mean_ratio=float(r_arr.mean()))

    return dict(ws_ells=ws_ells.tolist(), ws_dl=ws_dl.tolist(), vel_table=vel_table, top_hat_ratios=top_hat_ratios, variants=variants)


def diagnose_and_calibrate_tsz():
    print("\n" + "=" * 72)
    print("PART 2: DIAGNOSING & CALIBRATING S19 / S25 tSZ TO WEBSKY / BATTAGLIA 2012")
    print("=" * 72)
    ws_cls = np.load(DATA / "websky_cls.npz")
    samp = np.load(DATA / "websky_halos_sample.npz")
    rows = samp["rows"].astype(np.float64)
    w_halo = samp["weights"].astype(np.float64)
    chi = np.linalg.norm(rows[:, :3], axis=1)
    M200m = 4.0 * math.pi / 3.0 * RHO_M * rows[:, 6] ** 3
    z = websky_z_of_chi()(chi)
    Mc_c7 = m200m_to_m200c_fixed_c(M200m, z, c_val=7.0)
    Mc_duffy = m200m_to_m200c_duffy(M200m, z)

    ell_t = np.array([200, 300, 500, 700, 1000, 1500, 2000, 2500, 3000], dtype=float)
    ws_yy = np.array([float(np.mean(ws_cls["tsz_websky"][int(L) - 40 : int(L) + 41])) for L in ell_t])
    print("Websky tsz_2048.fits C_ell^yy:", [f"{v:.3e}" for v in ws_yy])

    # Check B12 1-halo directly on Websky halos (cut = 4 R_200c, as Websky paper states!)
    X = np.geomspace(1e-3, 6.0, 180)
    zg = np.geomspace(0.03, 4.5, 16)
    Mg = np.geomspace(8e12, 4e15, 20)
    keep = (Mc_c7 >= 1e13) & (z > 0.03) & (z < 4.5)
    zk, Mck_c7, Mck_d, chik, wk_t = z[keep], Mc_c7[keep], Mc_duffy[keep], chi[keep], w_halo[keep]

    # Precompute interpolation weights on (zg, Mg) for Websky halos (using Duffy08 M_200c for Narcissus)
    lz_g, lM_g = np.log(zg), np.log(Mg)

    def eval_1h_from_ygrid(y_grid, r_grid, Mc_arr, cut_r200=4.0):
        # y_grid: (nz, nM, nr) on r_grid (comoving Mpc)
        u2_tab = np.zeros((zg.size, Mg.size, ell_t.size))
        for iz, zv in enumerate(zg):
            chiv = float(theory.comoving_distance(COSMO, jnp.array(zv)))
            for im, Mv in enumerate(Mg):
                Rv = float(bfy.r200c(COSMO, jnp.array(Mv), jnp.array(zv)))
                r = X * Rv
                yv = np.interp(np.log(r), np.log(r_grid), y_grid[iz, im]) * (X <= cut_r200)
                u2_tab[iz, im] = hankel(yv, r, ell_t, chiv) ** 2
        lz_h = np.clip(np.log(zk), lz_g[0], lz_g[-1])
        lM_h = np.clip(np.log(Mc_arr), lM_g[0], lM_g[-1])
        iz = np.clip(np.searchsorted(lz_g, lz_h) - 1, 0, zg.size - 2)
        im = np.clip(np.searchsorted(lM_g, lM_h) - 1, 0, Mg.size - 2)
        wz = (lz_h - lz_g[iz]) / (lz_g[iz + 1] - lz_g[iz])
        wm = (lM_h - lM_g[im]) / (lM_g[im + 1] - lM_g[im])
        u2_h = (
            (1 - wz)[:, None] * (1 - wm)[:, None] * u2_tab[iz, im]
            + (1 - wz)[:, None] * wm[:, None] * u2_tab[iz, im + 1]
            + wz[:, None] * (1 - wm)[:, None] * u2_tab[iz + 1, im]
            + wz[:, None] * wm[:, None] * u2_tab[iz + 1, im + 1]
        )
        return 1.0 / (4.0 * math.pi) * np.sum(wk_t[:, None] * u2_h, axis=0)

    # Evaluate B12 directly on (zg, Mg)
    r_ref = np.geomspace(1e-3, 100.0, 256)
    y_b12_cut4 = np.zeros((zg.size, Mg.size, r_ref.size))
    for iz, zv in enumerate(zg):
        for im, Mv in enumerate(Mg):
            Rv = float(bfy.r200c(COSMO, jnp.array(Mv), jnp.array(zv)))
            y_b12_cut4[iz, im] = b12_y(r_ref / Rv, Mv, zv, 4.0)
    cl_b12_c7 = eval_1h_from_ygrid(y_b12_cut4, r_ref, Mck_c7, cut_r200=4.0)
    cl_b12_duffy = eval_1h_from_ygrid(y_b12_cut4, r_ref, Mck_d, cut_r200=4.0)
    omega_pix_2048 = 4.0 * math.pi / (12 * 2048**2)
    pw_2048_sq = np.exp(-ell_t * (ell_t + 1.0) * omega_pix_2048 / 12.0)  # pixwin(2048)^2 approx
    print("B12(cut4, c=7)  / Websky:", np.round(cl_b12_c7 / ws_yy, 3).tolist())
    print("B12(cut4, duffy)/ Websky:", np.round(cl_b12_duffy / ws_yy, 3).tolist())
    print("B12(cut4, duffy)*W2048^2 / Websky:", np.round(cl_b12_duffy * pw_2048_sq / ws_yy, 3).tolist())
    print("B12(cut4, c=7)  *W2048^2 / Websky:", np.round(cl_b12_c7 * pw_2048_sq / ws_yy, 3).tolist())

    # Evaluate default S19 and S25 on a coarser grid for fast diagnosis & calibration
    def eval_model_cl(model_name, params_dict, cut_r200=5.0, proj_cutoff=20.0):
        # Compute c = duffy08(M, z) directly per (z, M) node (avoiding 3rd axis for speed)
        r_g = np.geomspace(1e-3, 100.0, 256)
        y_grid = np.zeros((zg.size, Mg.size, r_g.size))
        c_g = np.array([1.5, 2.5, 3.5, 4.5, 6.0])
        for iz, zv in enumerate(zg):
            tab = bfy.halo_table(params_dict, COSMO, jnp.array([zv]), jnp.asarray(Mg), jnp.asarray(c_g),
                                 proj_cutoff=proj_cutoff, model=model_name, r=r_g, n_grid=2048)
            c_m = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mg), jnp.full(Mg.size, zv), COSMO.h))
            y_grid[iz] = np.asarray(bfy._halo_curves(tab, tab.y, jnp.full(Mg.size, zv), jnp.asarray(Mg), jnp.asarray(c_m)))
        return eval_1h_from_ygrid(y_grid, r_g, Mck_d, cut_r200=cut_r200), y_grid, r_g

    cl_s19_def, y_s19_def, r_g = eval_model_cl("s19", bfy.S19_PARAMS)
    cl_s25_def, y_s25_def, _ = eval_model_cl("s25", bfy.S25_PARAMS)
    print("S19 default     / Websky:", np.round(cl_s19_def / ws_yy, 3).tolist())
    print("S19 default     / B12   :", np.round(cl_s19_def / cl_b12_duffy, 3).tolist())
    print("S25 default     / Websky:", np.round(cl_s25_def / ws_yy, 3).tolist())
    print("S25 default     / B12   :", np.round(cl_s25_def / cl_b12_duffy, 3).tolist())

    # Compare physical profiles y(R/R200c) at z=0.5, M=1e14 and M=5e14
    iz_p = int(np.argmin(np.abs(zg - 0.5)))
    im_14 = int(np.argmin(np.abs(Mg - 1e14)))
    im_514 = int(np.argmin(np.abs(Mg - 5e14)))
    for lbl, im in [("M=1e14, z=0.5", im_14), ("M=5e14, z=0.5", im_514)]:
        Rv = float(bfy.r200c(COSMO, jnp.array(Mg[im]), jnp.array(zg[iz_p])))
        xr = np.array([0.1, 0.3, 0.5, 1.0, 2.0])
        yb = np.interp(xr * Rv, r_ref, y_b12_cut4[iz_p, im])
        ys19 = np.interp(xr * Rv, r_g, y_s19_def[iz_p, im])
        ys25 = np.interp(xr * Rv, r_g, y_s25_def[iz_p, im])
        print(f"  y(x)/y_B12(x) [{lbl}] at x={xr.tolist()}:")
        print(f"    S19 default: {np.round(ys19 / yb, 3).tolist()}")
        print(f"    S25 default: {np.round(ys25 / yb, 3).tolist()}")

    # Fit calibrated S19 and S25 parameters to match B12/Websky tSZ across ell=300..3000!
    # For fast optimization, evaluate on a 6x8 (z, M) grid with direct Duffy08 c(M, z)
    zg_opt = np.geomspace(0.08, 2.5, 6)
    Mg_opt = np.geomspace(2e13, 2e15, 8)
    r_opt = np.geomspace(1e-3, 50.0, 128)
    # Target: B12 y(x) profile on x in [0.05, 3.0] weighted by M^3 (since tSZ power ~ int dn M^(10/3))
    y_tgt = np.zeros((zg_opt.size, Mg_opt.size, r_opt.size))
    mask_opt = np.zeros_like(y_tgt, dtype=bool)
    for iz, zv in enumerate(zg_opt):
        for im, Mv in enumerate(Mg_opt):
            Rv = float(bfy.r200c(COSMO, jnp.array(Mv), jnp.array(zv)))
            y_tgt[iz, im] = b12_y(r_opt / Rv, Mv, zv, 4.0)
            mask_opt[iz, im] = (r_opt >= 0.05 * Rv) & (r_opt <= 3.0 * Rv)

    def fit_preset(model_name, base_params, keys_bounds, x0):
        c_opt = jnp.array([2.0, 3.5, 5.5])
        zg_j = jnp.asarray(zg_opt)
        Mg_j = jnp.asarray(Mg_opt)
        y_tgt_j = jnp.asarray(y_tgt)
        mask_j = jnp.asarray(mask_opt)
        cm_mat = jax.vmap(lambda zv: bfy.duffy08_concentration(Mg_j, jnp.full(Mg_j.shape, zv), COSMO.h))(zg_j)
        base_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in base_params.items()}
        klist = list(keys_bounds.keys())

        @jax.jit
        def loss_and_grad(x):
            def _loss(xv):
                p = dict(base_j)
                for idx, k in enumerate(klist):
                    p[k] = 10.0 ** xv[idx] if k.startswith("M_") else xv[idx]
                tab = bfy.halo_table(p, COSMO, zg_j, Mg_j, c_opt, proj_cutoff=20.0, model=model_name, r=r_opt, n_grid=1024)
                # Interpolate at each (z, M, c(M, z))
                zz = jnp.repeat(zg_j, Mg_j.size)
                MM = jnp.tile(Mg_j, zg_j.size)
                cc = cm_mat.reshape(-1)
                ym = bfy._halo_curves(tab, tab.y, zz, MM, cc).reshape(zg_j.size, Mg_j.size, r_opt.size)
                # Weight by M^2 so cluster masses that dominate tSZ C_ell get full fidelity
                w_m = (Mg_j / 1e14) ** 2
                diff = jnp.log(jnp.maximum(ym, 1e-30) / jnp.maximum(y_tgt_j, 1e-30))
                w_all = jnp.where(mask_j, w_m[None, :, None], 0.0)
                return jnp.sum(w_all * diff**2) / jnp.sum(w_all)
            return jax.value_and_grad(_loss)(x)

        bnds = list(keys_bounds.values())
        opt = minimize(
            lambda x: tuple(np.asarray(a, dtype=np.float64) for a in loss_and_grad(jnp.asarray(x, dtype=jnp.float64))),
            np.asarray(x0, dtype=np.float64),
            jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 60, "ftol": 1e-9},
        )
        p_cal = dict(base_params)
        for k, v in zip(klist, opt.x):
            p_cal[k] = 10.0**v if k.startswith("M_") else float(v)
        return p_cal, float(opt.fun)

    print("\nFitting S19 gas parameters to Battaglia 2012 pressure profiles (JIT+grad L-BFGS-B)...", flush=True)
    s19_kb = {
        "M_c": (11.5, 14.5),
        "mu_beta": (0.1, 1.5),
        "theta_ej": (1.2, 6.0),
        "theta_co": (0.02, 0.5),
        "gamma": (1.0, 4.0),
        "alpha_nt": (0.05, 0.35),
    }
    p_s19_cal, loss_s19 = fit_preset("s19", bfy.S19_PARAMS, s19_kb, [13.0, 0.5, 3.0, 0.1, 2.5, 0.15])
    cl_s19_cal, _, _ = eval_model_cl("s19", p_s19_cal, cut_r200=4.0)
    print("S19 calibrated params (loss=%.4f):" % loss_s19, {k: round(p_s19_cal[k], 4) if not k.startswith("M_") else f"{p_s19_cal[k]:.3e}" for k in s19_kb})
    print("S19 calibrated  / B12   :", np.round(cl_s19_cal / cl_b12_duffy, 3).tolist())
    print("S19 cal*W2048^2 / Websky:", np.round(cl_s19_cal * pw_2048_sq / ws_yy, 3).tolist())

    print("\nFitting S25 gas parameters to Battaglia 2012 pressure profiles (JIT+grad L-BFGS-B)...", flush=True)
    s25_kb = {
        "M_c": (12.0, 15.5),
        "mu_beta": (0.1, 1.5),
        "theta_c": (0.05, 0.6),
        "gamma": (0.8, 4.0),
        "alpha_nt": (0.05, 0.35),
    }
    p_s25_cal, loss_s25 = fit_preset("s25", bfy.S25_PARAMS, s25_kb, [13.8, 0.5, 0.2, 1.5, 0.12])
    cl_s25_cal, _, _ = eval_model_cl("s25", p_s25_cal, cut_r200=4.0)
    print("S25 calibrated params (loss=%.4f):" % loss_s25, {k: round(p_s25_cal[k], 4) if not k.startswith("M_") else f"{p_s25_cal[k]:.3e}" for k in s25_kb})
    print("S25 calibrated  / B12   :", np.round(cl_s25_cal / cl_b12_duffy, 3).tolist())
    print("S25 cal*W2048^2 / Websky:", np.round(cl_s25_cal * pw_2048_sq / ws_yy, 3).tolist())

    return dict(
        ell_t=ell_t.tolist(),
        ws_yy=ws_yy.tolist(),
        cl_b12_c7=cl_b12_c7.tolist(),
        cl_b12_duffy=cl_b12_duffy.tolist(),
        cl_s19_def=cl_s19_def.tolist(),
        cl_s25_def=cl_s25_def.tolist(),
        cl_s19_cal=cl_s19_cal.tolist(),
        cl_s25_cal=cl_s25_cal.tolist(),
        s19_cal_subset={k: p_s19_cal[k] for k in s19_kb},
        s25_cal_subset={k: p_s25_cal[k] for k in s25_kb},
    )


if __name__ == "__main__":
    out = {
        "ksz": diagnose_ksz(),
        "tsz": diagnose_and_calibrate_tsz(),
    }
    p = ROOT / "validation" / "results" / "ksz_tsz_diagnosis.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {p}", flush=True)
