"""One-halo tSZ and kSZ spectra of the Battaglia et al. profiles against narcissus's S19/S25 gas and Websky.

Websky painted Battaglia et al. (2012) pressure and Battaglia et al. (2016) density profiles (the ones
XGPaint implements as `Battaglia16ThermalSZProfile` and `BattagliaTauProfile`); `baryonify` paints the
Schneider et al. (2019, 2025) gas. This script evaluates the one-halo term, `C_l = (1/4pi) int dV dn
|u_l|^2` (times the linear velocity variance for kSZ), on Tinker et al. (2008) halos in 20 shells over
0.05 < z < 4.55 with both kinds of profile, to tell profile differences from painting errors:

- tSZ: B12 above Websky's mass limit, and B12 and S19 above `M_200m = 1.3e13` (the halos
  `validate_extragalactic.py tsz` paints), each truncated at 5 R_200c, against the painted and Websky maps;
- kSZ: B16 with `validate_ksz_velocity_variance.py`'s selection (`M_200c > 1e13`, `theta_200c > 0.5'`,
  10 R_200c), against its S25 one-halo curve and Websky's halo kSZ.

    python validation/battaglia_websky.py

Writes `validation/results/battaglia_websky.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.special import j0

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

ROOT = Path(__file__).resolve().parents[1]
COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
T_CMB_UK = 1e6 * theory.T_CMB
C_KMS = theory.C_KMS
SIGMA_T = 6.6524587321e-29  # m^2
M_P = 1.67262192e-27  # kg
MSUN_KG = 1.98847e30
MPC_M = 3.085677581491367e22
X_H = 0.76
MU_E = 2 * X_H / (X_H + 1) + 4 * (1 - X_H) / (2 * (1 + X_H))  # gas mass per electron, in m_p (as XGPaint)

_T08_DELTA = np.array([200, 300, 400, 600, 800, 1200, 1600, 2400, 3200], dtype=float)
_T08_A = np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260, 0.260, 0.260])
_T08_a = np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53, 2.66])
_T08_b = np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41])
_T08_c = np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24, 2.44])


def tinker08_dndlog10M_200c(M, z):
    """Tinker et al. (2008) `dn/dlog10 M_200c` (comoving Mpc^-3), as `validate_ksz_velocity_variance.py`."""
    k = np.geomspace(1e-5, 1e2, 2048)
    pk = np.asarray(theory.linear_matter_power(COSMO, jnp.asarray(k), jnp.array([z]))[0])
    rho_m0 = COSMO.omega_m * theory.RHO_CRIT_H2 * COSMO.h**2
    kr = ((3.0 * M / (4.0 * math.pi * rho_m0)) ** (1 / 3))[:, None] * k[None]
    w = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3)
    sig2 = np.trapezoid(k**3 * pk * w**2, np.log(k), axis=-1) / (2.0 * math.pi**2)
    dlnsig_inv = -np.gradient(0.5 * np.log(sig2), np.log(M))
    ez = float(theory.hubble_e(COSMO, jnp.array(z)))
    delta_m = np.clip(200.0 / (COSMO.omega_m * (1.0 + z) ** 3 / ez**2), 200.0, 3200.0)
    ld, tab = math.log10(delta_m), np.log10(_T08_DELTA)
    alpha = 10.0 ** (-((0.75 / math.log10(delta_m / 75.0)) ** 1.2))
    A = np.interp(ld, tab, _T08_A) * (1.0 + z) ** -0.14
    a = np.interp(ld, tab, _T08_a) * (1.0 + z) ** -0.06
    b = np.interp(ld, tab, _T08_b) * (1.0 + z) ** (-alpha)
    c = np.interp(ld, tab, _T08_c)
    f = A * ((np.sqrt(sig2) / b) ** (-a) + 1.0) * np.exp(-c / sig2)
    return f * rho_m0 / M * dlnsig_inv * math.log(10.0)


def gnfw(x, xc, alpha, beta, gamma):
    """`(x/xc)^gamma (1 + (x/xc)^alpha)^(-beta)`."""
    xb = x / xc
    return xb**gamma * (1 + xb**alpha) ** (-beta)


def b16_density(x, M, z):
    """Battaglia et al. (2016) AGN gas density over `rho_crit(z)` at `x = r / R_200c`, as XGPaint (no `f_b`)."""
    m, zp = M / 1e14, 1 + z
    alpha = 0.88 * m**-0.03 * zp**0.19
    beta = 3.83 * m**0.04 * zp**-0.025
    return 4e3 * m**0.29 * zp**-0.66 * gnfw(x, 0.5, alpha, (beta - 0.2) / alpha, -0.2)


def b12_pressure(x, M, z):
    """Battaglia et al. (2012) thermal pressure over `P_200` at `x = r / R_200c`, as XGPaint."""
    m, zp = M / 1e14, 1 + z
    xc = 0.497 * m**-0.00865 * zp**0.731
    beta = 4.35 * m**0.0393 * zp**0.415
    return 18.1 * m**0.154 * zp**-0.758 * gnfw(x, xc, 1.0, beta, -0.3)


def project(shape, X, cut):
    """`2 int_0^sqrt(cut^2 - X^2) shape(sqrt(X^2 + l^2)) dl`, in units of R_200c."""
    l = np.geomspace(1e-5, cut, 800)
    r = np.sqrt(l[None] ** 2 + X[:, None] ** 2)
    return 2 * np.trapezoid(shape(r) * (r <= cut) * l[None], np.log(l), axis=-1)


def rho_crit(z):
    return theory.RHO_CRIT_H2 * COSMO.h**2 * float(theory.hubble_e(COSMO, jnp.array(z))) ** 2  # Msun / Mpc^3


def b16_tau(X, M, z, cut):
    """Optical depth at projected `X = R / R_200c` (physical units throughout).

    XGPaint's `BattagliaTauProfile` leaves out the baryon fraction, which puts 70% of a 1e14 Msun halo's
    mass inside R_200c in gas (`gas_fraction`); we multiply by `f_b`.
    """
    R200 = float(bfy.r200c(COSMO, jnp.asarray(M), jnp.asarray(z))) / (1 + z)
    sigma = COSMO.omega_b / COSMO.omega_m * rho_crit(z) * R200 * project(lambda r: b16_density(r, M, z), X, cut)  # Msun / Mpc^2
    return SIGMA_T * sigma * MSUN_KG / MPC_M**2 / (MU_E * M_P)


def b12_y(X, M, z, cut):
    """Compton-y at projected `X = R / R_200c`: `sigma_T / (m_e c^2) 0.5176 int P_th dl`, `P_200 = G M 200 rho_c f_b / (2 R_200)`."""
    G = 4.30091727e-9  # Mpc (km/s)^2 / Msun
    R200 = float(bfy.r200c(COSMO, jnp.asarray(M), jnp.asarray(z))) / (1 + z)
    f_b = COSMO.omega_b / COSMO.omega_m
    P200 = G * M * 200 * rho_crit(z) * f_b / (2 * R200)  # Msun (km/s)^2 / Mpc^3
    P_los = P200 * R200 * project(lambda r: b12_pressure(r, M, z), X, cut)  # Msun (km/s)^2 / Mpc^2
    ME_C2 = 8.1871057769e-14  # J
    return 0.5176 * SIGMA_T / ME_C2 * P_los * MSUN_KG * 1e6 / MPC_M**2


def gas_fraction(M, z):
    """`M_gas(< R_200c) / M_200c` of the B16 density as XGPaint writes it: `3 int x^2 rho / rho_c dx / 200`."""
    x = np.geomspace(1e-4, 1.0, 2000)
    return 3 * np.trapezoid(x**3 * b16_density(x, M, z), np.log(x)) / 200.0


def hankel(profile, r, ell, chi):
    """`2 pi / chi^2 int profile(r) J0(l r / chi) r dr` on a log grid of comoving `r`."""
    return 2 * math.pi / chi**2 * np.trapezoid(profile[None] * j0(ell[:, None] * r[None] / chi) * r[None] ** 2,
                                               np.log(r), axis=-1)


def main():
    import sys

    sys.path.insert(0, str(ROOT / "validation"))
    from validate_extragalactic import halo_table_by_z, m200m_to_m200c

    ksz_ref = json.load(open(ROOT / "validation" / "results" / "ksz_velocity_variance.json"))["websky_comparison"]
    ell_k = np.array(ksz_ref["ell_hm"])
    ell_t = np.array([100, 200, 300, 500, 700, 1000, 1500, 2000, 2500, 3000])
    pref_k = (T_CMB_UK / C_KMS) ** 2 / (4.0 * math.pi)
    z_edges = np.geomspace(0.05, 4.55, 21)
    logM = np.linspace(12.0, 15.8, 77)
    dlogM = logM[1] - logM[0]
    M = 10.0**logM  # M_200c
    X = np.geomspace(1e-3, 10.0, 160)
    cl = {k: np.zeros(ell_t.size) for k in ("tsz_b12_all", "tsz_b12_13", "tsz_s19_13")}
    cl["ksz_b16"] = np.zeros(ell_k.size)
    cl["ksz_b16_comp"] = np.zeros(ell_k.size)
    dlnX = math.log(X[1] / X[0])
    cg = np.array([1.5, 2.5, 3.5, 4.5, 6.0])
    for z0, z1 in zip(z_edges[:-1], z_edges[1:]):
        zm = 0.5 * (z0 + z1)
        chi0, chi1, chim = np.asarray(theory.comoving_distance(COSMO, jnp.array([z0, z1, zm])))
        w = 4.0 * math.pi / 3.0 * (chi1**3 - chi0**3) * tinker08_dndlog10M_200c(M, zm) * dlogM / (4 * math.pi)
        R200 = np.asarray(bfy.r200c(COSMO, jnp.asarray(M), jnp.array(zm)))  # comoving
        big = m200m_to_m200c(np.full(1, 1.3e13), np.full(1, zm))[0]  # M_200c of M_200m = 1.3e13
        sig_v = float(bfy.linear_velocity_rms(COSMO, zm))
        tab = halo_table_by_z(np.array([zm]), np.geomspace(5e11, 1e16, 24), cg)
        c = np.asarray(bfy.duffy08_concentration(jnp.asarray(M), jnp.full(M.size, zm), COSMO.h))
        y_s19 = np.asarray(bfy._halo_curves(tab, tab.y, jnp.full(M.size, zm), jnp.asarray(M), jnp.asarray(c)))
        r_tab = np.asarray(tab.r)
        for i in range(M.size):
            r = X * R200[i]
            y12 = hankel(b12_y(X, M[i], zm, 5.0), r, ell_t, chim)
            cl["tsz_b12_all"] += w[i] * y12**2 * (M[i] > 1e12)
            cl["tsz_b12_13"] += w[i] * y12**2 * (M[i] > big)
            ys = np.interp(np.log(r), np.log(r_tab), y_s19[i]) * (X <= 5.0)
            cl["tsz_s19_13"] += w[i] * hankel(ys, r, ell_t, chim) ** 2 * (M[i] > big)
            if M[i] >= 1e13 and R200[i] / chim * 180 / math.pi * 60 > 0.5:
                tau = b16_tau(X, M[i], zm, 10.0)
                u = hankel(tau, r, ell_k, chim)
                cl["ksz_b16"] += 4 * math.pi * pref_k * sig_v**2 * w[i] * u**2
                # Websky's compensation: subtract the same optical depth spread over a sphere of mean
                # matter overdensity 3, R_3 = (200 / (3 Omega_m(z)))^(1/3) R_200c (as validate_ksz_velocity_variance.py)
                om_z = COSMO.omega_m * (1 + zm) ** 3 / float(theory.hubble_e(COSMO, jnp.array(zm))) ** 2
                x3 = ell_k * (200 / (3 * om_z)) ** (1 / 3) * R200[i] / chim
                tau_tot = 2 * math.pi / chim**2 * np.sum(tau * r**2) * dlnX
                u_c = u - tau_tot * 3 * (np.sin(x3) - x3 * np.cos(x3)) / x3**3
                cl["ksz_b16_comp"] += 4 * math.pi * pref_k * sig_v**2 * w[i] * u_c**2
        print(f"z = {zm:.2f}", flush=True)
    dl = lambda ell, c: ell * (ell + 1) / (2 * math.pi) * c
    ws_k = {int(k): v["halo_uK2"] for k, v in ksz_ref["websky_dl"].items()}
    s25 = np.array(ksz_ref["hm_1h_m1e13_uK2"])
    cls = np.load(Path("/mnt/cail/tmp/narcissus-builds/mm-foregrounds") / "websky_cls.npz")
    band = lambda c, L: float(np.mean(c[L - 50 : L + 51]))
    tsz = {}
    for L in (300, 500, 1000, 1500, 2000):
        tsz[L] = {
            "painted_s19_over_1h_s19": band(cls["tsz_narcissus"], L) / float(np.interp(L, ell_t, cl["tsz_s19_13"])),
            "websky_over_1h_b12_all": band(cls["tsz_websky"], L) / float(np.interp(L, ell_t, cl["tsz_b12_all"])),
            "1h_s19_over_1h_b12_13": float(np.interp(L, ell_t, cl["tsz_s19_13"] / cl["tsz_b12_13"])),
            "1h_b12_13_over_1h_b12_all": float(np.interp(L, ell_t, cl["tsz_b12_13"] / cl["tsz_b12_all"])),
            "painted_over_websky": band(cls["tsz_narcissus"], L) / band(cls["tsz_websky"], L),
        }
    dk, dkc = dl(ell_k, cl["ksz_b16"]), dl(ell_k, cl["ksz_b16_comp"])
    s25c = np.array(ksz_ref["hm_1h_m1e13_comp_uK2"])
    out = {
        "b16_gas_fraction_no_fb": {"1e14_z0": float(gas_fraction(1e14, 0.0)), "1e13_z1": float(gas_fraction(1e13, 1.0))},
        "f_b": COSMO.omega_b / COSMO.omega_m,
        "tsz": tsz,
        "ell_tsz": ell_t.tolist(), "cl_tsz": {k: v.tolist() for k, v in cl.items() if k.startswith("tsz")},
        "ell_ksz": ell_k.tolist(), "dl_ksz_b16_uK2": dk.tolist(), "dl_ksz_b16_comp_uK2": dkc.tolist(),
        "dl_ksz_s25_uK2": s25.tolist(), "dl_ksz_s25_comp_uK2": s25c.tolist(),
        "ksz_ratio_to_websky": {L: {k: float(np.interp(L, ell_k, d) / v) for k, d in
                                    (("b16", dk), ("b16_comp", dkc), ("s25", s25), ("s25_comp", s25c))}
                                for L, v in ws_k.items()},
    }
    (ROOT / "validation" / "results" / "battaglia_websky.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("b16_gas_fraction_no_fb", "tsz", "ksz_ratio_to_websky")}, indent=1))


if __name__ == "__main__":
    main()
