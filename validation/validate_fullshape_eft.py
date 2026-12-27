"""Validation & benchmark script for `narcissus.fullshape.eft`.

Checks:
1. Sub-0.1% parity against `FOLPS-nu` (Noriega et al. 2022, arXiv:2208.02791)
   for P_0(k), P_2(k), P_4(k) with and without Alcock-Paczynski distortions.
2. Exact analytic & numerical-quadrature parity for FFTLog `pk_to_xi_multipoles`
   (ell = 0, 2, 4) and projected correlation `xi_to_wp`.
3. Exact `jax.grad` / `jax.jacrev` vs centered finite-difference parity across
   all EFT nuisance parameters, AP parameters, and cosmology parameters.
4. Runtime benchmark (JAX JIT vs FOLPS-nu).
"""

from __future__ import annotations

import json
import os
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.integrate

# SciPy >= 1.14 removed scipy.integrate.simps (renamed to simpson)
if not hasattr(scipy.integrate, "simps"):
    scipy.integrate.simps = scipy.integrate.simpson

from narcissus.fullshape.eft import (
    EFTParams,
    ap_parameters,
    eft_loop_table,
    eft_multipoles,
    eft_multipoles_from_cosmology,
    eft_xi_multipoles,
    split_wiggle_nowiggle,
    xi_to_wp,
)
from narcissus.fullshape.window import pk_to_xi_multipoles
from narcissus.cosmology.spectra import coevolution_bias
from narcissus.cosmology.theory import Cosmology, growth_rate, linear_matter_power


def run_folps_parity(folps_dir: str) -> dict:
    sys.path.insert(0, folps_dir)
    import FOLPSnu as folps

    cosmo = Cosmology(
        omega_m=0.3153,
        omega_b=0.0493,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.8111,
        m_nu=0.06,
    )
    z = 0.5
    k_h = np.geomspace(1e-4, 50.0, 600)
    pk_mpc = np.asarray(linear_matter_power(cosmo, k_h * cosmo.h, z, matter_type="cb"))
    pk_h = pk_mpc * (cosmo.h**3)

    # FOLPS-nu setup (EdS kernels)
    folps.Matrices(Nfftlog=128)
    om_b = cosmo.omega_b * cosmo.h**2
    om_nu = cosmo.m_nu / 93.14
    om_c = (cosmo.omega_m - cosmo.omega_b) * cosmo.h**2 - om_nu
    cosmo_params_folps = [z, om_b, om_c, om_nu, cosmo.h]

    t0 = time.perf_counter()
    tab_folps, tab_nw_folps = folps.NonLinear(
        [k_h, pk_h], cosmo_params_folps, kminout=0.001, kmaxout=0.5, nk=120, EdSkernels=True
    )
    t_folps_loop = (time.perf_counter() - t0) * 1e3
    f0_folps = float(tab_folps[26])

    b1 = 1.85
    bs2, b3nl = [float(x) for x in coevolution_bias(b1)]
    b2 = -0.45
    c0, c2, c4, ctilde = -2.5, -6.0, 1.5, 0.4
    P_shot, a0, a2 = 3000.0, 0.95, 1.2
    nuis_folps = [b1, b2, bs2, b3nl, c0, c2, c4, ctilde, a0, a2, P_shot]
    params = EFTParams(
        b1=b1,
        b2=b2,
        bs2=bs2,
        b3nl=b3nl,
        c0=c0,
        c2=c2,
        c4=c4,
        ctilde=ctilde,
        P_shot=P_shot,
        a0=a0,
        a2=a2,
    )

    kev = np.linspace(0.01, 0.25, 49)

    # 1) No AP
    t0 = time.perf_counter()
    _, P0_f, P2_f, P4_f = folps.RSDmultipoles(kev, nuis_folps, AP=False)
    t_folps_mp = (time.perf_counter() - t0) * 1e3

    # Build narcissus EFTLoopTable with identical f0 and k_out
    jit_loop = jax.jit(
        lambda k_in, pk_in, f0: eft_loop_table(
            k_in, pk_in, f0, k_min_out=0.001, k_max_out=0.5, nk_out=120, h_ref=cosmo.h
        )
    )
    jit_mp = jax.jit(
        lambda lt, k, p, ap, aperp: eft_multipoles(lt, k, p, alpha_par=ap, alpha_perp=aperp)
    )
    # Warmup JIT
    lt = jit_loop(jnp.asarray(k_h), jnp.asarray(pk_h), jnp.asarray(f0_folps))
    pk_n_noap = jit_mp(lt, jnp.asarray(kev), params, jnp.asarray(1.0), jnp.asarray(1.0))
    jax.block_until_ready(pk_n_noap)

    t0 = time.perf_counter()
    lt = jit_loop(jnp.asarray(k_h), jnp.asarray(pk_h), jnp.asarray(f0_folps))
    jax.block_until_ready(lt.table_wiggle)
    t_jax_loop = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    pk_n_noap = jit_mp(lt, jnp.asarray(kev), params, jnp.asarray(1.0), jnp.asarray(1.0))
    jax.block_until_ready(pk_n_noap)
    t_jax_mp = (time.perf_counter() - t0) * 1e3

    pk_f_noap = np.stack([P0_f, P2_f, P4_f], axis=0)
    pk_n_noap_np = np.asarray(pk_n_noap)

    # 2) With nontrivial AP (Omfid = 0.28 vs OmM = 0.3153)
    om_fid = 0.28
    _, P0_f_ap, P2_f_ap, P4_f_ap = folps.RSDmultipoles(kev, nuis_folps, Omfid=om_fid, AP=True)
    om_m = folps.CosmoParam(cosmo.h, om_b, om_c, om_nu)[1]
    q_perp = folps.DA(om_m, z) / folps.DA(om_fid, z)
    q_par = folps.Hubble(om_fid, z) / folps.Hubble(om_m, z)

    pk_n_ap_np = np.asarray(
        jit_mp(lt, jnp.asarray(kev), params, jnp.asarray(q_par), jnp.asarray(q_perp))
    )
    pk_f_ap = np.stack([P0_f_ap, P2_f_ap, P4_f_ap], axis=0)

    def rel_stats(a, b):
        # Use max(|a - b|) / max(|b|) as well as pointwise rel err where |b| > 5% of peak
        abs_diff = np.abs(a - b)
        peak = np.max(np.abs(b))
        mask = np.abs(b) > 0.05 * peak
        return {
            "max_rel_vs_peak_pct": float(100.0 * np.max(abs_diff) / peak),
            "max_pointwise_rel_pct": float(100.0 * np.max(abs_diff[mask] / np.abs(b[mask]))),
            "median_pointwise_rel_pct": float(100.0 * np.median(abs_diff[mask] / np.abs(b[mask]))),
        }

    # Check wiggle/no-wiggle split parity
    _, pknw_folps = folps.pknwJ(k_h, pk_h, cosmo.h)
    pknw_jax, _ = split_wiggle_nowiggle(jnp.asarray(k_h), jnp.asarray(pk_h), h_ref=cosmo.h)
    pknw_mask = (k_h >= 0.005) & (k_h <= 0.5)
    pknw_rel_pct = float(
        100.0 * np.max(np.abs(np.asarray(pknw_jax)[pknw_mask] - pknw_folps[pknw_mask]) / pknw_folps[pknw_mask])
    )

    results = {
        "pknw_max_rel_pct": pknw_rel_pct,
        "no_ap": {
            "P0": rel_stats(pk_n_noap_np[0], pk_f_noap[0]),
            "P2": rel_stats(pk_n_noap_np[1], pk_f_noap[1]),
            "P4": rel_stats(pk_n_noap_np[2], pk_f_noap[2]),
        },
        "with_ap": {
            "q_par": float(q_par),
            "q_perp": float(q_perp),
            "P0": rel_stats(pk_n_ap_np[0], pk_f_ap[0]),
            "P2": rel_stats(pk_n_ap_np[1], pk_f_ap[1]),
            "P4": rel_stats(pk_n_ap_np[2], pk_f_ap[2]),
        },
        "timing_ms": {
            "folps_loop": round(t_folps_loop, 2),
            "jax_loop_jit": round(t_jax_loop, 2),
            "folps_multipoles": round(t_folps_mp, 2),
            "jax_multipoles_jit": round(t_jax_mp, 2),
        },
    }
    return results


def run_hankel_and_wp_checks() -> dict:
    # 1) Analytic Gaussian spherical Hankel transform:
    #    P_ell(k) = k^ell * exp(-k^2 R^2 / 2)
    #    => int_0^inf dk k^{ell+2} exp(-k^2 R^2 / 2) j_ell(k s)
    #       = sqrt(pi / 2) * s^ell / R^{2*ell + 3} * exp(-s^2 / (2 R^2))
    #    => xi_ell(s) = (i^ell / (2 pi^2)) * sqrt(pi / 2) * s^ell / R^{2*ell + 3} * exp(-s^2 / (2 R^2))
    R = 12.0
    k = jnp.geomspace(1e-4, 5.0, 512)
    s = jnp.linspace(5.0, 50.0, 46)
    ells = (0, 2, 4)
    pk_gauss = jnp.stack([(k**ell) * jnp.exp(-0.5 * (k * R) ** 2) for ell in ells], axis=0)
    xi_num = np.asarray(pk_to_xi_multipoles(k, pk_gauss, s, ells=ells, n_fftlog=512))

    hankel_err = {}
    for idx, ell in enumerate(ells):
        sign = (-1.0) ** (ell // 2)
        xi_exact = (
            sign
            / (2.0 * np.pi**2)
            * np.sqrt(np.pi / 2.0)
            * (np.asarray(s) ** ell)
            / (R ** (2 * ell + 3))
            * np.exp(-0.5 * (np.asarray(s) / R) ** 2)
        )
        peak = np.max(np.abs(xi_exact))
        hankel_err[f"xi{ell}_max_rel_vs_peak"] = float(np.max(np.abs(xi_num[idx] - xi_exact)) / peak)

    # 2) Analytic projected correlation function w_p(r_p) for Gaussian xi_0(s) = A * exp(-s^2 / (2 R^2)):
    #    w_p(r_p; pi_max -> inf) = sqrt(2 pi) * R * A * exp(-r_p^2 / (2 R^2))
    #    and finite pi_max: w_p(r_p; pi_max) = sqrt(2 pi) * R * A * exp(-r_p^2 / (2 R^2)) * erf(pi_max / (sqrt(2) R))
    from scipy.special import erf

    s_grid = jnp.geomspace(0.5, 250.0, 400)
    xi0_g = jnp.exp(-0.5 * (s_grid / R) ** 2)
    rp = jnp.geomspace(1.0, 40.0, 30)
    pi_max = 60.0
    wp_num = np.asarray(xi_to_wp(s_grid, xi0_g, rp, pi_max=pi_max, ells=(0,)))
    wp_exact = np.sqrt(2.0 * np.pi) * R * np.exp(-0.5 * (np.asarray(rp) / R) ** 2) * erf(
        pi_max / (np.sqrt(2.0) * R)
    )
    wp_err = float(np.max(np.abs(wp_num - wp_exact)) / np.max(wp_exact))

    return {"hankel_gaussian": hankel_err, "wp_gaussian_max_rel_vs_peak": wp_err}


def run_autodiff_checks() -> dict:
    cosmo = Cosmology(
        omega_m=0.3153,
        omega_b=0.0493,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.8111,
        w0=-1.0,
        m_nu=0.06,
    )
    cosmo_fid = Cosmology(
        omega_m=0.30,
        omega_b=0.0493,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.8111,
        w0=-1.0,
        m_nu=0.06,
    )
    z = 0.5
    k_h = jnp.geomspace(1e-4, 50.0, 512)
    pk_h = linear_matter_power(cosmo, k_h * cosmo.h, z, matter_type="cb") * (cosmo.h**3)
    f0 = growth_rate(cosmo, z)
    lt = eft_loop_table(k_h, pk_h, f0, k_min_out=1e-3, k_max_out=0.6, nk_out=120, h_ref=cosmo.h)

    params = EFTParams(
        b1=1.85,
        b2=-0.45,
        bs2=-0.48,
        b3nl=0.09,
        c0=-2.5,
        c2=-6.0,
        c4=1.5,
        ctilde=0.4,
        P_shot=3000.0,
        a0=0.95,
        a2=1.2,
    )
    kev = jnp.linspace(0.02, 0.22, 15)
    s_eval = jnp.linspace(20.0, 140.0, 25)
    rp_eval = jnp.geomspace(2.0, 40.0, 12)

    # 1) Nuisance + AP jacrev through P_ell(k)
    def vec_from_nuis(theta):
        p = EFTParams(*theta[:11])
        return eft_multipoles(lt, kev, p, alpha_par=theta[11], alpha_perp=theta[12]).reshape(-1)

    theta0 = jnp.array(
        [1.85, -0.45, -0.48, 0.09, -2.5, -6.0, 1.5, 0.4, 3000.0, 0.95, 1.2, 1.02, 0.98],
        dtype=jnp.float64,
    )
    J_ad = np.asarray(jax.jacrev(vec_from_nuis)(theta0))
    J_fd = np.zeros_like(J_ad)
    eps = 1e-5
    for i in range(theta0.shape[0]):
        step = eps * max(1.0, abs(float(theta0[i])))
        tp = theta0.at[i].add(step)
        tm = theta0.at[i].add(-step)
        J_fd[:, i] = (np.asarray(vec_from_nuis(tp)) - np.asarray(vec_from_nuis(tm))) / (2.0 * step)
    # Normalize each column by its L_inf norm so analytical zeros (e.g. dP4/da0 = 0) aren't divided by FD noise
    col_scale = np.maximum(np.max(np.abs(J_ad), axis=0), 1.0)
    nuis_max_rel = float(np.max(np.abs(J_ad - J_fd) / col_scale[None, :]))

    # 2) Nuisance + AP grad through xi_ell(s) and w_p(r_p)
    def scalar_xi_wp(theta):
        p = EFTParams(*theta[:11])
        xi = eft_xi_multipoles(lt, s_eval, p, alpha_par=theta[11], alpha_perp=theta[12])
        s_fine = jnp.geomspace(1.0, 200.0, 120)
        xi_fine = eft_xi_multipoles(lt, s_fine, p, alpha_par=theta[11], alpha_perp=theta[12])
        wp = xi_to_wp(s_fine, xi_fine, rp_eval, pi_max=60.0)
        return jnp.sum(xi**2) + jnp.sum(wp**2)

    g_ad = np.asarray(jax.grad(scalar_xi_wp)(theta0))
    g_fd = np.zeros_like(g_ad)
    for i in range(theta0.shape[0]):
        step = eps * max(1.0, abs(float(theta0[i])))
        tp = theta0.at[i].add(step)
        tm = theta0.at[i].add(-step)
        g_fd[i] = (float(scalar_xi_wp(tp)) - float(scalar_xi_wp(tm))) / (2.0 * step)
    # Exclude P_shot, a0, a2 (indices 8, 9, 10) which have exact 0 gradient in xi(s>0)
    active_idx = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12]
    xi_wp_max_rel = float(
        np.max(np.abs(g_ad[active_idx] - g_fd[active_idx]) / np.maximum(np.abs(g_fd[active_idx]), 1e-8))
    )

    # 3) End-to-end cosmology grad through eft_multipoles_from_cosmology
    def scalar_cosmo(c_vec):
        c = Cosmology(
            omega_m=c_vec[0],
            omega_b=c_vec[1],
            h=c_vec[2],
            n_s=c_vec[3],
            sigma_8=c_vec[4],
            w0=c_vec[5],
            m_nu=0.06,
        )
        pk_mp = eft_multipoles_from_cosmology(c, z, kev, params, cosmo_fid=cosmo_fid)
        return jnp.sum(pk_mp * jnp.linspace(1.0, 2.0, pk_mp.size).reshape(pk_mp.shape))

    c0_vec = jnp.array([0.3153, 0.0493, 0.6736, 0.9649, 0.8111, -1.0], dtype=jnp.float64)
    gc_ad = np.asarray(jax.grad(scalar_cosmo)(c0_vec))
    gc_fd = np.zeros_like(gc_ad)
    eps_c = 1e-5
    for i in range(c0_vec.shape[0]):
        step = eps_c * max(1.0, abs(float(c0_vec[i])))
        cp = c0_vec.at[i].add(step)
        cm = c0_vec.at[i].add(-step)
        gc_fd[i] = (float(scalar_cosmo(cp)) - float(scalar_cosmo(cm))) / (2.0 * step)
    cosmo_rel = {
        name: float(abs(gc_ad[i] - gc_fd[i]) / max(abs(gc_fd[i]), 1e-8))
        for i, name in enumerate(["omega_m", "omega_b", "h", "n_s", "sigma_8", "w0"])
    }

    return {
        "nuis_ap_jacrev_max_rel_err": nuis_max_rel,
        "xi_wp_grad_max_rel_err": xi_wp_max_rel,
        "cosmo_grad_rel_err": cosmo_rel,
    }


def main():
    folps_dir = os.environ.get("FOLPS_DIR", "/scratch/cmurray/narcissus_fullshape/FOLPS-nu")
    report = {
        "folps_parity": run_folps_parity(folps_dir),
        "hankel_and_wp": run_hankel_and_wp_checks(),
        "autodiff": run_autodiff_checks(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
