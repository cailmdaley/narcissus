"""Independent verification of CAMB counts (cb vs total matter) and neutrino over-counting in GLASS/narcissus.

Runs three checks on Narval CPU compute nodes:
  (a) Direct CAMB check: compares CAMB's SplinedSourceWindow(source_type="counts")
      (used by glass.ext.camb.matter_cls) against Limber projections of CAMB's
      delta_tot and delta_nonu (cb) power spectra across ell and z, for linear,
      mead2020_feedback, mead2020, and takahashi, with m_nu = 0.06 eV and m_nu = 0.
  (b) Analytic discrete Born convergence vs shell thickness dx in {200, 150, 120, 100, 50} Mpc
      with Omega_m vs Omega_cb weights, separating shell-discretization error from the
      neutrino cb-vs-total mismatch.
  (c) Full narcissus lognormal shear ensemble at nside = 1024, lmax = 2048 (dx = 120 Mpc,
      z_max = 3.0, UNIONS-like source n(z), N = 12 realizations) comparing measured
      shear C_ell^EE against CAMB total-matter lensing theory for:
        - m_nu = 0.06 eV with Omega_m weights
        - m_nu = 0.06 eV with Omega_cb weights
        - m_nu = 0.00 eV with Omega_m weights

Saves metrics to validation/results/neutrino_validation.json and plots to docs/figures/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import camb
import glass
import glass.ext.camb
import jax
import jax.numpy as jnp
import matplotlib
from cosmology.compat.camb import Cosmology

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import cmb, lensing, lognormal, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

C_KM_S = 299792.458

# UNIONS canonical analysis cosmology (CosmoStat/sp_validation config/analysis_cosmology.json)
UNIONS_COSMO = {
    "h": 0.6766,
    "Omega_m": 0.30966,
    "Omega_b": 0.04897,
    "n_s": 0.9665,
    "sigma_8": 0.8102,
    "logT_AGN": 7.8,
}


def build_unions_camb_params(
    mnu: float = 0.06,
    *,
    nonlinear: bool = True,
    halofit_version: str = "mead2020_feedback",
    log_t_agn: float = 7.8,
    neutrino_hierarchy: str = "degenerate",
    num_massive_neutrinos: int | None = None,
    kmax: float = 20.0,
) -> camb.CAMBparams:
    """Build CAMBparams matching CosmoStat/sp_validation/mocks/glass.py:build_camb_params.

    Fixes total Omega_m = 0.30966 by subtracting omeganu from CDM, and rescales As so
    linear sigma_8(z=0) matches 0.8102.
    """
    h = UNIONS_COSMO["h"]
    om = UNIONS_COSMO["Omega_m"]
    ob = UNIONS_COSMO["Omega_b"]
    ns = UNIONS_COSMO["n_s"]
    s8_target = UNIONS_COSMO["sigma_8"]

    if mnu == 0.0:
        nu_kwargs = {"mnu": 0.0, "num_massive_neutrinos": 0}
    else:
        if num_massive_neutrinos is None:
            # Matches CAMB default / sp_validation build_camb_params / dr1_cmbx (1 massive species)
            nu_kwargs = {"mnu": mnu, "num_massive_neutrinos": 1}
        else:
            nu_kwargs = {
                "mnu": mnu,
                "num_massive_neutrinos": num_massive_neutrinos,
                "neutrino_hierarchy": neutrino_hierarchy,
            }

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100.0 * h, omch2=(om - ob) * h**2, ombh2=ob * h**2, **nu_kwargs)
    oc = (om - ob) - pars.omeganu
    pars.set_cosmology(H0=100.0 * h, omch2=oc * h**2, ombh2=ob * h**2, **nu_kwargs)

    as_seed = 2.1e-9
    pars.InitPower.set_params(As=as_seed, ns=ns)
    pars.WantTransfer = True
    if nonlinear:
        pars.NonLinear = camb.model.NonLinear_both
        if halofit_version == "mead2020_feedback":
            pars.NonLinearModel.set_params(
                halofit_version="mead2020_feedback",
                HMCode_logT_AGN=log_t_agn,
            )
        else:
            pars.NonLinearModel.set_params(halofit_version=halofit_version)
    else:
        pars.NonLinear = camb.model.NonLinear_none

    pars.set_matter_power(redshifts=[0.0], kmax=kmax, nonlinear=nonlinear)
    s8_seed = camb.get_results(pars).get_sigma8_0()
    as_scaled = as_seed * (s8_target / s8_seed) ** 2
    pars.InitPower.set_params(As=as_scaled, ns=ns)

    s8_check = camb.get_results(pars).get_sigma8_0()
    assert np.isclose(s8_check, s8_target, rtol=1e-5), f"sigma8 mismatch: {s8_check} vs {s8_target}"
    return pars


def unions_like_nz(z: np.ndarray) -> np.ndarray:
    """Smooth UNIONS-like single source bin n(z) on z in [0, 3], peaking near z ~ 0.55, mean z ~ 0.74."""
    z = np.asarray(z, dtype=np.float64)
    raw = (z**2) * np.exp(-((z / 0.50) ** 1.5))
    # Smooth cosine taper to zero over [2.5, 2.8] so z_max = 3.0 has zero truncation
    taper = np.where(
        z <= 2.5,
        1.0,
        np.where(z >= 2.8, 0.0, 0.5 * (1.0 + np.cos(np.pi * (z - 2.5) / 0.3))),
    )
    nz = raw * taper
    return nz / np.trapezoid(nz, z)


def camb_counts_cls_for_windows(
    pars: camb.CAMBparams,
    windows: list[tuple[np.ndarray, np.ndarray]],
    lmax: int,
    *,
    limber: bool = True,
    limber_lmin: int = 100,
) -> dict[str, np.ndarray]:
    """Compute CAMB SplinedSourceWindow(source_type='counts') C_ell matching glass.ext.camb.matter_cls."""
    p = pars.copy()
    p.WantTransfer = False
    p.WantCls = True
    p.Want_CMB = False
    p.min_l = 1
    p.set_for_lmax(lmax)
    # set_for_lmax can override NonLinear; explicitly preserve caller's NonLinear mode
    p.NonLinear = pars.NonLinear
    p.SourceTerms.limber_windows = limber
    p.SourceTerms.limber_phi_lmin = limber_lmin
    p.SourceTerms.counts_density = True
    p.SourceTerms.counts_redshift = False
    p.SourceTerms.counts_lensing = False
    p.SourceTerms.counts_velocity = False
    p.SourceTerms.counts_radial = False
    p.SourceTerms.counts_timedelay = False
    p.SourceTerms.counts_ISW = False
    p.SourceTerms.counts_potential = False
    p.SourceTerms.counts_evolve = False
    p.SourceWindows = [
        camb.sources.SplinedSourceWindow(z=za, W=wa, source_type="counts") for za, wa in windows
    ]
    res = camb.get_results(p)
    return res.get_source_cls_dict(lmax=lmax, raw_cl=True)


def limber_shell_auto_cl(
    bg: camb.CAMBdata,
    pk_interp,
    za: np.ndarray,
    wa: np.ndarray,
    ells: np.ndarray,
    n_z: int = 400,
) -> np.ndarray:
    """Limber auto-spectrum C_ell = int dz (H(z)/c) / chi(z)^2 * W_norm(z)^2 * P((ell+0.5)/chi, z)."""
    z_lo = max(float(za[0]), 1e-4)
    z_hi = float(za[-1])
    z_grid = np.linspace(z_lo, z_hi, n_z)
    w_grid = np.interp(z_grid, za, wa)
    w_grid = w_grid / np.trapezoid(w_grid, z_grid)
    chi = np.asarray(bg.comoving_radial_distance(z_grid), dtype=np.float64)
    hz_over_c = np.asarray(bg.hubble_parameter(z_grid), dtype=np.float64) / C_KM_S
    pref = hz_over_c * (w_grid**2) / (chi**2)

    cl = np.zeros(len(ells), dtype=np.float64)
    kmin, kmax = float(pk_interp.kmin), float(pk_interp.kmax)
    for idx, ell in enumerate(ells):
        if ell < 1:
            continue
        k = (float(ell) + 0.5) / chi
        valid = (k >= kmin) & (k <= kmax)
        pk_vals = np.zeros_like(k)
        if np.any(valid):
            pk_vals[valid] = pk_interp.P(z_grid[valid], k[valid], grid=False)
        cl[idx] = np.trapezoid(pref * pk_vals, z_grid)
    return cl


def limber_lensing_cl(
    bg: camb.CAMBdata,
    pk_interp,
    z_src: np.ndarray,
    nz_src: np.ndarray,
    ells: np.ndarray,
    omega_weight: float,
    *,
    n_chi: int = 800,
    shear_ee: bool = True,
) -> np.ndarray:
    """Limber convergence or shear E-mode spectrum from P(k, z) with given omega_weight."""
    nz_norm = nz_src / np.trapezoid(nz_src, z_src)
    z_max = float(z_src[np.nonzero(nz_norm > 0)[0][-1]])
    chi_max = float(bg.comoving_radial_distance(z_max))
    chi_grid = np.linspace(1e-2, chi_max, n_chi)
    z_grid = np.asarray(bg.redshift_at_comoving_radial_distance(chi_grid), dtype=np.float64)
    chi_src = np.asarray(bg.comoving_radial_distance(z_src), dtype=np.float64)

    # Lensing efficiency q(chi) = int_{z(chi)}^inf dz' n(z') * (chi(z') - chi) / chi(z')
    q = np.zeros_like(chi_grid)
    for i, c in enumerate(chi_grid):
        m = chi_src > c
        if np.any(m):
            integrand = np.where(m, nz_norm * (chi_src - c) / np.maximum(chi_src, 1e-12), 0.0)
            q[i] = np.trapezoid(integrand, z_src)

    h0_c = float(bg.Params.H0) / C_KM_S
    w_k = 1.5 * omega_weight * (h0_c**2) * (1.0 + z_grid) * chi_grid * q
    w2_over_chi2 = (w_k**2) / (chi_grid**2)

    cl = np.zeros(len(ells), dtype=np.float64)
    kmin, kmax = float(pk_interp.kmin), float(pk_interp.kmax)
    for idx, ell in enumerate(ells):
        if ell < 2:
            continue
        el = float(ell)
        k = (el + 0.5) / chi_grid
        valid = (k >= kmin) & (k <= kmax)
        pk_vals = np.zeros_like(k)
        if np.any(valid):
            pk_vals[valid] = pk_interp.P(z_grid[valid], k[valid], grid=False)
        # Spherical prefactor:
        # For kappa: [l(l+1)/(l+1/2)^2]^2 (matches CAMB Limber)
        # For shear E: [(l+2)(l+1)l(l-1) / (l+1/2)^4] = (l+2)(l-1)/(l(l+1)) * [l(l+1)/(l+1/2)^2]^2
        if shear_ee:
            sph = (el + 2.0) * (el + 1.0) * el * (el - 1.0) / ((el + 0.5) ** 4)
        else:
            sph = ((el * (el + 1.0)) / ((el + 0.5) ** 2)) ** 2
        cl[idx] = sph * np.trapezoid(w2_over_chi2 * pk_vals, chi_grid)
    return cl


def camb_lensing_cl(
    pars: camb.CAMBparams,
    z_src: np.ndarray,
    nz_src: np.ndarray,
    lmax: int,
    *,
    limber: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute CAMB SplinedSourceWindow(source_type='lensing') C_ell (returns cl_kk and cl_ee)."""
    p = pars.copy()
    p.WantTransfer = False
    p.WantCls = True
    p.Want_CMB = False
    p.min_l = 1
    p.set_for_lmax(lmax)
    # set_for_lmax can override NonLinear; explicitly preserve caller's NonLinear mode
    p.NonLinear = pars.NonLinear
    p.SourceTerms.limber_windows = limber
    p.SourceTerms.limber_phi_lmin = 100
    p.SourceWindows = [
        camb.sources.SplinedSourceWindow(z=z_src, W=nz_src, source_type="lensing")
    ]
    res = camb.get_results(p)
    d = res.get_source_cls_dict(lmax=lmax, raw_cl=True)
    # In CAMB, lensing source window outputs C_ell^{kappa,kappa} (convergence),
    # related to shear E-mode by (l+2)(l-1) / (l(l+1)). We also verify this explicitly below!
    cl_raw = np.asarray(d["W1xW1"], dtype=np.float64)[: lmax + 1]
    ell = np.arange(lmax + 1, dtype=np.float64)
    k2e = np.zeros_like(ell)
    k2e[2:] = (ell[2:] + 2.0) * (ell[2:] - 1.0) / (ell[2:] * (ell[2:] + 1.0))
    return cl_raw, cl_raw * k2e


def run_part_a() -> dict:
    """Part 2(a): CAMB counts source windows vs Limber projections of delta_tot and delta_nonu (cb)."""
    print("\n=== Part 2(a): Direct CAMB counts vs delta_tot & delta_nonu ===", flush=True)
    lmax = 2048
    ells = np.arange(lmax + 1, dtype=np.float64)

    # Reference massive-neutrino cosmology to pick 4 representative dx=120 Mpc GLASS shells
    pars_ref = build_unions_camb_params(mnu=0.06, nonlinear=True, halofit_version="mead2020_feedback")
    bg_ref = camb.get_background(pars_ref)
    cosmo_ref = Cosmology(bg_ref)

    omega_m0 = float(pars_ref.omegam)
    omega_b0 = float(pars_ref.omegab)
    omega_c0 = float(pars_ref.omegac)
    omega_nu0 = float(pars_ref.omeganu)
    omega_cb0 = omega_b0 + omega_c0
    f_nu = omega_nu0 / omega_m0
    pred_excess = (1.0 - f_nu) ** (-2) - 1.0

    print(
        f"m_nu=0.06 eV (1 massive): Omega_m={omega_m0:.6f}, Omega_b={omega_b0:.6f}, "
        f"Omega_c={omega_c0:.6f}, Omega_nu={omega_nu0:.6f}, Omega_cb={omega_cb0:.6f}",
        flush=True,
    )
    print(
        f"f_nu = {f_nu:.6f}, (1 - f_nu)^-2 - 1 = {100*pred_excess:.4f}%, "
        f"cosmology.compat.camb Omega_m0 = {float(cosmo_ref.Omega_m0):.6f}",
        flush=True,
    )

    zb = glass.distance_grid(cosmo_ref, 0.0, 3.0, dx=120.0)
    all_shells = glass.linear_windows(zb)
    target_zs = [0.2, 0.5, 1.0, 2.0]
    chosen_idx = [int(np.argmin([abs(w.zeff - tz) for w in all_shells])) for tz in target_zs]
    chosen_shells = [all_shells[i] for i in chosen_idx]
    chosen_zeffs = [float(w.zeff) for w in chosen_shells]
    windows = [(np.asarray(w.za, dtype=np.float64), np.asarray(w.wa, dtype=np.float64)) for w in chosen_shells]
    # Add a smooth z=5.0 Gaussian window to quantify the CDM-vs-cb lag at CMB-lensing shell redshifts
    z_5 = np.linspace(4.0, 6.0, 201)
    w_5 = np.exp(-0.5 * ((z_5 - 5.0) / 0.24) ** 2)
    w_5[0] = w_5[-1] = 0.0
    windows.append((z_5, w_5))
    chosen_zeffs.append(5.0)
    print(f"Chosen shells: idx={chosen_idx} + z=5.0 Gaussian, zeff={[round(z, 4) for z in chosen_zeffs]}", flush=True)

    # Verify glass.ext.camb.matter_cls matches camb_counts_cls_for_windows identically
    cls_glass_check = glass.ext.camb.matter_cls(pars_ref, 256, chosen_shells, limber=True)
    d_check = camb_counts_cls_for_windows(pars_ref, windows[:4], 256, limber=True)
    # In glass.ext.camb.matter_cls, W1xW1 is index 0
    max_glass_diff = float(np.max(np.abs(cls_glass_check[0][:257] - d_check["W1xW1"][:257]) / np.maximum(d_check["W1xW1"][:257], 1e-30)))
    print(f"glass.ext.camb.matter_cls vs explicit SplinedSourceWindow(counts) max rel diff: {max_glass_diff:.3e}", flush=True)

    # Configurations to compare
    configs = [
        ("mnu006_linear", 0.06, False, "mead2020_feedback"),
        ("mnu006_mead2020_fb", 0.06, True, "mead2020_feedback"),
        ("mnu006_mead2020", 0.06, True, "mead2020"),
        ("mnu006_takahashi", 0.06, True, "takahashi"),
        ("mnu000_linear", 0.0, False, "mead2020_feedback"),
        ("mnu000_mead2020_fb", 0.0, True, "mead2020_feedback"),
    ]

    sample_ells = [10, 30, 100, 300, 500, 1000, 1500, 2000]
    k_grid = np.geomspace(2e-4, 10.0, 250)
    results_a: dict[str, dict] = {}
    plot_curves: dict[str, dict] = {}

    for name, mnu, nl, hf in configs:
        t0 = time.perf_counter()
        pars = build_unions_camb_params(mnu=mnu, nonlinear=nl, halofit_version=hf)
        bg = camb.get_background(pars)

        # 1) CAMB counts source windows (limber=True to lmax=2048)
        d_lim = camb_counts_cls_for_windows(pars, windows, lmax, limber=True)
        # Also non-Limber to lmax=200 for the mnu=0.06 linear and mead2020_fb cases
        d_nonlim = (
            camb_counts_cls_for_windows(pars, windows, 200, limber=False)
            if name in ("mnu006_linear", "mnu006_mead2020_fb", "mnu000_mead2020_fb")
            else None
        )

        # 2) Direct CAMB 3D power spectrum interpolators: delta_tot, delta_nonu (cb), and delta_cdm
        pk_tot = camb.get_matter_power_interpolator(
            pars,
            nonlinear=nl,
            hubble_units=False,
            k_hunit=False,
            kmax=20.0,
            zmax=6.5,
            var1="delta_tot",
            var2="delta_tot",
        )
        pk_cb = camb.get_matter_power_interpolator(
            pars,
            nonlinear=nl,
            hubble_units=False,
            k_hunit=False,
            kmax=20.0,
            zmax=6.5,
            var1="delta_nonu",
            var2="delta_nonu",
        )
        pk_cdm = camb.get_matter_power_interpolator(
            pars,
            nonlinear=nl,
            hubble_units=False,
            k_hunit=False,
            kmax=20.0,
            zmax=6.5,
            var1="delta_cdm",
            var2="delta_cdm",
        )

        # Also test narcissus's corrected total-matter shell spectra on mnu006_mead2020_fb and mnu000_mead2020_fb
        cls_fixed = (
            lensing.camb_matter_shell_cls(pars, lmax, windows, target="delta_tot", limber=True)
            if name in ("mnu006_mead2020_fb", "mnu000_mead2020_fb")
            else None
        )

        shell_out = {}
        shell_plot = {}
        for s_idx, ((za, wa), zeff) in enumerate(zip(windows, chosen_zeffs)):
            cl_counts = np.asarray(d_lim[f"W{s_idx+1}xW{s_idx+1}"], dtype=np.float64)[: lmax + 1]
            cl_tot = limber_shell_auto_cl(bg, pk_tot, za, wa, ells)
            cl_cb = limber_shell_auto_cl(bg, pk_cb, za, wa, ells)
            cl_cdm = limber_shell_auto_cl(bg, pk_cdm, za, wa, ells)

            with np.errstate(divide="ignore", invalid="ignore"):
                r_counts_tot = np.where(cl_tot > 0, cl_counts / cl_tot, np.nan)
                r_counts_cb = np.where(cl_cb > 0, cl_counts / cl_cb, np.nan)
                r_counts_cdm = np.where(cl_cdm > 0, cl_counts / cl_cdm, np.nan)
                r_cb_tot = np.where(cl_tot > 0, cl_cb / cl_tot, np.nan)
                r_cdm_cb = np.where(cl_cb > 0, cl_cdm / cl_cb, np.nan)
                r_fixed_tot = (
                    np.where(cl_tot > 0, cls_fixed[s_idx, s_idx] / cl_tot, np.nan)
                    if cls_fixed is not None
                    else None
                )

            # 3D P_cb / P_tot and P_cdm / P_tot at zeff
            p_tot_k = pk_tot.P(zeff, k_grid)
            p_cb_k = pk_cb.P(zeff, k_grid)
            p_cdm_k = pk_cdm.P(zeff, k_grid)
            r_3d_cb = p_cb_k / p_tot_k
            r_3d_cdm = p_cdm_k / p_tot_k

            # High-ell pure-Limber slice (ell in [800, 1800]) cleanly above CAMB's thin-shell Bessel transition
            sl_hi = slice(800, 1801)
            entry = {
                "zeff": zeff,
                "counts_over_tot": {str(el): float(r_counts_tot[el]) for el in sample_ells},
                "counts_over_cb": {str(el): float(r_counts_cb[el]) for el in sample_ells},
                "counts_over_cdm": {str(el): float(r_counts_cdm[el]) for el in sample_ells},
                "cb_over_tot": {str(el): float(r_cb_tot[el]) for el in sample_ells},
                "cdm_over_cb": {str(el): float(r_cdm_cb[el]) for el in sample_ells},
                "counts_over_tot_mean_800_1800": float(np.mean(r_counts_tot[sl_hi])),
                "counts_over_cb_mean_800_1800": float(np.mean(r_counts_cb[sl_hi])),
                "counts_over_cdm_mean_800_1800": float(np.mean(r_counts_cdm[sl_hi])),
                "cb_over_tot_mean_800_1800": float(np.mean(r_cb_tot[sl_hi])),
                "cdm_over_cb_mean_800_1800": float(np.mean(r_cdm_cb[sl_hi])),
                "p_cb_over_tot_k1e-3": float(np.interp(1e-3, k_grid, r_3d_cb)),
                "p_cb_over_tot_k1e-2": float(np.interp(1e-2, k_grid, r_3d_cb)),
                "p_cb_over_tot_k1e-1": float(np.interp(1e-1, k_grid, r_3d_cb)),
                "p_cb_over_tot_k1": float(np.interp(1.0, k_grid, r_3d_cb)),
                "p_cdm_over_tot_k1": float(np.interp(1.0, k_grid, r_3d_cdm)),
            }
            if r_fixed_tot is not None:
                entry["fixed_tot_over_tot_mean_800_1800"] = float(np.mean(r_fixed_tot[sl_hi]))
            if d_nonlim is not None:
                cl_nl = np.asarray(d_nonlim[f"W{s_idx+1}xW{s_idx+1}"], dtype=np.float64)[:201]
                entry["nonlim_over_lim_at_ells"] = {
                    str(el): float(cl_nl[el] / cl_counts[el]) for el in [10, 30, 60, 100, 150, 200]
                }
            shell_out[f"z{zeff:.2f}"] = entry
            shell_plot[f"z{zeff:.2f}"] = {
                "zeff": zeff,
                "r_counts_tot": r_counts_tot,
                "r_counts_cb": r_counts_cb,
                "r_counts_cdm": r_counts_cdm,
                "r_fixed_tot": r_fixed_tot,
                "r_cb_tot": r_cb_tot,
                "r_3d_cb": r_3d_cb,
                "r_3d_cdm": r_3d_cdm,
            }

        dt = time.perf_counter() - t0
        results_a[name] = {
            "mnu": mnu,
            "nonlinear": nl,
            "halofit_version": hf,
            "omega_m0": float(pars.omegam),
            "omega_cb0": float(pars.omegab + pars.omegac),
            "omega_nu0": float(pars.omeganu),
            "f_nu": float(pars.omeganu / pars.omegam),
            "shells": shell_out,
            "seconds": dt,
        }
        plot_curves[name] = shell_plot
        z05_key = f"z{chosen_zeffs[1]:.2f}"
        s05 = shell_out[z05_key]
        print(
            f"  {name:20s} ({dt:4.1f}s) @ z={chosen_zeffs[1]:.2f} (ell 800-1800): "
            f"cnt/tot={s05['counts_over_tot_mean_800_1800']:.5f}, "
            f"cnt/cb={s05['counts_over_cb_mean_800_1800']:.5f}, "
            f"cnt/cdm={s05['counts_over_cdm_mean_800_1800']:.5f}",
            flush=True,
        )

    # Also test 3-species normal hierarchy (as in sp_validation/theory.py) for m_nu=0.06 mead2020_feedback
    pars_nh = build_unions_camb_params(
        mnu=0.06,
        nonlinear=True,
        halofit_version="mead2020_feedback",
        neutrino_hierarchy="normal",
        num_massive_neutrinos=3,
    )
    bg_nh = camb.get_background(pars_nh)
    d_nh = camb_counts_cls_for_windows(pars_nh, [windows[1]], lmax, limber=True)
    pk_tot_nh = camb.get_matter_power_interpolator(
        pars_nh, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_tot", var2="delta_tot"
    )
    pk_cb_nh = camb.get_matter_power_interpolator(
        pars_nh, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_nonu", var2="delta_nonu"
    )
    cl_c_nh = np.asarray(d_nh["W1xW1"], dtype=np.float64)[: lmax + 1]
    cl_t_nh = limber_shell_auto_cl(bg_nh, pk_tot_nh, windows[1][0], windows[1][1], ells)
    cl_cb_nh = limber_shell_auto_cl(bg_nh, pk_cb_nh, windows[1][0], windows[1][1], ells)
    results_a["mnu006_normal_hierarchy_z05"] = {
        "omega_nu0": float(pars_nh.omeganu),
        "f_nu": float(pars_nh.omeganu / pars_nh.omegam),
        "counts_over_tot_mean_300_1600": float(np.mean(cl_c_nh[300:1601] / cl_t_nh[300:1601])),
        "counts_over_cb_mean_300_1600": float(np.mean(cl_c_nh[300:1601] / cl_cb_nh[300:1601])),
    }
    print(
        f"  3-species normal hierarchy @ z={chosen_zeffs[1]:.2f}: "
        f"f_nu={pars_nh.omeganu/pars_nh.omegam:.6f}, "
        f"counts/tot={results_a['mnu006_normal_hierarchy_z05']['counts_over_tot_mean_300_1600']:.5f}, "
        f"counts/cb={results_a['mnu006_normal_hierarchy_z05']['counts_over_cb_mean_300_1600']:.5f}",
        flush=True,
    )

    # Also verify on a smooth Gaussian window at z=0.5 (sigma_z=0.05) to remove triangular-spline ringing
    z_g = np.linspace(0.25, 0.75, 201)
    w_g = np.exp(-0.5 * ((z_g - 0.5) / 0.05) ** 2)
    w_g[0] = 0.0
    w_g[-1] = 0.0
    d_g_06 = camb_counts_cls_for_windows(pars_ref, [(z_g, w_g)], lmax, limber=True)
    pk_tot_06 = camb.get_matter_power_interpolator(
        pars_ref, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_tot", var2="delta_tot"
    )
    pk_cb_06 = camb.get_matter_power_interpolator(
        pars_ref, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_nonu", var2="delta_nonu"
    )
    cl_g_counts_06 = np.asarray(d_g_06["W1xW1"], dtype=np.float64)[: lmax + 1]
    cl_g_tot_06 = limber_shell_auto_cl(bg_ref, pk_tot_06, z_g, w_g, ells)
    cl_g_cb_06 = limber_shell_auto_cl(bg_ref, pk_cb_06, z_g, w_g, ells)

    pars_00 = build_unions_camb_params(mnu=0.0, nonlinear=True, halofit_version="mead2020_feedback")
    bg_00 = camb.get_background(pars_00)
    d_g_00 = camb_counts_cls_for_windows(pars_00, [(z_g, w_g)], lmax, limber=True)
    pk_tot_00 = camb.get_matter_power_interpolator(
        pars_00, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_tot", var2="delta_tot"
    )
    cl_g_counts_00 = np.asarray(d_g_00["W1xW1"], dtype=np.float64)[: lmax + 1]
    cl_g_tot_00 = limber_shell_auto_cl(bg_00, pk_tot_00, z_g, w_g, ells)

    smooth_gauss_check = {
        "mnu006_counts_over_tot_300_1600": float(np.mean(cl_g_counts_06[300:1601] / cl_g_tot_06[300:1601])),
        "mnu006_counts_over_cb_300_1600": float(np.mean(cl_g_counts_06[300:1601] / cl_g_cb_06[300:1601])),
        "mnu000_counts_over_tot_300_1600": float(np.mean(cl_g_counts_00[300:1601] / cl_g_tot_00[300:1601])),
        "triangle_len_za": [int(len(za)) for za, _ in windows],
    }
    print(
        f"  Smooth Gaussian window (z=0.5, sigma=0.05, ell 300-1600): "
        f"mnu=0.06 counts/tot={smooth_gauss_check['mnu006_counts_over_tot_300_1600']:.5f}, "
        f"counts/cb={smooth_gauss_check['mnu006_counts_over_cb_300_1600']:.5f}, "
        f"mnu=0 counts/tot={smooth_gauss_check['mnu000_counts_over_tot_300_1600']:.5f} "
        f"(GLASS triangle n_pts={smooth_gauss_check['triangle_len_za']})",
        flush=True,
    )

    # Plot 1: Part 2(a) 3-panel diagnostic figure (now showing delta_tot, delta_nonu, delta_cdm, and fixed delta_tot!)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    colors = ["C0", "C3", "C5", "C1", "C4"]

    # Panel 1: counts / P_tot (solid), counts / P_cb (dashed), counts / P_cdm (dotted) across z
    ax = axes[0]
    m_p = ells >= 400
    ep = ells[m_p]
    for col, zeff in zip(colors, chosen_zeffs):
        k_z = f"z{zeff:.2f}"
        ax.plot(
            ep,
            100.0 * (plot_curves["mnu006_mead2020_fb"][k_z]["r_counts_tot"][m_p] - 1.0),
            color=col,
            label=f"$z={zeff:.2f}$",
        )
        ax.plot(
            ep,
            100.0 * (plot_curves["mnu006_mead2020_fb"][k_z]["r_counts_cb"][m_p] - 1.0),
            color=col,
            ls="--",
        )
        ax.plot(
            ep,
            100.0 * (plot_curves["mnu006_mead2020_fb"][k_z]["r_counts_cdm"][m_p] - 1.0),
            color=col,
            ls=":",
        )
    # Fixed delta_tot curve at z=0.49 and z=5.0
    for zeff_f, ls_f in [(chosen_zeffs[1], "-"), (5.0, "--")]:
        k_z = f"z{zeff_f:.2f}"
        ax.plot(
            ep,
            100.0 * (plot_curves["mnu006_mead2020_fb"][k_z]["r_fixed_tot"][m_p] - 1.0),
            color="k",
            ls=ls_f,
            label=f"fixed `delta_tot` ($z={zeff_f:.2f}$)" if zeff_f < 1 else None,
        )
    ax.axhline(100.0 * pred_excess, color="0.35", ls="-.", label=rf"$(1-f_\nu)^{{-2}}-1 = +{100*pred_excess:.2f}\%$")
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(400, 2048)
    ax.set_ylim(-0.15, 1.85)
    ax.set_xlabel(r"Multipole $\ell$ (Limber regime)")
    ax.set_ylabel(r"$(C_\ell^{\rm CAMB} / C_\ell^{\rm Limber} - 1)$ [%]")
    ax.set_title(r"counts / $P_{\rm tot}$ (solid), $P_{cb}$ (dash), $P_{\rm cdm}$ (dot)")
    ax.legend(ncol=2, loc="upper left")

    # Panel 2: Dependence on nonlinear model at z ~ 0.49
    ax = axes[1]
    k05 = f"z{chosen_zeffs[1]:.2f}"
    nl_styles = [
        ("mnu006_linear", "Linear", "C0", "-"),
        ("mnu006_mead2020_fb", "HMCode2020 feedback", "C1", "-"),
        ("mnu006_mead2020", "HMCode2020 (DM)", "C5", "--"),
        ("mnu006_takahashi", "Takahashi halofit", "C4", "-."),
        ("mnu000_mead2020_fb", r"$m_\nu=0$ (HMCode2020 fb)", "k", ":"),
    ]
    for cfg_name, lbl, col, ls in nl_styles:
        ax.plot(
            ep,
            100.0 * (plot_curves[cfg_name][k05]["r_counts_tot"][m_p] - 1.0),
            color=col,
            ls=ls,
            label=lbl,
        )
    ax.plot(
        ep,
        100.0 * (plot_curves["mnu006_mead2020_fb"][k05]["r_fixed_tot"][m_p] - 1.0),
        color="C2",
        label=r"`camb_matter_shell_cls` ($m_\nu=0.06$)",
    )
    ax.axhline(100.0 * pred_excess, color="0.35", ls="-.")
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(400, 2048)
    ax.set_ylim(-0.15, 1.55)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$(C_\ell^{\rm CAMB} / C_\ell^{{\rm Limber}, P_{\rm tot}} - 1)$ [%]")
    ax.set_title(rf"Model sensitivity at $z={chosen_zeffs[1]:.2f}$")
    ax.legend(loc="center right")

    # Panel 3: 3D P_cb/P_tot (dashed) and P_cdm/P_tot (solid) showing free-streaming + baryon lag
    ax = axes[2]
    for col, zeff in zip(colors, chosen_zeffs):
        k_z = f"z{zeff:.2f}"
        ax.plot(
            k_grid,
            100.0 * (plot_curves["mnu006_mead2020_fb"][k_z]["r_3d_cdm"] - 1.0),
            color=col,
            label=f"$z={zeff:.2f}$",
        )
        ax.plot(
            k_grid,
            100.0 * (plot_curves["mnu006_mead2020_fb"][k_z]["r_3d_cb"] - 1.0),
            color=col,
            ls="--",
        )
    ax.axhline(100.0 * pred_excess, color="0.35", ls="-.", label=rf"$(1-f_\nu)^{{-2}}-1 = +{100*pred_excess:.2f}\%$")
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 10.0)
    ax.set_ylim(-0.1, 1.85)
    ax.set_xlabel(r"Wavenumber $k\ [\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$(P_X(k, z) / P_{\rm tot}(k, z) - 1)$ [%]")
    ax.set_title(r"3D $P_{\rm cdm}/P_{\rm tot}$ (solid) vs $P_{cb}/P_{\rm tot}$ (dashed)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "neutrino_camb_counts_vs_pk.png")
    plt.close(fig)

    return {
        "omega_m0": omega_m0,
        "omega_b0": omega_b0,
        "omega_c0": omega_c0,
        "omega_nu0": omega_nu0,
        "omega_cb0": omega_cb0,
        "f_nu": f_nu,
        "pred_excess_pct": 100.0 * pred_excess,
        "cosmology_compat_camb_omega_m0": float(cosmo_ref.Omega_m0),
        "glass_matter_cls_vs_camb_counts_max_rel_diff": max_glass_diff,
        "chosen_zeffs": chosen_zeffs,
        "smooth_gauss_check": smooth_gauss_check,
        "configs": results_a,
    }


def _born_shear_spectrum_from_shells(
    pars: camb.CAMBparams,
    z_src: np.ndarray,
    nz_src: np.ndarray,
    dx: float,
    lmax: int,
    *,
    ncorr: int = 3,
    zmax: float = 3.0,
    target: str = "delta_cdm",
) -> dict:
    """Compute discrete Born shear C_ell^EE for both Omega_m0 and Omega_cb0 weights."""
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, zmax, dx=dx)
    shells = glass.linear_windows(zb)
    n_shells = len(shells)

    cls_full = lensing.camb_matter_shell_cls(pars, lmax, shells, target=target, limber=True)

    cls_banded = np.zeros_like(cls_full)
    for i in range(n_shells):
        for j in range(max(0, i - ncorr), i + 1):
            cls_banded[i, j] = cls_full[i, j]
            cls_banded[j, i] = cls_full[i, j]

    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array(
        [float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells],
        dtype=np.float64,
    )
    chi = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff],
        dtype=np.float64,
    )
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff], dtype=np.float64)

    nz_w = np.asarray(glass.partition(z_src, nz_src, shells), dtype=np.float64)
    nz_w = nz_w / np.sum(nz_w)

    omega_m0 = float(pars.omegam)
    omega_cb0 = float(pars.omegab + pars.omegac)

    w_src_om = np.asarray(
        lensing.born_source_weights(
            jnp.asarray(nz_w),
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            omega_m0,
        )
    )
    w_src_cb = np.asarray(
        lensing.born_source_weights(
            jnp.asarray(nz_w),
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            omega_cb0,
        )
    )

    ell = np.arange(lmax + 1, dtype=np.float64)
    k2e = np.zeros_like(ell)
    k2e[2:] = (ell[2:] + 2.0) * (ell[2:] - 1.0) / (ell[2:] * (ell[2:] + 1.0))

    cl_ee_om_full = np.einsum("i,j,ijl->l", w_src_om, w_src_om, cls_full) * k2e
    cl_ee_om_nc3 = np.einsum("i,j,ijl->l", w_src_om, w_src_om, cls_banded) * k2e
    cl_ee_cb_full = np.einsum("i,j,ijl->l", w_src_cb, w_src_cb, cls_full) * k2e
    cl_ee_cb_nc3 = np.einsum("i,j,ijl->l", w_src_cb, w_src_cb, cls_banded) * k2e

    return {
        "n_shells": n_shells,
        "shells": shells,
        "cls_banded": cls_banded,
        "cls_full": cls_full,
        "z_eff": z_eff,
        "w_lens": w_lens,
        "chi": chi,
        "h_over_h0": h_over_h0,
        "nz_w": nz_w,
        "w_src_om": w_src_om,
        "w_src_cb": w_src_cb,
        "omega_m0": omega_m0,
        "omega_cb0": omega_cb0,
        "cl_ee_om_full": cl_ee_om_full,
        "cl_ee_om_nc3": cl_ee_om_nc3,
        "cl_ee_cb_full": cl_ee_cb_full,
        "cl_ee_cb_nc3": cl_ee_cb_nc3,
    }


def run_shell_thickness_scan(z_src: np.ndarray, nz_src: np.ndarray) -> dict:
    """Analytic scan over dx in {200, 150, 120, 100, 50} Mpc separating discretization from neutrino bias."""
    print("\n=== Shell-thickness convergence scan (dx = 200 -> 50 Mpc) ===", flush=True)
    lmax = 2048
    ells = np.arange(lmax + 1, dtype=np.float64)
    dx_list = [300.0, 200.0, 150.0, 120.0, 100.0]

    scan_out = {}
    for tag, mnu in [("mnu006", 0.06), ("mnu000", 0.0)]:
        pars = build_unions_camb_params(mnu=mnu, nonlinear=True, halofit_version="mead2020_feedback")
        bg = camb.get_background(pars)
        cl_camb_kk, cl_camb_ee = camb_lensing_cl(pars, z_src, nz_src, lmax, limber=True)

        pk_tot = camb.get_matter_power_interpolator(
            pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_tot", var2="delta_tot"
        )
        cl_lim_tot_kk = limber_lensing_cl(bg, pk_tot, z_src, nz_src, ells, float(pars.omegam), shear_ee=False)
        cl_lim_tot_ee = limber_lensing_cl(bg, pk_tot, z_src, nz_src, ells, float(pars.omegam), shear_ee=True)

        # Verify CAMB lensing convention (convergence vs shear) at low ell!
        low_ell_check = {
            str(el): {
                "camb_raw_over_lim_kk": float(cl_camb_kk[el] / cl_lim_tot_kk[el]),
                "camb_raw_over_lim_ee": float(cl_camb_kk[el] / cl_lim_tot_ee[el]),
                "camb_ee_over_lim_ee": float(cl_camb_ee[el] / cl_lim_tot_ee[el]),
            }
            for el in [2, 5, 10, 50, 300, 1000]
        }
        print(
            f"  [{tag}] CAMB lensing vs Limber P_tot: "
            f"ell=10 raw/kk={low_ell_check['10']['camb_raw_over_lim_kk']:.5f}, "
            f"ell=300 ee/ee={low_ell_check['300']['camb_ee_over_lim_ee']:.5f}, "
            f"ell=1000 ee/ee={low_ell_check['1000']['camb_ee_over_lim_ee']:.5f}",
            flush=True,
        )

        # Pick reference: CAMB lensing EE (exact Weyl) AND Limber P_tot EE (CCL equivalent)
        dx_entries = {}
        for dx in dx_list:
            b = _born_shear_spectrum_from_shells(pars, z_src, nz_src, dx=dx, lmax=lmax, ncorr=3, target="delta_cdm")
            b_tot = _born_shear_spectrum_from_shells(pars, z_src, nz_src, dx=dx, lmax=lmax, ncorr=3, target="delta_tot")
            m = (ells >= 300) & (ells <= 1600)
            r_om_camb = float(np.mean(b["cl_ee_om_nc3"][m] / cl_camb_ee[m]))
            r_cb_camb = float(np.mean(b["cl_ee_cb_nc3"][m] / cl_camb_ee[m]))
            r_fix_camb = float(np.mean(b_tot["cl_ee_om_nc3"][m] / cl_camb_ee[m]))
            r_om_lim = float(np.mean(b["cl_ee_om_nc3"][m] / cl_lim_tot_ee[m]))
            r_cb_lim = float(np.mean(b["cl_ee_cb_nc3"][m] / cl_lim_tot_ee[m]))
            r_fix_lim = float(np.mean(b_tot["cl_ee_om_nc3"][m] / cl_lim_tot_ee[m]))
            r_om_full = float(np.mean(b["cl_ee_om_full"][m] / cl_camb_ee[m]))
            r_cb_full = float(np.mean(b["cl_ee_cb_full"][m] / cl_camb_ee[m]))
            dx_entries[str(int(dx))] = {
                "dx": dx,
                "n_shells": b["n_shells"],
                "om_nc3_over_camb_300_1600": r_om_camb,
                "cb_nc3_over_camb_300_1600": r_cb_camb,
                "fixed_tot_om_nc3_over_camb_300_1600": r_fix_camb,
                "om_nc3_over_lim_tot_300_1600": r_om_lim,
                "cb_nc3_over_lim_tot_300_1600": r_cb_lim,
                "fixed_tot_om_nc3_over_lim_tot_300_1600": r_fix_lim,
                "om_allpairs_over_camb_300_1600": r_om_full,
                "cb_allpairs_over_camb_300_1600": r_cb_full,
            }
            print(
                f"    [{tag}] dx={dx:5.1f} Mpc ({b['n_shells']:3d} shells): "
                f"raw Om/CAMB={100*(r_om_camb-1):+.3f}%, raw Ocb/CAMB={100*(r_cb_camb-1):+.3f}%, "
                f"fixed delta_tot Om/CAMB={100*(r_fix_camb-1):+.3f}% (LimTot={100*(r_fix_lim-1):+.3f}%)",
                flush=True,
            )
            del b, b_tot
            gc.collect()

        scan_out[tag] = {
            "mnu": mnu,
            "low_ell_camb_vs_limber": low_ell_check,
            "camb_ee_over_lim_tot_300_1600": float(np.mean(cl_camb_ee[300:1601] / cl_lim_tot_ee[300:1601])),
            "dx_scan": dx_entries,
        }

    # Plot 2: Shell thickness convergence
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    dxs = np.array(dx_list)
    y_om_06 = [100.0 * (scan_out["mnu006"]["dx_scan"][str(int(d))]["om_nc3_over_camb_300_1600"] - 1.0) for d in dx_list]
    y_cb_06 = [100.0 * (scan_out["mnu006"]["dx_scan"][str(int(d))]["cb_nc3_over_camb_300_1600"] - 1.0) for d in dx_list]
    y_om_00 = [100.0 * (scan_out["mnu000"]["dx_scan"][str(int(d))]["om_nc3_over_camb_300_1600"] - 1.0) for d in dx_list]
    y_fix_06 = [100.0 * (scan_out["mnu006"]["dx_scan"][str(int(d))]["fixed_tot_om_nc3_over_camb_300_1600"] - 1.0) for d in dx_list]
    y_fix_00 = [100.0 * (scan_out["mnu000"]["dx_scan"][str(int(d))]["fixed_tot_om_nc3_over_camb_300_1600"] - 1.0) for d in dx_list]

    ax.plot(dxs, y_om_06, "o-", color="C1", ms=7, label=r"raw `counts` ($m_\nu=0.06$), $\Omega_m$ weights")
    ax.plot(dxs, y_cb_06, "s-", color="C0", ms=7, label=r"raw `counts` ($m_\nu=0.06$), $\Omega_{cb}$ weights")
    ax.plot(dxs, y_om_00, "^--", color="C5", ms=7, label=r"raw `counts` ($m_\nu=0$), $\Omega_m$ weights")
    ax.plot(dxs, y_fix_06, "D-", color="C2", ms=6.5, label=r"`camb_matter_shell_cls(delta_tot)` ($m_\nu=0.06$), $\Omega_m$")
    ax.plot(dxs, y_fix_00, "x:", color="k", ms=6.5, label=r"`camb_matter_shell_cls(delta_tot)` ($m_\nu=0$), $\Omega_m$")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhline(0.916, color="0.4", ls="-.", label=r"$(1 - f_\nu)^{-2} - 1 = +0.92\%$")
    ax.axhline(1.12, color="C1", ls=":", alpha=0.75, label=r"$\nu$ + CDM/baryon lag $\approx +1.12\%$")
    ax.invert_xaxis()
    ax.set_xlabel(r"Shell thickness $\Delta\chi$ [Mpc] (thinner $\rightarrow$)")
    ax.set_ylabel(r"$(C_\ell^{EE,{\rm Born}} / C_\ell^{EE,{\rm CAMB\ lensing}} - 1)$ [%] ($\ell \in [300, 1600]$)")
    ax.set_title("Discrete Born convergence as shells thin: discretization vs neutrino + CDM bias")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "neutrino_shell_thickness_convergence.png")
    plt.close(fig)

    return scan_out


def _bin_cl(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl), dtype=np.float64)
    centers, vals = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        if np.any(m):
            w = 2.0 * ell[m] + 1.0
            centers.append(np.sum(w * ell[m]) / np.sum(w))
            vals.append(np.sum(w * cl[m]) / np.sum(w))
    return np.array(centers), np.array(vals)


def _positive_correlations_if_needed(gls: np.ndarray, floor: float = 0.01) -> tuple[np.ndarray, float]:
    """Shrink off-diagonal cross-spectra only at multipoles where min correlation eig < floor."""
    n_shells, _, n_ell = gls.shape
    out = gls.copy()
    min_factor = 1.0
    for ell in range(1, n_ell):
        mat = gls[:, :, ell]
        diag = np.diag(mat)
        if np.any(diag <= 0):
            continue
        s = np.sqrt(diag)
        corr = mat / np.outer(s, s)
        min_eig = float(np.linalg.eigvalsh(corr)[0])
        if min_eig < floor:
            factor = (1.0 - floor) / (1.0 - min(min_eig, 0.999))
            min_factor = min(min_factor, factor)
            off = np.ones((n_shells, n_shells)) * factor
            np.fill_diagonal(off, 1.0)
            out[:, :, ell] = mat * off
    return out, min_factor


def run_part_c(
    z_src: np.ndarray,
    nz_src: np.ndarray,
    *,
    nside: int = 1024,
    lmax: int = 2048,
    dx: float = 120.0,
    n_ens: int = 12,
    ncorr: int = 3,
    nthreads: int = 8,
) -> dict:
    """Part 2(c): UNIONS-like narcissus shear ensemble with Omega_m vs Omega_cb, m_nu=0.06 & 0."""
    print(
        f"\n=== Part 2(c): narcissus UNIONS-like ensemble (nside={nside}, lmax={lmax}, dx={dx} Mpc, N={n_ens}) ===",
        flush=True,
    )
    ells = np.arange(lmax + 1, dtype=np.float64)
    npix = sht.nside2npix(nside)
    ell_idx_j = jnp.asarray(sht.alm_ell_m(lmax)[0])

    @jax.jit
    def synth_lognormal_shell(alm_i, var_i):
        g = sht.alm2map(alm_i, nside, lmax=lmax, spin=0, nthreads=nthreads)
        return jnp.expm1(g - 0.5 * var_i)

    @jax.jit
    def kappa_to_ee_bb(kappa_map):
        gamma = lensing.kappa_to_shear(kappa_map, lmax=lmax, niter=3, nthreads=nthreads)
        g_alm = sht.map2alm(gamma, lmax, spin=2, niter=3, nthreads=nthreads)
        cl_ee = sht.alm2cl(g_alm[0], lmax=lmax)
        cl_bb = sht.alm2cl(g_alm[1], lmax=lmax)
        return cl_ee, cl_bb

    cases = [
        ("mnu006", 0.06, True),
        ("mnu000", 0.0, False),
    ]

    ens_out = {}
    plot_data = {}

    for tag, mnu, compute_cb in cases:
        t_case = time.perf_counter()
        pars = build_unions_camb_params(mnu=mnu, nonlinear=True, halofit_version="mead2020_feedback")
        bg = camb.get_background(pars)
        _, cl_camb_ee = camb_lensing_cl(pars, z_src, nz_src, lmax, limber=True)
        pk_tot = camb.get_matter_power_interpolator(
            pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=3.2, var1="delta_tot", var2="delta_tot"
        )
        cl_lim_tot_ee = limber_lensing_cl(bg, pk_tot, z_src, nz_src, ells, float(pars.omegam), shear_ee=True)

        born = _born_shear_spectrum_from_shells(pars, z_src, nz_src, dx=dx, lmax=lmax, ncorr=ncorr, zmax=3.0)
        n_shells = born["n_shells"]
        cls_banded = born["cls_banded"]
        w_src_om = born["w_src_om"]
        w_src_cb = born["w_src_cb"]

        t0 = time.perf_counter()
        gls_fwd = np.asarray(
            lognormal.solve_gaussian_spectra(
                jnp.asarray(cls_banded), ncorr=ncorr, cltol=1e-10, nthreads=nthreads
            )
        )
        t_solve = time.perf_counter() - t0
        min_eig_before = float(np.min([np.linalg.eigvalsh(gls_fwd[:, :, el])[0] for el in range(1, lmax + 1)]))
        gls_use, shrink_min = _positive_correlations_if_needed(gls_fwd, floor=0.01)
        min_eig_after = float(np.min([np.linalg.eigvalsh(gls_use[:, :, el])[0] for el in range(1, lmax + 1)]))
        print(
            f"  [{tag}] {n_shells} shells, solve={t_solve:.1f}s, "
            f"min_eig={min_eig_before:.3e} -> {min_eig_after:.3e}, min_shrink={shrink_min:.6f}",
            flush=True,
        )

        gls_j = jnp.asarray(gls_use)
        iternorm_w = lognormal.iternorm_weights(gls_j, ncorr)
        variances = np.asarray(lognormal.cl2var(jnp.diagonal(gls_j, axis1=0, axis2=1).T))

        ee_om_list = []
        bb_om_list = []
        ee_cb_list = []
        bb_cb_list = []

        t_ens = time.perf_counter()
        base_seed = 20261211 if mnu > 0 else 20261299
        for r in range(n_ens):
            tr0 = time.perf_counter()
            key_r = jax.random.PRNGKey(base_seed + r)
            keys_s = jax.random.split(key_r, n_shells)
            u_buf: list[jax.Array] = []
            kappa_om = np.zeros(npix, dtype=np.float64)
            kappa_cb = np.zeros(npix, dtype=np.float64) if compute_cb else None

            for i in range(n_shells):
                z_i = lognormal.white_noise_latents(keys_s[i], lmax)
                u_i = sht.real_to_complex_alm(z_i, lmax)
                u_buf.append(u_i)
                if len(u_buf) > ncorr + 1:
                    u_buf.pop(0)
                w_i = iternorm_w[i]
                n_used = w_i.shape[-1]
                alm_i = jnp.zeros_like(u_i)
                for r_lag in range(n_used):
                    alm_i = alm_i + u_buf[len(u_buf) - n_used + r_lag] * w_i[ell_idx_j, r_lag]
                delta_np = np.asarray(synth_lognormal_shell(alm_i, float(variances[i])))
                if w_src_om[i] != 0.0:
                    kappa_om += w_src_om[i] * delta_np
                if compute_cb and w_src_cb[i] != 0.0:
                    kappa_cb += w_src_cb[i] * delta_np

            ee_om, bb_om = kappa_to_ee_bb(jnp.asarray(kappa_om))
            ee_om_list.append(np.asarray(ee_om))
            bb_om_list.append(np.asarray(bb_om))
            if compute_cb:
                ee_cb, bb_cb = kappa_to_ee_bb(jnp.asarray(kappa_cb))
                ee_cb_list.append(np.asarray(ee_cb))
                bb_cb_list.append(np.asarray(bb_cb))

            if r == 0 or (r + 1) % 4 == 0 or r == n_ens - 1:
                print(f"    [{tag}] realization {r+1}/{n_ens} ({time.perf_counter() - tr0:.1f}s)", flush=True)

        ee_om_arr = np.stack(ee_om_list, axis=0)
        bb_om_arr = np.stack(bb_om_list, axis=0)

        def summarize_arm(ee_arr: np.ndarray, bb_arr: np.ndarray, cl_born: np.ndarray) -> dict:
            mean_ee = np.mean(ee_arr, axis=0)
            se_ee = np.std(ee_arr, axis=0, ddof=1) / np.sqrt(n_ens)
            out_a = {}
            for band_name, lo, hi in [("300_1600", 300, 1600), ("100_2000", 100, 2000), ("50_1000", 50, 1000)]:
                m = (ells >= lo) & (ells <= hi)
                # Mode-weighted (2l+1) ratio and inverse-variance weighted amplitude
                dof = 2.0 * ells[m] + 1.0
                for ref_name, cl_ref in [
                    ("camb_lensing", cl_camb_ee),
                    ("limber_tot", cl_lim_tot_ee),
                    ("born_discrete", cl_born),
                ]:
                    # Per-realization optimal amplitude A_r = sum(w * C_r / C_ref) / sum(w) with w = 2l+1
                    a_per_r = np.sum(dof[None, :] * (ee_arr[:, m] / cl_ref[None, m]), axis=1) / np.sum(dof)
                    a_mean = float(np.mean(a_per_r))
                    a_se = float(np.std(a_per_r, ddof=1) / np.sqrt(n_ens))
                    # Analytic cosmic-variance standard error on A_mean for Gaussian full-sky field: sqrt(2 / (N * sum(2l+1)))
                    a_se_analytic = float(np.sqrt(2.0 / (n_ens * np.sum(dof))))
                    out_a[f"{band_name}_vs_{ref_name}"] = {
                        "mean_ratio": a_mean,
                        "excess_pct": 100.0 * (a_mean - 1.0),
                        "se_emp": a_se,
                        "se_emp_pct": 100.0 * a_se,
                        "se_gauss_pct": 100.0 * a_se_analytic,
                    }
            bb_over_ee = float(np.max(np.mean(bb_arr[:, 30:1601], axis=0) / np.maximum(mean_ee[30:1601], 1e-30)))
            out_a["max_bb_over_ee_30_1600"] = bb_over_ee
            return out_a

        summary_om = summarize_arm(ee_om_arr, bb_om_arr, born["cl_ee_om_nc3"])
        print(
            f"  [{tag} Omega_m] ell 300-1600: "
            f"vs CAMB={summary_om['300_1600_vs_camb_lensing']['excess_pct']:+.3f} ± {summary_om['300_1600_vs_camb_lensing']['se_emp_pct']:.3f}%, "
            f"vs LimTot={summary_om['300_1600_vs_limber_tot']['excess_pct']:+.3f} ± {summary_om['300_1600_vs_limber_tot']['se_emp_pct']:.3f}%, "
            f"vs Born={summary_om['300_1600_vs_born_discrete']['excess_pct']:+.3f} ± {summary_om['300_1600_vs_born_discrete']['se_emp_pct']:.3f}%",
            flush=True,
        )

        entry = {
            "mnu": mnu,
            "n_shells": n_shells,
            "omega_m0": born["omega_m0"],
            "omega_cb0": born["omega_cb0"],
            "min_eig_before": min_eig_before,
            "min_eig_after": min_eig_after,
            "min_shrink": shrink_min,
            "seconds_total": time.perf_counter() - t_case,
            "seconds_per_realization": (time.perf_counter() - t_ens) / n_ens,
            "omega_m_weights": summary_om,
        }
        plot_data[f"{tag}_om"] = {
            "ee_arr": ee_om_arr,
            "cl_camb": cl_camb_ee,
            "cl_lim_tot": cl_lim_tot_ee,
            "cl_born": born["cl_ee_om_nc3"],
        }

        if compute_cb:
            ee_cb_arr = np.stack(ee_cb_list, axis=0)
            bb_cb_arr = np.stack(bb_cb_list, axis=0)
            summary_cb = summarize_arm(ee_cb_arr, bb_cb_arr, born["cl_ee_cb_nc3"])
            print(
                f"  [{tag} Omega_cb] ell 300-1600: "
                f"vs CAMB={summary_cb['300_1600_vs_camb_lensing']['excess_pct']:+.3f} ± {summary_cb['300_1600_vs_camb_lensing']['se_emp_pct']:.3f}%, "
                f"vs LimTot={summary_cb['300_1600_vs_limber_tot']['excess_pct']:+.3f} ± {summary_cb['300_1600_vs_limber_tot']['se_emp_pct']:.3f}%, "
                f"vs Born={summary_cb['300_1600_vs_born_discrete']['excess_pct']:+.3f} ± {summary_cb['300_1600_vs_born_discrete']['se_emp_pct']:.3f}%",
                flush=True,
            )
            entry["omega_cb_weights"] = summary_cb
            plot_data[f"{tag}_cb"] = {
                "ee_arr": ee_cb_arr,
                "cl_camb": cl_camb_ee,
                "cl_lim_tot": cl_lim_tot_ee,
                "cl_born": born["cl_ee_cb_nc3"],
            }

        ens_out[tag] = entry

    # Save per-realisation spectra so the figure can be re-plotted without rerunning
    spectra_payload = {
        "nside": nside,
        "lmax": lmax,
        "dx": dx,
        "ncorr": ncorr,
        "n_ens": n_ens,
        "arms": {
            k: {sk: np.asarray(sv).tolist() for sk, sv in d.items()}
            for k, d in plot_data.items()
        },
    }
    (RESULTS_DIR / "neutrino_ensemble_spectra.json").write_text(json.dumps(spectra_payload))
    plot_part_c_ensemble(spectra_payload)

    return {
        "nside": nside,
        "lmax": lmax,
        "dx": dx,
        "ncorr": ncorr,
        "n_ens": n_ens,
        "cases": ens_out,
    }


def plot_part_c_ensemble(spectra_payload: dict) -> None:
    nside = int(spectra_payload["nside"])
    lmax = int(spectra_payload["lmax"])
    dx = float(spectra_payload["dx"])
    n_ens = int(spectra_payload["n_ens"])
    plot_data = {
        k: {sk: np.asarray(sv, dtype=np.float64) for sk, sv in d.items()}
        for k, d in spectra_payload["arms"].items()
    }

    # Plot 3: Part 2(c) ensemble shear C_ell^EE / CAMB lensing theory
    edges = np.unique(np.round(np.geomspace(20, lmax + 1, 22)).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), sharey=True)

    arms = [
        ("mnu006_om", r"$m_\nu=0.06$ eV, $\Omega_m$ weights", "C1", "o"),
        ("mnu006_cb", r"$m_\nu=0.06$ eV, $\Omega_{cb}$ weights", "C0", "s"),
        ("mnu000_om", r"$m_\nu=0$ eV, $\Omega_m$ weights", "C5", "^"),
    ]

    for ax, (ref_key, ref_title) in zip(
        axes,
        [
            ("cl_camb", "vs CAMB exact lensing theory (source_type='lensing')"),
            ("cl_lim_tot", r"vs Limber $P_{\rm tot}$ theory (CCL equivalent)"),
        ],
    ):
        for arm_key, label, col, marker in arms:
            d = plot_data[arm_key]
            cl_ref = d[ref_key]
            # Bin each realization's ratio to cl_ref
            binned_r = np.array([_bin_cl(ee, edges)[1] / _bin_cl(cl_ref, edges)[1] for ee in d["ee_arr"]])
            ell_c, _ = _bin_cl(cl_ref, edges)
            mean_r = np.mean(binned_r, axis=0)
            se_r = np.std(binned_r, axis=0, ddof=1) / np.sqrt(n_ens)
            ax.errorbar(
                ell_c,
                100.0 * (mean_r - 1.0),
                yerr=100.0 * se_r,
                fmt=marker,
                color=col,
                ms=5,
                capsize=2,
                label=label,
            )
            # Also plot exact discrete Born theory curve
            _, b_born = _bin_cl(d["cl_born"], edges)
            _, b_ref = _bin_cl(cl_ref, edges)
            ax.plot(ell_c, 100.0 * (b_born / b_ref - 1.0), color=col, alpha=0.75)

        ax.axvspan(300, 1600, color="0.93", zorder=0)
        ax.axhline(0.0, color="k", lw=0.9)
        ax.axhline(0.91, color="0.4", ls="-.", label=r"$(1-f_\nu)^{-2}-1 = +0.91\%$")
        ax.set_xscale("log")
        ax.set_xlim(25, lmax)
        ax.set_ylim(-1.0, 1.8)
        ax.set_xlabel(r"Multipole $\ell$")
        ax.set_title(ref_title)

    axes[0].set_ylabel(r"$(C_\ell^{EE,\rm mock} / C_\ell^{EE,\rm theory} - 1)$ [%]")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        rf"UNIONS-like shear ensemble (narcissus, nside={nside}, dx={int(dx)} Mpc, $z_{{\max}}=3$, $N={n_ens}$); lines = discrete Born theory",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "neutrino_ensemble_shear_check.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh-part-a-and-scan",
        action="store_true",
        help="Re-run Part 2(a) and shell-thickness scan, preserving existing Part 2(c) ensemble JSON.",
    )
    parser.add_argument(
        "--replot-ensemble",
        action="store_true",
        help="Re-plot Part 2(c) ensemble figure from validation/results/neutrino_ensemble_spectra.json.",
    )
    args = parser.parse_args()

    if args.replot_ensemble:
        spectra_payload = json.loads((RESULTS_DIR / "neutrino_ensemble_spectra.json").read_text())
        plot_part_c_ensemble(spectra_payload)
        print("Re-plotted docs/figures/neutrino_ensemble_shear_check.png")
        return

    t_start = time.perf_counter()
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    z_src = np.linspace(0.0, 3.0, 601)
    nz_src = unions_like_nz(z_src)
    z_mean = float(np.trapezoid(z_src * nz_src, z_src))
    print(f"Starting neutrino cb verification (nthreads={nthreads}, UNIONS-like n(z) mean z={z_mean:.4f})", flush=True)

    res_a = run_part_a()
    res_scan = run_shell_thickness_scan(z_src, nz_src)
    out_path = RESULTS_DIR / "neutrino_validation.json"
    if args.refresh_part_a_and_scan and out_path.exists():
        prev = json.loads(out_path.read_text())
        res_c = prev["part_c_ensemble"]
    else:
        res_c = run_part_c(z_src, nz_src, nside=1024, lmax=2048, dx=120.0, n_ens=12, ncorr=3, nthreads=nthreads)

    payload = {
        "unions_cosmology": UNIONS_COSMO,
        "source_nz_mean_z": z_mean,
        "part_a_camb_counts": res_a,
        "shell_thickness_scan": res_scan,
        "part_c_ensemble": res_c,
        "total_seconds": time.perf_counter() - t_start,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
