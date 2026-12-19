"""Comprehensive validation of CMB lensing convergence plane, tail, and observation model.

Produces JSON metrics (`validation/results/cmb_validation.json`) and plots under `docs/figures/`:
  1. `tail_fraction_vs_zmax.png`:
       - Fraction of kappa_CMB power in the z > z_max tail across z_max in [1, 20]
       - Audit of 56-shell (dx=150 Mpc, z_max=6) closure: raw CAMB counts vs delta_tot,
         hard split at z_outer vs residual kernel vs power-matched tail_power_spectrum,
         and ncorr=3 vs hybrid ncorr_full_below_ell=50.
  2. `ensemble_cmb_spectra_nside512.png` and `ensemble_cmb_spectra_nside1024.png`:
       - 56-shell z_max=6 ensemble validation (delta_tot, ncorr=3, ncorr_full_below_ell=50,
         power-matched residual tail via stream_born_lensing) of kappa_CMB auto
         (shells-only, shells+tail, observed with response/filter/N_ell),
         kappa_CMB x shell-delta, kappa_CMB x source-kappa (3 tomographic bins),
         and explicit zero-cross null check for the Gaussian tail across ell in [10, lmax].
  3. `cmb_x_gal_gradients.png`:
       - End-to-end JAX gradients of a masked kappa_CMB_obs x galaxy bandpower using
         delta_tot, ncorr_full_below_ell=50, and power-matched tail default w.r.t.
         amplitude, response amplitude, matter latents, tail latents, and noise latents
         checked against central finite differences at nside=256, lmax=512.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import camb
import glass
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib
from cosmology.compat.camb import Cosmology

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import cmb, lensing, lognormal, sht
from narcissus.fields.cmb import observe_cmb
from narcissus.fields.lensing import born_lensing

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

Z_CMB = 1090.0


def build_camb_params(lmax: int) -> camb.CAMBparams:
    """Planck-like flat LCDM cosmology matching dr1_cmbx fiducial conventions."""
    pars = camb.set_params(
        H0=67.66,
        ombh2=0.02242,
        omch2=0.11933,
        mnu=0.06,
        num_massive_neutrinos=1,
        omk=0.0,
        ns=0.9665,
        As=2.105e-9,
        tau=0.0561,
        halofit_version="mead2020",
    )
    pars.set_for_lmax(lmax, lens_potential_accuracy=1)
    return pars


def build_source_bins(z_grid: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Three smooth Euclid-like tomographic weak-lensing source n(z) bins on z <= 3.5."""
    specs = [
        ("Bin 0 (z~0.45)", 0.45, 0.14),
        ("Bin 1 (z~0.95)", 0.95, 0.20),
        ("Bin 2 (z~1.65)", 1.65, 0.30),
    ]
    out = []
    for label, z0, sig in specs:
        nz = np.exp(-0.5 * ((z_grid - z0) / sig) ** 2) * (z_grid**1.2)
        nz = np.where((z_grid > 0.02) & (z_grid < 3.5), nz, 0.0)
        nz = nz / np.trapezoid(nz, z_grid)
        out.append((label, z_grid, nz))
    return out


def compute_camb_limber_cmb_cl(
    bg: camb.CAMBdata,
    pk_interp,
    ells: np.ndarray,
    z_min: float,
    z_max: float = Z_CMB,
    *,
    n_chi: int = 800,
    custom_kernel_fn=None,
) -> np.ndarray:
    """Limber integral for CMB lensing C_ell over [z_min, z_max] using CAMB's P(k, z)."""
    chi_cmb = float(bg.comoving_radial_distance(Z_CMB))
    chi_lo = float(bg.comoving_radial_distance(z_min))
    chi_hi = float(bg.comoving_radial_distance(z_max))
    if chi_hi <= chi_lo:
        return np.zeros(len(ells), dtype=np.float64)

    chi_grid = np.linspace(chi_lo, chi_hi, n_chi)
    if chi_grid[0] == 0.0:
        chi_grid[0] = 1e-3 * (chi_grid[1] - chi_grid[0])
    z_grid = np.asarray(bg.redshift_at_comoving_radial_distance(chi_grid), dtype=np.float64)

    h0_c = float(bg.Params.H0) / 299792.458  # Mpc^-1
    omega_m0 = float(bg.Params.omegam)
    w_cmb = 1.5 * omega_m0 * (h0_c**2) * (1.0 + z_grid) * chi_grid * (chi_cmb - chi_grid) / chi_cmb
    if custom_kernel_fn is not None:
        w_cmb = custom_kernel_fn(z_grid, chi_grid, w_cmb)

    cl = np.zeros(len(ells), dtype=np.float64)
    k_max_pk = float(pk_interp.kmax)
    k_min_pk = float(pk_interp.kmin)
    pref = np.zeros(len(ells), dtype=np.float64)
    m_l = ells >= 2
    el_m = ells[m_l].astype(np.float64)
    pref[m_l] = (el_m + 2.0) * (el_m + 1.0) * el_m * (el_m - 1.0) / ((el_m + 0.5) ** 4)

    w2_over_chi2 = (w_cmb**2) / (chi_grid**2)
    for idx in np.where(m_l)[0]:
        ell_val = float(ells[idx])
        k_vals = (ell_val + 0.5) / chi_grid
        valid = (k_vals >= k_min_pk) & (k_vals <= k_max_pk)
        pk_vals = np.zeros_like(k_vals)
        if np.any(valid):
            pk_vals[valid] = pk_interp.P(z_grid[valid], k_vals[valid], grid=False)
        integrand = w2_over_chi2 * pk_vals
        cl[idx] = pref[idx] * np.trapezoid(integrand, chi_grid)
    return cl


def _apply_hybrid_mask(cls_full: np.ndarray, ncorr: int, ncorr_full_below_ell: int) -> np.ndarray:
    n_shells, _, nl = cls_full.shape
    idx = np.arange(n_shells)
    keep = (np.abs(idx[:, None] - idx[None, :]) <= ncorr)[:, :, None] | (
        np.arange(nl) < ncorr_full_below_ell
    )[None, None, :]
    return np.where(keep, cls_full, 0.0)


def compute_camb_shells_and_theory(
    lmax: int,
    zmax: float = 6.0,
    dx: float = 150.0,
    ncorr: int = 3,
    ncorr_full_below_ell: int = 50,
):
    """Compute 56-shell delta_tot matter C_ells, full CMB kappa auto, and exact CAMB cross-spectra."""
    pars = build_camb_params(lmax)
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, zmax, dx=dx)
    shells = glass.linear_windows(zb)
    n_shells = len(shells)

    z_src_grid = np.linspace(0.0, 3.6, 500)
    src_bins = build_source_bins(z_src_grid)
    n_bins = len(src_bins)

    # Build delta_tot / delta_cdm transfer ratio matching lensing.camb_matter_shell_cls(..., target="delta_tot")
    z_max_shells = max(float(np.max(w.za)) for w in shells)
    pk_tot = camb.get_matter_power_interpolator(
        pars,
        nonlinear=True,
        hubble_units=False,
        k_hunit=False,
        kmax=20.0,
        zmax=z_max_shells + 0.1,
        var1="delta_tot",
        var2="delta_tot",
    )
    pk_cdm = camb.get_matter_power_interpolator(
        pars,
        nonlinear=True,
        hubble_units=False,
        k_hunit=False,
        kmax=20.0,
        zmax=z_max_shells + 0.1,
        var1="delta_cdm",
        var2="delta_cdm",
    )
    k_lo = max(float(pk_tot.kmin), float(pk_cdm.kmin), 1e-5)
    k_hi = min(float(pk_tot.kmax), float(pk_cdm.kmax), 20.0)
    k_eval = np.geomspace(k_lo, k_hi, 200)
    k_bias = np.concatenate([[1e-6], k_eval, [1e4]])

    # Single CAMB call with all 56 delta_tot matter shells + 3 source lensing bins + CMB lensing potential P
    pars_src = pars.copy()
    pars_src.WantTransfer = False
    pars_src.WantCls = True
    pars_src.Want_CMB = False
    pars_src.Want_CMB_lensing = True
    pars_src.min_l = 1
    pars_src.set_for_lmax(lmax, lens_potential_accuracy=1)
    pars_src.SourceTerms.limber_windows = True
    pars_src.SourceTerms.limber_phi_lmin = 100
    pars_src.SourceTerms.counts_density = True
    pars_src.SourceTerms.counts_redshift = False
    pars_src.SourceTerms.counts_lensing = False
    pars_src.SourceTerms.counts_velocity = False
    pars_src.SourceTerms.counts_radial = False
    pars_src.SourceTerms.counts_timedelay = False
    pars_src.SourceTerms.counts_ISW = False
    pars_src.SourceTerms.counts_potential = False
    pars_src.SourceTerms.counts_evolve = False

    windows = []
    for w in shells:
        p_t = pk_tot.P(w.za, k_eval, grid=True).T
        p_c = pk_cdm.P(w.za, k_eval, grid=True).T
        ratio = np.sqrt(np.maximum(p_t, 0.0) / np.maximum(p_c, 1e-300))
        bkz = np.ascontiguousarray(np.vstack([ratio[:1, :], ratio, ratio[-1:, :]]), dtype=np.float64)
        windows.append(
            camb.sources.SplinedSourceWindow(
                z=w.za, W=w.wa, k_bias=k_bias, bias_kz=bkz, source_type="counts"
            )
        )
    for _, zs, nzs in src_bins:
        windows.append(camb.sources.SplinedSourceWindow(z=zs, W=nzs, source_type="lensing"))
    pars_src.SourceWindows = windows

    res = camb.get_results(pars_src)
    d = res.get_source_cls_dict(lmax=lmax, raw_cl=True)

    ell = np.arange(lmax + 1, dtype=np.float64)
    phi_to_kappa = 0.5 * ell * (ell + 1.0)

    # Full total-matter shell C_ell matrix (S, S, lmax+1), pure banded, and hybrid
    cls_full = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(i + 1):
            cl_ij = np.asarray(d[f"W{i + 1}xW{j + 1}"], dtype=np.float64)[: lmax + 1]
            cls_full[i, j] = cl_ij
            cls_full[j, i] = cl_ij

    cls_banded = _apply_hybrid_mask(cls_full, ncorr, 0)
    cls_hybrid = _apply_hybrid_mask(cls_full, ncorr, ncorr_full_below_ell)

    # Raw CAMB counts (delta_cdm) for closure comparison
    cls_cdm_full = lensing.camb_matter_shell_cls(
        pars, lmax, shells, target="delta_cdm", limber=True, limber_lmin=100
    )

    # Exact CAMB CMB lensing auto, CMB x shell-delta_tot, CMB x source-kappa, and source-kappa auto
    cl_kk_camb_full = (phi_to_kappa**2) * np.asarray(d["PxP"], dtype=np.float64)[: lmax + 1]
    cl_k_delta_camb = np.stack(
        [phi_to_kappa * np.asarray(d[f"PxW{i + 1}"], dtype=np.float64)[: lmax + 1] for i in range(n_shells)],
        axis=0,
    )
    cl_k_src_camb = np.stack(
        [
            phi_to_kappa * np.asarray(d[f"PxW{n_shells + b + 1}"], dtype=np.float64)[: lmax + 1]
            for b in range(n_bins)
        ],
        axis=0,
    )
    cl_src_auto_camb = np.stack(
        [
            np.asarray(d[f"W{n_shells + b + 1}xW{n_shells + b + 1}"], dtype=np.float64)[: lmax + 1]
            for b in range(n_bins)
        ],
        axis=0,
    )

    # Shell geometry & Born weights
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
    chi_cmb = float(cosmo.transverse_comoving_distance(Z_CMB) / cosmo.hubble_distance)
    omega_m0 = float(cosmo.Omega_m0)

    w_cmb = np.asarray(
        lensing.born_cmb_weights(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            chi_cmb,
            omega_m0,
        )
    )
    w_cmb_point = np.asarray(
        lensing.born_cmb_weights(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            chi_cmb,
            omega_m0,
            quadrature=False,
        )
    )
    chi_src_grid = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_src_grid],
        dtype=np.float64,
    )
    dz_w = np.gradient(z_src_grid)
    nz_cont_weights = np.stack([nzs * dz_w for _, _, nzs in src_bins], axis=0)
    nz_cont_weights = nz_cont_weights / np.sum(nz_cont_weights, axis=-1, keepdims=True)
    w_src_eff = np.asarray(
        lensing.born_source_weights(
            jnp.asarray(nz_cont_weights),
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            omega_m0,
            chi_sources=jnp.asarray(chi_src_grid),
        )
    )
    nz_part = np.stack(
        [np.asarray(glass.partition(zs, nzs, shells), dtype=np.float64) for _, zs, nzs in src_bins],
        axis=0,
    )
    nz_part = nz_part / np.sum(nz_part, axis=-1, keepdims=True)
    w_src_point = np.asarray(
        lensing.born_source_weights(
            jnp.asarray(nz_part),
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            omega_m0,
            quadrature=False,
        )
    )

    return {
        "pars": pars,
        "bg": bg,
        "cosmo": cosmo,
        "zb": np.asarray(zb, dtype=np.float64),
        "shells": shells,
        "src_bins": src_bins,
        "chi_src_grid": chi_src_grid,
        "nz_weights": nz_cont_weights,
        "z_eff": z_eff,
        "w_lens": w_lens,
        "chi": chi,
        "h_over_h0": h_over_h0,
        "chi_cmb": chi_cmb,
        "omega_m0": omega_m0,
        "w_cmb": w_cmb,
        "w_cmb_point": w_cmb_point,
        "w_src_eff": w_src_eff,
        "w_src_point": w_src_point,
        "cls_full": cls_full,
        "cls_banded": cls_banded,
        "cls_hybrid": cls_hybrid,
        "cls_cdm_full": cls_cdm_full,
        "cl_kk_camb_full": cl_kk_camb_full,
        "cl_k_delta_camb": cl_k_delta_camb,
        "cl_k_src_camb": cl_k_src_camb,
        "cl_src_auto_camb": cl_src_auto_camb,
        "ncorr": ncorr,
        "ncorr_full_below_ell": ncorr_full_below_ell,
        "lmax": lmax,
    }


def bin_cl(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl))
    centers, vals = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        if np.any(m):
            w = 2 * ell[m] + 1
            centers.append(np.sum(w * ell[m]) / np.sum(w))
            vals.append(np.sum(w * cl[m]) / np.sum(w))
    return np.array(centers), np.array(vals)


def _weighted_band_ratio(ens_arr: np.ndarray, theory_arr: np.ndarray, lmin: int, lmax: int) -> dict:
    """Compute (2*ell + 1)-weighted ratio over [lmin, lmax] across ensemble realizations."""
    ell = np.arange(len(theory_arr), dtype=np.float64)
    m = (ell >= lmin) & (ell <= lmax)
    w = 2.0 * ell[m] + 1.0
    th_sum = float(np.sum(w * theory_arr[m]))
    ens_sums = np.sum(w[None, :] * ens_arr[:, m], axis=-1)
    ratios = ens_sums / th_sum
    mean_r = float(np.mean(ratios))
    se_r = float(np.std(ratios, ddof=1) / np.sqrt(len(ratios)))
    return {
        "lmin": lmin,
        "lmax": lmax,
        "mean_ratio": mean_r,
        "se_ratio": se_r,
        "z_score": (mean_r - 1.0) / se_r if se_r > 0 else 0.0,
    }


def run_tail_fraction_and_dr1_audit(setup: dict) -> dict:
    """Measure f_tail(ell, z_max) and audit 56-shell delta_tot + hybrid ncorr closure."""
    lmax = setup["lmax"]
    ncorr = setup["ncorr"]
    l_switch = setup["ncorr_full_below_ell"]
    ells = np.arange(lmax + 1, dtype=np.float64)
    pars = setup["pars"].copy()
    bg = setup["bg"]
    pk = camb.get_matter_power_interpolator(
        pars,
        nonlinear=True,
        hubble_units=False,
        k_hunit=False,
        kmax=20.0,
        zmax=1100.0,
        var1="delta_tot",
        var2="delta_tot",
    )

    cl_limber_full = compute_camb_limber_cmb_cl(bg, pk, ells, 0.0, Z_CMB, n_chi=1200)
    cl_camb_full = setup["cl_kk_camb_full"]

    m_mid = (ells >= 50) & (ells <= lmax)
    limber_vs_camb_rel = np.abs(cl_limber_full[m_mid] / cl_camb_full[m_mid] - 1.0)

    zmax_values = [1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0]
    tail_fracs = {}
    for zm in zmax_values:
        cl_tail_zm = compute_camb_limber_cmb_cl(bg, pk, ells, zm, Z_CMB, n_chi=900)
        frac = np.zeros_like(ells)
        frac[2:] = cl_tail_zm[2:] / cl_limber_full[2:]
        tail_fracs[zm] = frac

    w_cmb = setup["w_cmb"]
    cls_cdm_nc3 = _apply_hybrid_mask(setup["cls_cdm_full"], ncorr, 0)
    cl_shells_cdm_nc3 = np.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_cdm_nc3)
    cl_shells_tot_full = np.einsum("i,j,ijl->l", w_cmb, w_cmb, setup["cls_full"])
    cl_shells_tot_nc3 = np.einsum("i,j,ijl->l", w_cmb, w_cmb, setup["cls_banded"])
    cl_shells_tot_hyb = np.einsum("i,j,ijl->l", w_cmb, w_cmb, setup["cls_hybrid"])

    z_boundary_outer = float(setup["zb"][-1])
    z_last_peak = float(setup["z_eff"][-1])
    chi_peak = float(bg.comoving_radial_distance(z_last_peak))
    chi_outer = float(bg.comoving_radial_distance(z_boundary_outer))

    cl_tail_hard_split = compute_camb_limber_cmb_cl(bg, pk, ells, z_boundary_outer, Z_CMB, n_chi=900)

    def residual_tail_kernel(z_grid, chi_grid, w_cmb_grid):
        taper = np.where(
            z_grid < z_boundary_outer,
            np.clip((z_boundary_outer - z_grid) / (z_boundary_outer - z_last_peak), 0.0, 1.0),
            0.0,
        )
        return w_cmb_grid * (1.0 - taper)

    cl_tail_resid_kernel = compute_camb_limber_cmb_cl(
        bg, pk, ells, z_last_peak, Z_CMB, n_chi=900, custom_kernel_fn=residual_tail_kernel
    )

    cl_tail_matched_nc3 = np.asarray(
        cmb.tail_power_spectrum(
            jnp.asarray(cl_camb_full),
            jnp.asarray(setup["cls_full"]),
            jnp.asarray(w_cmb),
            ncorr=ncorr,
            ncorr_full_below_ell=0,
        )
    )
    cl_tail_matched_hyb = np.asarray(
        cmb.tail_power_spectrum(
            jnp.asarray(cl_camb_full),
            jnp.asarray(setup["cls_full"]),
            jnp.asarray(w_cmb),
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
        )
    )

    f_nu = float(bg.get_Omega("nu", 0.0) / setup["omega_m0"])

    # Plot 2-panel diagnostic figure
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1))

    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(zmax_values)))
    ell_plot = ells[10:]
    for zm, col in zip(zmax_values, colors):
        lw = 2.4 if zm in (3.0, 6.0) else 1.5
        tag = f"$z_{{\\max}} = {zm:g}$" + (" (dr1_cmbx)" if zm == 6.0 else (" (v1)" if zm == 3.0 else ""))
        ax.plot(ell_plot, 100.0 * tail_fracs[zm][10:], lw=lw, color=col, label=tag)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Tail power fraction $C_\ell^{\rm tail} / C_\ell^{\kappa\kappa,\rm full}$ [%]")
    ax.set_title(r"Fraction of $\kappa_{\rm CMB}$ power from $z > z_{\max}$ (CAMB, $z_* = 1090$)")
    ax.set_ylim(0, 82)
    ax.legend(ncol=2, loc="upper right")

    ax = axes[1]
    m_p = ells >= 10
    ep = ells[m_p]
    r_cdm_hard_nc3 = (cl_shells_cdm_nc3[m_p] + cl_tail_hard_split[m_p]) / cl_camb_full[m_p]
    r_tot_hard_hyb = (cl_shells_tot_hyb[m_p] + cl_tail_hard_split[m_p]) / cl_camb_full[m_p]
    r_tot_resid_hyb = (cl_shells_tot_hyb[m_p] + cl_tail_resid_kernel[m_p]) / cl_camb_full[m_p]
    r_tot_matched_nc3 = (cl_shells_tot_nc3[m_p] + cl_tail_matched_nc3[m_p]) / cl_camb_full[m_p]
    r_tot_matched_hyb = (cl_shells_tot_hyb[m_p] + cl_tail_matched_hyb[m_p]) / cl_camb_full[m_p]

    ax.plot(ep, r_cdm_hard_nc3, color="C3", label=r"Raw counts ($\delta_{\rm cdm}$), $n_{\rm corr}=3$ + hard split")
    ax.plot(ep, r_tot_hard_hyb, ls="-.", color="C5", label=r"$\delta_{\rm tot}$, hybrid $\ell<50$ + hard split (half-shell gap)")
    ax.plot(ep, r_tot_resid_hyb, color="C2", label=r"$\delta_{\rm tot}$, hybrid $\ell<50$ + residual kernel ($z > z_N$)")
    ax.plot(ep, r_tot_matched_nc3, ls="--", color="C1", label=r"$\delta_{\rm tot}$, $n_{\rm corr}=3$ + power-matched tail ($\ell \leq 17$ overshoot)")
    ax.plot(ep, r_tot_matched_hyb, color="C0", label=r"$\delta_{\rm tot}$, hybrid $\ell<50$ + power-matched tail (default)")
    ax.axhline(1.0, color="k")
    ax.axhspan(0.998, 1.002, color="gray", alpha=0.22, label=r"$\pm 0.2\%$ band")
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa,\rm model} / C_\ell^{\kappa\kappa,\rm CAMB}$")
    ax.set_title(f"56-shell ($\\Delta\\chi=150$ Mpc, $z_{{\\max}}={z_boundary_outer:.2f}$) closure audit")
    ax.set_ylim(0.97, 1.07)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "tail_fraction_vs_zmax.png")
    plt.close(fig)

    def _at_ells(arr):
        return {str(el): float(arr[el]) for el in [10, 12, 15, 20, 30, 50, 100, 300, 1000, min(2000, lmax)]}

    denom = np.maximum(cl_camb_full, 1e-30)
    return {
        "z_boundary_outer": z_boundary_outer,
        "z_last_peak": z_last_peak,
        "chi_peak_mpc": chi_peak,
        "chi_outer_mpc": chi_outer,
        "f_nu": f_nu,
        "limber_vs_camb_max_rel_err_l50_lmax": float(np.max(limber_vs_camb_rel)),
        "limber_vs_camb_med_rel_err_l50_lmax": float(np.median(limber_vs_camb_rel)),
        "tail_fraction_by_zmax": {
            f"zmax_{zm:g}": _at_ells(tail_fracs[zm]) for zm in zmax_values
        },
        "shells_only_ratio_cdm_nc3": _at_ells(cl_shells_cdm_nc3 / denom),
        "shells_only_ratio_tot_nc3": _at_ells(cl_shells_tot_nc3 / denom),
        "shells_only_ratio_tot_hyb": _at_ells(cl_shells_tot_hyb / denom),
        "shells_only_ratio_tot_allpairs": _at_ells(cl_shells_tot_full / denom),
        "hard_split_cdm_nc3_ratio": _at_ells((cl_shells_cdm_nc3 + cl_tail_hard_split) / denom),
        "hard_split_tot_hyb_ratio": _at_ells((cl_shells_tot_hyb + cl_tail_hard_split) / denom),
        "resid_kernel_tot_hyb_ratio": _at_ells((cl_shells_tot_hyb + cl_tail_resid_kernel) / denom),
        "matched_tot_nc3_ratio": _at_ells((cl_shells_tot_nc3 + cl_tail_matched_nc3) / denom),
        "matched_tot_hyb_ratio": _at_ells((cl_shells_tot_hyb + cl_tail_matched_hyb) / denom),
        "analytic_ks_vs_camb": {
            setup["src_bins"][b][0]: _at_ells(
                np.einsum("i,j,ijl->l", w_cmb, setup["w_src_eff"][b], setup["cls_hybrid"])
                / np.maximum(setup["cl_k_src_camb"][b], 1e-30)
            )
            for b in range(len(setup["src_bins"]))
        },
        "analytic_ks_vs_camb_point": {
            setup["src_bins"][b][0]: _at_ells(
                np.einsum("i,j,ijl->l", setup["w_cmb_point"], setup["w_src_point"][b], setup["cls_hybrid"])
                / np.maximum(setup["cl_k_src_camb"][b], 1e-30)
            )
            for b in range(len(setup["src_bins"]))
        },
        "cl_tail_matched_hyb": cl_tail_matched_hyb,
    }


def run_ensemble_validation(
    setup: dict,
    nside: int,
    lmax: int,
    n_ens: int,
    nthreads: int,
) -> dict:
    """Validate kappa_CMB auto, kappa_CMB x delta_i, kappa_CMB x kappa_src, and observe_cmb."""
    n_shells = len(setup["shells"])
    n_bins = len(setup["src_bins"])
    ncorr = setup["ncorr"]
    l_switch = setup["ncorr_full_below_ell"]
    cls_full = setup["cls_full"][:, :, : lmax + 1]
    cls_hybrid = setup["cls_hybrid"][:, :, : lmax + 1]
    cl_kk_full = setup["cl_kk_camb_full"][: lmax + 1]
    w_cmb = setup["w_cmb"]
    w_src_eff = setup["w_src_eff"]

    t0 = time.perf_counter()
    gls_fwd = np.asarray(
        lognormal.solve_gaussian_spectra(
            jnp.asarray(cls_full),
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
            cltol=1e-10,
            nthreads=nthreads,
        )
    )
    t_solve = time.perf_counter() - t0
    min_eig_low = float(
        np.min([np.linalg.eigvalsh(gls_fwd[:, :, ell])[0] for ell in range(1, min(l_switch, lmax + 1))])
    )
    min_eig_hi = float(
        np.min([np.linalg.eigvalsh(gls_fwd[:, :, ell])[0] for ell in range(l_switch, lmax + 1)])
    )
    iternorm_w = lognormal.iternorm_weights(jnp.asarray(gls_fwd[:, :, l_switch:]), ncorr)
    min_s_diag = float(min(np.min(np.asarray(w)[:, -1]) for w in iternorm_w))

    # Realistic SPT/ACT-like CMB observation model: smooth R_ell, top-hat filter, and N_ell
    ell = np.arange(lmax + 1, dtype=np.float64)
    resp_ell = np.where(ell >= 2, 0.994 - 0.015 * (ell / lmax), 0.0)
    filt_lo, filt_hi = 30, int(0.85 * lmax)
    filt_ell = ((ell >= filt_lo) & (ell <= filt_hi)).astype(np.float64)
    noise_cl = np.where(ell >= 2, 1.8e-8 * (1.0 + (ell / 350.0) ** 2.2), 0.0)

    target_zs = [0.35, 1.0, 2.5, 5.0]
    probe_shells = [int(np.argmin(np.abs(setup["z_eff"] - tz))) for tz in target_zs]

    # Exact discrete Born theory (delta_tot, hybrid ncorr) and power-matched tail
    cl_tail_use = np.asarray(
        cmb.tail_power_spectrum(
            jnp.asarray(cl_kk_full),
            jnp.asarray(cls_full),
            jnp.asarray(w_cmb),
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
        )
    )
    cl_kk_born_shells = np.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_hybrid)
    cl_kk_born_total = cl_kk_born_shells + cl_tail_use
    cl_kk_obs_theory = (filt_ell**2) * ((resp_ell**2) * cl_kk_born_total + noise_cl)
    cl_kd_born = np.stack(
        [np.einsum("i,il->l", w_cmb, cls_hybrid[:, s, :]) for s in probe_shells], axis=0
    )
    cl_ks_born = np.stack(
        [np.einsum("i,j,ijl->l", w_cmb, w_src_eff[b], cls_hybrid) for b in range(n_bins)], axis=0
    )
    cl_kd_obs_theory = (filt_ell * resp_ell)[None, :] * cl_kd_born

    gls_j = jnp.asarray(gls_fwd)
    cls_full_j = jnp.asarray(cls_full)
    cl_kk_full_j = jnp.asarray(cl_kk_full)
    variances_j = lognormal.cl2var(jnp.diagonal(gls_j, axis1=0, axis2=1).T)
    z_eff_j = jnp.asarray(setup["z_eff"])
    w_lens_j = jnp.asarray(setup["w_lens"])
    chi_j = jnp.asarray(setup["chi"])
    h_over_h0_j = jnp.asarray(setup["h_over_h0"])
    chi_src_grid_j = jnp.asarray(setup["chi_src_grid"])
    nz_weights_j = jnp.asarray(setup["nz_weights"])
    chi_cmb = setup["chi_cmb"]
    omega_m0 = setup["omega_m0"]
    resp_j = jnp.asarray(resp_ell)
    filt_j = jnp.asarray(filt_ell)
    noise_j = jnp.asarray(noise_cl)

    w_pix = sht.load_pixel_weights(nside) if sht.has_pixel_weights(nside) else None
    niter_ana = 1 if w_pix is not None else 3

    @jax.jit
    def run_one_realization(k_matter, k_tail, k_noise):
        latents = lognormal.white_noise_latents(k_matter, lmax, shape=(n_shells,))
        alms = lognormal.correlate_latents(
            gls_j,
            latents,
            lmax=lmax,
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
        )
        # Checkpointed streaming Born projection (shells-only CMB + 3 source bins)
        res_shells = lensing.stream_born_lensing(
            alms,
            variances_j,
            z_eff_j,
            w_lens_j,
            chi_j,
            h_over_h0_j,
            omega_m0,
            nside=nside,
            lmax=lmax,
            grid="healpix",
            chi_sources=chi_src_grid_j,
            nz_weights=nz_weights_j,
            chi_cmb=chi_cmb,
            checkpoint=False,
            nthreads=nthreads,
        )
        # Power-matched residual tail via born_cmb_convergence / stream_born_lensing convention
        cl_tail_j = cmb.tail_power_spectrum(
            cl_kk_full_j,
            cls_full_j,
            jnp.asarray(w_cmb),
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
        )
        tail_map = cmb.gaussian_map(
            cl_tail_j, nside, key=k_tail, lmax=lmax, dtype=jnp.float64, nthreads=nthreads
        )
        kappa_shells_map = res_shells.kappa_cmb
        kappa_cmb_full = kappa_shells_map + tail_map
        k_src_stack = res_shells.kappa_sources

        kappa_obs = observe_cmb(
            kappa_cmb_full,
            lmax=lmax,
            response_ell=resp_j,
            filter_ell=filt_j,
            noise_cl=noise_j,
            key=k_noise,
            niter=niter_ana,
            weights=w_pix,
            nthreads=nthreads,
        )

        # Synthesize only the 4 probe matter shells for kappa_CMB x delta_i
        probe_alms = []
        for s in probe_shells:
            g_s = sht.alm2map(alms[s], nside, lmax=lmax, spin=0, nthreads=nthreads)
            d_s = jnp.expm1(g_s - 0.5 * variances_j[s])
            probe_alms.append(
                sht.map2alm(d_s, lmax, spin=0, niter=niter_ana, weights=w_pix, nthreads=nthreads)
            )
        alms_d_stack = jnp.stack(probe_alms, axis=0)

        alm_k_shells = sht.map2alm(
            kappa_shells_map, lmax, spin=0, niter=niter_ana, weights=w_pix, nthreads=nthreads
        )
        alm_k_tail = sht.map2alm(
            tail_map, lmax, spin=0, niter=niter_ana, weights=w_pix, nthreads=nthreads
        )
        alm_k_full = alm_k_shells + alm_k_tail
        alm_k_obs = sht.map2alm(
            kappa_obs, lmax, spin=0, niter=niter_ana, weights=w_pix, nthreads=nthreads
        )

        cl_kk_s = sht.alm2cl(alm_k_shells, lmax=lmax)
        cl_kk_f = sht.alm2cl(alm_k_full, lmax=lmax)
        cl_kk_o = sht.alm2cl(alm_k_obs, lmax=lmax)
        cl_st = sht.alm2cl(alm_k_shells, alm_k_tail, lmax=lmax)

        alms_src = jnp.stack(
            [
                sht.map2alm(
                    k_src_stack[b], lmax, spin=0, niter=niter_ana, weights=w_pix, nthreads=nthreads
                )
                for b in range(n_bins)
            ],
            axis=0,
        )
        cl_kd = jnp.stack([sht.alm2cl(alm_k_full, alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_kd_obs = jnp.stack([sht.alm2cl(alm_k_obs, alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_td = jnp.stack([sht.alm2cl(alm_k_tail, alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_dd = jnp.stack([sht.alm2cl(alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_ks = jnp.stack([sht.alm2cl(alm_k_full, alms_src[b], lmax=lmax) for b in range(n_bins)])
        cl_ts = jnp.stack([sht.alm2cl(alm_k_tail, alms_src[b], lmax=lmax) for b in range(n_bins)])
        cl_ss = jnp.stack([sht.alm2cl(alms_src[b], lmax=lmax) for b in range(n_bins)])
        return cl_kk_s, cl_kk_f, cl_kk_o, cl_st, cl_kd, cl_kd_obs, cl_td, cl_dd, cl_ks, cl_ts, cl_ss

    # Single-realization deterministic check: stream_born_lensing (HEALPix + GL) with power-matched tail vs GLASS
    k_det_m, k_det_t = jax.random.split(jax.random.PRNGKey(999 + nside), 2)
    z_det = lognormal.white_noise_latents(k_det_m, lmax, shape=(n_shells,))
    alms_det = lognormal.correlate_latents(
        gls_j, z_det, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=l_switch
    )
    res_hp_tail = lensing.stream_born_lensing(
        alms_det,
        variances_j,
        z_eff_j,
        w_lens_j,
        chi_j,
        h_over_h0_j,
        omega_m0,
        nside=nside,
        lmax=lmax,
        grid="healpix",
        chi_cmb=chi_cmb,
        cl_cmb_full=cl_kk_full_j,
        shell_cls=cls_full_j,
        ncorr=ncorr,
        ncorr_full_below_ell=l_switch,
        tail_key=k_det_t,
        checkpoint=False,
        nthreads=nthreads,
    )
    res_gl_tail = lensing.stream_born_lensing(
        alms_det,
        variances_j,
        z_eff_j,
        w_lens_j,
        chi_j,
        h_over_h0_j,
        omega_m0,
        lmax=lmax,
        grid="GL",
        gl_oversample=1.25,
        chi_cmb=chi_cmb,
        cl_cmb_full=cl_kk_full_j,
        shell_cls=cls_full_j,
        ncorr=ncorr,
        ncorr_full_below_ell=l_switch,
        tail_key=k_det_t,
        checkpoint=False,
        nthreads=nthreads,
    )
    cl_hp_det = np.asarray(
        sht.alm2cl(
            sht.map2alm(res_hp_tail.kappa_cmb, lmax, spin=0, niter=niter_ana, weights=w_pix, nthreads=nthreads),
            lmax=lmax,
        )
    )
    cl_gl_det = np.asarray(
        sht.alm2cl(sht.map2alm_gl(res_gl_tail.kappa_cmb, lmax, spin=0, nthreads=nthreads), lmax=lmax)
    )
    gl_vs_hp_med_rel = float(
        np.median(np.abs(cl_gl_det[10 : int(0.9 * lmax)] / cl_hp_det[10 : int(0.9 * lmax)] - 1.0))
    )

    # GLASS MultiPlaneConvergence deterministic parity on shells-only map (point weights)
    npix = sht.nside2npix(nside)
    w_cmb_point = setup["w_cmb_point"]
    mpc = glass.MultiPlaneConvergence(setup["cosmo"])
    kappa_shells_manual = np.zeros(npix, dtype=np.float64)
    for i in range(n_shells):
        g_i = sht.alm2map(alms_det[i], nside, lmax=lmax, spin=0, nthreads=nthreads)
        d_i = np.asarray(jnp.expm1(g_i - 0.5 * variances_j[i]))
        kappa_shells_manual += w_cmb_point[i] * d_i
        mpc.add_window(d_i.copy(), setup["shells"][i])
    mpc.add_plane(np.zeros(npix, dtype=np.float64), Z_CMB)
    diff_glass = kappa_shells_manual - mpc.kappa
    det_rel_rms = float(np.sqrt(np.mean(diff_glass**2)) / np.sqrt(np.mean(mpc.kappa**2)))
    det_max_abs = float(np.max(np.abs(diff_glass)))

    # Ensemble loop
    store = {
        "kk_shells": np.zeros((n_ens, lmax + 1)),
        "kk_full": np.zeros((n_ens, lmax + 1)),
        "kk_obs": np.zeros((n_ens, lmax + 1)),
        "shells_x_tail": np.zeros((n_ens, lmax + 1)),
        "kd": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "kd_obs": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "td": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "dd": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "ks": np.zeros((n_ens, n_bins, lmax + 1)),
        "ts": np.zeros((n_ens, n_bins, lmax + 1)),
        "ss": np.zeros((n_ens, n_bins, lmax + 1)),
    }

    master = jax.random.PRNGKey(20260 + nside)
    t_ens_start = time.perf_counter()
    for r in range(n_ens):
        master, km, kt, kn = jax.random.split(master, 4)
        out = run_one_realization(km, kt, kn)
        (
            store["kk_shells"][r],
            store["kk_full"][r],
            store["kk_obs"][r],
            store["shells_x_tail"][r],
            store["kd"][r],
            store["kd_obs"][r],
            store["td"][r],
            store["dd"][r],
            store["ks"][r],
            store["ts"][r],
            store["ss"][r],
        ) = [np.asarray(x) for x in out]
    t_ens = time.perf_counter() - t_ens_start

    # Multipole binning starting at ell = 10
    edges = np.unique(np.round(np.geomspace(10, lmax + 1, 17)).astype(int))
    edges_obs = np.unique(np.round(np.geomspace(filt_lo, filt_hi + 1, 14)).astype(int))

    def _binned_ratio(ens_arr, theory_arr, edg):
        ba = np.stack([bin_cl(x, edg)[1] for x in ens_arr])
        ells_b, tb = bin_cl(theory_arr, edg)
        ma = np.mean(ba, axis=0)
        sa = np.std(ba, axis=0, ddof=1) / np.sqrt(len(ba))
        return ells_b, ma / tb, sa / np.abs(tb)

    def _binned_corr_null(ens_cross, cl_a_th, cl_b_th, edg):
        bc = np.stack([bin_cl(x, edg)[1] for x in ens_cross])
        ells_b, ba = bin_cl(cl_a_th, edg)
        _, bb = bin_cl(cl_b_th, edg)
        denom = np.sqrt(np.maximum(ba * bb, 1e-30))
        mc = np.mean(bc, axis=0) / denom
        sc = (np.std(bc, axis=0, ddof=1) / np.sqrt(len(bc))) / denom
        return ells_b, mc, sc

    # 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    ax = axes[0, 0]
    e_b, r_s, er_s = _binned_ratio(store["kk_shells"], cl_kk_born_shells, edges)
    _, r_f_camb, er_f_camb = _binned_ratio(store["kk_full"], cl_kk_full, edges)
    e_o, r_o, er_o = _binned_ratio(store["kk_obs"], cl_kk_obs_theory, edges_obs)
    ax.errorbar(e_b * 0.97, r_s, yerr=er_s, fmt="s-", ms=3.8, color="C2", label="Shells only / Born hybrid theory")
    ax.errorbar(e_b, r_f_camb, yerr=er_f_camb, fmt="o-", ms=4.2, color="C0", label="Shells + tail / CAMB full PxP")
    ax.errorbar(e_o * 1.03, r_o, yerr=er_o, fmt="^-", ms=4.0, color="C1", label=r"Observed $\hat\kappa$ / $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$")
    ax.axhline(1.0, color="k", ls=":")
    ax.axhspan(0.998, 1.002, color="gray", alpha=0.22)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.10)
    ax.set_xscale("log")
    ax.set_ylabel(r"$C_\ell^{\rm mock} / C_\ell^{\rm theory}$")
    ax.set_title(r"$\kappa_{\rm CMB} \times \kappa_{\rm CMB}$ auto-spectrum")
    ax.set_ylim(0.95, 1.05)
    ax.legend()

    ax = axes[0, 1]
    for idx_p, (s_i, col) in enumerate(zip(probe_shells, ["C0", "C1", "C2", "C3"])):
        eb, r_camb, er_camb = _binned_ratio(
            store["kd"][:, idx_p], setup["cl_k_delta_camb"][s_i, : lmax + 1], edges
        )
        _, r_born, _ = _binned_ratio(store["kd"][:, idx_p], cl_kd_born[idx_p], edges)
        lbl = f"Shell {s_i} ($z={setup['z_eff'][s_i]:.2f}$)"
        ax.errorbar(eb * (1 + 0.018 * (idx_p - 1.5)), r_camb, yerr=er_camb, fmt="o-", ms=3.6, color=col, label=lbl)
        ax.plot(eb, r_born, "--", alpha=0.65, color=col)
    ax.axhline(1.0, color="k", ls=":")
    ax.axhspan(0.98, 1.02, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_ylabel(r"$C_\ell^{\rm mock} / C_\ell^{\rm theory}$")
    ax.set_title(r"$\kappa_{\rm CMB} \times \delta_i$ (solid: vs CAMB, dashed: vs Born)")
    ax.set_ylim(0.90, 1.10)
    ax.legend(ncol=2)

    ax = axes[1, 0]
    for b, col in zip(range(n_bins), ["C0", "C1", "C2"]):
        eb, r_camb, er_camb = _binned_ratio(
            store["ks"][:, b], setup["cl_k_src_camb"][b, : lmax + 1], edges
        )
        _, r_born, _ = _binned_ratio(store["ks"][:, b], cl_ks_born[b], edges)
        lbl = setup["src_bins"][b][0]
        ax.errorbar(eb * (1 + 0.018 * (b - 1)), r_camb, yerr=er_camb, fmt="o-", ms=4.0, color=col, label=lbl)
        ax.plot(eb, r_born, "--", alpha=0.7, color=col)
    ax.axhline(1.0, color="k", ls=":")
    ax.axhspan(0.998, 1.002, color="gray", alpha=0.22)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.10)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\rm mock} / C_\ell^{\rm theory}$")
    ax.set_title(r"$\kappa_{\rm CMB} \times \kappa_{\rm src}$ (solid: vs CAMB PxW, dashed: vs Born)")
    ax.set_ylim(0.94, 1.06)
    ax.legend()

    ax = axes[1, 1]
    eb, r_st, er_st = _binned_corr_null(store["shells_x_tail"], cl_kk_born_shells, cl_tail_use, edges)
    ax.errorbar(eb * 0.97, r_st, yerr=er_st, fmt="o-", ms=3.8, color="C0", label=r"$\kappa_{\rm tail} \times \kappa_{\rm shells}$")
    eb, r_td1, er_td1 = _binned_corr_null(store["td"][:, 1], cl_tail_use, cls_hybrid[probe_shells[1], probe_shells[1]], edges)
    ax.errorbar(eb, r_td1, yerr=er_td1, fmt="s-", ms=3.5, color="C1", label=rf"$\kappa_{{\rm tail}} \times \delta(z={setup['z_eff'][probe_shells[1]]:.2f})$")
    eb, r_ts1, er_ts1 = _binned_corr_null(store["ts"][:, 1], cl_tail_use, setup["cl_src_auto_camb"][1, : lmax + 1], edges)
    ax.errorbar(eb * 1.03, r_ts1, yerr=er_ts1, fmt="^-", ms=3.8, color="C2", label=r"$\kappa_{\rm tail} \times \kappa_{\rm src}$ (Bin 1)")
    ax.axhline(0.0, color="k", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Cross-correlation $r_\ell = C_\ell^{AB} / \sqrt{C_\ell^{AA} C_\ell^{BB}}$")
    ax.set_title(r"Tail independence null check ($z > z_{\max}$ tail $\times$ shells/sources)")
    ax.set_ylim(-0.04, 0.04)
    ax.legend()

    fig.suptitle(
        f"56-shell ($z_{{\\max}}=6$, $\\delta_{{\\rm tot}}$, hybrid $\\ell<{l_switch}$) CMB lensing validation: nside={nside}, lmax={lmax}, N={n_ens}",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"ensemble_cmb_spectra_nside{nside}.png")
    plt.close(fig)

    def _summary(ens_arr, theory_arr, edg, lmin=10, lmax_band=None):
        lhi = lmax if lmax_band is None else int(lmax_band)
        eb, rat, err = _binned_ratio(ens_arr, theory_arr, edg)
        m = eb >= lmin
        z_scores = (rat[m] - 1.0) / err[m]
        return {
            "bin_mean_ratio": float(np.mean(rat[m])),
            "max_abs_dev": float(np.max(np.abs(rat[m] - 1.0))),
            "z_rms": float(np.sqrt(np.mean(z_scores**2))),
            "max_abs_z": float(np.max(np.abs(z_scores))),
            "weighted_10_lmax": _weighted_band_ratio(ens_arr, theory_arr, max(10, lmin), lhi),
            "weighted_10_50": _weighted_band_ratio(ens_arr, theory_arr, 10, 50) if lmin <= 10 else None,
            "weighted_50_lmax": _weighted_band_ratio(ens_arr, theory_arr, max(50, lmin), lhi),
        }

    kd_obs_summary = _summary(store["kd_obs"][:, 1], cl_kd_obs_theory[1], edges_obs, lmin=filt_lo, lmax_band=filt_hi)

    tail_null = {}
    for name, arr, ca, cb in [
        ("shells_x_tail", store["shells_x_tail"], cl_kk_born_shells, cl_tail_use),
        ("tail_x_delta_z1", store["td"][:, 1], cl_tail_use, cls_hybrid[probe_shells[1], probe_shells[1]]),
        ("tail_x_src_bin1", store["ts"][:, 1], cl_tail_use, setup["cl_src_auto_camb"][1, : lmax + 1]),
    ]:
        _, mc, sc = _binned_corr_null(arr, ca, cb, edges)
        z_n = mc / sc
        tail_null[name] = {
            "mean_r": float(np.mean(mc)),
            "z_rms": float(np.sqrt(np.mean(z_n**2))),
            "max_abs_z": float(np.max(np.abs(z_n))),
        }

    return {
        "nside": nside,
        "lmax": lmax,
        "n_ens": n_ens,
        "n_shells": n_shells,
        "ncorr": ncorr,
        "ncorr_full_below_ell": l_switch,
        "solve_seconds": t_solve,
        "ensemble_seconds": t_ens,
        "seconds_per_realization": t_ens / n_ens,
        "min_eig_gls_low": min_eig_low,
        "min_eig_gls_hi": min_eig_hi,
        "min_iternorm_s_diag": min_s_diag,
        "det_vs_glass_rel_rms": det_rel_rms,
        "det_vs_glass_max_abs": det_max_abs,
        "gl_vs_hp_med_rel_cl_diff": gl_vs_hp_med_rel,
        "kk_shells_vs_born": _summary(store["kk_shells"], cl_kk_born_shells, edges, lmin=10),
        "kk_full_vs_camb": _summary(store["kk_full"], cl_kk_full, edges, lmin=10),
        "kk_obs_vs_theory": _summary(store["kk_obs"], cl_kk_obs_theory, edges_obs, lmin=filt_lo, lmax_band=filt_hi),
        "kd_vs_camb": {
            f"shell_{s_i}_z{setup['z_eff'][s_i]:.2f}": _summary(
                store["kd"][:, i], setup["cl_k_delta_camb"][s_i, : lmax + 1], edges, lmin=10
            )
            for i, s_i in enumerate(probe_shells)
        },
        "kd_vs_born": {
            f"shell_{s_i}_z{setup['z_eff'][s_i]:.2f}": _summary(
                store["kd"][:, i], cl_kd_born[i], edges, lmin=10
            )
            for i, s_i in enumerate(probe_shells)
        },
        "kd_obs_shell1_vs_born": kd_obs_summary,
        "ks_vs_camb": {
            setup["src_bins"][b][0]: _summary(
                store["ks"][:, b], setup["cl_k_src_camb"][b, : lmax + 1], edges, lmin=10
            )
            for b in range(n_bins)
        },
        "ks_vs_born": {
            setup["src_bins"][b][0]: _summary(
                store["ks"][:, b], cl_ks_born[b], edges, lmin=10
            )
            for b in range(n_bins)
        },
        "tail_null": tail_null,
    }


def run_gradient_validation(nthreads: int) -> dict:
    """Validate gradients of a masked kappa_CMB_obs x galaxy bandpower at nside=256, lmax=512."""
    nside = 256
    lmax = 512
    n_shells = 6
    ncorr = 3
    l_switch = 50
    npix = sht.nside2npix(nside)

    pars = build_camb_params(lmax)
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, 2.0, num=n_shells + 1)
    shells = glass.linear_windows(zb)

    cls_mat = lensing.camb_matter_shell_cls(pars, lmax, shells, target="delta_tot", limber=True)

    pars_cmb = pars.copy()
    pars_cmb.Want_CMB_lensing = True
    pars_cmb.set_for_lmax(lmax, lens_potential_accuracy=1)
    res_cmb = camb.get_results(pars_cmb)
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl_kk_full = (0.5 * ell * (ell + 1.0)) ** 2 * res_cmb.get_lens_potential_cls(lmax, raw_cl=True)[:, 0]

    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells])
    chi = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff])
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff])
    chi_cmb = float(cosmo.transverse_comoving_distance(Z_CMB) / cosmo.hubble_distance)
    omega_m0 = float(cosmo.Omega_m0)

    cl_noise = jnp.asarray(np.where(ell >= 2, 1.8e-8 * (1.0 + (ell / 350.0) ** 2.2), 0.0))
    resp_base = jnp.asarray(np.where(ell >= 2, 0.994 - 0.015 * (ell / lmax), 0.0))
    filt = jnp.asarray(((ell >= 30) & (ell <= 450)).astype(np.float64))

    theta, phi = hp.pix2ang(nside, np.arange(npix))
    mask_k = jnp.asarray((theta < np.pi / 2.5).astype(np.float64))
    mask_g = jnp.asarray(((theta < np.pi / 2.2) & (phi < 1.5 * np.pi)).astype(np.float64))
    gal_w = np.exp(-0.5 * ((z_eff - 0.95) / 0.35) ** 2)
    gal_w = gal_w / np.sum(gal_w)
    gal_bias = 1.0 + 0.6 * z_eff
    gal_eff_w = jnp.asarray(gal_w * gal_bias)

    band_lo, band_hi = 100, 300
    band = jnp.asarray(((ell >= band_lo) & (ell <= band_hi)).astype(np.float64))
    band = band / jnp.sum(band)

    cls_j = jnp.asarray(cls_mat)
    cl_kk_full_j = jnp.asarray(cl_kk_full)
    z_eff_j = jnp.asarray(z_eff)
    w_lens_j = jnp.asarray(w_lens)
    chi_j = jnp.asarray(chi)
    h_over_h0_j = jnp.asarray(h_over_h0)

    def kg_bandpower(amp, resp_amp, z_matter, z_tail, z_noise):
        deltas = lognormal.lognormal_shells(
            amp * cls_j,
            z_matter,
            nside,
            lmax=lmax,
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
            cltol=1e-11,
            nthreads=nthreads,
        )
        res = born_lensing(
            deltas,
            z_eff_j,
            w_lens_j,
            chi_j,
            h_over_h0_j,
            omega_m0,
            chi_cmb=chi_cmb,
            cl_cmb_full=amp * cl_kk_full_j,
            shell_cls=amp * cls_j,
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
            tail_latents=z_tail,
            lmax=lmax,
            nthreads=nthreads,
        )
        kappa_obs = observe_cmb(
            res.kappa_cmb,
            lmax=lmax,
            response_ell=resp_amp * resp_base,
            filter_ell=filt,
            mask=mask_k,
            noise_cl=cl_noise,
            noise_latents=z_noise,
            niter=3,
            nthreads=nthreads,
        )
        delta_g = jnp.tensordot(gal_eff_w, deltas, axes=(0, 0)) * mask_g
        alm_k = sht.map2alm(kappa_obs, lmax, spin=0, niter=3, nthreads=nthreads)
        alm_g = sht.map2alm(delta_g, lmax, spin=0, niter=3, nthreads=nthreads)
        cl_kg = sht.alm2cl(alm_k, alm_g, lmax=lmax)
        return jnp.sum(band * cl_kg)

    f_jit = jax.jit(kg_bandpower)
    vg_jit = jax.jit(jax.value_and_grad(kg_bandpower, argnums=(0, 1, 2, 3, 4)))

    rng = np.random.default_rng(2026)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    z_m0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_t0 = jnp.asarray(rng.standard_normal(n_real))
    z_n0 = jnp.asarray(rng.standard_normal(n_real))
    amp0 = jnp.asarray(1.0)
    ramp0 = jnp.asarray(1.0)

    val0, grads = vg_jit(amp0, ramp0, z_m0, z_t0, z_n0)
    grads[2].block_until_ready()
    t0 = time.perf_counter()
    val0, grads = vg_jit(amp0, ramp0, z_m0, z_t0, z_n0)
    grads[2].block_until_ready()
    t_vg = time.perf_counter() - t0
    g_amp, g_ramp, g_zm, g_zt, g_zn = grads

    scalar_checks = {}
    for eps in [1e-5, 1e-6]:
        fd_a = float((f_jit(amp0 + eps, ramp0, z_m0, z_t0, z_n0) - f_jit(amp0 - eps, ramp0, z_m0, z_t0, z_n0)) / (2 * eps))
        fd_r = float((f_jit(amp0, ramp0 + eps, z_m0, z_t0, z_n0) - f_jit(amp0, ramp0 - eps, z_m0, z_t0, z_n0)) / (2 * eps))
        scalar_checks[f"amp_eps_{eps:.0e}"] = {
            "autodiff": float(g_amp),
            "fd": fd_a,
            "rel_err": abs(float(g_amp) - fd_a) / abs(fd_a),
        }
        scalar_checks[f"resp_amp_eps_{eps:.0e}"] = {
            "autodiff": float(g_ramp),
            "fd": fd_r,
            "rel_err": abs(float(g_ramp) - fd_r) / abs(fd_r),
        }

    eps_z = 1e-4
    dir_checks = {}
    for name, arg_idx, g_arr, z_arr in [
        ("z_matter", 2, g_zm, z_m0),
        ("z_tail", 3, g_zt, z_t0),
        ("z_noise", 4, g_zn, z_n0),
    ]:
        checks = []
        for k in range(5):
            v = rng.standard_normal(z_arr.shape)
            v = jnp.asarray(v / np.linalg.norm(v))
            args_p = [amp0, ramp0, z_m0, z_t0, z_n0]
            args_m = [amp0, ramp0, z_m0, z_t0, z_n0]
            args_p[arg_idx] = z_arr + eps_z * v
            args_m[arg_idx] = z_arr - eps_z * v
            ad_d = float(jnp.sum(g_arr * v))
            fd_d = float((f_jit(*args_p) - f_jit(*args_m)) / (2 * eps_z))
            checks.append(
                {
                    "dir": k,
                    "autodiff": ad_d,
                    "fd": fd_d,
                    "rel_err": abs(ad_d - fd_d) / max(abs(fd_d), 1e-30),
                }
            )
        dir_checks[name] = checks

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    ax = axes[0]
    val_abs = float(jnp.abs(val0))
    for i in [0, 2, 4]:
        ga = sht.real_to_complex_alm(g_zm[i] / val_abs, lmax)
        gcl = np.asarray(sht.alm2cl(ga, lmax=lmax))
        ax.semilogy(ell[2:], np.maximum(gcl[2:], 1e-30), label=f"Matter shell {i} ($z={z_eff[i]:.2f}$)")
    for lbl, g_vec, col, ls in [
        (r"CMB tail ($z > z_{\max}$)", g_zt, "C4", "--"),
        (r"CMB recon noise ($N_\ell$)", g_zn, "C5", ":"),
    ]:
        ga = sht.real_to_complex_alm(g_vec / val_abs, lmax)
        gcl = np.asarray(sht.alm2cl(ga, lmax=lmax))
        ax.semilogy(ell[2:], np.maximum(gcl[2:], 1e-30), ls=ls, color=col, label=lbl)
    ax.axvspan(band_lo, band_hi, color="gray", alpha=0.15, label=f"Band [{band_lo}, {band_hi}]")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell(\partial \ln |P_{\kappa g}| / \partial z)$")
    ax.set_title(r"Gradient harmonic power of masked $\hat\kappa_{\rm CMB} \times \delta_g$ bandpower")
    ax.legend()

    ax = axes[1]
    labels = [
        r"$A_{C_\ell}$ ($10^{-5}$)",
        r"$A_{C_\ell}$ ($10^{-6}$)",
        r"$A_R$ ($10^{-5}$)",
        r"$A_R$ ($10^{-6}$)",
        r"$z_{\rm matter}$ (5 dirs)",
        r"$z_{\rm tail}$ (5 dirs)",
        r"$z_{\rm noise}$ (5 dirs)",
    ]
    errs = [
        scalar_checks["amp_eps_1e-05"]["rel_err"],
        scalar_checks["amp_eps_1e-06"]["rel_err"],
        scalar_checks["resp_amp_eps_1e-05"]["rel_err"],
        scalar_checks["resp_amp_eps_1e-06"]["rel_err"],
        max(c["rel_err"] for c in dir_checks["z_matter"]),
        max(c["rel_err"] for c in dir_checks["z_tail"]),
        max(c["rel_err"] for c in dir_checks["z_noise"]),
    ]
    xpos = np.arange(len(labels))
    ax.bar(xpos, errs, color=["C0", "C0", "C1", "C1", "C2", "C4", "C5"], alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Max relative error |AD - FD| / |FD|")
    ax.set_title(f"Autodiff vs central FD (nside={nside}, lmax={lmax}, {t_vg:.2f}s/eval)")
    ax.set_ylim(1e-13, 1e-4)
    ax.axhline(1e-6, color="k", ls="--", alpha=0.6)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "cmb_x_gal_gradients.png")
    plt.close(fig)

    return {
        "nside": nside,
        "lmax": lmax,
        "n_shells": n_shells,
        "band": [band_lo, band_hi],
        "f_sky_kappa": float(jnp.mean(mask_k)),
        "f_sky_gal": float(jnp.mean(mask_g)),
        "f_sky_overlap": float(jnp.mean(mask_k * mask_g)),
        "value": float(val0),
        "value_and_grad_seconds": t_vg,
        "scalar_checks": scalar_checks,
        "dir_checks": dir_checks,
    }


def main():
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    print(f"Step 1: Computing 56-shell z_max=6.0 CAMB delta_tot theory (lmax=2048, nthreads={nthreads})...", flush=True)
    t0 = time.perf_counter()
    setup = compute_camb_shells_and_theory(
        lmax=2048, zmax=6.0, dx=150.0, ncorr=3, ncorr_full_below_ell=50
    )
    print(f"  Done in {time.perf_counter() - t0:.1f}s ({len(setup['shells'])} shells, z_outer={setup['zb'][-1]:.3f})", flush=True)

    print("Step 2: Tail fraction vs z_max and 56-shell closure audit...", flush=True)
    t0 = time.perf_counter()
    tail_audit = run_tail_fraction_and_dr1_audit(setup)
    print(f"  Done in {time.perf_counter() - t0:.1f}s", flush=True)

    print("Step 3: Ensemble validation at nside=512, lmax=1024 (N=24)...", flush=True)
    t0 = time.perf_counter()
    ens_512 = run_ensemble_validation(setup, nside=512, lmax=1024, n_ens=24, nthreads=nthreads)
    print(
        f"  Done in {time.perf_counter() - t0:.1f}s | det vs GLASS rel RMS={ens_512['det_vs_glass_rel_rms']:.2e} "
        f"| kk_full/CAMB [10,1024]={ens_512['kk_full_vs_camb']['weighted_10_lmax']['mean_ratio']:.5f} "
        f"+/- {ens_512['kk_full_vs_camb']['weighted_10_lmax']['se_ratio']:.5f}",
        flush=True,
    )

    print("Step 4: Ensemble validation at nside=1024, lmax=2048 (N=16)...", flush=True)
    t0 = time.perf_counter()
    ens_1024 = run_ensemble_validation(setup, nside=1024, lmax=2048, n_ens=16, nthreads=nthreads)
    print(
        f"  Done in {time.perf_counter() - t0:.1f}s | det vs GLASS rel RMS={ens_1024['det_vs_glass_rel_rms']:.2e} "
        f"| kk_full/CAMB [10,2048]={ens_1024['kk_full_vs_camb']['weighted_10_lmax']['mean_ratio']:.5f} "
        f"+/- {ens_1024['kk_full_vs_camb']['weighted_10_lmax']['se_ratio']:.5f}",
        flush=True,
    )

    print("Step 5: End-to-end gradient validation (kappa_CMB_obs x galaxy bandpower, nside=256, lmax=512)...", flush=True)
    t0 = time.perf_counter()
    grad_res = run_gradient_validation(nthreads=nthreads)
    print(
        f"  Done in {time.perf_counter() - t0:.1f}s | amp rel_err={grad_res['scalar_checks']['amp_eps_1e-06']['rel_err']:.2e}",
        flush=True,
    )

    tail_audit_json = {k: v for k, v in tail_audit.items() if not isinstance(v, np.ndarray)}
    summary = {
        "tail_audit": tail_audit_json,
        "ensemble_512": ens_512,
        "ensemble_1024": ens_1024,
        "gradients": grad_res,
    }
    out_json = RESULTS_DIR / "cmb_validation.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
