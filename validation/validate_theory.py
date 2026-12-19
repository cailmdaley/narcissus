"""Full validation suite for `narcissus.cosmology.theory` against CAMB (`glass.ext.camb.matter_cls`).

Produces:
  - `validation/results/theory_validation.json` (all quantitative metrics & timings)
  - `docs/figures/shell_cl_ratios_dx150.png` (ratios per shell pair vs ell + perturbed cosmo)
  - `docs/figures/pk_comparison.png` (3D P_lin and P_nl comparison vs CAMB mead2020/takahashi)
  - `docs/figures/parameter_derivatives.png` (d ln C_ell / d theta vs CAMB central FD)
  - `docs/figures/convergence_realization_impact.png` (real lognormal + Born kappa spectrum impact)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import camb
import glass
import glass.ext.camb
import jax
import jax.numpy as jnp
import matplotlib
from cosmology.compat.camb import Cosmology as CambCosmology

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def build_camb_pars(
    cosmo: theory.Cosmology,
    *,
    halofit_version: str = "mead2020",
    logT_AGN: float = 7.8,
    nonlinear: bool = True,
    with_mpk: bool = False,
    kmax: float = 20.0,
):
    h = float(cosmo.h)
    om = float(cosmo.omega_m)
    ob = float(cosmo.omega_b)
    mnu = float(cosmo.m_nu)
    w0 = float(cosmo.w0)
    ns = float(cosmo.n_s)

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100.0 * h, ombh2=ob * h**2, omch2=(om - ob) * h**2, mnu=mnu, omk=0.0)
    oc = om - ob - pars.omeganu
    pars.set_cosmology(H0=100.0 * h, ombh2=ob * h**2, omch2=oc * h**2, mnu=mnu, omk=0.0)
    pars.set_dark_energy(w=w0, wa=0.0, dark_energy_model="fluid")
    as_seed = 2.1e-9 if cosmo.A_s is None else float(cosmo.A_s)
    pars.InitPower.set_params(As=as_seed, ns=ns)
    if nonlinear:
        pars.NonLinear = camb.model.NonLinear_both
        if halofit_version == "mead2020_feedback":
            pars.NonLinearModel.set_params(
                halofit_version="mead2020_feedback", HMCode_logT_AGN=logT_AGN
            )
        else:
            pars.NonLinearModel.set_params(halofit_version=halofit_version)
    else:
        pars.NonLinear = camb.model.NonLinear_none

    if cosmo.sigma_8 is not None:
        pars_s8 = pars.copy()
        pars_s8.set_matter_power(redshifts=[0.0], kmax=kmax, nonlinear=False)
        s8_cur = float(camb.get_results(pars_s8).get_sigma8_0())
        ip = camb.InitialPowerLaw()
        ip.set_params(As=as_seed * (float(cosmo.sigma_8) / s8_cur) ** 2, ns=ns)
        pars.InitPower = ip

    if with_mpk:
        pars.set_matter_power(redshifts=[0.0], kmax=kmax, nonlinear=nonlinear)
    return pars


def glass_cls_to_mat(cls_list, n_shells: int, lmax: int) -> np.ndarray:
    mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i, j, cl in glass.enumerate_spectra(cls_list):
        n = min(len(cl), lmax + 1)
        mat[i, j, :n] = cl[:n]
        mat[j, i, :n] = cl[:n]
    return mat


def camb_oracle_matter_cls(
    cosmo: theory.Cosmology,
    shells,
    lmax_nl: int,
    lmax_hi: int,
    *,
    halofit_version: str = "mead2020",
    limber_lmin_hi: int = 100,
    accuracy_boost: float = 1.5,
) -> tuple[np.ndarray, dict]:
    """Converged CAMB oracle (`AccuracyBoost=1.5`, `limber=True, limber_lmin=100`).

    CAMB's `limber_windows=True` switches each shell to Limber at `max(limber_lmin, ell_shell)`,
    avoiding CAMB's default `AccuracyBoost=1` thin-shell time-stepping overshoot while keeping
    high-z thin shells in non-Limber mode until Limber converges.
    """
    pars = build_camb_pars(cosmo, halofit_version=halofit_version, nonlinear=True, with_mpk=False)
    pars.Accuracy.AccuracyBoost = accuracy_boost
    n_shells = len(shells)
    t0 = time.perf_counter()
    cl_full = glass_cls_to_mat(
        glass.ext.camb.matter_cls(pars, lmax_hi, shells, limber=True, limber_lmin=limber_lmin_hi),
        n_shells,
        lmax_hi,
    )
    t_tot = time.perf_counter() - t0
    return cl_full, {"t_camb_total_s": t_tot}


def bin_cl(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl))
    cs, vs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        if np.any(m):
            w = 2 * ell[m] + 1
            cs.append(np.sum(w * ell[m]) / np.sum(w))
            vs.append(np.sum(w * cl[m]) / np.sum(w))
    return np.array(cs), np.array(vs)


def main():
    metrics: dict = {}

    # Fiducial Planck18-like flat LCDM cosmology (using sigma_8=0.811 for clarity)
    cosmo_fid = theory.Cosmology(
        omega_m=0.3153,
        omega_b=0.0493,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.811,
        A_s=None,
        w0=-1.0,
        m_nu=0.06,
    )

    # ------------------------------------------------------------------
    # PART 1: 3D Matter Power Spectrum P(k, z) vs CAMB
    # ------------------------------------------------------------------
    print("=== Part 1: 3D P(k, z) comparison vs CAMB ===", flush=True)
    pars_mead = build_camb_pars(cosmo_fid, halofit_version="mead2020", nonlinear=True, with_mpk=True)
    pars_fb = build_camb_pars(cosmo_fid, halofit_version="mead2020_feedback", logT_AGN=7.8, nonlinear=True, with_mpk=True)
    pars_tak = build_camb_pars(cosmo_fid, halofit_version="takahashi", nonlinear=True, with_mpk=True)

    pk_lin_camb = camb.get_matter_power_interpolator(
        pars_mead, nonlinear=False, hubble_units=False, k_hunit=False, kmax=30.0, zmax=3.5,
        var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )
    pk_mead_cb = camb.get_matter_power_interpolator(
        pars_mead, nonlinear=True, hubble_units=False, k_hunit=False, kmax=30.0, zmax=3.5,
        var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )
    pk_mead_tot = camb.get_matter_power_interpolator(
        pars_mead, nonlinear=True, hubble_units=False, k_hunit=False, kmax=30.0, zmax=3.5,
        var1="delta_tot", var2="delta_tot", extrap_kmax=1000.0,
    )
    pk_fb_cb = camb.get_matter_power_interpolator(
        pars_fb, nonlinear=True, hubble_units=False, k_hunit=False, kmax=30.0, zmax=3.5,
        var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )
    pk_tak_cb = camb.get_matter_power_interpolator(
        pars_tak, nonlinear=True, hubble_units=False, k_hunit=False, kmax=30.0, zmax=3.5,
        var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )

    k_plot = np.geomspace(1e-3, 10.0, 200)
    z_plot = np.array([0.0, 0.5, 1.5, 2.5])
    p_lin_j = np.asarray(theory.linear_matter_power(cosmo_fid, jnp.asarray(k_plot), jnp.asarray(z_plot), matter_type="cb"))
    p_nl_j = np.asarray(theory.nonlinear_matter_power(cosmo_fid, jnp.asarray(k_plot), jnp.asarray(z_plot), matter_type="cb"))
    p_lin_c = pk_lin_camb.P(z_plot, k_plot, grid=True)
    p_mead_c = pk_mead_cb.P(z_plot, k_plot, grid=True)
    p_fb_c = pk_fb_cb.P(z_plot, k_plot, grid=True)
    p_tak_c = pk_tak_cb.P(z_plot, k_plot, grid=True)
    p_tot_c = pk_mead_tot.P(z_plot, k_plot, grid=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    cols = ["C0", "C1", "C2", "C3"]
    for iz, (zv, col) in enumerate(zip(z_plot, cols)):
        axes[0].plot(k_plot, p_lin_j[iz] / p_lin_c[iz], color=col, label=f"$z={zv:.1f}$")
        axes[1].plot(k_plot, p_nl_j[iz] / p_tak_c[iz], color=col, label=f"$z={zv:.1f}$")
        axes[2].plot(k_plot, p_nl_j[iz] / p_mead_c[iz], color=col, label=f"JAX Tak / mead2020 ($z={zv:.1f}$)")
        if iz in (0, 2):
            axes[2].plot(k_plot, p_fb_c[iz] / p_mead_c[iz], "--", color=col, alpha=0.8, label=f"mead2020_fb / mead2020 ($z={zv:.1f}$)")
    for ax, title in zip(
        axes,
        [
            r"Linear $P_{\rm EH98+99} / P_{\rm CAMB,lin}$ (cb)",
            r"Nonlinear $P_{\rm JAX,Tak} / P_{\rm CAMB,Tak}$ (cb)",
            r"Nonlinear $P / P_{\rm CAMB,mead2020}$ (cb)",
        ],
    ):
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
        ax.axhspan(0.95, 1.05, color="gray", alpha=0.08)
        ax.set_xscale("log")
        ax.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
        ax.set_title(title)
    axes[0].set_ylabel(r"Power spectrum ratio")
    axes[0].set_ylim(0.92, 1.08)
    axes[1].set_ylim(0.90, 1.10)
    axes[2].set_ylim(0.84, 1.16)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    axes[2].legend(loc="lower left")
    fig.suptitle(r"3D Matter Power Spectrum Error Budget: Pure-JAX vs CAMB ($m_\nu=0.06\,\mathrm{eV}$)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pk_comparison.png")
    plt.close(fig)

    m_k1 = (k_plot >= 1e-3) & (k_plot <= 1.0)
    m_k5 = (k_plot >= 1e-3) & (k_plot <= 5.0)
    metrics["pk_budget"] = {
        "lin_max_rel_k1": float(np.max(np.abs(p_lin_j[:, m_k1] / p_lin_c[:, m_k1] - 1.0))),
        "tak_vs_camb_tak_max_rel_k1": float(np.max(np.abs(p_nl_j[:, m_k1] / p_tak_c[:, m_k1] - 1.0))),
        "tak_vs_camb_tak_max_rel_k5": float(np.max(np.abs(p_nl_j[:, m_k5] / p_tak_c[:, m_k5] - 1.0))),
        "tak_vs_camb_mead_max_rel_k1": float(np.max(np.abs(p_nl_j[:, m_k1] / p_mead_c[:, m_k1] - 1.0))),
        "tak_vs_camb_mead_max_rel_k5": float(np.max(np.abs(p_nl_j[:, m_k5] / p_mead_c[:, m_k5] - 1.0))),
        "cb_over_tot_z0_k0p05": float(p_mead_c[0, np.argmin(np.abs(k_plot - 0.05))] / p_tot_c[0, np.argmin(np.abs(k_plot - 0.05))]),
        "cb_over_tot_z0_k1": float(p_mead_c[0, np.argmin(np.abs(k_plot - 1.0))] / p_tot_c[0, np.argmin(np.abs(k_plot - 1.0))]),
    }
    print(f"  P(k) metrics: {metrics['pk_budget']}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Shell C_ell vs CAMB (dx=150 Mpc, zmax=3.0, 43 shells, lmax=1500)
    # ------------------------------------------------------------------
    print("\n=== Part 2: Shell C_ell vs CAMB (dx=150 Mpc, zmax=3.0, lmax=1500) ===", flush=True)
    bg_fid = camb.get_background(pars_mead)
    zb_150 = glass.distance_grid(CambCosmology(bg_fid), 0.0, 3.0, dx=150.0)
    shells_150 = glass.linear_windows(zb_150)
    n_shells = len(shells_150)
    lmax_nl = 300
    lmax_hi = 1500
    print(f"  n_shells (dx=150 Mpc) = {n_shells}, zeff=[{shells_150[0].zeff:.3f}..{shells_150[-1].zeff:.3f}]", flush=True)

    oracle_cache = RESULTS_DIR / "camb_oracle_dx150_acc15.npz"
    if oracle_cache.exists():
        saved = np.load(oracle_cache)
        cl_camb_150 = saved["cl_camb_mead"]
        cl_camb_150_tak = saved["cl_camb_tak"]
        cl_camb_150_pert = saved["cl_camb_pert"]
        t_camb_info = json.loads(str(saved["timings_json"]))
        print("  Loaded cached CAMB oracle from validation/results/camb_oracle_dx150_acc15.npz", flush=True)
    else:
        cl_camb_150, t_camb_info = camb_oracle_matter_cls(
            cosmo_fid, shells_150, lmax_nl=lmax_nl, lmax_hi=lmax_hi, halofit_version="mead2020", limber_lmin_hi=100, accuracy_boost=1.5
        )
        print(f"  CAMB mead2020 oracle (acc=1.5, lmin=100): {t_camb_info['t_camb_total_s']:.1f}s", flush=True)
        cl_camb_150_tak, t_tak_info = camb_oracle_matter_cls(
            cosmo_fid, shells_150, lmax_nl=lmax_nl, lmax_hi=lmax_hi, halofit_version="takahashi", limber_lmin_hi=100, accuracy_boost=1.5
        )
        print(f"  CAMB takahashi oracle (acc=1.5, lmin=100): {t_tak_info['t_camb_total_s']:.1f}s", flush=True)
        cosmo_pert_tmp = theory.Cosmology(
            omega_m=0.3353, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.841, A_s=None, w0=-0.85, m_nu=0.06
        )
        cl_camb_150_pert, _ = camb_oracle_matter_cls(
            cosmo_pert_tmp, shells_150, lmax_nl=lmax_nl, lmax_hi=lmax_hi, halofit_version="mead2020", limber_lmin_hi=100, accuracy_boost=1.5
        )
        np.savez(
            oracle_cache,
            cl_camb_mead=cl_camb_150,
            cl_camb_tak=cl_camb_150_tak,
            cl_camb_pert=cl_camb_150_pert,
            timings_json=json.dumps(t_camb_info),
        )

    # Calibrate hybrid P(k, z) ONCE at fiducial cosmology to CAMB mead2020 (cb)
    pk_corr = theory.calibrate_pk_to_oracle(
        cosmo_fid, lambda z_g, k_g: pk_mead_cb.P(z_g, k_g, grid=True), z_max=3.5, matter_type="cb"
    )

    @jax.jit
    def run_jax_standalone(c):
        return theory.shell_cls(c, shells_150, lmax_hi, matter_type="cb", method="hybrid", ell_limber=400)

    @jax.jit
    def run_jax_hybrid(c):
        return theory.shell_cls(
            c, shells_150, lmax_hi, matter_type="cb", method="hybrid", ell_limber=400, pk_correction=pk_corr
        )

    @jax.jit
    def run_jax_limber_cal(c):
        return theory.shell_cls(c, shells_150, lmax_hi, matter_type="cb", method="limber", pk_correction=pk_corr)

    t0 = time.perf_counter()
    cl_jax_std = np.asarray(run_jax_standalone(cosmo_fid))
    t_compile_std = time.perf_counter() - t0
    t0 = time.perf_counter()
    cl_jax_std = np.asarray(run_jax_standalone(cosmo_fid))
    t_run_std = time.perf_counter() - t0

    t0 = time.perf_counter()
    cl_jax_hyb = np.asarray(run_jax_hybrid(cosmo_fid))
    t_compile_hyb = time.perf_counter() - t0
    t0 = time.perf_counter()
    cl_jax_hyb = np.asarray(run_jax_hybrid(cosmo_fid))
    t_run_hyb = time.perf_counter() - t0

    cl_jax_lim = np.asarray(run_jax_limber_cal(cosmo_fid))

    cosmo_pert = theory.Cosmology(
        omega_m=0.3353, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.841, A_s=None, w0=-0.85, m_nu=0.06
    )
    cl_jax_hyb_pert = np.asarray(run_jax_hybrid(cosmo_pert))
    cl_jax_std_pert = np.asarray(run_jax_standalone(cosmo_pert))

    print(
        f"  JAX timings (43 shells, lmax=1500): standalone compile={t_compile_std:.2f}s run={t_run_std:.3f}s; "
        f"hybrid compile={t_compile_hyb:.2f}s run={t_run_hyb:.3f}s",
        flush=True,
    )

    # Summarize worst/median errors across all shells s >= 1 for ell >= 10
    def _summarize_err(cl_test, cl_ref, l_lo=10, l_hi=1500):
        auto_errs = []
        adj_cs_errs = []
        adj_rel_errs = []
        lag2_cs_errs = []
        sl = slice(l_lo, l_hi + 1)
        for i in range(1, n_shells):
            auto_errs.append(np.max(np.abs(cl_test[i, i, sl] / cl_ref[i, i, sl] - 1.0)))
            if i + 1 < n_shells:
                sc = np.sqrt(cl_ref[i, i, sl] * cl_ref[i + 1, i + 1, sl])
                adj_cs_errs.append(np.max(np.abs(cl_test[i, i + 1, sl] - cl_ref[i, i + 1, sl]) / sc))
                # Relative error where |C_ij| > 5% of geometric mean
                m_sig = np.abs(cl_ref[i, i + 1, sl]) > 0.05 * sc
                if np.any(m_sig):
                    adj_rel_errs.append(
                        np.max(np.abs(cl_test[i, i + 1, sl][m_sig] / cl_ref[i, i + 1, sl][m_sig] - 1.0))
                    )
            if i + 2 < n_shells:
                sl2 = slice(l_lo, min(250, l_hi) + 1)
                sc2 = np.sqrt(cl_ref[i, i, sl2] * cl_ref[i + 2, i + 2, sl2])
                lag2_cs_errs.append(np.max(np.abs(cl_test[i, i + 2, sl2] - cl_ref[i, i + 2, sl2]) / sc2))
        return {
            "auto_max": float(np.max(auto_errs)),
            "auto_median": float(np.median(auto_errs)),
            "adj_cs_max": float(np.max(adj_cs_errs)),
            "adj_rel_max": float(np.max(adj_rel_errs)),
            "lag2_cs_max": float(np.max(lag2_cs_errs)),
        }

    metrics["dx150_timings"] = {
        **t_camb_info,
        "t_jax_std_compile_s": t_compile_std,
        "t_jax_std_run_s": t_run_std,
        "t_jax_hyb_compile_s": t_compile_hyb,
        "t_jax_hyb_run_s": t_run_hyb,
    }
    metrics["dx150_errors_ell10_1500"] = {
        "pure_limber_vs_camb_mead": _summarize_err(cl_jax_lim, cl_camb_150),
        "standalone_jax_vs_camb_mead": _summarize_err(cl_jax_std, cl_camb_150),
        "standalone_jax_vs_camb_tak": _summarize_err(cl_jax_std, cl_camb_150_tak),
        "hybrid_cal_vs_camb_mead_fid": _summarize_err(cl_jax_hyb, cl_camb_150),
        "hybrid_cal_vs_camb_mead_pert": _summarize_err(cl_jax_hyb_pert, cl_camb_150_pert),
        "standalone_jax_vs_camb_mead_pert": _summarize_err(cl_jax_std_pert, cl_camb_150_pert),
    }
    for k_name, v_dict in metrics["dx150_errors_ell10_1500"].items():
        print(f"  {k_name:34s}: {v_dict}", flush=True)

    # Also test shell0 specifically
    s0_hyb_max = float(np.max(np.abs(cl_jax_hyb[0, 0, 10:1501] / cl_camb_150[0, 0, 10:1501] - 1.0)))
    s0_hyb_lo = float(np.max(np.abs(cl_jax_hyb[0, 0, 10:251] / cl_camb_150[0, 0, 10:251] - 1.0)))
    metrics["dx150_shell0"] = {"hyb_max_10_1500": s0_hyb_max, "hyb_max_10_250": s0_hyb_lo}
    print(f"  Shell 0 (z_eff={shells_150[0].zeff:.3f}) hybrid max rel err: ell=10..250={s0_hyb_lo:.4f}, ell=10..1500={s0_hyb_max:.4f}", flush=True)

    # Plot 1: Shell C_ell ratios per shell pair as a function of ell
    ell = np.arange(1, lmax_hi + 1)
    rep_shells = [1, 8, 20, 38]
    colors = ["C0", "C1", "C2", "C3"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharex=True)

    # Panel (a): Auto spectra ratios
    ax = axes[0, 0]
    for s, col in zip(rep_shells, colors):
        lbl = f"s={s} ($z={shells_150[s].zeff:.2f}$)"
        ax.plot(ell, cl_jax_hyb[s, s, 1:] / cl_camb_150[s, s, 1:], color=col, label=f"Hybrid {lbl}")
        ax.plot(ell, cl_jax_std[s, s, 1:] / cl_camb_150[s, s, 1:], "--", color=col, alpha=0.8)
        ax.plot(ell, cl_jax_lim[s, s, 1:] / cl_camb_150[s, s, 1:], ":", color=col, alpha=0.75)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18, label=r"$\pm 1\%$")
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_ylim(0.88, 1.15)
    ax.set_ylabel(r"$C_\ell^{ii} / C_\ell^{ii,\mathrm{CAMB}}$")
    ax.set_title(r"Matter autos $C_\ell^{ii}$ (solid: hybrid, dash: pure-JAX, dot: Limber)")
    ax.legend(ncol=2, loc="upper right")

    # Panel (b): Adjacent cross spectra ratios (|i - j| = 1)
    ax = axes[0, 1]
    for s, col in zip(rep_shells, colors):
        lbl = f"({s},{s+1})"
        sc = np.sqrt(cl_camb_150[s, s, 1:] * cl_camb_150[s + 1, s + 1, 1:])
        r_hyb = cl_jax_hyb[s, s + 1, 1:] / cl_camb_150[s, s + 1, 1:]
        r_std = cl_jax_std[s, s + 1, 1:] / cl_camb_150[s, s + 1, 1:]
        r_lim = cl_jax_lim[s, s + 1, 1:] / cl_camb_150[s, s + 1, 1:]
        # Mask near zero crossings where |C_ij| < 0.02 * sqrt(C_ii C_jj)
        valid = np.abs(cl_camb_150[s, s + 1, 1:]) > 0.02 * sc
        ax.plot(ell[valid], r_hyb[valid], color=col, label=f"Hybrid {lbl}")
        ax.plot(ell[valid], r_std[valid], "--", color=col, alpha=0.8)
        ax.plot(ell[valid], r_lim[valid], ":", color=col, alpha=0.75)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_ylim(0.65, 1.35)
    ax.set_ylabel(r"$C_\ell^{i,i+1} / C_\ell^{i,i+1,\mathrm{CAMB}}$")
    ax.set_title(r"Adjacent cross $C_\ell^{i,i+1}$ (Limber fails worst at low $\ell$)")
    ax.legend(ncol=2, loc="lower right")

    # Panel (c): Next-to-adjacent cross spectra (|i - j| = 2), CS-normalized residual
    ax = axes[1, 0]
    ell_c = np.arange(1, 301)
    for s, col in zip(rep_shells, colors):
        sc = np.sqrt(cl_camb_150[s, s, 1:301] * cl_camb_150[s + 2, s + 2, 1:301])
        ax.plot(ell_c, cl_camb_150[s, s + 2, 1:301] / sc, "-", color=col, alpha=0.4, label=f"CAMB ({s},{s+2})")
        ax.plot(
            ell_c,
            (cl_jax_hyb[s, s + 2, 1:301] - cl_camb_150[s, s + 2, 1:301]) / sc,
            "--",
            color=col,
            label=f"Resid ({s},{s+2})",
        )
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhspan(-0.01, 0.01, color="gray", alpha=0.18)
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(2, 1500)
    ax.set_ylim(-0.06, 0.16)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{i,i+2} / \sqrt{C_\ell^{ii} C_\ell^{jj}}$")
    ax.set_title(r"Next-to-adjacent $C_\ell^{i,i+2}$ (faint: CAMB signal, dash: Hybrid$-$CAMB; Limber$=0$)")
    ax.legend(ncol=2, loc="upper right")

    # Panel (d): Hybrid transferability at perturbed cosmology (Delta Om=+0.02, Delta s8=+0.03, Delta w0=+0.15)
    ax = axes[1, 1]
    for s, col in zip(rep_shells, colors):
        lbl = f"s={s} ($z={shells_150[s].zeff:.2f}$)"
        ax.plot(ell, cl_jax_hyb_pert[s, s, 1:] / cl_camb_150_pert[s, s, 1:], color=col, label=f"Hybrid {lbl}")
        ax.plot(ell, cl_jax_std_pert[s, s, 1:] / cl_camb_150_pert[s, s, 1:], "--", color=col, alpha=0.7)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(2, 1500)
    ax.set_ylim(0.92, 1.08)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{ii}(\theta_{\rm pert}) / C_\ell^{ii,\mathrm{CAMB}}(\theta_{\rm pert})$")
    ax.set_title(r"Perturbed cosmo ($\Delta\Omega_m=+0.02, \Delta\sigma_8=+0.03, \Delta w_0=+0.15$, NO recalib.)")
    ax.legend(ncol=2, loc="lower left")

    fig.suptitle(r"Thin-Shell Matter Angular Power Spectra vs CAMB `mead2020` ($\Delta\chi=150\,\mathrm{Mpc}$, 43 shells to $z=3$)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "shell_cl_ratios_dx150.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # PART 2b: Check dx = 100 Mpc and dx = 200 Mpc (sampling shells)
    # ------------------------------------------------------------------
    print("\n=== Part 2b: Width check at dx = 100 Mpc and dx = 200 Mpc (lmax=300) ===", flush=True)
    width_metrics = {}
    for dx_w in [100.0, 200.0]:
        zb_w = glass.distance_grid(CambCosmology(bg_fid), 0.0, 3.0, dx=dx_w)
        sh_w = glass.linear_windows(zb_w)
        # Subset 8 consecutive shells spanning z ~ 0.3..1.3 (dx=100) or z ~ 0.3..2.5 (dx=200) to keep CAMB fast
        sub_idx = slice(4, min(14, len(sh_w)))
        sh_sub = sh_w[sub_idx]
        cl_c_w, _ = camb_oracle_matter_cls(cosmo_fid, sh_sub, lmax_nl=300, lmax_hi=300, halofit_version="mead2020")
        cl_j_w = np.asarray(
            jax.jit(lambda c: theory.shell_cls(c, sh_sub, 300, matter_type="cb", method="hybrid", ell_limber=250, pk_correction=pk_corr))(cosmo_fid)
        )
        cl_l_w = np.asarray(
            jax.jit(lambda c: theory.shell_cls(c, sh_sub, 300, matter_type="cb", method="limber", pk_correction=pk_corr))(cosmo_fid)
        )
        n_sub = len(sh_sub)
        a_max = max(float(np.max(np.abs(cl_j_w[i, i, 10:] / cl_c_w[i, i, 10:] - 1.0))) for i in range(n_sub))
        a_lim = max(float(np.max(np.abs(cl_l_w[i, i, 10:] / cl_c_w[i, i, 10:] - 1.0))) for i in range(n_sub))
        x_max = max(
            float(np.max(np.abs(cl_j_w[i, i + 1, 10:] - cl_c_w[i, i + 1, 10:]) / np.sqrt(cl_c_w[i, i, 10:] * cl_c_w[i + 1, i + 1, 10:])))
            for i in range(n_sub - 1)
        )
        x_lim = max(
            float(np.max(np.abs(cl_l_w[i, i + 1, 10:] - cl_c_w[i, i + 1, 10:]) / np.sqrt(cl_c_w[i, i, 10:] * cl_c_w[i + 1, i + 1, 10:])))
            for i in range(n_sub - 1)
        )
        width_metrics[f"dx_{int(dx_w)}"] = {
            "n_shells_full": len(sh_w),
            "tested_zeff_range": [float(sh_sub[0].zeff), float(sh_sub[-1].zeff)],
            "hybrid_auto_max_10_300": a_max,
            "hybrid_adj_cs_max_10_300": x_max,
            "limber_auto_max_10_300": a_lim,
            "limber_adj_cs_max_10_300": x_lim,
        }
        print(f"  dx={dx_w:.0f} Mpc: {width_metrics[f'dx_{int(dx_w)}']}", flush=True)
    metrics["width_checks"] = width_metrics

    # ------------------------------------------------------------------
    # PART 3: Derivatives d ln C_ell / d theta vs CAMB Central FD
    # ------------------------------------------------------------------
    print("\n=== Part 3: Derivatives d ln C_ell / d theta vs CAMB central FD ===", flush=True)
    # Use 6 consecutive shells around z ~ 0.4..1.0 (dx=150 Mpc) up to lmax=600 so CAMB FD is exact & fast
    sh_der = shells_150[6:12]
    n_der = len(sh_der)
    lmax_der = 600
    ell_der = np.arange(1, lmax_der + 1)
    # Representative auto (index 2, z~0.65) and adjacent cross (index 2,3)
    s_a, s_b = 2, 3

    param_specs = [
        ("omega_m", 0.3153, 0.005, r"$\Omega_m$"),
        ("sigma_8", 0.811, 0.01, r"$\sigma_8$"),
        ("h", 0.6736, 0.01, r"$h$"),
        ("n_s", 0.9649, 0.01, r"$n_s$"),
        ("w0", -1.0, 0.05, r"$w_0$"),
        ("A_s", 2.1e-9, 0.05e-9, r"$A_s$"),
    ]

    # Fiducial spectra for A_s parameterization too
    cosmo_as_fid = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=None, A_s=2.1e-9, w0=-1.0, m_nu=0.06
    )
    pars_as_fid = build_camb_pars(cosmo_as_fid, halofit_version="mead2020", nonlinear=True, with_mpk=True)
    pk_as_cb = camb.get_matter_power_interpolator(
        pars_as_fid, nonlinear=True, hubble_units=False, k_hunit=False, kmax=30.0, zmax=3.5,
        var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )
    pk_corr_as = theory.calibrate_pk_to_oracle(
        cosmo_as_fid, lambda z_g, k_g: pk_as_cb.P(z_g, k_g, grid=True), z_max=3.5, matter_type="cb"
    )

    deriv_metrics = {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    axes_flat = axes.ravel()

    for ax, (pname, p0, dp, plabel) in zip(axes_flat, param_specs):
        is_as = pname == "A_s"
        c_base = cosmo_as_fid if is_as else cosmo_fid
        corr_use = pk_corr_as if is_as else pk_corr

        def make_c(val):
            kw = {
                "omega_m": c_base.omega_m,
                "omega_b": c_base.omega_b,
                "h": c_base.h,
                "n_s": c_base.n_s,
                "sigma_8": c_base.sigma_8,
                "A_s": c_base.A_s,
                "w0": c_base.w0,
                "m_nu": c_base.m_nu,
            }
            kw[pname] = val
            return theory.Cosmology(**kw)

        # CAMB central FD with converged AccuracyBoost=2 (both mead2020 and takahashi!)
        def _camb_fd(hf_ver):
            pp = build_camb_pars(make_c(p0 + dp), halofit_version=hf_ver, nonlinear=True)
            pm = build_camb_pars(make_c(p0 - dp), halofit_version=hf_ver, nonlinear=True)
            p_0 = build_camb_pars(c_base, halofit_version=hf_ver, nonlinear=True)
            for p_item in (pp, pm, p_0):
                p_item.Accuracy.AccuracyBoost = 1.5
            c0_m = glass_cls_to_mat(glass.ext.camb.matter_cls(p_0, lmax_der, sh_der, limber=True, limber_lmin=100), n_der, lmax_der)
            cp_m = glass_cls_to_mat(glass.ext.camb.matter_cls(pp, lmax_der, sh_der, limber=True, limber_lmin=100), n_der, lmax_der)
            cm_m = glass_cls_to_mat(glass.ext.camb.matter_cls(pm, lmax_der, sh_der, limber=True, limber_lmin=100), n_der, lmax_der)
            return (
                (cp_m[s_a, s_a, 1:] - cm_m[s_a, s_a, 1:]) / (2.0 * dp * c0_m[s_a, s_a, 1:]),
                (cp_m[s_a, s_b, 1:] - cm_m[s_a, s_b, 1:]) / (2.0 * dp * c0_m[s_a, s_b, 1:]),
            )

        dln_camb_auto, dln_camb_adj = _camb_fd("mead2020")
        dln_ctak_auto, _ = _camb_fd("takahashi")

        # JAX jacfwd (both hybrid and standalone)
        def fn_hyb(val):
            return theory.shell_cls(make_c(val), sh_der, lmax_der, matter_type="cb", method="hybrid", ell_limber=250, pk_correction=corr_use)

        def fn_std(val):
            return theory.shell_cls(make_c(val), sh_der, lmax_der, matter_type="cb", method="hybrid", ell_limber=250)

        val_j0 = jnp.asarray(p0, dtype=jnp.float64)
        cl_h0, dcl_h = jax.jvp(fn_hyb, (val_j0,), (jnp.asarray(1.0, dtype=jnp.float64),))
        cl_s0, dcl_s = jax.jvp(fn_std, (val_j0,), (jnp.asarray(1.0, dtype=jnp.float64),))
        cl_h0, dcl_h = np.asarray(cl_h0), np.asarray(dcl_h)
        cl_s0, dcl_s = np.asarray(cl_s0), np.asarray(dcl_s)

        # Verify JAX AD vs JAX central FD
        eps_j = 1e-6 * abs(p0)
        fd_j = (np.asarray(fn_hyb(p0 + eps_j)) - np.asarray(fn_hyb(p0 - eps_j))) / (2.0 * eps_j)
        ad_vs_fd = float(np.max(np.abs(dcl_h[s_a, s_a, 10:] - fd_j[s_a, s_a, 10:]) / np.maximum(np.abs(fd_j[s_a, s_a, 10:]), 1e-30)))

        dln_hyb_auto = dcl_h[s_a, s_a, 1:] / cl_h0[s_a, s_a, 1:]
        dln_std_auto = dcl_s[s_a, s_a, 1:] / cl_s0[s_a, s_a, 1:]
        dln_hyb_adj = dcl_h[s_a, s_b, 1:] / cl_h0[s_a, s_b, 1:]

        # Multiply by |p0| to plot dimensionless d ln C_ell / d ln |theta|
        scale_p = abs(p0)
        m_hi = (ell_der >= 10) & (ell_der <= 600)
        ref_scale = float(np.max(np.abs(scale_p * dln_camb_auto[m_hi])))
        nrmse_mead = float(np.sqrt(np.mean((scale_p * (dln_hyb_auto[m_hi] - dln_camb_auto[m_hi])) ** 2)) / ref_scale)
        nrmse_tak = float(np.sqrt(np.mean((scale_p * (dln_std_auto[m_hi] - dln_ctak_auto[m_hi])) ** 2)) / ref_scale)

        deriv_metrics[pname] = {
            "jax_ad_vs_jax_fd_max_rel": ad_vs_fd,
            "hybrid_vs_camb_mead_nrmse": nrmse_mead,
            "standalone_vs_camb_tak_nrmse": nrmse_tak,
            "camb_mead_l100": float(scale_p * dln_camb_auto[99]),
            "camb_tak_l100": float(scale_p * dln_ctak_auto[99]),
            "hybrid_l100": float(scale_p * dln_hyb_auto[99]),
            "standalone_l100": float(scale_p * dln_std_auto[99]),
        }
        print(
            f"  d ln C / d ln|{pname:7s}| @ l=100: mead={scale_p*dln_camb_auto[99]:+.4f}, "
            f"tak={scale_p*dln_ctak_auto[99]:+.4f}, Hyb={scale_p*dln_hyb_auto[99]:+.4f} "
            f"(NRMSE vs mead={100*nrmse_mead:.1f}%, vs tak={100*nrmse_tak:.1f}%, AD-FD={ad_vs_fd:.1e})",
            flush=True,
        )

        ax.plot(ell_der[9:], scale_p * dln_camb_auto[9:], "k-", label="CAMB mead2020 FD")
        ax.plot(ell_der[9:], scale_p * dln_ctak_auto[9:], "C3-.", alpha=0.85, label="CAMB takahashi FD")
        ax.plot(ell_der[9:], scale_p * dln_hyb_auto[9:], "C0--", label="JAX Hybrid AD (auto)")
        ax.plot(ell_der[9:], scale_p * dln_std_auto[9:], "C1:", label="JAX Standalone AD")
        ax.plot(ell_der[29:], scale_p * dln_camb_adj[29:], color="0.55", ls="-", alpha=0.7, label="CAMB mead FD (adj)")
        ax.plot(ell_der[29:], scale_p * dln_hyb_adj[29:], "C2--", alpha=0.85, label="JAX Hybrid AD (adj)")
        ax.set_xscale("log")
        ax.set_title(f"{plabel} (NRMSE vs mead: {100*nrmse_mead:.1f}%, vs tak: {100*nrmse_tak:.1f}%)")
        if ax in axes[1]:
            ax.set_xlabel(r"Multipole $\ell$")
        if ax in axes[:, 0]:
            ax.set_ylabel(r"$|\theta_0|\,\partial \ln C_\ell / \partial \theta$")
    axes_flat[0].legend(loc="best")
    fig.suptitle(
        rf"Log-Derivatives $|\theta_0|\,\partial \ln C_\ell / \partial \theta$ vs CAMB Finite Differences (shell $z_{{\rm eff}}={sh_der[s_a].zeff:.2f}$)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "parameter_derivatives.png")
    plt.close(fig)
    metrics["derivatives"] = deriv_metrics

    # ------------------------------------------------------------------
    # PART 4: Impact of Shell-C_ell Residuals on a Lognormal Realization's Convergence Spectrum
    # ------------------------------------------------------------------
    print("\n=== Part 4: Impact on Lognormal Realization Convergence Spectrum (nside=256, lmax=512) ===", flush=True)
    # Use dx=200 Mpc out to z=3.0 (32 shells, matching UNIONS 2D painted mock) at nside=256, lmax=512
    zb_200 = glass.distance_grid(CambCosmology(bg_fid), 0.0, 3.0, dx=200.0)
    shells_200 = glass.linear_windows(zb_200)
    n_s200 = len(shells_200)
    nside = 256
    lmax_sim = 512
    ncorr = 3
    print(f"  dx=200 Mpc -> {n_s200} shells, nside={nside}, lmax={lmax_sim}, ncorr={ncorr}", flush=True)

    # Smail-like UNIONS/Euclid source n(z) peaking around z ~ 0.75, zero at z >= 2.8
    z_nz = np.linspace(0.0, 3.0, 601)
    nz_raw = (z_nz**2) * np.exp(-((z_nz / 0.55) ** 1.5)) * (z_nz <= 2.8)
    nz_raw /= np.trapezoid(nz_raw, z_nz)
    src_w = np.asarray(glass.partition(z_nz, nz_raw, shells_200), dtype=np.float64)
    src_w /= np.sum(src_w)

    # Exact Born weights matrix W[source_shell, lens_shell] -> projected transfer t_i = sum_s src_w[s] W[s, i]
    z_eff_200 = np.array([sh.zeff for sh in shells_200], dtype=np.float64)
    w_lens_200 = np.array(
        [float(lensing.shell_lensing_weight(sh.za, sh.wa, sh.zeff)) for sh in shells_200], dtype=np.float64
    )
    chi_dimless = np.asarray(theory.comoving_distance(cosmo_fid, jnp.asarray(z_eff_200))) / (
        theory.C_KMS / (100.0 * cosmo_fid.h)
    )
    h_over_h0_200 = np.asarray(theory.hubble_e(cosmo_fid, jnp.asarray(z_eff_200)))
    wmat_born = np.asarray(
        lensing.born_weights_matrix(
            jnp.asarray(z_eff_200),
            jnp.asarray(w_lens_200),
            jnp.asarray(chi_dimless),
            jnp.asarray(h_over_h0_200),
            cosmo_fid.omega_m,
        )
    )
    t_kappa = src_w @ wmat_born  # (n_s200,) linear transfer from matter shells to projected kappa

    # Compute shell C_ells for all 4 routes (using converged AccuracyBoost=1.5, lmin=100 CAMB oracle!)
    cl_c200, _ = camb_oracle_matter_cls(
        cosmo_fid, shells_200, lmax_nl=250, lmax_hi=lmax_sim, halofit_version="mead2020", limber_lmin_hi=100, accuracy_boost=1.5
    )
    cl_hyb200 = np.asarray(
        jax.jit(lambda c: theory.shell_cls(c, shells_200, lmax_sim, matter_type="cb", method="hybrid", ell_limber=350, pk_correction=pk_corr))(cosmo_fid)
    )
    cl_std200 = np.asarray(
        jax.jit(lambda c: theory.shell_cls(c, shells_200, lmax_sim, matter_type="cb", method="hybrid", ell_limber=350))(cosmo_fid)
    )
    cl_lim200 = np.asarray(
        jax.jit(lambda c: theory.shell_cls(c, shells_200, lmax_sim, matter_type="cb", method="limber", pk_correction=pk_corr))(cosmo_fid)
    )

    def _band_and_proj(cl_mat):
        banded = np.zeros_like(cl_mat)
        for i in range(n_s200):
            for j in range(max(0, i - ncorr), min(n_s200, i + ncorr + 1)):
                banded[i, j] = cl_mat[i, j]
        cl_kk = np.einsum("i,j,ijl->l", t_kappa, t_kappa, banded)
        return banded, cl_kk

    b_camb, cl_kk_camb_th = _band_and_proj(cl_c200)
    b_hyb, cl_kk_hyb_th = _band_and_proj(cl_hyb200)
    b_std, cl_kk_std_th = _band_and_proj(cl_std200)
    b_lim, cl_kk_lim_th = _band_and_proj(cl_lim200)

    # Regularize Gaussian spectra gently if needed (shrink off-diagonal only where min eig < 1e-4*diag)
    def _solve_and_reg(cl_banded):
        gls = np.asarray(
            lognormal.solve_gaussian_spectra(jnp.asarray(cl_banded), ncorr=ncorr, cltol=1e-9, nthreads=4)
        )
        # Ensure strict PD per ell for Cholesky/iternorm
        for l_idx in range(1, lmax_sim + 1):
            g = gls[:, :, l_idx]
            d = np.sqrt(np.maximum(np.diag(g), 1e-30))
            corr_m = g / np.outer(d, d)
            eigs = np.linalg.eigvalsh(corr_m)
            if eigs[0] < 1e-3:
                alpha = (1.0 - 1e-3) / (1.0 - eigs[0])
                corr_reg = alpha * corr_m + (1.0 - alpha) * np.eye(n_s200)
                gls[:, :, l_idx] = corr_reg * np.outer(d, d)
        return gls

    gls_camb = _solve_and_reg(b_camb)
    gls_hyb = _solve_and_reg(b_hyb)
    gls_std = _solve_and_reg(b_std)
    gls_lim = _solve_and_reg(b_lim)

    # Run N_ens = 10 PAIRED lognormal + Born convergence realizations (identical white-noise latents!)
    n_ens = 10
    n_real = 2 * sht.nalm(lmax_sim) - lmax_sim - 1
    t_kappa_j = jnp.asarray(t_kappa)

    @jax.jit
    def realize_kappa_cl(gls_j, latents):
        alms = lognormal.correlate_latents(gls_j, latents, lmax=lmax_sim, ncorr=ncorr)
        vars_j = lognormal.cl2var(jnp.diagonal(gls_j, axis1=0, axis2=1).T)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(alms, vars_j, nside, lmax=lmax_sim, nthreads=4)
        kappa_proj = jnp.einsum("s,sp->p", t_kappa_j, deltas)
        k_alm = sht.map2alm(kappa_proj, lmax_sim, spin=0, niter=3, nthreads=4)
        return sht.alm2cl(k_alm, lmax=lmax_sim), kappa_proj

    gls_dict = {
        "camb": jnp.asarray(gls_camb),
        "hybrid": jnp.asarray(gls_hyb),
        "standalone": jnp.asarray(gls_std),
        "limber": jnp.asarray(gls_lim),
    }
    ens_cl = {k: np.zeros((n_ens, lmax_sim + 1)) for k in gls_dict}
    map_rms_rel = {k: [] for k in ("hybrid", "standalone", "limber")}

    for r in range(n_ens):
        rng = np.random.default_rng(4200 + r)
        z_lat = jnp.asarray(rng.standard_normal((n_s200, n_real)))
        k_ref_map = None
        for name, gls_j in gls_dict.items():
            cl_k, k_map = realize_kappa_cl(gls_j, z_lat)
            ens_cl[name][r] = np.asarray(cl_k)
            if name == "camb":
                k_ref_map = np.asarray(k_map)
            else:
                km = np.asarray(k_map)
                map_rms_rel[name].append(float(np.sqrt(np.mean((km - k_ref_map) ** 2)) / np.sqrt(np.mean(k_ref_map**2))))

    edges = np.unique(np.round(np.geomspace(10, lmax_sim + 1, 16)).astype(int))
    edges = np.concatenate([[2, 6], edges])

    def _paired_binned_ratio(cl_a, cl_b):
        ba = np.stack([bin_cl(x, edges)[1] for x in cl_a])
        bb = np.stack([bin_cl(x, edges)[1] for x in cl_b])
        ells_b, _ = bin_cl(cl_a[0], edges)
        ratios = ba / bb
        return ells_b, np.mean(ratios, axis=0), np.std(ratios, axis=0, ddof=1) / np.sqrt(len(ratios))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ell_s = np.arange(2, lmax_sim + 1)

    # Left: Exact Born-projected theory ratio C_ell^{kk} / C_ell^{kk, CAMB}
    ax = axes[0]
    ax.plot(ell_s, cl_kk_hyb_th[2:] / cl_kk_camb_th[2:], "C0-", label="Hybrid (CAMB-cal + JAX FFTLog/Limber)")
    ax.plot(ell_s, cl_kk_std_th[2:] / cl_kk_camb_th[2:], "C1--", label="Standalone pure-JAX (EH98 + Takahashi)")
    ax.plot(ell_s, cl_kk_lim_th[2:] / cl_kk_camb_th[2:], "C2:", label="Pure Limber (exact CAMB $P_{\\rm nl}$)")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18, label=r"$\pm 1\%$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{\kappa\kappa,\mathrm{CAMB}}$")
    ax.set_title(r"Projected Born convergence theory ($n(z)$ Smail, $z_{\rm med}\approx 0.8$)")
    ax.set_ylim(0.88, 1.12)
    ax.legend(loc="lower left")

    # Right: Paired real lognormal realization convergence spectrum ratios (cosmic variance cancelled!)
    ax = axes[1]
    for name, col, fmt, lbl in [
        ("hybrid", "C0", "o-", "Hybrid (paired realizations)"),
        ("standalone", "C1", "s--", "Standalone pure-JAX (paired)"),
        ("limber", "C2", "^:", "Pure Limber (paired)"),
    ]:
        eb, rm, re = _paired_binned_ratio(ens_cl[name], ens_cl["camb"])
        ax.errorbar(eb, rm, yerr=re, fmt=fmt, color=col, ms=4, capsize=2.5, label=lbl)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Realized $\hat{C}_\ell^{\kappa\kappa} / \hat{C}_\ell^{\kappa\kappa,\mathrm{CAMB}}$")
    ax.set_title(f"Paired lognormal realizations (nside={nside}, lmax={lmax_sim}, N={n_ens})")
    ax.set_ylim(0.88, 1.12)
    ax.legend(loc="lower left")

    fig.suptitle(r"Impact of Shell-$C_\ell$ Residuals on Born Convergence Power Spectrum (32 shells, $\Delta\chi=200\,\mathrm{Mpc}$)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "convergence_realization_impact.png")
    plt.close(fig)

    m_k10 = np.arange(lmax_sim + 1) >= 10
    metrics["convergence_impact"] = {
        "theory_max_rel_ell10_512": {
            "hybrid": float(np.max(np.abs(cl_kk_hyb_th[m_k10] / cl_kk_camb_th[m_k10] - 1.0))),
            "standalone": float(np.max(np.abs(cl_kk_std_th[m_k10] / cl_kk_camb_th[m_k10] - 1.0))),
            "limber": float(np.max(np.abs(cl_kk_lim_th[m_k10] / cl_kk_camb_th[m_k10] - 1.0))),
        },
        "theory_max_rel_ell2_10": {
            "hybrid": float(np.max(np.abs(cl_kk_hyb_th[2:11] / cl_kk_camb_th[2:11] - 1.0))),
            "standalone": float(np.max(np.abs(cl_kk_std_th[2:11] / cl_kk_camb_th[2:11] - 1.0))),
            "limber": float(np.max(np.abs(cl_kk_lim_th[2:11] / cl_kk_camb_th[2:11] - 1.0))),
        },
        "paired_realization_max_rel_ell10_512": {
            name: float(np.max(np.abs(_paired_binned_ratio(ens_cl[name], ens_cl["camb"])[1][2:] - 1.0)))
            for name in ("hybrid", "standalone", "limber")
        },
        "paired_map_rms_rel": {k: float(np.mean(v)) for k, v in map_rms_rel.items()},
    }
    print(f"  Convergence impact: {metrics['convergence_impact']}", flush=True)

    (RESULTS_DIR / "theory_validation.json").write_text(json.dumps(metrics, indent=2))
    print("\nSaved validation/results/theory_validation.json and all 4 plots under docs/figures/!", flush=True)


if __name__ == "__main__":
    main()
