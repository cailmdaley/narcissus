"""Validate cloelib@cmbx P(k,z) source plugged into narcissus.cosmology.theory.shell_cls_from_pk.

Compares cloelib@cmbx (CosmoPower-JAX wCDM + HMcode-2020 feedback response) against
CAMB (mead2020 and mead2020_feedback) and our fiducial-calibrated hybrid route on:
  1. 3D P(k, z) accuracy (LCDM, w0=-0.85, m_nu=0.12; PPF vs fluid; total vs cb)
  2. Thin-shell C_ell^{ij} (dx = 150 Mpc, 43 shells to z = 3, lmax = 1500) at fiducial
     and perturbed cosmology (Delta Om=+0.02, Delta s8=+0.03, Delta w0=+0.15)
  3. Parameter derivatives d ln C_ell / d theta (JAX AD under jit vs CAMB mead2020 FD)
  4. Cost per call (compile, forward, value_and_grad) for float64 vs float32 networks
  5. Summary comparison figure: docs/figures/cloelib_vs_hybrid.png
"""

from __future__ import annotations

import json
import sys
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

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_camb_pars(
    cosmo: theory.Cosmology,
    *,
    halofit_version: str = "mead2020",
    log10_T_AGN: float = 7.8,
    nonlinear: bool = True,
    dark_energy_model: str = "ppf",
    kmax: float = 20.0,
):
    h = float(cosmo.h)
    om = float(cosmo.omega_m)
    ob = float(cosmo.omega_b)
    mnu = float(cosmo.m_nu)
    w0 = float(cosmo.w0)
    ns = float(cosmo.n_s)
    n_mnu = 1 if mnu > 0.0 else 0

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100.0 * h, ombh2=ob * h**2, omch2=(om - ob) * h**2, mnu=mnu, num_massive_neutrinos=n_mnu, omk=0.0)
    oc = om - ob - pars.omeganu
    pars.set_cosmology(H0=100.0 * h, ombh2=ob * h**2, omch2=oc * h**2, mnu=mnu, num_massive_neutrinos=n_mnu, omk=0.0)
    pars.set_dark_energy(w=w0, wa=0.0, dark_energy_model=dark_energy_model)
    as_seed = 2.1e-9 if cosmo.A_s is None else float(cosmo.A_s)
    pars.InitPower.set_params(As=as_seed, ns=ns)
    if nonlinear:
        pars.NonLinear = camb.model.NonLinear_both
        if halofit_version == "mead2020_feedback":
            pars.NonLinearModel.set_params(halofit_version="mead2020_feedback", HMCode_logT_AGN=log10_T_AGN)
        else:
            pars.NonLinearModel.set_params(halofit_version=halofit_version)
    else:
        pars.NonLinear = camb.model.NonLinear_none
    pars.set_matter_power(redshifts=[0.0], kmax=kmax, nonlinear=nonlinear)
    if cosmo.sigma_8 is not None:
        s8_cur = float(camb.get_results(pars).get_sigma8_0())
        ip = camb.InitialPowerLaw()
        ip.set_params(As=as_seed * (float(cosmo.sigma_8) / s8_cur) ** 2, ns=ns)
        pars.InitPower = ip
    return pars


def glass_cls_to_mat(cls_list, n_shells: int, lmax: int) -> np.ndarray:
    mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i, j, cl in glass.enumerate_spectra(cls_list):
        n = min(len(cl), lmax + 1)
        mat[i, j, :n] = cl[:n]
        mat[j, i, :n] = cl[:n]
    return mat


def camb_pk_grid(
    cosmo: theory.Cosmology,
    zs: np.ndarray,
    ks: np.ndarray,
    *,
    halofit_version: str = "mead2020",
    log10_T_AGN: float = 7.8,
    nonlinear: bool = True,
    var: str = "delta_tot",
    dark_energy_model: str = "ppf",
) -> np.ndarray:
    kmax_camb = max(float(np.max(ks)) * 2.0, 20.0)
    pars = build_camb_pars(
        cosmo,
        halofit_version=halofit_version,
        log10_T_AGN=log10_T_AGN,
        nonlinear=nonlinear,
        dark_energy_model=dark_energy_model,
        kmax=kmax_camb,
    )
    pars.set_matter_power(redshifts=list(zs), kmax=kmax_camb, nonlinear=nonlinear)
    res = camb.get_results(pars)
    interp = res.get_matter_power_interpolator(
        nonlinear=nonlinear, hubble_units=False, k_hunit=False, var1=var, var2=var, extrap_kmax=100.0
    )
    return np.asarray([interp.P(float(z), ks) for z in zs], dtype=np.float64)


def shell_err_summary(cl_test: np.ndarray, cl_ref: np.ndarray, l_lo: int = 10, l_hi: int | None = None) -> dict:
    n_s = cl_ref.shape[0]
    sl = slice(l_lo, l_hi)
    auto_errs, adj_cs_errs, adj_rel_errs, lag2_cs_errs = [], [], [], []
    for i in range(1, n_s):
        auto_errs.append(float(np.max(np.abs(cl_test[i, i, sl] / cl_ref[i, i, sl] - 1.0))))
        if i + 1 < n_s:
            sc = np.sqrt(cl_ref[i, i, sl] * cl_ref[i + 1, i + 1, sl])
            adj_cs_errs.append(float(np.max(np.abs(cl_test[i, i + 1, sl] - cl_ref[i, i + 1, sl]) / sc)))
            sig = np.abs(cl_ref[i, i + 1, sl]) > 0.05 * sc
            if np.any(sig):
                adj_rel_errs.append(
                    float(np.max(np.abs(cl_test[i, i + 1, sl][sig] / cl_ref[i, i + 1, sl][sig] - 1.0)))
                )
        if i + 2 < n_s:
            l2_hi = min(251, cl_ref.shape[2]) if l_hi is None else min(251, l_hi)
            sl2 = slice(l_lo, l2_hi)
            sc2 = np.sqrt(cl_ref[i, i, sl2] * cl_ref[i + 2, i + 2, sl2])
            lag2_cs_errs.append(float(np.max(np.abs(cl_test[i, i + 2, sl2] - cl_ref[i, i + 2, sl2]) / sc2)))
    return {
        "auto_max": float(np.max(auto_errs)),
        "auto_median": float(np.median(auto_errs)),
        "adj_cs_max": float(np.max(adj_cs_errs)),
        "adj_rel_max": float(np.max(adj_rel_errs)) if adj_rel_errs else 0.0,
        "lag2_cs_max": float(np.max(lag2_cs_errs)) if lag2_cs_errs else 0.0,
    }


def time_call(fn, arg, n_rep: int = 5) -> dict:
    """Compile time and mean run time of `fn(arg)`, blocking on every output leaf."""
    t0 = time.perf_counter()
    jax.block_until_ready(fn(arg))
    t_comp = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n_rep):
        jax.block_until_ready(fn(arg))
    return {"compile_s": t_comp, "run_s": (time.perf_counter() - t0) / n_rep, "n_rep": n_rep}


def time_shell_cls(cosmo, shells, lmax: int) -> dict:
    """Forward and value_and_grad cost of 43-shell `cloelib` shell spectra at the fiducial cosmology."""
    pk_mead = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020", matter_type="cb", model="wcdm", cast_float32=False)
    pk_fb = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", matter_type="cb", model="wcdm", log10_T_AGN=7.8, cast_float32=False)

    def cls(c, pk):
        return theory.shell_cls_from_pk(c, shells, lmax, pk, method="hybrid", ell_limber=400)

    out = {
        "cloelib_mead2020_f64": time_call(jax.jit(lambda c: cls(c, pk_mead)), cosmo),
        "cloelib_feedback_f64": time_call(jax.jit(lambda c: cls(c, pk_fb)), cosmo),
        "cloelib_feedback_f64_43shells_val_and_grad": time_call(
            jax.jit(jax.value_and_grad(lambda c: jnp.sum(cls(c, pk_fb)))), cosmo
        ),
    }
    for name, t in out.items():
        print(f"  Timing {name:44s}: compile={t['compile_s']:.2f}s, run={t['run_s']:.3f}s (mean of {t['n_rep']})", flush=True)
    return out


def main():
    timing_only = "--timing-only" in sys.argv
    cosmo_fid = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06
    )
    pars_fid = build_camb_pars(cosmo_fid, halofit_version="mead2020", nonlinear=True)
    res_fid = camb.get_results(pars_fid)
    s8_fid = float(res_fid.get_sigma8_0())

    # Perturbed cosmology (matching validate_theory.py: Delta Om=+0.02, Delta s8=+0.03, Delta w0=+0.15)
    cosmo_pert = theory.Cosmology(
        omega_m=0.3353, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=s8_fid + 0.03, A_s=None, w0=-0.85, m_nu=0.06
    )
    if timing_only:
        bg = camb.get_background(pars_fid)
        shells = glass.linear_windows(glass.distance_grid(CambCosmology(bg), 0.0, 3.0, dx=150.0))
        print(f"=== Timing only: {len(shells)} shells, lmax=1500, {jax.device_count()} device(s) ===", flush=True)
        print(json.dumps(time_shell_cls(cosmo_fid, shells, 1500)), flush=True)
        return

    # ------------------------------------------------------------------
    # PART 1: Diagnose w0=-0.85 and m_nu=0.12 3D P(k,z) accuracy vs CAMB
    # ------------------------------------------------------------------
    print("=== Part 1: 3D P(k, z) check (PPF vs fluid, w0, m_nu, total vs cb) ===", flush=True)
    z_chk = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    k_chk = np.geomspace(1e-4, 5.0, 100)

    pk_cloe_fb_tot = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", matter_type="total")
    pk_cloe_fb_cb = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", matter_type="cb")
    pk_cloe_mead_tot = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020", matter_type="total")
    pk_cloe_mead_cb = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020", matter_type="cb")
    pk_cloe_lin_tot = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="linear", matter_type="total")
    pk_cloe_hf_tot = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="halofit", matter_type="total")

    pk_diag = {}
    cases = [
        ("fid_lcdm", cosmo_fid, "ppf"),
        ("w0_m085_ppf", theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-0.85, m_nu=0.06), "ppf"),
        ("w0_m085_fluid", theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-0.85, m_nu=0.06), "fluid"),
        ("mnu_012_ppf", theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.12), "ppf"),
        ("pert_3param_ppf", cosmo_pert, "ppf"),
    ]
    for label, c, de_mod in cases:
        p_c_fb = camb_pk_grid(c, z_chk, k_chk, halofit_version="mead2020_feedback", var="delta_tot", dark_energy_model=de_mod)
        p_c_mead = camb_pk_grid(c, z_chk, k_chk, halofit_version="mead2020", var="delta_tot", dark_energy_model=de_mod)
        p_e_fb = np.asarray(jax.jit(pk_cloe_fb_tot)(c, jnp.asarray(k_chk), jnp.asarray(z_chk)))
        p_e_mead = np.asarray(jax.jit(pk_cloe_mead_tot)(c, jnp.asarray(k_chk), jnp.asarray(z_chk)))
        err_fb = np.abs(p_e_fb / p_c_fb - 1.0)
        err_mead = np.abs(p_e_mead / p_c_mead - 1.0)
        m_sub = k_chk >= 1e-3
        i_max_fb = np.unravel_index(np.argmax(err_fb), err_fb.shape)
        i_max_mead = np.unravel_index(np.argmax(err_mead), err_mead.shape)
        pk_diag[label] = {
            "fb_max_all": float(err_fb.max()),
            "fb_max_k1e3": float(err_fb[:, m_sub].max()),
            "fb_worst_zk": [float(z_chk[i_max_fb[0]]), float(k_chk[i_max_fb[1]])],
            "mead_max_all": float(err_mead.max()),
            "mead_max_k1e3": float(err_mead[:, m_sub].max()),
            "mead_worst_zk": [float(z_chk[i_max_mead[0]]), float(k_chk[i_max_mead[1]])],
        }
        print(
            f"  {label:16s}: fb max(all)={err_fb.max():.4%} @ (z={z_chk[i_max_fb[0]]:.1f},k={k_chk[i_max_fb[1]]:.1e}), "
            f"max(k>=1e-3)={err_fb[:, m_sub].max():.4%} | "
            f"mead max(all)={err_mead.max():.4%}, max(k>=1e-3)={err_mead[:, m_sub].max():.4%}",
            flush=True,
        )

    # Also record linear & halofit fiducial accuracy
    p_c_lin = camb_pk_grid(cosmo_fid, z_chk, k_chk, nonlinear=False, var="delta_tot")
    p_c_hf = camb_pk_grid(cosmo_fid, z_chk, k_chk, halofit_version="takahashi", var="delta_tot")
    p_e_lin = np.asarray(jax.jit(pk_cloe_lin_tot)(cosmo_fid, jnp.asarray(k_chk), jnp.asarray(z_chk)))
    p_e_hf = np.asarray(jax.jit(pk_cloe_hf_tot)(cosmo_fid, jnp.asarray(k_chk), jnp.asarray(z_chk)))
    pk_diag["fid_linear_max"] = float(np.max(np.abs(p_e_lin / p_c_lin - 1.0)))
    pk_diag["fid_halofit_max"] = float(np.max(np.abs(p_e_hf / p_c_hf - 1.0)))
    print(f"  fid linear max={pk_diag['fid_linear_max']:.4%}, halofit max={pk_diag['fid_halofit_max']:.4%}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Thin-shell C_ell (dx = 150 Mpc, 43 shells to z = 3, lmax = 1500)
    # ------------------------------------------------------------------
    print("\n=== Part 2: 43 thin shells (dx=150 Mpc, z<=3, lmax=1500) vs CAMB ===", flush=True)
    lmax_150 = 1500
    bg_fid = camb.get_background(pars_fid)
    zb_150 = glass.distance_grid(CambCosmology(bg_fid), 0.0, 3.0, dx=150.0)
    shells_150 = glass.linear_windows(zb_150)
    n_s150 = len(shells_150)

    cache_path = RESULTS_DIR / "camb_oracle_dx150_acc15.npz"
    if cache_path.exists():
        d_c = np.load(cache_path)
        cl_camb_fid = d_c["cl_camb_mead"]
        cl_camb_pert_fluid = d_c["cl_camb_pert"]
        print(f"  Loaded cached CAMB oracle from {cache_path}", flush=True)
    else:
        raise FileNotFoundError(f"Expected cached CAMB oracle at {cache_path}")

    # Also compute CAMB perturbed with PPF (to compare apples-to-apples with Euclid DR1 wCDM emulator)
    pars_pert_ppf = build_camb_pars(cosmo_pert, halofit_version="mead2020", nonlinear=True, dark_energy_model="ppf")
    pars_pert_ppf.Accuracy.AccuracyBoost = 1.5
    t0 = time.perf_counter()
    cl_camb_pert_ppf = glass_cls_to_mat(
        glass.ext.camb.matter_cls(pars_pert_ppf, lmax_150, shells_150, limber=True, limber_lmin=100),
        n_s150,
        lmax_150,
    )
    print(f"  CAMB pert (PPF, 43 shells, lmax=1500) time: {time.perf_counter()-t0:.1f}s", flush=True)

    # Also compute CAMB fiducial mead2020_feedback (log10_T_AGN=7.8) for direct feedback comparison
    pars_fb_fid = build_camb_pars(cosmo_fid, halofit_version="mead2020_feedback", log10_T_AGN=7.8, nonlinear=True)
    pars_fb_fid.Accuracy.AccuracyBoost = 1.5
    cl_camb_fb_fid = glass_cls_to_mat(
        glass.ext.camb.matter_cls(pars_fb_fid, lmax_150, shells_150, limber=True, limber_lmin=100),
        n_s150,
        lmax_150,
    )

    # Build hybrid calibration (same as validate_theory.py) for head-to-head comparison
    pk_interp_cb = camb.get_matter_power_interpolator(
        pars_fid, nonlinear=True, hubble_units=False, k_hunit=False,
        kmax=30.0, zmax=3.2, var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )
    corr_cb = theory.calibrate_pk_to_oracle(
        cosmo_fid, lambda z_g, k_g: pk_interp_cb.P(z_g, k_g, grid=True), z_max=3.2, matter_type="cb"
    )
    fn_hybrid = jax.jit(
        lambda c: theory.shell_cls(c, shells_150, lmax_150, matter_type="cb", method="hybrid", ell_limber=400, pk_correction=corr_cb)
    )
    cl_hyb_fid = np.asarray(fn_hybrid(cosmo_fid))
    cl_hyb_pert = np.asarray(fn_hybrid(cosmo_pert))

    # cloelib@cmbx sources: mead2020 (no CAMB calib), mead2020 (with CAMB ref), mead2020_feedback
    pk_cloe_mead_cb_64 = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020", matter_type="cb", model="wcdm", cast_float32=False)
    pk_cloe_mead_cb_32 = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020", matter_type="cb", model="wcdm", cast_float32=True)
    pk_cloe_fb_cb_64 = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", matter_type="cb", model="wcdm", log10_T_AGN=7.8, cast_float32=False)
    pk_cloe_fb_cb_32 = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", matter_type="cb", model="wcdm", log10_T_AGN=7.8, cast_float32=True)

    fn_cloe_mead_64 = jax.jit(lambda c: theory.shell_cls_from_pk(c, shells_150, lmax_150, pk_cloe_mead_cb_64, method="hybrid", ell_limber=400))
    fn_cloe_mead_32 = jax.jit(lambda c: theory.shell_cls_from_pk(c, shells_150, lmax_150, pk_cloe_mead_cb_32, method="hybrid", ell_limber=400))
    fn_cloe_fb_64 = jax.jit(lambda c: theory.shell_cls_from_pk(c, shells_150, lmax_150, pk_cloe_fb_cb_64, method="hybrid", ell_limber=400))
    fn_cloe_fb_32 = jax.jit(lambda c: theory.shell_cls_from_pk(c, shells_150, lmax_150, pk_cloe_fb_cb_32, method="hybrid", ell_limber=400))

    timings = {}
    for name, fn in [
        ("hybrid_calibrated", fn_hybrid),
        ("cloelib_mead2020_f64", fn_cloe_mead_64),
        ("cloelib_mead2020_f32", fn_cloe_mead_32),
        ("cloelib_feedback_f64", fn_cloe_fb_64),
        ("cloelib_feedback_f32", fn_cloe_fb_32),
    ]:
        t0 = time.perf_counter()
        out = fn(cosmo_fid)
        out.block_until_ready()
        t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        n_rep = 3
        for _ in range(n_rep):
            out = fn(cosmo_fid)
            out.block_until_ready()
        t_run = (time.perf_counter() - t0) / n_rep
        timings[name] = {"compile_s": t_comp, "run_s": t_run}
        print(f"  Timing {name:24s}: compile={t_comp:.2f}s, run={t_run:.3f}s", flush=True)

    # Also measure isolated P(k,z) table time (48 z x 800 k) & full value_and_grad time (43 shells, lmax=1500)
    for name, pk_src in [
        ("pk_table_feedback_f64", pk_cloe_fb_cb_64),
        ("pk_table_feedback_f32", pk_cloe_fb_cb_32),
        ("pk_table_mead2020_f64", pk_cloe_mead_cb_64),
        ("pk_table_mead2020_f32", pk_cloe_mead_cb_32),
    ]:
        f_pk = jax.jit(pk_src._lnp_table)
        t0 = time.perf_counter()
        f_pk(cosmo_fid).block_until_ready()
        t_c = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(10):
            f_pk(cosmo_fid).block_until_ready()
        t_r = (time.perf_counter() - t0) / 10.0
        timings[name] = {"compile_s": t_c, "run_ms": t_r * 1e3}
        print(f"  Timing {name:24s}: compile={t_c:.2f}s, run={t_r*1e3:.2f}ms", flush=True)

    # Full value_and_grad timing on 43 shells, lmax=1500, blocking on value and gradient
    timings["cloelib_feedback_f64_43shells_val_and_grad"] = time_call(
        jax.jit(jax.value_and_grad(
            lambda c: jnp.sum(theory.shell_cls_from_pk(c, shells_150, lmax_150, pk_cloe_fb_cb_64, method="hybrid", ell_limber=400))
        )),
        cosmo_fid,
    )
    t_vg = timings["cloelib_feedback_f64_43shells_val_and_grad"]
    print(f"  Timing 43-shell value_and_grad (cloelib_fb f64): compile={t_vg['compile_s']:.2f}s, run={t_vg['run_s']:.3f}s", flush=True)

    cl_cloe_mead_fid = np.asarray(fn_cloe_mead_64(cosmo_fid))
    cl_cloe_mead_pert = np.asarray(fn_cloe_mead_64(cosmo_pert))
    cl_cloe_fb_fid = np.asarray(fn_cloe_fb_64(cosmo_fid))

    shell_metrics = {
        "hybrid_vs_camb_mead_fid": shell_err_summary(cl_hyb_fid, cl_camb_fid),
        "cloelib_mead_vs_camb_mead_fid": shell_err_summary(cl_cloe_mead_fid, cl_camb_fid),
        "cloelib_fb_vs_camb_fb_fid": shell_err_summary(cl_cloe_fb_fid, cl_camb_fb_fid),
        "hybrid_vs_camb_mead_pert_ppf": shell_err_summary(cl_hyb_pert, cl_camb_pert_ppf),
        "cloelib_mead_vs_camb_mead_pert_ppf": shell_err_summary(cl_cloe_mead_pert, cl_camb_pert_ppf),
        "cloelib_mead_vs_camb_mead_pert_fluid": shell_err_summary(cl_cloe_mead_pert, cl_camb_pert_fluid),
        "shell0_cloelib_mead_fid_max_10_1500": float(
            np.max(np.abs(cl_cloe_mead_fid[0, 0, 10:] / cl_camb_fid[0, 0, 10:] - 1.0))
        ),
        "shell0_cloelib_fb_fid_max_10_1500": float(
            np.max(np.abs(cl_cloe_fb_fid[0, 0, 10:] / cl_camb_fb_fid[0, 0, 10:] - 1.0))
        ),
    }
    for k_m, v_m in shell_metrics.items():
        if isinstance(v_m, dict):
            print(
                f"  {k_m:38s}: auto max={v_m['auto_max']:.2%}, med={v_m['auto_median']:.2%}, "
                f"adj CS={v_m['adj_cs_max']:.2%}, lag2 CS={v_m['lag2_cs_max']:.2%}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART 3: Parameter derivatives (cloelib AD vs CAMB mead2020 FD vs hybrid AD)
    # ------------------------------------------------------------------
    print("\n=== Part 3: Parameter derivatives (cloelib AD vs CAMB mead2020 FD) ===", flush=True)
    sh_der = shells_150[4:10]
    n_der = len(sh_der)
    lmax_der = 600
    s_a = 2  # z_eff ~ 0.33
    ell_der = np.arange(1, lmax_der + 1)

    cosmo_s8_base = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=s8_fid, A_s=None, w0=-1.0, m_nu=0.06
    )
    pk_der_mead = theory.make_cloelib_pk(z_max=1.5, nonlinear_model="mead2020", matter_type="cb", model="wcdm", n_z=32)
    pk_der_fb = theory.make_cloelib_pk(z_max=1.5, nonlinear_model="mead2020_feedback", matter_type="cb", model="wcdm", n_z=32)

    param_specs = [
        ("omega_m", 0.3153, 0.005, cosmo_s8_base, "mead2020"),
        ("sigma_8", s8_fid, 0.01, cosmo_s8_base, "mead2020"),
        ("h", 0.6736, 0.01, cosmo_s8_base, "mead2020"),
        ("n_s", 0.9649, 0.01, cosmo_s8_base, "mead2020"),
        ("w0", -1.0, 0.02, cosmo_s8_base, "mead2020"),
        ("A_s", 2.1e-9, 5e-11, cosmo_fid, "mead2020"),
        ("m_nu", 0.06, 0.01, cosmo_fid, "mead2020"),
        ("log10_T_AGN", 7.8, 0.05, theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06, log10_T_AGN=7.8), "mead2020_feedback"),
    ]

    deriv_metrics = {}
    deriv_curves = {}
    for pname, p0, dp, c_base, hf_ver in param_specs:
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
                "log10_T_AGN": c_base.log10_T_AGN,
            }
            kw[pname] = val
            return theory.Cosmology(**kw)

        def _camb_mat(c_obj):
            lt = 7.8 if c_obj.log10_T_AGN is None else float(c_obj.log10_T_AGN)
            p_c = build_camb_pars(c_obj, halofit_version=hf_ver, log10_T_AGN=lt, nonlinear=True, dark_energy_model="ppf")
            p_c.Accuracy.AccuracyBoost = 1.5
            return glass_cls_to_mat(
                glass.ext.camb.matter_cls(p_c, lmax_der, sh_der, limber=True, limber_lmin=100), n_der, lmax_der
            )

        c0_m = _camb_mat(c_base)
        cp_m = _camb_mat(make_c(p0 + dp))
        cm_m = _camb_mat(make_c(p0 - dp))
        dln_camb = (cp_m[s_a, s_a, 1:] - cm_m[s_a, s_a, 1:]) / (2.0 * dp * c0_m[s_a, s_a, 1:])

        pk_use = pk_der_fb if hf_ver == "mead2020_feedback" else pk_der_mead
        def fn_cloe(val):
            return theory.shell_cls_from_pk(make_c(val), sh_der, lmax_der, pk_use, method="hybrid", ell_limber=250)

        val_j0 = jnp.asarray(p0, dtype=jnp.float64)
        cl_0, dcl = jax.jit(lambda v: jax.jvp(fn_cloe, (v,), (jnp.asarray(1.0, dtype=jnp.float64),)))(val_j0)
        cl_0, dcl = np.asarray(cl_0), np.asarray(dcl)
        dln_cloe = dcl[s_a, s_a, 1:] / cl_0[s_a, s_a, 1:]

        # Verify AD vs JAX FD
        eps_j = 1e-5 * abs(p0)
        f_cloe_jit = jax.jit(fn_cloe)
        fd_j = (np.asarray(f_cloe_jit(p0 + eps_j)) - np.asarray(f_cloe_jit(p0 - eps_j))) / (2.0 * eps_j)
        ad_vs_fd = float(np.max(np.abs(dcl[s_a, s_a, 10:] - fd_j[s_a, s_a, 10:]) / np.maximum(np.abs(fd_j[s_a, s_a, 10:]), 1e-30)))

        scale_p = abs(p0)
        m_hi = (ell_der >= 10) & (ell_der <= 600)
        ref_scale = float(np.max(np.abs(scale_p * dln_camb[m_hi])))
        nrmse = float(np.sqrt(np.mean((scale_p * (dln_cloe[m_hi] - dln_camb[m_hi])) ** 2)) / ref_scale)

        deriv_metrics[pname] = {
            "jax_ad_vs_jax_fd_max_rel": ad_vs_fd,
            "cloelib_vs_camb_nrmse": nrmse,
            "camb_l100": float(scale_p * dln_camb[99]),
            "cloelib_l100": float(scale_p * dln_cloe[99]),
            "model": hf_ver,
        }
        deriv_curves[pname] = (scale_p * dln_camb, scale_p * dln_cloe)
        print(
            f"  d ln C / d ln|{pname:11s}| ({hf_ver:17s}): AD vs FD={ad_vs_fd:.2e}, NRMSE vs CAMB={nrmse:.2%}, "
            f"@l=100 CAMB={scale_p*dln_camb[99]:+.4f} vs cloe={scale_p*dln_cloe[99]:+.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 4: Plot cloelib@cmbx vs Hybrid vs CAMB
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ell = np.arange(1, lmax_150 + 1)
    rep_shells = [1, 8, 20, 38]
    colors = ["C0", "C1", "C2", "C3"]

    # Panel (a): Fiducial autos: cloelib (solid) vs hybrid (dashed)
    ax = axes[0, 0]
    for s, col in zip(rep_shells, colors):
        lbl = f"s={s} ($z={shells_150[s].zeff:.2f}$)"
        ax.plot(ell, cl_cloe_mead_fid[s, s, 1:] / cl_camb_fid[s, s, 1:], color=col, label=f"cloelib {lbl}")
        ax.plot(ell, cl_hyb_fid[s, s, 1:] / cl_camb_fid[s, s, 1:], "--", color=col, alpha=0.65)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(2, 1500)
    ax.set_ylim(0.95, 1.05)
    ax.set_ylabel(r"$C_\ell^{ii} / C_\ell^{ii,\mathrm{CAMB}}$")
    ax.set_title(r"Fiducial autos: `cloelib@cmbx` (solid, no calib) vs Hybrid (dash)")
    ax.legend(ncol=2, loc="lower left")

    # Panel (b): Perturbed cosmology (Delta Om=+0.02, Delta s8=+0.03, Delta w0=+0.15)
    ax = axes[0, 1]
    for s, col in zip(rep_shells, colors):
        lbl = f"s={s} ($z={shells_150[s].zeff:.2f}$)"
        ax.plot(ell, cl_cloe_mead_pert[s, s, 1:] / cl_camb_pert_ppf[s, s, 1:], color=col, label=f"cloelib {lbl}")
        ax.plot(ell, cl_hyb_pert[s, s, 1:] / cl_camb_pert_ppf[s, s, 1:], "--", color=col, alpha=0.7)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(2, 1500)
    ax.set_ylim(0.92, 1.06)
    ax.set_ylabel(r"$C_\ell^{ii}(\theta_{\rm pert}) / C_\ell^{ii,\mathrm{CAMB}}(\theta_{\rm pert})$")
    ax.set_title(r"Perturbed cosmo ($\Delta\Omega_m=+0.02,\Delta\sigma_8=+0.03,\Delta w_0=+0.15$)")
    ax.legend(ncol=2, loc="lower left")

    # Panel (c): Fiducial mead2020_feedback (log10 T_AGN = 7.8) autos + adjacent cross
    ax = axes[1, 0]
    for s, col in zip(rep_shells, colors):
        lbl = f"s={s} ($z={shells_150[s].zeff:.2f}$)"
        ax.plot(ell, cl_cloe_fb_fid[s, s, 1:] / cl_camb_fb_fid[s, s, 1:], color=col, label=f"auto {lbl}")
        sc = np.sqrt(cl_camb_fb_fid[s, s, 1:] * cl_camb_fb_fid[s + 1, s + 1, 1:])
        ax.plot(
            ell,
            1.0 + (cl_cloe_fb_fid[s, s + 1, 1:] - cl_camb_fb_fid[s, s + 1, 1:]) / sc,
            ":",
            color=col,
            alpha=0.8,
        )
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.18)
    ax.axvline(400, color="0.4", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(2, 1500)
    ax.set_ylim(0.95, 1.05)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Ratio (auto) or $1+\Delta C_{\rm adj}/\sqrt{C_{ii}C_{jj}}$ (dot)")
    ax.set_title(r"`cloelib@cmbx` `mead2020_feedback` ($\log_{10} T_{\rm AGN}=7.8$) vs CAMB")
    ax.legend(ncol=2, loc="lower left")

    # Panel (d): Parameter log-derivatives NRMSE bar comparison (cloelib AD vs prior hybrid AD against CAMB mead2020 FD)
    ax = axes[1, 1]
    prior_json = RESULTS_DIR / "theory_validation.json"
    prior_hyb = json.loads(prior_json.read_text())["derivatives"] if prior_json.exists() else {}
    pnames_bar = ["omega_m", "sigma_8", "h", "n_s", "w0", "A_s", "m_nu", "log10_T_AGN"]
    x_pos = np.arange(len(pnames_bar))
    cloe_nrmse = [deriv_metrics[p]["cloelib_vs_camb_nrmse"] * 100.0 for p in pnames_bar]
    hyb_nrmse = [prior_hyb[p]["hybrid_vs_camb_mead_nrmse"] * 100.0 if p in prior_hyb else np.nan for p in pnames_bar]
    w = 0.38
    ax.bar(x_pos - w / 2, cloe_nrmse, width=w, color="C0", label="cloelib@cmbx AD vs CAMB FD")
    for xi, hv in zip(x_pos, hyb_nrmse):
        if np.isfinite(hv):
            ax.bar(xi + w / 2, hv, width=w, color="C1", alpha=0.75, label="Hybrid (Takahashi) AD vs CAMB FD" if xi == 0 else None)
    ax.axhline(1.0, color="0.3", ls="--", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$n_s$", r"$w_0$", r"$A_s$", r"$m_\nu$", r"$\log T_{\rm AGN}$"])
    ax.set_ylabel("Derivative NRMSE vs CAMB `mead2020` FD (%)")
    ax.set_title(r"Cosmology & baryon gradients ($\ell \in [10, 600]$, $z_{\rm eff}=0.33$)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(r"`cloelib@cmbx` + `shell_cls_from_pk` vs Hybrid & CAMB ($\Delta\chi=150\,\mathrm{Mpc}$, 43 shells)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "cloelib_vs_hybrid.png")
    plt.close(fig)

    summary = {
        "pk_diag": pk_diag,
        "timings": timings,
        "shell_metrics_dx150_ell10_1500": shell_metrics,
        "derivatives": deriv_metrics,
    }
    out_json = RESULTS_DIR / "cloelib_validation.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json} and {PLOTS_DIR / 'cloelib_vs_hybrid.png'}", flush=True)


if __name__ == "__main__":
    main()
