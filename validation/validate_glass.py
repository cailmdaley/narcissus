"""Head-to-head validation and benchmark of narcissus against GLASS at nside=256 and 1024.

Produces JSON metrics (`validation/results/validation_metrics.json`) and diagnostic plots
under `docs/figures/`:
  - (a) Deterministic stage-by-stage map residuals (identical Gaussian alms)
  - (b) Ensemble C_ell auto/cross ratios and one-point skewness vs GLASS & theory
  - (c) Isolated-process wall time and peak RSS at identical core count
  - (d) Differentiable masked shear bandpower gradients w.r.t. latents and C_ell amplitude
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from astropy.io import fits
import camb
from cosmology.compat.camb import Cosmology
import glass
import glass.ext.camb
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import lensing, lognormal, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def setup_cosmology_and_cls(lmax: int, n_shells: int = 5, ncorr: int = 3):
    """Fixed Planck-like flat LCDM cosmology and CAMB matter shell C_ells."""
    pars = camb.set_params(
        H0=67.36,
        ombh2=0.02237,
        omch2=0.1200,
        mnu=0.06,
        omk=0.0,
        ns=0.9649,
        As=2.1e-9,
        halofit_version="mead2020",
    )
    cosmo = Cosmology(camb.get_background(pars))
    # distance_grid(num=k) returns k + 1 nodes; linear_windows needs N + 2 nodes for N shells
    zb = glass.distance_grid(cosmo, 0.0, 1.5, num=n_shells + 1)
    shells = glass.linear_windows(zb)
    assert len(shells) == n_shells

    cls_raw = glass.ext.camb.matter_cls(pars, lmax, shells, limber=True)
    # Keep unpixelized spectra, banded to ncorr
    cls_glass = glass.discretized_cls(cls_raw, lmax=lmax, ncorr=ncorr)

    cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i, j, cl in glass.enumerate_spectra(cls_glass):
        if len(cl) > 0:
            cls_mat[i, j, : len(cl)] = cl
            cls_mat[j, i, : len(cl)] = cl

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
    return {
        "pars": pars,
        "cosmo": cosmo,
        "shells": shells,
        "cls_glass": cls_glass,
        "cls_mat": cls_mat,
        "z_eff": z_eff,
        "w_lens": w_lens,
        "chi": chi,
        "h_over_h0": h_over_h0,
        "omega_m0": float(cosmo.Omega_m0),
        "ncorr": ncorr,
    }


def load_pixel_weights(nside: int) -> np.ndarray:
    dp = os.environ["HEALPY_DATAPATH"]
    path = os.path.join(dp, "full_weights", f"healpix_full_weights_nside_{nside:04d}.fits")
    with fits.open(path) as hdul:
        pw_comp = np.asarray(hdul[1].data.field(0), dtype=np.float64).ravel()
    return sht.expand_pixel_weights(nside, pw_comp)


def skewness(x: np.ndarray) -> float:
    xc = x - np.mean(x)
    s2 = np.mean(xc**2)
    return float(np.mean(xc**3) / (s2**1.5))


def analytic_lognormal_skewness(var_g: float) -> float:
    ev = np.exp(var_g)
    return float((ev + 2.0) * np.sqrt(ev - 1.0))


def bin_cl(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl))
    centers = []
    vals = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        if np.any(m):
            # Weight by (2*ell + 1) inside each band
            w = 2 * ell[m] + 1
            centers.append(np.sum(w * ell[m]) / np.sum(w))
            vals.append(np.sum(w * cl[m]) / np.sum(w))
    return np.array(centers), np.array(vals)


def run_deterministic(setup: dict, nside: int, lmax: int, nthreads: int) -> dict:
    """Part (a): Feed identical Gaussian alms to both codes and measure stage-by-stage residuals."""
    cosmo = setup["cosmo"]
    shells = setup["shells"]
    cls_glass = setup["cls_glass"]
    cls_mat = setup["cls_mat"]
    ncorr = setup["ncorr"]
    n_shells = len(shells)
    fields = glass.lognormal_fields(shells)

    # Stage 0: Gaussian spectrum solve
    gls_glass = glass.solve_gaussian_spectra(fields, cls_glass)
    gls_glass_mat = np.zeros_like(cls_mat)
    for i, j, gl in glass.enumerate_spectra(gls_glass):
        if len(gl) > 0:
            gls_glass_mat[i, j, : len(gl)] = gl
            gls_glass_mat[j, i, : len(gl)] = gl

    gls_fwd = np.asarray(
        lognormal.solve_gaussian_spectra(
            jnp.asarray(cls_mat), ncorr=ncorr, cltol=1e-10, nthreads=nthreads
        )
    )
    # Check positive definiteness of solved Gaussian spectra for ell >= 1
    eigs_min = float(
        np.min([np.linalg.eigvalsh(gls_fwd[:, :, ell])[0] for ell in range(1, lmax + 1)])
    )
    # Cauchy-Schwarz scale-relative residual between solved gls_fwd and gls_glass
    cs_diffs = []
    for i in range(n_shells):
        for j in range(max(0, i - ncorr), i + 1):
            scale = np.sqrt(np.maximum(gls_glass_mat[i, i, 1:] * gls_glass_mat[j, j, 1:], 1e-30))
            cs_diffs.append(np.max(np.abs(gls_fwd[i, j, 1:] - gls_glass_mat[i, j, 1:]) / scale))
    solve_max_cs_diff = float(np.max(cs_diffs))
    solve_max_abs_diff = float(np.max(np.abs(gls_fwd - gls_glass_mat)))

    # Draw ONE set of correlated Gaussian alms using gls_glass_mat (identical input to both codes)
    rng = np.random.default_rng(2026)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    z_lat = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    alms = np.asarray(
        lognormal.correlate_latents(jnp.asarray(gls_glass_mat), z_lat, lmax=lmax, ncorr=ncorr)
    )

    # Stage 1: Gaussian matter maps g_i
    g_glass = np.stack([hp.alm2map(alms[i], nside, lmax=lmax, pol=False) for i in range(n_shells)])
    g_fwd = np.stack(
        [
            np.asarray(sht.alm2map(jnp.asarray(alms[i]), nside, lmax=lmax, spin=0, nthreads=nthreads))
            for i in range(n_shells)
        ]
    )

    # Stage 2: Lognormal matter shells delta_i (identical variance from gls_glass_mat)
    vars_glass = np.array(
        [float(lognormal.cl2var(jnp.asarray(gls_glass_mat[i, i]))) for i in range(n_shells)]
    )
    vars_fwd = np.array(
        [float(lognormal.cl2var(jnp.asarray(gls_fwd[i, i]))) for i in range(n_shells)]
    )
    delta_glass = np.stack(
        [fields[i](g_glass[i], vars_glass[i]) for i in range(n_shells)]
    )
    delta_fwd_same_var = np.asarray(
        lognormal.gaussian_alms_to_lognormal_shells(
            jnp.asarray(alms), jnp.asarray(vars_glass), nside, lmax=lmax, nthreads=nthreads
        )
    )
    delta_fwd_own_var = np.asarray(
        lognormal.gaussian_alms_to_lognormal_shells(
            jnp.asarray(alms), jnp.asarray(vars_fwd), nside, lmax=lmax, nthreads=nthreads
        )
    )

    # Stage 3: Born convergence kappa_i
    mpc = glass.MultiPlaneConvergence(cosmo)
    kappa_glass = []
    for d, w in zip(delta_glass, shells, strict=True):
        mpc.add_window(d.copy(), w)
        kappa_glass.append(mpc.kappa.copy())
    kappa_glass = np.stack(kappa_glass, axis=0)

    kappa_fwd = np.asarray(
        lensing.born_convergence(
            jnp.asarray(delta_fwd_same_var),
            jnp.asarray(setup["z_eff"]),
            jnp.asarray(setup["w_lens"]),
            jnp.asarray(setup["chi"]),
            jnp.asarray(setup["h_over_h0"]),
            setup["omega_m0"],
        )
    )

    # Stage 4: Final-shell shear gamma = gamma1 + 1j * gamma2
    pw0, pw2 = hp.pixwin(nside, lmax=lmax, pol=True, datapath=os.environ["HEALPY_DATAPATH"])
    pw_ratio = jnp.asarray(pw2 / pw0)
    (gamma_glass_c,) = glass.from_convergence(
        kappa_glass[-1], lmax=lmax, shear=True, discretized=True
    )
    gamma_glass = np.stack([gamma_glass_c.real, gamma_glass_c.imag], axis=0)

    # (4a) Matched single-pass pixel weights (exact GLASS quadrature)
    w_pix = jnp.asarray(load_pixel_weights(nside))
    gamma_fwd_pix0 = np.asarray(
        lensing.kappa_to_shear(
            jnp.asarray(kappa_fwd[-1]),
            lmax=lmax,
            niter=0,
            weights=w_pix,
            pixwin_ratio=pw_ratio,
            nthreads=nthreads,
        )
    )
    # (4b) Default uniform-weight niter=3 (no external FITS weight files)
    gamma_fwd_unif3 = np.asarray(
        lensing.kappa_to_shear(
            jnp.asarray(kappa_fwd[-1]),
            lmax=lmax,
            niter=3,
            pixwin_ratio=pw_ratio,
            nthreads=nthreads,
        )
    )
    # Reference high-accuracy shear (pixel weights + niter=5) to diagnose which quadrature is closer
    gamma_ref_pix5 = np.asarray(
        lensing.kappa_to_shear(
            jnp.asarray(kappa_fwd[-1]),
            lmax=lmax,
            niter=5,
            weights=w_pix,
            pixwin_ratio=pw_ratio,
            nthreads=nthreads,
        )
    )

    def _stats(a: np.ndarray, b: np.ndarray) -> dict:
        diff = a - b
        rms_b = float(np.sqrt(np.mean(b**2)))
        rms_d = float(np.sqrt(np.mean(diff**2)))
        return {
            "max_abs": float(np.max(np.abs(diff))),
            "rms_abs": rms_d,
            "rms_rel": rms_d / rms_b if rms_b > 0 else 0.0,
        }

    metrics = {
        "nside": nside,
        "lmax": lmax,
        "min_eig_gls": eigs_min,
        "stage0_solve_max_abs": solve_max_abs_diff,
        "stage0_solve_max_cs_rel": solve_max_cs_diff,
        "stage0_var_rel_diff": [
            float(abs(vf - vg) / vg) for vf, vg in zip(vars_fwd, vars_glass)
        ],
        "stage1_gaussian_shells": [_stats(g_fwd[i], g_glass[i]) for i in range(n_shells)],
        "stage2_lognormal_same_var": [
            _stats(delta_fwd_same_var[i], delta_glass[i]) for i in range(n_shells)
        ],
        "stage2_lognormal_own_var": [
            _stats(delta_fwd_own_var[i], delta_glass[i]) for i in range(n_shells)
        ],
        "stage3_born_kappa": [_stats(kappa_fwd[i], kappa_glass[i]) for i in range(1, n_shells)],
        "stage4_shear_matched_pix0": _stats(gamma_fwd_pix0, gamma_glass),
        "stage4_shear_unif3_vs_glass": _stats(gamma_fwd_unif3, gamma_glass),
        "stage4_shear_unif3_vs_ref_pix5": _stats(gamma_fwd_unif3, gamma_ref_pix5),
        "stage4_shear_glass_vs_ref_pix5": _stats(gamma_glass, gamma_ref_pix5),
    }

    # Plot residual maps (Mollweide projections) for final shell
    fig = plt.figure(figsize=(14, 10.5))
    panels = [
        (delta_glass[-1], f"Shell 4 $\\delta$ (GLASS, nside={nside})", "viridis", None),
        (
            delta_fwd_same_var[-1] - delta_glass[-1],
            f"Stage 2 residual: $\\delta_{{\\rm fwd}} - \\delta_{{\\rm GLASS}}$ (RMS={metrics['stage2_lognormal_same_var'][-1]['rms_abs']:.2e})",
            "RdBu_r",
            None,
        ),
        (kappa_glass[-1], f"Shell 4 Born $\\kappa$ (GLASS, nside={nside})", "magma", None),
        (
            kappa_fwd[-1] - kappa_glass[-1],
            f"Stage 3 residual: $\\kappa_{{\\rm fwd}} - \\kappa_{{\\rm GLASS}}$ (RMS={metrics['stage3_born_kappa'][-1]['rms_abs']:.2e})",
            "RdBu_r",
            None,
        ),
        (
            gamma_fwd_pix0[0] - gamma_glass[0],
            f"Stage 4a $\\gamma_1$ residual (matched pix, niter=0; rel RMS={metrics['stage4_shear_matched_pix0']['rms_rel']:.2e})",
            "RdBu_r",
            None,
        ),
        (
            gamma_fwd_unif3[0] - gamma_glass[0],
            f"Stage 4b $\\gamma_1$ diff (unif niter=3 vs GLASS pix niter=0; rel RMS={metrics['stage4_shear_unif3_vs_glass']['rms_rel']:.2e})",
            "RdBu_r",
            None,
        ),
    ]
    for idx, (m_plot, title, cmap, vlim) in enumerate(panels, start=1):
        vmax = float(np.percentile(np.abs(m_plot), 99.5)) if vlim is None else vlim
        if vmax == 0:
            vmax = 1e-16
        vmin = -vmax if cmap == "RdBu_r" else float(np.percentile(m_plot, 0.5))
        hp.mollview(
            m_plot,
            fig=fig.number,
            sub=(3, 2, idx),
            title=title,
            cmap=cmap,
            min=vmin,
            max=vmax,
            margins=(0.02, 0.04, 0.02, 0.05),
            cbar=True,
        )
    fig.suptitle(
        f"Deterministic stage-by-stage map residuals (nside={nside}, lmax={lmax}, 5 shells)",
        y=0.99,
    )
    fig.savefig(PLOTS_DIR / f"residual_maps_nside{nside}.png")
    plt.close(fig)

    return metrics, gls_glass, gls_fwd


def run_statistical(
    setup: dict,
    gls_glass,
    gls_fwd: np.ndarray,
    nside: int,
    lmax: int,
    n_ens: int,
    nthreads: int,
) -> dict:
    """Part (b): Ensemble C_ell auto/cross and one-point skewness for narcissus vs GLASS."""
    cosmo = setup["cosmo"]
    shells = setup["shells"]
    cls_mat = setup["cls_mat"]
    ncorr = setup["ncorr"]
    n_shells = len(shells)
    fields = glass.lognormal_fields(shells)
    pw0, pw2 = hp.pixwin(nside, lmax=lmax, pol=True, datapath=os.environ["HEALPY_DATAPATH"])
    pw_ratio = jnp.asarray(pw2 / pw0)

    # Exact theoretical kappa and shear EE power spectra for the final shell
    wmat = np.asarray(
        lensing.born_weights_matrix(
            jnp.asarray(setup["z_eff"]),
            jnp.asarray(setup["w_lens"]),
            jnp.asarray(setup["chi"]),
            jnp.asarray(setup["h_over_h0"]),
            setup["omega_m0"],
        )
    )
    w_last = wmat[-1]
    cl_kk_theory = np.einsum("i,j,ijl->l", w_last, w_last, cls_mat)
    fl_gamma = np.asarray(lensing.kappa_to_shear_factor(lmax, pixwin_ratio=pw_ratio))
    cl_ee_theory = (fl_gamma**2) * cl_kk_theory

    # Storage for ensemble spectra and one-point stats
    def _empty_store():
        return {
            "auto": np.zeros((n_ens, n_shells, lmax + 1)),
            "cross": np.zeros((n_ens, n_shells - 1, lmax + 1)),
            "kk": np.zeros((n_ens, lmax + 1)),
            "ee": np.zeros((n_ens, lmax + 1)),
            "bb": np.zeros((n_ens, lmax + 1)),
            "skew_delta": np.zeros((n_ens, n_shells)),
            "var_delta": np.zeros((n_ens, n_shells)),
            "skew_kappa": np.zeros(n_ens),
            "var_kappa": np.zeros(n_ens),
        }

    st_glass = _empty_store()
    st_fwd = _empty_store()

    # Run GLASS ensemble
    for r in range(n_ens):
        rng = np.random.default_rng(5000 + nside + r)
        mpc = glass.MultiPlaneConvergence(cosmo)
        deltas = []
        for delta_i, w in zip(
            glass.generate(fields, gls_glass, nside, ncorr=ncorr, rng=rng), shells, strict=True
        ):
            deltas.append(delta_i)
            mpc.add_window(delta_i, w)
        kappa_last = mpc.kappa
        (gamma_c,) = glass.from_convergence(kappa_last, lmax=lmax, shear=True, discretized=True)

        # Measure C_ells with identical uniform niter=3 map2alm for apples-to-apples analysis
        alms_d = [hp.map2alm(d, lmax=lmax, iter=3, pol=False) for d in deltas]
        for i in range(n_shells):
            st_glass["auto"][r, i] = hp.alm2cl(alms_d[i], lmax=lmax)
            st_glass["skew_delta"][r, i] = skewness(deltas[i])
            st_glass["var_delta"][r, i] = float(np.var(deltas[i]))
            if i < n_shells - 1:
                st_glass["cross"][r, i] = hp.alm2cl(alms_d[i], alms_d[i + 1], lmax=lmax)
        st_glass["kk"][r] = hp.anafast(kappa_last, lmax=lmax, iter=3)
        st_glass["skew_kappa"][r] = skewness(kappa_last)
        st_glass["var_kappa"][r] = float(np.var(kappa_last))
        _, e_alm, b_alm = hp.map2alm(
            [np.zeros_like(kappa_last), gamma_c.real, gamma_c.imag],
            lmax=lmax,
            iter=3,
            pol=True,
        )
        st_glass["ee"][r] = hp.alm2cl(e_alm, lmax=lmax)
        st_glass["bb"][r] = hp.alm2cl(b_alm, lmax=lmax)

    # Run narcissus ensemble (JIT-compiled!)
    gls_j = jnp.asarray(gls_fwd)
    variances_j = lognormal.cl2var(jnp.diagonal(gls_j, axis1=0, axis2=1).T)
    z_eff_j = jnp.asarray(setup["z_eff"])
    w_lens_j = jnp.asarray(setup["w_lens"])
    chi_j = jnp.asarray(setup["chi"])
    h_over_h0_j = jnp.asarray(setup["h_over_h0"])
    om0 = setup["omega_m0"]

    @jax.jit
    def sample_and_measure(latents):
        alms = lognormal.correlate_latents(gls_j, latents, lmax=lmax, ncorr=ncorr)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances_j, nside, lmax=lmax, nthreads=nthreads
        )
        kappas = lensing.born_convergence(deltas, z_eff_j, w_lens_j, chi_j, h_over_h0_j, om0)
        gamma = lensing.kappa_to_shear(
            kappas[-1], lmax=lmax, niter=3, pixwin_ratio=pw_ratio, nthreads=nthreads
        )
        alms_d = [sht.map2alm(deltas[i], lmax, spin=0, niter=3, nthreads=nthreads) for i in range(n_shells)]
        autos = jnp.stack([sht.alm2cl(alms_d[i], lmax=lmax) for i in range(n_shells)])
        crosses = jnp.stack(
            [sht.alm2cl(alms_d[i], alms_d[i + 1], lmax=lmax) for i in range(n_shells - 1)]
        )
        k_alm = sht.map2alm(kappas[-1], lmax, spin=0, niter=3, nthreads=nthreads)
        cl_kk = sht.alm2cl(k_alm, lmax=lmax)
        g_alm = sht.map2alm(gamma, lmax, spin=2, niter=3, nthreads=nthreads)
        cl_ee = sht.alm2cl(g_alm[0], lmax=lmax)
        cl_bb = sht.alm2cl(g_alm[1], lmax=lmax)
        return deltas, kappas[-1], autos, crosses, cl_kk, cl_ee, cl_bb

    n_real = 2 * sht.nalm(lmax) - lmax - 1
    for r in range(n_ens):
        rng = np.random.default_rng(9000 + nside + r)
        z = jnp.asarray(rng.standard_normal((n_shells, n_real)))
        deltas, kappa_last, autos, crosses, cl_kk, cl_ee, cl_bb = sample_and_measure(z)
        deltas_np = np.asarray(deltas)
        kappa_np = np.asarray(kappa_last)
        st_fwd["auto"][r] = np.asarray(autos)
        st_fwd["cross"][r] = np.asarray(crosses)
        st_fwd["kk"][r] = np.asarray(cl_kk)
        st_fwd["ee"][r] = np.asarray(cl_ee)
        st_fwd["bb"][r] = np.asarray(cl_bb)
        for i in range(n_shells):
            st_fwd["skew_delta"][r, i] = skewness(deltas_np[i])
            st_fwd["var_delta"][r, i] = float(np.var(deltas_np[i]))
        st_fwd["skew_kappa"][r] = skewness(kappa_np)
        st_fwd["var_kappa"][r] = float(np.var(kappa_np))

    # Multipole binning
    edges = np.unique(np.round(np.geomspace(10, lmax + 1, 18)).astype(int))
    if edges[0] > 4:
        edges = np.concatenate([[4], edges])

    def _binned_ratio(arr_a, arr_b_or_theory, is_ensemble_b=True):
        # Bin each realization, then compute mean & SEM of ratio
        ba = np.stack([bin_cl(x, edges)[1] for x in arr_a])
        ells, _ = bin_cl(arr_a[0], edges)
        ma = np.mean(ba, axis=0)
        sa = np.std(ba, axis=0, ddof=1) / np.sqrt(len(ba))
        if is_ensemble_b:
            bb = np.stack([bin_cl(x, edges)[1] for x in arr_b_or_theory])
            mb = np.mean(bb, axis=0)
            sb = np.std(bb, axis=0, ddof=1) / np.sqrt(len(bb))
            ratio = ma / mb
            err = np.abs(ratio) * np.sqrt((sa / ma) ** 2 + (sb / mb) ** 2)
        else:
            _, tb = bin_cl(arr_b_or_theory, edges)
            ratio = ma / tb
            err = sa / np.abs(tb)
        return ells, ratio, err

    # Plot C_ell ratios with error bands
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    # Panel 1: Matter autos (fwd / GLASS and fwd / theory for shells 0, 2, 4)
    ax = axes[0, 0]
    for s_idx, col in [(0, "C0"), (2, "C1"), (4, "C2")]:
        ells, r_fg, e_fg = _binned_ratio(st_fwd["auto"][:, s_idx], st_glass["auto"][:, s_idx], True)
        ax.errorbar(ells * (1 + 0.015 * (s_idx - 2)), r_fg, yerr=e_fg, fmt="o-", ms=3.5, color=col, label=f"Shell {s_idx} (fwd/GLASS)")
        _, r_ft, _ = _binned_ratio(st_fwd["auto"][:, s_idx], cls_mat[s_idx, s_idx], False)
        ax.plot(ells, r_ft, "--", alpha=0.65, color=col)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax.set_ylabel(r"$C_\ell$ ratio")
    ax.set_title(r"Matter auto $C_\ell^{ii}$ (solid: fwd/GLASS, dashed: fwd/theory)")
    ax.set_ylim(0.94, 1.06)
    ax.legend(ncol=1)

    # Panel 2: Adjacent matter cross-spectra
    ax = axes[0, 1]
    for s_idx, col in [(0, "C0"), (1, "C1"), (2, "C2"), (3, "C3")]:
        ells, r_fg, e_fg = _binned_ratio(st_fwd["cross"][:, s_idx], st_glass["cross"][:, s_idx], True)
        ax.errorbar(ells * (1 + 0.012 * (s_idx - 1.5)), r_fg, yerr=e_fg, fmt="o-", ms=3.5, color=col, label=f"Cross ({s_idx},{s_idx+1})")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.98, 1.02, color="gray", alpha=0.15)
    ax.set_title(r"Adjacent shell cross $C_\ell^{i,i+1}$ (fwd / GLASS)")
    ax.set_ylim(0.90, 1.10)
    ax.legend(ncol=2)

    # Panel 3: Born convergence kappa-kappa
    ax = axes[1, 0]
    ells, r_fg, e_fg = _binned_ratio(st_fwd["kk"], st_glass["kk"], True)
    _, r_ft, e_ft = _binned_ratio(st_fwd["kk"], cl_kk_theory, False)
    _, r_gt, e_gt = _binned_ratio(st_glass["kk"], cl_kk_theory, False)
    ax.errorbar(ells, r_fg, yerr=e_fg, fmt="o-", ms=4, color="C0", label="fwd / GLASS")
    ax.fill_between(ells, r_ft - e_ft, r_ft + e_ft, color="C1", alpha=0.25)
    ax.plot(ells, r_ft, "-", color="C1", label="fwd / theory")
    ax.fill_between(ells, r_gt - e_gt, r_gt + e_gt, color="C2", alpha=0.2)
    ax.plot(ells, r_gt, "--", color="C2", label="GLASS / theory")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell$ ratio")
    ax.set_title(r"Final-shell Born convergence $C_\ell^{\kappa\kappa}$")
    ax.set_ylim(0.94, 1.06)
    ax.legend(fontsize=8)

    # Panel 4: Shear EE
    ax = axes[1, 1]
    ells, r_fg, e_fg = _binned_ratio(st_fwd["ee"], st_glass["ee"], True)
    _, r_ft, e_ft = _binned_ratio(st_fwd["ee"], cl_ee_theory, False)
    _, r_gt, e_gt = _binned_ratio(st_glass["ee"], cl_ee_theory, False)
    ax.errorbar(ells, r_fg, yerr=e_fg, fmt="o-", ms=4, color="C0", label="fwd / GLASS")
    ax.fill_between(ells, r_ft - e_ft, r_ft + e_ft, color="C1", alpha=0.25)
    ax.plot(ells, r_ft, "-", color="C1", label="fwd / theory")
    ax.fill_between(ells, r_gt - e_gt, r_gt + e_gt, color="C2", alpha=0.2)
    ax.plot(ells, r_gt, "--", color="C2", label="GLASS / theory")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_title(r"Final-shell shear $C_\ell^{EE}$")
    ax.set_ylim(0.94, 1.06)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Ensemble power spectrum ratios (nside={nside}, lmax={lmax}, N={n_ens} realizations per code)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"cl_ratios_nside{nside}.png")
    plt.close(fig)

    # Summarize chi^2 / z-scores of fwd vs GLASS across bins and skewness
    vars_g = [float(lognormal.cl2var(jnp.asarray(gls_fwd[i, i]))) for i in range(n_shells)]
    skew_analytic = [analytic_lognormal_skewness(v) for v in vars_g]

    def _mean_sem(x):
        return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))

    skew_summary = []
    for i in range(n_shells):
        mf, sf = _mean_sem(st_fwd["skew_delta"][:, i])
        mg, sg = _mean_sem(st_glass["skew_delta"][:, i])
        z_diff = (mf - mg) / np.sqrt(sf**2 + sg**2)
        skew_summary.append(
            {
                "shell": i,
                "zeff": float(setup["z_eff"][i]),
                "analytic": skew_analytic[i],
                "fwd_mean": mf,
                "fwd_sem": sf,
                "glass_mean": mg,
                "glass_sem": sg,
                "z_diff": float(z_diff),
            }
        )
    mk_f, sk_f = _mean_sem(st_fwd["skew_kappa"])
    mk_g, sk_g = _mean_sem(st_glass["skew_kappa"])
    skew_kappa = {
        "fwd_mean": mk_f,
        "fwd_sem": sk_f,
        "glass_mean": mk_g,
        "glass_sem": sk_g,
        "z_diff": float((mk_f - mk_g) / np.sqrt(sk_f**2 + sk_g**2)),
    }

    # Global band-averaged fwd/GLASS ratios (ell >= 20)
    ells_ee, r_ee_fg, e_ee_fg = _binned_ratio(st_fwd["ee"], st_glass["ee"], True)
    ells_kk, r_kk_fg, e_kk_fg = _binned_ratio(st_fwd["kk"], st_glass["kk"], True)
    m_hi = ells_ee >= 20
    bb_over_ee_fwd = float(np.mean(st_fwd["bb"][:, 20:]) / np.mean(st_fwd["ee"][:, 20:]))
    bb_over_ee_glass = float(np.mean(st_glass["bb"][:, 20:]) / np.mean(st_glass["ee"][:, 20:]))

    return {
        "nside": nside,
        "lmax": lmax,
        "n_ens": n_ens,
        "ells": ells_ee.tolist(),
        "ee_fwd_over_glass_mean": float(np.mean(r_ee_fg[m_hi])),
        "ee_fwd_over_glass_max_dev": float(np.max(np.abs(r_ee_fg[m_hi] - 1.0))),
        "ee_fwd_over_glass_z_rms": float(np.sqrt(np.mean(((r_ee_fg[m_hi] - 1.0) / e_ee_fg[m_hi]) ** 2))),
        "kk_fwd_over_glass_mean": float(np.mean(r_kk_fg[m_hi])),
        "kk_fwd_over_glass_z_rms": float(np.sqrt(np.mean(((r_kk_fg[m_hi] - 1.0) / e_kk_fg[m_hi]) ** 2))),
        "bb_over_ee_fwd": bb_over_ee_fwd,
        "bb_over_ee_glass": bb_over_ee_glass,
        "skew_shells": skew_summary,
        "skew_kappa": skew_kappa,
    }


def plot_skewness(stat_256: dict, stat_1024: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, st in zip(axes, [stat_256, stat_1024]):
        zs = [s["zeff"] for s in st["skew_shells"]]
        an = [s["analytic"] for s in st["skew_shells"]]
        fm = [s["fwd_mean"] for s in st["skew_shells"]]
        fs = [s["fwd_sem"] for s in st["skew_shells"]]
        gm = [s["glass_mean"] for s in st["skew_shells"]]
        gs = [s["glass_sem"] for s in st["skew_shells"]]
        ax.plot(zs, an, "k--", label=r"Analytic $(e^{\sigma_g^2}+2)\sqrt{e^{\sigma_g^2}-1}$")
        ax.errorbar(np.array(zs) - 0.015, fm, yerr=fs, fmt="o", color="C0", ms=5, capsize=3, label="narcissus")
        ax.errorbar(np.array(zs) + 0.015, gm, yerr=gs, fmt="s", color="C1", ms=5, capsize=3, label="GLASS")
        # Inset text for Born kappa skewness
        sk = st["skew_kappa"]
        ax.text(
            0.04,
            0.06,
            (
                f"Born $\\kappa$ (shell 4) skewness:\n"
                f"  narcissus: {sk['fwd_mean']:.4f} $\\pm$ {sk['fwd_sem']:.4f}\n"
                f"  GLASS:    {sk['glass_mean']:.4f} $\\pm$ {sk['glass_sem']:.4f}\n"
                f"  $\\Delta / \\sigma$ = {sk['z_diff']:+.2f}"
            ),
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", fc="white", ec="0.75", alpha=0.9),
        )
        ax.set_xlabel(r"Shell effective redshift $z_{\rm eff}$")
        ax.set_ylabel(r"One-point skewness $\mu_3 / \sigma^3$")
        ax.set_title(f"nside={st['nside']}, lmax={st['lmax']} (N={st['n_ens']})")
        ax.legend(loc="upper right")
    fig.suptitle("One-point skewness of lognormal matter shells and Born convergence")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "skewness_comparison.png")
    plt.close(fig)


def run_gradients_demo(setup_256: dict, nthreads: int) -> dict:
    """Part (d): d(masked shear bandpower)/d(latents) and d/d(amplitude of C_ell) vs FD at nside=256."""
    nside = 256
    lmax = 512
    cls_mat = jnp.asarray(setup_256["cls_mat"])
    z_eff = jnp.asarray(setup_256["z_eff"])
    w_lens = jnp.asarray(setup_256["w_lens"])
    chi = jnp.asarray(setup_256["chi"])
    h_over_h0 = jnp.asarray(setup_256["h_over_h0"])
    omega_m0 = setup_256["omega_m0"]
    ncorr = setup_256["ncorr"]
    n_shells = cls_mat.shape[0]
    npix = sht.nside2npix(nside)

    # ~25% sky footprint mask (northern galactic cap b > 30 deg, i.e. theta < 60 deg)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = jnp.asarray((theta < np.pi / 3.0).astype(np.float64))
    f_sky = float(jnp.mean(mask))
    ell_arr = np.arange(lmax + 1)
    band_lo, band_hi = 100, 300
    band_mask = jnp.asarray(((ell_arr >= band_lo) & (ell_arr <= band_hi)).astype(np.float64))
    band_w = band_mask / jnp.sum(band_mask)

    pw0, pw2 = hp.pixwin(nside, lmax=lmax, pol=True, datapath=os.environ["HEALPY_DATAPATH"])
    pw_ratio = jnp.asarray(pw2 / pw0)

    def masked_shear_bandpower(amp, latents):
        deltas = lognormal.lognormal_shells(
            amp * cls_mat,
            latents,
            nside,
            lmax=lmax,
            ncorr=ncorr,
            cltol=1e-11,
            nthreads=nthreads,
        )
        kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
        gamma = lensing.kappa_to_shear(
            kappas[-1], lmax=lmax, niter=3, pixwin_ratio=pw_ratio, nthreads=nthreads
        )
        masked_gamma = gamma * mask[None, :]
        g_alm = sht.map2alm(masked_gamma, lmax, spin=2, niter=3, nthreads=nthreads)
        cl_ee = sht.alm2cl(g_alm[0], lmax=lmax)
        return jnp.sum(band_w * cl_ee)

    f_jit = jax.jit(masked_shear_bandpower)
    vg_jit = jax.jit(jax.value_and_grad(masked_shear_bandpower, argnums=(0, 1)))

    rng = np.random.default_rng(777)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    amp0 = jnp.asarray(1.0)

    # Warmup compile
    val0, (g_amp, g_lat) = vg_jit(amp0, z0)
    g_lat.block_until_ready()

    t0 = time.perf_counter()
    val0, (g_amp, g_lat) = vg_jit(amp0, z0)
    g_lat.block_until_ready()
    t_vg = time.perf_counter() - t0

    # Check dL/d(amp) against central FD at two step sizes
    fd_amp_checks = {}
    for eps in [1e-5, 1e-6]:
        fd = float((f_jit(amp0 + eps, z0) - f_jit(amp0 - eps, z0)) / (2.0 * eps))
        ad = float(g_amp)
        fd_amp_checks[f"eps_{eps:.0e}"] = {
            "autodiff": ad,
            "fd": fd,
            "rel_err": abs(ad - fd) / abs(fd),
        }

    # Check directional derivatives dL/d(latents) . v for 5 random directions.
    # For unit-norm v in R^{1.3e6}, eps_z = 1e-4 perturbs each entry by ~8.7e-8,
    # keeping truncation error O(eps^2) tiny while avoiding float64 cancellation on L ~ 1e-9.
    dir_checks = []
    eps_z = 1e-4
    for k in range(5):
        v = rng.standard_normal((n_shells, n_real))
        v = jnp.asarray(v / np.linalg.norm(v))
        ad_dir = float(jnp.sum(g_lat * v))
        fd_dir = float((f_jit(amp0, z0 + eps_z * v) - f_jit(amp0, z0 - eps_z * v)) / (2.0 * eps_z))
        dir_checks.append(
            {
                "dir": k,
                "autodiff": ad_dir,
                "fd": fd_dir,
                "rel_err": abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-30),
            }
        )

    # Check 3 single harmonic-mode derivatives directly
    mode_checks = []
    eps_mode = 1e-4
    # Pick modes at l=150 (in band), l=250 (in band), l=50 (out of band, non-zero via mask+lognormal coupling)
    for shell_i, target_l in [(1, 150), (2, 250), (3, 50)]:
        # m=0 mode sits directly at index target_l in realalm!
        mode_idx = target_l
        e_vec = jnp.zeros_like(z0).at[shell_i, mode_idx].set(1.0)
        ad_m = float(g_lat[shell_i, mode_idx])
        fd_m = float((f_jit(amp0, z0 + eps_mode * e_vec) - f_jit(amp0, z0 - eps_mode * e_vec)) / (2.0 * eps_mode))
        mode_checks.append(
            {
                "shell": shell_i,
                "ell": target_l,
                "m": 0,
                "autodiff": ad_m,
                "fd": fd_m,
                "rel_err": abs(ad_m - fd_m) / max(abs(fd_m), 1e-30),
            }
        )

    # Plot dimensionless log-bandpower gradient spectrum per shell: C_ell(d ln P_E / dz)
    g_log_shells = [sht.real_to_complex_alm(g_lat[i] / val0, lmax) for i in range(n_shells)]
    g_cls = [np.asarray(sht.alm2cl(ga, lmax=lmax)) for ga in g_log_shells]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    for i in range(n_shells - 1):
        label = f"Shell {i} ($z_{{\\rm eff}}={setup_256['z_eff'][i]:.2f}$)"
        ax.semilogy(ell_arr[2:], np.maximum(g_cls[i][2:], 1e-20), label=label)
    ax.axvspan(band_lo, band_hi, color="C3", alpha=0.22, label=f"Target band $\\ell \\in [{band_lo},{band_hi}]$")
    ax.set_xlabel(r"Latent multipole $\ell$")
    ax.set_ylabel(r"Power spectrum of $\nabla_z \ln P_E^{\rm masked}$")
    ax.set_title(
        f"Log-bandpower gradient sensitivity per foreground shell ($f_{{\\rm sky}}={f_sky:.2f}$, shell 4 norm = 0)"
    )
    ymax = max(float(np.max(gc[2:])) for gc in g_cls[:-1])
    ax.set_ylim(ymax * 1e-7, ymax * 3.0)
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = [f"dir {d['dir']}" for d in dir_checks] + [
        f"s{m['shell']},$\\ell$={m['ell']}" for m in mode_checks
    ] + [r"$\partial/\partial A$"]
    rel_errs = (
        [d["rel_err"] for d in dir_checks]
        + [m["rel_err"] for m in mode_checks]
        + [fd_amp_checks["eps_1e-06"]["rel_err"]]
    )
    x_pos = np.arange(len(labels))
    ax.bar(x_pos, rel_errs, color=["C0"] * 5 + ["C2"] * 3 + ["C3"])
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Relative error |autodiff - FD| / |FD|")
    ax.set_title("Reverse-mode autodiff vs central finite differences")
    ax.axhline(1e-6, color="k", ls="--", lw=0.8, label="$10^{-6}$")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"End-to-end gradient through lognormal solve + Born lensing + mask + spin-2 SHT ({t_vg:.2f} s/eval)",
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gradient_diagnostic.png")
    plt.close(fig)

    return {
        "nside": nside,
        "lmax": lmax,
        "f_sky": f_sky,
        "band": [band_lo, band_hi],
        "n_latent_params": int(n_shells * n_real),
        "bandpower_value": float(val0),
        "t_value_and_grad_s": float(t_vg),
        "shell4_grad_norm": float(jnp.linalg.norm(g_lat[-1])),
        "fd_amp": fd_amp_checks,
        "fd_directions": dir_checks,
        "fd_single_modes": mode_checks,
    }


def run_benchmarks(setup_256: dict, setup_1024: dict, nthreads: int) -> list[dict]:
    """Part (c): Isolated subprocess wall-time and peak-RSS benchmarks for both codes."""
    results = []
    for nside, lmax, setup, nruns in [
        (256, 512, setup_256, 5),
        (1024, 2048, setup_1024, 5),
    ]:
        pw0, pw2 = hp.pixwin(nside, lmax=lmax, pol=True, datapath=os.environ["HEALPY_DATAPATH"])
        in_path = RESULTS_DIR / f"bench_inputs_nside{nside}.npz"
        np.savez(
            in_path,
            cls_mat=setup["cls_mat"],
            z_eff=setup["z_eff"],
            w_lens=setup["w_lens"],
            chi=setup["chi"],
            h_over_h0=setup["h_over_h0"],
            omega_m0=np.array(setup["omega_m0"]),
            ncorr=np.array(setup["ncorr"]),
            pw_ratio=pw2 / pw0,
        )
        for code in ["glass", "narcissus"]:
            cmd = [
                sys.executable,
                str(ROOT / "validation" / "bench_speed.py"),
                "--code",
                code,
                "--nside",
                str(nside),
                "--lmax",
                str(lmax),
                "--nruns",
                str(nruns),
                "--nthreads",
                str(nthreads),
            ]
            if code == "narcissus":
                cmd.extend(["--mode", "hpx_pix1_f64"])
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            res = json.loads(out)
            res["nthreads"] = nthreads
            results.append(res)
            print(f"[bench] {res}", flush=True)
    return results


def main():
    nthreads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    print(f"Running validation suite with nthreads={nthreads}", flush=True)

    t0 = time.perf_counter()
    print("=== Setting up CAMB cosmology & 5-shell C_ells (nside=256 and 1024) ===", flush=True)
    setup_256 = setup_cosmology_and_cls(lmax=512, n_shells=5, ncorr=3)
    setup_1024 = setup_cosmology_and_cls(lmax=2048, n_shells=5, ncorr=3)

    print("=== Part (a): Deterministic stage-by-stage comparison ===", flush=True)
    det_256, gls_g_256, gls_f_256 = run_deterministic(setup_256, 256, 512, nthreads)
    det_1024, gls_g_1024, gls_f_1024 = run_deterministic(setup_1024, 1024, 2048, nthreads)

    print("=== Part (b): Statistical ensemble comparison ===", flush=True)
    stat_256 = run_statistical(setup_256, gls_g_256, gls_f_256, 256, 512, n_ens=40, nthreads=nthreads)
    stat_1024 = run_statistical(setup_1024, gls_g_1024, gls_f_1024, 1024, 2048, n_ens=16, nthreads=nthreads)
    plot_skewness(stat_256, stat_1024)

    print("=== Part (c): Wall time & peak RSS benchmarks ===", flush=True)
    bench = run_benchmarks(setup_256, setup_1024, nthreads)

    print("=== Part (d): Masked shear bandpower gradients vs FD ===", flush=True)
    grad_demo = run_gradients_demo(setup_256, nthreads)

    summary = {
        "nthreads": nthreads,
        "total_wall_s": time.perf_counter() - t0,
        "shells_zeff": setup_256["z_eff"].tolist(),
        "deterministic": {"nside256": det_256, "nside1024": det_1024},
        "statistical": {"nside256": stat_256, "nside1024": stat_1024},
        "benchmarks": bench,
        "gradients": grad_demo,
    }
    out_json = RESULTS_DIR / "glass_validation.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"=== Validation complete in {summary['total_wall_s']:.1f}s; saved {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
