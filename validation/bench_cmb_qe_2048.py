"""Survey-scale validation and benchmarking of `narcissus.fields.cmb` at nside=2048, lmax=3000-3500.

Tests SPT-3G / ACT DR6 / Euclid CMBX scales (`nside = 2048`, `lmax_cmb = 3000` and `3500`,
`lmin_cmb = 30`, `lmax_out = 2000`, 1.4 arcmin beam, 6 uK-arcmin white noise, 12 uK-arcmin
gradient leg for cleaned-gradient):

1. Timing and peak RSS (`VmHWM`) for `lens_cmb` (T and TQU), `qe_response_n0` (`tt`, `gmv`,
   `gc`), `qe_hardened_response_n0` (`psh`, `prh`), `reconstruct_cmb_lensing` (`tt`, `gmv`,
   `gc`, both `grid='gl'` and `grid='healpix'`), and `reconstruct_cmb_lensing_hardened`
   (`psh`, `prh`) at `lmax_cmb = 3000` and `3500`.
2. Clean-sky cross-spectrum closure `<kappa_hat x kappa_in> / <kappa_in^2>` and null
   unlensed noise power `<kappa_hat^2> / N0` across 8 full-sky realizations at
   `nside = 2048`, `lmax_cmb = 3500`, `lmax_out = 2000` for `tt`, `gmv`, `psh`, `prh`, `gc`.

Writes `validation/results/cmb_qe_2048_bench.json` and `docs/figures/cmb_qe_2048_validation.png`.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
from pathlib import Path
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import cmb, sht

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"
OUT_JSON = ROOT / "validation" / "results" / "cmb_qe_2048_bench.json"
FIG_OUT = ROOT / "docs" / "figures" / "cmb_qe_2048_validation.png"

NSIDE = 2048
LMIN_C = 30
LMAX_O = 2000
NOISE_T_UK_ARCMIN = 6.0
NOISE_G_UK_ARCMIN = 12.0
FWHM_ARCMIN = 1.4


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _cur_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _camb_spectra(lmax: int) -> dict[str, np.ndarray]:
    import camb

    pars = camb.set_params(
        H0=68.0, ombh2=0.049 * 0.68**2, omch2=(0.31 - 0.049) * 0.68**2,
        mnu=0.0, tau=0.0544, As=2.1e-9, ns=0.965, lmax=lmax + 300,
        lens_potential_accuracy=2, WantTransfer=True,
    )
    r0 = camb.get_results(pars)
    pars.InitPower.set_params(As=2.1e-9 * (0.81 / r0.get_sigma8_0()) ** 2, ns=0.965)
    res = camb.get_results(pars)
    p = res.get_cmb_power_spectra(pars, lmax=lmax, CMB_unit="muK", raw_cl=True)
    lg = res.get_lensed_gradient_cls(lmax=lmax, CMB_unit="muK", raw_cl=True)
    pp = res.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    ls = np.arange(lmax + 1, dtype=np.float64)
    kk = (0.5 * ls * (ls + 1.0)) ** 2 * pp
    return {
        "unl_tt": p["unlensed_scalar"][:, 0].copy(),
        "unl_ee": p["unlensed_scalar"][:, 1].copy(),
        "unl_bb": p["unlensed_scalar"][:, 2].copy(),
        "unl_te": p["unlensed_scalar"][:, 3].copy(),
        "len_tt": p["lensed_scalar"][:, 0].copy(),
        "len_ee": p["lensed_scalar"][:, 1].copy(),
        "len_bb": p["lensed_scalar"][:, 2].copy(),
        "len_te": p["lensed_scalar"][:, 3].copy(),
        "grad_tt": lg[:, 0].copy(),
        "grad_ee": lg[:, 1].copy(),
        "grad_bb": lg[:, 2].copy(),
        "grad_te": lg[:, 4].copy(),
        "kk": kk.copy(),
    }


def _noise_and_beam(lmax: int, nlev_t: float, fwhm_arcmin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sig = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ls * (ls + 1.0) * sig * sig)
    nl_t = np.full(lmax + 1, (nlev_t * math.radians(1.0 / 60.0)) ** 2, dtype=np.float64)
    return bl, nl_t, 2.0 * nl_t


def _gaussian_profile(lmax: int, fwhm_arcmin: float) -> np.ndarray:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sig = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    return np.exp(-0.5 * ls * (ls + 1.0) * sig * sig)


def _bin_spec(ells: np.ndarray, cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 2.0 * ells + 1.0
    xc, yc = [], []
    for lo, hi in itertools.pairwise(edges):
        sel = (ells >= lo) & (ells < hi)
        xc.append(float(np.sum(w[sel] * ells[sel]) / np.sum(w[sel])))
        yc.append(float(np.sum(w[sel] * cl[sel]) / np.sum(w[sel])))
    return np.asarray(xc), np.asarray(yc)


def _time_fn(fn, *args, n_rep: int = 2) -> tuple[float, float]:
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    t_first = time.perf_counter() - t0
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return t_first, float(np.median(times))


def run_benchmarks(spec: dict, nthreads: int) -> dict:
    print(f"=== Timing & memory benchmarks at nside={NSIDE}, nthreads={nthreads} ===", flush=True)
    out = {}
    for lmax_c in (3000, 3500):
        lmax_u = lmax_c + 300
        bl, nl_t, nl_p = _noise_and_beam(lmax_c, NOISE_T_UK_ARCMIN, FWHM_ARCMIN)
        _, nl_g, _ = _noise_and_beam(lmax_c, NOISE_G_UK_ARCMIN, FWHM_ARCMIN)
        cl_w = {k: spec[f"len_{k}"][: lmax_c + 1].copy() for k in ("tt", "ee", "te", "bb")}
        cl_t = {
            "tt": cl_w["tt"] + nl_t / bl**2,
            "ee": cl_w["ee"] + nl_p / bl**2,
            "te": cl_w["te"].copy(),
            "bb": cl_w["bb"] + nl_p / bl**2,
        }
        cl_tg = {"tt": cl_w["tt"] + nl_g / bl**2}
        cl_tx = {"tt": cl_w["tt"].copy()}
        u_prof = _gaussian_profile(lmax_c, 2.5)

        b = {}
        for label, fn in [
            ("norm_tt", lambda: cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", nthreads=nthreads)),
            ("norm_gmv", lambda: cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="gmv", nthreads=nthreads)),
            ("norm_psh", lambda: cmb.qe_hardened_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)),
            ("norm_prh", lambda: cmb.qe_hardened_response_n0(cl_w, cl_t, profile_ell=u_prof, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)),
            ("norm_gc", lambda: cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", cls_total_grad=cl_tg, cls_total_cross=cl_tx, nthreads=nthreads)),
        ]:
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter() - t0
            t0 = time.perf_counter()
            fn()
            t2 = time.perf_counter() - t0
            b[label] = {"first_s": round(t1, 3), "steady_s": round(t2, 3), "rss_gib": round(_cur_rss_gib(), 2)}
            print(f"  [lmax={lmax_c}] {label:16s}: {t2:6.2f}s (RSS={_cur_rss_gib():.2f} GiB)", flush=True)

        k1, k2, k3 = jax.random.split(jax.random.key(lmax_c), 3)
        teb = cmb.cmb_alm(spec["unl_tt"][: lmax_u + 1], spec["unl_ee"][: lmax_u + 1],
                          spec["unl_te"][: lmax_u + 1], spec["unl_bb"][: lmax_u + 1], key=k1, lmax=lmax_u)
        klm = cmb.gaussian_alm(spec["kk"][: lmax_c + 1], key=k2, lmax=lmax_c)

        t_lens_t = _time_fn(
            jax.jit(lambda a, k: cmb.lens_cmb(a, k, nside=NSIDE, lmax_cmb=lmax_u, lmax_kappa=lmax_c, kappa_is_alm=True, epsilon=1e-7, nthreads=nthreads)),
            teb[0], klm,
        )
        b["lens_cmb_t"] = {"first_s": round(t_lens_t[0], 3), "steady_s": round(t_lens_t[1], 3), "rss_gib": round(_cur_rss_gib(), 2)}
        print(f"  [lmax={lmax_c}] {'lens_cmb_t':16s}: {t_lens_t[1]:6.2f}s (RSS={_cur_rss_gib():.2f} GiB)", flush=True)

        t_lens_tqu = _time_fn(
            jax.jit(lambda a, k: cmb.lens_cmb(a, k, nside=NSIDE, lmax_cmb=lmax_u, lmax_kappa=lmax_c, kappa_is_alm=True, epsilon=1e-7, nthreads=nthreads)),
            teb, klm,
        )
        b["lens_cmb_tqu"] = {"first_s": round(t_lens_tqu[0], 3), "steady_s": round(t_lens_tqu[1], 3), "rss_gib": round(_cur_rss_gib(), 2)}
        print(f"  [lmax={lmax_c}] {'lens_cmb_tqu':16s}: {t_lens_tqu[1]:6.2f}s (RSS={_cur_rss_gib():.2f} GiB)", flush=True)
        del teb, klm
        gc.collect()

        # QE benchmarks (alm input -> alm output)
        alm_obs = cmb.cmb_alm(cl_t["tt"], cl_t["ee"], cl_t["te"], cl_t["bb"], key=k1, lmax=lmax_c)
        alm_g = cmb.gaussian_alm(cl_tg["tt"], key=k3, lmax=lmax_c)
        r_tt, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", nthreads=nthreads)
        r_gmv, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="gmv", nthreads=nthreads)
        rm_psh, _, _ = cmb.qe_hardened_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
        rm_prh, _, _ = cmb.qe_hardened_response_n0(cl_w, cl_t, profile_ell=u_prof, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
        r_gc, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", cls_total_grad=cl_tg, cls_total_cross=cl_tx, nthreads=nthreads)

        for grid in ("gl", "healpix"):
            for name, fn, inp in [
                (f"qe_tt_{grid}", jax.jit(lambda x, g=grid: cmb.reconstruct_cmb_lensing(x, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=jnp.asarray(r_tt), input_is_alm=True, return_alm=True, grid=g, nside_qe=NSIDE, nthreads=nthreads)), (alm_obs[0],)),
                (f"qe_gmv_{grid}", jax.jit(lambda x, g=grid: cmb.reconstruct_cmb_lensing(x, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="gmv", response=jnp.asarray(r_gmv), input_is_alm=True, return_alm=True, grid=g, nside_qe=NSIDE, nthreads=nthreads)), (alm_obs,)),
                (f"qe_psh_{grid}", jax.jit(lambda x, g=grid: cmb.reconstruct_cmb_lensing_hardened(x, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=jnp.asarray(rm_psh), input_is_alm=True, return_alm=True, grid=g, nside_qe=NSIDE, nthreads=nthreads)), (alm_obs[0],)),
                (f"qe_prh_{grid}", jax.jit(lambda x, g=grid: cmb.reconstruct_cmb_lensing_hardened(x, cl_w, cl_t, profile_ell=jnp.asarray(u_prof), lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=jnp.asarray(rm_prh), input_is_alm=True, return_alm=True, grid=g, nside_qe=NSIDE, nthreads=nthreads)), (alm_obs[0],)),
                (f"qe_gc_{grid}", jax.jit(lambda x, y, g=grid: cmb.reconstruct_cmb_lensing(x, cl_w, cl_t, grad_map=y, cls_total_grad=cl_tg, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=jnp.asarray(r_gc), input_is_alm=True, return_alm=True, grid=g, nside_qe=NSIDE, nthreads=nthreads)), (alm_obs[0], alm_g)),
            ]:
                tf, ts = _time_fn(fn, *inp)
                b[name] = {"first_s": round(tf, 3), "steady_s": round(ts, 3), "rss_gib": round(_cur_rss_gib(), 2)}
                print(f"  [lmax={lmax_c}] {name:16s}: {ts:6.2f}s (RSS={_cur_rss_gib():.2f} GiB)", flush=True)
        out[str(lmax_c)] = b
        del alm_obs, alm_g
        jax.clear_caches()
        gc.collect()
    return out


def run_closure_ensemble(spec: dict, lmax_c: int, n_sim: int, n_null: int, nthreads: int) -> dict:
    print(f"\n=== Clean-sky closure ({n_sim} sims) & null N0 ({n_null} sims) at nside={NSIDE}, lmax_cmb={lmax_c}, lmax_out={LMAX_O} ===", flush=True)
    lmax_u = lmax_c + 300
    bl, nl_t, nl_p = _noise_and_beam(lmax_c, NOISE_T_UK_ARCMIN, FWHM_ARCMIN)
    _, nl_g, _ = _noise_and_beam(lmax_c, NOISE_G_UK_ARCMIN, FWHM_ARCMIN)
    # Use CAMB lensed-gradient CMB spectra in the QE weights & response (Lewis, Challinor & Hanson 2011),
    # and total lensed CMB + noise in cls_total. Also record the bias from normalizing with cl_len.
    cl_w = {k: spec[f"grad_{k}"][: lmax_c + 1].copy() for k in ("tt", "ee", "te", "bb")}
    cl_len = {k: spec[f"len_{k}"][: lmax_c + 1].copy() for k in ("tt", "ee", "te", "bb")}
    cl_t = {
        "tt": cl_len["tt"] + nl_t / bl**2,
        "ee": cl_len["ee"] + nl_p / bl**2,
        "te": cl_len["te"].copy(),
        "bb": cl_len["bb"] + nl_p / bl**2,
    }
    cl_tg = {"tt": cl_len["tt"] + nl_g / bl**2}
    cl_tx = {"tt": cl_len["tt"].copy()}
    u_prof = _gaussian_profile(lmax_c, 2.5)

    r_tt, n0_tt = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", nthreads=nthreads)
    r_tt_len, _ = cmb.qe_response_n0(cl_len, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", nthreads=nthreads)
    r_gmv, n0_gmv = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="gmv", nthreads=nthreads)
    rm_psh, _, n0_psh = cmb.qe_hardened_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
    rm_prh, _, n0_prh = cmb.qe_hardened_response_n0(cl_w, cl_t, profile_ell=u_prof, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
    r_gc, n0_gc = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", cls_total_grad=cl_tg, cls_total_cross=cl_tx, nthreads=nthreads)

    bl_j = jnp.asarray(bl)
    u_j = jnp.asarray(u_prof)
    r_tt_j, r_tt_len_j, r_gmv_j, r_gc_j = jnp.asarray(r_tt), jnp.asarray(r_tt_len), jnp.asarray(r_gmv), jnp.asarray(r_gc)
    rm_psh_j, rm_prh_j = jnp.asarray(rm_psh), jnp.asarray(rm_prh)

    lens_j = jax.jit(lambda a, k: cmb.lens_cmb(a, k, nside=NSIDE, lmax_cmb=lmax_u, lmax_kappa=lmax_c, kappa_is_alm=True, epsilon=1e-7, nthreads=nthreads))
    qe_tt_j = jax.jit(lambda a: cmb.reconstruct_cmb_lensing(a, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_tt_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nthreads))
    qe_tt_len_j = jax.jit(lambda a: cmb.reconstruct_cmb_lensing(a, cl_len, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_tt_len_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nthreads))
    qe_gmv_j = jax.jit(lambda a: cmb.reconstruct_cmb_lensing(a, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="gmv", response=r_gmv_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nthreads))
    qe_psh_j = jax.jit(lambda a: cmb.reconstruct_cmb_lensing_hardened(a, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_psh_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nthreads))
    qe_prh_j = jax.jit(lambda a: cmb.reconstruct_cmb_lensing_hardened(a, cl_w, cl_t, profile_ell=u_j, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_prh_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nthreads))
    qe_gc_j = jax.jit(lambda a, ag: cmb.reconstruct_cmb_lensing(a, cl_w, cl_t, grad_map=ag, cls_total_grad=cl_tg, lmax_cmb=lmax_c, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_gc_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nthreads))

    ests = ("tt", "gmv", "psh", "prh", "gc")
    xk = {e: [] for e in ests}
    xk_tt_len = []
    null_cl = {e: [] for e in ests}
    kk_in = []

    for i in range(n_sim):
        t0 = time.perf_counter()
        kc, kk, kn, kng = jax.random.split(jax.random.key(40_000 + i), 4)
        alm_u = cmb.cmb_alm(spec["unl_tt"][: lmax_u + 1], spec["unl_ee"][: lmax_u + 1],
                            spec["unl_te"][: lmax_u + 1], spec["unl_bb"][: lmax_u + 1], key=kc, lmax=lmax_u)
        kap_alm = cmb.gaussian_alm(spec["kk"][: lmax_c + 1], key=kk, lmax=lmax_c)
        kap_o = cmb._truncate_alm(kap_alm, lmax_c, LMAX_O)
        kk_in.append(np.asarray(sht.alm2cl(kap_o, lmax=LMAX_O)))

        lensed = lens_j(alm_u, kap_alm)
        # Analyze lensed T, Q, U once into alm (beam cancels in beam-deconvolved noise nl / bl^2)
        t_len_alm = sht.map2alm(lensed[0], lmax_c, spin=0, niter=3, nthreads=nthreads)
        eb_len_alm = sht.map2alm(lensed[1:], lmax_c, spin=2, niter=3, nthreads=nthreads)
        del lensed, alm_u

        # Add beam-deconvolved white noise directly in harmonic space (equivalent to observe_cmb_maps + deconvolve)
        n_teb = cmb.cmb_alm(nl_t / bl**2, nl_p / bl**2, None, nl_p / bl**2, key=kn, lmax=lmax_c)
        n_g = cmb.gaussian_alm(nl_g / bl**2, key=kng, lmax=lmax_c)
        t_obs = t_len_alm + n_teb[0]
        teb_obs = jnp.stack([t_obs, eb_len_alm[0] + n_teb[1], eb_len_alm[1] + n_teb[2]], axis=0)
        tg_obs = t_len_alm + n_g

        xk["tt"].append(np.asarray(sht.alm2cl(qe_tt_j(t_obs), kap_o, lmax=LMAX_O)))
        xk_tt_len.append(np.asarray(sht.alm2cl(qe_tt_len_j(t_obs), kap_o, lmax=LMAX_O)))
        xk["gmv"].append(np.asarray(sht.alm2cl(qe_gmv_j(teb_obs), kap_o, lmax=LMAX_O)))
        xk["psh"].append(np.asarray(sht.alm2cl(qe_psh_j(t_obs), kap_o, lmax=LMAX_O)))
        xk["prh"].append(np.asarray(sht.alm2cl(qe_prh_j(t_obs), kap_o, lmax=LMAX_O)))
        xk["gc"].append(np.asarray(sht.alm2cl(qe_gc_j(t_obs, tg_obs), kap_o, lmax=LMAX_O)))

        if i < n_null:
            ks, kn1, kn2 = jax.random.split(jax.random.key(50_000 + i), 3)
            a_sig = cmb.cmb_alm(cl_len["tt"], cl_len["ee"], cl_len["te"], cl_len["bb"], key=ks, lmax=lmax_c)
            n1 = cmb.cmb_alm(nl_t / bl**2, nl_p / bl**2, None, nl_p / bl**2, key=kn1, lmax=lmax_c)
            n2 = cmb.gaussian_alm(nl_g / bl**2, key=kn2, lmax=lmax_c)
            a_obs = a_sig + n1
            null_cl["tt"].append(np.asarray(sht.alm2cl(qe_tt_j(a_obs[0]), lmax=LMAX_O)))
            null_cl["gmv"].append(np.asarray(sht.alm2cl(qe_gmv_j(a_obs), lmax=LMAX_O)))
            null_cl["psh"].append(np.asarray(sht.alm2cl(qe_psh_j(a_obs[0]), lmax=LMAX_O)))
            null_cl["prh"].append(np.asarray(sht.alm2cl(qe_prh_j(a_obs[0]), lmax=LMAX_O)))
            null_cl["gc"].append(np.asarray(sht.alm2cl(qe_gc_j(a_obs[0], a_sig[0] + n2), lmax=LMAX_O)))

        print(f"  sim {i+1}/{n_sim} done in {time.perf_counter()-t0:.1f}s (RSS={_cur_rss_gib():.2f} GiB)", flush=True)

    L = np.arange(LMAX_O + 1, dtype=np.float64)
    w_o = 2.0 * L + 1.0
    sel_b = (L >= 30) & (L <= 1500)
    edges = np.array([30, 80, 160, 300, 500, 800, 1200, 1600, 2000])
    kk_arr = np.asarray(kk_in)
    n0_map = {"tt": n0_tt, "gmv": n0_gmv, "psh": n0_psh, "prh": n0_prh, "gc": n0_gc}

    summary = {"L_edges": edges.tolist()}
    for e in ests:
        xk_arr = np.asarray(xk[e])
        broad = np.sum(w_o[sel_b] * xk_arr[:, sel_b], axis=1) / np.sum(w_o[sel_b] * kk_arr[:, sel_b], axis=1)
        bc, rm, re = [], [], []
        for lo, hi in itertools.pairwise(edges):
            s = (L >= lo) & (L < hi)
            bc.append(float(np.sum(w_o[s] * L[s]) / np.sum(w_o[s])))
            v = np.sum(w_o[s] * xk_arr[:, s], axis=1) / np.sum(w_o[s] * kk_arr[:, s], axis=1)
            rm.append(float(v.mean()))
            re.append(float(v.std(ddof=1) / math.sqrt(n_sim)))
        na = np.asarray(null_cl[e])
        nr = np.sum(w_o[sel_b] * na[:, sel_b], axis=1) / np.sum(w_o[sel_b] * n0_map[e][sel_b])
        n0_over_tt = float(np.sum(w_o[sel_b] * n0_map[e][sel_b]) / np.sum(w_o[sel_b] * n0_tt[sel_b]))
        summary[e] = {
            "closure_30_1500_mean": float(broad.mean()),
            "closure_30_1500_err": float(broad.std(ddof=1) / math.sqrt(n_sim)),
            "null_over_n0_30_1500_mean": float(nr.mean()),
            "null_over_n0_30_1500_err": float(nr.std(ddof=1) / math.sqrt(len(nr))),
            "n0_over_tt_30_1500": n0_over_tt,
            "L_centers": bc,
            "closure_binned_mean": rm,
            "closure_binned_err": re,
            "n0_binned": _bin_spec(L, n0_map[e], edges)[1].tolist(),
            "null_binned_mean": _bin_spec(L, na.mean(0), edges)[1].tolist(),
            "null_binned_err": _bin_spec(L, na.std(0, ddof=1) / math.sqrt(len(na)), edges)[1].tolist(),
        }
        print(
            f"  [{e:4s}] closure(30-1500) = {broad.mean():.4f} +/- {broad.std(ddof=1)/math.sqrt(n_sim):.4f} | "
            f"null/N0 = {nr.mean():.4f} +/- {nr.std(ddof=1)/math.sqrt(len(nr)):.4f} | N0/N0_tt = {n0_over_tt:.3f}",
            flush=True,
        )
    # Also summarize plain TT normalized with C_ell^{lensed} (demonstrating the -1.7% non-perturbative bias)
    xk_len_arr = np.asarray(xk_tt_len)
    broad_len = np.sum(w_o[sel_b] * xk_len_arr[:, sel_b], axis=1) / np.sum(w_o[sel_b] * kk_arr[:, sel_b], axis=1)
    rm_len, re_len = [], []
    for lo, hi in itertools.pairwise(edges):
        s = (L >= lo) & (L < hi)
        v = np.sum(w_o[s] * xk_len_arr[:, s], axis=1) / np.sum(w_o[s] * kk_arr[:, s], axis=1)
        rm_len.append(float(v.mean()))
        re_len.append(float(v.std(ddof=1) / math.sqrt(n_sim)))
    summary["tt_lensed_weight"] = {
        "closure_30_1500_mean": float(broad_len.mean()),
        "closure_30_1500_err": float(broad_len.std(ddof=1) / math.sqrt(n_sim)),
        "closure_binned_mean": rm_len,
        "closure_binned_err": re_len,
    }
    print(f"  [tt_len] closure(30-1500) = {broad_len.mean():.4f} +/- {broad_len.std(ddof=1)/math.sqrt(n_sim):.4f} (using C_l^len instead of C_l^grad)", flush=True)
    summary["cl_kk_binned"] = _bin_spec(L, spec["kk"][: LMAX_O + 1], edges)[1].tolist()
    return summary


def make_figure(res: dict) -> None:
    plt.style.use(str(STYLE))
    cl = res["closure_lmax3500"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    meta = [
        ("tt", "Plain TT", "o", "C0"),
        ("gmv", "GMV (T+E+B)", "d", "C1"),
        ("psh", "Point-source hardened", "s", "C2"),
        ("prh", "Profile hardened (2.5')", "^", "C3"),
        ("gc", "Gradient cleaned (12 uK')", "v", "C4"),
    ]
    bc = np.asarray(cl["tt"]["L_centers"])
    ax = axes[0]
    ax.loglog(bc, cl["cl_kk_binned"], "k-", lw=1.6, label=r"$C_L^{\kappa\kappa}$ (CAMB)")
    for k, lab, mk, col in meta:
        ax.loglog(bc, cl[k]["n0_binned"], lw=1.3, color=col, label=lab)
        ax.errorbar(bc, cl[k]["null_binned_mean"], yerr=cl[k]["null_binned_err"], fmt=mk, ms=3.5, color=col, capsize=2)
    ax.set(xlabel=r"Multipole $L$", ylabel=r"$C_L^{\kappa\kappa},\; N_L^{(0),\kappa}$",
           title=r"Analytic $N_L^{(0)}$ & null sims ($\ell_{\max}=3500$)")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    for idx, (k, lab, mk, col) in enumerate(meta):
        shift = 1.0 + 0.025 * (idx - 2)
        ax.errorbar(bc * shift, cl[k]["closure_binned_mean"], yerr=cl[k]["closure_binned_err"],
                    fmt=mk, ms=4.0, color=col, capsize=2, label=lab)
    if "tt_lensed_weight" in cl:
        ax.errorbar(bc, cl["tt_lensed_weight"]["closure_binned_mean"], yerr=cl["tt_lensed_weight"]["closure_binned_err"],
                    fmt="o--", ms=3.2, lw=1.0, color="0.5", capsize=2, label=r"Plain TT ($C_\ell^{\rm len}$ weight)")
    ax.set(xscale="log", xlabel=r"Multipole $L$", ylabel=r"$\langle \hat\kappa \times \kappa_{\rm in}\rangle / \langle \kappa_{\rm in}^2\rangle$",
           ylim=(0.95, 1.04), title=r"Clean-sky closure (8 sims, $\mathrm{nside}=2048$, $C_\ell^{\rm grad}$ weights)")
    ax.legend(fontsize=7.2, ncol=2)

    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {FIG_OUT}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "12")))
    ap.add_argument("--nsim", type=int, default=8)
    ap.add_argument("--nnull", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    spec = _camb_spectra(3900)
    benches = run_benchmarks(spec, args.nthreads)
    closure = run_closure_ensemble(spec, 3500, args.nsim, args.nnull, args.nthreads)
    out = {
        "nside": NSIDE,
        "lmin_cmb": LMIN_C,
        "lmax_out": LMAX_O,
        "noise_t_uk_arcmin": NOISE_T_UK_ARCMIN,
        "noise_g_uk_arcmin": NOISE_G_UK_ARCMIN,
        "fwhm_arcmin": FWHM_ARCMIN,
        "nthreads": args.nthreads,
        "n_sim": args.nsim,
        "n_null": args.nnull,
        "benchmarks": benches,
        "closure_lmax3500": closure,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    make_figure(out)
    print(f"Done in {out['wall_s']}s, peak RSS {out['peak_rss_gib']} GiB -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
