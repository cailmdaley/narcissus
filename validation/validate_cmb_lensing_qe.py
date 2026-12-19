"""Validate and benchmark differentiable CMB lensing and full-sky QE in `narcissus.fields.cmb`.

Checks:
1. Map-for-map `lens_cmb` (T, Q, U) against `lenspyx.alm2lenmap` at `nside = 512`, `lmax = 1024`.
2. Ensemble-mean lensed CMB spectra (TT, EE, TE, BB) against CAMB at `nside = 512`.
3. Analytic `qe_response_n0` (`R_L^kappa`, `N_L^{(0),kappa}`) for `tt`, `pol`, and `gmv`
   (matched and unmatched filters) against `plancklens.qresp` and `plancklens.nhl`, plus
   alm-for-alm `reconstruct_cmb_lensing` against `plancklens.qest.eval_qe`.
4. Ensemble cross-spectrum `<kappa_hat x kappa_in> / <kappa_in x kappa_in>` (tt and gmv)
   and null unlensed auto-spectrum `<kappa_hat x kappa_hat> / N0` at `nside = 512`.
5. Correlated toy tSZ-like foreground bias: strictly negative, non-Gaussian clusters
   (`fg = -A * max(kappa - 1.5 sigma_kappa, 0)^2`, calibrated to ~10 uK RMS) versus an
   uncorrelated Gaussian foreground with the same power spectrum.
6. End-to-end reverse-mode gradients (`jax.grad`) through `lens_cmb`, `observe_cmb_maps`,
   and `reconstruct_cmb_lensing` (`tt` and `gmv`) against central finite differences with
   respect to `kappa_cmb`, `foreground`, and `unlensed_alm`.
7. Steady-state wall-clock speed and peak RSS (`VmHWM`) in fresh isolated processes
   (`nthreads = 2`) against `lenspyx` and `plancklens` at `nside = 256` and `nside = 512`.

Usage (from repository root):

    OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \
        .venv/bin/python validation/validate_cmb_lensing_qe.py \
        --ref-python /mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/venv-ref/bin/python \
        --plancklens-path /mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/plancklens
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
STYLE = REPO / "docs" / "assets" / "narcissus.mplstyle"
OUT_JSON = REPO / "validation" / "results" / "cmb_lensing_qe_validation.json"
FIG_SPEC = REPO / "docs" / "figures" / "cmb_lensing_spectra.png"
FIG_QE = REPO / "docs" / "figures" / "cmb_qe_validation.png"


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _camb_spectra(lmax: int) -> dict[str, np.ndarray]:
    import camb

    pars = camb.set_params(
        H0=67.36,
        ombh2=0.02237,
        omch2=0.1200,
        mnu=0.06,
        tau=0.0544,
        As=2.1e-9,
        ns=0.9649,
        lmax=lmax + 200,
        lens_potential_accuracy=2,
    )
    results = camb.get_results(pars)
    powers = results.get_cmb_power_spectra(pars, lmax=lmax, CMB_unit="muK", raw_cl=True)
    unl = powers["unlensed_scalar"]
    len_s = powers["lensed_scalar"]
    pp = results.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    ls = np.arange(lmax + 1, dtype=np.float64)
    kk = (0.5 * ls * (ls + 1.0)) ** 2 * pp
    return {
        "unl_tt": unl[:, 0].copy(),
        "unl_ee": unl[:, 1].copy(),
        "unl_bb": unl[:, 2].copy(),
        "unl_te": unl[:, 3].copy(),
        "len_tt": len_s[:, 0].copy(),
        "len_ee": len_s[:, 1].copy(),
        "len_bb": len_s[:, 2].copy(),
        "len_te": len_s[:, 3].copy(),
        "pp": pp.copy(),
        "kk": kk.copy(),
    }


def _bin_edges_and_avg(
    ells: np.ndarray,
    num: np.ndarray,
    den: np.ndarray,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """`(2L+1)`-weighted bandpower ratio."""
    w = 2.0 * ells + 1.0
    centers = []
    ratios = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (ells >= lo) & (ells < hi)
        if not np.any(sel):
            continue
        centers.append(np.sum(w[sel] * ells[sel]) / np.sum(w[sel]))
        ratios.append(np.sum(w[sel] * num[sel]) / np.sum(w[sel] * den[sel]))
    return np.asarray(centers), np.asarray(ratios)


def _bin_spec(ells: np.ndarray, cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 2.0 * ells + 1.0
    centers, vals = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (ells >= lo) & (ells < hi)
        if not np.any(sel):
            continue
        centers.append(np.sum(w[sel] * ells[sel]) / np.sum(w[sel]))
        vals.append(np.sum(w[sel] * cl[sel]) / np.sum(w[sel]))
    return np.asarray(centers), np.asarray(vals)


def _noise_and_beam(lmax: int, nlev_t_uk_arcmin: float, fwhm_arcmin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sigma = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ls * (ls + 1.0) * sigma * sigma)
    rad_per_arcmin = math.radians(1.0 / 60.0)
    nl_t = np.full(lmax + 1, (nlev_t_uk_arcmin * rad_per_arcmin) ** 2, dtype=np.float64)
    nl_p = 2.0 * nl_t
    return bl, nl_t, nl_p


def _run_ref_dump(scratch: Path, nthreads: int) -> None:
    """Run inside the reference venv (`lenspyx` + `plancklens`) to write exact comparison arrays."""
    import healpy as hp
    import lenspyx
    from plancklens import nhl, qest, qresp

    spec = np.load(scratch / "camb_spectra.npz")
    nside = 512
    lmax_c = 1024
    lmax_o = 512
    lmin = 20

    rng_alm = np.load(scratch / "parity_inputs.npz")
    tlm = rng_alm["tlm"]
    elm = rng_alm["elm"]
    blm = rng_alm["blm"]
    klm = rng_alm["klm"]
    ell, _ = hp.Alm.getlm(lmax_c)
    dlm = np.where(ell >= 1, 2.0 / np.sqrt(np.maximum(ell * (ell + 1.0), 1.0)), 0.0) * klm

    T_ref, Q_ref, U_ref = lenspyx.alm2lenmap(
        [tlm, elm, blm], dlm, ("healpix", {"nside": nside}), epsilon=1e-10, nthreads=nthreads
    )

    bl, nl_t, nl_p = _noise_and_beam(lmax_c, 10.0, 2.0)
    cl_w = {
        "tt": spec["len_tt"][: lmax_c + 1].copy(),
        "ee": spec["len_ee"][: lmax_c + 1].copy(),
        "te": spec["len_te"][: lmax_c + 1].copy(),
        "bb": spec["len_bb"][: lmax_c + 1].copy(),
    }
    cl_t = {
        "tt": cl_w["tt"] + nl_t / bl**2,
        "ee": cl_w["ee"] + nl_p / bl**2,
        "te": cl_w["te"].copy(),
        "bb": cl_w["bb"] + nl_p / bl**2,
    }
    cl_cmb_u = {k: v * 1.05 for k, v in cl_w.items()}
    ls = np.arange(lmax_c + 1, dtype=np.float64)
    mask = ls >= lmin

    out = dict(T_ref=T_ref, Q_ref=Q_ref, U_ref=U_ref)
    for name, pk in (("tt", "ptt"), ("pol", "p_p"), ("gmv", "p")):
        if name == "tt":
            fal = {"tt": np.where(mask & (cl_t["tt"] > 0), 1.0 / np.where(cl_t["tt"] > 0, cl_t["tt"], 1.0), 0.0)}
            bars = {"t": hp.almxfl(tlm, fal["tt"])}
        elif name == "pol":
            fal = {
                "ee": np.where(mask & (cl_t["ee"] > 0), 1.0 / np.where(cl_t["ee"] > 0, cl_t["ee"], 1.0), 0.0),
                "bb": np.where(mask & (cl_t["bb"] > 0), 1.0 / np.where(cl_t["bb"] > 0, cl_t["bb"], 1.0), 0.0),
            }
            bars = {"e": hp.almxfl(elm, fal["ee"]), "b": hp.almxfl(blm, fal["bb"])}
        else:
            det = cl_t["tt"] * cl_t["ee"] - cl_t["te"] ** 2
            ok = mask & (det > 0)
            sd = np.where(ok, det, 1.0)
            fal = {
                "tt": np.where(ok, cl_t["ee"] / sd, 0.0),
                "ee": np.where(ok, cl_t["tt"] / sd, 0.0),
                "te": np.where(ok, -cl_t["te"] / sd, 0.0),
                "bb": np.where(mask & (cl_t["bb"] > 0), 1.0 / np.where(cl_t["bb"] > 0, cl_t["bb"], 1.0), 0.0),
            }
            bars = {
                "t": hp.almxfl(tlm, fal["tt"]) + hp.almxfl(elm, fal["te"]),
                "e": hp.almxfl(tlm, fal["te"]) + hp.almxfl(elm, fal["ee"]),
                "b": hp.almxfl(blm, fal["bb"]),
            }
        out[f"r_{name}"] = qresp.get_response(pk, lmax_c, "p", cl_w, cl_w, fal, lmax_qlm=lmax_o)[0]
        out[f"n_{name}"] = nhl.get_nhl(pk, pk, cl_w, fal, lmax_c, lmax_c, lmax_out=lmax_o)[0]
        out[f"ru_{name}"] = qresp.get_response(pk, lmax_c, "p", cl_w, cl_cmb_u, fal, lmax_qlm=lmax_o)[0]
        fal_u = {k: v * 1.1 for k, v in fal.items()}
        out[f"nu_{name}"] = nhl.get_nhl(pk, pk, cl_w, fal_u, lmax_c, lmax_c, lmax_out=lmax_o)[0]
        glm, _ = qest.eval_qe(pk, lmax_c, cl_w, lambda f, b=bars: b[f], nside=nside, lmax_qlm=lmax_o, verbose=False)
        out[f"glm_{name}"] = glm

    np.savez(scratch / "ref_parity.npz", **out)


def _run_bench_case(code: str, task: str, nside: int, lmax_c: int, lmax_o: int, nthreads: int, scratch: Path) -> dict:
    spec = np.load(scratch / "camb_spectra.npz")
    bl, nl_t, nl_p = _noise_and_beam(lmax_c, 10.0, 2.0)
    cl_w = {
        "tt": spec["len_tt"][: lmax_c + 1].copy(),
        "ee": spec["len_ee"][: lmax_c + 1].copy(),
        "te": spec["len_te"][: lmax_c + 1].copy(),
        "bb": spec["len_bb"][: lmax_c + 1].copy(),
    }
    cl_t = {
        "tt": cl_w["tt"] + nl_t / bl**2,
        "ee": cl_w["ee"] + nl_p / bl**2,
        "te": cl_w["te"].copy(),
        "bb": cl_w["bb"] + nl_p / bl**2,
    }
    lmin = 20
    n_rep = 3

    if code == "narcissus":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        from narcissus.fields import cmb

        key = jax.random.key(0)
        k1, k2 = jax.random.split(key)
        teb = cmb.cmb_alm(
            spec["unl_tt"][: lmax_c + 1],
            spec["unl_ee"][: lmax_c + 1],
            spec["unl_te"][: lmax_c + 1],
            spec["unl_bb"][: lmax_c + 1],
            key=k1,
            lmax=lmax_c,
        )
        klm = cmb.gaussian_alm(spec["kk"][: lmax_c + 1], key=k2, lmax=lmax_c)

        if task == "lens":
            fn = jax.jit(lambda a, k: cmb.lens_cmb(a, k, nside=nside, kappa_is_alm=True, epsilon=1e-7, nthreads=nthreads))
            fn(teb, klm).block_until_ready()
            times = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                fn(teb, klm).block_until_ready()
                times.append(time.perf_counter() - t0)
        elif task.startswith("qe_"):
            _, est, grid = task.split("_")
            rk, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o, estimator=est, nthreads=nthreads)
            rk_j = jnp.asarray(rk)
            inp = teb[0] if est == "tt" else teb
            fn = jax.jit(
                lambda x: cmb.reconstruct_cmb_lensing(
                    x, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
                    estimator=est, response=rk_j, input_is_alm=True, return_alm=True,
                    grid=grid, nside_qe=nside, nthreads=nthreads,
                )
            )
            fn(inp).block_until_ready()
            times = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                fn(inp).block_until_ready()
                times.append(time.perf_counter() - t0)
        elif task.startswith("norm_"):
            est = task.split("_")[1]
            cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o, estimator=est, nthreads=nthreads)
            times = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o, estimator=est, nthreads=nthreads)
                times.append(time.perf_counter() - t0)
        else:
            raise ValueError(task)
    else:
        import healpy as hp
        import lenspyx
        from plancklens import nhl, qest, qresp

        rng = np.random.default_rng(0)
        nalm = hp.Alm.getsize(lmax_c)
        ell, m = hp.Alm.getlm(lmax_c)
        tlm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) * np.sqrt(spec["unl_tt"][ell] / 2.0)
        elm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) * np.sqrt(spec["unl_ee"][ell] / 2.0)
        blm = np.zeros_like(tlm)
        klm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) * np.sqrt(spec["kk"][ell] / 2.0)
        dlm = np.where(ell >= 1, 2.0 / np.sqrt(np.maximum(ell * (ell + 1.0), 1.0)), 0.0) * klm
        ls = np.arange(lmax_c + 1, dtype=np.float64)
        mask = ls >= lmin

        if task == "lens":
            lenspyx.alm2lenmap([tlm, elm, blm], dlm, ("healpix", {"nside": nside}), epsilon=1e-7, nthreads=nthreads)
            times = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                lenspyx.alm2lenmap([tlm, elm, blm], dlm, ("healpix", {"nside": nside}), epsilon=1e-7, nthreads=nthreads)
                times.append(time.perf_counter() - t0)
        elif task.startswith("qe_") or task.startswith("norm_"):
            est = task.split("_")[1]
            pk = "ptt" if est == "tt" else "p"
            if est == "tt":
                fal = {"tt": np.where(mask & (cl_t["tt"] > 0), 1.0 / np.where(cl_t["tt"] > 0, cl_t["tt"], 1.0), 0.0)}
                bars = {"t": hp.almxfl(tlm, fal["tt"])}
            else:
                det = cl_t["tt"] * cl_t["ee"] - cl_t["te"] ** 2
                ok = mask & (det > 0)
                sd = np.where(ok, det, 1.0)
                fal = {
                    "tt": np.where(ok, cl_t["ee"] / sd, 0.0),
                    "ee": np.where(ok, cl_t["tt"] / sd, 0.0),
                    "te": np.where(ok, -cl_t["te"] / sd, 0.0),
                    "bb": np.where(mask & (cl_t["bb"] > 0), 1.0 / np.where(cl_t["bb"] > 0, cl_t["bb"], 1.0), 0.0),
                }
                bars = {
                    "t": hp.almxfl(tlm, fal["tt"]) + hp.almxfl(elm, fal["te"]),
                    "e": hp.almxfl(tlm, fal["te"]) + hp.almxfl(elm, fal["ee"]),
                    "b": hp.almxfl(blm, fal["bb"]),
                }
            if task.startswith("qe_"):
                qest.eval_qe(pk, lmax_c, cl_w, lambda f: bars[f], nside=nside, lmax_qlm=lmax_o, verbose=False)
                times = []
                for _ in range(n_rep):
                    t0 = time.perf_counter()
                    qest.eval_qe(pk, lmax_c, cl_w, lambda f: bars[f], nside=nside, lmax_qlm=lmax_o, verbose=False)
                    times.append(time.perf_counter() - t0)
            else:
                qresp.get_response(pk, lmax_c, "p", cl_w, cl_w, fal, lmax_qlm=lmax_o)
                nhl.get_nhl(pk, pk, cl_w, fal, lmax_c, lmax_c, lmax_out=lmax_o)
                times = []
                for _ in range(n_rep):
                    t0 = time.perf_counter()
                    qresp.get_response(pk, lmax_c, "p", cl_w, cl_w, fal, lmax_qlm=lmax_o)
                    nhl.get_nhl(pk, pk, cl_w, fal, lmax_c, lmax_c, lmax_out=lmax_o)
                    times.append(time.perf_counter() - t0)
        else:
            raise ValueError(task)

    return {
        "code": code,
        "task": task,
        "nside": nside,
        "lmax_c": lmax_c,
        "lmax_o": lmax_o,
        "nthreads": nthreads,
        "median_s": float(np.median(times)),
        "min_s": float(np.min(times)),
        "peak_rss_gib": _peak_rss_gib(),
    }


def _plot_figures(
    spec: dict,
    ens_len: dict,
    qe_res: dict,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(str(STYLE))

    # Figure 1: Lensed CMB spectra vs CAMB
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex=True)
    ells = np.arange(len(spec["len_tt"]))
    dl_fac = ells * (ells + 1.0) / (2.0 * math.pi)
    edges = np.arange(20, 950, 30)
    panels = [
        ("tt", r"$D_\ell^{TT}\;[\mu\mathrm{K}^2]$", "TT"),
        ("ee", r"$D_\ell^{EE}\;[\mu\mathrm{K}^2]$", "EE"),
        ("te", r"$D_\ell^{TE}\;[\mu\mathrm{K}^2]$", "TE"),
        ("bb", r"$D_\ell^{BB}\;[\mu\mathrm{K}^2]$", "BB (lensing)"),
    ]
    for ax, (k, ylabel, title) in zip(axes.flat, panels, strict=True):
        l_ref = spec[f"len_{k}"]
        u_ref = spec[f"unl_{k}"]
        sel = (ells >= 20) & (ells <= 920)
        ax.plot(ells[sel], dl_fac[sel] * l_ref[sel], label="CAMB lensed", lw=1.6)
        if k != "bb":
            ax.plot(ells[sel], dl_fac[sel] * u_ref[sel], ls="--", alpha=0.65, lw=1.1, label="CAMB unlensed")
        mean_cl = ens_len[f"mean_{k}"]
        err_cl = ens_len[f"err_{k}"]
        bc, bm = _bin_spec(ells[: len(mean_cl)], dl_fac[: len(mean_cl)] * mean_cl, edges)
        _, be = _bin_spec(ells[: len(err_cl)], dl_fac[: len(err_cl)] * err_cl, edges)
        ax.errorbar(bc, bm, yerr=be, fmt="o", ms=3.5, capsize=2, label="narcissus (mean ± err)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if k == "tt":
            ax.legend(fontsize=8)
    axes[1, 0].set_xlabel(r"Multipole $\ell$")
    axes[1, 1].set_xlabel(r"Multipole $\ell$")
    fig.suptitle(r"Lensed CMB spectra at $\mathrm{nside}=512$ (24 realisations) vs CAMB", y=0.99)
    fig.tight_layout()
    FIG_SPEC.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_SPEC, dpi=180)
    plt.close(fig)

    # Figure 2: QE N0, cross-spectrum closure, and correlated toy tSZ bias
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    L = np.arange(len(qe_res["n0_tt"]))
    sel_l = (L >= 10) & (L <= 480)

    ax = axes[0]
    ax.loglog(L[sel_l], spec["kk"][: len(L)][sel_l], "k-", lw=1.4, label=r"$C_L^{\kappa\kappa}$ (CAMB)")
    for est, lab in (("tt", "TT"), ("pol", "Pol"), ("gmv", "GMV")):
        ax.loglog(L[sel_l], qe_res[f"n0_{est}"][sel_l], lw=1.3, label=rf"$N_L^{{(0)}}$ ({lab})")
    ax.loglog(L[sel_l][::12], qe_res["n0_ref_gmv"][sel_l][::12], "o", ms=2.8, mfc="none", label="plancklens GMV")
    edges_n0 = np.array([20, 50, 90, 140, 210, 300, 400, 480])
    bc, bm = _bin_spec(L, qe_res["null_gmv_mean"], edges_n0)
    _, be = _bin_spec(L, qe_res["null_gmv_err"], edges_n0)
    ax.errorbar(bc, bm, yerr=be, fmt="s", ms=3.0, capsize=2, label="Unlensed sim GMV")
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$C_L^{\kappa\kappa},\; N_L^{(0),\kappa}$")
    ax.set_title(r"Analytic $N_L^{(0)}$ vs plancklens")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    ax.axhline(1.0, color="k", lw=1.0, ls="--")
    for est, lab, shift in (("tt", "TT (clean)", -4.0), ("gmv", "GMV (clean)", 4.0)):
        bc = qe_res["bc_x"] + shift
        ax.errorbar(bc, qe_res[f"ratio_{est}"], yerr=qe_res[f"ratio_{est}_err"], fmt="o", ms=4, capsize=2.5, label=lab)
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$\langle \hat\kappa \times \kappa_{\rm in}\rangle / \langle \kappa_{\rm in}^2\rangle$")
    ax.set_title("Cross-spectrum closure (24 sims)")
    ax.set_ylim(0.90, 1.10)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.axhline(1.0, color="k", lw=1.0, ls="--")
    ax.errorbar(qe_res["bc_x"] - 5, qe_res["ratio_tt"], yerr=qe_res["ratio_tt_err"], fmt="o", ms=3.8, capsize=2, label="TT clean")
    ax.errorbar(qe_res["bc_x"], qe_res["ratio_tt_gauss"], yerr=qe_res["ratio_tt_gauss_err"], fmt="^", ms=3.8, capsize=2, label="TT + Gauss fg")
    ax.errorbar(qe_res["bc_x"] + 5, qe_res["ratio_tt_tsz"], yerr=qe_res["ratio_tt_tsz_err"], fmt="s", ms=4.0, capsize=2, label="TT + toy tSZ")
    ax.errorbar(qe_res["bc_x"] + 10, qe_res["ratio_gmv_tsz"], yerr=qe_res["ratio_gmv_tsz_err"], fmt="d", ms=3.8, capsize=2, label="GMV + toy tSZ")
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$\langle \hat\kappa \times \kappa_{\rm in}\rangle / \langle \kappa_{\rm in}^2\rangle$")
    ax.set_title("Correlated toy tSZ bias")
    ax.legend(fontsize=7.5)

    fig.suptitle(r"Full-sky quadratic estimator at $\mathrm{nside}=512$, $\ell_{\rm CMB}\in[20,1024]$, $10\,\mu\mathrm{K}$-arcmin", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_QE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="all", choices=["all", "ref-dump", "bench-case", "replot"])
    parser.add_argument("--ref-python", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/venv-ref/bin/python")
    parser.add_argument("--plancklens-path", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/plancklens")
    parser.add_argument("--scratch", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/val")
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--nsim", type=int, default=24)
    parser.add_argument("--reuse-ref", action="store_true", help="Reuse cached CAMB spectra and ref_parity.npz")
    parser.add_argument("--reuse-bench", action="store_true", help="Reuse cached benchmarks.json")
    # bench-case args
    parser.add_argument("--code", default="narcissus")
    parser.add_argument("--task", default="lens")
    parser.add_argument("--nside", type=int, default=512)
    parser.add_argument("--lmax-c", type=int, default=1024)
    parser.add_argument("--lmax-o", type=int, default=512)
    args = parser.parse_args()

    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    if args.mode == "ref-dump":
        _run_ref_dump(scratch, args.nthreads)
        return
    if args.mode == "bench-case":
        res = _run_bench_case(args.code, args.task, args.nside, args.lmax_c, args.lmax_o, args.nthreads, scratch)
        print(json.dumps(res))
        return

    if args.mode == "replot":
        spec = dict(np.load(scratch / "camb_spectra.npz"))
        pc = np.load(scratch / "plot_cache.npz")
        ens_len = {k[4:]: pc[k] for k in pc.files if k.startswith("ens_")}
        qe_res = {k[3:]: pc[k] for k in pc.files if k.startswith("qe_")}
        _plot_figures(spec, ens_len, qe_res)
        print("Replotted", FIG_SPEC, FIG_QE)
        return

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import cmb, sht

    nt = args.nthreads
    nside = 512
    lmax_c = 1024
    lmax_o = 512
    lmin = 20

    print("1. Computing CAMB spectra...", flush=True)
    if args.reuse_ref and (scratch / "camb_spectra.npz").exists():
        spec = dict(np.load(scratch / "camb_spectra.npz"))
    else:
        spec = _camb_spectra(lmax=1200)
        np.savez(scratch / "camb_spectra.npz", **spec)

    # Generate fixed parity inputs and run reference venv
    print("2. Running lenspyx + plancklens reference parity...", flush=True)
    k1, k2 = jax.random.split(jax.random.key(2026))
    teb = cmb.cmb_alm(
        spec["unl_tt"][: lmax_c + 1],
        spec["unl_ee"][: lmax_c + 1],
        spec["unl_te"][: lmax_c + 1],
        spec["unl_bb"][: lmax_c + 1],
        key=k1,
        lmax=lmax_c,
    )
    klm = cmb.gaussian_alm(spec["kk"][: lmax_c + 1], key=k2, lmax=lmax_c)
    if not (args.reuse_ref and (scratch / "ref_parity.npz").exists()):
        np.savez(
            scratch / "parity_inputs.npz",
            tlm=np.asarray(teb[0]),
            elm=np.asarray(teb[1]),
            blm=np.asarray(teb[2]),
            klm=np.asarray(klm),
        )
        env_ref = os.environ.copy()
        env_ref["OMP_NUM_THREADS"] = str(nt)
        env_ref["PYTHONPATH"] = f"{args.plancklens_path}:{env_ref.get('PYTHONPATH', '')}".rstrip(":")
        subprocess.run(
            [args.ref_python, str(Path(__file__).resolve()), "--mode", "ref-dump", "--scratch", str(scratch), "--nthreads", str(nt)],
            check=True,
            env=env_ref,
        )
    ref = np.load(scratch / "ref_parity.npz")

    lensed = cmb.lens_cmb(teb, klm, nside=nside, kappa_is_alm=True, epsilon=1e-10, nthreads=nt)
    lens_parity = {}
    for i, nm in enumerate(("T", "Q", "U")):
        r_arr = ref[f"{nm}_ref"]
        lens_parity[nm] = float(np.linalg.norm(np.asarray(lensed[i]) - r_arr) / np.linalg.norm(r_arr))
    print("   lens_cmb vs lenspyx rel RMS:", lens_parity, flush=True)

    bl, nl_t, nl_p = _noise_and_beam(lmax_c, 10.0, 2.0)
    cl_w = {
        "tt": spec["len_tt"][: lmax_c + 1].copy(),
        "ee": spec["len_ee"][: lmax_c + 1].copy(),
        "te": spec["len_te"][: lmax_c + 1].copy(),
        "bb": spec["len_bb"][: lmax_c + 1].copy(),
    }
    cl_t = {
        "tt": cl_w["tt"] + nl_t / bl**2,
        "ee": cl_w["ee"] + nl_p / bl**2,
        "te": cl_w["te"].copy(),
        "bb": cl_w["bb"] + nl_p / bl**2,
    }
    cl_cmb_u = {k: v * 1.05 for k, v in cl_w.items()}
    fal_gmv = cmb._build_ivf_filter_np(cl_t, lmin, lmax_c, "gmv")
    fal_u_map = {
        "tt": {k: v * 1.1 for k, v in cmb._build_ivf_filter_np(cl_t, lmin, lmax_c, "tt").items()},
        "pol": {k: v * 1.1 for k, v in cmb._build_ivf_filter_np(cl_t, lmin, lmax_c, "pol").items()},
        "gmv": {k: v * 1.1 for k, v in fal_gmv.items()},
    }

    L = np.arange(lmax_o + 1, dtype=np.float64)
    f_l = 0.5 * L * (L + 1.0)
    qe_parity = {}
    responses = {}
    n0s = {}
    for est in ("tt", "pol", "gmv"):
        rk, nk = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o, estimator=est, nthreads=nt)
        responses[est] = rk
        n0s[est] = nk
        r_ref = ref[f"r_{est}"]
        rk_ref = r_ref / np.where(f_l != 0, f_l, 1.0)
        n_ref = ref[f"n_{est}"] / np.where(r_ref != 0, r_ref**2, 1.0) * f_l**2

        rku, nku = cmb.qe_response_n0(
            cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
            estimator=est, cls_cmb=cl_cmb_u, cls_ivfs=fal_u_map[est], nthreads=nt,
        )
        ru_ref = ref[f"ru_{est}"]
        rku_ref = ru_ref / np.where(f_l != 0, f_l, 1.0)
        nu_ref = ref[f"nu_{est}"] / np.where(ru_ref != 0, ru_ref**2, 1.0) * f_l**2

        inp = teb[0] if est == "tt" else (teb[1:] if est == "pol" else teb)
        kh_hp = cmb.reconstruct_cmb_lensing(
            inp, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
            estimator=est, response=rk, input_is_alm=True, return_alm=True,
            grid="healpix", nside_qe=nside, nthreads=nt,
        )
        kh_gl = cmb.reconstruct_cmb_lensing(
            inp, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
            estimator=est, response=rk, input_is_alm=True, return_alm=True,
            grid="gl", nthreads=nt,
        )
        kh_ref = np.asarray(
            sht.almxfl(jnp.asarray(ref[f"glm_{est}"]), jnp.asarray(np.where(rk != 0, 1.0 / np.where(rk != 0, rk, 1.0), 0.0)), lmax=lmax_o)
        )
        sel = L >= 2
        qe_parity[est] = {
            "max_rel_R": float(np.max(np.abs(rk[sel] - rk_ref[sel]) / np.abs(rk_ref[sel]))),
            "max_rel_N0": float(np.max(np.abs(nk[sel] - n_ref[sel]) / np.abs(n_ref[sel]))),
            "max_rel_R_unmatched": float(np.max(np.abs(rku[sel] - rku_ref[sel]) / np.abs(rku_ref[sel]))),
            "max_rel_N0_unmatched": float(np.max(np.abs(nku[sel] - nu_ref[sel]) / np.abs(nu_ref[sel]))),
            "alm_rel_hp": float(np.linalg.norm(np.asarray(kh_hp) - kh_ref) / np.linalg.norm(kh_ref)),
            "alm_rel_gl": float(np.linalg.norm(np.asarray(kh_gl) - kh_ref) / np.linalg.norm(kh_ref)),
        }
    print("   qe parity:", json.dumps(qe_parity, indent=2), flush=True)

    # 3. Ensemble: lensed spectra + QE cross-spectrum + null N0 + toy tSZ bias
    print(f"3. Running {args.nsim}-realisation ensemble at nside={nside}...", flush=True)
    lmax_unl = 1200
    bl_j = jnp.asarray(bl)
    rk_tt_j = jnp.asarray(responses["tt"])
    rk_gmv_j = jnp.asarray(responses["gmv"])

    lens_jit = jax.jit(lambda a, k: cmb.lens_cmb(a, k, nside=nside, lmax_cmb=lmax_unl, lmax_kappa=lmax_c, kappa_is_alm=True, epsilon=1e-7, nthreads=nt))
    qe_tt_jit = jax.jit(
        lambda m: cmb.reconstruct_cmb_lensing(
            m, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
            estimator="tt", beam_ell=bl_j, response=rk_tt_j, return_alm=True, grid="gl", niter=3, nthreads=nt,
        )
    )
    qe_gmv_jit = jax.jit(
        lambda m: cmb.reconstruct_cmb_lensing(
            m, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
            estimator="gmv", beam_ell=bl_j, response=rk_gmv_j, return_alm=True, grid="gl", niter=3, nthreads=nt,
        )
    )
    obs_jit = jax.jit(
        lambda m, fg, k: cmb.observe_cmb_maps(
            m, beam_ell=bl_j, foreground=fg, noise_cl=nl_t, noise_cl_pol=nl_p, key=k, lmax=lmax_c, niter=3, nthreads=nt
        )
    )

    # Calibrate toy tSZ amplitude to 15 uK RMS (strong enough for unmistakable detection in 24 sims at lmax=1024)
    cl_len_list = {k: [] for k in ("tt", "ee", "te", "bb")}
    kk_in_list = []
    xk_tt_list, xk_gmv_list = [], []
    xk_tt_tsz_list, xk_gmv_tsz_list, xk_tt_gauss_list = [], [], []
    null_gmv_list = []

    sigma_k = math.sqrt(float(np.sum((2 * np.arange(lmax_c + 1) + 1) * spec["kk"][: lmax_c + 1]) / (4 * math.pi)))
    tsz_amp = None
    fg_rms_vals = []

    for i in range(args.nsim):
        kc, kk, kn, kg = jax.random.split(jax.random.key(10_000 + i), 4)
        alm_u = cmb.cmb_alm(spec["unl_tt"], spec["unl_ee"], spec["unl_te"], spec["unl_bb"], key=kc, lmax=lmax_unl)
        kap_alm = cmb.gaussian_alm(spec["kk"][: lmax_c + 1], key=kk, lmax=lmax_c)
        kap_alm_o = cmb._truncate_alm(kap_alm, lmax_c, lmax_o)
        kk_in_list.append(np.asarray(sht.alm2cl(kap_alm_o, lmax=lmax_o)))

        lensed_m = lens_jit(alm_u, kap_alm)
        # Measure lensed CMB spectra
        lt = sht.map2alm(lensed_m[0], lmax_c, spin=0, niter=3, nthreads=nt)
        leb = sht.map2alm(lensed_m[1:], lmax_c, spin=2, niter=3, nthreads=nt)
        cl_len_list["tt"].append(np.asarray(sht.alm2cl(lt, lmax=lmax_c)))
        cl_len_list["ee"].append(np.asarray(sht.alm2cl(leb[0], lmax=lmax_c)))
        cl_len_list["bb"].append(np.asarray(sht.alm2cl(leb[1], lmax=lmax_c)))
        cl_len_list["te"].append(np.asarray(sht.alm2cl(lt, leb[0], lmax=lmax_c)))

        # Clean observation + QE
        zero_fg = jnp.zeros(sht.nside2npix(nside), dtype=lensed_m.dtype)
        obs_clean = obs_jit(lensed_m, zero_fg, kn)
        kh_tt = qe_tt_jit(obs_clean[0])
        kh_gmv = qe_gmv_jit(obs_clean)
        xk_tt_list.append(np.asarray(sht.alm2cl(kh_tt, kap_alm_o, lmax=lmax_o)))
        xk_gmv_list.append(np.asarray(sht.alm2cl(kh_gmv, kap_alm_o, lmax=lmax_o)))

        # Toy tSZ-like foreground correlated with kappa_in (negative in massive peaks -> <fg fg kappa> != 0)
        kap_map = sht.alm2map(kap_alm, nside, lmax=lmax_c, spin=0, nthreads=nt)
        raw_tsz = -jnp.maximum(kap_map - 1.5 * sigma_k, 0.0) ** 2
        raw_tsz = raw_tsz - jnp.mean(raw_tsz)
        if tsz_amp is None:
            tsz_amp = 15.0 / float(jnp.std(raw_tsz))
        fg_tsz = raw_tsz * tsz_amp
        fg_rms_vals.append(float(jnp.std(fg_tsz)))
        obs_tsz = obs_jit(lensed_m, fg_tsz, kn)
        xk_tt_tsz_list.append(np.asarray(sht.alm2cl(qe_tt_jit(obs_tsz[0]), kap_alm_o, lmax=lmax_o)))
        xk_gmv_tsz_list.append(np.asarray(sht.alm2cl(qe_gmv_jit(obs_tsz), kap_alm_o, lmax=lmax_o)))

        # Uncorrelated Gaussian foreground with the same power spectrum
        fg_alm = sht.map2alm(fg_tsz, lmax_c, spin=0, niter=1, nthreads=nt)
        fg_cl = sht.alm2cl(fg_alm, lmax=lmax_c)
        fg_gauss = cmb.gaussian_map(fg_cl, nside, key=kg, lmax=lmax_c, nthreads=nt)
        obs_gauss = obs_jit(lensed_m, fg_gauss, kn)
        xk_tt_gauss_list.append(np.asarray(sht.alm2cl(qe_tt_jit(obs_gauss[0]), kap_alm_o, lmax=lmax_o)))

        # Null unlensed Gaussian CMB with cls_total (for N0 check)
        if i < 12:
            knu = jax.random.key(20_000 + i)
            alm_null = cmb.cmb_alm(cl_t["tt"], cl_t["ee"], cl_t["te"], cl_t["bb"], key=knu, lmax=lmax_c)
            kh_null = cmb.reconstruct_cmb_lensing(
                alm_null, cl_w, cl_t, lmax_cmb=lmax_c, lmin_cmb=lmin, lmax_out=lmax_o,
                estimator="gmv", response=rk_gmv_j, input_is_alm=True, return_alm=True, grid="gl", nthreads=nt,
            )
            null_gmv_list.append(np.asarray(sht.alm2cl(kh_null, lmax=lmax_o)))

        if (i + 1) % 6 == 0:
            print(f"   done {i + 1}/{args.nsim}", flush=True)

    ens_len = {}
    len_summary = {}
    ells_c = np.arange(lmax_c + 1, dtype=np.float64)
    w_c = 2.0 * ells_c + 1.0
    sel_spec = (ells_c >= 50) & (ells_c <= 850)
    for k in ("tt", "ee", "te", "bb"):
        arr = np.asarray(cl_len_list[k])
        ens_len[f"mean_{k}"] = arr.mean(axis=0)
        ens_len[f"err_{k}"] = arr.std(axis=0, ddof=1) / math.sqrt(args.nsim)
        ref_k = spec[f"len_{k}"][: lmax_c + 1]
        if k != "te":
            per_sim = np.sum(w_c[sel_spec] * arr[:, sel_spec], axis=1) / np.sum(w_c[sel_spec] * ref_k[sel_spec])
            len_summary[k] = {
                "ratio_mean": float(per_sim.mean()),
                "ratio_err": float(per_sim.std(ddof=1) / math.sqrt(args.nsim)),
            }

    kk_in_arr = np.asarray(kk_in_list)
    edges_x = np.array([20, 60, 110, 170, 240, 320, 420])
    w_o = 2.0 * L + 1.0
    sel_x = (L >= 20) & (L <= 400)

    def _ratio_stats(xk_list):
        xk = np.asarray(xk_list)
        # Jackknife/per-sim bandpower ratio wrt <kk_in>
        per_sim_broad = np.sum(w_o[sel_x] * xk[:, sel_x], axis=1) / np.sum(w_o[sel_x] * kk_in_arr[:, sel_x], axis=1)
        bc_out = []
        rm, re = [], []
        for lo, hi in zip(edges_x[:-1], edges_x[1:], strict=True):
            s = (L >= lo) & (L < hi)
            bc_out.append(float(np.sum(w_o[s] * L[s]) / np.sum(w_o[s])))
            vals = np.sum(w_o[s] * xk[:, s], axis=1) / np.sum(w_o[s] * kk_in_arr[:, s], axis=1)
            rm.append(float(vals.mean()))
            re.append(float(vals.std(ddof=1) / math.sqrt(args.nsim)))
        return (
            np.asarray(bc_out),
            np.asarray(rm),
            np.asarray(re),
            float(per_sim_broad.mean()),
            float(per_sim_broad.std(ddof=1) / math.sqrt(args.nsim)),
        )

    bc_x, r_tt, re_tt, b_tt, be_tt = _ratio_stats(xk_tt_list)
    _, r_gmv, re_gmv, b_gmv, be_gmv = _ratio_stats(xk_gmv_list)
    _, r_tt_tsz, re_tt_tsz, b_tt_tsz, be_tt_tsz = _ratio_stats(xk_tt_tsz_list)
    _, r_gmv_tsz, re_gmv_tsz, b_gmv_tsz, be_gmv_tsz = _ratio_stats(xk_gmv_tsz_list)
    _, r_tt_gauss, re_tt_gauss, b_tt_gauss, be_tt_gauss = _ratio_stats(xk_tt_gauss_list)

    null_arr = np.asarray(null_gmv_list)
    null_ratios = np.sum(w_o[sel_x] * null_arr[:, sel_x], axis=1) / np.sum(w_o[sel_x] * n0s["gmv"][sel_x])

    # 4. Gradients vs central finite differences
    print("4. Checking end-to-end gradients against finite differences...", flush=True)
    ns_g, lc_g, lo_g = 16, 20, 16
    ls_g = np.arange(lc_g + 1, dtype=np.float64)
    cl_wg = {k: np.where(ls_g >= 2, v[: lc_g + 1], 0.0) for k, v in cl_w.items()}
    cl_tg = {k: np.where(ls_g >= 2, v[: lc_g + 1], 0.0) for k, v in cl_t.items()}
    bl_g = jnp.asarray(np.exp(-0.5 * ls_g * (ls_g + 1.0) * math.radians(1.0) ** 2))
    ka, kk_g, kf, kw = jax.random.split(jax.random.key(77), 4)
    alm_ug = cmb.cmb_alm(cl_wg["tt"], cl_wg["ee"], cl_wg["te"], cl_wg["bb"], key=ka, lmax=lc_g)
    kap_g = cmb.gaussian_map(np.where((ls_g >= 2) & (ls_g <= 12), spec["kk"][: lc_g + 1] * 1e2, 0.0), ns_g, key=kk_g, lmax=lc_g)
    fg_g = jax.random.normal(kf, (sht.nside2npix(ns_g),)) * 1.0
    w_alm = cmb.gaussian_alm(np.ones(lo_g + 1), key=kw, lmax=lo_g)

    rng_fd = np.random.default_rng(1)
    dk = jnp.asarray(rng_fd.standard_normal(kap_g.shape)) * 1e-6
    df = jnp.asarray(rng_fd.standard_normal(fg_g.shape)) * 1e-5
    du_real = jnp.asarray(rng_fd.standard_normal((3, (lc_g + 1) ** 2))) * 1e-5
    grad_summary = {}
    for est in ("tt", "gmv"):
        rk_g, _ = cmb.qe_response_n0(cl_wg, cl_tg, lmax_cmb=lc_g, lmin_cmb=2, lmax_out=lo_g, estimator=est)
        rk_gj = jnp.asarray(rk_g)

        def loss(kap, fg, u_real):
            u = sht.real_to_complex_alm(u_real, lc_g)
            inp_u = u[0] if est == "tt" else u
            lm = cmb.lens_cmb(inp_u, kap, nside=ns_g, lmax_cmb=lc_g, lmax_kappa=lc_g, epsilon=1e-10)
            om = cmb.observe_cmb_maps(lm, beam_ell=bl_g, foreground=fg, lmax=lc_g)
            kh = cmb.reconstruct_cmb_lensing(
                om, cl_wg, cl_tg, lmax_cmb=lc_g, lmin_cmb=2, lmax_out=lo_g,
                estimator=est, beam_ell=bl_g, response=rk_gj, return_alm=True,
            )
            return sht.alm_inner_product(kh, w_alm, lmax=lo_g)

        u0_real = sht.complex_alm_to_real(alm_ug, lc_g)
        gk, gf, gu = jax.grad(loss, argnums=(0, 1, 2))(kap_g, fg_g, u0_real)
        fd_k = (loss(kap_g + dk, fg_g, u0_real) - loss(kap_g - dk, fg_g, u0_real)) / 2.0
        fd_f = (loss(kap_g, fg_g + df, u0_real) - loss(kap_g, fg_g - df, u0_real)) / 2.0
        fd_u = (loss(kap_g, fg_g, u0_real + du_real) - loss(kap_g, fg_g, u0_real - du_real)) / 2.0
        grad_summary[est] = {
            "kappa_rel": float(abs(jnp.sum(gk * dk) - fd_k) / abs(fd_k)),
            "foreground_rel": float(abs(jnp.sum(gf * df) - fd_f) / abs(fd_f)),
            "unlensed_alm_rel": float(abs(jnp.sum(gu * du_real) - fd_u) / abs(fd_u)),
        }
    print("   gradients:", grad_summary, flush=True)

    # 5. Speed and peak memory benchmarks in fresh isolated subprocesses
    print("5. Running speed and memory benchmarks...", flush=True)
    bench_cache = scratch / "benchmarks.json"
    if args.reuse_bench and bench_cache.exists():
        benchmarks = json.loads(bench_cache.read_text(encoding="utf-8"))
        for b in benchmarks:
            print(f"   (cached) {b['code']:9s} {b['task']:14s} nside={b['nside']}: {b['median_s']:.3f}s, {b['peak_rss_gib']:.2f} GiB", flush=True)
    else:
        bench_cases = []
        for ns_b, lc_b, lo_b in ((256, 512, 256), (512, 1024, 512)):
            for task in ("lens", "qe_tt_gl", "qe_tt_healpix", "qe_gmv_gl", "qe_gmv_healpix", "norm_tt", "norm_gmv"):
                bench_cases.append(("narcissus", task, ns_b, lc_b, lo_b))
            for task in ("lens", "qe_tt", "qe_gmv", "norm_tt", "norm_gmv"):
                bench_cases.append(("ref", task, ns_b, lc_b, lo_b))

        benchmarks = []
        for code, task, ns_b, lc_b, lo_b in bench_cases:
            py = sys.executable if code == "narcissus" else args.ref_python
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(nt)
            if code == "narcissus":
                env["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={nt}"
            else:
                env["PYTHONPATH"] = f"{args.plancklens_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
            proc = subprocess.run(
                [
                    py, str(Path(__file__).resolve()), "--mode", "bench-case",
                    "--code", code, "--task", task, "--nside", str(ns_b),
                    "--lmax-c", str(lc_b), "--lmax-o", str(lo_b),
                    "--nthreads", str(nt), "--scratch", str(scratch),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            line = proc.stdout.strip().splitlines()[-1]
            benchmarks.append(json.loads(line))
            print(f"   {code:9s} {task:14s} nside={ns_b}: {benchmarks[-1]['median_s']:.3f}s, {benchmarks[-1]['peak_rss_gib']:.2f} GiB", flush=True)
        bench_cache.write_text(json.dumps(benchmarks, indent=2) + "\n", encoding="utf-8")

    # 6. Save results and plots
    r_ref_gmv = ref["r_gmv"]
    n0_ref_gmv = ref["n_gmv"] / np.where(r_ref_gmv != 0, r_ref_gmv**2, 1.0) * f_l**2
    qe_res = {
        "n0_tt": n0s["tt"],
        "n0_pol": n0s["pol"],
        "n0_gmv": n0s["gmv"],
        "n0_ref_gmv": n0_ref_gmv,
        "null_gmv_mean": null_arr.mean(axis=0),
        "null_gmv_err": null_arr.std(axis=0, ddof=1) / math.sqrt(len(null_arr)),
        "edges_x": edges_x,
        "bc_x": bc_x,
        "ratio_tt": r_tt,
        "ratio_tt_err": re_tt,
        "ratio_gmv": r_gmv,
        "ratio_gmv_err": re_gmv,
        "ratio_tt_tsz": r_tt_tsz,
        "ratio_tt_tsz_err": re_tt_tsz,
        "ratio_gmv_tsz": r_gmv_tsz,
        "ratio_gmv_tsz_err": re_gmv_tsz,
        "ratio_tt_gauss": r_tt_gauss,
        "ratio_tt_gauss_err": re_tt_gauss,
    }
    np.savez(scratch / "plot_cache.npz", **{f"ens_{k}": v for k, v in ens_len.items()}, **{f"qe_{k}": v for k, v in qe_res.items()})
    _plot_figures(spec, ens_len, qe_res)

    summary = {
        "config": {"nside": nside, "lmax_cmb": lmax_c, "lmin_cmb": lmin, "lmax_out": lmax_o, "nsim": args.nsim, "nthreads": nt, "nlev_t_uk_arcmin": 10.0, "fwhm_arcmin": 2.0},
        "lens_parity_vs_lenspyx": lens_parity,
        "lensed_spectra_vs_camb_50_850": len_summary,
        "qe_parity_vs_plancklens": qe_parity,
        "ensemble_cross_20_400": {
            "tt_clean": {"mean": b_tt, "err": be_tt},
            "gmv_clean": {"mean": b_gmv, "err": be_gmv},
            "tt_toy_tsz": {"mean": b_tt_tsz, "err": be_tt_tsz, "fg_rms_uk": float(np.mean(fg_rms_vals))},
            "gmv_toy_tsz": {"mean": b_gmv_tsz, "err": be_gmv_tsz},
            "tt_gauss_fg": {"mean": b_tt_gauss, "err": be_tt_gauss},
            "null_gmv_auto_over_n0": {"mean": float(null_ratios.mean()), "err": float(null_ratios.std(ddof=1) / math.sqrt(len(null_ratios)))},
        },
        "gradients_vs_fd": grad_summary,
        "benchmarks": benchmarks,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Wrote", OUT_JSON, FIG_SPEC, FIG_QE, flush=True)
    print(json.dumps(summary["ensemble_cross_20_400"], indent=2), flush=True)
    print(json.dumps(summary["lensed_spectra_vs_camb_50_850"], indent=2), flush=True)


if __name__ == "__main__":
    main()
