"""Validate per-shell `narcissus.fields.gptg` against Takahashi et al. (2017) N-body matter shells.

Compares per-shell shifted lognormal (`lambda = 1` and skewness-matched) against per-shell
4-parameter DoubleLog (`G4_inv`) and 5-parameter GPTG (`G5_inv`) on 16 Takahashi `r000`
matter shells (`0 < chi < 2400 Mpc/h`, `z_s = 1.0334`, `nside = 1024`, `lmax = 2048`).

Tests both:
1. Unsmoothed shells: fit each transform to the native `nside = 1024` shells, generate
   correlated shells (`ncorr = 3`, `ncorr_full_below_ell = 50`), Born-project to `kappa`,
   and smooth `kappa` to 5 and 10 arcmin FWHM.
2. Scale-matched (5 arcmin) shells: because Born projection and isotropic smoothing commute,
   fit each transform to 5-arcmin-smoothed reference shells with target spectra `B_ell^2 C_ell^{ij}`
   and Born-project directly to smoothed `kappa`.

Writes `validation/results/gptg_pershell.json` and `docs/figures/gptg_pershell.png`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import resource
import time

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import gptg, lensing, lognormal, nbody, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"
RESULTS_PATH = ROOT / "validation" / "results" / "gptg_pershell.json"
FIG_PATH = ROOT / "docs" / "figures" / "gptg_pershell.png"

H = 0.7
COSMO_KW = dict(omega_m=0.279, omega_b=0.046, h=H, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0, w0=-1.0)
N_SHELLS = 16  # zs16 (z_s = 1.0334, chi = 2400 Mpc/h)
CHI_EDGES = np.arange(N_SHELLS + 1) * 150.0 / H  # comoving Mpc
NSIDE = 1024
LMAX = 2 * NSIDE
ELL_EDGES = np.array([20, 50, 100, 200, 400, 700, 1100, 1500, 1950])
PDF_NU = np.linspace(-4.0, 6.0, 41)
PEAK_NU = np.linspace(-4.0, 6.0, 21)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _born_weights_zs16() -> np.ndarray:
    cosmo = theory.Cosmology(**COSMO_KW)
    bg = nbody.background(cosmo)
    d_h = 299792.458 / 100.0 / H
    centres = 0.5 * (CHI_EDGES[1:] + CHI_EDGES[:-1])
    a = np.asarray(bg.a_of_chi(jnp.asarray(centres)))
    z = 1.0 / a - 1.0
    e = np.asarray(bg.at(bg.e, jnp.asarray(a)))
    w = lensing.born_weights(
        np.array([CHI_EDGES[-1]]) / d_h, z, np.ones_like(z), centres / d_h, e,
        COSMO_KW["omega_m"], chi_edges=CHI_EDGES / d_h,
    )
    return np.asarray(w[0], dtype=np.float64)


def _fit_lognormal_shift_from_skew(var: float, skew: float) -> float:
    std = math.sqrt(var)
    roots = np.roots([1.0, 0.0, 3.0, -abs(skew)])
    y = float(np.real(roots[np.isreal(roots)][0]))
    return std / max(y, 1e-6)


def _extrema_counts_chunked(
    m: np.ndarray,
    mu: float,
    sigma_ref: float,
    neighbours: np.ndarray,
    edges: np.ndarray,
    chunk: int = 1_048_576,
) -> tuple[np.ndarray, np.ndarray]:
    npix = m.shape[0]
    peaks = np.zeros(len(edges) - 1, dtype=np.int64)
    minima = np.zeros(len(edges) - 1, dtype=np.int64)
    inv_sig = np.float32(1.0 / sigma_ref)
    mu32 = np.float32(mu)
    for start in range(0, npix, chunk):
        end = min(start + chunk, npix)
        mc = m[start:end]
        nb_idx = neighbours[:, start:end]
        valid = nb_idx >= 0
        nb = m[np.where(valid, nb_idx, 0)]
        is_pk = np.all((mc[None, :] > nb) | (~valid), axis=0)
        is_mn = np.all((mc[None, :] < nb) | (~valid), axis=0)
        if np.any(is_pk):
            peaks += np.histogram((mc[is_pk] - mu32) * inv_sig, bins=edges)[0]
        if np.any(is_mn):
            minima += np.histogram((mc[is_mn] - mu32) * inv_sig, bins=edges)[0]
    return peaks, minima


def _map_stats(m32: np.ndarray, sigma_ref: float, neighbours: np.ndarray) -> dict:
    mu = float(np.mean(m32, dtype=np.float64))
    centered = (m32 - np.float32(mu)).astype(np.float64)
    var = float(np.mean(centered**2))
    std = math.sqrt(var)
    z = centered / std
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4) - 3.0)
    del centered, z
    nu32 = (m32 - np.float32(mu)) / np.float32(sigma_ref)
    pdf_counts, _ = np.histogram(nu32, bins=PDF_NU)
    pdf = pdf_counts / (m32.size * np.diff(PDF_NU))
    vmin = float(nu32.min())
    vmax = float(nu32.max())
    del nu32
    peaks, minima = _extrema_counts_chunked(m32, mu, sigma_ref, neighbours, PEAK_NU)
    return dict(
        mean=mu, std=std, skew=skew, kurt=kurt, nu_min=vmin, nu_max=vmax,
        pdf=pdf, peaks=peaks.astype(np.float64), minima=minima.astype(np.float64),
    )


def _smooth_map(m32: np.ndarray, beam: np.ndarray, iter_alm: int = 1) -> tuple[np.ndarray, np.ndarray]:
    alm = hp.map2alm(m32.astype(np.float64), lmax=LMAX, iter=iter_alm)
    alm_sm = hp.almxfl(alm, beam)
    del alm
    cl_sm = hp.alm2cl(alm_sm)
    m_sm = hp.alm2map(alm_sm, NSIDE, lmax=LMAX)
    del alm_sm
    m_sm -= np.mean(m_sm)
    return m_sm.astype(np.float32), cl_sm


def _bin_cl(cl: np.ndarray, edges: np.ndarray = ELL_EDGES) -> tuple[np.ndarray, np.ndarray]:
    ells = np.arange(cl.shape[-1], dtype=np.float64)
    w = 2.0 * ells + 1.0
    xc, yc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ells >= a) & (ells < b)
        xc.append(np.sum(w[m] * ells[m]) / np.sum(w[m]))
        yc.append(np.sum(w[m] * cl[..., m], axis=-1) / np.sum(w[m]))
    return np.asarray(xc), np.stack(yc, axis=-1)


def _solve_and_run_workflow(
    name: str,
    ref_shells: np.ndarray,
    cls_target: np.ndarray,
    weights: np.ndarray,
    kappa_refs: dict[str, tuple[np.ndarray, dict, np.ndarray]],
    beams: dict[str, np.ndarray],
    neighbours: np.ndarray,
    n_real: int,
    nthreads: int,
    *,
    already_smoothed: str | None = None,
) -> dict:
    """Fit per-shell LN, G4, G5 to `ref_shells`, draw `n_real` lightcones, and evaluate `kappa`."""
    print(f"\n=== Workflow: {name} (n_real={n_real}, already_smoothed={already_smoothed}) ===", flush=True)
    n_s = ref_shells.shape[0]
    shifts_skew = np.empty(n_s, dtype=np.float64)
    p_g4 = np.empty((n_s, 4), dtype=np.float64)
    p_g5 = np.empty((n_s, 5), dtype=np.float64)
    shell_moments = []

    t0 = time.perf_counter()
    for s in range(n_s):
        d = ref_shells[s].astype(np.float64)
        d = d - d.mean()
        var = float(np.var(d))
        std = math.sqrt(var)
        sk = float(np.mean((d / std) ** 3))
        ku = float(np.mean((d / std) ** 4) - 3.0)
        shifts_skew[s] = _fit_lognormal_shift_from_skew(var, sk)
        # Subsample every 4th pixel (3.1M pixels) for fast quantile fitting
        sub = d[::4]
        p_g4[s] = gptg.fit_gptg_params(sub, five_param=False)
        p_g5[s] = gptg.fit_gptg_params(sub, five_param=True)
        shell_moments.append(dict(shell=s, std=std, skew=sk, kurt=ku, ln_shift=float(shifts_skew[s])))
    print(f"  fitted {n_s} shells in {time.perf_counter() - t0:.1f}s", flush=True)

    cls_j = jnp.asarray(cls_target, dtype=jnp.float64)
    kw = dict(ncorr=3, ncorr_full_below_ell=50, nthreads=nthreads)

    model_specs = [
        ("ln_skew", "ln", shifts_skew),
        ("g4", "gptg", p_g4),
        ("g5", "gptg", p_g5),
    ]
    if already_smoothed is None:
        model_specs.insert(0, ("ln_one", "ln", np.ones(n_s, dtype=np.float64)))

    solvers = {}
    for mname, kind, param in model_specs:
        t0 = time.perf_counter()
        if kind == "ln":
            gls = lognormal.solve_gaussian_spectra(cls_j, shifts=jnp.asarray(param), cltol=1e-10, **kw)
            scales = jnp.sqrt(jnp.maximum(lognormal.cl2var(jnp.diagonal(cls_j, axis1=0, axis2=1).T), 0.0))
        else:
            gls, scales = gptg.solve_gptg_spectra(
                cls_j, jnp.asarray(param, dtype=jnp.float64), order=32, n_quad=96, cltol=1e-10, **kw
            )
        gls, factor = lognormal.ensure_positive_definite(gls)
        gls.block_until_ready()
        dt = time.perf_counter() - t0
        shrunk = int(np.sum(np.asarray(factor) < 1.0))
        var_g = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
        solvers[mname] = (
            kind, param, gls.astype(jnp.float32), var_g.astype(jnp.float32),
            scales.astype(jnp.float32), dt, shrunk,
        )
        print(f"  solve {mname:8s}: {dt:.1f}s, shrunk_ells={shrunk}/{LMAX+1}", flush=True)

    scales_eval = [already_smoothed] if already_smoothed is not None else ["5arcmin", "10arcmin"]
    kappa_stats = {m: {sc: [] for sc in scales_eval} for m in solvers}
    kappa_cls = {m: {sc: np.zeros((n_real, LMAX + 1), dtype=np.float64) for sc in scales_eval} for m in solvers}
    shell_diag = {m: [] for m in solvers}
    gen_times = {m: [] for m in solvers}

    for r in range(n_real):
        lat = lognormal.white_noise_latents(jax.random.key(3000 + r), LMAX, shape=(n_s,), dtype=jnp.float32)
        for mname, (kind, param, gls, var_g, sc, _, _) in solvers.items():
            t0 = time.perf_counter()
            alms = lognormal.correlate_latents(gls, lat, lmax=LMAX, ncorr=3, ncorr_full_below_ell=50)
            if kind == "ln":
                sh = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, var_g, NSIDE, lmax=LMAX, shifts=jnp.asarray(param, dtype=jnp.float32), nthreads=nthreads
                )
            else:
                sh = gptg.gaussian_alms_to_gptg_shells(
                    alms, jnp.asarray(param, dtype=jnp.float32), sc, NSIDE,
                    variances=var_g, lmax=LMAX, n_quad=96, nthreads=nthreads,
                )
            sh_np = np.asarray(jax.block_until_ready(sh), dtype=np.float32)
            gen_times[mname].append(time.perf_counter() - t0)
            del alms, sh

            # Check single-shell skew/kurt on representative shell 8 (z ~ 0.45)
            d8 = sh_np[8].astype(np.float64)
            d8 -= d8.mean()
            z8 = d8 / np.std(d8)
            shell_diag[mname].append((float(np.mean(z8**3)), float(np.mean(z8**4) - 3.0)))

            kap = np.tensordot(weights, sh_np.astype(np.float64), axes=(0, 0)).astype(np.float32)
            kap -= np.float32(np.mean(kap, dtype=np.float64))
            del sh_np

            if already_smoothed is not None:
                sc_name = already_smoothed
                cl_k = hp.anafast(kap.astype(np.float64), lmax=LMAX, iter=0)
                _, st_ref, _ = kappa_refs[sc_name]
                kappa_stats[mname][sc_name].append(_map_stats(kap, st_ref["std"], neighbours))
                kappa_cls[mname][sc_name][r] = cl_k
            else:
                alm_k = hp.map2alm(kap.astype(np.float64), lmax=LMAX, iter=1)
                for sc_name in scales_eval:
                    alm_sm = hp.almxfl(alm_k, beams[sc_name])
                    cl_sm = hp.alm2cl(alm_sm)
                    m_sm = hp.alm2map(alm_sm, NSIDE, lmax=LMAX).astype(np.float32)
                    m_sm -= np.float32(np.mean(m_sm, dtype=np.float64))
                    _, st_ref, _ = kappa_refs[sc_name]
                    kappa_stats[mname][sc_name].append(_map_stats(m_sm, st_ref["std"], neighbours))
                    kappa_cls[mname][sc_name][r] = cl_sm
                    del alm_sm, m_sm
                del alm_k
            del kap
        gc.collect()
        print(f"  realisation {r+1}/{n_real} done (RSS={_rss_mb():.0f} MB)", flush=True)

    pdf_c = 0.5 * (PDF_NU[:-1] + PDF_NU[1:])
    ells = np.arange(LMAX + 1)
    wt = 2.0 * ells + 1.0
    bm = (ells >= 30) & (ells <= 1500)

    models_out = {}
    for mname, (kind, param, _, _, _, solve_s, shrunk) in solvers.items():
        entry = {
            "solve_s": round(solve_s, 2),
            "gen_s_median": round(float(np.median(gen_times[mname])), 2),
            "shrunk_ells": shrunk,
            "shell8_skew_mean": float(np.mean([x[0] for x in shell_diag[mname]])),
            "shell8_kurt_mean": float(np.mean([x[1] for x in shell_diag[mname]])),
            "scales": {},
        }
        for sc_name in scales_eval:
            _, st_ref, cl_ref = kappa_refs[sc_name]
            st_list = kappa_stats[mname][sc_name]
            sk = np.array([s["skew"] for s in st_list])
            ku = np.array([s["kurt"] for s in st_list])
            sd = np.array([s["std"] for s in st_list])
            pdf_arr = np.array([s["pdf"] for s in st_list])
            pk_arr = np.array([s["peaks"] for s in st_list])
            mn_arr = np.array([s["minima"] for s in st_list])
            cl_mean = kappa_cls[mname][sc_name].mean(0)
            cl_rat = float(np.sum(wt[bm] * cl_mean[bm]) / np.sum(wt[bm] * cl_ref[bm]))
            void_m = (pdf_c >= -3.0) & (pdf_c <= -1.75) & (st_ref["pdf"] > 1e-4)
            high_m = (pdf_c >= 2.0) & (pdf_c <= 5.0) & (st_ref["pdf"] > 1e-4)
            void_err = float(np.mean(np.abs(pdf_arr.mean(0)[void_m] / st_ref["pdf"][void_m] - 1.0)))
            high_err = float(np.mean(np.abs(pdf_arr.mean(0)[high_m] / st_ref["pdf"][high_m] - 1.0)))
            pk_c = 0.5 * (PEAK_NU[:-1] + PEAK_NU[1:])
            pk_hi = (pk_c >= 2.5) & (pk_c <= 4.5) & (st_ref["peaks"] >= 200)
            pk_hi_err = float(np.mean(np.abs(pk_arr.mean(0)[pk_hi] / st_ref["peaks"][pk_hi] - 1.0)))
            mn_lo = (pk_c >= -3.0) & (pk_c <= -1.5) & (st_ref["minima"] >= 200)
            mn_lo_err = float(np.mean(np.abs(mn_arr.mean(0)[mn_lo] / st_ref["minima"][mn_lo] - 1.0)))

            entry["scales"][sc_name] = {
                "cl_ratio_30_1500": cl_rat,
                "std_ratio": float(sd.mean() / st_ref["std"]),
                "skew_mean": float(sk.mean()),
                "skew_std": float(sk.std(ddof=1)) if n_real > 1 else 0.0,
                "skew_ratio": float(sk.mean() / st_ref["skew"]),
                "kurt_mean": float(ku.mean()),
                "kurt_std": float(ku.std(ddof=1)) if n_real > 1 else 0.0,
                "kurt_ratio": float(ku.mean() / st_ref["kurt"]),
                "void_pdf_err": void_err,
                "high_pdf_err": high_err,
                "high_peak_err_2p5_4p5": pk_hi_err,
                "deep_min_err_m3_m1p5": mn_lo_err,
                "pdf_mean": pdf_arr.mean(0).tolist(),
                "pdf_std": (pdf_arr.std(0, ddof=1) if n_real > 1 else np.zeros_like(pdf_c)).tolist(),
                "peaks_mean": pk_arr.mean(0).tolist(),
                "peaks_std": (pk_arr.std(0, ddof=1) if n_real > 1 else np.zeros_like(pk_c)).tolist(),
                "minima_mean": mn_arr.mean(0).tolist(),
                "minima_std": (mn_arr.std(0, ddof=1) if n_real > 1 else np.zeros_like(pk_c)).tolist(),
                "cl_binned_mean": _bin_cl(kappa_cls[mname][sc_name])[1].mean(0).tolist(),
                "cl_binned_std": (_bin_cl(kappa_cls[mname][sc_name])[1].std(0, ddof=1) if n_real > 1 else np.zeros(len(ELL_EDGES) - 1)).tolist(),
            }
            print(
                f"  [{mname:8s} @ {sc_name:8s}] Cl={cl_rat:.4f} skew={sk.mean()/st_ref['skew']:.3f} "
                f"kurt={ku.mean()/st_ref['kurt']:.3f} void={void_err:.3f} high={high_err:.3f} "
                f"pk_hi={pk_hi_err:.3f} mn_lo={mn_lo_err:.3f}",
                flush=True,
            )
        models_out[mname] = entry

    return {"shell_moments": shell_moments, "models": models_out}


def make_figure(out: dict, fig_path: Path) -> None:
    plt.style.use(str(STYLE))
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.6))
    pdf_c = np.asarray(out["pdf_nu_centers"])
    pk_c = np.asarray(out["peak_nu_centers"])
    ell_eff = np.asarray(out["ell_eff"])
    ref5 = out["ref"]["5arcmin"]
    n_real = out["n_real"]

    colors = {"ln_one": "0.45", "ln_skew": "C1", "g4": "C2", "g5": "C0"}
    labels = {
        "ln_one": r"Lognormal ($\lambda=1$)",
        "ln_skew": "Shifted LN (skew)",
        "g4": r"DoubleLog ($G_4^{\rm inv}$)",
        "g5": r"5-param GPTG ($G_5^{\rm inv}$)",
    }

    rows = [
        ("unsmoothed_shells", "Per-shell unsmoothed $\\to$ Born $\\to$ 5' smooth", ("ln_one", "ln_skew", "g4", "g5")),
        ("smoothed_5arcmin_shells", "Per-shell 5' scale-matched $\\to$ Born", ("ln_skew", "g4", "g5")),
    ]

    for r_idx, (wf_key, row_title, mlist) in enumerate(rows):
        wf = out["workflows"][wf_key]["models"]
        # Col 0: Cl ratio
        ax = axes[r_idx, 0]
        cl0 = np.asarray(ref5["cl_binned"])
        for m in mlist:
            sc = wf[m]["scales"]["5arcmin"]
            yc = np.asarray(sc["cl_binned_mean"]) / cl0
            ye = np.asarray(sc["cl_binned_std"]) / (math.sqrt(n_real) * cl0)
            ax.errorbar(ell_eff, yc, yerr=ye, fmt="o-", color=colors[m], label=labels[m], ms=3.2, lw=1.2)
        ax.axhline(1.0, color="k", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_ylim(0.92, 1.08)
        ax.set_xlabel(r"Multipole $\ell$")
        ax.set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{\rm Takahashi}$")
        ax.set_title(f"{row_title}\nPower spectrum")
        ax.legend(fontsize=7.2, loc="lower left")

        # Col 1: PDF ratio
        ax = axes[r_idx, 1]
        p0 = np.asarray(ref5["pdf"])
        ok = p0 >= 5e-5
        for m in mlist:
            sc = wf[m]["scales"]["5arcmin"]
            pm = np.asarray(sc["pdf_mean"])[ok] / p0[ok]
            ax.plot(pdf_c[ok], pm, "o-", color=colors[m], label=labels[m], ms=2.8, lw=1.2)
        ax.axhline(1.0, color="k", ls="--", lw=0.8)
        ax.set_xlim(-3.2, 5.4)
        ax.set_ylim(0.0, 1.55)
        ax.set_xlabel(r"$\nu = \kappa / \sigma_{\rm ref}$")
        ax.set_ylabel(r"$P(\nu) / P_{\rm Takahashi}(\nu)$")
        ax.set_title("One-point PDF (5' FWHM)")
        ax.legend(fontsize=7.2, loc="lower right")

        # Col 2: Peaks & minima
        ax = axes[r_idx, 2]
        pk0 = np.asarray(ref5["peaks"])
        mn0 = np.asarray(ref5["minima"])
        ok_pk = pk0 >= 200
        ok_mn = mn0 >= 200
        for m in mlist:
            sc = wf[m]["scales"]["5arcmin"]
            ax.plot(pk_c[ok_pk], np.asarray(sc["peaks_mean"])[ok_pk] / pk0[ok_pk], "o-", color=colors[m], ms=2.8, lw=1.2, label=labels[m])
            ax.plot(pk_c[ok_mn], np.asarray(sc["minima_mean"])[ok_mn] / mn0[ok_mn], "s--", color=colors[m], ms=2.5, lw=1.0, alpha=0.75)
        ax.plot([], [], "ko-", ms=2.8, label="Peaks (solid)")
        ax.plot([], [], "ks--", ms=2.5, label="Minima (dashed)")
        ax.axhline(1.0, color="k", ls="--", lw=0.8)
        ax.set_xlim(-3.2, 5.4)
        ax.set_ylim(0.0, 1.55)
        ax.set_xlabel(r"$\nu = \kappa / \sigma_{\rm ref}$")
        ax.set_ylabel("Counts / Takahashi")
        ax.set_title("Peaks & minima (5' FWHM)")
        ax.legend(fontsize=6.8, loc="lower right")

    fig.suptitle(r"Per-shell GPTG vs lognormal on 16 Takahashi N-body shells ($z_s = 1.03$, 5' FWHM, 8 realisations)", y=0.995)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {fig_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-dir", type=Path, default=Path("/scratch/cdaley/narcissus-campaign/beyond-lognormal/truth"))
    ap.add_argument("--n-real", type=int, default=8)
    ap.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()

    if args.replot:
        out = json.loads(RESULTS_PATH.read_text())
        make_figure(out, FIG_PATH)
        return

    t_start = time.perf_counter()
    shells_all = np.load(args.truth_dir / f"takahashi_r000_nside{NSIDE}.npy")
    cls_all = np.load(args.truth_dir / f"takahashi_r000_cls_nside{NSIDE}.npy")
    shells_ref = shells_all[:N_SHELLS].astype(np.float32)
    cls_ref = cls_all[:N_SHELLS, :N_SHELLS, : LMAX + 1].astype(np.float64)
    cls_ref[:, :, :2] = 0.0
    del shells_all, cls_all
    gc.collect()

    weights = _born_weights_zs16()
    print("Born weights (16 shells):", np.round(weights, 5).tolist(), flush=True)

    beams = {
        "5arcmin": hp.gauss_beam(np.radians(5.0 / 60.0), lmax=LMAX),
        "10arcmin": hp.gauss_beam(np.radians(10.0 / 60.0), lmax=LMAX),
    }

    neighbours = hp.get_all_neighbours(NSIDE, np.arange(12 * NSIDE**2)).astype(np.int32)

    kappa_raw = np.tensordot(weights, shells_ref.astype(np.float64), axes=(0, 0)).astype(np.float32)
    kappa_raw -= np.float32(np.mean(kappa_raw, dtype=np.float64))
    kappa_refs = {}
    ref_out = {}
    for sc_name, bm in beams.items():
        k_sm, cl_sm = _smooth_map(kappa_raw, bm, iter_alm=1)
        st = _map_stats(k_sm, float(np.std(k_sm, dtype=np.float64)), neighbours)
        kappa_refs[sc_name] = (k_sm, st, cl_sm)
        ref_out[sc_name] = {
            "std": st["std"], "skew": st["skew"], "kurt": st["kurt"],
            "nu_min": st["nu_min"], "nu_max": st["nu_max"],
            "pdf": st["pdf"].tolist(), "peaks": st["peaks"].tolist(), "minima": st["minima"].tolist(),
            "cl_binned": _bin_cl(cl_sm)[1].tolist(),
        }
        print(f"[ref Takahashi Born @ {sc_name}] std={st['std']:.6f} skew={st['skew']:.4f} kurt={st['kurt']:.4f}", flush=True)
    del kappa_raw

    # Workflow 1: Unsmoothed per-shell fit -> Born -> smooth
    wf1 = _solve_and_run_workflow(
        "unsmoothed_shells", shells_ref, cls_ref, weights, kappa_refs, beams, neighbours, args.n_real, args.nthreads
    )

    # Workflow 2: 5-arcmin scale-matched per-shell fit -> Born directly
    print("\nSmoothing 16 reference shells to 5 arcmin...", flush=True)
    b5 = beams["5arcmin"]
    shells_sm5 = np.empty_like(shells_ref)
    for s in range(N_SHELLS):
        shells_sm5[s], _ = _smooth_map(shells_ref[s], b5, iter_alm=1)
    cls_sm5 = cls_ref * (b5[None, None, :] ** 2)
    del shells_ref
    gc.collect()

    wf2 = _solve_and_run_workflow(
        "smoothed_5arcmin_shells", shells_sm5, cls_sm5, weights, kappa_refs, beams, neighbours,
        args.n_real, args.nthreads, already_smoothed="5arcmin",
    )

    out = {
        "source": "Takahashi et al. (2017) r000 shells 1-16 (0 < chi < 2400 Mpc/h, z_s = 1.0334)",
        "nside": NSIDE,
        "lmax": LMAX,
        "n_shells": N_SHELLS,
        "n_real": args.n_real,
        "nthreads": args.nthreads,
        "ell_eff": _bin_cl(kappa_refs["5arcmin"][2])[0].tolist(),
        "pdf_nu_centers": (0.5 * (PDF_NU[:-1] + PDF_NU[1:])).tolist(),
        "peak_nu_centers": (0.5 * (PEAK_NU[:-1] + PEAK_NU[1:])).tolist(),
        "ref": ref_out,
        "workflows": {
            "unsmoothed_shells": wf1,
            "smoothed_5arcmin_shells": wf2,
        },
        "peak_rss_mb": round(_rss_mb(), 1),
        "wall_s": round(time.perf_counter() - t_start, 1),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[done] saved {RESULTS_PATH} (wall={out['wall_s']}s, peak_rss={out['peak_rss_mb']} MB)", flush=True)
    make_figure(out, FIG_PATH)


if __name__ == "__main__":
    main()
