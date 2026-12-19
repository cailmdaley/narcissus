"""Validate `narcissus.fields.gptg` against Takahashi et al. (2017) convergence maps at 5 arcmin.

Downloads are not performed here; pass `--data-dir` holding `r000.zs16.kappa.nside1024.npy`
and `r001.zs16.kappa.nside1024.npy` (Takahashi et al. 2017 full-sky `zs16`, z = 1.0334,
downgraded from nside=4096 RING to nside=1024 RING via `healpy.ud_grade`).

Compares shifted lognormal (skewness-matched and quantile-matched), 4-parameter DoubleLog
(`G4_inv`), and 5-parameter GPTG (`G5_inv`) fitted to `r000`, against `r000` and `r001`
(realisation-to-realisation scatter) at 5 arcmin FWHM Gaussian smoothing (`nside = 1024`,
`lmax = 2048`, matching `validation/validate_nbody.py`).

Writes `validation/results/gptg_takahashi.json` and `docs/figures/gptg_validation.png`.

Run with:
    systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 env \\
        OMP_NUM_THREADS=2 \\
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \\
        .venv/bin/python -u validation/validate_gptg_takahashi.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from narcissus.fields import gptg, lognormal

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", "2"))
NSIDE = 1024
LMAX = 2 * NSIDE
FWHM_ARCMIN = 5.0
ELL_EDGES = np.array([20, 50, 100, 200, 400, 700, 1100, 1500, 1950])
PDF_NU = np.linspace(-4.0, 6.0, 41)
PEAK_NU = np.linspace(-4.0, 6.0, 21)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fit_lognormal_shift_from_skew(var: float, skew: float) -> float:
    """Solve `skew = 3 (std/lam) + (std/lam)^3` for shift `lam` (as in `validate_nbody.py`)."""
    std = np.sqrt(var)
    roots = np.roots([1.0, 0.0, 3.0, -abs(skew)])
    y = float(np.real(roots[np.isreal(roots)][0]))
    return std / max(y, 1e-6)


def _fit_lognormal_shift_quantile(vals: np.ndarray, n_quantiles: int = 512, z_min: float = -4.0, z_max: float = 5.0) -> float:
    """Fit shifted lognormal `shift` by unweighted quantile matching matching `fit_gptg_params`."""
    mu = float(np.mean(vals))
    sig = float(np.std(vals))
    vals_std = (vals - mu) / sig
    z_grid = np.linspace(z_min, z_max, n_quantiles)
    y_emp = np.quantile(vals_std, ndtr(z_grid))

    def loss(alpha: float) -> float:
        ex = np.exp(alpha * z_grid - 0.5 * alpha * alpha)
        s = np.sqrt(np.expm1(alpha * alpha))
        y_mod = (ex - 1.0) / s
        return float(np.mean((y_mod - y_emp) ** 2))

    res = minimize_scalar(loss, bounds=(1e-3, 1.8), method="bounded")
    alpha = float(res.x)
    return sig / np.sqrt(np.expm1(alpha * alpha))


def _extrema_counts_chunked(
    m: np.ndarray,
    mu: float,
    sigma_ref: float,
    neighbours: np.ndarray,
    edges: np.ndarray,
    chunk: int = 1_048_576,
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram 8-neighbour local peaks and minima without allocating an 8*npix float array."""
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
    """Compute moments, normalized PDF, peaks, minima, and Cl for a float32 map."""
    mu = float(np.mean(m32, dtype=np.float64))
    centered = (m32 - np.float32(mu)).astype(np.float64)
    var = float(np.mean(centered**2))
    std = np.sqrt(var)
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
        mean=mu,
        std=std,
        skew=skew,
        kurt=kurt,
        nu_min=vmin,
        nu_max=vmax,
        pdf=pdf,
        peaks=peaks.astype(np.float64),
        minima=minima.astype(np.float64),
    )


def _smooth_map(m32: np.ndarray, beam: np.ndarray, iter_alm: int = 1) -> tuple[np.ndarray, np.ndarray]:
    alm = hp.map2alm(m32.astype(np.float64), lmax=LMAX, iter=iter_alm)
    cl_raw = hp.alm2cl(alm)
    alm_sm = hp.almxfl(alm, beam)
    del alm
    cl_sm = hp.alm2cl(alm_sm)
    m_sm = hp.alm2map(alm_sm, NSIDE, lmax=LMAX)
    del alm_sm
    m_sm -= np.mean(m_sm)
    return m_sm.astype(np.float32), cl_sm


def _bin_cl(cl: np.ndarray, edges: np.ndarray = ELL_EDGES) -> tuple[np.ndarray, np.ndarray]:
    """`(2*ell + 1)`-weighted bandpowers and effective multipoles."""
    ells = np.arange(cl.shape[-1], dtype=np.float64)
    w = 2.0 * ells + 1.0
    xc, yc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ells >= a) & (ells < b)
        xc.append(np.sum(w[m] * ells[m]) / np.sum(w[m]))
        yc.append(np.sum(w[m] * cl[..., m], axis=-1) / np.sum(w[m]))
    return np.asarray(xc), np.stack(yc, axis=-1)


def _smooth_cl_target(cl: np.ndarray, width: int = 11) -> np.ndarray:
    """Lightly boxcar-smooth a single-sky Cl to remove multipole noise while preserving shape."""
    kernel = np.ones(width, dtype=np.float64) / width
    out = np.convolve(np.pad(cl, width // 2, mode="edge"), kernel, mode="valid")
    out[0] = 0.0
    out[:2] = 0.0
    return np.maximum(out, 0.0)


def _run_suite(
    k0_ref: np.ndarray,
    k1_ref: np.ndarray,
    cl0_target: np.ndarray,
    cl0_raw: np.ndarray,
    cl1_raw: np.ndarray,
    neighbours: np.ndarray,
    n_real: int,
    *,
    fit_maps_unsmoothed: np.ndarray | None = None,
    cl_unsmoothed_target: np.ndarray | None = None,
    beam: np.ndarray | None = None,
    label: str = "direct_5arcmin",
) -> dict:
    """Fit LN (skew & quantile), G4, G5 to r000 and compare `n_real` realisations against r000/r001."""
    print(f"\n=== Suite: {label} (n_real={n_real}, RSS={_rss_mb():.0f} MB) ===")
    sigma_ref = float(np.std(k0_ref, dtype=np.float64))
    st0 = _map_stats(k0_ref, sigma_ref, neighbours)
    st1 = _map_stats(k1_ref, sigma_ref, neighbours)
    print(
        f"[ref r000] std={st0['std']:.6f}, skew={st0['skew']:.4f}, kurt={st0['kurt']:.4f}, "
        f"nu_range=[{st0['nu_min']:.2f}, {st0['nu_max']:.2f}]"
    )
    print(
        f"[ref r001] std={st1['std']:.6f}, skew={st1['skew']:.4f}, kurt={st1['kurt']:.4f}, "
        f"nu_range=[{st1['nu_min']:.2f}, {st1['nu_max']:.2f}]"
    )

    fit_target = k0_ref if fit_maps_unsmoothed is None else fit_maps_unsmoothed
    cl_gen = cl0_target if cl_unsmoothed_target is None else cl_unsmoothed_target
    fit_std = float(np.std(fit_target, dtype=np.float64))
    fit_skew = float(np.mean(((fit_target - np.mean(fit_target, dtype=np.float64)) / fit_std) ** 3, dtype=np.float64))

    t0 = time.perf_counter()
    shift_skew = _fit_lognormal_shift_from_skew(fit_std**2, fit_skew)
    shift_q = _fit_lognormal_shift_quantile(fit_target)
    p_g4 = gptg.fit_gptg_params(fit_target, five_param=False)
    p_g5 = gptg.fit_gptg_params(fit_target, five_param=True)
    t_fit = time.perf_counter() - t0
    print(f"[fit] done in {t_fit:.1f}s")
    print(f"  ln_skew: shift={shift_skew:.6f} (floor nu={-shift_skew/fit_std:.2f})")
    print(f"  ln_q:    shift={shift_q:.6f} (floor nu={-shift_q/fit_std:.2f})")
    print(f"  g4:      {np.round(p_g4, 5).tolist()}")
    print(f"  g5:      {np.round(p_g5, 5).tolist()}")

    # Check 1D quantile fit residuals on fit_target
    z_chk = np.array([-4.0, -3.5, -3.0, -2.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0])
    y_emp = np.quantile((fit_target - np.mean(fit_target, dtype=np.float64)) / fit_std, ndtr(z_chk))
    for nm, pp in [
        ("ln_skew", gptg.lognormal_params(shift_skew, fit_std)),
        ("ln_q", gptg.lognormal_params(shift_q, fit_std)),
        ("g4", p_g4),
        ("g5", p_g5),
    ]:
        ym = np.asarray(gptg.transform(jnp.asarray(z_chk), jnp.asarray(pp), n_quad=96))
        print(f"  1D Q-Q resid ({nm:7s}) max|dy|={np.max(np.abs(ym - y_emp)):.4f} | z=-3:{ym[2]-y_emp[2]:+.3f} z=0:{ym[6]-y_emp[6]:+.3f} z=3:{ym[9]-y_emp[9]:+.3f} z=5:{ym[12]-y_emp[12]:+.3f}")

    # Solve Gaussian spectra in float64
    cl_mat = jnp.asarray(cl_gen[None, None, :], dtype=jnp.float64)
    solvers = {}
    solve_times = {}
    for nm, kind, param in [
        ("ln_skew", "ln", shift_skew),
        ("ln_q", "ln", shift_q),
        ("g4", "gptg", p_g4),
        ("g5", "gptg", p_g5),
    ]:
        t0 = time.perf_counter()
        if kind == "ln":
            gls = lognormal.solve_gaussian_spectra(cl_mat, shifts=float(param), cltol=1e-10, nthreads=NTHREADS)
            sc = jnp.array([fit_std], dtype=jnp.float64)
        else:
            gls, sc = gptg.solve_gptg_spectra(
                cl_mat, jnp.asarray(param, dtype=jnp.float64)[None, :], order=32, n_quad=96, cltol=1e-10, nthreads=NTHREADS
            )
        gls.block_until_ready()
        dt = time.perf_counter() - t0
        g_np = np.asarray(gls[0, 0])
        n_neg = int(np.sum(g_np < 0.0))
        min_g = float(np.min(g_np))
        gls_pos = jnp.maximum(gls, 0.0)
        var_g = lognormal.cl2var(gls_pos[0, 0])
        solvers[nm] = (kind, param, gls_pos.astype(jnp.float32), var_g.astype(jnp.float32), sc.astype(jnp.float32), n_neg, min_g)
        solve_times[nm] = dt
        print(f"[solve {nm:7s}] {dt:.2f}s, n_neg={n_neg}/{LMAX+1}, min_gl={min_g:.3e}, var_g={float(var_g):.5f}")

    # Generate maps with shared latent phases across models
    stats = {nm: [] for nm in solvers}
    cls_rec = {nm: np.zeros((n_real, LMAX + 1), dtype=np.float64) for nm in solvers}
    gen_times = {nm: [] for nm in solvers}
    for r in range(n_real):
        zr = lognormal.white_noise_latents(jax.random.key(1000 + r), LMAX, shape=(1,), dtype=jnp.float32)
        for nm, (kind, param, gls, var_g, sc, _, _) in solvers.items():
            t0 = time.perf_counter()
            alm = lognormal.correlate_latents(gls, zr, lmax=LMAX)
            if kind == "ln":
                m = np.asarray(
                    lognormal.gaussian_alms_to_lognormal_shells(
                        alm, var_g[None], NSIDE, lmax=LMAX, shifts=float(param), nthreads=NTHREADS
                    )[0],
                    dtype=np.float32,
                )
            else:
                m = np.asarray(
                    gptg.gaussian_alms_to_gptg_shells(
                        alm, jnp.asarray(param, dtype=jnp.float32)[None, :], sc, NSIDE,
                        variances=var_g[None], lmax=LMAX, n_quad=96, nthreads=NTHREADS,
                    )[0],
                    dtype=np.float32,
                )
            dt_gen = time.perf_counter() - t0
            del alm
            if beam is not None:
                m, cl_m = _smooth_map(m, beam, iter_alm=0)
            else:
                cl_m = hp.anafast(m.astype(np.float64), lmax=LMAX, iter=0)
            stats[nm].append(_map_stats(m, sigma_ref, neighbours))
            cls_rec[nm][r] = cl_m
            gen_times[nm].append(dt_gen)
            del m
        gc.collect()
        print(f"  realisation {r+1}/{n_real} done (RSS={_rss_mb():.0f} MB)")

    pdf_c = 0.5 * (PDF_NU[:-1] + PDF_NU[1:])
    pk_c = 0.5 * (PEAK_NU[:-1] + PEAK_NU[1:])
    ells = np.arange(LMAX + 1)
    wt = 2.0 * ells + 1.0
    bm = (ells >= 30) & (ells <= 1500)

    ell_eff, _ = _bin_cl(cl0_raw)

    def _pack_ref(st, cl):
        return {
            "std": st["std"],
            "skew": st["skew"],
            "kurt": st["kurt"],
            "nu_min": st["nu_min"],
            "nu_max": st["nu_max"],
            "pdf": st["pdf"].tolist(),
            "peaks": st["peaks"].tolist(),
            "minima": st["minima"].tolist(),
            "cl_binned": _bin_cl(cl)[1].tolist(),
        }

    models_out = {}
    for nm in solvers:
        sk = np.array([s["skew"] for s in stats[nm]])
        ku = np.array([s["kurt"] for s in stats[nm]])
        sd = np.array([s["std"] for s in stats[nm]])
        pdf_arr = np.array([s["pdf"] for s in stats[nm]])
        pk_arr = np.array([s["peaks"] for s in stats[nm]])
        mn_arr = np.array([s["minima"] for s in stats[nm]])
        cl_rat = float(np.sum(wt[bm] * cls_rec[nm][:, bm].mean(0)) / np.sum(wt[bm] * cl0_raw[bm]))
        kind, param, _, _, _, n_neg, min_g = solvers[nm]

        # Key diagnostic regions
        void_m = (pdf_c >= -3.0) & (pdf_c <= -1.75) & (st0["pdf"] > 1e-4)
        high_m = (pdf_c >= 2.0) & (pdf_c <= 5.0) & (st0["pdf"] > 1e-4)
        void_err = float(np.mean(np.abs(pdf_arr.mean(0)[void_m] / st0["pdf"][void_m] - 1.0)))
        high_err = float(np.mean(np.abs(pdf_arr.mean(0)[high_m] / st0["pdf"][high_m] - 1.0)))

        models_out[nm] = {
            "params": float(param) if kind == "ln" else np.asarray(param).tolist(),
            "solve_s": round(solve_times[nm], 3),
            "gen_s_median": round(float(np.median(gen_times[nm])), 3),
            "n_neg_gl": n_neg,
            "min_gl": min_g,
            "cl_ratio_30_1500": cl_rat,
            "std_mean": float(sd.mean()),
            "std_std": float(sd.std(ddof=1)) if n_real > 1 else 0.0,
            "skew_mean": float(sk.mean()),
            "skew_std": float(sk.std(ddof=1)) if n_real > 1 else 0.0,
            "skew_ratio": float(sk.mean() / st0["skew"]),
            "kurt_mean": float(ku.mean()),
            "kurt_std": float(ku.std(ddof=1)) if n_real > 1 else 0.0,
            "kurt_ratio": float(ku.mean() / st0["kurt"]),
            "void_pdf_mean_abs_rel_err": void_err,
            "high_pdf_mean_abs_rel_err": high_err,
            "pdf_mean": pdf_arr.mean(0).tolist(),
            "pdf_std": (pdf_arr.std(0, ddof=1) if n_real > 1 else np.zeros_like(pdf_c)).tolist(),
            "peaks_mean": pk_arr.mean(0).tolist(),
            "peaks_std": (pk_arr.std(0, ddof=1) if n_real > 1 else np.zeros_like(pk_c)).tolist(),
            "minima_mean": mn_arr.mean(0).tolist(),
            "minima_std": (mn_arr.std(0, ddof=1) if n_real > 1 else np.zeros_like(pk_c)).tolist(),
            "cl_binned_mean": _bin_cl(cls_rec[nm])[1].mean(0).tolist(),
            "cl_binned_std": (_bin_cl(cls_rec[nm])[1].std(0, ddof=1) if n_real > 1 else np.zeros_like(ell_eff)).tolist(),
        }
        print(
            f"[res {nm:7s}] Cl={cl_rat:.4f} std={sd.mean():.5f} skew={sk.mean():.3f}/{st0['skew']:.3f} ({sk.mean()/st0['skew']:.3f}) "
            f"kurt={ku.mean():.3f}/{st0['kurt']:.3f} ({ku.mean()/st0['kurt']:.3f}) "
            f"void_err={void_err:.3f} high_err={high_err:.3f}"
        )

    return {
        "n_real": n_real,
        "sigma_ref": sigma_ref,
        "pdf_nu_centers": pdf_c.tolist(),
        "peak_nu_centers": pk_c.tolist(),
        "ell_eff": ell_eff.tolist(),
        "r000": _pack_ref(st0, cl0_raw),
        "r001": _pack_ref(st1, cl1_raw),
        "models": models_out,
    }


def make_figure(res_direct: dict, out_path: Path):
    """Plot Cl ratio, one-point PDF ratio, and peak/minimum count ratios against Takahashi r000/r001."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    colors = {"ln_skew": "C1", "ln_q": "C3", "g4": "C2", "g5": "C0"}
    labels = {
        "ln_skew": "Shifted LN (skew)",
        "ln_q": "Shifted LN (quantile)",
        "g4": r"DoubleLog ($G_4^{\mathrm{inv}}$)",
        "g5": r"5-param GPTG ($G_5^{\mathrm{inv}}$)",
    }
    show_models = ("ln_skew", "ln_q", "g4", "g5")
    r0 = res_direct["r000"]
    r1 = res_direct["r001"]
    n_real = res_direct["n_real"]

    # Panel 1: Cl ratio to r000
    ax = axes[0]
    xc_ref = np.asarray(res_direct["ell_eff"])
    cl0 = np.asarray(r0["cl_binned"])
    cl1 = np.asarray(r1["cl_binned"])
    yr1 = cl1 / cl0
    ax.fill_between(xc_ref, 1.0 - np.abs(yr1 - 1.0), 1.0 + np.abs(yr1 - 1.0), color="0.75", alpha=0.5, label=r"$|r001/r000 - 1|$")
    ax.plot(xc_ref, yr1, "k:", lw=1.0, alpha=0.8)
    for nm in show_models:
        md = res_direct["models"][nm]
        yc = np.asarray(md["cl_binned_mean"]) / cl0
        ye = np.asarray(md["cl_binned_std"]) / (np.sqrt(n_real) * cl0)
        ls = "--" if nm == "ln_q" else "-"
        ax.errorbar(xc_ref, yc, yerr=ye, fmt="o" + ls, color=colors[nm], label=labels[nm], ms=3.2, lw=1.2)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(0.90, 1.10)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{r000}$")
    ax.set_title(r"Power spectrum ($z_s = 1.03$, $5'$ FWHM)")
    ax.legend(fontsize=6.8, loc="lower left")

    # Panel 2: One-point PDF ratio
    ax = axes[1]
    pc = np.asarray(res_direct["pdf_nu_centers"])
    p0 = np.asarray(r0["pdf"])
    p1 = np.asarray(r1["pdf"])
    ok = p0 >= 5e-5
    r1_rat = p1[ok] / p0[ok]
    ax.fill_between(pc[ok], 1.0 - np.abs(r1_rat - 1.0), 1.0 + np.abs(r1_rat - 1.0), color="0.75", alpha=0.5, label=r"$|r001/r000 - 1|$")
    ax.plot(pc[ok], r1_rat, "k:", lw=1.0, alpha=0.8)
    for nm in show_models:
        md = res_direct["models"][nm]
        pm = np.asarray(md["pdf_mean"])[ok] / p0[ok]
        ls = "--" if nm == "ln_q" else "-"
        ax.plot(pc[ok], pm, "o" + ls, color=colors[nm], label=labels[nm], ms=3.0, lw=1.25)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xlim(-3.2, 5.6)
    ax.set_ylim(0.0, 1.55)
    ax.set_xlabel(r"Normalised convergence $\nu = \kappa / \sigma_{r000}$")
    ax.set_ylabel(r"$P(\nu) / P_{r000}(\nu)$")
    ax.set_title("One-point PDF")
    ax.legend(fontsize=6.8, loc="lower right")

    # Panel 3: Peak and minimum counts ratio
    ax = axes[2]
    kc = np.asarray(res_direct["peak_nu_centers"])
    pk0, pk1 = np.asarray(r0["peaks"]), np.asarray(r1["peaks"])
    mn0, mn1 = np.asarray(r0["minima"]), np.asarray(r1["minima"])
    ok_pk = pk0 >= 200
    ok_mn = mn0 >= 200
    ax.fill_between(kc[ok_pk], 1.0 - np.abs(pk1[ok_pk] / pk0[ok_pk] - 1.0), 1.0 + np.abs(pk1[ok_pk] / pk0[ok_pk] - 1.0), color="0.75", alpha=0.45)
    ax.fill_between(kc[ok_mn], 1.0 - np.abs(mn1[ok_mn] / mn0[ok_mn] - 1.0), 1.0 + np.abs(mn1[ok_mn] / mn0[ok_mn] - 1.0), color="0.75", alpha=0.45, label=r"$|r001/r000 - 1|$")
    for nm in show_models:
        md = res_direct["models"][nm]
        pkm = np.asarray(md["peaks_mean"])[ok_pk] / pk0[ok_pk]
        mnm = np.asarray(md["minima_mean"])[ok_mn] / mn0[ok_mn]
        alpha = 0.7 if nm == "ln_q" else 1.0
        ax.plot(kc[ok_pk], pkm, "o-", color=colors[nm], ms=3.0, lw=1.2, alpha=alpha, label=labels[nm])
        ax.plot(kc[ok_mn], mnm, "s--", color=colors[nm], ms=2.8, lw=1.0, alpha=0.75 * alpha)
    ax.plot([], [], "ko-", ms=3.0, label="Peaks (solid)")
    ax.plot([], [], "ks--", ms=2.8, label="Minima (dashed)")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xlim(-3.2, 5.6)
    ax.set_ylim(0.0, 1.55)
    ax.set_xlabel(r"$\nu = \kappa / \sigma_{r000}$")
    ax.set_ylabel("Counts / $r000$")
    ax.set_title("Peaks (solid) & minima (dashed)")
    ax.legend(fontsize=6.4, loc="lower right", ncol=1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/mnt/cail/tmp/narcissus-builds/lightcone-extras/takahashi"))
    ap.add_argument("--n-real", type=int, default=8)
    ap.add_argument("--n-real-unsmoothed", type=int, default=4)
    ap.add_argument("--also-unsmoothed", action="store_true")
    ap.add_argument("--replot", action="store_true", help="Regenerate figure from existing validation/results/gptg_takahashi.json")
    args = ap.parse_args()

    res_path = RESULTS_DIR / "gptg_takahashi.json"
    if args.replot:
        out = json.loads(res_path.read_text())
        make_figure(out["direct_5arcmin"], PLOTS_DIR / "gptg_validation.png")
        return

    t_start = time.perf_counter()
    print(f"Loading Takahashi zs16 maps from {args.data_dir} (nside={NSIDE}, lmax={LMAX}, nthreads={NTHREADS})")
    k0_raw = np.load(args.data_dir / "r000.zs16.kappa.nside1024.npy").astype(np.float32)
    k1_raw = np.load(args.data_dir / "r001.zs16.kappa.nside1024.npy").astype(np.float32)
    k0_raw -= np.float32(np.mean(k0_raw, dtype=np.float64))
    k1_raw -= np.float32(np.mean(k1_raw, dtype=np.float64))

    beam = hp.gauss_beam(np.radians(FWHM_ARCMIN / 60.0), lmax=LMAX)
    print("Smoothing r000 and r001 at 5 arcmin FWHM...")
    k0_sm, cl0_sm = _smooth_map(k0_raw, beam, iter_alm=1)
    k1_sm, cl1_sm = _smooth_map(k1_raw, beam, iter_alm=1)
    cl0_sm_target = _smooth_cl_target(cl0_sm, width=11)

    cl0_raw_target = None
    if args.also_unsmoothed:
        cl0_raw = hp.anafast(k0_raw.astype(np.float64), lmax=LMAX, iter=1)
        cl0_raw_target = _smooth_cl_target(cl0_raw, width=11)
    else:
        del k0_raw, k1_raw
        gc.collect()

    print(f"Building HEALPix neighbour table (RSS={_rss_mb():.0f} MB)...")
    neighbours = hp.get_all_neighbours(NSIDE, np.arange(12 * NSIDE**2)).astype(np.int32)
    print(f"Neighbour table ready (RSS={_rss_mb():.0f} MB)")

    out = {
        "source": "Takahashi et al. (2017) allskymap_nres12 zs16 (z = 1.0334), r000 & r001",
        "nside": NSIDE,
        "lmax": LMAX,
        "fwhm_arcmin": FWHM_ARCMIN,
        "nthreads": NTHREADS,
        "direct_5arcmin": _run_suite(
            k0_sm, k1_sm, cl0_sm_target, cl0_sm, cl1_sm, neighbours, args.n_real, label="direct_5arcmin"
        ),
    }

    if args.also_unsmoothed:
        out["unsmoothed_then_5arcmin"] = _run_suite(
            k0_sm,
            k1_sm,
            cl0_sm_target,
            cl0_sm,
            cl1_sm,
            neighbours,
            args.n_real_unsmoothed,
            fit_maps_unsmoothed=k0_raw,
            cl_unsmoothed_target=cl0_raw_target,
            beam=beam,
            label="unsmoothed_then_5arcmin",
        )

    out["peak_rss_mb"] = round(_rss_mb(), 1)
    out["wall_s"] = round(time.perf_counter() - t_start, 1)

    res_path = RESULTS_DIR / "gptg_takahashi.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[done] saved {res_path} (wall={out['wall_s']}s, peak_rss={out['peak_rss_mb']} MB)")

    make_figure(out["direct_5arcmin"], PLOTS_DIR / "gptg_validation.png")


if __name__ == "__main__":
    main()
