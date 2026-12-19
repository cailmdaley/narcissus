"""Aliasing of the lognormal transform near the band limit, and `gen_lmax` oversampling.

Draws three strongly nonlinear low-redshift CAMB `delta_tot` shells (z = 0.07 to 0.12,
100 Mpc, Gaussian variance 0.32 to 0.35) and compares the realised auto- and cross-spectra
with their targets for five ways of evaluating exp(g): GL at `lmax = 2 nside` with
`gl_oversample` 1.0 and 1.25, HEALPix at `lmax`, and GL and HEALPix with
`gen_lmax = 3 nside - 1`. Runs at nside 128 (N = 128) and nside 256 (N = 32).

Writes validation/results/gen_lmax_validation.json and docs/figures/gen_lmax_aliasing.png.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import camb
import glass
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


def _run_gen_lmax_ensemble(nside: int, n_ens: int, nthreads: int) -> dict:
    """Compare baseline vs gen_lmax oversampling on 3 nonlinear low-z CAMB shells."""
    lmax = 2 * nside
    gen_lmax = 3 * nside - 1
    pars = camb.set_params(
        H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.06, num_massive_neutrinos=1,
        omk=0.0, ns=0.9665, As=2.105e-9, tau=0.0561, halofit_version="mead2020",
    )
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, 1.0, dx=100.0)
    shells = glass.linear_windows(zb)[2:5]  # 3 adjacent low-z shells (z ~ 0.07, 0.10, 0.12)
    print(f"  [nside={nside}] Computing CAMB delta_tot spectra (gen_lmax={gen_lmax})...", flush=True)
    t_step = time.perf_counter()
    cls_gen = lensing.camb_matter_shell_cls(pars, gen_lmax, shells, target="delta_tot", limber=True)
    cls_lo = cls_gen[:, :, : lmax + 1]
    print(f"    CAMB done in {time.perf_counter() - t_step:.1f}s (zeffs={[round(float(w.zeff), 3) for w in shells]})", flush=True)

    t_step = time.perf_counter()
    gls_lo = lognormal.solve_gaussian_spectra(jnp.asarray(cls_lo), ncorr=2, cltol=1e-11, nthreads=nthreads)
    gls_gen = lognormal.solve_gaussian_spectra(jnp.asarray(cls_gen), ncorr=2, cltol=1e-11, nthreads=nthreads)
    var_lo = lognormal.cl2var(jnp.diagonal(gls_lo, axis1=0, axis2=1).T)
    var_gen = lognormal.cl2var(jnp.diagonal(gls_gen, axis1=0, axis2=1).T)
    print(f"    solve_gaussian_spectra done in {time.perf_counter() - t_step:.1f}s (var_gen={[round(float(x), 3) for x in var_gen]})", flush=True)
    w_pix = jnp.asarray(sht.load_pixel_weights(nside))
    n_shells = len(shells)

    # Run SHTs eagerly with full ducc0 threads so XLA never schedules concurrent FFI callbacks
    # or contends with ducc0's thread pool.
    def _eval_gl(alms, variances, gl_oversample):
        d = lognormal.gaussian_alms_to_lognormal_shells(
            alms[:2],
            variances[:2],
            lmax=lmax,
            grid="GL",
            gl_oversample=gl_oversample,
            nthreads=nthreads,
        )
        a0 = sht.map2alm_gl(d[0], lmax, spin=0, nthreads=nthreads)
        a1 = sht.map2alm_gl(d[1], lmax, spin=0, nthreads=nthreads)
        return np.asarray(sht.alm2cl(a0, lmax=lmax)), np.asarray(sht.alm2cl(a0, a1, lmax=lmax))

    def _eval_hp(alms, variances):
        d = lognormal.gaussian_alms_to_lognormal_shells(
            alms[:2],
            variances[:2],
            nside,
            lmax=lmax,
            grid="healpix",
            nthreads=nthreads,
        )
        a0 = sht.map2alm(d[0], lmax, spin=0, niter=1, weights=w_pix, nthreads=nthreads)
        a1 = sht.map2alm(d[1], lmax, spin=0, niter=1, weights=w_pix, nthreads=nthreads)
        return np.asarray(sht.alm2cl(a0, lmax=lmax)), np.asarray(sht.alm2cl(a0, a1, lmax=lmax))

    def _draw_alms(key):
        k_lo, k_gen = jax.random.split(key)
        z_lo = lognormal.white_noise_latents(k_lo, lmax, shape=(n_shells,))
        z_gen = lognormal.white_noise_latents(k_gen, gen_lmax, shape=(n_shells,))
        return (
            lognormal.correlate_latents(gls_lo, z_lo, lmax=lmax, ncorr=2),
            lognormal.correlate_latents(gls_gen, z_gen, lmax=gen_lmax, ncorr=2),
        )

    def one_draw(key):
        alms_lo, alms_gen = _draw_alms(key)
        return [
            _eval_gl(alms_lo, var_lo, 1.0),
            _eval_gl(alms_lo, var_lo, 1.25),
            _eval_hp(alms_lo, var_lo),
            _eval_gl(alms_gen, var_gen, 1.0),
            _eval_hp(alms_gen, var_gen),
        ]

    methods = ["gl_1p0", "gl_1p25", "hpx_lmax", "gl_gen_lmax", "hpx_gen_lmax"]
    auto_store = {m: np.zeros((n_ens, lmax + 1)) for m in methods}
    cross_store = {m: np.zeros((n_ens, lmax + 1)) for m in methods}

    t_step = time.perf_counter()
    one_draw(jax.random.PRNGKey(0))
    print(f"    Warmup done in {time.perf_counter() - t_step:.1f}s; running N={n_ens}...", flush=True)
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(700 + nside)
    for r in range(n_ens):
        key, k = jax.random.split(key)
        outs = one_draw(k)
        for m, (c00, c01) in zip(methods, outs, strict=True):
            auto_store[m][r] = c00
            cross_store[m][r] = c01
        if r == 0 or (r + 1) % max(1, n_ens // 8) == 0:
            print(f"      {r + 1}/{n_ens} done in {time.perf_counter() - t0:.1f}s", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"    Ensemble N={n_ens} done in {elapsed:.1f}s", flush=True)

    ell = np.arange(lmax + 1, dtype=np.float64)
    edges = np.unique(np.round(np.linspace(16, lmax + 1, 16)).astype(int))

    def _bin(arr, target):
        centers, means, ses = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ell >= lo) & (ell < hi)
            w = 2.0 * ell[m] + 1.0
            centers.append(float(np.sum(w * ell[m]) / np.sum(w)))
            rats = np.sum(w[None, :] * arr[:, m], axis=-1) / np.sum(w * target[m])
            means.append(float(np.mean(rats)))
            ses.append(float(np.std(rats, ddof=1) / np.sqrt(len(rats))))
        return centers, means, ses

    def _band_stat(arr, target, lo, hi):
        m = (ell >= lo) & (ell <= hi)
        w = 2.0 * ell[m] + 1.0
        rats = np.sum(w[None, :] * arr[:, m], axis=-1) / np.sum(w * target[m])
        mean_r = float(np.mean(rats))
        se_r = float(np.std(rats, ddof=1) / np.sqrt(len(rats)))
        return {"mean": mean_r, "se": se_r, "z": (mean_r - 1.0) / se_r}

    summary = {
        "nside": nside,
        "lmax": lmax,
        "gen_lmax": gen_lmax,
        "n_ens": n_ens,
        "shell_zeffs": [float(w.zeff) for w in shells],
        "var_lo": [float(x) for x in var_lo],
        "var_gen": [float(x) for x in var_gen],
        "elapsed_s": elapsed,
        "methods": {},
    }
    lo_hi_band = int(0.85 * lmax)
    for m in methods:
        ec, am, ase = _bin(auto_store[m], cls_lo[0, 0])
        _, cm, cse = _bin(cross_store[m], cls_lo[0, 1])
        summary["methods"][m] = {
            "auto_full": _band_stat(auto_store[m], cls_lo[0, 0], 16, lmax),
            "auto_top15pct": _band_stat(auto_store[m], cls_lo[0, 0], lo_hi_band, lmax),
            "cross_full": _band_stat(cross_store[m], cls_lo[0, 1], 16, lmax),
            "cross_top15pct": _band_stat(cross_store[m], cls_lo[0, 1], lo_hi_band, lmax),
            "binned_ell": ec,
            "binned_auto_mean": am,
            "binned_auto_se": ase,
            "binned_cross_mean": cm,
            "binned_cross_se": cse,
        }
    return summary


def validate_gen_lmax(nthreads: int) -> dict:
    """Run gen_lmax oversampling ensembles at nside=128 and nside=256 and plot."""
    res_128 = _run_gen_lmax_ensemble(nside=128, n_ens=128, nthreads=nthreads)
    res_256 = _run_gen_lmax_ensemble(nside=256, n_ens=32, nthreads=nthreads)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    style = [
        ("gl_1p0", r"GL $1.0\times$ ($\ell_{\max}=2\,\mathrm{nside}$)", "C1", "s-"),
        ("gl_1p25", r"GL $1.25\times$ ($\ell_{\max}=2\,\mathrm{nside}$)", "C3", "^--"),
        ("hpx_lmax", r"HEALPix ($\ell_{\max}=2\,\mathrm{nside}$)", "C2", "d:"),
        ("gl_gen_lmax", r"GL ($\ell_{\mathrm{gen}}=3\,\mathrm{nside}-1$)", "C0", "o-"),
        ("hpx_gen_lmax", r"HEALPix ($\ell_{\mathrm{gen}}=3\,\mathrm{nside}-1$)", "C4", "v-."),
    ]
    for row, res in enumerate([res_128, res_256]):
        lmax = res["lmax"]
        for col_idx, (kind, ylabel, title_suffix) in enumerate([
            ("auto", r"$C_\ell^{00,\rm mock} / C_\ell^{00,\rm target}$", f"Auto shell 0 ($z={res['shell_zeffs'][0]:.2f}$, $\\sigma_g^2={res['var_gen'][0]:.2f}$)"),
            ("cross", r"$C_\ell^{01,\rm mock} / C_\ell^{01,\rm target}$", "Adjacent cross $0 \\times 1$"),
        ]):
            ax = axes[row, col_idx]
            for idx_m, (m, lbl, col, fmt) in enumerate(style):
                md = res["methods"][m]
                eb = np.asarray(md["binned_ell"]) / lmax
                ym = np.asarray(md[f"binned_{kind}_mean"])
                ye = np.asarray(md[f"binned_{kind}_se"])
                ax.errorbar(eb + 0.004 * (idx_m - 2), ym, yerr=ye, fmt=fmt, ms=4.0, color=col, label=lbl)
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
            ax.axhspan(0.995, 1.005, color="gray", alpha=0.18)
            ax.set_xlabel(r"$\ell / \ell_{\max}$")
            ax.set_ylabel(ylabel)
            ax.set_title(f"nside={res['nside']} (N={res['n_ens']}): {title_suffix}")
            ax.set_ylim(0.97, 1.05)
            if row == 0 and col_idx == 0:
                ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "gen_lmax_aliasing.png")
    plt.close(fig)

    return {"nside_128": res_128, "nside_256": res_256}


def main():
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    res = validate_gen_lmax(nthreads=nthreads)
    for tag, r in res.items():
        print(f"{tag} (lmax={r['lmax']}, gen_lmax={r['gen_lmax']}, N={r['n_ens']}):", flush=True)
        for m, md in r["methods"].items():
            a15, c15 = md["auto_top15pct"], md["cross_top15pct"]
            print(
                f"  {m:14s}: auto_top15={a15['mean']:.4f}+-{a15['se']:.4f} ({a15['z']:+.1f}s) | "
                f"cross_top15={c15['mean']:.4f}+-{c15['se']:.4f} ({c15['z']:+.1f}s)",
                flush=True,
            )
    (ROOT / "validation" / "results" / "gen_lmax_validation.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
