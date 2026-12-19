"""Gauss-Legendre aliasing for thin shells at lmax = 8192.

54 lognormal shells 120 Mpc thick to z = 3 (UNIONS-like), lmax = 8192, four Gaussian
source bins. The same latents are run once with HEALPix shells (nside = 4096, the
reference) and once on the Gauss-Legendre grid at each `gl_oversample`; the lognormal
transform puts power above lmax, which aliases onto the GL grid. Shells are generated,
transformed and summed into the convergence one at a time, so memory stays flat.
Writes `validation/results/thin_shells.json` and `docs/figures/thin_shell_aliasing.png`.

    sbatch --account=<account> --cpus-per-task=32 --mem=128G --time=2:00:00 \
        validation/slurm/run.sh python validation/validate_thin_shells.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht

ROOT = Path(__file__).resolve().parent.parent
LMAX, NSIDE, NCORR, DX, ZMAX = 8192, 4096, 3, 120.0, 3.0
OVERSAMPLES = (1.0, 1.25, 1.5)
Z_BINS = (0.5, 0.7, 0.9, 1.2)
NT = int(os.environ.get("OMP_NUM_THREADS", "32"))


def main():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    shells = theory.linear_windows(theory.distance_grid(cosmo, 0.0, ZMAX, dx=DX))
    n_shells = len(shells)
    t0 = time.perf_counter()
    cls = theory.shell_cls(cosmo, shells, LMAX)
    t_cls = time.perf_counter() - t0
    t0 = time.perf_counter()
    gls = lognormal.solve_gaussian_spectra(cls, ncorr=NCORR, nthreads=NT)
    t_solve = time.perf_counter() - t0
    gls, factor = lognormal.ensure_positive_definite(gls)
    weights = lognormal.iternorm_weights(gls, NCORR)
    variances = np.asarray(lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T))
    print(f"{n_shells} shells; shell_cls {t_cls:.1f} s, solve {t_solve:.1f} s, "
          f"min cross-spectrum factor {float(factor.min()):.4f}", flush=True)

    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    nz = jnp.stack([jnp.exp(-0.5 * ((z_eff - zb) / 0.15) ** 2) for zb in Z_BINS])
    w_src = lensing.born_source_weights(nz, z_eff, w_lens, chi, theory.hubble_e(cosmo, z_eff), cosmo.omega_m)

    ell_idx = jnp.asarray(sht.alm_ell_m(LMAX)[0])
    n_real = 2 * sht.nalm(LMAX) - LMAX - 1
    keys = jax.random.split(jax.random.key(8192), n_shells)

    def shell_alms():
        """Correlated Gaussian alms one shell at a time, holding ncorr + 1 latents."""
        buf = []
        for i in range(n_shells):
            buf = (buf + [sht.real_to_complex_alm(jax.random.normal(keys[i], (n_real,)), LMAX)])[-(NCORR + 1):]
            w_i = weights[i]
            n_used = w_i.shape[-1]
            alm = sum(buf[len(buf) - n_used + r] * w_i[ell_idx, r] for r in range(n_used))
            yield i, alm

    def run(grid: str, oversample: float = 1.0) -> tuple[np.ndarray, float]:
        if grid == "healpix":
            synth = lambda a: sht.alm2map(a, NSIDE, lmax=LMAX, nthreads=NT)
            npix_shape = (sht.nside2npix(NSIDE),)
        else:
            synth = lambda a: sht.alm2map_gl(a, lmax=LMAX, oversample=oversample, nthreads=NT)
            npix_shape = sht.gl_shape(LMAX, oversample)

        def step(kappa, alm, var, w):
            delta = jnp.expm1(synth(alm) - 0.5 * var)
            return kappa + w.reshape((-1,) + (1,) * len(npix_shape)) * delta[None]

        step = jax.jit(step, donate_argnums=0)
        kappa = jnp.zeros((len(Z_BINS),) + tuple(npix_shape))
        t0 = time.perf_counter()
        for i, alm in shell_alms():
            kappa = step(kappa, alm, variances[i], w_src[:, i])
        kappa_alm = [lensing.kappa_to_alm(kappa[b], lmax=LMAX, nthreads=NT) for b in range(len(Z_BINS))]
        cl = np.stack([np.asarray(sht.alm2cl(a, lmax=LMAX)) for a in kappa_alm])
        return cl, time.perf_counter() - t0

    cl_hpx, t_hpx = run("healpix")
    print(f"HEALPix nside {NSIDE}: {t_hpx:.1f} s", flush=True)
    ell = np.arange(LMAX + 1)
    top = (ell >= 7500) & (ell <= LMAX)
    mid = (ell >= 20) & (ell <= int(0.8 * LMAX))
    edges = np.arange(20, LMAX + 2, 128)
    centres = 0.5 * (edges[:-1] + edges[1:] - 1)
    out = {"lmax": LMAX, "nside_reference": NSIDE, "n_shells": n_shells, "dx_mpc": DX, "zmax": ZMAX,
           "ncorr": NCORR, "z_bins": Z_BINS, "nthreads": NT, "t_shell_cls_s": t_cls, "t_solve_s": t_solve,
           "min_cross_factor": float(factor.min()), "t_healpix_s": t_hpx, "ell_centres": centres.tolist(), "gl": {}}
    for os_ in OVERSAMPLES:
        cl_gl, t_gl = run("GL", os_)
        binned = np.stack([[cl_gl[b, lo:hi].sum() / cl_hpx[b, lo:hi].sum() - 1.0 for lo, hi in zip(edges[:-1], edges[1:])]
                           for b in range(len(Z_BINS))])
        out["gl"][str(os_)] = {
            "t_s": t_gl,
            "excess_top": [float(cl_gl[b, top].sum() / cl_hpx[b, top].sum() - 1.0) for b in range(len(Z_BINS))],
            "excess_mid": [float(cl_gl[b, mid].sum() / cl_hpx[b, mid].sum() - 1.0) for b in range(len(Z_BINS))],
            "binned_excess": binned.tolist(),
        }
        print(f"GL x{os_}: {t_gl:.1f} s, excess at ell 7500-8192 {out['gl'][str(os_)]['excess_top']}", flush=True)

    (ROOT / "validation" / "results" / "thin_shells.json").write_text(json.dumps(out, indent=1))
    plot(out)


def plot(out: dict):
    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    centres = np.asarray(out["ell_centres"])
    for os_, d in out["gl"].items():
        b = np.asarray(d["binned_excess"])
        ax.plot(centres, 100 * b[0], label=f"gl_oversample = {os_}, z = {out['z_bins'][0]}")
        ax.plot(centres, 100 * b[-1], ls="--", color=ax.lines[-1].get_color(), label=f"z = {out['z_bins'][-1]}")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axvspan(7500, out["lmax"], color="0.94", zorder=0)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$, GL over HEALPix $-1$ [%]")
    ax.set_title(f"{out['n_shells']} shells {out['dx_mpc']:.0f} Mpc thick, $\\ell_{{\\max}} = {out['lmax']}$")
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    fig.savefig(ROOT / "docs" / "figures" / "thin_shell_aliasing.png")


if __name__ == "__main__":
    import sys

    if "--replot" in sys.argv:
        plot(json.loads((ROOT / "validation" / "results" / "thin_shells.json").read_text()))
    else:
        main()
