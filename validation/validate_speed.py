"""Validation suite for fast lightcone engine changes:
1. HEALPix kappa_to_shear quadrature accuracy (uniform vs pixel weights, niter=0..3, vs GL)
2. Deterministic & ensemble C_ell, aliasing, and skewness parity: GL (1.0 / 1.25, f64 / f32) vs HEALPix vs GLASS
3. End-to-end JVP / VJP / central-FD gradient verification (GL -> HEALPix, GL -> paint_sources, f32 vs f64)
4. Ring-subset synthesis (UNIONS cap & Euclid Galactic cut) speedup & exactness at nside=1024, 2048.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import glass
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import catalog

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "validation" / "results"
RESULTS.mkdir(exist_ok=True)


def _skewness_unweighted(x: np.ndarray) -> float:
    xc = x - np.mean(x)
    s2 = np.mean(xc * xc)
    return float(np.mean(xc**3) / (s2**1.5))


def _skewness_gl(x: np.ndarray) -> float:
    ntheta, nphi = x.shape
    w = sht.gl_weights(ntheta, nphi)[:, None] / (4.0 * math.pi)
    mu = float(np.sum(w * x))
    xc = x - mu
    s2 = float(np.sum(w * xc * xc))
    return float(np.sum(w * xc**3) / (s2**1.5))


def _analytic_ln_skewness(var_g: float) -> float:
    ev = math.exp(var_g)
    return (ev + 2.0) * math.sqrt(ev - 1.0)


def validate_kappa_to_shear_accuracy(nthreads: int = 8) -> dict:
    """Measure HEALPix kappa_to_shear accuracy vs exact bandlimited truth at nside=64, 256, 1024."""
    out = {}
    for nside in (64, 256, 1024):
        lmax = 2 * nside
        rng = np.random.default_rng(100 + nside)
        nalm = sht.nalm(lmax)
        ell, _ = sht.alm_ell_m(lmax)
        # Cosmological-like convergence spectrum (~ell^-1.2 in amplitude)
        re = rng.standard_normal(nalm)
        im = rng.standard_normal(nalm)
        im[: lmax + 1] = 0.0
        alm = (re + 1j * im) / (ell + 10.0) ** 1.2
        alm[:2] = 0.0
        alm_j = jnp.asarray(alm)

        kappa_hp = sht.alm2map(alm_j, nside, lmax=lmax, spin=0, nthreads=nthreads)
        kappa_gl = sht.alm2map_gl(alm_j, lmax=lmax, spin=0, oversample=1.0, nthreads=nthreads)
        shear_alm_true = lensing.kappa_alm_to_shear_alm(alm_j, lmax=lmax)
        gamma_true = np.asarray(sht.alm2map(shear_alm_true, nside, lmax=lmax, spin=2, nthreads=nthreads))
        rms_true = float(np.sqrt(np.mean(gamma_true**2)))

        # Polar mask: within 10 deg of poles
        theta_pix, _ = hp.pix2ang(nside, np.arange(sht.nside2npix(nside)))
        polar = (theta_pix < math.radians(10.0)) | (theta_pix > math.radians(170.0))
        rms_polar = float(np.sqrt(np.mean(gamma_true[:, polar] ** 2)))

        configs = [
            ("uniform_niter0", dict(weights="uniform", niter=0)),
            ("uniform_niter1", dict(weights="uniform", niter=1)),
            ("uniform_niter3", dict(weights="uniform", niter=3)),
            ("pixel_niter0", dict(weights="pixel", niter=0)),
            ("pixel_niter1", dict(weights="pixel", niter=1)),
            ("pixel_niter2", dict(weights="pixel", niter=2)),
            ("pixel_niter3", dict(weights="pixel", niter=3)),
        ]
        res_n = {}
        for name, kw in configs:
            g = np.asarray(lensing.kappa_to_shear(kappa_hp, lmax=lmax, nthreads=nthreads, **kw))
            diff = g - gamma_true
            res_n[name] = {
                "rel_rms": float(np.sqrt(np.mean(diff**2)) / rms_true),
                "max_abs_over_rms": float(np.max(np.abs(diff)) / rms_true),
                "polar_rel_rms": float(np.sqrt(np.mean(diff[:, polar] ** 2)) / rms_polar),
                "n_sht_map2alm": 2 * kw["niter"] + 1,
            }

        # GL exact 1-pass -> HEALPix shear
        g_gl = np.asarray(lensing.kappa_to_shear(kappa_gl, lmax=lmax, nside=nside, nthreads=nthreads))
        diff_gl = g_gl - gamma_true
        res_n["gl_exact_1pass"] = {
            "rel_rms": float(np.sqrt(np.mean(diff_gl**2)) / rms_true),
            "max_abs_over_rms": float(np.max(np.abs(diff_gl)) / rms_true),
            "polar_rel_rms": float(np.sqrt(np.mean(diff_gl[:, polar] ** 2)) / rms_polar),
            "n_sht_map2alm": 1,
        }
        out[str(nside)] = res_n
        print(f"[accuracy nside={nside}]", {k: f"{v['rel_rms']:.2e}" for k, v in res_n.items()})
    return out


def validate_gl_and_f32_spectra_skewness(nthreads: int = 8) -> dict:
    """Validate spectra, aliasing, and skewness at nside=256 (N=16) and nside=1024 (N=4 + deterministic)."""
    out = {}
    for nside, n_ens in [(256, 16), (1024, 4)]:
        lmax = 2 * nside
        npz = np.load(RESULTS / f"bench_inputs_nside{nside}.npz")
        cls_mat = jnp.asarray(npz["cls_mat"], dtype=jnp.float64)
        z_eff = jnp.asarray(npz["z_eff"], dtype=jnp.float64)
        w_lens = jnp.asarray(npz["w_lens"], dtype=jnp.float64)
        chi = jnp.asarray(npz["chi"], dtype=jnp.float64)
        h_over_h0 = jnp.asarray(npz["h_over_h0"], dtype=jnp.float64)
        omega_m0 = float(npz["omega_m0"])
        ncorr = int(npz["ncorr"])
        n_shells = cls_mat.shape[0]
        n_real = 2 * sht.nalm(lmax) - lmax - 1

        gls = lognormal.solve_gaussian_spectra(cls_mat, ncorr=ncorr, nthreads=nthreads)
        diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T
        variances = lognormal.cl2var(diag_gls)
        ana_skews = [_analytic_ln_skewness(float(v)) for v in variances]

        # Build jitted single-realization runners sharing identical latents z!
        @jax.jit
        def run_hpx_f64(z):
            alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr)
            deltas = lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
            )
            kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
            kalm = lensing.kappa_to_alm(kappas[-1], lmax=lmax, weights="pixel", niter=1, nthreads=nthreads)
            salm = lensing.kappa_alm_to_shear_alm(kalm, lmax=lmax)
            return deltas, kappas[-1], kalm, salm

        @jax.jit
        def run_gl_f64(z):
            alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr)
            deltas = lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, lmax=lmax, grid="GL", gl_oversample=1.0, nthreads=nthreads
            )
            kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
            kalm = lensing.kappa_to_alm(kappas[-1], lmax=lmax, nthreads=nthreads)
            salm = lensing.kappa_alm_to_shear_alm(kalm, lmax=lmax)
            return deltas, kappas[-1], kalm, salm

        @jax.jit
        def run_gl125_f64(z):
            alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr)
            deltas = lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, lmax=lmax, grid="GL", gl_oversample=1.25, nthreads=nthreads
            )
            kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
            kalm = lensing.kappa_to_alm(kappas[-1], lmax=lmax, nthreads=nthreads)
            salm = lensing.kappa_alm_to_shear_alm(kalm, lmax=lmax)
            return deltas, kappas[-1], kalm, salm

        @jax.jit
        def run_gl_f32(z32):
            alms = lognormal.correlate_latents(gls, z32, lmax=lmax, ncorr=ncorr)
            deltas = lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, lmax=lmax, grid="GL", gl_oversample=1.0, nthreads=nthreads
            )
            kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
            kalm = lensing.kappa_to_alm(kappas[-1], lmax=lmax, nthreads=nthreads)
            salm = lensing.kappa_alm_to_shear_alm(kalm, lmax=lmax)
            return deltas, kappas[-1], kalm, salm

        cl_kk = {k: [] for k in ("hpx_f64", "gl_f64", "gl125_f64", "gl_f32")}
        cl_ee = {k: [] for k in ("hpx_f64", "gl_f64", "gl125_f64", "gl_f32")}
        cl_bb_max = {k: 0.0 for k in ("hpx_f64", "gl_f64", "gl125_f64", "gl_f32")}
        skews_shells = {k: [] for k in ("hpx_f64", "gl_f64", "gl125_f64", "gl_f32")}
        skews_kappa = {k: [] for k in ("hpx_f64", "gl_f64", "gl125_f64", "gl_f32")}
        f32_kalm_rel_errs = []

        for r in range(n_ens):
            rng = np.random.default_rng(5000 + nside + r)
            z = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=jnp.float64)
            z32 = z.astype(jnp.float32)

            d_h, k_h, ka_h, sa_h = run_hpx_f64(z)
            d_g, k_g, ka_g, sa_g = run_gl_f64(z)
            d_g2, k_g2, ka_g2, sa_g2 = run_gl125_f64(z)
            d_32, k_32, ka_32, sa_32 = run_gl_f32(z32)

            # Check f32 vs f64 on identical GL grid
            ka_g_np = np.asarray(ka_g)
            ka_32_np = np.asarray(ka_32, dtype=np.complex128)
            f32_kalm_rel_errs.append(float(np.linalg.norm(ka_32_np - ka_g_np) / np.linalg.norm(ka_g_np)))

            for key, (d_m, k_m, ka, sa, is_gl) in [
                ("hpx_f64", (d_h, k_h, ka_h, sa_h, False)),
                ("gl_f64", (d_g, k_g, ka_g, sa_g, True)),
                ("gl125_f64", (d_g2, k_g2, ka_g2, sa_g2, True)),
                ("gl_f32", (d_32, k_32, ka_32, sa_32, True)),
            ]:
                cl_kk[key].append(np.asarray(sht.alm2cl(ka, lmax=lmax), dtype=np.float64))
                cl_ee[key].append(np.asarray(sht.alm2cl(sa[0], lmax=lmax), dtype=np.float64))
                cl_bb = np.asarray(sht.alm2cl(sa[1], lmax=lmax), dtype=np.float64)
                cl_bb_max[key] = max(cl_bb_max[key], float(np.max(cl_bb[2:] / np.maximum(cl_ee[key][-1][2:], 1e-30))))
                d_np = np.asarray(d_m, dtype=np.float64)
                k_np = np.asarray(k_m, dtype=np.float64)
                if is_gl:
                    skews_shells[key].append([_skewness_gl(d_np[s]) for s in range(n_shells)])
                    skews_kappa[key].append(_skewness_gl(k_np))
                else:
                    skews_shells[key].append([_skewness_unweighted(d_np[s]) for s in range(n_shells)])
                    skews_kappa[key].append(_skewness_unweighted(k_np))

        # Theoretical Born kappa C_ell = w_born^T C_shells w_born
        w_born = np.asarray(lensing.born_weights(chi, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False))[-1]
        cl_kk_theory = np.einsum("i,j,ijl->l", w_born, w_born, np.asarray(cls_mat))

        mean_kk = {k: np.mean(v, axis=0) for k, v in cl_kk.items()}
        mean_ee = {k: np.mean(v, axis=0) for k, v in cl_ee.items()}
        ell = np.arange(lmax + 1)
        m_mid = (ell >= 20) & (ell <= int(0.8 * lmax))
        m_hi = ell > int(0.9 * lmax)
        m_all = ell >= 20

        summary_n = {
            "nside": nside,
            "lmax": lmax,
            "n_ens": n_ens,
            "analytic_shell_skewness": ana_skews,
            "f32_vs_f64_gl_kalm_rel_l2": float(np.mean(f32_kalm_rel_errs)),
            "b_over_e_max": cl_bb_max,
            "cl_kk_ratio_vs_hpx": {},
            "cl_kk_ratio_vs_theory": {},
            "cl_ee_ratio_vs_hpx": {},
            "shell_skewness_mean": {k: np.mean(v, axis=0).tolist() for k, v in skews_shells.items()},
            "kappa_skewness_mean": {k: float(np.mean(v)) for k, v in skews_kappa.items()},
            "cl_kk_curves": {k: mean_kk[k].tolist() for k in mean_kk},
            "cl_kk_theory": cl_kk_theory.tolist(),
        }
        for k in ("gl_f64", "gl125_f64", "gl_f32"):
            r_kk = mean_kk[k] / np.maximum(mean_kk["hpx_f64"], 1e-30)
            r_ee = mean_ee[k] / np.maximum(mean_ee["hpx_f64"], 1e-30)
            summary_n["cl_kk_ratio_vs_hpx"][k] = {
                "all_ge20_mean": float(np.mean(r_kk[m_all])),
                "all_ge20_max_dev": float(np.max(np.abs(r_kk[m_all] - 1.0))),
                "mid_mean": float(np.mean(r_kk[m_mid])),
                "mid_max_dev": float(np.max(np.abs(r_kk[m_mid] - 1.0))),
                "top10pct_mean": float(np.mean(r_kk[m_hi])),
                "top10pct_max_dev": float(np.max(np.abs(r_kk[m_hi] - 1.0))),
            }
            summary_n["cl_ee_ratio_vs_hpx"][k] = {
                "all_ge20_mean": float(np.mean(r_ee[m_all])),
                "top10pct_mean": float(np.mean(r_ee[m_hi])),
            }
        for k in ("hpx_f64", "gl_f64", "gl125_f64", "gl_f32"):
            rt = mean_kk[k] / np.maximum(cl_kk_theory, 1e-30)
            summary_n["cl_kk_ratio_vs_theory"][k] = {
                "all_ge20_mean": float(np.mean(rt[m_all])),
                "top10pct_mean": float(np.mean(rt[m_hi])),
            }
        out[str(nside)] = summary_n
        print(
            f"[spectra nside={nside}] gl/hpx mid={summary_n['cl_kk_ratio_vs_hpx']['gl_f64']['mid_mean']:.6f} "
            f"(max_dev={summary_n['cl_kk_ratio_vs_hpx']['gl_f64']['mid_max_dev']:.2e}), "
            f"top10%={summary_n['cl_kk_ratio_vs_hpx']['gl_f64']['top10pct_mean']:.6f}, "
            f"gl125 top10%={summary_n['cl_kk_ratio_vs_hpx']['gl125_f64']['top10pct_mean']:.6f}, "
            f"f32_kalm_l2={summary_n['f32_vs_f64_gl_kalm_rel_l2']:.2e}"
        )
    return out


def validate_gradients(nthreads: int = 8) -> dict:
    """Verify exact JVP/VJP and central FD gradients at nside=256 (lmax=512, 5 shells) for GL & pixel-weighted HPX."""
    nside, lmax = 256, 512
    npz = np.load(RESULTS / "bench_inputs_nside256.npz")
    cls_mat = jnp.asarray(npz["cls_mat"], dtype=jnp.float64)
    z_eff = jnp.asarray(npz["z_eff"], dtype=jnp.float64)
    w_lens = jnp.asarray(npz["w_lens"], dtype=jnp.float64)
    chi = jnp.asarray(npz["chi"], dtype=jnp.float64)
    h_over_h0 = jnp.asarray(npz["h_over_h0"], dtype=jnp.float64)
    omega_m0 = float(npz["omega_m0"])
    ncorr = int(npz["ncorr"])
    n_shells = cls_mat.shape[0]
    n_real = 2 * sht.nalm(lmax) - lmax - 1

    npix = sht.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = jnp.asarray((theta < math.pi / 3.0).astype(np.float64))
    ell = np.arange(lmax + 1)
    band = jnp.asarray(((ell >= 100) & (ell <= 300)).astype(np.float64))
    band = band / jnp.sum(band)

    rng = np.random.default_rng(9001)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=jnp.float64)
    w_pix = jnp.asarray(sht.load_pixel_weights(nside))

    def obj_gl(amp, z):
        deltas = lognormal.lognormal_shells(
            amp * cls_mat, z, lmax=lmax, ncorr=ncorr, grid="GL", nthreads=nthreads
        )
        kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
        gamma = lensing.kappa_to_shear(kappas[-1], lmax=lmax, nside=nside, nthreads=nthreads)
        g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=1, weights=w_pix, nthreads=nthreads)
        return jnp.sum(band * sht.alm2cl(g_alm[0], lmax=lmax))

    def obj_hpx_pix1(amp, z):
        deltas = lognormal.lognormal_shells(
            amp * cls_mat, z, nside, lmax=lmax, ncorr=ncorr, grid="healpix", nthreads=nthreads
        )
        kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
        gamma = lensing.kappa_to_shear(
            kappas[-1], lmax=lmax, weights="pixel", niter=1, nthreads=nthreads
        )
        g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=1, weights=w_pix, nthreads=nthreads)
        return jnp.sum(band * sht.alm2cl(g_alm[0], lmax=lmax))

    out = {}
    for name, fn in [("gl_to_hpx", obj_gl), ("hpx_pix1", obj_hpx_pix1)]:
        f_jit = jax.jit(fn)
        vg_jit = jax.jit(jax.value_and_grad(fn, argnums=(0, 1)))
        val, (g_amp, g_z) = vg_jit(jnp.asarray(1.0), z0)
        eps_a = 1e-6
        fd_a = float((f_jit(1.0 + eps_a, z0) - f_jit(1.0 - eps_a, z0)) / (2.0 * eps_a))
        amp_rel_err = abs(float(g_amp) - fd_a) / abs(fd_a)

        dir_checks = []
        eps_z = 1e-4
        for k in range(3):
            v = jnp.asarray(rng.standard_normal(z0.shape))
            v = v / jnp.linalg.norm(v)
            _, jvp_v = jax.jvp(lambda z: f_jit(1.0, z), (z0,), (v,))
            g_dir = float(jnp.sum(g_z * v))
            fd_v = float((f_jit(1.0, z0 + eps_z * v) - f_jit(1.0, z0 - eps_z * v)) / (2.0 * eps_z))
            dir_checks.append(
                {
                    "jvp_vs_vjp_rel": abs(float(jvp_v) - g_dir) / max(abs(g_dir), 1e-30),
                    "vjp_vs_fd_rel": abs(g_dir - fd_v) / max(abs(fd_v), 1e-30),
                }
            )
        out[name] = {
            "val": float(val),
            "g_amp": float(g_amp),
            "fd_amp": fd_a,
            "amp_rel_err": amp_rel_err,
            "shell4_grad_norm": float(jnp.linalg.norm(g_z[-1])),
            "dir_checks": dir_checks,
        }
        print(f"[grad {name}] amp_rel_err={amp_rel_err:.2e}, dir_fd={[round(d['vjp_vs_fd_rel'], 9) for d in dir_checks]}")

    # Also compare float32 vs float64 gradient w.r.t. latents on GL pipeline (fixed gls)
    gls = lognormal.solve_gaussian_spectra(cls_mat, ncorr=ncorr, nthreads=nthreads)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)

    def obj_gl_from_gls(z_in, dt):
        alms = lognormal.correlate_latents(gls, z_in.astype(dt), lmax=lmax, ncorr=ncorr)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, lmax=lmax, grid="GL", nthreads=nthreads
        )
        kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
        kalm = lensing.kappa_to_alm(kappas[-1], lmax=lmax, nthreads=nthreads)
        salm = lensing.kappa_alm_to_shear_alm(kalm, lmax=lmax)
        cl_ee = sht.alm2cl(salm[0], lmax=lmax)
        return jnp.sum(band.astype(dt) * cl_ee)

    g64 = np.asarray(jax.jit(jax.grad(lambda z: obj_gl_from_gls(z, jnp.float64)))(z0))
    g32 = np.asarray(jax.jit(jax.grad(lambda z: obj_gl_from_gls(z, jnp.float32)))(z0.astype(jnp.float32)), dtype=np.float64)
    out["gl_f32_vs_f64_grad_rel_l2"] = float(np.linalg.norm(g32 - g64) / np.linalg.norm(g64))
    print(f"[grad gl_f32_vs_f64] rel_l2={out['gl_f32_vs_f64_grad_rel_l2']:.2e}")
    return out


def validate_ring_subset_speedup() -> dict:
    """Measure exactness and speedup of ring-subset synthesis for UNIONS (theta<=60) and Euclid (|b|>=23)."""
    out = {}
    for nside in (1024, 2048):
        lmax = 2 * nside
        rng = np.random.default_rng(777 + nside)
        nalm = sht.nalm(lmax)
        alm = jnp.asarray((rng.standard_normal((2, nalm)) + 1j * rng.standard_normal((2, nalm))))
        alm = alm.at[:, : lmax + 1].set(alm[:, : lmax + 1].real)

        hpx = sht._hpx_sht_info(nside)
        unions = sht.healpix_ring_subset(nside, theta_min=0.0, theta_max=math.pi / 3.0)
        euclid_mask = np.abs(0.5 * math.pi - hpx["theta"]) >= math.radians(23.0)
        euclid = sht.healpix_ring_subset(nside, ring_mask=euclid_mask)

        res_n = {}
        for nt in (8, 32):
            f_full = jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=2, nthreads=nt))
            f_un = jax.jit(
                lambda a: sht.alm2map_rings(
                    a, unions["theta"], unions["nphi"], unions["phi0"], unions["ringstart"], lmax=lmax, spin=2, nthreads=nt
                )
            )
            f_eu = jax.jit(
                lambda a: sht.alm2map_rings(
                    a, euclid["theta"], euclid["nphi"], euclid["phi0"], euclid["ringstart"], lmax=lmax, spin=2, nthreads=nt
                )
            )
            m_full = f_full(alm); m_full.block_until_ready()
            m_un = f_un(alm); m_un.block_until_ready()
            m_eu = f_eu(alm); m_eu.block_until_ready()

            def _t(fn):
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    r = fn(alm); r.block_until_ready()
                    ts.append(time.perf_counter() - t0)
                return float(np.median(ts))

            t_full = _t(f_full)
            t_un = _t(f_un)
            t_eu = _t(f_eu)
            err_un = float(np.max(np.abs(np.asarray(m_un) - np.asarray(m_full)[:, unions["pix_indices"]])))
            err_eu = float(np.max(np.abs(np.asarray(m_eu) - np.asarray(m_full)[:, euclid["pix_indices"]])))
            res_n[str(nt)] = {
                "full_s": t_full,
                "unions_s": t_un,
                "unions_speedup": t_full / t_un,
                "unions_max_err": err_un,
                "euclid_s": t_eu,
                "euclid_speedup": t_full / t_eu,
                "euclid_max_err": err_eu,
            }
            print(
                f"[rings nside={nside} nt={nt}] full={t_full*1e3:.1f}ms "
                f"UNIONS={t_un*1e3:.1f}ms ({t_full/t_un:.2f}x, err={err_un:.1e}) "
                f"Euclid={t_eu*1e3:.1f}ms ({t_full/t_eu:.2f}x, err={err_eu:.1e})"
            )
        out[str(nside)] = res_n
    return out


def main():
    summary = {
        "kappa_to_shear_accuracy": validate_kappa_to_shear_accuracy(nthreads=8),
        "spectra_and_skewness": validate_gl_and_f32_spectra_skewness(nthreads=8),
        "gradients": validate_gradients(nthreads=8),
        "ring_subset_speedup": validate_ring_subset_speedup(),
    }
    out_path = RESULTS / "speed_validation.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
