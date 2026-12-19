"""Focused follow-up checks on Moffat.beta silent-wrong-grad, real_space fallback, and PSF-subtracted shear recovery."""

from __future__ import annotations

import json
from pathlib import Path

import galsim
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax_galsim as jgs
from validate_render import (
    BENCH_STAMP_N,
    MEGAMCAM_SCALE,
    PSF_OVERSAMP_SCALE,
    adaptive_gaussian_moments_jax,
    distortion_to_reduced_shear_e,
    make_megacam_psf_array,
)


def main():
    fixed_gs = jgs.GSParams(minimum_fft_size=128, maximum_fft_size=128)
    out = {}

    # 1. Moffat.beta gradient accuracy check (does jax.grad silently return a wrong number?)
    def moffat_loss(beta):
        im = jgs.Moffat(beta=beta, fwhm=0.7, flux=1.0, gsparams=fixed_gs).drawImage(
            nx=32, ny=32, scale=MEGAMCAM_SCALE, method="fft", dtype=jnp.float64,
        ).array
        return jnp.sum(im ** 2)

    beta0 = jnp.float64(3.5)
    g_ad = float(jax.jit(jax.grad(moffat_loss))(beta0))
    eps = 1e-5
    g_fd = float((moffat_loss(beta0 + eps) - moffat_loss(beta0 - eps)) / (2.0 * eps))
    out["moffat_beta_grad"] = {
        "beta": 3.5,
        "jax_grad": g_ad,
        "central_fd": g_fd,
        "rel_error": abs(g_ad - g_fd) / abs(g_fd),
    }
    print("Moffat d(loss)/d(beta): jax.grad =", g_ad, "FD =", g_fd, "rel_err =", out["moffat_beta_grad"]["rel_error"], flush=True)

    # Also check Moffat fwhm under jacfwd vs jacrev
    def moffat_fwhm_loss(fwhm):
        im = jgs.Moffat(beta=3.5, fwhm=fwhm, flux=1.0, gsparams=fixed_gs).drawImage(
            nx=32, ny=32, scale=MEGAMCAM_SCALE, method="fft", dtype=jnp.float64,
        ).array
        return jnp.sum(im ** 2)

    try:
        jf = float(jax.jit(jax.jacfwd(moffat_fwhm_loss))(jnp.float64(0.7)))
        moffat_jacfwd = f"OK ({jf:.6e})"
    except Exception as exc:
        moffat_jacfwd = f"FAIL: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    jr = float(jax.jit(jax.grad(moffat_fwhm_loss))(jnp.float64(0.7)))
    jf_fd = float((moffat_fwhm_loss(jnp.float64(0.7 + 1e-6)) - moffat_fwhm_loss(jnp.float64(0.7 - 1e-6))) / 2e-6)
    out["moffat_fwhm_ad"] = {
        "jacfwd": moffat_jacfwd,
        "jacrev": jr,
        "central_fd": jf_fd,
        "jacrev_rel_err": abs(jr - jf_fd) / abs(jf_fd),
    }
    print("Moffat fwhm: jacfwd =", moffat_jacfwd, "jacrev rel_err =", out["moffat_fwhm_ad"]["jacrev_rel_err"], flush=True)

    # 2. real_space on analytic profile (Exponential alone) vs non-analytic convolution
    try:
        jgs.Exponential(half_light_radius=0.5, gsparams=fixed_gs).drawImage(
            nx=32, ny=32, scale=MEGAMCAM_SCALE, method="real_space"
        )
        rs_exp = "OK"
    except Exception as exc:
        rs_exp = f"RAISES {type(exc).__name__}: {str(exc).splitlines()[0]}"
    out["real_space_exponential"] = rs_exp
    print("Exponential.drawImage(method='real_space'):", rs_exp, flush=True)

    # 3. Clean PSF-subtracted shear recovery (elliptical PSF + circular PSF)
    psf_arr = make_megacam_psf_array()
    psf_ellip = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(psf_arr, dtype=jnp.float64), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=fixed_gs,
    )
    circ_arr = (
        galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92) + galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08)
    ).drawImage(nx=45, ny=45, scale=PSF_OVERSAMP_SCALE, method="no_pixel", dtype=np.float64).array
    circ_arr /= circ_arr.sum()
    psf_circ = jgs.InterpolatedImage(
        jgs.Image(jnp.asarray(circ_arr, dtype=jnp.float64), scale=PSF_OVERSAMP_SCALE),
        x_interpolant=jgs.Lanczos(3),
        gsparams=fixed_gs,
    )

    rng = np.random.default_rng(20261211)
    n_pairs = 100
    e_mag = rng.rayleigh(scale=0.18, size=n_pairs).clip(0.0, 0.55)
    phi = rng.uniform(0, np.pi, size=n_pairs)
    e1_int = np.concatenate([e_mag * np.cos(2 * phi), -e_mag * np.cos(2 * phi)])
    e2_int = np.concatenate([e_mag * np.sin(2 * phi), -e_mag * np.sin(2 * phi)])
    hlr_ens = np.tile(rng.uniform(0.25, 0.90, size=n_pairs), 2)
    bf_ens = np.tile(rng.uniform(0.0, 0.60, size=n_pairs), 2)
    flux_ens = np.tile(rng.uniform(60.0, 200.0, size=n_pairs), 2)
    dx_ens = np.tile(rng.uniform(-0.5, 0.5, size=n_pairs), 2)
    dy_ens = np.tile(rng.uniform(-0.5, 0.5, size=n_pairs), 2)
    gal_params = jnp.stack([e1_int, e2_int, hlr_ens, bf_ens, flux_ens, dx_ens, dy_ens], axis=-1)

    g_zero = jnp.array([0.0, 0.0], dtype=jnp.float64)
    g_true = jnp.array([0.02, -0.015], dtype=jnp.float64)
    dg_mcal = 0.01

    recovery = {}
    for label, psf_j in [("elliptical_psf_delta_e", psf_ellip), ("circular_psf_direct", psf_circ)]:
        def render_and_measure(p, g_ext):
            e1i, e2i, hlr_, bf_, flux_, dx_, dy_ = p
            gal = jgs.Add([
                jgs.Spergel(nu=-0.6, half_light_radius=0.5 * hlr_, flux=flux_ * bf_),
                jgs.Exponential(half_light_radius=hlr_, flux=flux_ * (1.0 - bf_)),
            ]).shear(g1=e1i, g2=e2i).shear(g1=g_ext[0], g2=g_ext[1])
            img = jgs.Convolve([gal, psf_j], gsparams=fixed_gs).drawImage(
                nx=BENCH_STAMP_N, ny=BENCH_STAMP_N, scale=MEGAMCAM_SCALE, offset=(dx_, dy_), method="fft", dtype=jnp.float64,
            ).array
            e1d, e2d, _ = adaptive_gaussian_moments_jax(img)
            g1m, g2m = distortion_to_reduced_shear_e(e1d, e2d)
            return jnp.array([g1m, g2m])

        v_meas = jax.jit(jax.vmap(render_and_measure, in_axes=(0, None)))
        v_ad = jax.jit(jax.vmap(jax.jacfwd(render_and_measure, argnums=1), in_axes=(0, None)))

        e_0 = np.asarray(v_meas(gal_params, g_zero))
        e_g = np.asarray(v_meas(gal_params, g_true))
        R_ad = np.asarray(v_ad(gal_params, g_zero))
        e_1p = np.asarray(v_meas(gal_params, jnp.array([dg_mcal, 0.0])))
        e_1m = np.asarray(v_meas(gal_params, jnp.array([-dg_mcal, 0.0])))
        e_2p = np.asarray(v_meas(gal_params, jnp.array([0.0, dg_mcal])))
        e_2m = np.asarray(v_meas(gal_params, jnp.array([0.0, -dg_mcal])))
        R_fd = np.stack([(e_1p - e_1m) / (2 * dg_mcal), (e_2p - e_2m) / (2 * dg_mcal)], axis=-1)

        de_mean = (e_g - e_0).mean(axis=0) if "delta_e" in label else e_g.mean(axis=0)
        g_hat_ad = np.linalg.solve(R_ad.mean(axis=0), de_mean)
        g_hat_fd = np.linalg.solve(R_fd.mean(axis=0), de_mean)
        gt = np.asarray(g_true)
        recovery[label] = {
            "e_zero_mean": e_0.mean(axis=0).tolist(),
            "g_true": gt.tolist(),
            "g_hat_ad": g_hat_ad.tolist(),
            "g_hat_fd01": g_hat_fd.tolist(),
            "m_bias_ad": ((g_hat_ad - gt) / gt).tolist(),
            "m_bias_fd01": ((g_hat_fd - gt) / gt).tolist(),
        }
        print(f"  {label}: m_bias_ad={recovery[label]['m_bias_ad']}, m_bias_fd01={recovery[label]['m_bias_fd01']}", flush=True)

    out["shear_recovery"] = recovery
    Path("validation/results/render_traps.json").write_text(json.dumps(out, indent=2))
    print("Saved validation/results/render_extra_checks.json", flush=True)


if __name__ == "__main__":
    main()
