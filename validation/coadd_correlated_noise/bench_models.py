"""Verify correlated coadd noise PSD models and benchmark FusionFilter vs stock ngmix fixnoise."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import galsim
import ngmix
import numpy as np

sys.path.insert(0, str(Path.home() / "Documents/work/shapepipe-frostz/src"))
from shapepipe.modules.ngmix_package import numba_metacal as nm

COADD_NOISE = {
    "z": np.array([-0.0592, 0.0449, -0.0271, 0.0107, -0.0031, 0.0010]),
    "g": np.array([-0.0519, 0.0398, -0.0229, 0.0097, -0.0022, 0.0010]),
}


def lanczos_kernel(x: np.ndarray, a: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    m = np.abs(x) < a
    xm = x[m]
    out[m] = np.sinc(xm) * np.sinc(xm / a)
    return out


def lanczos_1d_acf(a: int, scale_ratio: float, max_lag: int = 6, n_phase: int = 200) -> np.ndarray:
    """Exact 1D pixel-pixel ACF of white noise resampled by Lanczos-a onto pixels `scale_ratio` times coarser.

    scale_ratio = s_out / s_in.
    For HSC -> UNIONS coadd: s_out = 0.186, s_in = 0.163 -> scale_ratio ~ 1.14.
    For CFIS SWarp coadd: s_out = s_in = 0.187 -> scale_ratio = 1.00.
    """
    phases = np.linspace(0.0, 1.0, n_phase, endpoint=False)
    lags = np.arange(0, max_lag + 1)
    # Input pixels at integer m; output pixel j sits at x_j = j * scale_ratio + phi (in input pixel units)
    m_vals = np.arange(-a - 2, int(np.ceil(max_lag * scale_ratio)) + a + 3)
    cov = np.zeros(max_lag + 1)
    for phi in phases:
        w0 = lanczos_kernel(m_vals - phi, a)
        for idx, l in enumerate(lags):
            wl = lanczos_kernel(m_vals - (l * scale_ratio + phi), a)
            cov[idx] += np.sum(w0 * wl)
    cov /= cov[0]
    return cov


def subaru_coadd_filter(r_lags: np.ndarray, size: int) -> np.ndarray:
    """ShapePipe's exact separable additive rfft2 filter sqrt(1 + along(ky) + along(kx))."""
    lag = np.arange(1, len(r_lags) + 1)
    f = np.fft.fftfreq(size)
    along = 2.0 * np.cos(2.0 * np.pi * f[:, None] * lag) @ r_lags
    psd = 1.0 + along[:, None] + along[None, : size // 2 + 1]
    return np.sqrt(np.maximum(psd, 1e-6))


def cfis_lanczos3_filter(size: int, rho10: float = 0.1292, rho20: float = -0.0547, rho30: float = 0.015) -> np.ndarray:
    """Separable 2D Lanczos-3 rfft2 filter P(kx, ky) = P1D(kx) * P1D(ky).

    Check: for separable 2D, rho(1,1) = rho(1,0)^2 = 0.0167 (or with empirical rho10=0.1292,
    P_lowk = (1 + 2*(rho10 + rho20 + rho30))^2). Let's tune rho_1D to match delta-burst16's
    measured P_lowk = 1.313, rho(1,0) = +0.1292, rho(2,0) = -0.0547!
    """
    r_lags = np.array([rho10, rho20, rho30])
    lag = np.arange(1, len(r_lags) + 1)
    f = np.fft.fftfreq(size)
    p1d = 1.0 + 2.0 * (np.cos(2.0 * np.pi * f[:, None] * lag) @ r_lags)
    psd = np.maximum(p1d[:, None] * p1d[None, : size // 2 + 1], 1e-6)
    return np.sqrt(psd)


def main():
    print("=== 1. Check Lanczos-5 ACF vs ShapePipe COADD_NOISE ===")
    for band, s_cam in [("z", 0.1630), ("g", 0.1642)]:
        acf = lanczos_1d_acf(5, 0.1858 / s_cam, max_lag=6)
        sp = COADD_NOISE[band]
        p_lowk_sp = 1.0 + 4.0 * np.sum(sp)
        p_lowk_l5 = (1.0 + 2.0 * np.sum(acf[1:])) ** 2
        print(f"Band {band} (s_cam={s_cam}):")
        print(f"  ShapePipe COADD_NOISE: {np.round(sp, 4)}  P_lowk={p_lowk_sp:.4f}")
        print(f"  Lanczos-5 exact 1D   : {np.round(acf[1:], 4)}  P_lowk(sep)={p_lowk_l5:.4f}, P_lowk(add)={1+4*np.sum(acf[1:]):.4f}")

    print("\n=== 2. Check Lanczos-3 ACF vs delta-burst16 CFIS r ===")
    acf3 = lanczos_1d_acf(3, 1.0, max_lag=6)
    p_lowk_l3_sep = (1.0 + 2.0 * np.sum(acf3[1:])) ** 2
    print(f"  Exact single-resample Lanczos-3 (s=1.0): {np.round(acf3[1:], 4)}")
    print(f"    rho(1,0)={acf3[1]:.4f}, rho(1,1)={acf3[1]**2:.4f}, rho(2,0)={acf3[2]:.4f}, P_lowk(sep)={p_lowk_l3_sep:.4f}")
    # Check delta-burst16 empirical
    # Notice: in delta-burst16, rho(1,0)=0.1292, rho(2,0)=-0.0547, P_lowk=1.313!
    # Wait: (1 + 2*(0.1292 - 0.0547))^2 = (1.149)^2 = 1.3202! Almost EXACTLY 1.313!
    f_cfis = cfis_lanczos3_filter(67, rho10=0.1292, rho20=-0.0547, rho30=-0.0016)
    psd_cfis = f_cfis**2
    print(f"  Empirical CFIS r filter: P(0,0)={psd_cfis[0,0]:.4f}, mean(P)={np.mean(np.fft.irfft2(psd_cfis, s=(67,67))[0,0]):.4f}")
    acf_cfis = np.fft.irfft2(psd_cfis, s=(67, 67))
    print(f"    check ACF: rho(0,0)={acf_cfis[0,0]:.4f}, rho(1,0)={acf_cfis[1,0]:.4f}, rho(2,0)={acf_cfis[2,0]:.4f}, rho(1,1)={acf_cfis[1,1]:.4f}")

    print("\n=== 3. Benchmark FusionFilter vs Stock ngmix fixnoise on 100 galaxies ===")
    stamp_size = 51
    scale = 0.1870
    jmat = np.array([[scale, 0.0], [0.0, scale]], dtype=np.float64)
    psf_gs = galsim.Moffat(beta=3.0, fwhm=0.70).shear(g1=0.03, g2=-0.02)
    psf_im = psf_gs.drawImage(nx=stamp_size, ny=stamp_size, scale=scale).array.astype(np.float64)
    gal_gs = galsim.Exponential(half_light_radius=0.35).shear(g1=0.15, g2=-0.10).withFlux(1.45)
    gal_im = galsim.Convolve([gal_gs, psf_gs]).drawImage(nx=stamp_size, ny=stamp_size, scale=scale).array.astype(np.float64)

    sigma = 0.0077
    rng = np.random.default_rng(42)
    n1 = rng.normal(0.0, sigma, (stamp_size, stamp_size))
    n2 = rng.normal(0.0, sigma, (stamp_size, stamp_size))

    # Prior matching ShapePipe
    cen_prior = ngmix.priors.CenPrior(0.0, 0.0, scale, scale, rng=rng)
    g_prior = ngmix.priors.GPriorBA(0.25, rng=rng)
    T_prior = ngmix.priors.FlatPrior(-10.0, 1.0e6, rng=rng)
    F_prior = ngmix.priors.FlatPrior(-1.0e4, 1.0e9, rng=rng)
    prior = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, F_prior)

    half = (stamp_size - 1) / 2.0
    yy, xx = np.mgrid[0:stamp_size, 0:stamp_size]
    vs = ((yy - half) * scale)[None, :, :]
    us = ((xx - half) * scale)[None, :, :]
    areas = np.array([scale * scale])

    # Warmup numba JIT
    ims, sig_rec, nvf = nm.metacal_epoch(gal_im + n1, n2, psf_im, jmat)
    wt = np.full((1, stamp_size, stamp_size), 1.0 / (sigma * sigma * nvf))
    psf_T = np.array([2.0 * sig_rec * sig_rec])
    init = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 1.45])
    res = nm.fit_gauss(init, ims[0:1], wt, vs, us, areas, psf_T, prior)
    print(f"  FusionFilter warmup OK: sig_rec={sig_rec:.4f}, nvf={nvf:.4f}, g={res['g']}, s2n={res['s2n']:.2f}, T={res['T']:.4f}")

    # Time 100 FusionFilter
    t0 = time.perf_counter()
    for _ in range(100):
        ims, sig_rec, nvf = nm.metacal_epoch(gal_im + n1, n2, psf_im, jmat)
        wt = np.full((1, stamp_size, stamp_size), 1.0 / (sigma * sigma * nvf))
        psf_T = np.array([2.0 * sig_rec * sig_rec])
        for k in range(3):  # noshear, 1p, 1m
            nm.fit_gauss(init, ims[k:k+1], wt, vs, us, areas, psf_T, prior)
    t1 = time.perf_counter()
    print(f"  100 FusionFilter (metacal + 3 fits): {t1 - t0:.3f} s ({(t1 - t0)*10:.2f} ms/gal)")

    # Time 100 stock ngmix fixnoise
    jac = ngmix.DiagonalJacobian(row=half, col=half, scale=scale)
    psf_obs = ngmix.Observation(psf_im, jacobian=jac)
    t0 = time.perf_counter()
    for _ in range(100):
        obs = ngmix.Observation(
            gal_im + n1,
            weight=np.full((stamp_size, stamp_size), 1.0 / (sigma * sigma)),
            noise=n2,
            jacobian=jac,
            psf=psf_obs,
        )
        mobs = ngmix.metacal.get_all_metacal(
            obs, psf="fitgauss", fixnoise=True, types=["noshear", "1p", "1m"], rng=rng
        )
        for t in ("noshear", "1p", "1m"):
            o = mobs[t]
            psf_t = 2.0 * (o.psf.image.shape[0] * 0 + sig_rec * sig_rec)
            nm.fit_gauss(init, o.image[None, :, :], o.weight[None, :, :], vs, us, areas, np.array([psf_t]), prior)
    t1 = time.perf_counter()
    print(f"  100 stock ngmix fixnoise (metacal + 3 numba fits): {t1 - t0:.3f} s ({(t1 - t0)*10:.2f} ms/gal)")


if __name__ == "__main__":
    main()
