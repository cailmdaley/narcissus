"""Check `render_batch(backend="fast_jax")` against C++ GalSim and time both.

Usage:
    python validation/validate_fast_jax.py            # parity, paired shear, throughput
    python validation/validate_fast_jax.py --cpu-only # throughput on CPU only

Writes validation/results/fast_jax.json. Pin the CPU timing to one core with
``taskset -c 0`` so it compares with C++ GalSim's single-threaded draw.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import galsim
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from narcissus.images import PsfSpec, render_batch
from narcissus.images.fast_jax import render_sersic_batch

SCALE = 0.187
TIGHT = galsim.GSParams(folding_threshold=1e-4, maximum_fft_size=32768)
OUT = Path(__file__).parent / "results" / "fast_jax.json"


def megacam_psf() -> PsfSpec:
    """The oversampled MegaCam-like core + wing PSF of tests/test_pixel_render.py."""
    core = galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92).shear(g1=0.02, g2=-0.015)
    wing = galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08).shear(g1=-0.01, g2=0.01)
    arr = (core + wing).drawImage(nx=45, ny=45, scale=0.7 * SCALE, method="no_pixel").array
    return PsfSpec(kind="interpolated", image=arr / arr.sum(), scale=0.7 * SCALE)


def galsim_stamp(psf: PsfSpec, n, hlr, flux, g1, g2, mu, dx, dy, nx=48):
    psf_obj = galsim.InterpolatedImage(galsim.ImageD(psf.image, scale=psf.scale), x_interpolant=galsim.Lanczos(3), gsparams=TIGHT)
    gal = galsim.Sersic(n=n, half_light_radius=hlr, flux=flux, gsparams=TIGHT).shear(g1=g1, g2=g2).magnify(mu)
    return galsim.Convolve([gal, psf_obj], gsparams=TIGHT).drawImage(nx=nx, ny=nx, scale=SCALE, offset=(dx, dy)).array


def parity(psf: PsfSpec) -> dict:
    """Pixels, flux and adaptive moments against untruncated GalSim over n and size."""
    rows = []
    for fft_size in (128, 256):
        for n in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0):
            for hlr in (0.3, 0.6, 1.0):
                g1, g2, mu, dx, dy = 0.15, -0.1, 1.03, 0.27, -0.19
                cols = {k: np.array([v]) for k, v in dict(flux=100.0, hlr=hlr, sersic_n=n, g1=g1, g2=g2, mu=mu, dx=dx, dy=dy).items()}
                fast = np.asarray(render_batch("sersic", cols, psf, nx=48, ny=48, scale=SCALE, backend="fast_jax", fft_size=fft_size))[0]
                ref = galsim_stamp(psf, n, hlr, 100.0, g1, g2, mu, dx, dy)
                m_r = galsim.hsm.FindAdaptiveMom(galsim.ImageD(ref, scale=SCALE))
                m_f = galsim.hsm.FindAdaptiveMom(galsim.ImageD(np.ascontiguousarray(fast), scale=SCALE))
                rows.append(dict(
                    fft_size=fft_size, n=n, hlr=hlr,
                    max_pixel_over_peak=float(np.abs(fast - ref).max() / ref.max()),
                    rel_flux=float(fast.sum() / ref.sum() - 1.0),
                    d_centroid_px=float(np.hypot(m_f.moments_centroid.x - m_r.moments_centroid.x, m_f.moments_centroid.y - m_r.moments_centroid.y)),
                    d_g=float(np.hypot(m_f.observed_shape.g1 - m_r.observed_shape.g1, m_f.observed_shape.g2 - m_r.observed_shape.g2)),
                    d_sigma_rel=float(m_f.moments_sigma / m_r.moments_sigma - 1.0),
                ))
    return {"rows": rows}


def core_wing_psf():
    core = galsim.Moffat(beta=3.5, fwhm=0.65, flux=0.92).shear(g1=0.02, g2=-0.015)
    wing = galsim.Moffat(beta=2.2, fwhm=1.15, flux=0.08).shear(g1=-0.01, g2=0.01)
    return (core + wing).withGSParams(TIGHT)


def paired_shear(psf: PsfSpec, n_pairs: int = 100, g_true: float = 0.02) -> dict:
    """Multiplicative shear bias between renderers on 90-degree-rotated pairs sheared by
    +/-g_true, measured with HSM REGAUSS against the true (analytic) PSF's image.

    Three comparisons: fast_jax and C++ GalSim each given the PSF as the oversampled
    image `psf` (as `render_batch` gets a PSFEx model), against each other and against
    C++ GalSim with the analytic PSF the image was drawn from.
    """
    rng = np.random.default_rng(253246)
    e = rng.uniform(0.05, 0.35, n_pairs)
    phi = rng.uniform(0, np.pi, n_pairs)
    e1 = np.concatenate([e * np.cos(2 * phi), -e * np.cos(2 * phi)])
    e2 = np.concatenate([e * np.sin(2 * phi), -e * np.sin(2 * phi)])
    hlr = np.tile(rng.uniform(0.25, 0.8, n_pairs), 2)
    sersic_n = np.tile(rng.uniform(0.6, 3.5, n_pairs), 2)
    flux = np.tile(rng.uniform(1000, 5000, n_pairs), 2)
    dx, dy = (np.tile(rng.uniform(-0.5, 0.5, n_pairs), 2) for _ in range(2))
    true_psf = core_wing_psf()
    image_psf = galsim.InterpolatedImage(galsim.ImageD(psf.image, scale=psf.scale), x_interpolant=galsim.Lanczos(3), gsparams=TIGHT)
    psf_hsm = galsim.ImageD(true_psf.drawImage(nx=48, ny=48, scale=SCALE).array, scale=SCALE)

    def measure(stamps):
        return np.array([galsim.hsm.EstimateShear(galsim.ImageD(np.ascontiguousarray(a), scale=SCALE), psf_hsm, shear_est="REGAUSS").corrected_e1 for a in stamps])

    def galsim_stamps(psf_obj, g1, g2):
        return [galsim.Convolve([galsim.Sersic(n=sersic_n[i], half_light_radius=hlr[i], flux=flux[i], gsparams=TIGHT).shear(g1=g1[i], g2=g2[i]), psf_obj], gsparams=TIGHT)
                .drawImage(nx=48, ny=48, scale=SCALE, offset=(dx[i], dy[i])).array for i in range(hlr.size)]

    response = {}
    for name in ("fast_jax_image_psf", "galsim_image_psf", "galsim_true_psf"):
        e_meas = []
        for sign in (+1, -1):
            g = (e1 + 1j * e2 + sign * g_true) / (1 + np.conj(e1 + 1j * e2) * sign * g_true)
            if name == "fast_jax_image_psf":
                cols = dict(flux=flux, hlr=hlr, sersic_n=sersic_n, g1=g.real, g2=g.imag, mu=np.ones(hlr.size), dx=dx, dy=dy)
                stamps = np.asarray(render_batch("sersic", cols, psf, nx=48, ny=48, scale=SCALE, backend="fast_jax", fft_size=256))
            else:
                stamps = galsim_stamps(image_psf if name == "galsim_image_psf" else true_psf, g.real, g.imag)
            e_meas.append(measure(stamps))
        response[name] = (e_meas[0] - e_meas[1]) / (2 * g_true)

    def dm(a, b):
        d = response[a] - response[b]
        return dict(dm=float(d.mean() / response[b].mean()), dm_err=float(d.std(ddof=1) / np.sqrt(d.size) / response[b].mean()))

    return dict(
        n_galaxies=int(hlr.size),
        fast_jax_vs_galsim_image_psf=dm("fast_jax_image_psf", "galsim_image_psf"),
        fast_jax_image_psf_vs_true=dm("fast_jax_image_psf", "galsim_true_psf"),
        galsim_image_psf_vs_true=dm("galsim_image_psf", "galsim_true_psf"),
    )


def paired_shear_analytic_psf(n_pairs: int = 100, g_true: float = 0.02) -> dict:
    """The same with an analytic PSF on both sides (fast_jax draws it onto its grid)."""
    spec = PsfSpec(kind="moffat", fwhm=0.65, beta=3.5, g1=0.02, g2=-0.015)
    true_psf = galsim.Moffat(beta=3.5, fwhm=0.65, gsparams=TIGHT).shear(g1=0.02, g2=-0.015)
    rng = np.random.default_rng(7)
    e = rng.uniform(0.05, 0.35, n_pairs)
    phi = rng.uniform(0, np.pi, n_pairs)
    e1 = np.concatenate([e * np.cos(2 * phi), -e * np.cos(2 * phi)])
    e2 = np.concatenate([e * np.sin(2 * phi), -e * np.sin(2 * phi)])
    hlr = np.tile(rng.uniform(0.25, 0.8, n_pairs), 2)
    sersic_n = np.tile(rng.uniform(0.6, 3.5, n_pairs), 2)
    flux = np.tile(rng.uniform(1000, 5000, n_pairs), 2)
    dx, dy = (np.tile(rng.uniform(-0.5, 0.5, n_pairs), 2) for _ in range(2))
    psf_hsm = galsim.ImageD(true_psf.drawImage(nx=48, ny=48, scale=SCALE).array, scale=SCALE)
    resp = {}
    for name in ("fast_jax", "galsim"):
        e_meas = []
        for sign in (+1, -1):
            g = (e1 + 1j * e2 + sign * g_true) / (1 + np.conj(e1 + 1j * e2) * sign * g_true)
            if name == "fast_jax":
                cols = dict(flux=flux, hlr=hlr, sersic_n=sersic_n, g1=g.real, g2=g.imag, mu=np.ones(hlr.size), dx=dx, dy=dy)
                stamps = np.asarray(render_batch("sersic", cols, spec, nx=48, ny=48, scale=SCALE, backend="fast_jax", fft_size=256))
            else:
                stamps = [galsim.Convolve([galsim.Sersic(n=sersic_n[i], half_light_radius=hlr[i], flux=flux[i], gsparams=TIGHT).shear(g1=g.real[i], g2=g.imag[i]), true_psf], gsparams=TIGHT)
                          .drawImage(nx=48, ny=48, scale=SCALE, offset=(dx[i], dy[i])).array for i in range(hlr.size)]
            e_meas.append(np.array([galsim.hsm.EstimateShear(galsim.ImageD(np.ascontiguousarray(a), scale=SCALE), psf_hsm, shear_est="REGAUSS").corrected_e1 for a in stamps]))
        resp[name] = (e_meas[0] - e_meas[1]) / (2 * g_true)
    d = resp["fast_jax"] - resp["galsim"]
    return dict(n_galaxies=int(hlr.size), dm=float(d.mean() / resp["galsim"].mean()), dm_err=float(d.std(ddof=1) / np.sqrt(d.size) / resp["galsim"].mean()))


def throughput(psf: PsfSpec, device: str) -> dict:
    """Stamps per second for 48x48 Sersic stamps on the same PSF, against C++ GalSim."""
    rng = np.random.default_rng(1)
    out = {"device": str(jax.devices(device)[0])}
    if device == "cpu":
        n_gs = 200
        cols = dict(flux=rng.uniform(100, 1000, n_gs), hlr=rng.uniform(0.2, 0.8, n_gs), sersic_n=rng.uniform(0.5, 4.5, n_gs),
                    g1=rng.uniform(-0.3, 0.3, n_gs), g2=rng.uniform(-0.3, 0.3, n_gs), mu=np.ones(n_gs),
                    dx=rng.uniform(-0.5, 0.5, n_gs), dy=rng.uniform(-0.5, 0.5, n_gs))
        t0 = time.perf_counter()
        render_batch("sersic", cols, psf, nx=48, ny=48, scale=SCALE, backend="galsim", fft_size=None)
        out["galsim_default_gsparams_stamps_per_s"] = n_gs / (time.perf_counter() - t0)
    psf_gs = galsim.InterpolatedImage(galsim.ImageD(psf.image, scale=psf.scale), x_interpolant=galsim.Lanczos(3))
    for dtype in (jnp.float32, jnp.float64):
        for fft_size in (96, 128):
            psf_side = fft_size - 1 if fft_size % 2 == 0 else fft_size
            psf_arr = psf_gs.drawImage(nx=psf_side, ny=psf_side, scale=SCALE, method="no_pixel").array
            psf_arr = psf_arr / psf_arr.sum()
            n_batch = 4096 if device == "gpu" else 256
            with jax.default_device(jax.devices(device)[0]):
                a = lambda x: jnp.asarray(x, dtype)
                args = [a(rng.uniform(100, 1000, n_batch)), a(rng.uniform(0.2, 0.8, n_batch)), a(rng.uniform(0.5, 4.5, n_batch)),
                        a(rng.uniform(-0.3, 0.3, n_batch)), a(rng.uniform(-0.3, 0.3, n_batch)), a(np.ones(n_batch)),
                        a(rng.uniform(-0.5, 0.5, n_batch)), a(rng.uniform(-0.5, 0.5, n_batch)), a(psf_arr)]
                f = lambda: render_sersic_batch(*args, nx=48, ny=48, fft_size=fft_size, scale=SCALE).block_until_ready()
                f()
                reps = 20 if device == "gpu" else 3
                t0 = time.perf_counter()
                for _ in range(reps):
                    f()
                out[f"fast_jax_{jnp.dtype(dtype).name}_fft{fft_size}_stamps_per_s"] = reps * n_batch / (time.perf_counter() - t0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    psf = megacam_psf()
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    if args.cpu_only:
        result["throughput_cpu_1core"] = throughput(psf, "cpu")
    else:
        result["versions"] = dict(jax=jax.__version__, galsim=galsim.__version__)
        result["parity"] = parity(psf)
        result["paired_shear_image_psf"] = paired_shear(psf)
        result["paired_shear_analytic_psf"] = paired_shear_analytic_psf()
        if any(d.platform == "gpu" for d in jax.devices()):
            result["throughput_gpu"] = throughput(psf, "gpu")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "parity"}, indent=2))
    worst = {key: max(abs(r[key]) for r in result.get("parity", {}).get("rows", [{key: 0}])) for key in ("max_pixel_over_peak", "rel_flux", "d_centroid_px", "d_g", "d_sigma_rel")}
    print("worst parity:", worst)


if __name__ == "__main__":
    main()
