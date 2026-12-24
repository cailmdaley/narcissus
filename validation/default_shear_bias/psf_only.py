"""Shear bias in each component that the fitted PSFs of two runs of the fixed set give noiseless galaxies.

    psf_only.py SET NEW OLD BLOCK EXPOSURE OUT.npz [--per-chip 16]      (psf_only.sbatch runs every exposure)

Galaxies of the PSF desk's outer_light.py (chosen as the survey weights them) are drawn at random places of every
chip with the set's own true PSF and drawing kernel, turned by 0 and 90 degrees, and sheared by +-0.025 in
g1 and in g2. ShapePipe's metacalibration measures them with the true PSF and with the PSF each run fitted.
fit: (galaxy, PSF, component, turn, sign, (shape along the shear, response of that component, flags)).
moments: (galaxy, PSF, (g1, g2, T in pixels^2))."""
import argparse
import os
import tarfile
import tempfile
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import galsim
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from block import K, NX, NY, chip_header
from narcissus.images.fast_jax import psf_basis_coefficients, psf_basis_kspace, render_batch_psf_basis
from narcissus.images.psf.star_residuals import interp_grid
from narcissus.survey.surveys.unions_conditions import psfex_terms
from shapepipe.modules.ngmix_package.ngmix import get_prior, make_ngmix_observation
from shapepipe.modules.ngmix_package.numba_metacal import metacal_fit
from shapepipe.modules.psfex_interp_package.psfex_interp import evaluate_galaxy_psf

SIDE, FFT, SHEAR, FLUX, PIXEL = 51, 256, 0.025, 100.0, 0.187


def moments(stamp):
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(stamp)), strict=False)
    return (np.nan,) * 3 if m.error_message else (m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma**2)


def measure(image, stamp, wcs, offset, snr, comp):
    rng, place = np.random.RandomState(1), np.array([offset[1], offset[0]])
    rms = np.sqrt((image**2).sum()) / snr
    obs = make_ngmix_observation(image, np.ones_like(image), np.zeros(image.shape, np.int32), stamp, wcs, rng, bkg_rms=np.full_like(image, rms),
                                 offset=place, psf_offset=place, metacal_noise="fusion")
    obs.noise = np.zeros_like(image)
    r, _, _ = metacal_fit([obs], get_prior(PIXEL, rng), "fusion")
    types = ("noshear", f"{comp + 1}p", f"{comp + 1}m")
    if any(r[t]["flags"] for t in types):
        return np.nan, np.nan, 1
    return r["noshear"]["g"][comp], (r[types[1]]["g"][comp] - r[types[2]]["g"][comp]) / 0.02, 0


def chip(truth, header, exposure, ccd, paths, galaxies, rng, n):
    x, y = rng.uniform(30, NX - 30, n), rng.uniform(30, NY - 30, n)
    pick = rng.integers(len(galaxies["hlr"]), size=n)
    at, offsets = np.stack([x, y], 1), np.stack([x - np.rint(x), y - np.rint(y)], 1)
    stamps = {}
    for name in paths:
        got = evaluate_galaxy_psf(paths[name], exposure, ccd, at, offsets=offsets, star_thresh=22, chi2_thresh=2)
        if isinstance(got, str):
            return f"{name} {got}"
        stamps[name] = got
        assert got.shape[-1] == SIDE, got.shape
    sky = galsim.GSFitsWCS(header=header)
    local = [sky.local(galsim.PositionD(*p)) for p in at]
    basis = truth["basis"][ccd].astype(float)
    basis_k = psf_basis_kspace(basis, sky.local(galsim.PositionD(NX / 2, NY / 2)).getMatrix(), FFT)
    coef = psf_basis_coefficients(basis.sum((1, 2)), psfex_terms(truth["frame"][ccd], x, y, len(basis)), interp_grid(truth["grids"][ccd], x, y))
    jac = np.stack([w.getMatrix() for w in local])
    draw = lambda sersic, flux: np.asarray(render_batch_psf_basis(np.full(n, flux), *offsets.T, coef, basis_k, sersic, jac, nx=SIDE, ny=SIDE, fft_size=FFT))
    stamps = {"true": draw(None, 1.0)} | stamps
    fit = np.empty((n, 3, 2, 2, 2, 3))
    snr = np.maximum(galaxies["snr"][pick], 10)
    for c in range(2):
        for t, turn in enumerate((1, -1)):
            for s, sign in enumerate((1, -1)):
                g = galsim.Shear(g1=sign * SHEAR) if c == 0 else galsim.Shear(g2=sign * SHEAR)
                own = [g + galsim.Shear(g1=turn * float(galaxies["g1"][j]), g2=turn * float(galaxies["g2"][j])) for j in pick]
                sersic = (galaxies["hlr"][pick].astype(float), galaxies["n"][pick].astype(float), np.array([q.g1 for q in own]), np.array([q.g2 for q in own]))
                images = draw(sersic, FLUX)
                for v, name in enumerate(stamps):
                    for i in range(n):
                        fit[i, v, c, t, s] = measure(np.ascontiguousarray(images[i]), np.ascontiguousarray(stamps[name][i]), local[i], offsets[i], snr[i], c)
    shape = np.array([[moments(stamps[v][i]) for v in stamps] for i in range(n)])
    return dict(ccd=np.full(n, ccd), at=at, galaxy=pick, fit=fit, moments=shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("set", type=Path), p.add_argument("new"), p.add_argument("old"), p.add_argument("block"), p.add_argument("exposure"), p.add_argument("out")
    p.add_argument("--per-chip", type=int, default=16), p.add_argument("--chips", type=int, default=40)
    a = p.parse_args()
    galaxies = dict(np.load("/n08data/cdaley/psf-desk/outer-light/galaxies.npz"))
    truth = dict(np.load(a.set / f"images/{a.block}/truepsf/{a.exposure}.npz"))
    heads = np.load(f"{K}/kit/exp/{a.exposure}.npz")["heads"]
    done, left, start = [], [], time.time()
    with tempfile.TemporaryDirectory(prefix="psf-", dir=os.environ["MODEL_TMP"]) as tmp:
        paths = {}
        for run in (a.old, a.new):
            tar, = a.set.glob(f"runs/{run}/out/{a.block}_*_1p2z/products/exp/*/{a.exposure}/psf/{a.exposure}.tar")
            with tarfile.open(tar) as f:
                for m in f.getmembers():
                    if m.name.endswith(".psf"):
                        m.name = f"{run}-{Path(m.name).name}"
                        f.extract(m, tmp, filter="data")
                        paths.setdefault(int(m.name[:-4].split("-")[-1]), {})[run] = f"{tmp}/{m.name}"
        for ccd in range(a.chips):
            if len(paths.get(ccd, {})) < 2:
                left.append(f"{ccd} no file")
                continue
            got = chip(truth, chip_header(heads[ccd + 1]), a.exposure, ccd, paths[ccd], galaxies, np.random.default_rng([int(a.exposure), ccd]), a.per_chip)
            if isinstance(got, str):
                left.append(f"{ccd} {got}")
                continue
            done.append(got)
            print(f"chip {ccd}: {time.time() - start:.0f} s", flush=True)
    print("left out:", left)
    np.savez(a.out, exposure=int(a.exposure), block=a.block, left=left, **{k: np.concatenate([d[k] for d in done]) for k in done[0]})
