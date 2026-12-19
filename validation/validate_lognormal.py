"""Accuracy of lognormal matter shells across codes: recovered spectra and one-point statistics.

Draws ensembles of five correlated lognormal shells (`ncorr = 3`) at `nside = 256`,
`lmax = 512` from the same CAMB shell spectra with narcissus, GLASS, a plain healpy
pipeline, and FLASK, and measures for each code

- the ensemble-mean auto- and adjacent cross-spectra against the target spectra, and
- the one-point skewness and excess kurtosis of each shell against the shifted-lognormal
  values implied by the measured variance, `3c + c^3` and `16c^2 + 15c^4 + 6c^6 + c^8`
  with `c = sigma_delta / lambda`.

Writes `validation/results/lognormal_accuracy.json` and `docs/figures/lognormal_accuracy.png`.

Usage, from the repository root:

    sbatch --account=<account> --cpus-per-task=8 --mem=16G --time=1:00:00 \\
        --export=ALL,FLASK_BIN=<path to flask> validation/slurm/run.sh python validation/validate_lognormal.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import glass
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import lognormal

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))
from bench_speed import _flask_config, _write_flask_inputs  # noqa: E402
from validate_glass import setup_cosmology_and_cls  # noqa: E402

plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

NSIDE = 256
LMAX = 2 * NSIDE
N_SHELLS = 5
NCORR = 3
N_REAL = int(os.environ.get("N_REAL", "24"))
NTHREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
EDGES = np.unique(np.round(np.geomspace(8, LMAX + 1, 16)).astype(int))


def _moments(x: np.ndarray) -> tuple[float, float, float]:
    xc = x - x.mean()
    var = float(np.mean(xc**2))
    return var, float(np.mean(xc**3) / var**1.5), float(np.mean(xc**4) / var**2 - 3.0)


def _lognormal_moments(var: float, shift: float = 1.0) -> tuple[float, float]:
    c = np.sqrt(var) / shift
    return 3 * c + c**3, 16 * c**2 + 15 * c**4 + 6 * c**6 + c**8


def _band(cl: np.ndarray) -> np.ndarray:
    ell = np.arange(cl.shape[-1])
    w = 2 * ell + 1
    bands = [np.sum((w * cl)[..., a:b], -1) / np.sum(w[a:b]) for a, b in zip(EDGES[:-1], EDGES[1:])]
    return np.moveaxis(np.array(bands), 0, -1)


class Ensemble:
    """Accumulates spectra and one-point statistics of `(N_SHELLS, npix)` shell stacks."""

    def __init__(self):
        self.auto, self.cross, self.moments = [], [], []

    def add(self, deltas: np.ndarray):
        alms = [hp.map2alm(d, lmax=LMAX, iter=3) for d in deltas]
        self.auto.append([hp.alm2cl(a) for a in alms])
        self.cross.append([hp.alm2cl(alms[i], alms[i + 1]) for i in range(N_SHELLS - 1)])
        self.moments.append([_moments(d) for d in deltas])

    def summary(self, cls_mat: np.ndarray) -> dict:
        auto, cross, mom = np.array(self.auto), np.array(self.cross), np.array(self.moments)
        tgt_auto = np.array([cls_mat[i, i] for i in range(N_SHELLS)])
        tgt_cross = np.array([cls_mat[i, i + 1] for i in range(N_SHELLS - 1)])
        r_auto = _band(auto) / _band(tgt_auto)[None]
        r_cross = _band(cross) / _band(tgt_cross)[None]
        pred = np.array([[_lognormal_moments(v) for v, _, _ in row] for row in mom])
        n = auto.shape[0]
        return {
            "n_realisations": n,
            "auto_ratio_mean": r_auto.mean(0).tolist(),
            "auto_ratio_sem": (r_auto.std(0, ddof=1) / np.sqrt(n)).tolist(),
            "cross_ratio_mean": r_cross.mean(0).tolist(),
            "cross_ratio_sem": (r_cross.std(0, ddof=1) / np.sqrt(n)).tolist(),
            "variance_mean": mom[:, :, 0].mean(0).tolist(),
            "skewness_mean": mom[:, :, 1].mean(0).tolist(),
            "skewness_sem": (mom[:, :, 1].std(0, ddof=1) / np.sqrt(n)).tolist(),
            "skewness_lognormal": pred[:, :, 0].mean(0).tolist(),
            "kurtosis_mean": mom[:, :, 2].mean(0).tolist(),
            "kurtosis_sem": (mom[:, :, 2].std(0, ddof=1) / np.sqrt(n)).tolist(),
            "kurtosis_lognormal": pred[:, :, 1].mean(0).tolist(),
        }


def run_narcissus(setup: dict, gls: jax.Array) -> Ensemble:
    ens = Ensemble()
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)

    @jax.jit
    def shells(key):
        z = lognormal.white_noise_latents(key, LMAX, shape=(N_SHELLS,))
        alms = lognormal.correlate_latents(gls, z, lmax=LMAX, ncorr=NCORR)
        return lognormal.gaussian_alms_to_lognormal_shells(alms, variances, NSIDE, lmax=LMAX, nthreads=NTHREADS)

    for r in range(N_REAL):
        ens.add(np.asarray(shells(jax.random.key(100 + r))))
    return ens


def run_glass(setup: dict) -> Ensemble:
    ens = Ensemble()
    fields = glass.lognormal_fields(setup["shells"])
    gls = glass.solve_gaussian_spectra(fields, setup["cls_glass"])
    for r in range(N_REAL):
        rng = np.random.default_rng(200 + r)
        ens.add(np.array(list(glass.generate(fields, gls, NSIDE, ncorr=NCORR, rng=rng))))
    return ens


def run_healpy(gls: np.ndarray) -> Ensemble:
    """`hp.synalm` on the solved Gaussian spectra, `hp.alm2map`, then the lognormal transform."""
    ens = Ensemble()
    ell = np.arange(LMAX + 1)
    cls_list = [
        gls[i, i + d] if d <= NCORR else np.zeros(LMAX + 1) for d in range(N_SHELLS) for i in range(N_SHELLS - d)
    ]
    var = np.array([np.sum((2 * ell + 1) / (4 * np.pi) * gls[i, i]) for i in range(N_SHELLS)])
    for r in range(N_REAL):
        np.random.seed(300 + r)
        alms = hp.synalm(cls_list, lmax=LMAX, new=True)
        ens.add(np.array([np.expm1(hp.alm2map(a, NSIDE, lmax=LMAX) - 0.5 * v) for a, v in zip(alms, var)]))
    return ens


def run_flask(setup: dict, flask_bin: str) -> Ensemble:
    ens = Ensemble()
    workdir = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / "flask_validate"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    _write_flask_inputs(workdir, {"cls_mat": setup["cls_mat"]}, LMAX)
    env = dict(os.environ, OMP_NUM_THREADS=str(NTHREADS))
    for r in range(N_REAL):
        cfg = _flask_config(NSIDE, LMAX, 400 + r, 0, 0, 0)
        cfg = cfg.replace("MAPFITS_PREFIX: 0", "MAPFITS_PREFIX: map-").replace(
            "EXIT_AT: SHEAR_FITS_PREFIX", "EXIT_AT: MAPFITS_PREFIX"
        ).replace("DENS2KAPPA: 1", "DENS2KAPPA: 0")
        (workdir / "run.config").write_text(cfg)
        res = subprocess.run([flask_bin, "run.config"], cwd=workdir, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stdout[-3000:])
        ens.add(np.array([hp.read_map(str(workdir / f"map-f1z{i + 1}.fits")) for i in range(N_SHELLS)]))
    return ens


def plot(results: dict, setup: dict) -> None:
    centres = np.sqrt(EDGES[:-1] * (EDGES[1:] - 1).clip(EDGES[:-1]))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    for code, res in results.items():
        for ax, i, ls in ((axes[0], 0, "-"), (axes[0], N_SHELLS - 1, "--")):
            m = np.array(res["auto_ratio_mean"])[i]
            e = np.array(res["auto_ratio_sem"])[i]
            ax.errorbar(centres, m, e, ls=ls, label=f"{code}" if i == 0 else None, color=f"C{list(results).index(code)}")
        z = setup["z_eff"]
        sk = np.array(res["skewness_mean"]) / np.array(res["skewness_lognormal"])
        ske = np.array(res["skewness_sem"]) / np.array(res["skewness_lognormal"])
        axes[1].errorbar(z, sk, ske, marker="o", label=code)
        ku = np.array(res["kurtosis_mean"]) / np.array(res["kurtosis_lognormal"])
        kue = np.array(res["kurtosis_sem"]) / np.array(res["kurtosis_lognormal"])
        axes[2].errorbar(z, ku, kue, marker="o", label=code)
    axes[0].axhline(1.0, color="0.5", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"multipole $\ell$")
    axes[0].set_ylabel(r"$\langle \hat C_\ell \rangle / C_\ell^{\rm target}$")
    axes[0].set_title(f"auto-spectra, shell 1 (solid) and {N_SHELLS} (dashed)")
    axes[0].legend()
    for ax, name in ((axes[1], "skewness"), (axes[2], "excess kurtosis")):
        ax.axhline(1.0, color="0.5", lw=0.8)
        ax.set_xlabel("shell effective redshift")
        ax.set_ylabel(f"{name} / shifted-lognormal value")
    axes[1].set_title("one-point skewness")
    axes[2].set_title("one-point excess kurtosis")
    fig.savefig(ROOT / "docs" / "figures" / "lognormal_accuracy.png")


def main() -> None:
    setup = setup_cosmology_and_cls(LMAX, N_SHELLS, NCORR)
    cls_mat = setup["cls_mat"]
    gls = lognormal.solve_gaussian_spectra(jnp.asarray(cls_mat), ncorr=NCORR, nthreads=NTHREADS)
    ensembles = {
        "narcissus": run_narcissus(setup, gls),
        "GLASS": run_glass(setup),
        "healpy pipeline": run_healpy(np.asarray(gls)),
    }
    flask_bin = os.environ.get("FLASK_BIN")
    if flask_bin:
        ensembles["FLASK"] = run_flask(setup, flask_bin)
    results = {code: ens.summary(cls_mat) for code, ens in ensembles.items()}
    out = {
        "nside": NSIDE,
        "lmax": LMAX,
        "n_shells": N_SHELLS,
        "ncorr": NCORR,
        "z_eff": setup["z_eff"].tolist(),
        "band_edges": EDGES.tolist(),
        "codes": results,
    }
    (ROOT / "validation" / "results" / "lognormal_accuracy.json").write_text(json.dumps(out, indent=1))
    plot(results, setup)
    for code, res in results.items():
        print(code, "skew/LN", np.round(np.array(res["skewness_mean"]) / np.array(res["skewness_lognormal"]), 3),
              "auto shell1 last bands", np.round(np.array(res["auto_ratio_mean"])[0, -3:], 4))


if __name__ == "__main__":
    main()
