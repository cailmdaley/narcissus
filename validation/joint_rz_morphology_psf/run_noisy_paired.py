"""Paired-fixnoise noisy verification of the joint r+z metacalibration findings.

Passes identical noise_image realizations (via Observation(..., noise=...))
between the +gamma and -gamma arms so fixnoise=True preserves variance
cancellation while retaining full UNIONS S/N > 10 noise bias.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "validation/joint_rz_morphology_psf"))
from run_joint_rz_precision import compute_metrics_clean  # noqa: E402
from run_joint_rz_study import (  # noqa: E402
    GAMMA_TRUE,
    NOISE_R,
    NOISE_Z,
    SCALE_R,
    SCALE_Z,
    STAMP_SIZE,
    STEP,
    build_galaxy_pair,
    load_euclid_sample,
)

_CAT = None


def _init(cat):
    global _CAT
    _CAT = cat


def _run_chunk(args):
    idxs, cfg = args
    cat = _CAT
    psf_r = galsim.Moffat(beta=2.5, fwhm=cfg["fwhm_r"])
    psf_z = galsim.Moffat(beta=2.5, fwhm=cfg["fwhm_z"])
    psf_z_m = galsim.Moffat(
        beta=2.5, fwhm=cfg["fwhm_z"] * np.sqrt(1.0 + cfg.get("psf_z_area_err", 0.0))
    )
    pr_im = psf_r.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R).array
    pz_im = psf_z_m.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z).array
    jr = ngmix.DiagonalJacobian(row=STAMP_SIZE / 2 - 0.5, col=STAMP_SIZE / 2 - 0.5, scale=SCALE_R)
    jz = ngmix.DiagonalJacobian(row=STAMP_SIZE / 2 - 0.5, col=STAMP_SIZE / 2 - 0.5, scale=SCALE_Z)

    rows = []
    for i in idxs:
        gal = {
            k: float(cat[k][i])
            for k in (
                "fr", "fz", "hlr", "sersic_n", "q", "pa",
                "bulge_frac_r", "bulge_hlr", "disk_hlr", "bulge_n", "disk_n",
                "bulge_e1", "bulge_e2", "disk_e1", "disk_e2",
            )
        }
        tbin = int(cat["tomo_bin"][i])
        grng = np.random.RandomState(100000 + i)
        iso = (
            (grng.normal(0, cfg["iso_off_sigma"]), grng.normal(0, cfg["iso_off_sigma"]))
            if cfg.get("iso_off_sigma", 0.0) > 0
            else (0.0, 0.0)
        )
        for r_idx, rot in enumerate((0.0, 90.0)):
            gal_r, gal_z = build_galaxy_pair(
                gal, rot_deg=rot, mode=cfg["mode"], delta_rz_mag=cfg.get("delta_rz_mag", 0.0)
            )
            nrng = np.random.RandomState(500000 + 2 * i + r_idx)
            nr = nrng.normal(0.0, NOISE_R, (STAMP_SIZE, STAMP_SIZE))
            nz = nrng.normal(0.0, NOISE_Z, (STAMP_SIZE, STAMP_SIZE))
            nr_fn = nrng.normal(0.0, NOISE_R, (STAMP_SIZE, STAMP_SIZE))
            nz_fn = nrng.normal(0.0, NOISE_Z, (STAMP_SIZE, STAMP_SIZE))

            arms = []
            for g1t in (+GAMMA_TRUE, -GAMMA_TRUE):
                np.random.seed(700000 + 2 * i + r_idx)
                im_r = galsim.Convolve(gal_r.shear(g1=g1t), psf_r).drawImage(
                    nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R
                ).array + nr
                gz = gal_z.shear(g1=g1t)
                if iso != (0.0, 0.0):
                    gz = gz.shift(dx=iso[0], dy=iso[1])
                im_z = galsim.Convolve(gz, psf_z).drawImage(
                    nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z
                ).array + nz

                obs_r = ngmix.Observation(
                    im_r, weight=np.full_like(im_r, 1.0 / NOISE_R**2), jacobian=jr,
                    psf=ngmix.Observation(pr_im, jacobian=jr), noise=nr_fn,
                )
                obs_z = ngmix.Observation(
                    im_z, weight=np.full_like(im_z, 1.0 / NOISE_Z**2), jacobian=jz,
                    psf=ngmix.Observation(pz_im, jacobian=jz), noise=nz_fn,
                )
                ol_r = ngmix.ObsList()
                ol_r.append(obs_r)
                ol_z = ngmix.ObsList()
                ol_z.append(obs_z)
                mbol = ngmix.MultiBandObsList()
                mbol.append(ol_r)
                mbol.append(ol_z)

                frng = np.random.RandomState(900000 + 2 * i + r_idx)
                prior = ngmix.joint_prior.PriorSimpleSep(
                    ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=frng),
                    ngmix.priors.GPriorBA(0.3, rng=frng),
                    ngmix.priors.FlatPrior(-10.0, 1e6, rng=frng),
                    [ngmix.priors.FlatPrior(-1e4, 1e9, rng=frng), ngmix.priors.FlatPrior(-1e4, 1e9, rng=frng)],
                )
                try:
                    boot = ngmix.bootstrap.MaxMetacalBootstrapper(mbol)
                    boot.fit_metacal(
                        "gauss", "gauss", {"lm_pars": {"maxfev": 2000}}, 0.25, prior=prior,
                        metacal_pars={"step": STEP, "psf": "gauss", "fixnoise": True, "types": ["noshear", "1p", "1m", "2p", "2m"]},
                    )
                    res = boot.get_metacal_result()
                    arms.append({
                        k: (int(res[k]["flags"]), float(res[k]["g"][0]), float(res[k]["g"][1]),
                            float(res[k]["T"]), float(res[k]["Tpsf"]), float(res[k]["s2n_r"]))
                        for k in ("noshear", "1p", "1m", "2p", "2m")
                    })
                except Exception:
                    arms.append(None)
            if arms[0] is not None and arms[1] is not None:
                rows.append((i, r_idx, tbin, arms[0], arms[1]))
    return rows


def main():
    cat = load_euclid_sample(600)
    cfgs = [
        ("NY_ctrl", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single")),
        ("NY_bd075", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75)),
        ("NY_psf_m100", dict(fwhm_r=0.72, fwhm_z=0.72, mode="bd", delta_rz_mag=-0.75, psf_z_area_err=-0.0100)),
        ("NY_iso_35mas", dict(fwhm_r=0.72, fwhm_z=0.72, mode="single", iso_off_sigma=0.035)),
    ]
    out = {}
    with Pool(2, initializer=_init, initargs=(cat,)) as pool:
        chunks = [c.tolist() for c in np.array_split(np.arange(cat["n_gal"]), 8)]
        for name, cfg in cfgs:
            t0 = time.time()
            nested = pool.map(_run_chunk, [(c, cfg) for c in chunks])
            rows = [r for p in nested for r in p]
            res = compute_metrics_clean(rows, shear_comp=1, noisy=True)
            ov = res["overall"]
            print(
                f"[{name:16s}] ({time.time()-t0:5.1f}s) np={ov['n_pairs']:3d} "
                f"m={ov['m_1e3']:+7.2f}±{ov['m_err_1e3']:5.2f} R={ov['R_gamma']:.4f}",
                flush=True,
            )
            out[name] = res
    out_path = REPO_ROOT / "validation/results/joint_rz_noisy_paired.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
