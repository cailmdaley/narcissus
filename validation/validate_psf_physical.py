"""Check the dome layer, exposure ellipticity and DCR of `images.psf.physical`.

Renders `PhysicalPsfField` stamps and measures them with GalSim HSM:

1. Dome seeing: the PSF size with a dome layer added to the atmosphere, against GalSim's
   analytic von Karman PSF for the same total turbulence.
2. `exposure_ellipticity`: the change in measured shape against the input shear.
3. DCR: the ellipticity that refraction alone adds, against airmass.

Run on Slurm from the repository root:

    sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=00:40:00 \
        validation/slurm/run.sh python validation/validate_psf_physical.py
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import galsim
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.contracts import RenderMode
from narcissus.images.psf import (
    AtmosphereConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    cn2_from_seeing,
    r0_from_cn2,
)

N_SEEDS = 6
ATMOSPHERE = AtmosphereConfig(
    exptime_s=20.0,
    free_alt_km=(2.0, 8.0),
    free_cn2_m13=(0.5, 0.5),
    ground_alt_km=(0.05,),
    ground_weights=(1.0,),
)
BASE = PhysicalPsfConfig(
    ra0_deg=150.0,
    dec0_deg=30.0,
    atmosphere=ATMOSPHERE,
    n_photons=1_000_000,
    stamp_size=41,
    include_optics=False,
    include_dcr=False,
)


def at_airmass(airmass: float, **kwargs) -> AtmosphereConfig:
    altitude = float(np.degrees(np.arcsin(1.0 / airmass)))
    return replace(ATMOSPHERE, airmass=airmass, alt_deg=altitude, **kwargs)


def moments(cfg: PhysicalPsfConfig) -> np.ndarray:
    """HSM `(g1, g2, T [arcsec^2])` of the central stamp, one row per phase-screen seed."""
    rows = []
    for seed in range(N_SEEDS):
        stamp = PhysicalPsfField(replace(cfg, seed=seed)).eval(
            cfg.ra0_deg, cfg.dec0_deg, exp_id=1, ccd_id=0, band="r", render_mode=RenderMode.CENTRED
        )
        hsm = galsim.hsm.FindAdaptiveMom(galsim.Image(stamp.image, scale=1.0))
        size = 2.0 * (hsm.moments_sigma * cfg.site.pixel_scale_arcsec) ** 2
        rows.append((hsm.observed_shape.g1, hsm.observed_shape.g2, size))
    return np.array(rows)


def mean_err(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def main() -> None:
    # 1. Dome layer, in 300 s exposures on fine pixels, against GalSim's long-exposure PSF.
    fine = replace(
        BASE, site=SiteConfig(pixel_scale_arcsec=0.08), stamp_size=65, include_diffusion=False
    )
    dome = []
    for fwhm in (0.0, 0.3, 0.45, 0.6):
        j_dome = cn2_from_seeing(fwhm) if fwhm > 0.0 else 0.0
        cfg = replace(fine, atmosphere=at_airmass(1.2, exptime_s=300.0), j_dome=j_dome)
        t, t_err = mean_err(moments(cfg)[:, 2])
        r0_500 = r0_from_cn2(sum(layer.cn2_eff_m13 for layer in PhysicalPsfField(cfg).layers))
        analytic = galsim.Convolve(
            galsim.VonKarman(lam=cfg.site.lam0_nm, r0_500=r0_500, L0=cfg.atmosphere.outer_scale_m),
            galsim.Airy(lam=cfg.site.lam0_nm, diam=cfg.site.diam_m, obscuration=cfg.site.obscuration),
        ).drawImage(nx=65, ny=65, scale=0.08)
        t_analytic = 2.0 * (galsim.hsm.FindAdaptiveMom(analytic).moments_sigma * 0.08) ** 2
        dome.append({"dome_fwhm_arcsec": fwhm, "t": t, "t_err": t_err, "t_analytic": t_analytic})

    # 2. Exposure ellipticity, at the MegaCam pixel scale.
    round_psf = moments(BASE)
    shear = []
    for g1, g2 in ((0.02, 0.0), (0.05, 0.0), (0.0, 0.04), (0.04, -0.03), (-0.05, 0.02)):
        diff = moments(replace(BASE, exposure_ellipticity=(g1, g2))) - round_psf
        (dg1, dg1_err), (dg2, dg2_err) = mean_err(diff[:, 0]), mean_err(diff[:, 1])
        shear.append(
            {"g1": g1, "g2": g2, "dg1": dg1, "dg1_err": dg1_err, "dg2": dg2, "dg2_err": dg2_err}
        )
    g_in = np.array([[r["g1"], r["g2"]] for r in shear]).ravel()
    g_out = np.array([[r["dg1"], r["dg2"]] for r in shear]).ravel()
    slope = float(g_in @ g_out / (g_in @ g_in))

    # 3. DCR alone, for the default g - i = 0.8 source in r.
    dcr = []
    for airmass in (1.05, 1.25, 1.5, 1.8):
        cfg = replace(BASE, atmosphere=at_airmass(airmass))
        diff = moments(replace(cfg, include_dcr=True)) - moments(cfg)
        dg1, dg1_err = mean_err(diff[:, 0])
        dcr.append({"airmass": airmass, "dg1": dg1, "dg1_err": dg1_err})

    summary = {
        "n_seeds": N_SEEDS,
        "dome_layer_t_arcsec2": dome,
        "exposure_ellipticity": shear,
        "exposure_ellipticity_slope": slope,
        "dcr_ellipticity": dcr,
    }
    Path("validation/results/psf_physical_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    ax = axes[0]
    x = [r["dome_fwhm_arcsec"] for r in dome]
    ax.errorbar(x, [r["t"] for r in dome], [r["t_err"] for r in dome], fmt="o", label="phase screens, 300 s")
    ax.plot(x, [r["t_analytic"] for r in dome], "-", label="analytic von Kármán")
    ax.set_xlabel("Dome seeing FWHM [arcsec]")
    ax.set_ylabel(r"PSF size $T$ [arcsec$^2$]")
    ax.legend()

    ax = axes[1]
    ax.plot([-0.055, 0.055], [-0.055, 0.055], ":", color="0.4", label="1:1")
    for comp, marker in (("g1", "o"), ("g2", "s")):
        ax.errorbar(
            [r[comp] for r in shear],
            [r[f"d{comp}"] for r in shear],
            [r[f"d{comp}_err"] for r in shear],
            fmt=marker,
            label=f"$g_{comp[1]}$",
        )
    ax.set_xlabel("Input exposure ellipticity")
    ax.set_ylabel("Change in measured ellipticity")
    ax.legend()

    ax = axes[2]
    ax.errorbar(
        [r["airmass"] for r in dcr], [r["dg1"] for r in dcr], [r["dg1_err"] for r in dcr], fmt="o-"
    )
    ax.set_xlabel("Airmass")
    ax.set_ylabel(r"$g_1$ from DCR (zenith at north)")
    fig.tight_layout()
    fig.savefig("docs/figures/psf_physical.png")


if __name__ == "__main__":
    main()
