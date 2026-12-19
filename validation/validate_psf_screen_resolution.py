"""Size of the `PhysicalPsfField` PSF against GalSim's analytic von Kármán PSF, as a function of screen pixel.

The phase screens carry turbulence below `kcrit / r0_500` and GalSim's second kick carries the rest,
so the screen pixel has to resolve the turbulence up to that split. This scans `screen_scale_m` and
`kcrit` with and without 0.6" of dome seeing. Screens are 256 m (periodic) so fine pixels are cheap,
and optics, DCR and charge diffusion are off so only the atmosphere is compared.

    sbatch --account=<account> --cpus-per-task=16 --mem=16G --time=0:30:00 validation/slurm/run.sh \
        python validation/validate_psf_screen_resolution.py

Writes `validation/results/psf_screen_resolution.json` and `docs/figures/psf_screen_resolution.png`.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import galsim
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from validate_psf_physical import BASE, at_airmass

from narcissus.contracts import RenderMode
from narcissus.images.psf import PhysicalPsfField, SiteConfig
from narcissus.images.psf.physical import cn2_from_seeing, r0_from_cn2

SEEDS = range(16)
FINE = replace(BASE, site=SiteConfig(pixel_scale_arcsec=0.08), stamp_size=65,
               include_diffusion=False, include_optics=False, include_dcr=False)
GRID = [(d, 0.2, s) for d in (0.0, 0.6) for s in (0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1)]
GRID += [(d, 0.1, s) for d in (0.0, 0.6) for s in (0.5, 0.35, 0.25)]
GRID += [(d, None, s) for d in (0.0, 0.3, 0.6) for s in (1.0, 0.5, 0.35, 0.25)]
GRID += [(0.3, 0.2, 0.1)]  # finest screen with the GalSim split: reference for the ellipticity scatter


def size(args: tuple[float, float | None, float, int]) -> tuple[float, float, float, float]:
    """`(r0_500, T [arcsec^2], g1, g2)` of one centred stamp on 256 m screens."""
    dome, kcrit, scale, seed = args
    atm = at_airmass(1.2, exptime_s=60.0, screen_scale_m=scale, kcrit=kcrit)
    field = PhysicalPsfField(replace(FINE, atmosphere=atm, j_dome=cn2_from_seeing(dome) if dome else 0.0, seed=seed))
    for layer in field._layers:
        object.__setattr__(layer, "screen_size_m", 256.0)
    stamp = field.eval(FINE.ra0_deg, FINE.dec0_deg, exp_id=1, ccd_id=0, band="r", render_mode=RenderMode.CENTRED)
    hsm = galsim.hsm.FindAdaptiveMom(galsim.Image(stamp.image, scale=1.0))
    r0 = r0_from_cn2(sum(layer.cn2_eff_m13 for layer in field._layers))
    return r0, 2 * (hsm.moments_sigma * 0.08) ** 2, hsm.observed_shape.g1, hsm.observed_shape.g2


def analytic_size(r0_500: float, outer_scale_m: float) -> float:
    site = FINE.site
    psf = galsim.Convolve(galsim.VonKarman(lam=site.lam0_nm, r0_500=r0_500, L0=outer_scale_m),
                          galsim.Airy(lam=site.lam0_nm, diam=site.diam_m, obscuration=site.obscuration))
    im = psf.drawImage(nx=65, ny=65, scale=0.08)
    return 2 * (galsim.hsm.FindAdaptiveMom(im).moments_sigma * 0.08) ** 2


def main() -> None:
    jobs = [(d, k, s, seed) for d, k, s in GRID for seed in SEEDS]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        out = pool.map(size, jobs, chunksize=1)
    outer = at_airmass(1.2).outer_scale_m
    rows = []
    for i, (dome, kcrit, scale) in enumerate(GRID):
        rs = np.array(out[i * len(SEEDS):(i + 1) * len(SEEDS)])
        r0 = rs[0, 0]
        t = rs[:, 1] / analytic_size(r0, outer)
        k = kcrit if kcrit is not None else r0 / (5 * scale)
        g_rms = float(np.sqrt(np.mean(rs[:, 2] ** 2 + rs[:, 3] ** 2) / 2))
        rows.append(dict(dome_fwhm_arcsec=dome, kcrit=kcrit, kcrit_used=k, screen_scale_m=scale, r0_500_m=r0,
                         nyquist_over_split=(1 / (2 * scale)) / (k / r0),
                         T_ratio=float(t.mean()), T_ratio_err=float(t.std(ddof=1) / np.sqrt(len(t))),
                         g_rms=g_rms, g_rms_err=g_rms / np.sqrt(2 * (2 * len(t) - 1))))
        print(json.dumps(rows[-1]), flush=True)
    Path("validation/results/psf_screen_resolution.json").write_text(json.dumps(rows, indent=1) + "\n")

    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (dome, kcrit), marker in {(0.0, 0.2): "o", (0.6, 0.2): "s", (0.0, 0.1): "^", (0.6, 0.1): "D"}.items():
        sel = [r for r in rows if (r["dome_fwhm_arcsec"], r["kcrit"]) == (dome, kcrit)]
        ax.errorbar([r["nyquist_over_split"] for r in sel], [r["T_ratio"] for r in sel],
                    yerr=[r["T_ratio_err"] for r in sel], marker=marker, ls="-" if kcrit == 0.2 else ":",
                    label=f'dome {dome:.1f}", kcrit {kcrit}')
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.axvline(2.5, color="0.4", lw=0.8, ls="--")
    ax.text(2.55, 0.76, "kcrit=None", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel(r"screen Nyquist / second-kick split  $= r_0 / (2\,k_{\rm crit}\,\Delta x)$")
    ax.set_ylabel(r"$T / T_{\rm von\ K\acute{a}rm\acute{a}n}$")
    ax.legend(fontsize=8)
    ref = next(r for r in rows if (r["dome_fwhm_arcsec"], r["kcrit"], r["screen_scale_m"]) == (0.3, 0.2, 0.1))
    for dome, marker in zip((0.0, 0.3, 0.6), "osD"):
        sel = [r for r in rows if r["kcrit"] is None and r["dome_fwhm_arcsec"] == dome]
        x = [r["screen_scale_m"] for r in sel]
        ax2.errorbar(x, [r["T_ratio"] for r in sel], yerr=[r["T_ratio_err"] for r in sel], marker=marker,
                     label=f'$T$ ratio, dome {dome:.1f}"')
    sel = [r for r in rows if r["kcrit"] is None and r["dome_fwhm_arcsec"] == 0.3]
    ax2.errorbar([r["screen_scale_m"] for r in sel], [r["g_rms"] / ref["g_rms"] for r in sel],
                 yerr=[r["g_rms_err"] / ref["g_rms"] for r in sel], marker="x", color="0.3", ls="--",
                 label=r'$g_{\rm rms}$ / (0.1 m, kcrit 0.2), dome 0.3"')
    ax2.axhline(1.0, color="0.4", lw=0.8)
    ax2.set_xlabel("screen pixel [m]  (kcrit = None)")
    ax2.set_ylabel("ratio")
    ax2.legend(fontsize=8)
    fig.savefig("docs/figures/psf_screen_resolution.png")


if __name__ == "__main__":
    main()
