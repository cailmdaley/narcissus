"""Chromatic image-simulation PSF against real UNIONS stars and DESI galaxy spectra.

Two PSF-level checks of `narcissus.images.psf.chromatic.SpectralPsf` with
`MEGACAM_R_OPTICS`, the colour-dependent PSF the UNIONS image simulations draw
objects through. Neither runs ShapePipe: they test the rendered PSF, not the
shear pipeline.

Stars. Each reserve star of a random subset of the 716 real exposures is
re-rendered at its own exposure's airmass, parallactic angle and focal-plane
position, around a Moffat PSF matched to the colour-blind rc.2 model at that
star (size and ellipticity), through the Pickles template nearest its g-r,
r-i colour. A colour-blind PSF model is emulated by removing, per exposure, a
plane in focal-plane position from each moment. The slopes of the remaining
residuals (dT/T, dg1, dg2) against r-i must match the same slopes measured on
the real stars against the rc.2 model. Subtracting ShapePipe's linear
chromatic correction (``predict_physical_chromatic_moments`` with
``MEGACAM_CALIBRATED_PHYS``, likewise de-planed per exposure) must then leave
slopes consistent with zero, in the simulation and on the sky.

Galaxies. The simulation gives a galaxy the in-band spectrum of a template
mix fitted to its photometry at its true redshift. For DESI DR1 galaxies in
the UNIONS footprint, the in-band moment b = -<ln(lam / 644.2 nm)> of that
template spectrum (from their Legacy Survey g, r, z at the DESI redshift) is
compared with b of their measured DESI spectra, by redshift.

    python validation/validate_chromatic_image_sims.py --n-exposures 40

Inputs (UNIONS kit on `lensing`): ``reserve_stars_rc2_all_716.parquet``,
``desi_spectra_2nm.npz`` and ``desi_spectral_closure.parquet``. Writes
``validation/results/chromatic_image_sims.json`` and
``docs/figures/chromatic_image_sims.png``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import galsim
import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from narcissus.images.psf.chromatic import (
    MEGACAM_R_OPTICS,
    SpectralPsf,
    fine_band_grid,
    galaxy_photon_weights,
    load_bandpass,
    star_photon_weights,
)

KIT = Path("/mnt/cail/unions-kit")
STARS = KIT / "07-reserve-stars-716/narval-chromatic/reserve_stars_rc2_all_716.parquet"
DESI_SPEC = KIT / "06-tractor-frostz/native-frostz-out/desi_spectra_2nm.npz"
DESI_CAT = KIT / "06-tractor-frostz/native-frostz-out/desi_spectral_closure.parquet"
PIXEL = 0.187
BAND = "cfht_megacam-r"
LAM_REF = MEGACAM_R_OPTICS.lam_ref_nm

# ShapePipe MEGACAM_CALIBRATED_PHYS (CosmoStat/shapepipe feat/stack5-option-a cb979685).
P_SEE, C_DCR = 0.9504, 1.13
T_OPT = (-0.00125, 0.04149, 0.03618)
M1_OPT = (-0.00632, 0.01715, 0.00155)
M2_OPT = (-0.00179, -0.00735, 0.00717)


def shapepipe_correction(d: pd.DataFrame, t_psf: np.ndarray) -> np.ndarray:
    """ShapePipe's linear chromatic moment shifts ``(N, 3) = (dg1, dg2, dlnT)``."""
    x, y = d.xa.to_numpy() / 60.0, d.ya.to_numpy() / 60.0
    b, v = d.b_ln.to_numpy(), d.v_dcr_45.to_numpy()
    tan2, t = d.tan2_z.to_numpy(), np.maximum(t_psf, 0.03)

    def fp(c):
        return c[0] + c[1] * x + c[2] * y

    dlnt = (P_SEE + fp(T_OPT) / t) * b + C_DCR * v * tan2 / t
    amp = C_DCR * v * tan2 / (2.0 * t)
    return np.column_stack(
        [amp * d.dcr_u1 + fp(M1_OPT) / t * b, amp * d.dcr_u2 + fp(M2_OPT) / t * b, dlnt]
    )


def deplane(values: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    """Remove, per exposure, a least-squares plane in focal-plane position from each column."""
    out = np.empty_like(values)
    for idx in d.groupby("eid").indices.values():
        a = np.column_stack([np.ones(idx.size), d.xa.to_numpy()[idx], d.ya.to_numpy()[idx]])
        coef, *_ = np.linalg.lstsq(a, values[idx], rcond=None)
        out[idx] = values[idx] - a @ coef
    return out


def slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS slope of ``y`` on ``x`` and its standard error."""
    a = np.column_stack([np.ones_like(x), x])
    coef, res, *_ = np.linalg.lstsq(a, y, rcond=None)
    sigma2 = res[0] / (x.size - 2)
    cov = sigma2 * np.linalg.inv(a.T @ a)
    return float(coef[1]), float(np.sqrt(cov[1, 1]))


def moffat_fwhm_for_trace(beta: float = 3.0) -> callable:
    """Map an adaptive trace [arcsec^2] (pixel included) to a Moffat FWHM [arcsec]."""
    fwhm = np.linspace(0.4, 1.6, 25)
    trace = []
    for f in fwhm:
        img = galsim.Convolve(galsim.Moffat(beta=beta, fwhm=f), galsim.Pixel(PIXEL)).drawImage(
            nx=64, ny=64, scale=PIXEL, method="no_pixel"
        )
        trace.append(2.0 * (galsim.hsm.FindAdaptiveMom(img).moments_sigma * PIXEL) ** 2)
    return lambda t: np.interp(t, trace, fwhm)


def measure(psf: galsim.GSObject, offset: tuple[float, float]) -> tuple[float, float, float]:
    img = psf.drawImage(nx=48, ny=48, scale=PIXEL, method="no_pixel", offset=offset)
    mom = galsim.hsm.FindAdaptiveMom(img)
    return (
        2.0 * (mom.moments_sigma * PIXEL) ** 2,
        mom.observed_shape.g1,
        mom.observed_shape.g2,
    )


def star_test(n_exposures: int, seed: int) -> tuple[dict, dict]:
    stars = pd.read_parquet(STARS)
    ok = stars.r_i.between(-0.3, 2.5) & stars.g_r.between(-0.5, 2.0)
    stars = stars[ok]
    rng = np.random.default_rng(seed)
    eids = rng.choice(np.unique(stars.eid), size=n_exposures, replace=False)
    d = stars[stars.eid.isin(eids)].reset_index(drop=True)

    mags = np.column_stack([d.g_r.to_numpy(), np.zeros(len(d)), -d.r_i.to_numpy()])
    weights, template = star_photon_weights(mags, ["sdss2010-g", "sdss2010-r", "sdss2010-i"], band=BAND)
    spectral = SpectralPsf(MEGACAM_R_OPTICS, fine_band_grid(BAND)[1], weights, n_render=5)
    to_fwhm = moffat_fwhm_for_trace()

    sim, base = np.empty((len(d), 3)), np.empty((len(d), 3))
    t0 = time.time()
    for i, r in enumerate(d.itertuples()):
        ref = galsim.Convolve(
            galsim.Moffat(beta=3.0, fwhm=float(to_fwhm(r.T_rc2))), galsim.Pixel(PIXEL)
        ).shear(g1=r.g1_rc2, g2=r.g2_rc2)
        psf = spectral.render(
            ref,
            int(template[i]),
            t_ref=float(r.T_rc2),
            zenith_deg=float(r.zenith_deg),
            parallactic_deg=float(r.parang_deg),
            fp_deg=(r.xa / 60.0, r.ya / 60.0),
        )
        off = tuple(rng.uniform(-0.5, 0.5, 2))
        sim[i] = measure(psf, off)
        base[i] = measure(ref, off)
    seconds = time.time() - t0

    # Chromatic moment shifts relative to the reference-spectrum PSF: (dT/T, dg1, dg2).
    shift_sim = np.column_stack([sim[:, 0] / base[:, 0] - 1.0, sim[:, 1] - base[:, 1], sim[:, 2] - base[:, 2]])
    resid_real = np.column_stack([d.dT, d.dg1, d.dg2])  # dT is (T_star - T_rc2) / T_rc2
    t_psf = d.groupby("eid").T_rc2.transform("mean").to_numpy()
    pred = shapepipe_correction(d, t_psf)[:, [2, 0, 1]]

    cb_sim, cb_real = deplane(shift_sim, d), deplane(resid_real, d)
    pred_cb = deplane(pred, d)
    ri = d.r_i.to_numpy()
    names = ("dT_over_T", "dg1", "dg2")
    out = {
        "n_stars": len(d),
        "n_exposures": int(n_exposures),
        "render_ms_per_star": 1e3 * seconds / len(d),
        "slope_per_mag_r_i": {},
    }
    for k, name in enumerate(names):
        out["slope_per_mag_r_i"][name] = {
            "real_colour_blind": slope(ri, cb_real[:, k]),
            "sim_colour_blind": slope(ri, cb_sim[:, k]),
            "real_corrected": slope(ri, cb_real[:, k] - pred_cb[:, k]),
            "sim_corrected": slope(ri, cb_sim[:, k] - pred_cb[:, k]),
            "shapepipe_prediction": slope(ri, pred_cb[:, k]),
        }
    # Per-star agreement of the rendered shift with ShapePipe's linear prediction.
    out["sim_vs_prediction_rms"] = {
        name: float(np.std(cb_sim[:, k] - pred_cb[:, k])) for k, name in enumerate(names)
    }
    arrays = {"ri": ri, "cb_sim": cb_sim, "cb_real": cb_real, "pred_cb": pred_cb}
    return out, arrays


def in_band_b(lam: np.ndarray, w: np.ndarray) -> np.ndarray:
    return -(w @ np.log(lam / LAM_REF)) / w.sum(-1)


def galaxy_test() -> tuple[dict, dict]:
    cat = pd.read_parquet(DESI_CAT)
    spec = np.load(DESI_SPEC)
    sel = (cat.snr_med > 3) & (cat.FLUX_G > 0) & (cat.FLUX_R > 0) & (cat.FLUX_Z > 0)
    # Spectra are stored in catalogue row order.
    flam = np.nan_to_num(spec["spec_2nm"][sel.to_numpy()].astype(np.float64))
    cat = cat[sel]
    wave = spec["wave_2nm"]

    edges, centres = fine_band_grid(BAND)
    bp_lam, bp_t = load_bandpass(BAND)
    fine = np.linspace(edges[0], edges[-1], 40 * centres.size + 1)
    trans = np.interp(fine, bp_lam, bp_t)
    bin_of = np.clip(np.searchsorted(edges, fine, side="right") - 1, 0, centres.size - 1)
    rate = np.array([fine * np.interp(fine, wave, f) * trans for f in flam])
    w_desi = np.stack([np.bincount(bin_of, r, minlength=centres.size) for r in rate])

    mags = -2.5 * np.log10(cat[["FLUX_G", "FLUX_R", "FLUX_Z"]].to_numpy()) + 22.5
    w_sim = galaxy_photon_weights(
        cat.Z.to_numpy(), mags, ["decam2014-g", "decam2014-r", "decam2014-z"], band=BAND
    )
    b_desi, b_sim = in_band_b(centres, w_desi), in_band_b(centres, w_sim)
    z = cat.Z.to_numpy()
    edges_z = [0.0, 0.2, 0.35, 0.5, 0.7, 1.3]
    rows = []
    for lo, hi in itertools.pairwise(edges_z):
        m = (z >= lo) & (z < hi)
        db = b_sim[m] - b_desi[m]
        rows.append(
            {
                "z": [lo, hi],
                "n": int(m.sum()),
                "b_desi_mean": float(b_desi[m].mean()),
                "b_sim_mean": float(b_sim[m].mean()),
                "db_mean": float(db.mean()),
                "db_err": float(db.std() / np.sqrt(m.sum())),
                "db_scatter": float(db.std()),
                "dT_over_T_mean": float(P_SEE * db.mean()),
            }
        )
    out = {
        "n_galaxies": len(cat),
        "corr_b_sim_desi": float(np.corrcoef(b_sim, b_desi)[0, 1]),
        "b_desi_std": float(b_desi.std()),
        "b_sim_std": float(b_sim.std()),
        "by_z": rows,
    }
    return out, {"z": z, "b_desi": b_desi, "b_sim": b_sim}


def plot(stars: dict, gal: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0))
    bins = np.linspace(-0.2, 1.8, 11)
    mid = 0.5 * (bins[1:] + bins[:-1])
    which = stars["ri"]
    idx = np.digitize(which, bins) - 1
    scale = (100.0, 1e4, 1e4)
    labels = (r"$\delta T/T$ [%]", r"$\delta g_1$ [$10^{-4}$]", r"$\delta g_2$ [$10^{-4}$]")
    for k, ax in enumerate(axes[:3]):
        for arr, lab, col, mk in (
            (stars["cb_real"][:, k], "real stars, colour-blind model", "k", "o"),
            (stars["cb_sim"][:, k], "simulation, colour-blind model", "C3", "s"),
            (stars["cb_real"][:, k] - stars["pred_cb"][:, k], "real, corrected", "0.55", "o"),
            (stars["cb_sim"][:, k] - stars["pred_cb"][:, k], "simulation, corrected", "C0", "s"),
        ):
            n = np.array([(idx == j).sum() for j in range(mid.size)])
            mean = np.array([arr[idx == j].mean() if n[j] >= 50 else np.nan for j in range(mid.size)])
            err = np.array([arr[idx == j].std() / np.sqrt(n[j]) if n[j] >= 50 else np.nan for j in range(mid.size)])
            ax.errorbar(mid, scale[k] * mean, scale[k] * err, fmt=mk + "-", color=col, ms=4, label=lab, lw=1)
        ax.axhline(0, color="0.8", lw=0.8)
        if k:
            ax.set_ylim(-15, 15)
        ax.set_xlabel("star r - i")
        ax.set_ylabel(labels[k])
    axes[0].legend(fontsize=7, frameon=False)
    ax = axes[3]
    ax.scatter(gal["b_desi"] * 1e3, gal["b_sim"] * 1e3, s=2, c=gal["z"], cmap="viridis", alpha=0.6)
    lim = [-25, 20]
    ax.plot(lim, lim, color="0.6", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"DESI spectrum $b$ [$10^{-3}$]")
    ax.set_ylabel(r"simulated template $b$ [$10^{-3}$]")
    ax.set_title("galaxies (colour = redshift)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-exposures", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="validation/results/chromatic_image_sims.json")
    p.add_argument("--figure", default="docs/figures/chromatic_image_sims.png")
    args = p.parse_args()

    star_out, star_arr = star_test(args.n_exposures, args.seed)
    gal_out, gal_arr = galaxy_test()
    Path(args.out).write_text(json.dumps({"stars": star_out, "galaxies": gal_out}, indent=1) + "\n")
    plot(star_arr, gal_arr, Path(args.figure))
    print(json.dumps({"stars": star_out, "galaxies": gal_out}, indent=1))


if __name__ == "__main__":
    main()
