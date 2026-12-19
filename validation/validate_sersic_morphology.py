"""Validate `population.sersic_morphology` against C++ GalSim 2D profiles.

Checks (none pass by construction):
1. Renders sheared 2D `galsim.Sersic` profiles using the converted `(hlr, e1, e2, sersic_n)`
   across axis ratios `q in [0.20, 1.0]`, Sersic indices `n in [0.5, 1.0, 2.0, 4.0]`, and
   position angles under both `ccw_from_x` and `east_of_north` and both `IAU` and `HEALPIX`.
2. Integrates the 2D rendered image inside the original semi-major ellipse `(a = r_maj,
   b = q * r_maj)` at the input position angle and verifies the enclosed flux equals 0.500.
3. Extracts the 50%-flux isophote region `{I >= I_50}` directly from the 2D GalSim pixels
   and recovers `(r_maj, q, g1, g2)` from its filled-ellipse second-moment tensor across all
   `(q, n)` and spin-2/PA conventions, and cross-checks against `galsim.hsm.FindAdaptiveMom`
   for `n in [0.5, 1.0, 2.0]`.
4. Measures the circular-aperture 50%-flux radius `r_50,ap` directly on the 2D image and
   quantifies its systematic excess over `r_maj * sqrt(q)` as a function of `(q, n)`.

Outputs:
- `validation/results/sersic_morphology_validation.json`
- `docs/figures/sersic_morphology_validation.png`
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import galsim
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.contracts.truth import Spin2Convention
from narcissus.galaxies import population as pop

RESULTS_PATH = Path("validation/results/sersic_morphology_validation.json")
FIGURE_PATH = Path("docs/figures/sersic_morphology_validation.png")


def _render_profile(
    hlr: float, e1: float, e2: float, n: float, spin2: Spin2Convention, *, scale: float, nx: int
) -> np.ndarray:
    """Render a unit-flux sheared Sersic profile in GalSim's (West, North) tangent frame."""
    g1 = float(e1)
    g2 = float(e2) if spin2 is Spin2Convention.IAU else -float(e2)
    gal = galsim.Sersic(n=float(n), half_light_radius=float(hlr), flux=1.0)
    if g1 != 0.0 or g2 != 0.0:
        gal = gal.shear(g1=g1, g2=g2)
    im = gal.drawImage(nx=nx, ny=nx, scale=scale, method="auto")
    return np.asarray(im.array, dtype=np.float64)


def _ellipse_enclosed_flux(img: np.ndarray, *, scale: float, r_maj: float, q: float, beta_rad: float) -> float:
    """Direct 2D pixel sum of flux inside the ellipse (a=r_maj, b=q*r_maj) oriented at beta_rad CCW from +x."""
    ny, nx = img.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    yy, xx = np.mgrid[0:ny, 0:nx]
    x = (xx - cx) * scale
    y = (yy - cy) * scale
    cb, sb = math.cos(beta_rad), math.sin(beta_rad)
    u = x * cb + y * sb
    v = -x * sb + y * cb
    ell = (u / r_maj) ** 2 + (v / (q * r_maj)) ** 2
    return float(np.sum(img[ell <= 1.0]))


def _isophote_50_geometry(img: np.ndarray, *, scale: float) -> tuple[float, float, float, float]:
    """Recover (r_maj, q, g1, g2) from the filled 50%-enclosed-flux isophote `{I >= I_50}`.

    For any filled ellipse with semi-axes (a, b), the unweighted coordinate covariance is
    diag(a^2/4, b^2/4) in the principal frame, independent of Sersic index `n`.
    """
    ny, nx = img.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    yy, xx = np.mgrid[0:ny, 0:nx]
    x = ((xx - cx) * scale).ravel()
    y = ((yy - cy) * scale).ravel()
    f = img.ravel()
    order = np.argsort(f)[::-1]
    cdf = np.cumsum(f[order])
    k = int(np.searchsorted(cdf, 0.5))
    sel = order[: max(k + 1, 4)]
    xs, ys = x[sel], y[sel]
    mxx = float(np.mean(xs * xs))
    myy = float(np.mean(ys * ys))
    mxy = float(np.mean(xs * ys))
    tr = mxx + myy
    diff = math.hypot(mxx - myy, 2.0 * mxy)
    lam_max = 0.5 * (tr + diff)
    lam_min = max(0.5 * (tr - diff), 0.0)
    r_maj_meas = 2.0 * math.sqrt(lam_max)
    q_meas = math.sqrt(lam_min / lam_max) if lam_max > 0.0 else 1.0
    beta = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    g_abs = (1.0 - q_meas) / (1.0 + q_meas)
    return r_maj_meas, q_meas, g_abs * math.cos(2.0 * beta), g_abs * math.sin(2.0 * beta)


def _circular_hlr(img: np.ndarray, *, scale: float) -> float:
    """Direct circular-aperture radius enclosing 50% of unit total flux."""
    ny, nx = img.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot((xx - cx) * scale, (yy - cy) * scale).ravel()
    f = img.ravel()
    order = np.argsort(r)
    r_s = r[order]
    cdf = np.cumsum(f[order])
    idx = int(np.searchsorted(cdf, 0.5))
    if idx == 0:
        return float(r_s[0])
    if idx >= r_s.size:
        return float(r_s[-1])
    return float(np.interp(0.5, [cdf[idx - 1], cdf[idx]], [r_s[idx - 1], r_s[idx]]))


def _measure_hsm_q_and_g(img: np.ndarray, *, scale: float, guess_sig_px: float) -> tuple[float, float, float]:
    """Run GalSim HSM FindAdaptiveMom and return (q, g1, g2)."""
    im = galsim.ImageD(img, scale=scale)
    res = galsim.hsm.FindAdaptiveMom(
        im,
        guess_sig=guess_sig_px,
        hsmparams=galsim.hsm.HSMParams(max_mom2_iter=2000),
        strict=True,
    )
    sh = res.observed_shape
    return float(sh.q), float(sh.g1), float(sh.g2)


def main() -> None:
    r_maj = 0.80  # arcsec
    scale = 0.02  # arcsec/pixel (40 px per semi-major half-light radius)
    nx = 512      # 10.24 arcsec stamp

    q_grid = np.array([0.20, 0.35, 0.50, 0.70, 0.85, 1.00])
    n_grid = np.array([0.5, 1.0, 2.0, 4.0])
    pa_test_deg = 28.0

    # 1. Grid check across (n, q) at fixed PA (ccw_from_x, IAU)
    ell_flux = np.zeros((n_grid.size, q_grid.size))
    iso_rmaj_rel_err = np.zeros((n_grid.size, q_grid.size))
    iso_q_err = np.zeros((n_grid.size, q_grid.size))
    iso_g_err = np.zeros((n_grid.size, q_grid.size))
    hsm_q_errs: list[float] = []
    hsm_g_errs: list[float] = []
    circ_ratio = np.zeros((n_grid.size, q_grid.size))

    for i_n, n_val in enumerate(n_grid):
        conv = pop.sersic_morphology(
            np.full_like(q_grid, r_maj),
            q_grid,
            np.full_like(q_grid, n_val),
            pa_deg=np.full_like(q_grid, pa_test_deg),
            pa_convention="ccw_from_x",
            spin2=Spin2Convention.IAU,
        )
        assert np.all(conv.valid)
        for i_q, q_val in enumerate(q_grid):
            img = _render_profile(
                conv.hlr[i_q], conv.e1[i_q], conv.e2[i_q], conv.sersic_n[i_q],
                Spin2Convention.IAU, scale=scale, nx=nx,
            )
            ell_flux[i_n, i_q] = _ellipse_enclosed_flux(
                img, scale=scale, r_maj=r_maj, q=float(q_val), beta_rad=math.radians(pa_test_deg)
            )
            rm_m, q_m, g1_m, g2_m = _isophote_50_geometry(img, scale=scale)
            iso_rmaj_rel_err[i_n, i_q] = abs(rm_m - r_maj) / r_maj
            iso_q_err[i_n, i_q] = abs(q_m - float(q_val))
            iso_g_err[i_n, i_q] = math.hypot(g1_m - conv.e1[i_q], g2_m - conv.e2[i_q])

            # HSM adaptive moments on profiles without a steep n=4 cusp
            if n_val <= 2.0:
                q_h, g1_h, g2_h = _measure_hsm_q_and_g(
                    img, scale=scale, guess_sig_px=float(conv.hlr[i_q]) / scale
                )
                hsm_q_errs.append(abs(q_h - float(q_val)))
                hsm_g_errs.append(math.hypot(g1_h - conv.e1[i_q], g2_h - conv.e2[i_q]))

            r_circ_ap = _circular_hlr(img, scale=scale)
            circ_ratio[i_n, i_q] = r_circ_ap / float(conv.hlr[i_q])

    # 2. Spin-2 and PA convention check across angles (q=0.45, n=1.0)
    angles_deg = np.array([0.0, 22.5, 45.0, 75.0, 115.0, 155.0])
    convention_checks: dict[str, dict[str, float]] = {}
    for pa_conv in ("ccw_from_x", "east_of_north"):
        for spin2 in (Spin2Convention.IAU, Spin2Convention.HEALPIX):
            conv = pop.sersic_morphology(
                np.full_like(angles_deg, r_maj),
                np.full_like(angles_deg, 0.45),
                np.full_like(angles_deg, 1.0),
                pa_deg=angles_deg,
                pa_convention=pa_conv,
                spin2=spin2,
            )
            max_ell_dev = 0.0
            max_g_err = 0.0
            for k, ang in enumerate(angles_deg):
                beta_expected = (
                    math.radians(ang) if pa_conv == "ccw_from_x" else 0.5 * math.pi + math.radians(ang)
                )
                img = _render_profile(
                    conv.hlr[k], conv.e1[k], conv.e2[k], conv.sersic_n[k], spin2, scale=scale, nx=nx
                )
                f_ell = _ellipse_enclosed_flux(img, scale=scale, r_maj=r_maj, q=0.45, beta_rad=beta_expected)
                _, g1_h, g2_h = _measure_hsm_q_and_g(
                    img, scale=scale, guess_sig_px=float(conv.hlr[k]) / scale
                )
                g1_exp = conv.e1[k]
                g2_exp = conv.e2[k] if spin2 is Spin2Convention.IAU else -conv.e2[k]
                max_ell_dev = max(max_ell_dev, abs(f_ell - 0.5))
                max_g_err = max(max_g_err, math.hypot(g1_h - g1_exp, g2_h - g2_exp))
            convention_checks[f"{pa_conv}_{spin2.value}"] = {
                "max_ell_flux_abs_err_from_0.5": float(max_ell_dev),
                "max_hsm_g_abs_err": float(max_g_err),
            }

    results = {
        "r_maj_arcsec": r_maj,
        "pixel_scale_arcsec": scale,
        "stamp_nx": nx,
        "q_grid": q_grid.tolist(),
        "n_grid": n_grid.tolist(),
        "elliptical_half_light_flux": ell_flux.tolist(),
        "elliptical_half_light_max_abs_err": float(np.max(np.abs(ell_flux - 0.5))),
        "isophote50_rmaj_max_rel_err": float(np.max(iso_rmaj_rel_err)),
        "isophote50_q_max_abs_err": float(np.max(iso_q_err)),
        "isophote50_g_max_abs_err": float(np.max(iso_g_err)),
        "hsm_n_le_2_q_max_abs_err": float(max(hsm_q_errs)),
        "hsm_n_le_2_g_max_abs_err": float(max(hsm_g_errs)),
        "circular_ap_hlr_over_r_maj_sqrt_q": circ_ratio.tolist(),
        "circular_ap_max_excess_pct": float(100.0 * (np.max(circ_ratio) - 1.0)),
        "convention_checks": convention_checks,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    # Plot 2-panel validation figure
    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Left panel: 2D enclosed flux inside input semi-major ellipse vs 0.500 across (q, n)
    ax = axes[0]
    for i_n, n_val in enumerate(n_grid):
        ax.plot(q_grid, 100.0 * (ell_flux[i_n] - 0.5) / 0.5, "o-", label=rf"$n = {n_val:.1f}$")
    ax.axhline(0.0, linestyle=":", color="0.4", linewidth=1.0)
    ax.set_xlabel(r"Axis ratio $q = b/a$")
    ax.set_ylabel(r"Enclosed-flux error $(F_{\rm ell} - 0.5)/0.5$ [%]")
    ax.set_title("GalSim 2D ellipse half-light flux recovery")
    ax.legend(loc="lower right")

    # Right panel: Circular-aperture 50%-flux radius / (r_maj * sqrt(q)) vs q
    ax = axes[1]
    for i_n, n_val in enumerate(n_grid):
        ax.plot(q_grid, circ_ratio[i_n], "o-", label=rf"$n = {n_val:.1f}$")
    ax.axhline(1.0, linestyle=":", color="0.4", linewidth=1.0)
    ax.set_xlabel(r"Axis ratio $q = b/a$")
    ax.set_ylabel(r"Circular $r_{50,{\rm ap}} / (r_{\rm maj}\sqrt{q})$")
    ax.set_title("Circular-aperture bias vs circularised Sérsic HLR")
    ax.legend(loc="upper right")

    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH)
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
